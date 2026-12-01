from __future__ import annotations

import json
import re
import time
from typing import Any, Dict, Optional

import requests

from config import API_BASE, MODEL_BY_ID, load_api_key

_API_KEY: Optional[str] = None


def _get_key() -> str:
    global _API_KEY
    if _API_KEY is None:
        _API_KEY = load_api_key()
    return _API_KEY


def calc_cost_usd(model_id: str, usage: Dict[str, Any]) -> float:
    m = MODEL_BY_ID.get(model_id)
    if not m:
        return 0.0
    in_tok = int(usage.get("promptTokenCount") or 0)
    cand_tok = int(usage.get("candidatesTokenCount") or 0)
    think_tok = int(usage.get("thoughtsTokenCount") or 0)
    out_tok = cand_tok + think_tok
    return (in_tok * m["in_price"] + out_tok * m["out_price"]) / 1_000_000.0


def extract_json_object(raw_text: str) -> Dict[str, Any]:
    s = (raw_text or "").strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    # Fallback: find outermost braces
    start = s.find("{")
    end = s.rfind("}")
    if start != -1 and end > start:
        try:
            obj = json.loads(s[start : end + 1])
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    raise ValueError(f"Failed to parse JSON object from output (len={len(s)}): {s[:200]}")


def call_gemini_json(
    model_id: str,
    system_prompt: str,
    user_prompt: str,
    temperature: float = 0.2,
    max_output_tokens: int = 16384,
    max_retries: int = 5,
    timeout: int = 180,
) -> Dict[str, Any]:
    url = f"{API_BASE}/{model_id}:generateContent?key={_get_key()}"
    payload: Dict[str, Any] = {
        "systemInstruction": {"parts": [{"text": system_prompt}]},
        "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
        "generationConfig": {
            "temperature": temperature,
            "maxOutputTokens": max_output_tokens,
            "responseMimeType": "application/json",
        },
    }

    last_err: Optional[Exception] = None
    for attempt in range(max_retries):
        t0 = time.time()
        try:
            r = requests.post(url, json=payload, timeout=timeout)
            latency = round(time.time() - t0, 2)
            if r.status_code in (429, 500, 502, 503, 504):
                wait = min(4.0 * (2 ** attempt), 45.0)
                time.sleep(wait)
                last_err = RuntimeError(f"HTTP {r.status_code}: {r.text[:250]}")
                continue
            if r.status_code != 200:
                raise RuntimeError(f"HTTP {r.status_code}: {r.text[:400]}")

            data = r.json()
            cands = data.get("candidates") or []
            if not cands:
                raise RuntimeError(f"Empty candidates: {json.dumps(data)[:300]}")
            parts = ((cands[0].get("content") or {}).get("parts")) or []
            text_parts = [p.get("text", "") for p in parts if not p.get("thought") and p.get("text")]
            raw_text = "\n".join(text_parts).strip()
            finish_reason = cands[0].get("finishReason", "")
            usage = data.get("usageMetadata") or {}
            model_version = data.get("modelVersion") or ""

            parsed = extract_json_object(raw_text)
            cost_usd = calc_cost_usd(model_id, usage)
            return {
                "ok": True,
                "model_id": model_id,
                "model_version": model_version,
                "finish_reason": finish_reason,
                "latency_s": latency,
                "usage": {
                    "prompt_tokens": int(usage.get("promptTokenCount") or 0),
                    "candidates_tokens": int(usage.get("candidatesTokenCount") or 0),
                    "thoughts_tokens": int(usage.get("thoughtsTokenCount") or 0),
                    "total_tokens": int(usage.get("totalTokenCount") or 0),
                },
                "cost_usd": round(cost_usd, 6),
                "parsed": parsed,
                "raw_text_len": len(raw_text),
            }
        except Exception as e:
            last_err = e
            wait = min(3.0 * (2 ** attempt), 30.0)
            time.sleep(wait)

    raise RuntimeError(f"call_gemini_json({model_id}) failed after {max_retries} retries: {last_err}")
