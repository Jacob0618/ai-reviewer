#!/usr/bin/env python3
"""
Phase 3b (Step 2b): Blind cross-generational evaluation of the 12 exact minimal pairs
(E3_VERIFIED vs E3_CORRUPTED = 24 manuscripts x 6 thinking generations = 144 blind calls)
on P2_classic_10pt (T=0.0).

Uses the EXACT same blind review prompt and schema as Phase 1-3, reusing original
Phase-1 P2_classic_10pt scores as the unedited baseline.
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import CORPUS_PATH, MODELS, RESULTS_DIR
from gemini_client import call_gemini_json
from prompts import PROMPTS, build_user_prompt

INT_DIR = Path(__file__).resolve().parent.parent / "data" / "interventions_phase3b"
MANIFEST_PATH = RESULTS_DIR / "phase3b_error_manifest.json"
OUT_PATH = RESULTS_DIR / "phase3b_e3_paired_evals.jsonl"
LOCK = threading.Lock()

EVAL_MODELS = [
    "gemini-2.5-flash",
    "gemini-3-flash-preview",
    "gemini-3.1-pro-preview",
    "gemini-3.6-flash",
    "gemini-3.8-flash",
    "gemini-4-hydrogen",
]
PROMPT_ID = "P2_classic_10pt"


def load_done() -> Tuple[Set[Tuple[str, str]], float]:
    done: Set[Tuple[str, str]] = set()
    spent = 0.0
    if OUT_PATH.exists():
        for line in OUT_PATH.read_text(encoding="utf-8").splitlines():
            if line.strip():
                d = json.loads(line)
                done.add((d["pair_uid"], d["eval_model"]))
                spent += float(d.get("cost_usd") or 0.0)
    return done, spent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--models", type=str, default="")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--clean", action="store_true", help="Evaluate artifact-free clean pairs into phase3b_clean_evals.jsonl")
    args = ap.parse_args()

    global INT_DIR, MANIFEST_PATH, OUT_PATH
    if args.clean:
        INT_DIR = Path(__file__).resolve().parent.parent / "data" / "interventions_phase3b_clean"
        MANIFEST_PATH = RESULTS_DIR / "phase3b_clean_error_manifest.json"
        OUT_PATH = RESULTS_DIR / "phase3b_clean_evals.jsonl"

    corpus = {
        p["paper_id"]: p
        for p in [json.loads(l) for l in CORPUS_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    }
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    pairs = manifest["pairs"]
    models = [m.strip() for m in args.models.split(",") if m.strip()] if args.models else EVAL_MODELS
    model_info = {m["id"]: m for m in MODELS}
    prompt_cfg = PROMPTS[PROMPT_ID]

    done, prev_cost = load_done()
    jobs = []
    for p in pairs:
        pid = p["paper_id"]
        for variant in ("E3_VERIFIED", "E3_CORRUPTED"):
            uid = f"{pid}__{variant}"
            for em in models:
                if (uid, em) not in done:
                    jobs.append((p, variant, uid, em))

    print(
        f"Phase 3b Paired E3 Blind Evals ({PROMPT_ID}): total={len(pairs)*2*len(models)}, "
        f"done={len(done)}, todo={len(jobs)}, prev_cost=${prev_cost:.3f}",
        flush=True,
    )
    if not jobs:
        return

    ok = err = 0
    cost = 0.0

    def _run(job):
        nonlocal ok, err, cost
        p_meta, variant, uid, em = job
        pid = p_meta["paper_id"]
        max_tok = 14000 if em == "gemini-4-hydrogen" else 8192
        try:
            txt = (INT_DIR / f"{uid}.txt").read_text(encoding="utf-8")
            user_prompt = build_user_prompt(corpus[pid]["title"], txt)
            res = call_gemini_json(
                model_id=em,
                system_prompt=prompt_cfg["system"],
                user_prompt=user_prompt,
                temperature=args.temperature,
                max_output_tokens=max_tok,
            )
            obj = res["parsed"]
            oa = float(obj["overall_score"])
            if not (1 <= oa <= 10):
                raise ValueError(f"Invalid overall_score: {oa}")
            rec = {
                "pair_uid": uid,
                "paper_id": pid,
                "cohort": p_meta["cohort"],
                "variant": variant,
                "error_type": p_meta["error_type"],
                "new_table_num": p_meta.get("new_table_num", p_meta.get("target_table", "S1")),
                "eval_model": em,
                "eval_label": model_info[em]["label"],
                "eval_gen": model_info[em]["gen"],
                "eval_version": res["model_version"],
                "prompt_id": PROMPT_ID,
                "overall_score": oa,
                "soundness": obj.get("soundness"),
                "presentation": obj.get("presentation"),
                "contribution": obj.get("contribution"),
                "confidence": obj.get("confidence"),
                "n_strengths": len(obj.get("strengths") or []),
                "n_weaknesses": len(obj.get("weaknesses") or []),
                "usage": res["usage"],
                "cost_usd": res["cost_usd"],
                "review": obj,
            }
            with LOCK:
                with OUT_PATH.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                ok += 1
                cost += float(res["cost_usd"] or 0.0)
                if ok % 16 == 0 or ok == len(jobs):
                    print(f"  [phase3b_evals] {ok}/{len(jobs)} ok, {err} err | batch_cost=${cost:.4f}", flush=True)
        except Exception as e:
            with LOCK:
                err += 1
                print(f"  ERROR {uid} | {em}: {str(e)[:120]}", flush=True)

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for fut in as_completed([ex.submit(_run, j) for j in jobs]):
            fut.result()
    print(f"Finished Phase 3b Paired E3 evals: ok={ok}, err={err}, batch_cost=${cost:.4f}, total_cost=${prev_cost+cost:.4f}", flush=True)


if __name__ == "__main__":
    main()
