"""Phase 3b: Blind cross-generational evaluation of all controlled counterfactual interventions.

Evaluates 144 controlled manuscripts (12 papers x 12 orthogonal conditions) across all 6 thinking
generations of the Gemini lineage on P2_classic_10pt (864 blind evaluations total), reusing the
exact Phase-1 unedited baselines at $0 extra cost.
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

INT_DIR = Path(__file__).resolve().parent.parent / "data" / "interventions_phase3"
META_PATH = RESULTS_DIR / "phase3_interventions.jsonl"
OUT_PATH = RESULTS_DIR / "phase3_evals.jsonl"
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
                done.add((d["int_uid"], d["eval_model"]))
                spent += float(d.get("cost_usd") or 0.0)
    return done, spent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--models", type=str, default="", help="Optional comma-separated subset of eval models")
    ap.add_argument("--conds", type=str, default="", help="Optional comma-separated subset of cond_ids")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max_output_tokens", type=int, default=8192)
    args = ap.parse_args()

    corpus = {p["paper_id"]: p for p in [json.loads(l) for l in CORPUS_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]}
    # Deduplicate meta records by int_uid (keep latest)
    meta_by_uid: Dict[str, Dict[str, Any]] = {}
    for line in META_PATH.read_text(encoding="utf-8").splitlines():
        if line.strip():
            d = json.loads(line)
            meta_by_uid[d["int_uid"]] = d
    ints = list(meta_by_uid.values())
    if args.conds:
        cf = {c.strip() for c in args.conds.split(",") if c.strip()}
        ints = [r for r in ints if r["cond_id"] in cf]

    models = [m.strip() for m in args.models.split(",") if m.strip()] if args.models else EVAL_MODELS
    model_info = {m["id"]: m for m in MODELS}
    prompt_cfg = PROMPTS[PROMPT_ID]

    done, prev_cost = load_done()
    jobs = []
    for r in ints:
        for em in models:
            if (r["int_uid"], em) not in done:
                jobs.append((r, em))

    print(
        f"Phase 3b Blind Evals ({PROMPT_ID}): total={len(ints)*len(models)}, "
        f"done={len(done)}, todo={len(jobs)}, prev_cost=${prev_cost:.3f}",
        flush=True,
    )
    if not jobs:
        return

    ok = err = 0
    cost = 0.0

    def _run(job):
        nonlocal ok, err, cost
        rec_meta, em = job
        uid = rec_meta["int_uid"]
        pid = rec_meta["paper_id"]
        try:
            txt = (INT_DIR / f"{uid}.txt").read_text(encoding="utf-8")
            user_prompt = build_user_prompt(corpus[pid]["title"], txt)
            res = call_gemini_json(
                model_id=em,
                system_prompt=prompt_cfg["system"],
                user_prompt=user_prompt,
                temperature=args.temperature,
                max_output_tokens=args.max_output_tokens,
            )
            obj = res["parsed"]
            oa = float(obj["overall_score"])
            if not (1 <= oa <= 10):
                raise ValueError(f"Invalid overall_score: {oa}")
            rec = {
                "int_uid": uid,
                "paper_id": pid,
                "cohort": rec_meta["cohort"],
                "cond_id": rec_meta["cond_id"],
                "family": rec_meta["family"],
                "added_words": rec_meta["added_words"],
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
                if ok % 24 == 0 or ok == len(jobs):
                    print(f"  [phase3_evals] {ok}/{len(jobs)} ok, {err} err | batch_cost=${cost:.4f}", flush=True)
        except Exception as e:
            with LOCK:
                err += 1
                print(f"  ERROR {uid} | {em}: {str(e)[:120]}", flush=True)

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for fut in as_completed([ex.submit(_run, j) for j in jobs]):
            fut.result()
    print(f"Finished Phase 3b evals: ok={ok}, err={err}, batch_cost=${cost:.4f}, total_cost=${prev_cost+cost:.4f}", flush=True)


if __name__ == "__main__":
    main()
