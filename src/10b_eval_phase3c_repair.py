#!/usr/bin/env python3
"""
Phase 3c (R2-Point 1, Step 2): Shuffled blind evaluation of the 12 Phase 3a E3
repair triples (E3_FLAWED_ORIG, E3_REPAIRED, E3_PLACEBO_EDIT) by gemini-3.8-flash
and gemini-4-hydrogen in the same evaluation round (12 x 3 x 2 = 72 blind calls).
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Set, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import CORPUS_PATH, DATA_DIR, MODELS, RESULTS_DIR
from gemini_client import call_gemini_json
from prompts import PROMPTS, build_user_prompt

INT_DIR = DATA_DIR / "interventions_phase3c_repair"
MANIFEST_PATH = RESULTS_DIR / "phase3c_repair_manifest.json"
OUT_PATH = RESULTS_DIR / "phase3c_repair_evals.jsonl"
LOCK = threading.Lock()

EVAL_MODELS = ["gemini-3.8-flash", "gemini-4-hydrogen"]
VARIANTS = ("E3_FLAWED_ORIG", "E3_REPAIRED", "E3_PLACEBO_EDIT")
PROMPT_ID = "P2_classic_10pt"


def load_done() -> Tuple[Set[Tuple[str, str]], float]:
    done: Set[Tuple[str, str]] = set()
    spent = 0.0
    if OUT_PATH.exists():
        for line in OUT_PATH.read_text(encoding="utf-8").splitlines():
            if line.strip():
                d = json.loads(line)
                done.add((d["triple_uid"], d["eval_model"]))
                spent += float(d.get("cost_usd") or 0.0)
    return done, spent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--temperature", type=float, default=0.0)
    args = ap.parse_args()

    corpus = {
        p["paper_id"]: p
        for p in [json.loads(l) for l in CORPUS_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    }
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    papers = manifest["papers"]
    model_info = {m["id"]: m for m in MODELS}
    prompt_cfg = PROMPTS[PROMPT_ID]

    done, prev_cost = load_done()
    jobs = []
    for p in papers:
        pid = p["paper_id"]
        for v in VARIANTS:
            uid = f"{pid}__{v}"
            for em in EVAL_MODELS:
                if (uid, em) not in done:
                    jobs.append((p, v, uid, em))

    # Deterministically shuffle submission order across papers, variants, and models
    random.Random(20261122).shuffle(jobs)
    print(
        f"Phase 3c Repair Blind Evals ({PROMPT_ID}): total={len(papers)*len(VARIANTS)*len(EVAL_MODELS)}, "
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
                "triple_uid": uid,
                "paper_id": pid,
                "cohort": p_meta["cohort"],
                "variant": variant,
                "eval_model": em,
                "eval_label": model_info[em]["label"],
                "eval_gen": model_info[em]["gen"],
                "prompt_id": PROMPT_ID,
                "overall_score": oa,
                "soundness": obj.get("soundness"),
                "presentation": obj.get("presentation"),
                "contribution": obj.get("contribution"),
                "confidence": obj.get("confidence"),
                "usage": res.get("usage"),
                "cost_usd": res.get("cost_usd", 0.0),
                "review": obj,
            }
            with LOCK:
                with OUT_PATH.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                ok += 1
                cost += float(rec["cost_usd"] or 0.0)
                if ok % 12 == 0 or ok == len(jobs):
                    print(f"  [OK {ok}/{len(jobs)}] err={err} run_cost=${cost:.3f} last={uid}@{em} oa={oa}", flush=True)
        except Exception as e:
            with LOCK:
                err += 1
                print(f"  [ERR] {uid}@{em}: {e}", flush=True)

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        list(as_completed([ex.submit(_run, j) for j in jobs]))

    print(f"Phase 3c Repair Evals finished: ok={ok}, err={err}, run_cost=${cost:.3f}, total=${prev_cost+cost:.3f}", flush=True)


if __name__ == "__main__":
    main()
