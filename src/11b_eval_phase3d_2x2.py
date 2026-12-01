#!/usr/bin/env python3
"""
Phase 3d (R2-Point 2, Step 2): Shuffled blind 2x2 factorial evaluation on 12
brand-new held-out papers (H1):
  Factor 1 (Table Consistency): VERIFIED vs CORRUPTED
  Factor 2 (External Evidence): NO_AUDIT vs WITH_OBJECTIVE_AUDIT
Evaluated by gemini-3.8-flash and gemini-4-hydrogen (12 x 4 x 2 = 96 blind calls)
using the exact same P2_classic_10pt rubric and T=0.0.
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

INT_DIR = DATA_DIR / "interventions_phase3d_2x2"
MANIFEST_PATH = RESULTS_DIR / "phase3d_2x2_manifest.json"
OUT_PATH = RESULTS_DIR / "phase3d_2x2_evals.jsonl"
LOCK = threading.Lock()

EVAL_MODELS = ["gemini-3.8-flash", "gemini-4-hydrogen"]
CELLS = (
    ("VER", "NO_AUDIT"),
    ("CORR", "NO_AUDIT"),
    ("VER", "WITH_OBJECTIVE_AUDIT"),
    ("CORR", "WITH_OBJECTIVE_AUDIT"),
)
PROMPT_ID = "P2_classic_10pt"


def load_done() -> Tuple[Set[Tuple[str, str]], float]:
    done: Set[Tuple[str, str]] = set()
    spent = 0.0
    if OUT_PATH.exists():
        for line in OUT_PATH.read_text(encoding="utf-8").splitlines():
            if line.strip():
                d = json.loads(line)
                done.add((d["cell_uid"], d["eval_model"]))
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
        for table_cond, audit_cond in CELLS:
            uid = f"{pid}__{table_cond}__{audit_cond}"
            for em in EVAL_MODELS:
                if (uid, em) not in done:
                    jobs.append((p, table_cond, audit_cond, uid, em))

    random.Random(20261123).shuffle(jobs)
    print(
        f"Phase 3d 2x2 Mechanism Evals ({PROMPT_ID}): total={len(papers)*len(CELLS)*len(EVAL_MODELS)}, "
        f"done={len(done)}, todo={len(jobs)}, prev_cost=${prev_cost:.3f}",
        flush=True,
    )
    if not jobs:
        return

    ok = err = 0
    cost = 0.0

    def _run(job):
        nonlocal ok, err, cost
        p_meta, table_cond, audit_cond, uid, em = job
        pid = p_meta["paper_id"]
        max_tok = 14000 if em == "gemini-4-hydrogen" else 8192
        try:
            txt = (INT_DIR / f"{pid}__{table_cond}.txt").read_text(encoding="utf-8")
            if audit_cond == "WITH_OBJECTIVE_AUDIT":
                note = (INT_DIR / f"{pid}__{table_cond}_AUDIT.txt").read_text(encoding="utf-8")
                txt = txt.rstrip() + "\n\n" + note.strip() + "\n"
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
                "cell_uid": uid,
                "paper_id": pid,
                "cohort": p_meta["cohort"],
                "error_type": p_meta["error_type"],
                "table_cond": table_cond,
                "audit_cond": audit_cond,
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

    print(f"Phase 3d 2x2 Evals finished: ok={ok}, err={err}, run_cost=${cost:.3f}, total=${prev_cost+cost:.3f}", flush=True)


if __name__ == "__main__":
    main()
