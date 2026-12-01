from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import BUDGET_USD_SOFT, CORPUS_PATH, MODELS, RESULTS_DIR, TEXTS_DIR
from gemini_client import call_gemini_json
from prompts import PROMPTS, build_user_prompt

REVIEWS_PATH = RESULTS_DIR / "reviews_phase1.jsonl"
ERRORS_PATH = RESULTS_DIR / "reviews_phase1_errors.jsonl"
WRITE_LOCK = threading.Lock()


def load_done_keys() -> Tuple[Set[Tuple[str, str, str]], float]:
    done: Set[Tuple[str, str, str]] = set()
    spent = 0.0
    if REVIEWS_PATH.exists():
        for line in REVIEWS_PATH.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            d = json.loads(line)
            done.add((d["paper_id"], d["model_id"], d["prompt_id"]))
            spent += float(d.get("cost_usd") or 0.0)
    return done, spent


def validate_review_obj(obj: Dict[str, Any], prompt_id: str) -> Dict[str, Any]:
    score = obj.get("overall_score")
    if isinstance(score, str):
        score = float(score.strip())
    if not isinstance(score, (int, float)):
        raise ValueError(f"Missing/invalid overall_score: {score!r}")
    lo, hi = (1, 10) if prompt_id == "P2_classic_10pt" else (1, 4)
    if not (lo <= float(score) <= hi):
        raise ValueError(f"overall_score {score} out of range [{lo}, {hi}]")
    if not isinstance(obj.get("strengths"), list) or not isinstance(obj.get("weaknesses"), list):
        raise ValueError("strengths or weaknesses is not a list")
    return obj


def run_one(
    paper: Dict[str, Any],
    model: Dict[str, Any],
    prompt_id: str,
    paper_text: str,
) -> Dict[str, Any]:
    pinfo = PROMPTS[prompt_id]
    user_prompt = build_user_prompt(paper["title"], paper_text)
    res = call_gemini_json(
        model_id=model["id"],
        system_prompt=pinfo["system"],
        user_prompt=user_prompt,
        temperature=0.2,
        max_output_tokens=16384,
    )
    validate_review_obj(res["parsed"], prompt_id)
    record = {
        "paper_id": paper["paper_id"],
        "cohort": paper["cohort"],
        "subcohort": paper["subcohort"],
        "model_id": model["id"],
        "model_label": model["label"],
        "model_gen": model["gen"],
        "model_thinking": model["thinking"],
        "model_version": res["model_version"],
        "prompt_id": prompt_id,
        "finish_reason": res["finish_reason"],
        "latency_s": res["latency_s"],
        "usage": res["usage"],
        "cost_usd": res["cost_usd"],
        "review": res["parsed"],
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    return record


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", type=int, default=0, help="Run only first N papers (0 = all)")
    ap.add_argument("--workers", type=int, default=8, help="Concurrent worker threads")
    ap.add_argument("--models", type=str, default="", help="Comma-separated model IDs filter")
    ap.add_argument("--prompts", type=str, default="", help="Comma-separated prompt IDs filter")
    args = ap.parse_args()

    papers = [json.loads(l) for l in CORPUS_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.pilot > 0:
        # Pick balanced pilot papers (1 Cohort A + 1 Cohort B1 if pilot>=2)
        if args.pilot == 2:
            a = [p for p in papers if p["cohort"] == "A_iclr2027_oa3"][:1]
            b = [p for p in papers if p["subcohort"] == "iclr_pre_chatgpt"][:1]
            papers = a + b
        else:
            papers = papers[: args.pilot]

    sel_models = MODELS
    if args.models:
        allow = {x.strip() for x in args.models.split(",") if x.strip()}
        sel_models = [m for m in MODELS if m["id"] in allow]
    sel_prompts = list(PROMPTS.keys())
    if args.prompts:
        allow_p = {x.strip() for x in args.prompts.split(",") if x.strip()}
        sel_prompts = [p for p in sel_prompts if p in allow_p]

    texts = {p["paper_id"]: (TEXTS_DIR / f"{p['paper_id']}.txt").read_text(encoding="utf-8") for p in papers}
    done_keys, spent_usd = load_done_keys()

    tasks = []
    for p in papers:
        for m in sel_models:
            for pid in sel_prompts:
                if (p["paper_id"], m["id"], pid) not in done_keys:
                    tasks.append((p, m, pid))

    total_expected = len(papers) * len(sel_models) * len(sel_prompts)
    print(
        f"Phase 1 Reviews: papers={len(papers)}, models={len(sel_models)}, prompts={len(sel_prompts)} | "
        f"total={total_expected}, already_done={total_expected - len(tasks)}, to_run={len(tasks)} | "
        f"prior_spend=${spent_usd:.4f}",
        flush=True,
    )
    if not tasks:
        print("Nothing to run!", flush=True)
        return

    stop_flag = threading.Event()
    completed = 0
    failed = 0
    session_cost = 0.0
    model_stats: Dict[str, List[float]] = defaultdict(list)
    model_costs: Dict[str, float] = defaultdict(float)
    model_versions: Dict[str, Set[str]] = defaultdict(set)

    def _worker(job: Tuple[Dict[str, Any], Dict[str, Any], str]) -> None:
        nonlocal completed, failed, session_cost
        p, m, pid = job
        if stop_flag.is_set():
            return
        try:
            rec = run_one(p, m, pid, texts[p["paper_id"]])
            with WRITE_LOCK:
                with REVIEWS_PATH.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                completed += 1
                session_cost += rec["cost_usd"]
                total_cost = spent_usd + session_cost
                model_stats[m["label"]].append(float(rec["review"]["overall_score"]))
                model_costs[m["label"]] += rec["cost_usd"]
                model_versions[m["id"]].add(rec["model_version"])
                if completed % 10 == 0 or completed == len(tasks):
                    print(
                        f"  Progress: {completed}/{len(tasks)} ok, {failed} err | "
                        f"session=${session_cost:.3f}, total=${total_cost:.3f} | "
                        f"last={p['paper_id']} x {m['label']} x {pid} -> OA={rec['review']['overall_score']} "
                        f"(think={rec['usage']['thoughts_tokens']}, {rec['latency_s']}s)",
                        flush=True,
                    )
                if total_cost >= BUDGET_USD_SOFT:
                    print(f"SOFT BUDGET LIMIT ${BUDGET_USD_SOFT:.2f} REACHED (${total_cost:.2f})! Stopping.", flush=True)
                    stop_flag.set()
        except Exception as e:
            with WRITE_LOCK:
                failed += 1
                err_rec = {
                    "paper_id": p["paper_id"],
                    "model_id": m["id"],
                    "prompt_id": pid,
                    "error": str(e)[:500],
                    "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                }
                with ERRORS_PATH.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(err_rec, ensure_ascii=False) + "\n")
                print(f"  ERROR {p['paper_id']} x {m['label']} x {pid}: {str(e)[:140]}", flush=True)

    t_start = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_worker, j) for j in tasks]
        for fut in as_completed(futs):
            fut.result()

    elapsed = time.time() - t_start
    print(f"\n=== Batch Finished in {elapsed:.1f}s | ok={completed}, err={failed} | session_cost=${session_cost:.4f} ===", flush=True)
    for m in sel_models:
        lbl = m["label"]
        vals = model_stats.get(lbl) or []
        vers = sorted(model_versions.get(m["id"]) or [])
        if vals:
            print(f"  {lbl:15s} | n={len(vals):3d} | cost=${model_costs[lbl]:.4f} | versions={vers}", flush=True)
    if args.pilot > 0 and completed > 0:
        proj_50 = session_cost * (50.0 / len(papers))
        print(f"Projected full 50-paper Phase 1 cost (1,050 reviews): ~${proj_50:.2f}", flush=True)


if __name__ == "__main__":
    main()
