#!/usr/bin/env python3
"""
Step 3 (Reviewer Point 4): Blind Dual-Annotator Specific-Defect Human-AI Alignment on Cohort B.

Moves beyond coarse topic/aspect overlap ("both mention experimental_design") by asking TWO
independent blind annotator models (Annotator A: gemini-3.6-flash; Annotator B: gemini-3.1-pro-preview)
to judge, for every human weakness claim on Cohort B (n=20 papers, 297 human weaknesses across
B1 Pre-ChatGPT and B2 ICLR 2025), whether a blinded AI reviewer's P1 weaknesses identified the
EXACT SAME SPECIFIC TECHNICAL DEFECT (grade 2), only the same broad topic (grade 1), or no match (0).

Outputs:
  results/defect_alignment_raw.jsonl
  results/defect_alignment_summary.json
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import numpy as np
from sklearn.metrics import cohen_kappa_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import CORPUS_PATH, MODELS, RESULTS_DIR
from gemini_client import call_gemini_json

RAW_OUT = RESULTS_DIR / "defect_alignment_raw.jsonl"
SUM_OUT = RESULTS_DIR / "defect_alignment_summary.json"
LOCK = threading.Lock()

ANNOTATORS = [
    ("ann_36", "gemini-3.6-flash"),
    ("ann_31p", "gemini-3.1-pro-preview"),
]
MODELS_7 = [m["id"] for m in MODELS]

SYS_PROMPT = """You are a strict, impartial scientific peer-review alignment annotator.
You will be given:
  (1) A paper title,
  (2) A numbered list of HUMAN REVIEWER WEAKNESSES (H1, H2, ..., Hk), and
  (3) A numbered list of CANDIDATE REVIEWER WEAKNESSES (A1, A2, ..., Am) from an anonymized reviewer.

Your task is to judge whether the candidate reviewer identified the EXACT SAME SPECIFIC TECHNICAL DEFECT
as each human weakness — NOT merely whether both touch the same broad review topic.

STRICT 3-LEVEL RUBRIC for each human weakness Hi:
  - grade = 2 (EXACT_SPECIFIC_DEFECT): At least one candidate weakness Aj explicitly identifies the SAME
    concrete technical flaw, specific missing ablation/baseline/dataset, specific equation/proof/assumption gap,
    or specific methodological confound described in Hi.
  - grade = 1 (TOPIC_ONLY): A candidate weakness touches the same general review category as Hi (e.g., both ask
    for "more experiments", "better writing", or "more baselines"), OR makes a vague/generic remark, WITHOUT
    identifying the same concrete defect/component/variable in Hi.
  - grade = 0 (NO_MATCH): No candidate weakness addresses Hi.

Also list the exact candidate index (1-based integer, or null if grade < 2) that best matches Hi.
Additionally, return `matched_ai_indices`: a deduplicated list of 1-based integers Aj (1..m) that match AT LEAST ONE
human weakness at grade == 2 (EXACT_SPECIFIC_DEFECT).

Return STRICT JSON:
{
  "human_matches": [
    {"h_idx": 1, "grade": 0 | 1 | 2, "best_a_idx": int | null}
  ],
  "matched_ai_indices": [int, ...]
}"""


def load_done() -> Tuple[Set[Tuple[str, str, str]], float]:
    done: Set[Tuple[str, str, str]] = set()
    spent = 0.0
    if RAW_OUT.exists():
        for line in RAW_OUT.read_text(encoding="utf-8").splitlines():
            if line.strip():
                d = json.loads(line)
                done.add((d["paper_id"], d["candidate_model"], d["annotator_id"]))
                spent += float(d.get("cost_usd") or 0.0)
    return done, spent


def load_weakness_lists():
    ch = [json.loads(l) for l in (RESULTS_DIR / "claims_human.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    ca = [json.loads(l) for l in (RESULTS_DIR / "claims_ai.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    human_by_paper: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in ch:
        pid = r["paper_id"]
        for c in r.get("claims", []):
            if c.get("polarity") == "weakness":
                human_by_paper[pid].append({
                    "reviewer_idx": r.get("reviewer_idx"),
                    "aspect": c.get("aspect"),
                    "severity": c.get("severity"),
                    "claim": c.get("claim", "").strip(),
                })

    ai_by_pm: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for r in ca:
        if r.get("prompt_id") == "P1_iclr2027_4pt" and r["paper_id"] in human_by_paper:
            ws = [
                {"aspect": c.get("aspect"), "severity": c.get("severity"), "claim": c.get("claim", "").strip()}
                for c in r.get("claims", [])
                if c.get("polarity") == "weakness"
            ]
            ai_by_pm[(r["paper_id"], r["model_id"])] = ws

    return human_by_paper, ai_by_pm


def summarize(human_by_paper, ai_by_pm) -> None:
    rows = [json.loads(l) for l in RAW_OUT.read_text(encoding="utf-8").splitlines() if l.strip()]
    by_key = {(r["paper_id"], r["candidate_model"], r["annotator_id"]): r for r in rows}

    # Inter-annotator agreement across ALL paired (paper, model, human_claim) items
    g_a_all, g_b_all = [], []
    bin_a_all, bin_b_all = [], []
    papers = sorted(human_by_paper.keys())

    for pid in papers:
        nh = len(human_by_paper[pid])
        for m in MODELS_7:
            ra = by_key.get((pid, m, "ann_36"))
            rb = by_key.get((pid, m, "ann_31p"))
            if not (ra and rb):
                continue
            ma = {x["h_idx"]: int(x["grade"]) for x in ra["human_matches"]}
            mb = {x["h_idx"]: int(x["grade"]) for x in rb["human_matches"]}
            for i in range(1, nh + 1):
                ga = ma.get(i, 0)
                gb = mb.get(i, 0)
                g_a_all.append(ga)
                g_b_all.append(gb)
                bin_a_all.append(1 if ga == 2 else 0)
                bin_b_all.append(1 if gb == 2 else 0)

    kappa_exact = float(cohen_kappa_score(bin_a_all, bin_b_all))
    kappa_quad = float(cohen_kappa_score(g_a_all, g_b_all, weights="quadratic"))
    raw_agree_exact = float(np.mean(np.array(bin_a_all) == np.array(bin_b_all)))

    print("\n================ SPECIFIC-DEFECT ALIGNMENT SUMMARY (COHORT B, n=20) ================")
    print(f"Total human-weakness x model pairs graded by BOTH annotators: {len(g_a_all)}")
    print(f"Inter-annotator exact-defect agreement: {100*raw_agree_exact:.1f}%, Cohen's kappa (exact=2)={kappa_exact:.3f}, Quadratic weighted kappa (0/1/2)={kappa_quad:.3f}")

    summary = {
        "n_items": len(g_a_all),
        "raw_agreement_exact": round(raw_agree_exact, 4),
        "cohen_kappa_exact": round(kappa_exact, 4),
        "cohen_kappa_quadratic": round(kappa_quad, 4),
        "total_cost_usd": round(sum(float(r.get("cost_usd") or 0.0) for r in rows), 4),
        "by_subcohort": {},
    }

    for sc_name, sc_filter in [
        ("B_all_20", lambda p: True),
        ("B1_pre_chatgpt_10", lambda p: p.startswith("B1_")),
        ("B2_iclr2025_10", lambda p: p.startswith("B2_")),
    ]:
        sc_papers = [p for p in papers if sc_filter(p)]
        print(f"\n--- {sc_name} (n={len(sc_papers)} papers) ---")
        summary["by_subcohort"][sc_name] = {}
        for m in MODELS_7:
            rec_a, rec_b, rec_both, rec_any, topic_or_exact = [], [], [], [], []
            prec_a, prec_b, prec_both = [], [], []
            for pid in sc_papers:
                nh = len(human_by_paper[pid])
                na = len(ai_by_pm.get((pid, m), []))
                ra = by_key.get((pid, m, "ann_36"))
                rb = by_key.get((pid, m, "ann_31p"))
                if not (ra and rb) or nh == 0:
                    continue
                ma = {x["h_idx"]: int(x["grade"]) for x in ra["human_matches"]}
                mb = {x["h_idx"]: int(x["grade"]) for x in rb["human_matches"]}
                rec_a.append(sum(1 for i in range(1, nh + 1) if ma.get(i, 0) == 2) / nh)
                rec_b.append(sum(1 for i in range(1, nh + 1) if mb.get(i, 0) == 2) / nh)
                rec_both.append(sum(1 for i in range(1, nh + 1) if ma.get(i, 0) == 2 and mb.get(i, 0) == 2) / nh)
                rec_any.append(sum(1 for i in range(1, nh + 1) if ma.get(i, 0) == 2 or mb.get(i, 0) == 2) / nh)
                topic_or_exact.append(sum(1 for i in range(1, nh + 1) if ma.get(i, 0) >= 1 and mb.get(i, 0) >= 1) / nh)
                if na > 0:
                    sa = {int(x) for x in ra.get("matched_ai_indices", []) if 1 <= int(x) <= na}
                    sb = {int(x) for x in rb.get("matched_ai_indices", []) if 1 <= int(x) <= na}
                    prec_a.append(len(sa) / na)
                    prec_b.append(len(sb) / na)
                    prec_both.append(len(sa & sb) / na)

            mean_rec = 0.5 * (float(np.mean(rec_a)) + float(np.mean(rec_b)))
            mean_prec = 0.5 * (float(np.mean(prec_a)) + float(np.mean(prec_b))) if prec_a else 0.0
            f1_mean = (2 * mean_rec * mean_prec / (mean_rec + mean_prec)) if (mean_rec + mean_prec) > 0 else 0.0
            rec_cons = float(np.mean(rec_both))
            prec_cons = float(np.mean(prec_both)) if prec_both else 0.0
            f1_cons = (2 * rec_cons * prec_cons / (rec_cons + prec_cons)) if (rec_cons + prec_cons) > 0 else 0.0

            summary["by_subcohort"][sc_name][m] = {
                "recall_ann36": round(float(np.mean(rec_a)), 4),
                "recall_ann31p": round(float(np.mean(rec_b)), 4),
                "recall_mean": round(mean_rec, 4),
                "recall_strict_consensus": round(rec_cons, 4),
                "recall_topic_or_exact_consensus": round(float(np.mean(topic_or_exact)), 4),
                "precision_mean": round(mean_prec, 4),
                "precision_strict_consensus": round(prec_cons, 4),
                "f1_mean": round(f1_mean, 4),
                "f1_strict_consensus": round(f1_cons, 4),
            }
            print(
                f"  {m:24s} | ExactRec(3.6/3.1p/Mean/Both): "
                f"{100*np.mean(rec_a):4.1f}%/{100*np.mean(rec_b):4.1f}%/{100*mean_rec:4.1f}%/{100*rec_cons:4.1f}% "
                f"| ExactPrec(Mean/Both): {100*mean_prec:4.1f}%/{100*prec_cons:4.1f}% "
                f"| Topic+Exact(Both): {100*np.mean(topic_or_exact):4.1f}%"
            )

    SUM_OUT.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved {SUM_OUT} (total cost=${summary['total_cost_usd']:.4f})")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--summarize-only", action="store_true")
    args = ap.parse_args()

    corpus = {p["paper_id"]: p for p in [json.loads(l) for l in CORPUS_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]}
    human_by_paper, ai_by_pm = load_weakness_lists()

    if args.summarize_only:
        summarize(human_by_paper, ai_by_pm)
        return

    done, prev_cost = load_done()
    jobs = []
    for pid in sorted(human_by_paper.keys()):
        for m in MODELS_7:
            for ann_id, ann_model in ANNOTATORS:
                if (pid, m, ann_id) not in done:
                    jobs.append((pid, m, ann_id, ann_model))

    print(f"Blind Defect-Level Matching (Cohort B): total={len(human_by_paper)*len(MODELS_7)*len(ANNOTATORS)}, done={len(done)}, todo={len(jobs)}, prev_cost=${prev_cost:.3f}", flush=True)

    ok = err = 0
    cost = 0.0

    def _run(job):
        nonlocal ok, err, cost
        pid, cand_m, ann_id, ann_model = job
        h_list = human_by_paper[pid]
        a_list = ai_by_pm.get((pid, cand_m), [])
        h_txt = "\n".join(f"H{i+1}: [{w['aspect']}] {w['claim']}" for i, w in enumerate(h_list))
        a_txt = "\n".join(f"A{i+1}: [{w['aspect']}] {w['claim']}" for i, w in enumerate(a_list)) if a_list else "(No weaknesses listed)"
        user_p = (
            f"PAPER TITLE: {corpus[pid]['title']}\n\n"
            f"--- HUMAN REVIEWER WEAKNESSES ({len(h_list)} items) ---\n{h_txt}\n\n"
            f"--- CANDIDATE ANONYMIZED REVIEWER WEAKNESSES ({len(a_list)} items) ---\n{a_txt}\n\n"
            f"Grade every H1..H{len(h_list)} strictly on 0/1/2 and list matched_ai_indices (grade==2 only)."
        )
        try:
            res = call_gemini_json(
                model_id=ann_model,
                system_prompt=SYS_PROMPT,
                user_prompt=user_p,
                temperature=0.0,
                max_output_tokens=8192,
            )
            obj = res["parsed"]
            hm = obj.get("human_matches", [])
            if len(hm) < len(h_list) * 0.8:
                raise ValueError(f"Incomplete human_matches: {len(hm)} vs {len(h_list)}")
            rec = {
                "paper_id": pid,
                "candidate_model": cand_m,
                "annotator_id": ann_id,
                "annotator_model": ann_model,
                "n_human": len(h_list),
                "n_ai": len(a_list),
                "human_matches": hm,
                "matched_ai_indices": obj.get("matched_ai_indices", []),
                "cost_usd": res["cost_usd"],
            }
            with LOCK:
                with RAW_OUT.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                ok += 1
                cost += float(res["cost_usd"] or 0.0)
                if ok % 28 == 0 or ok == len(jobs):
                    print(f"  [defect_match] {ok}/{len(jobs)} ok, {err} err | batch_cost=${cost:.4f}", flush=True)
        except Exception as e:
            with LOCK:
                err += 1
                print(f"  ERROR {pid} | {cand_m} | {ann_id}: {str(e)[:120]}", flush=True)

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for fut in as_completed([ex.submit(_run, j) for j in jobs]):
            fut.result()
    print(f"Finished Defect-Level Matching: ok={ok}, err={err}, batch_cost=${cost:.4f}", flush=True)
    summarize(human_by_paper, ai_by_pm)


if __name__ == "__main__":
    main()
