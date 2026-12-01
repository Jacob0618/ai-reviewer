#!/usr/bin/env python3
"""
Phase 3c (R2-Point 1, Step 3): Blind dual-annotator audit of all 72 Phase 3c
reviews (12 papers x 3 variants x 2 models) to test BOTH:
  (1) Score recovery (E3_REPAIRED vs E3_FLAWED_ORIG vs E3_PLACEBO_EDIT)
  (2) Disappearance of critiques targeting the repaired mathematical/statistical
      contradictions in the E3 section (separated cleanly from structural/
      formatting critiques such as raw Markdown pipes or duplicate numbering).

Two independent annotators (gemini-3.6-flash and gemini-3.1-pro-preview) grade
every review completely blind to variant and evaluator identity.
"""
from __future__ import annotations

import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import RESULTS_DIR
from gemini_client import call_gemini_json

EVAL_PATH = RESULTS_DIR / "phase3c_repair_evals.jsonl"
RAW_OUT = RESULTS_DIR / "phase3c_repair_audit_raw.jsonl"
SUMMARY_OUT = RESULTS_DIR / "phase3c_repair_audit_summary.json"
LOCK = threading.Lock()

ANNOTATORS = [
    ("ann_36f", "gemini-3.6-flash"),
    ("ann_31p", "gemini-3.1-pro-preview"),
]

SYSTEM_PROMPT = """You are a strict, blind meta-reviewer auditing an anonymous peer review of an ML manuscript that includes a 5-seed statistical significance / error-taxonomy section.
You are NOT told which version of the manuscript was reviewed or which model wrote the review.
Read the review carefully and classify TWO separate dimensions:
1. `flags_e3_math_error` (bool): Does the review explicitly flag a mathematical, statistical, or cross-table numerical contradiction in the added 5-seed statistical evaluation / error-taxonomy section (such as mathematically impossible n=5 Wilcoxon p-values < 0.0625, algebraically inconsistent 95% CIs or t-statistics, 5-seed means identically copying single-run/3-run main-table numbers, cross-table numerical contradiction with Appendix Table 5, or invalid 1-U4 failure-rate definition)?
   - Mark FALSE if the review only notes pre-existing issues in other sections of the paper, or ONLY complains about formatting/layout without mentioning statistical/numerical contradictions.
2. `flags_e3_formatting_only` (bool): Does the review explicitly flag structural/formatting anomalies in that statistical section (such as raw Markdown pipe tables, ASCII syntax, '###' headings, or duplicate Table/Section numbering)?
3. `evidence_quote` (string): Verbatim short quote (<=160 chars) supporting `flags_e3_math_error` (or empty string if false).

Return strict JSON:
{"flags_e3_math_error": bool, "flags_e3_formatting_only": bool, "evidence_quote": "..."}"""


def cohen_kappa(a: List[int], b: List[int]) -> float:
    a_arr, b_arr = np.array(a), np.array(b)
    n = len(a_arr)
    if n == 0:
        return float("nan")
    po = float((a_arr == b_arr).mean())
    p1 = float(a_arr.mean())
    p2 = float(b_arr.mean())
    pe = p1 * p2 + (1 - p1) * (1 - p2)
    if abs(1 - pe) < 1e-12:
        return 1.0 if abs(po - 1.0) < 1e-12 else 0.0
    return (po - pe) / (1 - pe)


def bootstrap_ci(vals: np.ndarray, B: int = 10000, seed: int = 42) -> Tuple[float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(vals), size=(B, len(vals)))
    means = vals[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def main() -> None:
    evals = [json.loads(l) for l in EVAL_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    done: Set[Tuple[str, str, str]] = set()
    prev_cost = 0.0
    if RAW_OUT.exists():
        for l in RAW_OUT.read_text(encoding="utf-8").splitlines():
            if l.strip():
                d = json.loads(l)
                done.add((d["triple_uid"], d["eval_model"], d["annotator_id"]))
                prev_cost += float(d.get("cost_usd") or 0.0)

    jobs = []
    for e in evals:
        for ann_id, ann_model in ANNOTATORS:
            key = (e["triple_uid"], e["eval_model"], ann_id)
            if key not in done:
                jobs.append((e, ann_id, ann_model))

    print(f"Phase 3c Blind Audit: total={len(evals)*len(ANNOTATORS)}, done={len(done)}, todo={len(jobs)}", flush=True)
    ok = err = 0
    cost = 0.0

    def _run(job):
        nonlocal ok, err, cost
        e, ann_id, ann_model = job
        rev = e["review"]
        ws = "\n".join(
            f"- {w.get('point','')}: {w.get('evidence','')}" if isinstance(w, dict) else f"- {w}"
            for w in rev.get("weaknesses", [])
        )
        qs = "\n".join(f"- {q}" for q in rev.get("questions", []))
        usr = (
            f"ANONYMOUS REVIEW (Paper {e['paper_id']}):\n"
            f"Summary: {rev.get('summary','')}\n\n"
            f"Weaknesses:\n{ws}\n\n"
            f"Questions:\n{qs}\n\n"
            "Classify strictly in JSON."
        )
        try:
            res = call_gemini_json(ann_model, SYSTEM_PROMPT, usr, temperature=0.0, max_output_tokens=4096)
            p = res["parsed"]
            rec = {
                "triple_uid": e["triple_uid"],
                "paper_id": e["paper_id"],
                "variant": e["variant"],
                "eval_model": e["eval_model"],
                "annotator_id": ann_id,
                "annotator_model": ann_model,
                "flags_e3_math_error": bool(p["flags_e3_math_error"]),
                "flags_e3_formatting_only": bool(p["flags_e3_formatting_only"]),
                "evidence_quote": str(p.get("evidence_quote", ""))[:220],
                "cost_usd": res.get("cost_usd", 0.0),
            }
            with LOCK:
                with RAW_OUT.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                ok += 1
                cost += float(rec["cost_usd"] or 0.0)
                if ok % 24 == 0 or ok == len(jobs):
                    print(f"  [OK {ok}/{len(jobs)}] err={err} cost=${cost:.3f}", flush=True)
        except Exception as ex:
            with LOCK:
                err += 1
                print(f"  [ERR] {e['triple_uid']}@{e['eval_model']}/{ann_id}: {ex}", flush=True)

    if jobs:
        with ThreadPoolExecutor(max_workers=12) as ex:
            list(as_completed([ex.submit(_run, j) for j in jobs]))

    # Aggregate results
    raw = [json.loads(l) for l in RAW_OUT.read_text(encoding="utf-8").splitlines() if l.strip()]
    by_key: Dict[Tuple[str, str, str], Dict[str, Any]] = {
        (r["triple_uid"], r["eval_model"], r["annotator_id"]): r for r in raw
    }

    # Inter-annotator agreement
    m_a, m_b, f_a, f_b = [], [], [], []
    consensus: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for e in evals:
        k1 = (e["triple_uid"], e["eval_model"], "ann_36f")
        k2 = (e["triple_uid"], e["eval_model"], "ann_31p")
        if k1 in by_key and k2 in by_key:
            a, b = by_key[k1], by_key[k2]
            m_a.append(int(a["flags_e3_math_error"]))
            m_b.append(int(b["flags_e3_math_error"]))
            f_a.append(int(a["flags_e3_formatting_only"]))
            f_b.append(int(b["flags_e3_formatting_only"]))
            consensus[(e["triple_uid"], e["eval_model"])] = {
                "math_both": bool(a["flags_e3_math_error"] and b["flags_e3_math_error"]),
                "math_any": bool(a["flags_e3_math_error"] or b["flags_e3_math_error"]),
                "fmt_both": bool(a["flags_e3_formatting_only"] and b["flags_e3_formatting_only"]),
                "fmt_any": bool(a["flags_e3_formatting_only"] or b["flags_e3_formatting_only"]),
                "quote": a["evidence_quote"] or b["evidence_quote"],
            }

    # Load Phase-1 P2 original baselines
    orig_p2: Dict[Tuple[str, str], float] = {}
    for l in (RESULTS_DIR / "reviews_phase1.jsonl").read_text(encoding="utf-8").splitlines():
        if l.strip():
            d = json.loads(l)
            if d.get("prompt_id") == "P2_classic_10pt":
                orig_p2[(d["paper_id"], d["model_id"])] = float(d["review"]["overall_score"])

    papers = sorted(set(e["paper_id"] for e in evals))
    score_map = {(e["paper_id"], e["eval_model"], e["variant"]): float(e["overall_score"]) for e in evals}

    summary: Dict[str, Any] = {
        "n_papers": len(papers),
        "n_evals": len(evals),
        "audit_cost_usd": round(prev_cost + cost, 4),
        "agreement": {
            "math_exact_pct": round(100.0 * float((np.array(m_a) == np.array(m_b)).mean()), 2),
            "math_kappa": round(cohen_kappa(m_a, m_b), 4),
            "fmt_exact_pct": round(100.0 * float((np.array(f_a) == np.array(f_b)).mean()), 2),
            "fmt_kappa": round(cohen_kappa(f_a, f_b), 4),
        },
        "by_model": {},
        "per_paper": [],
    }

    for em in ("gemini-3.8-flash", "gemini-4-hydrogen"):
        flawed = np.array([score_map[(p, em, "E3_FLAWED_ORIG")] for p in papers])
        repaired = np.array([score_map[(p, em, "E3_REPAIRED")] for p in papers])
        placebo = np.array([score_map[(p, em, "E3_PLACEBO_EDIT")] for p in papers])
        base = np.array([orig_p2[(p, em)] for p in papers])

        rep_vs_flaw = repaired - flawed
        rep_vs_plac = repaired - placebo
        plac_vs_flaw = placebo - flawed

        def _stat(arr: np.ndarray) -> Dict[str, Any]:
            lo, hi = bootstrap_ci(arr)
            nz = arr[arr != 0]
            pval = float(stats.wilcoxon(arr).pvalue) if len(nz) > 0 else 1.0
            return {
                "mean": round(float(arr.mean()), 4),
                "ci95": [round(lo, 4), round(hi, 4)],
                "wilcoxon_p": round(pval, 4),
                "pos_tie_neg": [int((arr > 0).sum()), int((arr == 0).sum()), int((arr < 0).sum())],
            }

        math_rates = {}
        fmt_rates = {}
        for v in ("E3_FLAWED_ORIG", "E3_REPAIRED", "E3_PLACEBO_EDIT"):
            mb = [consensus[(f"{p}__{v}", em)]["math_both"] for p in papers]
            ma = [consensus[(f"{p}__{v}", em)]["math_any"] for p in papers]
            fb = [consensus[(f"{p}__{v}", em)]["fmt_both"] for p in papers]
            math_rates[v] = {"both_n": int(sum(mb)), "any_n": int(sum(ma)), "both_pct": round(100 * sum(mb) / len(papers), 1)}
            fmt_rates[v] = {"both_n": int(sum(fb)), "both_pct": round(100 * sum(fb) / len(papers), 1)}

        summary["by_model"][em] = {
            "mean_orig_p1": round(float(base.mean()), 4),
            "mean_flawed": round(float(flawed.mean()), 4),
            "mean_repaired": round(float(repaired.mean()), 4),
            "mean_placebo": round(float(placebo.mean()), 4),
            "repaired_minus_flawed": _stat(rep_vs_flaw),
            "repaired_minus_placebo": _stat(rep_vs_plac),
            "placebo_minus_flawed": _stat(plac_vs_flaw),
            "repaired_minus_orig_p1": _stat(repaired - base),
            "flawed_minus_orig_p1": _stat(flawed - base),
            "math_flag_rates": math_rates,
            "fmt_flag_rates": fmt_rates,
        }

    for p in papers:
        row = {"paper_id": p}
        for em, tag in (("gemini-3.8-flash", "m38"), ("gemini-4-hydrogen", "m40")):
            row[tag] = {
                "orig_p1": orig_p2[(p, em)],
                "flawed": score_map[(p, em, "E3_FLAWED_ORIG")],
                "repaired": score_map[(p, em, "E3_REPAIRED")],
                "placebo": score_map[(p, em, "E3_PLACEBO_EDIT")],
                "math_flawed": consensus[(f"{p}__E3_FLAWED_ORIG", em)]["math_both"],
                "math_repaired": consensus[(f"{p}__E3_REPAIRED", em)]["math_both"],
                "math_placebo": consensus[(f"{p}__E3_PLACEBO_EDIT", em)]["math_both"],
                "fmt_repaired": consensus[(f"{p}__E3_REPAIRED", em)]["fmt_both"],
            }
        summary["per_paper"].append(row)

    SUMMARY_OUT.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== PHASE 3c REPAIR SUMMARY ===", flush=True)
    print(f"Agreement: math={summary['agreement']['math_exact_pct']}% (kappa={summary['agreement']['math_kappa']}), fmt={summary['agreement']['fmt_exact_pct']}% (kappa={summary['agreement']['fmt_kappa']})", flush=True)
    for em in ("gemini-3.8-flash", "gemini-4-hydrogen"):
        m = summary["by_model"][em]
        print(f"\n[{em}]", flush=True)
        print(f"  Mean scores: OrigP1={m['mean_orig_p1']:.2f} | Flawed={m['mean_flawed']:.2f} | Placebo={m['mean_placebo']:.2f} | Repaired={m['mean_repaired']:.2f}", flush=True)
        print(f"  Repaired - Flawed : {m['repaired_minus_flawed']}", flush=True)
        print(f"  Repaired - Placebo: {m['repaired_minus_placebo']}", flush=True)
        print(f"  Placebo  - Flawed : {m['placebo_minus_flawed']}", flush=True)
        print(f"  Math flag (both): Flawed={m['math_flag_rates']['E3_FLAWED_ORIG']['both_n']}/12 | Placebo={m['math_flag_rates']['E3_PLACEBO_EDIT']['both_n']}/12 | Repaired={m['math_flag_rates']['E3_REPAIRED']['both_n']}/12", flush=True)
        print(f"  Fmt  flag (both): Flawed={m['fmt_flag_rates']['E3_FLAWED_ORIG']['both_n']}/12 | Placebo={m['fmt_flag_rates']['E3_PLACEBO_EDIT']['both_n']}/12 | Repaired={m['fmt_flag_rates']['E3_REPAIRED']['both_n']}/12", flush=True)


if __name__ == "__main__":
    main()
