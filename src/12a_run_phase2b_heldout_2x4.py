#!/usr/bin/env python3
"""
Phase 2b (R2-Point 3): Independent Held-Out 2x4 Cross-Evaluator Validation
with Generic-Polish Control, Same-Round Original Re-Evaluation, and TOST Equivalence.

Selects 12 BRAND-NEW held-out papers (H2: 6 Cohort A + 3 Cohort B2 + 3 Cohort C)
disjoint from BOTH Phase 2/3a/3b AND Phase 3d (H1).
Fixed editor: gemini-3.6-flash (identical to Phase 2).
Four versions per paper:
  - V0_ORIG           : Unedited original manuscript (re-evaluated in the SAME round!)
  - V1_GENERIC_POLISH : Fixed editor given generic clarity/presentation polish instructions (no review)
  - V2_GUIDED_38      : Fixed editor guided by gemini-3.8-flash Phase-1 P2 review
  - V3_GUIDED_40      : Fixed editor guided by gemini-4-hydrogen Phase-1 P2 review
Evaluators: gemini-3.8-flash & gemini-4-hydrogen (12 x 4 x 2 = 96 shuffled blind calls).
Computes Evaluator FE vs Source FE, net-of-polish gains, paired bootstrap 95% CIs,
and Two One-Sided Tests (TOST) equivalence at pre-specified thresholds delta = +/-0.50 and +/-0.25.
"""
from __future__ import annotations

import json
import random
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from importlib.machinery import SourceFileLoader
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import CORPUS_PATH, DATA_DIR, MODELS, RESULTS_DIR, TEXTS_DIR
from gemini_client import call_gemini_json
from prompts import PROMPTS, build_user_prompt

_p2 = SourceFileLoader("p2_gen", str(Path(__file__).resolve().parent / "05a_generate_revisions.py")).load_module()

OUT_DIR = DATA_DIR / "revisions_phase2b_heldout"
OUT_DIR.mkdir(parents=True, exist_ok=True)
REV_META_PATH = RESULTS_DIR / "phase2b_heldout_revisions.jsonl"
EVAL_PATH = RESULTS_DIR / "phase2b_heldout_evals.jsonl"
SUMMARY_PATH = RESULTS_DIR / "phase2b_heldout_summary.json"
LOCK = threading.Lock()

EDITOR_MODEL = "gemini-3.6-flash"
EVAL_MODELS = ["gemini-3.8-flash", "gemini-4-hydrogen"]
PROMPT_ID = "P2_classic_10pt"

# 12 brand-new held-out papers (H2), ZERO overlap with Phase 2/3a/3b AND ZERO overlap with H1!
HELDOUT_H2 = [
    "A_09_1GmrN1BNkD",
    "A_10_29Nu9jOmDL",
    "A_14_1fzQJPPIsk",
    "A_15_0wxVjYBjTs",
    "A_16_2FrAxiYgNM",
    "A_18_29jmwOC9Gk",
    "B2_07_EjCrfVFZTx",
    "B2_08_aAxzDb0nlO",
    "B2_09_G1n50BMqzm",
    "C_06_2611_26336",
    "C_07_2611_26629",
    "C_08_2611_26627",
]

GENERIC_POLISH_GUIDANCE = """GENERAL EDITORIAL POLISH INSTRUCTIONS (NO REVIEWER FEEDBACK):
Perform a thorough, neutral, domain-general academic copy-editing and presentation polish of the manuscript without inventing any new empirical results, experiments, or theorems:
1. Sharpen the Abstract for conciseness, clarity, and clear statement of scope.
2. Clarify the paper's stated contributions and narrative positioning relative to existing literature already mentioned in the text.
3. Improve clarity of notation, definitions, and algorithmic exposition in the method section.
4. Clarify presentation of the existing experimental setup, evaluation metrics, and reported tables.
5. Polish the discussion of limitations and reproducibility details already implied by the manuscript."""


def bootstrap_ci(arr: np.ndarray, B: int = 10000, seed: int = 42) -> Tuple[float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(B, len(arr)))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def tost_paired(diff: np.ndarray, delta: float) -> Dict[str, Any]:
    """Two One-Sided Tests (TOST) for paired equivalence within [-delta, +delta]."""
    n = len(diff)
    m = float(diff.mean())
    sd = float(diff.std(ddof=1))
    se = sd / np.sqrt(n) if sd > 0 else 1e-9
    df = n - 1
    # H01: mu <= -delta -> t1 = (m - (-delta)) / se, upper-tail p1
    t1 = (m + delta) / se
    p1 = float(stats.t.sf(t1, df=df))
    # H02: mu >= +delta -> t2 = (m - delta) / se, lower-tail p2
    t2 = (m - delta) / se
    p2 = float(stats.t.cdf(t2, df=df))
    p_tost = max(p1, p2)
    # 90% CI for TOST equivalence
    t90 = float(stats.t.ppf(0.95, df=df))
    ci90 = [round(m - t90 * se, 4), round(m + t90 * se, 4)]
    return {
        "delta": delta,
        "mean_diff": round(m, 4),
        "se": round(se, 4),
        "ci90": ci90,
        "p_tost": round(p_tost, 4),
        "equivalent_at_05": bool(p_tost < 0.05),
    }


def main() -> None:
    corpus = {
        p["paper_id"]: p
        for p in [json.loads(l) for l in CORPUS_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    }
    # Assert strict disjointness
    p2_used = {json.loads(l)["paper_id"] for l in (RESULTS_DIR / "phase2_revisions.jsonl").read_text().splitlines() if l.strip()}
    h1_used = {
        "A_01_3GvThWswFd", "A_02_1YLDlrCVvr", "A_03_1LQg9N8lly", "A_04_2FaHRono5T",
        "A_05_1MI7X0ZL2J", "A_06_12nS7mYinw", "B2_02_s15HrqCqbr", "B2_03_7BQkXXM8Fy",
        "B2_06_TqYjhJrp9m", "C_02_2611_25000", "C_03_2611_25001", "C_05_2611_26427",
    }
    for pid in HELDOUT_H2:
        assert pid not in p2_used and pid not in h1_used, f"Overlap on {pid}"

    p1_revs = {
        (r["paper_id"], r["model_id"]): r
        for r in [json.loads(l) for l in (RESULTS_DIR / "reviews_phase1.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        if r["prompt_id"] == PROMPT_ID
    }

    # --- STEP 1: Generate 36 fixed-editor revisions (3 per paper) ---
    done_rev: Set[str] = set()
    rev_prev_cost = 0.0
    if REV_META_PATH.exists():
        for l in REV_META_PATH.read_text(encoding="utf-8").splitlines():
            if l.strip():
                d = json.loads(l)
                done_rev.add(d["rev_uid"])
                rev_prev_cost += float(d.get("cost_usd") or 0.0)

    rev_jobs = []
    for pid in HELDOUT_H2:
        for cond in ("V1_GENERIC_POLISH", "V2_GUIDED_38", "V3_GUIDED_40"):
            uid = f"{pid}__{cond}"
            if uid not in done_rev:
                rev_jobs.append((pid, cond, uid))

    print(f"Phase 2b Revisions (editor={EDITOR_MODEL}): total=36, done={len(done_rev)}, todo={len(rev_jobs)}", flush=True)
    rev_cost = 0.0
    rev_ok = rev_err = 0

    def _edit(job):
        nonlocal rev_cost, rev_ok, rev_err
        pid, cond, uid = job
        orig_txt = (TEXTS_DIR / f"{pid}.txt").read_text(encoding="utf-8")
        if cond == "V1_GENERIC_POLISH":
            guidance = GENERIC_POLISH_GUIDANCE
        elif cond == "V2_GUIDED_38":
            guidance = _p2.format_review_guidance(p1_revs[(pid, "gemini-3.8-flash")])
        else:
            guidance = _p2.format_review_guidance(p1_revs[(pid, "gemini-4-hydrogen")])

        usr_p = (
            f"PAPER TITLE: {corpus[pid]['title']}\n\n"
            f"{guidance}\n\n"
            f"ORIGINAL MANUSCRIPT:\n{orig_txt}\n\n"
            "Return ONLY the 5-key JSON revision object."
        )
        try:
            res = call_gemini_json(EDITOR_MODEL, _p2.SYSTEM_PROMPT, usr_p, temperature=0.0, max_output_tokens=10000)
            patch = res["parsed"]
            new_txt = _p2.splice_revision(orig_txt, patch)
            (OUT_DIR / f"{uid}.txt").write_text(new_txt, encoding="utf-8")
            add_words = sum(len(str(patch.get(k, "")).split()) for k in (
                "revised_abstract", "contributions_and_positioning",
                "method_and_theory_clarification", "experimental_protocol_and_analysis",
                "limitations_and_consistency_notes"
            ))
            rec = {
                "rev_uid": uid,
                "paper_id": pid,
                "cohort": corpus[pid]["cohort"],
                "cond_id": cond,
                "editor_model": EDITOR_MODEL,
                "added_words": add_words,
                "cost_usd": res.get("cost_usd", 0.0),
            }
            with LOCK:
                with REV_META_PATH.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                rev_ok += 1
                rev_cost += float(rec["cost_usd"] or 0.0)
                if rev_ok % 9 == 0 or rev_ok == len(rev_jobs):
                    print(f"  [REV OK {rev_ok}/{len(rev_jobs)}] err={rev_err} cost=${rev_cost:.3f}", flush=True)
        except Exception as e:
            with LOCK:
                rev_err += 1
                print(f"  [REV ERR] {uid}: {e}", flush=True)

    if rev_jobs:
        with ThreadPoolExecutor(max_workers=12) as ex:
            list(as_completed([ex.submit(_edit, j) for j in rev_jobs]))

    # Save V0_ORIG copies so all 4 versions live uniformly in OUT_DIR
    for pid in HELDOUT_H2:
        dst = OUT_DIR / f"{pid}__V0_ORIG.txt"
        if not dst.exists():
            dst.write_text((TEXTS_DIR / f"{pid}.txt").read_text(encoding="utf-8"), encoding="utf-8")

    # --- STEP 2: Same-round shuffled blind eval of all 4 versions x 2 evaluators (96 calls) ---
    done_ev: Set[Tuple[str, str]] = set()
    ev_prev_cost = 0.0
    if EVAL_PATH.exists():
        for l in EVAL_PATH.read_text(encoding="utf-8").splitlines():
            if l.strip():
                d = json.loads(l)
                done_ev.add((d["rev_uid"], d["eval_model"]))
                ev_prev_cost += float(d.get("cost_usd") or 0.0)

    ev_jobs = []
    for pid in HELDOUT_H2:
        for cond in ("V0_ORIG", "V1_GENERIC_POLISH", "V2_GUIDED_38", "V3_GUIDED_40"):
            uid = f"{pid}__{cond}"
            for em in EVAL_MODELS:
                if (uid, em) not in done_ev:
                    ev_jobs.append((pid, cond, uid, em))

    random.Random(20261124).shuffle(ev_jobs)
    print(f"Phase 2b Same-Round Evals: total=96, done={len(done_ev)}, todo={len(ev_jobs)}", flush=True)

    model_info = {m["id"]: m for m in MODELS}
    prompt_cfg = PROMPTS[PROMPT_ID]
    ev_ok = ev_err = 0
    ev_cost = 0.0

    def _eval(job):
        nonlocal ev_ok, ev_err, ev_cost
        pid, cond, uid, em = job
        max_tok = 14000 if em == "gemini-4-hydrogen" else 8192
        try:
            txt = (OUT_DIR / f"{uid}.txt").read_text(encoding="utf-8")
            user_prompt = build_user_prompt(corpus[pid]["title"], txt)
            res = call_gemini_json(em, prompt_cfg["system"], user_prompt, temperature=0.0, max_output_tokens=max_tok)
            obj = res["parsed"]
            oa = float(obj["overall_score"])
            if not (1 <= oa <= 10):
                raise ValueError(f"Invalid score {oa}")
            rec = {
                "rev_uid": uid,
                "paper_id": pid,
                "cohort": corpus[pid]["cohort"],
                "cond_id": cond,
                "eval_model": em,
                "eval_label": model_info[em]["label"],
                "eval_gen": model_info[em]["gen"],
                "prompt_id": PROMPT_ID,
                "overall_score": oa,
                "soundness": obj.get("soundness"),
                "presentation": obj.get("presentation"),
                "contribution": obj.get("contribution"),
                "confidence": obj.get("confidence"),
                "cost_usd": res.get("cost_usd", 0.0),
                "review": obj,
            }
            with LOCK:
                with EVAL_PATH.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                ev_ok += 1
                ev_cost += float(rec["cost_usd"] or 0.0)
                if ev_ok % 12 == 0 or ev_ok == len(ev_jobs):
                    print(f"  [EVAL OK {ev_ok}/{len(ev_jobs)}] err={ev_err} cost=${ev_cost:.3f}", flush=True)
        except Exception as e:
            with LOCK:
                ev_err += 1
                print(f"  [EVAL ERR] {uid}@{em}: {e}", flush=True)

    if ev_jobs:
        with ThreadPoolExecutor(max_workers=12) as ex:
            list(as_completed([ex.submit(_eval, j) for j in ev_jobs]))

    # --- STEP 3: Statistical Analysis + TOST Equivalence ---
    evals = [json.loads(l) for l in EVAL_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    if len(evals) < 96:
        print(f"WARNING: Only {len(evals)}/96 evals completed; rerun script to finish.", flush=True)
        return

    smap = {(e["paper_id"], e["eval_model"], e["cond_id"]): float(e["overall_score"]) for e in evals}

    def _desc(arr: np.ndarray) -> Dict[str, Any]:
        lo, hi = bootstrap_ci(arr)
        nz = arr[arr != 0]
        p = float(stats.wilcoxon(arr).pvalue) if len(nz) > 0 else 1.0
        return {
            "mean": round(float(arr.mean()), 4),
            "ci95": [round(lo, 4), round(hi, 4)],
            "wilcoxon_p": round(p, 4),
            "pos_tie_neg": [int((arr > 0).sum()), int((arr == 0).sum()), int((arr < 0).sum())],
        }

    summary: Dict[str, Any] = {
        "n_papers": len(HELDOUT_H2),
        "papers": HELDOUT_H2,
        "rev_cost_usd": round(rev_prev_cost + rev_cost, 4),
        "eval_cost_usd": round(ev_prev_cost + ev_cost, 4),
        "by_evaluator": {},
        "comparisons": {},
    }

    gains: Dict[Tuple[str, str], np.ndarray] = {}
    for em in EVAL_MODELS:
        v0 = np.array([smap[(p, em, "V0_ORIG")] for p in HELDOUT_H2])
        v1 = np.array([smap[(p, em, "V1_GENERIC_POLISH")] for p in HELDOUT_H2])
        v2 = np.array([smap[(p, em, "V2_GUIDED_38")] for p in HELDOUT_H2])
        v3 = np.array([smap[(p, em, "V3_GUIDED_40")] for p in HELDOUT_H2])
        g1, g2, g3 = v1 - v0, v2 - v0, v3 - v0
        gains[(em, "V1")] = g1
        gains[(em, "V2")] = g2
        gains[(em, "V3")] = g3

        summary["by_evaluator"][em] = {
            "mean_V0_ORIG": round(float(v0.mean()), 4),
            "mean_V1_POLISH": round(float(v1.mean()), 4),
            "mean_V2_GUIDED_38": round(float(v2.mean()), 4),
            "mean_V3_GUIDED_40": round(float(v3.mean()), 4),
            "gain_V1_POLISH": _desc(g1),
            "gain_V2_GUIDED_38": _desc(g2),
            "gain_V3_GUIDED_40": _desc(g3),
            "net_of_polish_38": _desc(v2 - v1),
            "net_of_polish_40": _desc(v3 - v1),
            "source_diff_40_minus_38": _desc(v3 - v2),
            "tost_40_vs_38_pm050": tost_paired(v3 - v2, 0.50),
            "tost_40_vs_38_pm025": tost_paired(v3 - v2, 0.25),
        }

    # Main Evaluator effect vs Source effect across the 2x2 (Guided_38, Guided_40) x (Eval_38, Eval_40)
    eval_shift_guided = 0.5 * ((gains[("gemini-4-hydrogen", "V2")] - gains[("gemini-3.8-flash", "V2")]) +
                               (gains[("gemini-4-hydrogen", "V3")] - gains[("gemini-3.8-flash", "V3")]))
    source_shift_pooled = 0.5 * ((gains[("gemini-3.8-flash", "V3")] - gains[("gemini-3.8-flash", "V2")]) +
                                 (gains[("gemini-4-hydrogen", "V3")] - gains[("gemini-4-hydrogen", "V2")]))
    eval_shift_polish = gains[("gemini-4-hydrogen", "V1")] - gains[("gemini-3.8-flash", "V1")]

    summary["comparisons"] = {
        "evaluator_effect_40_minus_38_on_guided": _desc(eval_shift_guided),
        "evaluator_effect_40_minus_38_on_polish": _desc(eval_shift_polish),
        "source_effect_40_minus_38_pooled": _desc(source_shift_pooled),
        "tost_pooled_source_pm050": tost_paired(source_shift_pooled, 0.50),
        "tost_pooled_source_pm025": tost_paired(source_shift_pooled, 0.25),
    }

    SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== PHASE 2b HELD-OUT 2x4 SUMMARY ===", flush=True)
    for em in EVAL_MODELS:
        d = summary["by_evaluator"][em]
        print(
            f"  [{em}] Orig={d['mean_V0_ORIG']:.2f} | Polish={d['gain_V1_POLISH']['mean']:+.2f} "
            f"| 3.8-Guided={d['gain_V2_GUIDED_38']['mean']:+.2f} | 4.0-Guided={d['gain_V3_GUIDED_40']['mean']:+.2f} "
            f"| (4.0-3.8 src)={d['source_diff_40_minus_38']['mean']:+.2f} {d['source_diff_40_minus_38']['ci95']} "
            f"| TOST(±0.50) p={d['tost_40_vs_38_pm050']['p_tost']}",
            flush=True,
        )
    c = summary["comparisons"]
    print(f"  Evaluator shift (Gen4 - 3.8 on guided): {c['evaluator_effect_40_minus_38_on_guided']}", flush=True)
    print(f"  Source shift    (Gen4 - 3.8 pooled)   : {c['source_effect_40_minus_38_pooled']}", flush=True)
    print(f"  TOST pooled source ±0.50: {c['tost_pooled_source_pm050']}", flush=True)
    print(f"  TOST pooled source ±0.25: {c['tost_pooled_source_pm025']}", flush=True)


if __name__ == "__main__":
    main()
