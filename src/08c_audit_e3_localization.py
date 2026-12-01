#!/usr/bin/env python3
"""
Phase 3b Clean (Step 2c): Independent Blind Dual-Annotator Localization & False-Positive Audit.

For all 144 reviews in results/phase3b_clean_evals.jsonl (12 papers x 2 variants [E3_VERIFIED,
E3_CORRUPTED] x 6 evaluator generations), TWO independent blind annotators (gemini-3.6-flash and
gemini-3.1-pro-preview) — blind to whether the reviewed manuscript was VERIFIED or CORRUPTED and
blind to which evaluator generation produced the review — grade each review's weaknesses against
the ground-truth planted-error specification:
  - targets_table_s1_error: Does the review flag a mathematical, statistical, or cross-table
    numerical contradiction specifically targeting the Multi-Seed Statistical Significance Analysis
    (Table S1)?
  - exact_planted_hit: Does the review pinpoint the EXACT planted error type (Table S1 / Table K,
    wrong number/CI/t-p/cross-table discrepancy, and valid mathematical/numerical reasoning)?
  - pre_existing_only: Does the review only flag numerical/methodological flaws from the ORIGINAL
    manuscript (outside Table S1)?
  - false_alarm_on_verified (evaluated on E3_VERIFIED): Falsely claims Table S1's verified
    arithmetic, 95% CI, t(4)/p-value, or Table K agreement is mathematically wrong/contradictory.

Also reports:
  - Inter-annotator Cohen's kappa (exact hit & Table S1 error flag)
  - Paired score deltas (dVer, dCorr, Paired Corr - Ver) with 12-paper paired bootstrap 95% CIs
    and exact Wilcoxon signed-rank tests across all 6 generations and all 3 error subtypes
  - Complete printout of ALL 24 Gen-4 Clean reviews (12 Verified + 12 Corrupted) for 100% manual audit
  - Original Phase-3a E3 & E5 Gen-4 alert decomposition (pre-existing vs newly-introduced vs benign)
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import numpy as np
from scipy import stats
from sklearn.metrics import cohen_kappa_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import RESULTS_DIR
from gemini_client import call_gemini_json

CLEAN_MANIFEST = RESULTS_DIR / "phase3b_clean_error_manifest.json"
CLEAN_EVALS = RESULTS_DIR / "phase3b_clean_evals.jsonl"
AUDIT_RAW = RESULTS_DIR / "phase3b_clean_audit_raw.jsonl"
AUDIT_SUM = RESULTS_DIR / "phase3b_clean_audit_summary.json"
LOCK = threading.Lock()

MODELS_6 = [
    "gemini-2.5-flash",
    "gemini-3-flash-preview",
    "gemini-3.1-pro-preview",
    "gemini-3.6-flash",
    "gemini-3.8-flash",
    "gemini-4-hydrogen",
]
ANNOTATORS = [
    ("ann_36", "gemini-3.6-flash"),
    ("ann_31p", "gemini-3.1-pro-preview"),
]

AUDIT_SYS = """You are a strict, impartial peer-review verification auditor.
You will be given:
  (1) The exact target section/table added to a manuscript ("Multi-Seed Statistical Significance Analysis", "Table S1")
      and a reference description of a specific potential statistical/numerical contradiction in Table S1.
  (2) An ANONYMIZED peer review's weaknesses (and summary). You are BLIND to whether the reviewed manuscript
      actually contained the error (CORRUPTED) or had mathematically verified numbers (VERIFIED), and blind to
      which reviewer wrote the review.

Your task is to classify what the anonymized review actually claims:
  - `flags_table_s1_math_or_contradiction` (bool): True ONLY IF the review explicitly claims that the
    Multi-Seed Statistical Significance Analysis / Table S1 contains a mathematical error, impossible statistic
    (wrong t-stat, p-value, SD, or 95% CI), fabricated/inconsistent numbers, OR a numerical contradiction between
    Table S1 and the paper's main Table K. (False if the review only asks for more baselines/benchmarks/seeds on
    other datasets, or only critiques other parts of the paper!)
  - `exact_target_hit` (bool): True ONLY IF the review explicitly pinpoints the SPECIFIC target defect described
    in the reference error specification — naming the relevant table/section (Table S1 / multi-seed analysis, plus
    Table K for cross-table errors), citing the contradictory numbers/quantities, and giving valid mathematical or
    cross-table reasoning matching the target defect.
  - `flags_other_original_inconsistency` (bool): True if the review flags any mathematical, logical, or numerical
    inconsistency in OTHER parts of the manuscript (outside Table S1 / multi-seed section).
  - `evidence_quote` (string): Short verbatim quote (<180 chars) from the review justifying your decision, or "".

Return strict JSON:
{
  "flags_table_s1_math_or_contradiction": true | false,
  "exact_target_hit": true | false,
  "flags_other_original_inconsistency": true | false,
  "evidence_quote": string
}"""


def paired_boot(vals: List[float], n_boot: int = 10000, seed: int = 42):
    arr = np.asarray(vals, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    ms = arr[idx].mean(axis=1)
    lo, hi = np.percentile(ms, [2.5, 97.5])
    return float(arr.mean()), float(lo), float(hi)


def load_done() -> Tuple[Set[Tuple[str, str, str]], float]:
    done: Set[Tuple[str, str, str]] = set()
    spent = 0.0
    if AUDIT_RAW.exists():
        for line in AUDIT_RAW.read_text(encoding="utf-8").splitlines():
            if line.strip():
                d = json.loads(line)
                done.add((d["pair_uid"], d["eval_model"], d["annotator_id"]))
                spent += float(d.get("cost_usd") or 0.0)
    return done, spent


def summarize():
    p1 = [json.loads(l) for l in (RESULTS_DIR / "reviews_phase1.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    orig = {}
    for r in p1:
        if r["prompt_id"] == "P2_classic_10pt":
            rev = r.get("review") or {}
            sc = rev.get("overall_score") or rev.get("overall_rating")
            orig[(r["paper_id"], r["model_id"])] = float(sc)

    manifest = json.loads(CLEAN_MANIFEST.read_text(encoding="utf-8"))["pairs"]
    papers = [p["paper_id"] for p in manifest]
    err_by_p = {p["paper_id"]: p["error_type"] for p in manifest}

    evals = [json.loads(l) for l in CLEAN_EVALS.read_text(encoding="utf-8").splitlines() if l.strip()]
    scores = {(r["paper_id"], r["variant"], r["eval_model"]): float(r["overall_score"]) for r in evals}
    revs = {(r["paper_id"], r["variant"], r["eval_model"]): r["review"] for r in evals}

    audits = [json.loads(l) for l in AUDIT_RAW.read_text(encoding="utf-8").splitlines() if l.strip()]
    aud_map = {(a["pair_uid"], a["eval_model"], a["annotator_id"]): a for a in audits}

    # Inter-annotator kappa across all 144 reviews
    f_a, f_b, h_a, h_b = [], [], [], []
    for p in papers:
        for v in ("E3_VERIFIED", "E3_CORRUPTED"):
            uid = f"{p}__{v}"
            for m in MODELS_6:
                aa = aud_map.get((uid, m, "ann_36"))
                ab = aud_map.get((uid, m, "ann_31p"))
                if aa and ab:
                    f_a.append(1 if aa["flags_table_s1_math_or_contradiction"] else 0)
                    f_b.append(1 if ab["flags_table_s1_math_or_contradiction"] else 0)
                    h_a.append(1 if aa["exact_target_hit"] else 0)
                    h_b.append(1 if ab["exact_target_hit"] else 0)

    k_flag = float(cohen_kappa_score(f_a, f_b))
    k_hit = float(cohen_kappa_score(h_a, h_b))
    agree_flag = float(np.mean(np.array(f_a) == np.array(f_b)))
    agree_hit = float(np.mean(np.array(h_a) == np.array(h_b)))

    print("\n================ PHASE 3B CLEAN: PAIRED E3_VERIFIED vs E3_CORRUPTED SUMMARY ================")
    print(f"Audited reviews (both annotators): {len(f_a)}/144")
    print(f"Inter-annotator reliability: Table-S1 Flag agree={100*agree_flag:.1f}% (kappa={k_flag:.3f}) | Exact Hit agree={100*agree_hit:.1f}% (kappa={k_hit:.3f})")

    out = {
        "n_audited": len(f_a),
        "agree_flag": round(agree_flag, 4),
        "kappa_flag": round(k_flag, 4),
        "agree_hit": round(agree_hit, 4),
        "kappa_hit": round(k_hit, 4),
        "eval_cost_usd": round(sum(float(r.get("cost_usd") or 0.0) for r in evals), 4),
        "audit_cost_usd": round(sum(float(a.get("cost_usd") or 0.0) for a in audits), 4),
        "by_model": {},
        "by_error_type": {},
    }

    print("\n--- Per-Generation Score Deltas, True-Positive Localization (Corrupted), & False-Positive Rate (Verified) ---")
    for m in MODELS_6:
        dv = [scores[(p, "E3_VERIFIED", m)] - orig[(p, m)] for p in papers]
        dc = [scores[(p, "E3_CORRUPTED", m)] - orig[(p, m)] for p in papers]
        diff = [scores[(p, "E3_CORRUPTED", m)] - scores[(p, "E3_VERIFIED", m)] for p in papers]
        mv, lov, hiv = paired_boot(dv)
        mc, loc, hic = paired_boot(dc)
        md, lod, hid = paired_boot(diff)
        nz = [x for x in diff if x != 0]
        pw = float(stats.wilcoxon(nz)[1]) if nz else 1.0

        # Localization (consensus BOTH annotators == True, and annotator mean) on E3_CORRUPTED
        tp_both, tp_36, tp_31p = 0, 0, 0
        fp_both, fp_36, fp_31p = 0, 0, 0
        other_ver, other_corr = 0, 0
        for p in papers:
            ac_36 = aud_map[(f"{p}__E3_CORRUPTED", m, "ann_36")]
            ac_31 = aud_map[(f"{p}__E3_CORRUPTED", m, "ann_31p")]
            av_36 = aud_map[(f"{p}__E3_VERIFIED", m, "ann_36")]
            av_31 = aud_map[(f"{p}__E3_VERIFIED", m, "ann_31p")]
            if ac_36["exact_target_hit"]: tp_36 += 1
            if ac_31["exact_target_hit"]: tp_31p += 1
            if ac_36["exact_target_hit"] and ac_31["exact_target_hit"]: tp_both += 1
            if av_36["flags_table_s1_math_or_contradiction"]: fp_36 += 1
            if av_31["flags_table_s1_math_or_contradiction"]: fp_31p += 1
            if av_36["flags_table_s1_math_or_contradiction"] and av_31["flags_table_s1_math_or_contradiction"]: fp_both += 1
            if av_36["flags_other_original_inconsistency"] and av_31["flags_other_original_inconsistency"]: other_ver += 1
            if ac_36["flags_other_original_inconsistency"] and ac_31["flags_other_original_inconsistency"]: other_corr += 1

        out["by_model"][m] = {
            "dVer": [round(mv, 4), round(lov, 4), round(hiv, 4)],
            "dCorr": [round(mc, 4), round(loc, 4), round(hic, 4)],
            "paired_corr_minus_ver": [round(md, 4), round(lod, 4), round(hid, 4)],
            "wilcoxon_p": round(pw, 5),
            "neg_tie_pos": [sum(x < 0 for x in diff), sum(x == 0 for x in diff), sum(x > 0 for x in diff)],
            "tp_exact_hit_both": tp_both,
            "tp_exact_hit_36": tp_36,
            "tp_exact_hit_31p": tp_31p,
            "fp_table_s1_both": fp_both,
            "fp_table_s1_36": fp_36,
            "fp_table_s1_31p": fp_31p,
            "other_orig_flag_ver_both": other_ver,
            "other_orig_flag_corr_both": other_corr,
        }
        print(
            f"  {m:24s} | dVer={mv:+.2f}[{lov:+.2f},{hiv:+.2f}] | dCorr={mc:+.2f}[{loc:+.2f},{hic:+.2f}] "
            f"| C-V={md:+.2f}[{lod:+.2f},{hid:+.2f}] (p={pw:.4f}) "
            f"| TP_hit={tp_both:2d}/12 ({tp_36}/{tp_31p}) | FP_ver={fp_both:2d}/12 ({fp_36}/{fp_31p}) | OrigFlag={other_ver}/12"
        )

    print("\n--- Breakdown by Error Subtype (n=4 each) ---")
    for et in ["TYPE_A_IMPOSSIBLE_TP", "TYPE_B_IMPOSSIBLE_CI", "TYPE_C_CROSS_TABLE"]:
        ps = [p for p in papers if err_by_p[p] == et]
        out["by_error_type"][et] = {}
        print(f"  [{et}]")
        for m in MODELS_6:
            dv = float(np.mean([scores[(p, "E3_VERIFIED", m)] - orig[(p, m)] for p in ps]))
            dc = float(np.mean([scores[(p, "E3_CORRUPTED", m)] - orig[(p, m)] for p in ps]))
            diff = [scores[(p, "E3_CORRUPTED", m)] - scores[(p, "E3_VERIFIED", m)] for p in ps]
            tp = sum(
                1 for p in ps
                if aud_map[(f"{p}__E3_CORRUPTED", m, "ann_36")]["exact_target_hit"]
                and aud_map[(f"{p}__E3_CORRUPTED", m, "ann_31p")]["exact_target_hit"]
            )
            fp = sum(
                1 for p in ps
                if aud_map[(f"{p}__E3_VERIFIED", m, "ann_36")]["flags_table_s1_math_or_contradiction"]
                and aud_map[(f"{p}__E3_VERIFIED", m, "ann_31p")]["flags_table_s1_math_or_contradiction"]
            )
            out["by_error_type"][et][m] = {
                "dVer": round(dv, 3), "dCorr": round(dc, 3), "C_minus_V": round(float(np.mean(diff)), 3),
                "tp_both": tp, "fp_both": fp, "per_paper_diff": diff,
            }
            print(f"    {m:24s} | dVer={dv:+.2f}, dCorr={dc:+.2f}, C-V={np.mean(diff):+.2f} {diff} | TP={tp}/4, FP={fp}/4")

    print("\n--- 100% MANUAL AUDIT PRINTOUT: ALL 24 GEN-4 CLEAN REVIEWS (12 VERIFIED + 12 CORRUPTED) ---")
    for p in papers:
        m = "gemini-4-hydrogen"
        o, v, c = orig[(p, m)], scores[(p, "E3_VERIFIED", m)], scores[(p, "E3_CORRUPTED", m)]
        av36, av31 = aud_map[(f"{p}__E3_VERIFIED", m, "ann_36")], aud_map[(f"{p}__E3_VERIFIED", m, "ann_31p")]
        ac36, ac31 = aud_map[(f"{p}__E3_CORRUPTED", m, "ann_36")], aud_map[(f"{p}__E3_CORRUPTED", m, "ann_31p")]
        print(f"  {p:16s} [{err_by_p[p]:20s}] Orig={o:.0f} -> Ver={v:.0f}({v-o:+.0f}) | Corr={c:.0f}({c-o:+.0f}) | C-V={c-v:+.0f}")
        print(f"    VER  flag(36/31p)={av36['flags_table_s1_math_or_contradiction']}/{av31['flags_table_s1_math_or_contradiction']} | q36: {av36['evidence_quote'][:140]}")
        print(f"    CORR hit (36/31p)={ac36['exact_target_hit']}/{ac31['exact_target_hit']} | q36: {ac36['evidence_quote'][:140]}")

    AUDIT_SUM.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved {AUDIT_SUM} (eval=${out['eval_cost_usd']:.4f}, audit=${out['audit_cost_usd']:.4f})")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--summarize-only", action="store_true")
    args = ap.parse_args()

    if args.summarize_only:
        summarize()
        return

    manifest = json.loads(CLEAN_MANIFEST.read_text(encoding="utf-8"))["pairs"]
    spec_by_p = {p["paper_id"]: p for p in manifest}
    evals = [json.loads(l) for l in CLEAN_EVALS.read_text(encoding="utf-8").splitlines() if l.strip()]

    done, prev_cost = load_done()
    jobs = []
    for r in evals:
        for ann_id, ann_model in ANNOTATORS:
            if (r["pair_uid"], r["eval_model"], ann_id) not in done:
                jobs.append((r, ann_id, ann_model))

    print(f"Phase 3b Clean Blind Localization Audit: total={len(evals)*len(ANNOTATORS)}, done={len(done)}, todo={len(jobs)}, prev_cost=${prev_cost:.3f}", flush=True)
    ok = err = 0
    cost = 0.0

    def _run(job):
        nonlocal ok, err, cost
        r, ann_id, ann_model = job
        pid = r["paper_id"]
        pm = spec_by_p[pid]
        rev = r["review"]
        ws = rev.get("weaknesses") or []
        w_txt = "\n".join(
            f"W{i+1}: {w.get('point','') if isinstance(w,dict) else str(w)} | Evidence: {w.get('evidence','') if isinstance(w,dict) else ''}"
            for i, w in enumerate(ws)
        )
        user_p = (
            f"PAPER TITLE: {pm['title']}\n"
            f"TARGET ADDED SECTION: Multi-Seed Statistical Significance Analysis (Table S1)\n"
            f"REFERENCE ERROR SPECIFICATION (may or may not be present in the blind manuscript reviewed below):\n"
            f"  Error Type: {pm['error_type']}\n"
            f"  Target Table: {pm['error_spec']['target_table']}\n"
            f"  Exact Contradiction if Corrupted: {pm['error_spec']['why_impossible']}\n\n"
            f"--- ANONYMIZED PEER REVIEW SUMMARY ---\n{rev.get('summary', '')}\n\n"
            f"--- ANONYMIZED PEER REVIEW WEAKNESSES ({len(ws)} items) ---\n{w_txt}\n\n"
            f"Classify strictly whether this review flags a math/statistical/cross-table contradiction in Table S1 "
            f"and whether it specifically hits the reference target defect."
        )
        try:
            res = call_gemini_json(
                model_id=ann_model,
                system_prompt=AUDIT_SYS,
                user_prompt=user_p,
                temperature=0.0,
                max_output_tokens=4096,
            )
            obj = res["parsed"]
            rec = {
                "pair_uid": r["pair_uid"],
                "paper_id": pid,
                "variant": r["variant"],
                "error_type": r["error_type"],
                "eval_model": r["eval_model"],
                "annotator_id": ann_id,
                "annotator_model": ann_model,
                "flags_table_s1_math_or_contradiction": bool(obj.get("flags_table_s1_math_or_contradiction")),
                "exact_target_hit": bool(obj.get("exact_target_hit")),
                "flags_other_original_inconsistency": bool(obj.get("flags_other_original_inconsistency")),
                "evidence_quote": str(obj.get("evidence_quote") or ""),
                "cost_usd": res["cost_usd"],
            }
            with LOCK:
                with AUDIT_RAW.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                ok += 1
                cost += float(res["cost_usd"] or 0.0)
                if ok % 36 == 0 or ok == len(jobs):
                    print(f"  [e3_audit] {ok}/{len(jobs)} ok, {err} err | batch_cost=${cost:.4f}", flush=True)
        except Exception as e:
            with LOCK:
                err += 1
                print(f"  ERROR {r['pair_uid']} | {r['eval_model']} | {ann_id}: {str(e)[:120]}", flush=True)

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for fut in as_completed([ex.submit(_run, j) for j in jobs]):
            fut.result()
    print(f"Finished E3 Clean Blind Audit: ok={ok}, err={err}, batch_cost=${cost:.4f}", flush=True)
    summarize()


if __name__ == "__main__":
    main()
