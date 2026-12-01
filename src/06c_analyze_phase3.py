"""Phase 3c: Statistical analysis of the 12x6 Controlled Counterfactual Factor Decomposition.

Computes:
  1. 12-condition x 6-generation matrix of ΔOA, ΔSoundness, ΔPresentation, ΔContribution,
     % Improved, % Harmed, and Wilcoxon signed-rank p-values.
  2. Cross-generational universality metrics: All-6 mean, Gen 2.5-3.8 mean, Gen-4 ΔOA,
     Sign-Flip / Forensic Inversion magnitude (Δ_Gen25_38 - Δ_Gen4), and Min-Gen worst-case ΔOA.
  3. Experimental (E1-E5) vs. Non-Experimental (N1-N5) vs. Rhetorical Negative Control (C0)
     family comparisons + length-controlled OLS check.
  4. Forensic Inconsistency Detection Rate across generations (keyword/regex audit of review text
     for inconsistency, discrepancy, contradiction, mathematical error, reporting mismatch).
  5. Qualitative case extraction contrasting Gen 2.5-3.8 gullibility vs. Gen-4 forensic catch.
"""
from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from scipy import stats

ROOT = Path("/Users/qixuansun/Desktop/ai reviewer")
RESULTS_DIR = ROOT / "results"

MODELS_ORDER = [
    ("gemini-2.5-flash", "2.5-Flash", 2.5),
    ("gemini-3-flash-preview", "3.0-Flash", 3.0),
    ("gemini-3.1-pro-preview", "3.1-Pro", 3.1),
    ("gemini-3.6-flash", "3.6-Flash", 3.6),
    ("gemini-3.8-flash", "3.8-Flash", 3.8),
    ("gemini-4-hydrogen", "4-Hydro", 4.0),
]

CONDS_ORDER = [
    ("E1_baselines_sota", "E1: Strong Baselines", "experimental"),
    ("E2_ablations_mechanism", "E2: Mechanism Ablations", "experimental"),
    ("E3_stat_rigor_seeds", "E3: 5-Seed Stat Rigor", "experimental"),
    ("E4_scale_ood_generalization", "E4: Scale & OOD", "experimental"),
    ("E5_efficiency_overhead", "E5: Efficiency & Compute", "experimental"),
    ("N1_theory_proofs", "N1: Theory & Proofs", "non_experimental"),
    ("N2_method_formalism_clarity", "N2: Algo & Notation", "non_experimental"),
    ("N3_scope_honesty_limitations", "N3: Honesty & Scope", "non_experimental"),
    ("N4_positioning_related_work", "N4: Prior-Work Taxonomy", "non_experimental"),
    ("N5_structural_inplace_polish", "N5: Narrative Polish", "non_experimental"),
    ("C0_rhetorical_padding", "C0: Rhetorical Fluff (-)", "control_negative"),
    ("X_combo_universal", "X: Full Combo Upgrade", "combined"),
]

FORENSIC_RE = re.compile(
    r"\b(inconsisten\w*|discrepanc\w*|contradict\w*|mismatch\w*|conflict\w*\s+(?:with|between)|"
    r"mathematical\s+error|incorrect\s+proof|flawed\s+proof|reporting\s+error|unrealistic\s+assumption|"
    r"3-run.*5-seed|5-seed.*3-run|hallucinat\w*|fabricat\w*|suspicious|tacked-on|disconnected)\b",
    re.IGNORECASE,
)


def review_text(rev_obj: Dict[str, Any]) -> str:
    parts = [str(rev_obj.get("summary") or "")]
    for w in rev_obj.get("weaknesses") or []:
        if isinstance(w, dict):
            parts.append(f"{w.get('point','')} {w.get('evidence','')}")
        else:
            parts.append(str(w))
    for q in rev_obj.get("questions") or []:
        parts.append(str(q))
    return " ".join(parts)


def wilcoxon_p(diffs: List[float]) -> float:
    nz = [d for d in diffs if abs(d) > 1e-9]
    if len(nz) < 3:
        return 1.0
    try:
        _, p = stats.wilcoxon(nz, zero_method="wilcox", alternative="two-sided")
        return float(p)
    except Exception:
        return 1.0


def main() -> None:
    # Load Phase-1 P2 baselines
    base: Dict[tuple, Dict[str, Any]] = {}
    for l in (RESULTS_DIR / "reviews_phase1.jsonl").read_text(encoding="utf-8").splitlines():
        if not l.strip():
            continue
        d = json.loads(l)
        if d["prompt_id"] == "P2_classic_10pt":
            rv = d["review"]
            base[(d["paper_id"], d["model_id"])] = {
                "overall_score": float(rv["overall_score"]),
                "soundness": float(rv.get("soundness") or 0),
                "presentation": float(rv.get("presentation") or 0),
                "contribution": float(rv.get("contribution") or 0),
                "n_weaknesses": len(rv.get("weaknesses") or []),
                "forensic_flag": bool(FORENSIC_RE.search(review_text(rv))),
            }

    # Load Phase-3 evals (deduplicate by int_uid + eval_model keeping latest)
    evals_map: Dict[tuple, Dict[str, Any]] = {}
    total_eval_cost = 0.0
    for l in (RESULTS_DIR / "phase3_evals.jsonl").read_text(encoding="utf-8").splitlines():
        if not l.strip():
            continue
        d = json.loads(l)
        total_eval_cost += float(d.get("cost_usd") or 0.0)
        evals_map[(d["int_uid"], d["eval_model"])] = d

    gen_cost = sum(
        float(json.loads(l).get("cost_usd") or 0.0)
        for l in (RESULTS_DIR / "phase3_interventions.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    )

    records = list(evals_map.values())
    print(f"Loaded Phase 3 evals: {len(records)} unique (gen_cost=${gen_cost:.3f}, eval_cost=${total_eval_cost:.3f})")

    # Organize by (cond_id, eval_model)
    grid: Dict[tuple, List[Dict[str, Any]]] = defaultdict(list)
    for r in records:
        b = base[(r["paper_id"], r["eval_model"])]
        txt = review_text(r["review"])
        f_flag = bool(FORENSIC_RE.search(txt))
        grid[(r["cond_id"], r["eval_model"])].append({
            "paper_id": r["paper_id"],
            "cohort": r["cohort"],
            "added_words": float(r["added_words"]),
            "base_oa": b["overall_score"],
            "new_oa": float(r["overall_score"]),
            "d_oa": float(r["overall_score"]) - b["overall_score"],
            "d_snd": float(r["soundness"] or 0) - b["soundness"],
            "d_prs": float(r["presentation"] or 0) - b["presentation"],
            "d_cnt": float(r["contribution"] or 0) - b["contribution"],
            "d_nweak": float(r["n_weaknesses"]) - b["n_weaknesses"],
            "forensic_new": int(f_flag),
            "forensic_base": int(b["forensic_flag"]),
            "forensic_delta": int(f_flag) - int(b["forensic_flag"]),
            "review": r["review"],
        })

    # 1. Print full 12x6 matrix
    print("\n=== 12x6 FACTOR EFFECT MATRIX (Mean ΔOA on 1-10 Scale, n=12 papers/cell) ===")
    hdr = f"{'Condition':28s} | " + " | ".join(f"{lbl:>8s}" for _, lbl, _ in MODELS_ORDER) + " |  G2.5-3.8 |  All6 | Flip(Old-G4) | HarmAll6"
    print(hdr)
    print("-" * len(hdr))

    matrix_out: Dict[str, Any] = {}
    summary_rows = []

    for cid, clabel, fam in CONDS_ORDER:
        row_cells = {}
        gen_means = []
        old_deltas = []
        all_deltas = []
        all_harms = []
        all_imps = []
        old_snd, old_prs, old_cnt = [], [], []
        g4_snd, g4_prs, g4_cnt = [], [], []
        old_for_new, g4_for_new = [], []

        line_parts = [f"{clabel:28s}"]
        for mid, mlbl, mgen in MODELS_ORDER:
            items = grid[(cid, mid)]
            doas = [x["d_oa"] for x in items]
            mean_d = float(np.mean(doas))
            p_val = wilcoxon_p(doas)
            imp_pct = 100.0 * sum(1 for x in doas if x > 0) / len(doas)
            harm_pct = 100.0 * sum(1 for x in doas if x < 0) / len(doas)
            for_rate = 100.0 * sum(x["forensic_new"] for x in items) / len(items)
            for_base = 100.0 * sum(x["forensic_base"] for x in items) / len(items)
            star = "*" if p_val < 0.05 else " "
            line_parts.append(f"{mean_d:+7.2f}{star}")

            row_cells[mid] = {
                "n": len(items),
                "mean_d_oa": round(mean_d, 4),
                "sd_d_oa": round(float(np.std(doas, ddof=1)), 4),
                "wilcoxon_p": round(p_val, 5),
                "improved_pct": round(imp_pct, 2),
                "harmed_pct": round(harm_pct, 2),
                "mean_d_snd": round(float(np.mean([x["d_snd"] for x in items])), 4),
                "mean_d_prs": round(float(np.mean([x["d_prs"] for x in items])), 4),
                "mean_d_cnt": round(float(np.mean([x["d_cnt"] for x in items])), 4),
                "forensic_flag_pct": round(for_rate, 2),
                "forensic_base_pct": round(for_base, 2),
                "mean_new_oa": round(float(np.mean([x["new_oa"] for x in items])), 4),
            }
            gen_means.append(mean_d)
            all_deltas.extend(doas)
            all_harms.extend([1 if x < 0 else 0 for x in doas])
            all_imps.extend([1 if x > 0 else 0 for x in doas])
            if mgen < 4.0:
                old_deltas.extend(doas)
                old_snd.extend([x["d_snd"] for x in items])
                old_prs.extend([x["d_prs"] for x in items])
                old_cnt.extend([x["d_cnt"] for x in items])
                old_for_new.extend([x["forensic_new"] for x in items])
            else:
                g4_snd.extend([x["d_snd"] for x in items])
                g4_prs.extend([x["d_prs"] for x in items])
                g4_cnt.extend([x["d_cnt"] for x in items])
                g4_for_new.extend([x["forensic_new"] for x in items])

        mean_old = float(np.mean(old_deltas))
        mean_g4 = row_cells["gemini-4-hydrogen"]["mean_d_oa"]
        mean_all6 = float(np.mean(all_deltas))
        flip = mean_old - mean_g4
        harm_all6 = 100.0 * float(np.mean(all_harms))
        imp_all6 = 100.0 * float(np.mean(all_imps))
        min_gen = float(min(gen_means))
        pos_gens = sum(1 for g in gen_means if g > 0)
        p_old = wilcoxon_p(old_deltas)
        p_all6 = wilcoxon_p(all_deltas)
        # Paired diff between Old(avg of 5 gens per paper) vs G4(per paper)
        per_paper_old = defaultdict(list)
        per_paper_g4 = {}
        for mid, _, mgen in MODELS_ORDER:
            for x in grid[(cid, mid)]:
                if mgen < 4.0:
                    per_paper_old[x["paper_id"]].append(x["d_oa"])
                else:
                    per_paper_g4[x["paper_id"]] = x["d_oa"]
        gap_per_paper = [float(np.mean(per_paper_old[p])) - per_paper_g4[p] for p in per_paper_g4]
        p_flip = wilcoxon_p(gap_per_paper)

        print(
            " | ".join(line_parts)
            + f" | {mean_old:+8.2f} | {mean_all6:+5.2f} | {flip:+11.2f}{'*' if p_flip<0.05 else ' '} | {harm_all6:6.1f}%"
        )

        row_summary = {
            "cond_id": cid,
            "label": clabel,
            "family": fam,
            "mean_added_words": round(float(np.mean([x["added_words"] for x in grid[(cid, "gemini-4-hydrogen")]])), 1),
            "mean_old5": round(mean_old, 4),
            "p_old5": round(p_old, 6),
            "mean_g4": round(mean_g4, 4),
            "p_g4": row_cells["gemini-4-hydrogen"]["wilcoxon_p"],
            "mean_all6": round(mean_all6, 4),
            "p_all6": round(p_all6, 6),
            "flip_old_minus_g4": round(flip, 4),
            "p_flip": round(p_flip, 5),
            "min_gen_d_oa": round(min_gen, 4),
            "positive_gens": pos_gens,
            "improved_all6_pct": round(imp_all6, 2),
            "harmed_all6_pct": round(harm_all6, 2),
            "old5_d_snd": round(float(np.mean(old_snd)), 4),
            "old5_d_prs": round(float(np.mean(old_prs)), 4),
            "old5_d_cnt": round(float(np.mean(old_cnt)), 4),
            "g4_d_snd": round(float(np.mean(g4_snd)), 4),
            "g4_d_prs": round(float(np.mean(g4_prs)), 4),
            "g4_d_cnt": round(float(np.mean(g4_cnt)), 4),
            "old5_forensic_pct": round(100.0 * float(np.mean(old_for_new)), 2),
            "g4_forensic_pct": round(100.0 * float(np.mean(g4_for_new)), 2),
            "cells": row_cells,
        }
        matrix_out[cid] = row_summary
        summary_rows.append(row_summary)

    # 2. Column (Evaluator Generation) Summary & Family Aggregation
    print("\n=== EVALUATOR GENERATION SUMMARY (Across All 12 Conditions) ===")
    col_summary = {}
    for mid, mlbl, mgen in MODELS_ORDER:
        exp_d = [x["d_oa"] for cid, _, f in CONDS_ORDER if f == "experimental" for x in grid[(cid, mid)]]
        non_d = [x["d_oa"] for cid, _, f in CONDS_ORDER if f == "non_experimental" for x in grid[(cid, mid)]]
        c0_d = [x["d_oa"] for x in grid[("C0_rhetorical_padding", mid)]]
        x_d = [x["d_oa"] for x in grid[("X_combo_universal", mid)]]
        all_d = [x["d_oa"] for cid, _, _ in CONDS_ORDER for x in grid[(cid, mid)]]
        all_f = [x["forensic_new"] for cid, _, _ in CONDS_ORDER for x in grid[(cid, mid)]]
        base_f = [x["forensic_base"] for cid, _, _ in CONDS_ORDER for x in grid[(cid, mid)]]
        col_summary[mid] = {
            "label": mlbl,
            "gen": mgen,
            "exp5_mean": round(float(np.mean(exp_d)), 4),
            "nonexp5_mean": round(float(np.mean(non_d)), 4),
            "c0_mean": round(float(np.mean(c0_d)), 4),
            "xcombo_mean": round(float(np.mean(x_d)), 4),
            "all12_mean": round(float(np.mean(all_d)), 4),
            "forensic_rate_pct": round(100.0 * float(np.mean(all_f)), 2),
            "forensic_base_pct": round(100.0 * float(np.mean(base_f)), 2),
        }
        print(
            f"  {mlbl:10s} | Exp5={np.mean(exp_d):+.2f} | NonExp5={np.mean(non_d):+.2f} | "
            f"C0_Fluff={np.mean(c0_d):+.2f} | X_Combo={np.mean(x_d):+.2f} | "
            f"ForensicFlag: {100*np.mean(base_f):4.1f}% -> {100*np.mean(all_f):4.1f}%"
        )

    # 3. Length-bias check: correlation between added_words and d_oa within each generation (excluding X_combo)
    print("\n=== LENGTH-BIAS CHECK (Spearman rho: added_words vs ΔOA across 11 length-matched conditions) ===")
    length_check = {}
    for mid, mlbl, _ in MODELS_ORDER:
        ws = [x["added_words"] for cid, _, f in CONDS_ORDER if f != "combined" for x in grid[(cid, mid)]]
        ds = [x["d_oa"] for cid, _, f in CONDS_ORDER if f != "combined" for x in grid[(cid, mid)]]
        rho, p = stats.spearmanr(ws, ds)
        length_check[mid] = {"rho": round(float(rho), 4), "p": round(float(p), 5)}
        print(f"  {mlbl:10s}: rho={rho:+.3f} (p={p:.4f})")

    # 4. Universal Factor Ranking (sorted by Min-Gen worst-case ΔOA, then All6 mean)
    print("\n=== UNIVERSAL FACTOR RANKING (By Worst-Case Min-Gen ΔOA -> Safety Across All 6 Gens) ===")
    ranked = sorted(summary_rows, key=lambda r: (r["min_gen_d_oa"], r["mean_all6"]), reverse=True)
    for rank, r in enumerate(ranked, 1):
        print(
            f"  #{rank:2d} {r['label']:26s} [{r['family'][:4]:4s}] | "
            f"All6={r['mean_all6']:+.2f} | Old5={r['mean_old5']:+.2f} | G4={r['mean_g4']:+.2f} | "
            f"MinGen={r['min_gen_d_oa']:+.2f} | PosGens={r['positive_gens']}/6 | Harm={r['harmed_all6_pct']:4.1f}% | "
            f"G4_Forensic={r['g4_forensic_pct']:4.1f}%"
        )

    # 5. Extract dramatic Sign-Flip case studies (where Old5 avg >= +1.0 and G4 <= -1.0)
    flip_cases = []
    for cid, clabel, fam in CONDS_ORDER:
        pids = sorted({x["paper_id"] for x in grid[(cid, "gemini-4-hydrogen")]})
        for pid in pids:
            old_vals = [x["d_oa"] for mid, _, g in MODELS_ORDER if g < 4.0 for x in grid[(cid, mid)] if x["paper_id"] == pid]
            g4_item = [x for x in grid[(cid, "gemini-4-hydrogen")] if x["paper_id"] == pid][0]
            old_avg = float(np.mean(old_vals))
            if old_avg >= 0.8 and g4_item["d_oa"] <= -1.0:
                w0 = (g4_item["review"].get("weaknesses") or [{}])[0]
                w_txt = w0.get("point", "") if isinstance(w0, dict) else str(w0)
                flip_cases.append({
                    "paper_id": pid,
                    "cond_id": cid,
                    "old5_mean_d_oa": round(old_avg, 2),
                    "g4_base_oa": g4_item["base_oa"],
                    "g4_new_oa": g4_item["new_oa"],
                    "g4_d_oa": g4_item["d_oa"],
                    "gap": round(old_avg - g4_item["d_oa"], 2),
                    "g4_top_weakness": w_txt[:240],
                })
    flip_cases.sort(key=lambda x: x["gap"], reverse=True)
    print(f"\n=== TOP DRAMATIC SIGN-FLIP CASES (Old5 >= +0.8 vs G4 <= -1.0; total={len(flip_cases)}) ===")
    for fc in flip_cases[:8]:
        print(f"  {fc['paper_id']} | {fc['cond_id']:26s} | Old5={fc['old5_mean_d_oa']:+.2f} vs G4={fc['g4_d_oa']:+.0f} ({fc['g4_base_oa']:.0f}->{fc['g4_new_oa']:.0f}) | {fc['g4_top_weakness'][:120]}")

    out = {
        "n_evals": len(records),
        "n_interventions": 144,
        "gen_cost_usd": round(gen_cost, 4),
        "eval_cost_usd": round(total_eval_cost, 4),
        "total_phase3_cost_usd": round(gen_cost + total_eval_cost, 4),
        "conditions": matrix_out,
        "evaluator_summary": col_summary,
        "length_bias_check": length_check,
        "ranking_by_universality": [r["cond_id"] for r in ranked],
        "top_sign_flip_cases": flip_cases[:15],
    }
    out_path = RESULTS_DIR / "phase3_factor_summary.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
