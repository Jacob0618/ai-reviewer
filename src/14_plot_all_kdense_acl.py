#!/usr/bin/env python3
"""
K-Dense Scientific Visualization Suite for Official ACL Two-Column Submission.

Strictly adheres to K-Dense `scientific-visualization` (v1.4) guardrails and
ACL `acl.sty` physical geometry (A4, margin=2.5cm -> textwidth=6.30 in,
columnwidth=3.03 in):
  - Palette: WCAG-audited `OKABE_ITO_ON_WHITE` (#0072B2, #D55E00, #009E73, #CC79A7, #1A1A1A)
  - Redundant encoding: color + marker shape + line style + direct labels
  - Layout: `layout="constrained"`, no top/right spines, no deceptive dual axes
  - Exports: vector PDF (Type 42 TrueType) -> `paper/acl_submission/figures/`
             AND 450 DPI PNG -> `paper/figures/`

Figures produced:
  Main Text:
    - fig1_calibration_discrimination : Cohort A de-inflation vs constant-3.0 + Cohort B2 MAE vs AUROC
    - fig2_matched_appendix_defects   : Cohort B matched-denominator appendix targeting (review & claim) + Topic vs Exact defect recall
    - fig3_evaluator_collapse         : Phase 2 Evaluator vs Source FE + Phase 2b Held-Out 2x4 with Generic Polish & TOST
    - fig4_phase3a_screening          : Phase 3a 12-Factor Screening (Old-5 Mean vs Gen 4) highlighting E3 sign flip
    - fig5_bidirectional_e3_paired    : SIGNATURE DOUBLE-COLUMN PER-PAPER PAIRED DOT PLOT (Phase 3b Corruption drop + Phase 3c Repair recovery + aligned localization & critique disappearance matrix)
    - fig6_mechanism_2x2              : Two-Stage Emergence (aligned stacked panels, no dual axis) + Phase 3d Held-Out 2x2 Objective Audit Evidence Injection
  Appendix:
    - figA1_phase2_heatmap            : Full Phase 2 7x6 Transfer Heatmap (RdBu_r TwoSlopeNorm, moved to Appendix)
    - figA2_phase4_incremental        : Phase 4 Matched-Budget Incremental Defect Discovery (+2nd Human vs +Gen4 AI) & Pool Breakdown
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm
from matplotlib.gridspec import GridSpec

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
PNG_DIR = ROOT / "paper" / "figures"
PDF_DIR = ROOT / "paper" / "acl_submission" / "figures"
PNG_DIR.mkdir(parents=True, exist_ok=True)
PDF_DIR.mkdir(parents=True, exist_ok=True)

# K-Dense WCAG-audited Okabe-Ito on white
BLUE = "#0072B2"       # 3.8-Flash / Verified / Human / Primary
VERM = "#D55E00"       # 4-Hydrogen / Corrupted / Drop / Alert
GREEN = "#009E73"      # Repaired / Recovery / Positive
PURPLE = "#CC79A7"     # Placebo / Audit / Secondary
BLACK = "#1A1A1A"      # Reference / Neutral dark
GRAY = "#6E6E6E"       # Muted reference
LIGHT = "#E6E6E6"      # Subtle grid / neutral tile

# ACL official full two-column width (16.0 cm = 6.30 in)
ACL_DOUBLE_W = 6.30

KDENSE_RC = {
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 8.5,
    "axes.titleweight": "bold",
    "axes.linewidth": 0.65,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": BLACK,
    "axes.labelcolor": BLACK,
    "axes.axisbelow": True,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "xtick.major.width": 0.65,
    "ytick.major.width": 0.65,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "legend.fontsize": 6.8,
    "legend.frameon": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.facecolor": "white",
    "savefig.edgecolor": "white",
}

MODEL_ORDER_7 = [
    ("gemini-2.5-flash", "2.5-F"),
    ("gemini-3-flash-preview", "3.0-F"),
    ("gemini-3.1-flash-lite", "3.1-L"),
    ("gemini-3.1-pro-preview", "3.1-P"),
    ("gemini-3.6-flash", "3.6-F"),
    ("gemini-3.8-flash", "3.8-F"),
    ("gemini-4-hydrogen", "4.0-H"),
]
MODEL_ORDER_6 = [m for m in MODEL_ORDER_7 if m[0] != "gemini-3.1-flash-lite"]


def save_both(fig: plt.Figure, stem: str) -> None:
    fig.savefig(PDF_DIR / f"{stem}.pdf", format="pdf", dpi=450)
    fig.savefig(PNG_DIR / f"{stem}.png", format="png", dpi=450)
    plt.close(fig)
    print(f"  [SAVED] {stem}.pdf + {stem}.png", flush=True)


# -----------------------------------------------------------------------------
# MAIN FIG 1: Cohort A De-Inflation vs Constant-3.0 & Cohort B2 MAE vs AUROC
# -----------------------------------------------------------------------------
def plot_fig1() -> None:
    rad = json.loads((RES / "review_audit_diagnostics.json").read_text())
    ca = rad["point3"]["cohort_a"]
    cb2 = rad["point3"]["cohort_b2"]

    with mpl.rc_context(KDENSE_RC):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(ACL_DOUBLE_W, 2.78), layout="constrained")

        # Panel A: Cohort A MAE + Bias vs Trivial Constant-3.0 Baseline
        xs = np.arange(len(MODEL_ORDER_7))
        labels = [lbl for _, lbl in MODEL_ORDER_7]
        maes = [ca["models"][mid]["mae"] for mid, _ in MODEL_ORDER_7]
        # Cohort A human mean = 2.8667
        biases = [ca["models"][mid]["mean"] - 2.8667 for mid, _ in MODEL_ORDER_7]
        c3_mae = ca["const3_mae"]

        ax1.axhline(c3_mae, color=BLACK, ls="--", lw=1.0, zorder=2, label=f"Constant-3.0 baseline (MAE = {c3_mae:.3f})")
        ax1.axhline(0.0, color=GRAY, ls=":", lw=0.7, zorder=1)
        ax1.plot(xs, maes, color=BLUE, marker="o", ms=5, lw=1.5, label="Model MAE (1–4 scale)")
        ax1.plot(xs, biases, color=VERM, marker="s", ms=4.5, lw=1.3, ls="-.", label="Signed Bias (AI − Human)")
        for x, m, b in zip(xs, maes, biases):
            ax1.text(x, m + 0.055, f"{m:.2f}", ha="center", va="bottom", fontsize=6.2, color=BLUE)
            off = -0.11 if b < 0 else -0.10
            if abs(m - b) > 0.14 or b < 0:
                ax1.text(x, b + off, f"{b:+.2f}", ha="center", va="top", fontsize=6.0, color=VERM)

        ax1.set_xticks(xs)
        ax1.set_xticklabels(labels)
        ax1.set_ylim(-0.35, 1.25)
        ax1.set_ylabel("Error / Signed Bias (1–4 Scale)")
        ax1.set_title("A. Cohort A (n=20, Narrow Band 2.67–3.33)", loc="left")
        ax1.legend(loc="upper right")
        ax1.grid(axis="y", color=LIGHT, lw=0.5)

        # Panel B: Cohort B2 Wide-Range (3.75–7.50) Joint MAE vs AUROC
        b2_maes = [cb2["models"][mid]["mae"] for mid, _ in MODEL_ORDER_7]
        b2_aucs = [cb2["models"][mid]["auroc"] for mid, _ in MODEL_ORDER_7]
        cmean_mae = cb2["const_mean_mae"]

        ax2.axvline(cmean_mae, color=BLACK, ls="--", lw=0.9, label=f"Constant-mean MAE ({cmean_mae:.2f})")
        ax2.axhline(0.50, color=GRAY, ls=":", lw=0.8, label="Chance AUROC (0.50)")

        markers = ["o", "s", "^", "D", "v", "P", "*"]
        colors = [GRAY, GRAY, GRAY, PURPLE, BLUE, BLUE, VERM]
        sizes = [32, 32, 32, 42, 40, 48, 85]
        # Manual clean label offsets to guarantee zero overlap
        offsets = {
            "2.5-F": (-6, 6),
            "3.0-F": (5, 5),
            "3.1-L": (5, -10),
            "3.1-P": (6, 4),
            "3.6-F": (-26, -11),
            "3.8-F": (6, 5),
            "4.0-H": (-30, 6),
        }
        for (mid, lbl), x, y, mk, col, sz in zip(MODEL_ORDER_7, b2_maes, b2_aucs, markers, colors, sizes):
            ax2.scatter(x, y, marker=mk, color=col, s=sz, zorder=4, edgecolors="white", linewidths=0.4)
            dx, dy = offsets[lbl]
            weight = "bold" if lbl in ("3.8-F", "4.0-H") else "normal"
            ax2.annotate(lbl, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=6.6, fontweight=weight, color=col)

        ax2.set_xlim(0.85, 2.25)
        ax2.set_ylim(0.32, 0.80)
        ax2.invert_xaxis()  # Better (lower) MAE to the right -> top-right is strictly better on both!
        ax2.set_xlabel("MAE on 1–10 Scale (Lower / Right = Better Calibration)")
        ax2.set_ylabel("Accept vs. Reject AUROC (Higher = Better)")
        ax2.set_title("B. Cohort B2 (n=10, Wide Range 3.75–7.50)", loc="left")
        ax2.legend(loc="upper left")
        ax2.grid(color=LIGHT, lw=0.5)

        save_both(fig, "fig1_calibration_discrimination")


# -----------------------------------------------------------------------------
# MAIN FIG 2: Matched-Denominator Cohort B Appendix Targeting & Specific-Defect Recall
# -----------------------------------------------------------------------------
def plot_fig2() -> None:
    # Compute exact matched Cohort B (n=20) denominators directly from raw claim logs
    ch = [json.loads(l) for l in (RES / "claims_human.jsonl").read_text().splitlines() if l.strip()]
    ca = [json.loads(l) for l in (RES / "claims_ai.jsonl").read_text().splitlines() if l.strip()]

    h_rev_app = sum(1 for r in ch if any(c.get("targets_appendix") for c in r.get("claims", [])))
    h_rev_tot = len(ch)
    h_clm_app = sum(1 for r in ch for c in r.get("claims", []) if c.get("targets_appendix"))
    h_clm_tot = sum(len(r.get("claims", [])) for r in ch)

    rev_pcts = [100.0 * h_rev_app / h_rev_tot]
    clm_pcts = [100.0 * h_clm_app / h_clm_tot]
    xlabels = ["Human\n(n=68)"]

    for mid, lbl in MODEL_ORDER_7:
        sub = [r for r in ca if r["paper_id"].startswith("B") and r["model_id"] == mid and r["prompt_id"] == "P1_iclr2027_4pt"]
        ra = sum(1 for r in sub if any(c.get("targets_appendix") for c in r.get("claims", [])))
        ca_n = sum(1 for r in sub for c in r.get("claims", []) if c.get("targets_appendix"))
        ct_n = sum(len(r.get("claims", [])) for r in sub)
        rev_pcts.append(100.0 * ra / len(sub))
        clm_pcts.append(100.0 * ca_n / ct_n)
        xlabels.append(lbl)

    da = json.loads((RES / "defect_alignment_summary.json").read_text())["by_subcohort"]["B_all_20"]

    with mpl.rc_context(KDENSE_RC):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(ACL_DOUBLE_W, 2.65), layout="constrained")

        # Panel A: Matched Cohort B (n=20) Review-Level vs Claim-Level Appendix Targeting
        xs = np.arange(len(xlabels))
        w = 0.37
        b1 = ax1.bar(xs - w / 2, rev_pcts, width=w, color=BLUE, edgecolor=BLACK, lw=0.5, label="Review-level (% reviews citing appendix)")
        b2 = ax1.bar(xs + w / 2, clm_pcts, width=w, color=VERM, edgecolor=BLACK, lw=0.5, hatch="///", label="Claim-level (% claims citing appendix)")
        # Highlight Human bar subtly with vertical separator
        ax1.axvline(0.5, color=GRAY, ls="--", lw=0.7)
        for rect in b1:
            h = rect.get_height()
            ax1.text(rect.get_x() + rect.get_width() / 2, h + 1.5, f"{h:.0f}", ha="center", va="bottom", fontsize=5.8, color=BLUE)
        for rect in b2:
            h = rect.get_height()
            ax1.text(rect.get_x() + rect.get_width() / 2, h + 1.5, f"{h:.1f}" if h < 10 else f"{h:.0f}", ha="center", va="bottom", fontsize=5.5, color=VERM)

        ax1.set_xticks(xs)
        ax1.set_xticklabels(xlabels, fontsize=6.6)
        ax1.set_ylim(0, 92)
        ax1.set_ylabel("Appendix Targeting Rate (%)")
        ax1.set_title("A. Matched Cohort B (n=20) Appendix Targeting", loc="left")
        ax1.legend(loc="upper left")
        ax1.grid(axis="y", color=LIGHT, lw=0.5)

        # Panel B: Topic Convergence vs Specific-Defect Orthogonality (n=20, 297 human defects)
        xs2 = np.arange(len(MODEL_ORDER_7))
        lbls2 = [lbl for _, lbl in MODEL_ORDER_7]
        topic_rec = [100.0 * da[mid]["recall_topic_or_exact_consensus"] for mid, _ in MODEL_ORDER_7]
        exact_mean = [100.0 * da[mid]["recall_mean"] for mid, _ in MODEL_ORDER_7]
        exact_cons = [100.0 * da[mid]["recall_strict_consensus"] for mid, _ in MODEL_ORDER_7]

        ax2.plot(xs2, topic_rec, color=BLUE, marker="o", ms=5, lw=1.6, label="Topic + Exact recall (consensus)")
        ax2.plot(xs2, exact_mean, color=VERM, marker="s", ms=4.8, lw=1.5, ls="--", label="Exact specific-defect recall (2-ann. mean)")
        ax2.plot(xs2, exact_cons, color=GREEN, marker="^", ms=4.5, lw=1.2, ls=":", label="Exact specific-defect recall (strict consensus)")

        for x, t, em in zip(xs2, topic_rec, exact_mean):
            ax2.text(x, t + 1.8, f"{t:.1f}%", ha="center", va="bottom", fontsize=6.0, color=BLUE)
            ax2.text(x, em + 1.6, f"{em:.1f}%", ha="center", va="bottom", fontsize=5.8, color=VERM)

        ax2.set_xticks(xs2)
        ax2.set_xticklabels(lbls2, fontsize=6.8)
        ax2.set_ylim(0, 62)
        ax2.set_ylabel("Recall of Human Weaknesses (%)")
        ax2.set_title("B. Topic Convergence vs. Specific-Defect Recall", loc="left")
        ax2.legend(loc="upper left", fontsize=6.4)
        ax2.grid(axis="y", color=LIGHT, lw=0.5)

        save_both(fig, "fig2_matched_appendix_defects")


# -----------------------------------------------------------------------------
# MAIN FIG 3: Phase 2 Fixed-Effects Decomposition + Phase 2b Held-Out 2x4 Validation
# -----------------------------------------------------------------------------
def plot_fig3() -> None:
    rad = json.loads((RES / "review_audit_diagnostics.json").read_text())["point2"]
    p2b = json.loads((RES / "phase2b_heldout_summary.json").read_text())

    with mpl.rc_context(KDENSE_RC):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(ACL_DOUBLE_W, 2.75), layout="constrained")

        # Panel A: Evaluator FE vs Within-(paper,eval) Source FE (Phase 2, n=12, N=432)
        xs = np.arange(len(MODEL_ORDER_6))
        lbls = [lbl for _, lbl in MODEL_ORDER_6]
        src_keys = ["cond_25", "cond_30", "cond_31p", "cond_36", "cond_38", "cond_40"]

        ev_m = [rad["eval_fe"][mid]["mean"] for mid, _ in MODEL_ORDER_6]
        ev_lo = [rad["eval_fe"][mid]["mean"] - rad["eval_fe"][mid]["ci"][0] for mid, _ in MODEL_ORDER_6]
        ev_hi = [rad["eval_fe"][mid]["ci"][1] - rad["eval_fe"][mid]["mean"] for mid, _ in MODEL_ORDER_6]

        sr_m = [rad["src_stats"][k]["within_pe"][0] for k in src_keys]
        sr_lo = [rad["src_stats"][k]["within_pe"][0] - rad["src_stats"][k]["within_pe"][1] for k in src_keys]
        sr_hi = [rad["src_stats"][k]["within_pe"][2] - rad["src_stats"][k]["within_pe"][0] for k in src_keys]

        ax1.axhline(0.0, color=BLACK, ls="--", lw=0.8)
        ax1.errorbar(xs - 0.13, ev_m, yerr=[ev_lo, ev_hi], fmt="o-", color=VERM, ms=5, lw=1.5, capsize=2.5,
                     label="Evaluator FE (R² = 6.2%)")
        ax1.errorbar(xs + 0.13, sr_m, yerr=[sr_lo, sr_hi], fmt="s--", color=BLUE, ms=4.5, lw=1.3, capsize=2.5,
                     label="Within-(paper,eval) Source FE (R² = 0.9%)")

        ax1.annotate("Gen 4 collapses\n(−0.06)", xy=(5 - 0.13, ev_m[-1]), xytext=(3.15, -0.32),
                     fontsize=6.4, color=VERM, fontweight="bold",
                     arrowprops=dict(arrowstyle="->", color=VERM, lw=0.8))

        ax1.set_xticks(xs)
        ax1.set_xticklabels(lbls)
        ax1.set_ylim(-0.42, 0.94)
        ax1.set_ylabel("Mean Score Shift ΔOA (95% Block Boot. CI)")
        ax1.set_title("A. Phase 2 Fixed-Effects (n=12, N=432)", loc="left")
        ax1.legend(loc="upper right", fontsize=6.3)
        ax1.grid(axis="y", color=LIGHT, lw=0.5)

        # Panel B: Phase 2b Held-Out 2x4 Validation (n=12 brand-new H2 papers, same-round orig)
        conds = [("gain_V1_POLISH", "Generic\nPolish"), ("gain_V2_GUIDED_38", "3.8-Guided\nRevision"), ("gain_V3_GUIDED_40", "4.0-Guided\nRevision")]
        xc = np.arange(len(conds))
        ax2.axhline(0.0, color=BLACK, ls="--", lw=0.8)

        for em, lbl, col, mk, dx in [
            ("gemini-3.8-flash", "Eval: 3.8-Flash (Orig 7.00)", BLUE, "o", -0.14),
            ("gemini-4-hydrogen", "Eval: 4-Hydrogen (Orig 6.25)", VERM, "s", +0.14),
        ]:
            ms = [p2b["by_evaluator"][em][k]["mean"] for k, _ in conds]
            lo = [p2b["by_evaluator"][em][k]["mean"] - p2b["by_evaluator"][em][k]["ci95"][0] for k, _ in conds]
            hi = [p2b["by_evaluator"][em][k]["ci95"][1] - p2b["by_evaluator"][em][k]["mean"] for k, _ in conds]
            ax2.errorbar(xc + dx, ms, yerr=[lo, hi], fmt=mk, color=col, ms=5.5, lw=1.4, capsize=3, label=lbl)
            for xi, mv, hi_e in zip(xc + dx, ms, hi):
                ax2.text(xi, mv + hi_e + 0.035, f"{mv:+.2f}", ha="center", va="bottom", fontsize=6.2, color=col, fontweight="bold")

        ax2.text(0.98, 0.03, "Gen 4 (4.0−3.8 src): +0.08\nTOST (±0.50): p = 0.027\nPooled TOST (±0.50): p = 0.003",
                 transform=ax2.transAxes, ha="right", va="bottom", fontsize=5.9,
                 bbox=dict(boxstyle="round,pad=0.22", fc="#F7F7F7", ec=GRAY, lw=0.5))

        ax2.set_xticks(xc)
        ax2.set_xticklabels([c[1] for c in conds])
        ax2.set_ylim(-0.78, 1.05)
        ax2.set_ylabel("Same-Round Score Gain ΔOA (vs. V0_ORIG)")
        ax2.set_title("B. Phase 2b Held-Out Validation (n=12 New H2)", loc="left")
        ax2.legend(loc="upper left", fontsize=6.3)
        ax2.grid(axis="y", color=LIGHT, lw=0.5)

        save_both(fig, "fig3_evaluator_collapse")


# -----------------------------------------------------------------------------
# MAIN FIG 4: Phase 3a 12-Factor Screening (Old-5 Mean vs Gen 4)
# -----------------------------------------------------------------------------
def plot_fig4() -> None:
    p3 = json.loads((RES / "phase3_factor_summary.json").read_text())["conditions"]
    # Sort by Gen 4 mean delta (bottom = most negative E3, top = highest)
    items = sorted(p3.values(), key=lambda d: (d["mean_g4"], d["mean_old5"]))
    short_names = {
        "E3_stat_rigor_seeds": "E3: 5-Seed Stats & CI",
        "E1_baselines_sota": "E1: SOTA Baselines",
        "E2_ablations_mechanism": "E2: Ablations & Mech.",
        "E4_scale_ood_generalization": "E4: Scale & OOD",
        "E5_efficiency_overhead": "E5: Efficiency & Cost",
        "C0_rhetorical_padding": "C0: Rhetorical Control",
        "N1_theory_proofs": "N1: Theory & Proofs",
        "N2_method_formalism_clarity": "N2: Method Formalism",
        "N3_scope_honesty_limitations": "N3: Scope & Limits",
        "N4_positioning_related_work": "N4: Related Work",
        "N5_structural_inplace_polish": "N5: Structural Polish",
        "X_combo_universal": "X: Universal Combo",
    }

    with mpl.rc_context(KDENSE_RC):
        fig, ax = plt.subplots(figsize=(ACL_DOUBLE_W, 3.15), layout="constrained")
        ys = np.arange(len(items))

        # Highlight E3 reversal band subtly
        e3_idx = [i for i, d in enumerate(items) if d["cond_id"] == "E3_stat_rigor_seeds"][0]
        ax.axhspan(e3_idx - 0.42, e3_idx + 0.42, color="#FFF2EC", zorder=0)

        ax.axvline(0.0, color=BLACK, ls="--", lw=0.9, zorder=1)
        for i, d in enumerate(items):
            o5, g4 = d["mean_old5"], d["mean_g4"]
            ax.plot([g4, o5], [i, i], color=GRAY, lw=1.2, zorder=2)

        o5_vals = [d["mean_old5"] for d in items]
        g4_vals = [d["mean_g4"] for d in items]
        ax.scatter(o5_vals, ys, color=BLUE, marker="o", s=38, zorder=4, label="Earlier 5 Generations Mean (2.5–3.8)")
        ax.scatter(g4_vals, ys, color=VERM, marker="s", s=40, zorder=5, label="Gemini 4-Hydrogen")

        # Direct value labels on E3 & key reversals
        for i, d in enumerate(items):
            o5, g4 = d["mean_old5"], d["mean_g4"]
            if d["cond_id"] == "E3_stat_rigor_seeds":
                ax.text(g4 - 0.05, i, f"{g4:+.2f}", ha="right", va="center", fontsize=6.8, color=VERM, fontweight="bold")
                ax.text(o5 + 0.05, i, f"{o5:+.2f}  (1.50-pt sign flip!)", ha="left", va="center", fontsize=6.8, color=BLUE, fontweight="bold")
            else:
                if g4 < o5 - 0.12:
                    ax.text(g4 - 0.04, i, f"{g4:+.2f}", ha="right", va="center", fontsize=6.0, color=VERM)
                    ax.text(o5 + 0.04, i, f"{o5:+.2f}", ha="left", va="center", fontsize=6.0, color=BLUE)
                else:
                    ax.text(max(g4, o5) + 0.05, i, f"{o5:+.2f} / {g4:+.2f}", ha="left", va="center", fontsize=5.8, color=BLACK)

        ax.set_yticks(ys)
        ax.set_yticklabels([short_names[d["cond_id"]] for d in items], fontsize=7.2)
        ax.set_xlim(-1.18, 1.48)
        ax.set_xlabel("Mean Score Change ΔOA Relative to Original Manuscript (1–10 Scale, n=12 Papers)")
        ax.set_title("Phase 3a 12-Factor Screening: Rating Reversal on Multi-Seed Statistics (E3)", loc="left")
        ax.legend(loc="upper left", fontsize=6.6)
        ax.grid(axis="x", color=LIGHT, lw=0.5)

        save_both(fig, "fig4_phase3a_screening")


# -----------------------------------------------------------------------------
# MAIN FIG 5 (SIGNATURE DOUBLE-COLUMN): Per-Paper Corruption Drop + Repair Recovery + Localization Strip
# -----------------------------------------------------------------------------
def plot_fig5() -> None:
    p3b_ev = [json.loads(l) for l in (RES / "phase3b_clean_evals.jsonl").read_text().splitlines() if l.strip()]
    p3b_au = json.loads((RES / "phase3b_clean_audit_summary.json").read_text())
    p3b_man = json.loads((RES / "phase3b_clean_error_manifest.json").read_text())
    p3c_ev = [json.loads(l) for l in (RES / "phase3c_repair_evals.jsonl").read_text().splitlines() if l.strip()]

    # Build lookup maps
    s3b = {(r["paper_id"], r["eval_model"], r["variant"]): float(r["overall_score"]) for r in p3b_ev}
    s3c = {(r["paper_id"], r["eval_model"], r["variant"]): float(r["overall_score"]) for r in p3c_ev}
    etype_map = {p["paper_id"]: p["error_type"] for p in p3b_man["pairs"]}
    etype_short = {"TYPE_A_IMPOSSIBLE_TP": "Type A (t/p)", "TYPE_B_IMPOSSIBLE_CI": "Type B (CI)", "TYPE_C_CROSS_TABLE": "Type C (Cross-Tbl)"}

    # Localization in Phase 3b Clean from raw audit
    p3b_raw = [json.loads(l) for l in (RES / "phase3b_clean_audit_raw.jsonl").read_text().splitlines() if l.strip()]
    loc3b = {}
    for pid in etype_map:
        for em in ("gemini-3.8-flash", "gemini-4-hydrogen"):
            hits = [r["exact_target_hit"] for r in p3b_raw if r["paper_id"] == pid and r["eval_model"] == em and r["variant"] == "E3_CORRUPTED"]
            loc3b[(pid, em)] = all(hits) and len(hits) == 2

    # Impossible-Wilcoxon critique presence in Phase 3c Flawed vs Repaired (Gen 4)
    ev3c_g4 = {(r["paper_id"], r["variant"]): r for r in p3c_ev if r["eval_model"] == "gemini-4-hydrogen"}
    wilc_flaw, wilc_rep = {}, {}
    for pid in etype_map:
        for v, store in (("E3_FLAWED_ORIG", wilc_flaw), ("E3_REPAIRED", wilc_rep)):
            txt = json.dumps(ev3c_g4[(pid, v)]["review"]).lower()
            # Flags either impossible Wilcoxon < 0.0625 OR B2_04 Appendix Table 5 contradiction
            has_imp = bool(
                re.search(r"wilcoxon.{0,95}(?:0\.0079|0\.0002|0\.0125|0\.0122|0\.0210|0\.0317|0\.0391|0\.0431|0\.0488|0\.0020|0\.0039|0\.0159|0\.031|1\.9\s*[×x]\s*10|p\s*<\s*0\.001|p\s*<\s*0\.0001)|(?:0\.0079|0\.0002|0\.0125|0\.0122|0\.0210|0\.0317|0\.0391|0\.0431|0\.0488|0\.0020|0\.0039|0\.0159|0\.031).{0,95}wilcoxon", txt)
                and re.search(r"(?:impossib|0\.0625|minimum|smallest|cannot|2\s*/\s*2\^5|2/32|invalid)", txt)
            ) or (pid == "B2_04_SZm3hxmksx" and "42.15" in txt and "14.27" in txt)
            store[pid] = has_imp

    # Sort 12 papers cleanly: by Gen 4 Repair recovery (descending), then Gen 4 Corruption drop (most negative first)
    papers = sorted(
        etype_map.keys(),
        key=lambda p: (
            s3c[(p, "gemini-4-hydrogen", "E3_REPAIRED")] - s3c[(p, "gemini-4-hydrogen", "E3_FLAWED_ORIG")],
            -(s3b[(p, "gemini-4-hydrogen", "E3_CORRUPTED")] - s3b[(p, "gemini-4-hydrogen", "E3_VERIFIED")]),
        ),
    )

    short_pid = lambda p: p.split("_")[0] + "_" + p.split("_")[1]

    with mpl.rc_context(KDENSE_RC):
        fig = plt.figure(figsize=(ACL_DOUBLE_W, 4.35), layout="constrained")
        gs = GridSpec(1, 3, width_ratios=[1.25, 1.35, 0.92], figure=fig)
        ax1 = fig.add_subplot(gs[0, 0])
        ax2 = fig.add_subplot(gs[0, 1], sharey=ax1)
        ax3 = fig.add_subplot(gs[0, 2], sharey=ax1)

        ys = np.arange(len(papers))

        # --- Panel A: Phase 3b Injecting 1 Error (Corr - Ver) ---
        ax1.axvline(0.0, color=BLACK, ls="--", lw=0.85, zorder=1)
        for i, p in enumerate(papers):
            d38 = s3b[(p, "gemini-3.8-flash", "E3_CORRUPTED")] - s3b[(p, "gemini-3.8-flash", "E3_VERIFIED")]
            d40 = s3b[(p, "gemini-4-hydrogen", "E3_CORRUPTED")] - s3b[(p, "gemini-4-hydrogen", "E3_VERIFIED")]
            ax1.plot([0, d40], [i - 0.14, i - 0.14], color=VERM, lw=1.3, alpha=0.65, zorder=2)
            ax1.plot([0, d38], [i + 0.14, i + 0.14], color=BLUE, lw=1.1, alpha=0.55, zorder=2)
            ax1.scatter(d40, i - 0.14, color=VERM, marker="s", s=34, zorder=4, label="Gen 4 (mean −0.92)" if i == 0 else "")
            ax1.scatter(d38, i + 0.14, color=BLUE, marker="o", s=30, zorder=3, label="3.8-Flash (mean −0.17)" if i == 0 else "")

        ax1.set_yticks(ys)
        ax1.set_yticklabels([f"{short_pid(p)}  [{etype_short[etype_map[p]]}]" for p in papers], fontsize=6.5)
        ax1.set_xlim(-2.45, 1.45)
        ax1.set_xticks([-2, -1, 0, 1])
        ax1.set_xlabel("Score Shift: Corrupted − Verified")
        ax1.set_title("A. Inject 1 Error (Phase 3b)", loc="left")
        ax1.grid(axis="x", color=LIGHT, lw=0.5)

        # --- Panel B: Phase 3c Repairing Original Flawed E3 (Repaired - Flawed & Repaired - Placebo) ---
        ax2.axvline(0.0, color=BLACK, ls="--", lw=0.85, zorder=1)
        for i, p in enumerate(papers):
            rf4 = s3c[(p, "gemini-4-hydrogen", "E3_REPAIRED")] - s3c[(p, "gemini-4-hydrogen", "E3_FLAWED_ORIG")]
            rp4 = s3c[(p, "gemini-4-hydrogen", "E3_REPAIRED")] - s3c[(p, "gemini-4-hydrogen", "E3_PLACEBO_EDIT")]
            rf38 = s3c[(p, "gemini-3.8-flash", "E3_REPAIRED")] - s3c[(p, "gemini-3.8-flash", "E3_FLAWED_ORIG")]
            ax2.plot([0, rf4], [i - 0.16, i - 0.16], color=GREEN, lw=1.4, alpha=0.75, zorder=2)
            ax2.scatter(rf4, i - 0.16, color=GREEN, marker="D", s=34, zorder=5, label="Gen 4: Rep − Flaw (+0.67*)" if i == 0 else "")
            ax2.scatter(rp4, i + 0.0, color=PURPLE, marker="^", s=30, zorder=4, label="Gen 4: Rep − Plac (+0.83*)" if i == 0 else "")
            ax2.scatter(rf38, i + 0.18, color=BLUE, marker="o", s=24, facecolors="white", edgecolors=BLUE, lw=0.9, zorder=3,
                        label="3.8-F: Rep − Flaw (−0.08)" if i == 0 else "")

        # Annotate the two honest exceptions cleanly with zero collision
        for p_exc, note in [("C_09_2611_26624", "single-run copy left"), ("C_01_2611_24999", "single-run copy left")]:
            idx_e = papers.index(p_exc)
            ax2.text(1.22 if p_exc == "C_01_2611_24999" else 0.25, idx_e, note, va="center", ha="left", fontsize=5.6, color=GRAY, style="italic")

        ax2.set_xlim(-1.45, 3.35)
        ax2.set_xticks([-1, 0, 1, 2, 3])
        ax2.set_xlabel("Score Recovery Upon Surgical Repair")
        ax2.set_title("B. Repair Flawed E3 (Phase 3c)", loc="left")
        ax2.grid(axis="x", color=LIGHT, lw=0.5)
        plt.setp(ax2.get_yticklabels(), visible=False)

        # --- Panel C: Aligned Per-Paper Blind Localization & Critique Disappearance Strip ---
        cols = ["3.8\nLoc.", "Gen 4\nLoc.", "Flaw\nCrit.", "Rep\nCrit."]
        for i, p in enumerate(papers):
            vals = [
                loc3b[(p, "gemini-3.8-flash")],
                loc3b[(p, "gemini-4-hydrogen")],
                wilc_flaw[p],
                wilc_rep[p],
            ]
            for j, v in enumerate(vals):
                if j < 2:  # Localization (Yes = filled blue/vermillion, No = open circle)
                    col = BLUE if j == 0 else VERM
                    if v:
                        ax3.scatter(j, i, s=56, marker="o", color=col, edgecolors=BLACK, lw=0.5, zorder=4)
                        ax3.text(j, i, "Y", ha="center", va="center", fontsize=5.6, color="white", fontweight="bold", zorder=5)
                    else:
                        ax3.scatter(j, i, s=56, marker="o", facecolors="white", edgecolors=GRAY, lw=0.8, zorder=4)
                        ax3.text(j, i, "N", ha="center", va="center", fontsize=5.4, color=GRAY, zorder=5)
                else:  # Critique of impossible Wilcoxon / cross-table contradiction (Flaw -> Repaired = 0/12!)
                    if v:
                        ax3.scatter(j, i, s=54, marker="s", color=VERM, edgecolors=BLACK, lw=0.5, zorder=4)
                        ax3.text(j, i, "!", ha="center", va="center", fontsize=6.0, color="white", fontweight="bold", zorder=5)
                    else:
                        ax3.scatter(j, i, s=54, marker="s", facecolors="#E9F7F1" if j == 3 else "white", edgecolors=GREEN if j == 3 else GRAY, lw=0.8, zorder=4)
                        ax3.text(j, i, "0" if j == 3 else "–", ha="center", va="center", fontsize=5.6, color=GREEN if j == 3 else GRAY, fontweight="bold" if j == 3 else "normal", zorder=5)

        ax3.axvline(1.5, color=GRAY, ls=":", lw=0.8)
        ax3.set_xticks(range(4))
        ax3.set_xticklabels(cols, fontsize=6.2)
        ax3.set_xlim(-0.55, 3.55)
        ax3.set_xlabel("Blind Audit Checks")
        ax3.set_title("C. Localization & Fix", loc="left")
        ax3.spines["left"].set_visible(False)
        ax3.tick_params(axis="y", length=0)
        plt.setp(ax3.get_yticklabels(), visible=False)

        # Clean unified figure-level legend above panels (ZERO data collision!)
        h1, l1 = ax1.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        fig.legend(h1 + h2, l1 + l2, loc="outside upper center", ncol=3, fontsize=6.3, columnspacing=1.0, handletextpad=0.35)

        save_both(fig, "fig5_bidirectional_e3_paired")


# -----------------------------------------------------------------------------
# MAIN FIG 6: Two-Stage Emergence (Stacked Aligned Panels, No Dual Axis) + Phase 3d 2x2 Mechanism
# -----------------------------------------------------------------------------
def plot_fig6() -> None:
    p3b = json.loads((RES / "phase3b_clean_audit_summary.json").read_text())["by_model"]
    p3d = json.loads((RES / "phase3d_2x2_audit_summary.json").read_text())

    with mpl.rc_context(KDENSE_RC):
        fig = plt.figure(figsize=(ACL_DOUBLE_W, 3.10), layout="constrained")
        outer = GridSpec(1, 2, width_ratios=[1.15, 1.0], figure=fig)
        left_gs = outer[0, 0].subgridspec(2, 1, hspace=0.14)
        ax_top = fig.add_subplot(left_gs[0, 0])
        ax_bot = fig.add_subplot(left_gs[1, 0], sharex=ax_top)
        ax_r = fig.add_subplot(outer[0, 1])

        xs = np.arange(len(MODEL_ORDER_6))
        lbls = [lbl for _, lbl in MODEL_ORDER_6]
        tp_pct = [100.0 * p3b[mid]["tp_exact_hit_both"] / 12.0 for mid, _ in MODEL_ORDER_6]
        fp_pct = [100.0 * p3b[mid]["fp_table_s1_both"] / 12.0 for mid, _ in MODEL_ORDER_6]
        cv_m = [p3b[mid]["paired_corr_minus_ver"][0] for mid, _ in MODEL_ORDER_6]
        cv_lo = [p3b[mid]["paired_corr_minus_ver"][0] - p3b[mid]["paired_corr_minus_ver"][1] for mid, _ in MODEL_ORDER_6]
        cv_hi = [p3b[mid]["paired_corr_minus_ver"][2] - p3b[mid]["paired_corr_minus_ver"][0] for mid, _ in MODEL_ORDER_6]

        # Left-Top: Exact Target Localization (%)
        ax_top.plot(xs, tp_pct, color=BLUE, marker="o", ms=5, lw=1.6, label="Corrupted TP Localization (%)")
        ax_top.plot(xs, fp_pct, color=GRAY, marker="^", ms=4, lw=1.0, ls=":", label="Verified FP Rate (all 0.0%)")
        for x, y in zip(xs, tp_pct):
            dy = 5 if y < 90 else -11
            ax_top.annotate(f"{y:.0f}%", (x, y), xytext=(0, dy), textcoords="offset points", ha="center", fontsize=6.2, color=BLUE, fontweight="bold" if y > 50 else "normal")
        ax_top.set_ylim(-8, 118)
        ax_top.set_ylabel("Localization (%)")
        ax_top.set_title("A. Two-Stage Emergence (Phase 3b)", loc="left")
        ax_top.legend(loc="upper left", fontsize=6.1)
        ax_top.grid(axis="y", color=LIGHT, lw=0.5)
        plt.setp(ax_top.get_xticklabels(), visible=False)

        # Left-Bottom: Paired Score Penalty (Corr - Ver)
        ax_bot.axhline(0.0, color=BLACK, ls="--", lw=0.8)
        ax_bot.errorbar(xs, cv_m, yerr=[cv_lo, cv_hi], fmt="s-", color=VERM, ms=5, lw=1.6, capsize=2.5, label="Paired Penalty (Corr − Ver, 95% CI)")
        ax_bot.annotate("3.8 detects (83%)\nbut weakly gates (−0.17)", xy=(4, cv_m[4]), xytext=(1.55, -1.08),
                        fontsize=6.0, color=BLACK, arrowprops=dict(arrowstyle="->", color=GRAY, lw=0.75))
        ax_bot.annotate("Gen 4 gates:\n−0.92 (p=0.010)", xy=(5, cv_m[5]), xytext=(3.15, -1.42),
                        fontsize=6.0, color=VERM, fontweight="bold", arrowprops=dict(arrowstyle="->", color=VERM, lw=0.85))
        ax_bot.set_xticks(xs)
        ax_bot.set_xticklabels(lbls)
        ax_bot.set_ylim(-1.60, 0.55)
        ax_bot.set_ylabel("Paired ΔOA (C−V)")
        ax_bot.grid(axis="y", color=LIGHT, lw=0.5)

        # Right Panel: Phase 3d Held-Out 2x2 Mechanism (n=12 Brand-New H1 Papers)
        ax_r.axhline(0.0, color=BLACK, ls="--", lw=0.85)
        x_pos = np.array([0.0, 1.0])
        for em, lbl, col, mk, dx in [
            ("gemini-3.8-flash", "3.8-Flash", BLUE, "o", -0.06),
            ("gemini-4-hydrogen", "4-Hydrogen", VERM, "s", +0.06),
        ]:
            d_no = p3d["by_model"][em]["NO_AUDIT"]
            d_wi = p3d["by_model"][em]["WITH_OBJECTIVE_AUDIT"]
            ys_m = [d_no["corr_minus_ver"]["mean"], d_wi["corr_minus_ver"]["mean"]]
            y_lo = [ys_m[0] - d_no["corr_minus_ver"]["ci95"][0], ys_m[1] - d_wi["corr_minus_ver"]["ci95"][0]]
            y_hi = [d_no["corr_minus_ver"]["ci95"][1] - ys_m[0], d_wi["corr_minus_ver"]["ci95"][1] - ys_m[1]]
            ax_r.errorbar(x_pos + dx, ys_m, yerr=[y_lo, y_hi], fmt=f"{mk}-", color=col, ms=6, lw=1.7, capsize=3, label=lbl)

            # Direct clear annotations with TP rate (zero cap collision)
            ax_r.text(x_pos[0] + dx - 0.11, ys_m[0] + (0.04 if em == "gemini-3.8-flash" else -0.14),
                      f"{ys_m[0]:+.2f}\n(TP {d_no['tp_loc_n']}/12)", ha="right", va="center", fontsize=6.0, color=col, fontweight="bold")
            ax_r.text(x_pos[1] + dx + 0.14, ys_m[1] + (0.06 if em == "gemini-3.8-flash" else -0.16),
                      f"{ys_m[1]:+.2f}*\n(TP {d_wi['tp_loc_n']}/12)", ha="left", va="center", fontsize=6.0, color=col, fontweight="bold")

        ax_r.set_xticks([0.0, 1.0])
        ax_r.set_xticklabels(["Natural Blind\n(NO_AUDIT)", "Objective Recalc.\n(WITH_AUDIT)"])
        ax_r.set_xlim(-0.62, 1.72)
        ax_r.set_ylim(-1.72, 0.35)
        ax_r.set_ylabel("Paired Score Penalty (Corrupted − Verified)")
        ax_r.set_title("B. Held-Out 2×2 Mechanism (Phase 3d, n=12)", loc="left")
        ax_r.legend(loc="lower left")
        ax_r.grid(axis="y", color=LIGHT, lw=0.5)

        save_both(fig, "fig6_mechanism_2x2")


# -----------------------------------------------------------------------------
# APPENDIX FIG A1: Full Phase 2 7x6 Raw Transfer Matrix (Moved to Appendix!)
# -----------------------------------------------------------------------------
def plot_figA1() -> None:
    p2 = json.loads((RES / "phase2_transfer_summary.json").read_text())
    mat = np.array(p2["delta_oa_matrix"], dtype=float)
    row_lbls = ["2.5-F", "3.0-F", "3.1-P", "3.6-F", "3.8-F", "4.0-H", "Q1 Chk."]
    col_lbls = ["2.5-F", "3.0-F", "3.1-P", "3.6-F", "3.8-F", "4.0-H"]

    with mpl.rc_context(KDENSE_RC):
        fig, ax = plt.subplots(figsize=(ACL_DOUBLE_W, 3.10), layout="constrained")
        norm = TwoSlopeNorm(vmin=-0.50, vcenter=0.0, vmax=0.75)
        im = ax.imshow(mat, cmap="RdBu", norm=norm, aspect="auto")
        cbar = fig.colorbar(im, ax=ax, shrink=0.92, label="Mean ΔOA (Revised − Original, 1–10 Scale)")
        cbar.ax.tick_params(labelsize=6.8)

        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                v = mat[i, j]
                txt_col = "white" if abs(v) > 0.42 else BLACK
                weight = "bold" if (i == j and i < 6) or i == 6 else "normal"
                ax.text(j, i, f"{v:+.2f}", ha="center", va="center", fontsize=7.0, color=txt_col, fontweight=weight)
                if i == j and i < 6:
                    ax.add_patch(plt.Rectangle((j - 0.48, i - 0.48), 0.96, 0.96, fill=False, ec=BLACK, lw=1.1))

        ax.axhline(5.5, color=BLACK, lw=1.2)
        ax.set_xticks(range(len(col_lbls)))
        ax.set_xticklabels(col_lbls)
        ax.set_yticks(range(len(row_lbls)))
        ax.set_yticklabels(row_lbls)
        ax.set_xlabel("Evaluating Reviewer Generation (Columns)")
        ax.set_ylabel("Critique Source Guiding Fixed Editor (Rows)")
        ax.set_title("Appendix Figure A1: Full Phase 2 7×6 Cross-Generational Revision Transfer Matrix (n=12, N=504)", loc="left")

        save_both(fig, "figA1_phase2_heatmap")


# -----------------------------------------------------------------------------
# APPENDIX FIG A2: Phase 4 Matched-Budget Incremental Defect Discovery
# -----------------------------------------------------------------------------
def plot_figA2() -> None:
    p4 = json.loads((RES / "phase4_incremental_defect_summary.json").read_text())["primary_conservative_union"]

    with mpl.rc_context(KDENSE_RC):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(ACL_DOUBLE_W, 2.78), layout="constrained")

        # Panel A: Per-Paper Incremental New Verified Substantive Defects & FPs
        cats = ["+2nd Human\n(on 1 Human)*", "+Gen 4 AI\n(on 1 Human)", "+Gen 4 AI\n(on All Humans)"]
        xc = np.arange(len(cats))
        sub_m = [p4["add_2nd_human_subst"]["mean"], p4["add_ai_subst"]["mean"], p4["full_human_panel_plus_ai_subst"]["mean"]]
        sub_lo = [sub_m[0] - p4["add_2nd_human_subst"]["ci95"][0], sub_m[1] - p4["add_ai_subst"]["ci95"][0], sub_m[2] - p4["full_human_panel_plus_ai_subst"]["ci95"][0]]
        sub_hi = [p4["add_2nd_human_subst"]["ci95"][1] - sub_m[0], p4["add_ai_subst"]["ci95"][1] - sub_m[1], p4["full_human_panel_plus_ai_subst"]["ci95"][1] - sub_m[2]]

        fp_m = [p4["add_2nd_human_fp_both"]["mean"], p4["add_ai_fp_both"]["mean"], p4["full_human_panel_plus_ai_fp_both"]["mean"]]
        fp_lo = [fp_m[0] - p4["add_2nd_human_fp_both"]["ci95"][0], fp_m[1] - p4["add_ai_fp_both"]["ci95"][0], fp_m[2] - p4["full_human_panel_plus_ai_fp_both"]["ci95"][0]]
        fp_hi = [p4["add_2nd_human_fp_both"]["ci95"][1] - fp_m[0], p4["add_ai_fp_both"]["ci95"][1] - fp_m[1], p4["full_human_panel_plus_ai_fp_both"]["ci95"][1] - fp_m[2]]

        w = 0.35
        ax1.bar(xc - w / 2, sub_m, yerr=[sub_lo, sub_hi], width=w, color=GREEN, edgecolor=BLACK, lw=0.5, capsize=2.5, label="New Verified Substantive (both adj.)")
        ax1.bar(xc + w / 2, fp_m, yerr=[fp_lo, fp_hi], width=w, color=VERM, edgecolor=BLACK, lw=0.5, hatch="///", capsize=2.5, label="New Consensus False Positives")
        for x, m, h in zip(xc - w / 2, sub_m, sub_hi):
            ax1.text(x, m + h + 0.12, f"+{m:.2f}", ha="center", va="bottom", fontsize=6.4, color=GREEN, fontweight="bold")
        for x, m, h in zip(xc + w / 2, fp_m, fp_hi):
            ax1.text(x, m + h + 0.12, f"{m:.2f}", ha="center", va="bottom", fontsize=6.4, color=VERM)

        ax1.set_xticks(xc)
        ax1.set_xticklabels(cats, fontsize=6.4)
        ax1.set_ylim(0, 6.45)
        ax1.set_ylabel("Mean New Defects per Paper (95% CI)")
        ax1.set_title("A. Incremental Defect Yield (Cohort B, n=20)", loc="left")
        ax1.legend(loc="upper left", fontsize=6.0)
        ax1.grid(axis="y", color=LIGHT, lw=0.5)

        # Panel B: Adjudicated Breakdown by Claim Pool (AI-Only vs Shared vs Human-Only*)
        pb = p4["pool_breakdown"]
        pools = [("AI_ONLY", f"AI-Only\n(n={pb['AI_ONLY']['total']})"),
                 ("SHARED", f"Shared\n(n={pb['SHARED']['total']})"),
                 ("HUMAN_ONLY", f"Human-Only*\n(n={pb['HUMAN_ONLY']['total']})")]
        xp = np.arange(len(pools))
        subst_pct = [100.0 * pb[k]["subst_both"] / pb[k]["total"] for k, _ in pools]
        minor_pct = [100.0 * (pb[k]["verified_both"] - pb[k]["subst_both"]) / pb[k]["total"] for k, _ in pools]
        fp_pct = [100.0 * pb[k]["fp_both"] / pb[k]["total"] for k, _ in pools]
        other_pct = [100.0 - s - m - f for s, m, f in zip(subst_pct, minor_pct, fp_pct)]

        ax2.bar(xp, subst_pct, width=0.52, color=GREEN, edgecolor=BLACK, lw=0.5, label="Verified Substantive")
        ax2.bar(xp, minor_pct, bottom=subst_pct, width=0.52, color=BLUE, edgecolor=BLACK, lw=0.5, label="Verified Minor")
        ax2.bar(xp, other_pct, bottom=np.array(subst_pct) + np.array(minor_pct), width=0.52, color=LIGHT, edgecolor=BLACK, lw=0.5, label="Split / Unverifiable")
        ax2.bar(xp, fp_pct, bottom=np.array(subst_pct) + np.array(minor_pct) + np.array(other_pct), width=0.52, color=VERM, edgecolor=BLACK, lw=0.5, hatch="///", label="Consensus False Positive")

        for x, s, f in zip(xp, subst_pct, fp_pct):
            ax2.text(x, s / 2, f"{s:.1f}%", ha="center", va="center", fontsize=6.8, color="white", fontweight="bold")
            if f >= 8:
                ax2.text(x, 100 - f / 2, f"{f:.1f}%", ha="center", va="center", fontsize=6.4, color="white", fontweight="bold")

        ax2.set_xticks(xp)
        ax2.set_xticklabels([p[1] for p in pools], fontsize=6.8)
        ax2.set_ylim(0, 106)
        ax2.set_ylabel("Share of Claims (%)")
        ax2.set_title("B. Source-Masked Pool Breakdown (418 Claims)", loc="left")
        ax2.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=6.0)

        fig.supxlabel("*Archival Cohort B PDFs often include post-rebuttal fixes addressing initial human reviews (e.g., B1_02, B2_04), inflating apparent Human-Only FPs.",
                      fontsize=5.8, color=GRAY, style="italic")

        save_both(fig, "figA2_phase4_incremental")


def main() -> None:
    print("Rendering K-Dense ACL Two-Column Figures (PDF + 450 DPI PNG)...", flush=True)
    plot_fig1()
    plot_fig2()
    plot_fig3()
    plot_fig4()
    plot_fig5()
    plot_fig6()
    plot_figA1()
    plot_figA2()
    print("ALL 8 K-DENSE ACL FIGURES RENDERED SUCCESSFULLY!", flush=True)


if __name__ == "__main__":
    main()
