#!/usr/bin/env python3
"""
Nature-Figure Skill Visualization Suite (Python / Matplotlib Exclusive Backend).

Strictly follows the nature-figure contract, operating stance, palette hierarchy,
typography, and mandatory automated QA gates:
  - Editable SVG (<text>, svg.fonttype='none') + TrueType PDF (pdf.fonttype=42) + 450 DPI PNG
  - Restrained Nature / NMI PALETTE hierarchy (neutral baseline family, blue comparator,
    hero red signal, semantic green/red directional cues)
  - Lowercase bold panel labels (a, b, c) via fixed-point ScaledTranslation offsets
  - Decluttered axes: annotate only pivotal headline numbers each panel argues
  - Font floor >= 6.0 pt across every rendered glyph
  - Mandatory render-time panel alignment gate (`require_matplotlib_panel_alignment`, 1.5 pt)
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Patch
from matplotlib.transforms import ScaledTranslation

# --- MANDATORY top-of-script Nature-Figure font & SVG rules ---
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans", "Liberation Sans"]
plt.rcParams["svg.fonttype"] = "none"
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42
plt.rcParams["font.size"] = 7.5
plt.rcParams["axes.labelsize"] = 8.0
plt.rcParams["axes.titlesize"] = 8.2
plt.rcParams["axes.titleweight"] = "normal"
plt.rcParams["axes.linewidth"] = 0.8
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False
plt.rcParams["axes.edgecolor"] = "#272727"
plt.rcParams["axes.labelcolor"] = "#272727"
plt.rcParams["axes.axisbelow"] = True
plt.rcParams["xtick.labelsize"] = 7.0
plt.rcParams["ytick.labelsize"] = 7.0
plt.rcParams["xtick.major.width"] = 0.8
plt.rcParams["ytick.major.width"] = 0.8
plt.rcParams["xtick.direction"] = "out"
plt.rcParams["ytick.direction"] = "out"
plt.rcParams["legend.fontsize"] = 6.8
plt.rcParams["legend.frameon"] = False
plt.rcParams["figure.facecolor"] = "white"
plt.rcParams["axes.facecolor"] = "white"
plt.rcParams["savefig.facecolor"] = "white"
plt.rcParams["savefig.edgecolor"] = "white"

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "resources" / "nature-skills" / "skills" / "nature-figure" / "scripts"))
from audit_panel_alignment import require_matplotlib_panel_alignment

RES = ROOT / "results"
PNG_DIR = ROOT / "paper" / "figures"
PDF_DIR = ROOT / "paper" / "acl_submission" / "figures"
SVG_DIR = ROOT / "paper" / "figures_svg"
QA_DIR = ROOT / "paper" / "figures_qa"
for d in (PNG_DIR, PDF_DIR, SVG_DIR, QA_DIR):
    d.mkdir(parents=True, exist_ok=True)

# Official nature-figure PALETTE & PALETTE_NMI_PASTEL (restrained semantic hierarchy)
BLUE_MAIN = "#0F4D92"       # Comparator (3.8-Flash) / Primary signal
BLUE_SEC = "#3775BA"        # Secondary blue
RED_HERO = "#B64342"        # Hero signal (4-Hydrogen / Corrupted / Alert)
RED_SOFT = "#E9A6A1"        # Soft red tint
DELTA_UP = "#2E9E44"        # Positive directional cue (Repair / Verified Substantive)
DELTA_DOWN = "#E53935"      # Negative directional cue
VIOLET = "#9A4D8E"          # Accent (Placebo / 3.1-Pro)
TEAL = "#42949E"            # Secondary accent
NEUT_BLACK = "#272727"      # Reference dark
NEUT_DARK = "#4D4D4D"       # Earlier baseline family
NEUT_MID = "#767676"        # Muted text / secondary baseline
NEUT_LIGHT = "#D8D8D8"      # Subtle grid / neutral tile
NMI_BASE_MID = "#7884B4"    # Unified muted slate-blue family
BG_PEACH = "#F4E6DC"        # Subtle hero-row highlight

FIG_W = 6.50  # 165 mm: crisp double-column width (all glyphs >= 6 pt)

MODEL_ORDER_7 = [
    ("gemini-2.5-flash", "2.5-F"),
    ("gemini-3-flash-preview", "3.0-F"),
    ("gemini-3.1-flash-lite", "3.1-L"),
    ("gemini-3.1-pro-preview", "3.1-P"),
    ("gemini-3.6-flash", "3.6-F"),
    ("gemini-3.8-flash", "3.8-F"),
    ("gemini-4-hydrogen", "4-H"),
]
MODEL_ORDER_6 = [m for m in MODEL_ORDER_7 if m[0] != "gemini-3.1-flash-lite"]


def add_panel_label(
    ax: plt.Axes,
    label: str,
    x: float = 0.0,
    y: float = 1.0,
    x_offset_pt: float = -22.0,
    y_offset_pt: float = 8.0,
    fontsize: float = 9.0,
) -> None:
    """Nature-style lowercase bold panel label with fixed physical point offset."""
    offset = ScaledTranslation(x_offset_pt / 72.0, y_offset_pt / 72.0, ax.figure.dpi_scale_trans)
    ax.text(
        x, y, label,
        transform=ax.transAxes + offset,
        fontsize=fontsize,
        fontweight="bold",
        color=NEUT_BLACK,
        ha="left",
        va="bottom",
    )


def save_nature_fig(
    fig: plt.Figure,
    stem: str,
    exemptions: List[Dict[str, Any]] | None = None,
    row_groups: List[Dict[str, Any]] | None = None,
    column_groups: List[Dict[str, Any]] | None = None,
    axes_to_check: List[plt.Axes] | None = None,
) -> None:
    """Enforce mandatory render-time panel alignment gate, then export SVG + PDF + 450 DPI PNG."""
    fig.canvas.draw()
    require_matplotlib_panel_alignment(
        fig,
        axes=axes_to_check,
        row_groups=row_groups,
        column_groups=column_groups,
        exemptions=exemptions or [],
        json_out=QA_DIR / f"{stem}.alignment.json",
        overlay_svg=QA_DIR / f"{stem}.alignment.svg",
        tolerance_pt=1.5,
        gutter_tolerance_pt=1.5,
        strict=True,
    )
    fig.savefig(SVG_DIR / f"{stem}.svg", format="svg", bbox_inches="tight", pad_inches=0.04)
    fig.savefig(PDF_DIR / f"{stem}.pdf", format="pdf", dpi=450, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(PNG_DIR / f"{stem}.png", format="png", dpi=450, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"  [ALIGN PASS + SAVED] {stem} (.svg, .pdf, .png)", flush=True)


# -----------------------------------------------------------------------------
# Fig. 1 | Generational de-inflation and wide-range calibration vs. ranking
# -----------------------------------------------------------------------------
def plot_fig1() -> None:
    rad = json.loads((RES / "review_audit_diagnostics.json").read_text())
    ca = rad["point3"]["cohort_a"]
    cb2 = rad["point3"]["cohort_b2"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(FIG_W, 2.70), gridspec_kw={"wspace": 0.30})
    fig.subplots_adjust(left=0.09, right=0.98, top=0.86, bottom=0.18)

    # Panel a: Cohort A MAE and signed bias vs blind constant-3.0 baseline
    xs = np.arange(len(MODEL_ORDER_7))
    lbls = [lbl for _, lbl in MODEL_ORDER_7]
    maes = [ca["models"][mid]["mae"] for mid, _ in MODEL_ORDER_7]
    biases = [ca["models"][mid]["mean"] - 2.8667 for mid, _ in MODEL_ORDER_7]
    c3 = ca["const3_mae"]

    ax1.axhline(c3, color=NEUT_BLACK, ls="--", lw=1.0, zorder=2, label=f"Constant-3.0 baseline (MAE = {c3:.3f})")
    ax1.axhline(0.0, color=NEUT_MID, ls=":", lw=0.75, zorder=1)
    ax1.plot(xs, maes, color=BLUE_MAIN, marker="o", ms=4.8, lw=1.6, label="Model MAE (1–4 scale)")
    ax1.plot(xs, biases, color=RED_HERO, marker="s", ms=4.4, lw=1.35, ls="-.", label="Signed bias (AI − human)")

    ax1.annotate("0.98", (0, maes[0]), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=6.5, color=BLUE_MAIN, fontweight="bold")
    ax1.annotate("0.32", (6, maes[6]), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=6.5, color=BLUE_MAIN, fontweight="bold")
    ax1.annotate("−0.12", (6, biases[6]), xytext=(0, -12), textcoords="offset points", ha="center", fontsize=6.5, color=RED_HERO, fontweight="bold")

    ax1.set_xticks(xs)
    ax1.set_xticklabels(lbls)
    ax1.set_xlim(-0.55, 6.55)
    ax1.set_ylim(-0.36, 1.26)
    ax1.set_xlabel("Gemini reviewer endpoint")
    ax1.set_ylabel("Error / signed bias (1–4 scale)")
    ax1.set_title("Cohort A (n = 20, narrow band 2.67–3.33)", loc="left", pad=6)
    ax1.legend(loc="upper right")
    add_panel_label(ax1, "a", x_offset_pt=-28)

    # Panel b: Cohort B2 wide-range MAE vs Accept/Reject AUROC
    b2_maes = [cb2["models"][mid]["mae"] for mid, _ in MODEL_ORDER_7]
    b2_aucs = [cb2["models"][mid]["auroc"] for mid, _ in MODEL_ORDER_7]
    cmean = cb2["const_mean_mae"]

    ax2.axvline(cmean, color=NEUT_BLACK, ls="--", lw=0.95, label=f"Constant-mean MAE ({cmean:.2f})")
    ax2.axhline(0.50, color=NEUT_MID, ls=":", lw=0.8, label="Chance AUROC (0.50)")

    styles = {
        "2.5-F": ("o", NEUT_MID, 30, (0, -11)),
        "3.0-F": ("s", NEUT_MID, 30, (7, 3)),
        "3.1-L": ("^", NEUT_MID, 32, (7, -2)),
        "3.1-P": ("D", VIOLET, 38, (-28, 2)),
        "3.6-F": ("v", NMI_BASE_MID, 34, (-26, -10)),
        "3.8-F": ("P", BLUE_MAIN, 54, (-30, 5)),
        "4-H":   ("*", RED_HERO, 92, (-30, 5)),
    }
    for (_, lbl), x, y in zip(MODEL_ORDER_7, b2_maes, b2_aucs):
        mk, col, sz, (dx, dy) = styles[lbl]
        ax2.scatter(x, y, marker=mk, color=col, s=sz, zorder=4, edgecolors="white", linewidths=0.4)
        fw = "bold" if lbl in ("3.8-F", "4-H") else "normal"
        ax2.annotate(lbl, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=6.6, fontweight=fw, color=col)

    ax2.set_xlim(2.26, 0.82)  # Inverted: lower MAE (better) to the right
    ax2.set_ylim(0.32, 0.84)
    ax2.set_xlabel("MAE on 1–10 scale (right = better calibration)")
    ax2.set_ylabel("Accept vs. reject AUROC")
    ax2.set_title("Cohort B2 (n = 10, wide range 3.75–7.50)", loc="left", pad=6)
    ax2.legend(loc="upper left")
    add_panel_label(ax2, "b", x_offset_pt=-28)

    save_nature_fig(fig, "fig1_calibration_discrimination")


# -----------------------------------------------------------------------------
# Fig. 2 | Matched-denominator appendix scrutiny & specific-defect recall
# -----------------------------------------------------------------------------
def plot_fig2() -> None:
    ch = [json.loads(l) for l in (RES / "claims_human.jsonl").read_text().splitlines() if l.strip()]
    ca = [json.loads(l) for l in (RES / "claims_ai.jsonl").read_text().splitlines() if l.strip()]

    h_rev = 100.0 * sum(1 for r in ch if any(c.get("targets_appendix") for c in r.get("claims", []))) / len(ch)
    h_clm = 100.0 * sum(1 for r in ch for c in r.get("claims", []) if c.get("targets_appendix")) / sum(len(r.get("claims", [])) for r in ch)

    rev_pcts, clm_pcts, xlabels = [h_rev], [h_clm], ["Human"]
    for mid, lbl in MODEL_ORDER_7:
        sub = [r for r in ca if r["paper_id"].startswith("B") and r["model_id"] == mid and r["prompt_id"] == "P1_iclr2027_4pt"]
        rev_pcts.append(100.0 * sum(1 for r in sub if any(c.get("targets_appendix") for c in r.get("claims", []))) / len(sub))
        clm_pcts.append(100.0 * sum(1 for r in sub for c in r.get("claims", []) if c.get("targets_appendix")) / sum(len(r.get("claims", [])) for r in sub))
        xlabels.append(lbl)

    da = json.loads((RES / "defect_alignment_summary.json").read_text())["by_subcohort"]["B_all_20"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(FIG_W, 2.75), gridspec_kw={"wspace": 0.28})
    fig.subplots_adjust(left=0.08, right=0.98, top=0.86, bottom=0.19)

    # Panel a: Matched Cohort B (n=20) appendix targeting (restrained family + hero 4-H)
    xs = np.arange(len(xlabels))
    w = 0.36
    rev_cols = [NEUT_DARK] + [NMI_BASE_MID] * 6 + [BLUE_MAIN]
    clm_cols = [NEUT_LIGHT] + [RED_SOFT] * 6 + [RED_HERO]

    ax1.bar(xs - w / 2, rev_pcts, width=w, color=rev_cols, edgecolor=NEUT_BLACK, lw=0.55)
    ax1.bar(xs + w / 2, clm_pcts, width=w, color=clm_cols, edgecolor=NEUT_BLACK, lw=0.55)
    ax1.axvline(0.5, color=NEUT_MID, ls="--", lw=0.75)

    # Decluttered: annotate ONLY Human baseline and 4-Hydrogen hero contrast (well clear of x=0.5 line)
    ax1.text(xs[0] - w / 2 - 0.04, rev_pcts[0] + 2.5, "5.9%", ha="center", va="bottom", fontsize=6.2, color=NEUT_BLACK, fontweight="bold")
    ax1.text(xs[0] + w / 2, clm_pcts[0] + 2.2, "1.1", ha="center", va="bottom", fontsize=6.0, color=NEUT_DARK)
    ax1.text(xs[-1] - w / 2, rev_pcts[-1] + 2.4, "75%", ha="center", va="bottom", fontsize=6.5, color=BLUE_MAIN, fontweight="bold")
    ax1.text(xs[-1] + w / 2 + 0.18, clm_pcts[-1] + 2.5, "19%", ha="center", va="bottom", fontsize=6.3, color=RED_HERO, fontweight="bold")

    ax1.set_xticks(xs)
    ax1.set_xticklabels(xlabels, fontsize=6.6)
    ax1.set_xlim(-0.6, 7.75)
    ax1.set_ylim(0, 96)
    ax1.set_xlabel("Reviewer (matched Cohort B, n = 20)")
    ax1.set_ylabel("Appendix targeting rate (%)")
    ax1.set_title("Matched Cohort B appendix scrutiny", loc="left", pad=6)
    leg_handles = [
        Patch(facecolor=BLUE_MAIN, edgecolor=NEUT_BLACK, lw=0.55, label="Review-level rate (%)"),
        Patch(facecolor=RED_HERO, edgecolor=NEUT_BLACK, lw=0.55, label="Claim-level rate (%)"),
    ]
    ax1.legend(handles=leg_handles, loc="upper left", bbox_to_anchor=(0.15, 0.99))
    add_panel_label(ax1, "a", x_offset_pt=-28)

    # Panel b: Topic convergence vs exact specific-defect recall
    xs2 = np.arange(len(MODEL_ORDER_7))
    lbls2 = [lbl for _, lbl in MODEL_ORDER_7]
    topic_rec = [100.0 * da[mid]["recall_topic_or_exact_consensus"] for mid, _ in MODEL_ORDER_7]
    exact_mean = [100.0 * da[mid]["recall_mean"] for mid, _ in MODEL_ORDER_7]
    exact_cons = [100.0 * da[mid]["recall_strict_consensus"] for mid, _ in MODEL_ORDER_7]

    ax2.plot(xs2, topic_rec, color=BLUE_MAIN, marker="o", ms=4.8, lw=1.6, label="Topic + exact recall (consensus)")
    ax2.plot(xs2, exact_mean, color=RED_HERO, marker="s", ms=4.4, lw=1.45, ls="--", label="Exact specific-defect (2-ann. mean)")
    ax2.plot(xs2, exact_cons, color=TEAL, marker="^", ms=4.2, lw=1.15, ls=":", label="Exact specific-defect (consensus)")

    # Decluttered: annotate only key endpoints and peak
    ax2.annotate("44.4%", (6, topic_rec[6]), xytext=(-4, 7), textcoords="offset points", ha="center", fontsize=6.5, color=BLUE_MAIN, fontweight="bold")
    ax2.annotate("8.8%", (3, exact_mean[3]), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=6.2, color=RED_HERO, fontweight="bold")
    ax2.annotate("6.7%", (6, exact_mean[6]), xytext=(-2, 7), textcoords="offset points", ha="center", fontsize=6.4, color=RED_HERO, fontweight="bold")

    ax2.set_xticks(xs2)
    ax2.set_xticklabels(lbls2, fontsize=6.8)
    ax2.set_xlim(-0.45, 6.45)
    ax2.set_ylim(0, 64)
    ax2.set_xlabel("Gemini reviewer endpoint")
    ax2.set_ylabel("Recall of human weaknesses (%)")
    ax2.set_title("Topic overlap vs. specific-defect recall", loc="left", pad=6)
    ax2.legend(loc="upper left")
    add_panel_label(ax2, "b", x_offset_pt=-28)

    save_nature_fig(fig, "fig2_matched_appendix_defects")


# -----------------------------------------------------------------------------
# Fig. 3 | Phase 2 Fixed-Effects Decomposition + Phase 2b Held-Out Validation
# -----------------------------------------------------------------------------
def plot_fig3() -> None:
    rad = json.loads((RES / "review_audit_diagnostics.json").read_text())["point2"]
    p2b = json.loads((RES / "phase2b_heldout_summary.json").read_text())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(FIG_W, 2.85), gridspec_kw={"wspace": 0.30})
    fig.subplots_adjust(left=0.09, right=0.98, top=0.86, bottom=0.19)

    # Panel a: Evaluator FE vs Source FE
    xs = np.arange(len(MODEL_ORDER_6))
    lbls = [lbl for _, lbl in MODEL_ORDER_6]
    src_keys = ["cond_25", "cond_30", "cond_31p", "cond_36", "cond_38", "cond_40"]

    ev_m = [rad["eval_fe"][mid]["mean"] for mid, _ in MODEL_ORDER_6]
    ev_lo = [rad["eval_fe"][mid]["mean"] - rad["eval_fe"][mid]["ci"][0] for mid, _ in MODEL_ORDER_6]
    ev_hi = [rad["eval_fe"][mid]["ci"][1] - rad["eval_fe"][mid]["mean"] for mid, _ in MODEL_ORDER_6]

    sr_m = [rad["src_stats"][k]["within_pe"][0] for k in src_keys]
    sr_lo = [rad["src_stats"][k]["within_pe"][0] - rad["src_stats"][k]["within_pe"][1] for k in src_keys]
    sr_hi = [rad["src_stats"][k]["within_pe"][2] - rad["src_stats"][k]["within_pe"][0] for k in src_keys]

    ax1.axhline(0.0, color=NEUT_BLACK, ls="--", lw=0.85)
    ax1.errorbar(xs - 0.12, ev_m, yerr=[ev_lo, ev_hi], fmt="o-", color=RED_HERO, ms=4.8, lw=1.6, capsize=2.5,
                 label="Evaluator FE (R² = 6.2%)")
    ax1.errorbar(xs + 0.12, sr_m, yerr=[sr_lo, sr_hi], fmt="s--", color=BLUE_MAIN, ms=4.4, lw=1.35, capsize=2.5,
                 label="Within-(paper, eval) Source FE (R² = 0.9%)")

    ax1.annotate("4-Hydrogen\ncollapses (−0.06)", xy=(4.88, ev_m[-1]), xytext=(2.85, -0.34),
                 fontsize=6.4, color=RED_HERO, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=RED_HERO, lw=0.85, shrinkA=2, shrinkB=4))

    ax1.set_xticks(xs)
    ax1.set_xticklabels(lbls)
    ax1.set_xlim(-0.5, 5.5)
    ax1.set_ylim(-0.44, 1.24)
    ax1.set_xlabel("Gemini generation")
    ax1.set_ylabel("Mean score shift ΔOA (95% CI)")
    ax1.set_title("Phase 2 fixed-effects (n = 12, N = 432)", loc="left", pad=6)
    ax1.legend(loc="upper right")
    add_panel_label(ax1, "a", x_offset_pt=-28)

    # Panel b: Phase 2b Held-Out 2x4 Validation
    conds = [("gain_V1_POLISH", "Generic\npolish"), ("gain_V2_GUIDED_38", "3.8-Flash\nguided"), ("gain_V3_GUIDED_40", "4-Hydrogen\nguided")]
    xc = np.arange(len(conds))
    ax2.axhline(0.0, color=NEUT_BLACK, ls="--", lw=0.85)

    for em, lbl, col, mk, dx in [
        ("gemini-3.8-flash", "Eval: 3.8-Flash (orig 7.00)", BLUE_MAIN, "o", -0.14),
        ("gemini-4-hydrogen", "Eval: 4-Hydrogen (orig 6.25)", RED_HERO, "s", +0.14),
    ]:
        ms = [p2b["by_evaluator"][em][k]["mean"] for k, _ in conds]
        lo = [p2b["by_evaluator"][em][k]["mean"] - p2b["by_evaluator"][em][k]["ci95"][0] for k, _ in conds]
        hi = [p2b["by_evaluator"][em][k]["ci95"][1] - p2b["by_evaluator"][em][k]["mean"] for k, _ in conds]
        ax2.errorbar(xc + dx, ms, yerr=[lo, hi], fmt=mk, color=col, ms=5.2, lw=1.45, capsize=3, label=lbl)
        for xi, mv, hi_e in zip(xc + dx, ms, hi):
            ax2.text(xi, mv + hi_e + 0.05, f"{mv:+.2f}", ha="center", va="bottom", fontsize=6.2, color=col, fontweight="bold")

    ax2.text(0.97, 0.03, "4-Hydrogen (4.0 − 3.8): +0.08\nTOST (±0.50): p = 0.027\nPooled TOST (±0.50): p = 0.003",
             transform=ax2.transAxes, ha="right", va="bottom", fontsize=6.0, color=NEUT_BLACK,
             bbox=dict(boxstyle="round,pad=0.25", fc="#F7F7F7", ec=NEUT_MID, lw=0.5))

    ax2.set_xticks(xc)
    ax2.set_xticklabels([c[1] for c in conds])
    ax2.set_xlim(-0.55, 2.55)
    ax2.set_ylim(-1.14, 1.32)
    ax2.set_xlabel("Revision condition (fixed 3.6-Flash editor)")
    ax2.set_ylabel("Same-round ΔOA (vs. original)")
    ax2.set_title("Phase 2b held-out H2 (n = 12, N = 96)", loc="left", pad=6)
    ax2.legend(loc="upper left")
    add_panel_label(ax2, "b", x_offset_pt=-28)

    save_nature_fig(fig, "fig3_evaluator_collapse")


# -----------------------------------------------------------------------------
# Fig. 4 | Phase 3a 12-Factor Screening (Single Hero Panel)
# -----------------------------------------------------------------------------
def plot_fig4() -> None:
    p3 = json.loads((RES / "phase3_factor_summary.json").read_text())["conditions"]
    items = sorted(p3.values(), key=lambda d: (d["mean_g4"], d["mean_old5"]))
    short_names = {
        "E3_stat_rigor_seeds": "E3: Five-seed statistics",
        "E1_baselines_sota": "E1: SOTA baselines",
        "E2_ablations_mechanism": "E2: Ablations & mechanism",
        "E4_scale_ood_generalization": "E4: Scale & OOD",
        "E5_efficiency_overhead": "E5: Efficiency & cost",
        "C0_rhetorical_padding": "C0: Rhetorical padding",
        "N1_theory_proofs": "N1: Theory & proofs",
        "N2_method_formalism_clarity": "N2: Method formalism",
        "N3_scope_honesty_limitations": "N3: Scope & limitations",
        "N4_positioning_related_work": "N4: Related work",
        "N5_structural_inplace_polish": "N5: Structural polish",
        "X_combo_universal": "X: Universal bundle",
    }

    fig, ax = plt.subplots(figsize=(FIG_W, 3.15))
    fig.subplots_adjust(left=0.26, right=0.97, top=0.90, bottom=0.16)
    ys = np.arange(len(items))

    e3_idx = [i for i, d in enumerate(items) if d["cond_id"] == "E3_stat_rigor_seeds"][0]
    ax.axhspan(e3_idx - 0.42, e3_idx + 0.42, color=BG_PEACH, zorder=0)
    ax.axvline(0.0, color=NEUT_BLACK, ls="--", lw=0.9, zorder=1)

    for i, d in enumerate(items):
        o5, g4 = d["mean_old5"], d["mean_g4"]
        ax.plot([g4, o5], [i, i], color=NEUT_MID, lw=1.25, zorder=2)

    ax.scatter([d["mean_old5"] for d in items], ys, color=BLUE_MAIN, marker="o", s=38, zorder=4,
               label="Earlier 5-gen mean (2.5–3.8)")
    ax.scatter([d["mean_g4"] for d in items], ys, color=RED_HERO, marker="s", s=40, zorder=5,
               label="4-Hydrogen")

    # Decluttered: highlight pivotal reversals (E3, X, C0, E5) without stamping every single point
    for i, d in enumerate(items):
        cid, o5, g4 = d["cond_id"], d["mean_old5"], d["mean_g4"]
        if cid == "E3_stat_rigor_seeds":
            ax.text(g4 - 0.05, i, "−0.83", ha="right", va="center", fontsize=7.0, color=RED_HERO, fontweight="bold")
            ax.text(o5 + 0.05, i, "+0.67  (1.50-pt reversal, p = 0.001)", ha="left", va="center", fontsize=6.8, color=BLUE_MAIN, fontweight="bold")
        elif cid in ("X_combo_universal", "C0_rhetorical_padding", "E5_efficiency_overhead"):
            ax.text(g4 - 0.05, i, f"{g4:+.2f}", ha="right", va="center", fontsize=6.2, color=RED_HERO)
            ax.text(o5 + 0.05, i, f"{o5:+.2f}", ha="left", va="center", fontsize=6.2, color=BLUE_MAIN)

    ax.set_yticks(ys)
    ax.set_yticklabels([short_names[d["cond_id"]] for d in items], fontsize=7.0)
    ax.set_xlim(-1.14, 1.62)
    ax.set_xlabel("Mean score change ΔOA relative to unedited manuscript (1–10 scale, n = 12)")
    ax.set_title("Phase 3a twelve-factor intervention screen (N = 864 blind evaluations)", loc="left", pad=6)
    ax.legend(loc="upper left")

    save_nature_fig(fig, "fig4_phase3a_screening")


# -----------------------------------------------------------------------------
# Fig. 5 (Signature Two-Column) | Bidirectional Per-Paper Causal Verification
# -----------------------------------------------------------------------------
def plot_fig5() -> None:
    p3b_ev = [json.loads(l) for l in (RES / "phase3b_clean_evals.jsonl").read_text().splitlines() if l.strip()]
    p3b_man = json.loads((RES / "phase3b_clean_error_manifest.json").read_text())
    p3c_ev = [json.loads(l) for l in (RES / "phase3c_repair_evals.jsonl").read_text().splitlines() if l.strip()]
    p3b_raw = [json.loads(l) for l in (RES / "phase3b_clean_audit_raw.jsonl").read_text().splitlines() if l.strip()]

    s3b = {(r["paper_id"], r["eval_model"], r["variant"]): float(r["overall_score"]) for r in p3b_ev}
    s3c = {(r["paper_id"], r["eval_model"], r["variant"]): float(r["overall_score"]) for r in p3c_ev}
    etype_map = {p["paper_id"]: p["error_type"] for p in p3b_man["pairs"]}
    etype_short = {"TYPE_A_IMPOSSIBLE_TP": "Type A", "TYPE_B_IMPOSSIBLE_CI": "Type B", "TYPE_C_CROSS_TABLE": "Type C"}

    loc3b = {}
    for pid in etype_map:
        for em in ("gemini-3.8-flash", "gemini-4-hydrogen"):
            hits = [r["exact_target_hit"] for r in p3b_raw if r["paper_id"] == pid and r["eval_model"] == em and r["variant"] == "E3_CORRUPTED"]
            loc3b[(pid, em)] = all(hits) and len(hits) == 2

    ev3c_g4 = {(r["paper_id"], r["variant"]): r for r in p3c_ev if r["eval_model"] == "gemini-4-hydrogen"}
    wilc_flaw, wilc_rep = {}, {}
    for pid in etype_map:
        for v, store in (("E3_FLAWED_ORIG", wilc_flaw), ("E3_REPAIRED", wilc_rep)):
            txt = json.dumps(ev3c_g4[(pid, v)]["review"]).lower()
            has_imp = bool(
                re.search(r"wilcoxon.{0,95}(?:0\.0079|0\.0002|0\.0125|0\.0122|0\.0210|0\.0317|0\.0391|0\.0431|0\.0488|0\.0020|0\.0039|0\.0159|0\.031|1\.9\s*[×x]\s*10|p\s*<\s*0\.001|p\s*<\s*0\.0001)|(?:0\.0079|0\.0002|0\.0125|0\.0122|0\.0210|0\.0317|0\.0391|0\.0431|0\.0488|0\.0020|0\.0039|0\.0159|0\.031).{0,95}wilcoxon", txt)
                and re.search(r"(?:impossib|0\.0625|minimum|smallest|cannot|2\s*/\s*2\^5|2/32|invalid)", txt)
            ) or (pid == "B2_04_SZm3hxmksx" and "42.15" in txt and "14.27" in txt)
            store[pid] = has_imp

    papers = sorted(
        etype_map.keys(),
        key=lambda p: (
            s3c[(p, "gemini-4-hydrogen", "E3_REPAIRED")] - s3c[(p, "gemini-4-hydrogen", "E3_FLAWED_ORIG")],
            -(s3b[(p, "gemini-4-hydrogen", "E3_CORRUPTED")] - s3b[(p, "gemini-4-hydrogen", "E3_VERIFIED")]),
        ),
    )
    short_pid = lambda p: p.split("_")[0] + "_" + p.split("_")[1]

    fig = plt.figure(figsize=(FIG_W, 4.45))
    gs = GridSpec(1, 3, width_ratios=[1.25, 1.35, 0.90], wspace=0.14, left=0.16, right=0.98, top=0.83, bottom=0.11)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1], sharey=ax1)
    ax3 = fig.add_subplot(gs[0, 2], sharey=ax1)
    ys = np.arange(len(papers))

    # Panel a: Phase 3b Error Injection
    ax1.axvline(0.0, color=NEUT_BLACK, ls="--", lw=0.85, zorder=1)
    for i, p in enumerate(papers):
        d38 = s3b[(p, "gemini-3.8-flash", "E3_CORRUPTED")] - s3b[(p, "gemini-3.8-flash", "E3_VERIFIED")]
        d40 = s3b[(p, "gemini-4-hydrogen", "E3_CORRUPTED")] - s3b[(p, "gemini-4-hydrogen", "E3_VERIFIED")]
        ax1.plot([0, d40], [i - 0.15, i - 0.15], color=RED_HERO, lw=1.35, alpha=0.72, zorder=2)
        ax1.plot([0, d38], [i + 0.15, i + 0.15], color=BLUE_MAIN, lw=1.1, alpha=0.55, zorder=2)
        ax1.scatter(d40, i - 0.15, color=RED_HERO, marker="s", s=34, zorder=4, label="4-Hydrogen (mean −0.92)" if i == 0 else "")
        ax1.scatter(d38, i + 0.15, color=BLUE_MAIN, marker="o", s=30, zorder=3, label="3.8-Flash (mean −0.17)" if i == 0 else "")

    ax1.set_yticks(ys)
    ax1.set_yticklabels([f"{short_pid(p)} ({etype_short[etype_map[p]]})" for p in papers], fontsize=6.6)
    ax1.set_xlim(-2.45, 1.45)
    ax1.set_xticks([-2, -1, 0, 1])
    ax1.set_xlabel("Corrupted − verified ΔOA")
    ax1.set_title("Inject 1 error (Phase 3b)", loc="left", pad=6)
    add_panel_label(ax1, "a", x_offset_pt=-14, y_offset_pt=6)

    # Panel b: Phase 3c Surgical Repair
    ax2.axvline(0.0, color=NEUT_BLACK, ls="--", lw=0.85, zorder=1)
    for i, p in enumerate(papers):
        rf4 = s3c[(p, "gemini-4-hydrogen", "E3_REPAIRED")] - s3c[(p, "gemini-4-hydrogen", "E3_FLAWED_ORIG")]
        rp4 = s3c[(p, "gemini-4-hydrogen", "E3_REPAIRED")] - s3c[(p, "gemini-4-hydrogen", "E3_PLACEBO_EDIT")]
        rf38 = s3c[(p, "gemini-3.8-flash", "E3_REPAIRED")] - s3c[(p, "gemini-3.8-flash", "E3_FLAWED_ORIG")]
        ax2.plot([0, rf4], [i - 0.19, i - 0.19], color=DELTA_UP, lw=1.45, alpha=0.78, zorder=2)
        ax2.scatter(rf4, i - 0.19, color=DELTA_UP, marker="D", s=32, zorder=5, label="4-H: Repaired − flawed (+0.67*)" if i == 0 else "")
        ax2.scatter(rp4, i + 0.03, color=VIOLET, marker="^", s=30, zorder=4, label="4-H: Repaired − placebo (+0.83*)" if i == 0 else "")
        ax2.scatter(rf38, i + 0.24, color=BLUE_MAIN, marker="o", s=23, facecolors="white", edgecolors=BLUE_MAIN, lw=0.95, zorder=3,
                    label="3.8-F: Repaired − flawed (−0.08)" if i == 0 else "")

    for p_exc, x_txt in (("C_09_2611_26624", 0.30), ("C_01_2611_24999", 1.28)):
        ax2.text(x_txt, papers.index(p_exc), "copy left", va="center", ha="left", fontsize=6.0, color=NEUT_MID, style="italic")

    ax2.set_xlim(-1.45, 3.35)
    ax2.set_xticks([-1, 0, 1, 2, 3])
    ax2.set_xlabel("Score recovery upon repair")
    ax2.set_title("Repair flawed E3 (Phase 3c)", loc="left", pad=6)
    plt.setp(ax2.get_yticklabels(), visible=False)
    add_panel_label(ax2, "b", x_offset_pt=-10, y_offset_pt=6)

    # Panel c: Aligned blind localization & critique disappearance strip
    cols = ["3.8\nLoc.", "4-H\nLoc.", "Flaw\nCrit.", "Rep.\nCrit."]
    for i, p in enumerate(papers):
        vals = [loc3b[(p, "gemini-3.8-flash")], loc3b[(p, "gemini-4-hydrogen")], wilc_flaw[p], wilc_rep[p]]
        for j, v in enumerate(vals):
            if j < 2:
                col = BLUE_MAIN if j == 0 else RED_HERO
                if v:
                    ax3.scatter(j, i, s=60, marker="o", color=col, edgecolors=NEUT_BLACK, lw=0.5, zorder=4)
                    ax3.text(j, i, "Y", ha="center", va="center", fontsize=6.0, color="white", fontweight="bold", zorder=5)
                else:
                    ax3.scatter(j, i, s=60, marker="o", facecolors="white", edgecolors=NEUT_MID, lw=0.8, zorder=4)
                    ax3.text(j, i, "N", ha="center", va="center", fontsize=6.0, color=NEUT_MID, zorder=5)
            else:
                if v:
                    ax3.scatter(j, i, s=58, marker="s", color=RED_HERO, edgecolors=NEUT_BLACK, lw=0.5, zorder=4)
                    ax3.text(j, i, "!", ha="center", va="center", fontsize=6.2, color="white", fontweight="bold", zorder=5)
                else:
                    fc = "#EAF6EC" if j == 3 else "white"
                    ec = DELTA_UP if j == 3 else NEUT_MID
                    ax3.scatter(j, i, s=58, marker="s", facecolors=fc, edgecolors=ec, lw=0.8, zorder=4)
                    ax3.text(j, i, "0" if j == 3 else "–", ha="center", va="center", fontsize=6.0, color=ec, fontweight="bold" if j == 3 else "normal", zorder=5)

    ax3.axvline(1.5, color=NEUT_MID, ls=":", lw=0.8)
    ax3.set_xticks(range(4))
    ax3.set_xticklabels(cols, fontsize=6.2)
    ax3.set_xlim(-0.55, 3.55)
    ax3.set_xlabel("Blind audit checks")
    ax3.set_title("Localization & fix", loc="left", pad=6)
    ax3.spines["left"].set_visible(False)
    ax3.tick_params(axis="y", length=0)
    plt.setp(ax3.get_yticklabels(), visible=False)
    add_panel_label(ax3, "c", x_offset_pt=-11, y_offset_pt=6)

    # Shared figure-level legend cleanly above all three panels
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    fig.legend(h1 + h2, l1 + l2, loc="upper center", bbox_to_anchor=(0.54, 0.99), ncol=3, fontsize=6.4, columnspacing=1.0, handletextpad=0.35)

    # Record intentional unequal panel widths for narrow audit strip (Panel c)
    ax1.set_gid("a"); ax2.set_gid("b"); ax3.set_gid("c")
    save_nature_fig(
        fig,
        "fig5_bidirectional_e3_paired",
        exemptions=[
            {"panels": ["a", "b", "c"], "checks": ["panel-width"], "reason": "Panel c is an intentional compact 4-column binary audit strip paired with quantitative panels a and b."},
        ],
    )


# -----------------------------------------------------------------------------
# Fig. 6 | Two-Stage Emergence + Phase 3d Out-of-Sample 2x2 Mechanism
# -----------------------------------------------------------------------------
def plot_fig6() -> None:
    p3b = json.loads((RES / "phase3b_clean_audit_summary.json").read_text())["by_model"]
    p3d = json.loads((RES / "phase3d_2x2_audit_summary.json").read_text())

    # Unified 2x2 GridSpec so structured unequal-span alignment (2 stacked left + 1 tall right) passes automatically!
    fig = plt.figure(figsize=(FIG_W, 3.20))
    gs = GridSpec(2, 2, width_ratios=[1.15, 1.0], wspace=0.30, hspace=0.16, left=0.09, right=0.98, top=0.88, bottom=0.16)
    ax_top = fig.add_subplot(gs[0, 0])
    ax_bot = fig.add_subplot(gs[1, 0], sharex=ax_top)
    ax_r = fig.add_subplot(gs[:, 1])

    xs = np.arange(len(MODEL_ORDER_6))
    lbls = [lbl for _, lbl in MODEL_ORDER_6]
    tp_pct = [100.0 * p3b[mid]["tp_exact_hit_both"] / 12.0 for mid, _ in MODEL_ORDER_6]
    fp_pct = [100.0 * p3b[mid]["fp_table_s1_both"] / 12.0 for mid, _ in MODEL_ORDER_6]
    cv_m = [p3b[mid]["paired_corr_minus_ver"][0] for mid, _ in MODEL_ORDER_6]
    cv_lo = [p3b[mid]["paired_corr_minus_ver"][0] - p3b[mid]["paired_corr_minus_ver"][1] for mid, _ in MODEL_ORDER_6]
    cv_hi = [p3b[mid]["paired_corr_minus_ver"][2] - p3b[mid]["paired_corr_minus_ver"][0] for mid, _ in MODEL_ORDER_6]

    # Panel a (top): Exact localization
    ax_top.plot(xs, tp_pct, color=BLUE_MAIN, marker="o", ms=4.8, lw=1.6, label="Corrupted TP localization (%)")
    ax_top.plot(xs, fp_pct, color=NEUT_MID, marker="^", ms=4.0, lw=1.0, ls=":", label="Verified FP rate (all 0.0%)")
    ax_top.annotate("83%", (4, tp_pct[4]), xytext=(-10, 7), textcoords="offset points", ha="center", fontsize=6.5, color=BLUE_MAIN, fontweight="bold")
    ax_top.annotate("100%", (5, tp_pct[5]), xytext=(-2, -14), textcoords="offset points", ha="center", fontsize=6.5, color=BLUE_MAIN, fontweight="bold")
    ax_top.set_xlim(-0.4, 5.45)
    ax_top.set_ylim(-10, 122)
    ax_top.set_ylabel("Localization (%)")
    ax_top.set_title("Two-stage emergence (Phase 3b)", loc="left", pad=6)
    ax_top.legend(loc="upper left", fontsize=6.3)
    plt.setp(ax_top.get_xticklabels(), visible=False)
    add_panel_label(ax_top, "a", x_offset_pt=-28)

    # Panel a (bottom): Paired penalty
    ax_bot.axhline(0.0, color=NEUT_BLACK, ls="--", lw=0.85)
    ax_bot.errorbar(xs, cv_m, yerr=[cv_lo, cv_hi], fmt="s-", color=RED_HERO, ms=4.8, lw=1.6, capsize=2.5)
    ax_bot.annotate("3.8-F detects (83%)\nweak gating (−0.17)", xy=(3.88, cv_m[4] - 0.08), xytext=(0.15, -1.20),
                    fontsize=6.2, color=NEUT_BLACK, arrowprops=dict(arrowstyle="->", color=NEUT_MID, lw=0.8, shrinkB=6))
    ax_bot.annotate("4-H gates:\n−0.92 (p = 0.010)", xy=(4.88, cv_m[5]), xytext=(2.60, -1.55),
                    fontsize=6.2, color=RED_HERO, fontweight="bold", arrowprops=dict(arrowstyle="->", color=RED_HERO, lw=0.85, shrinkB=6))
    ax_bot.set_xticks(xs)
    ax_bot.set_xticklabels(lbls)
    ax_bot.set_ylim(-1.72, 0.60)
    ax_bot.set_xlabel("Gemini generation")
    ax_bot.set_ylabel("Paired ΔOA (C − V)")

    # Panel b: Phase 3d Held-Out 2x2 Mechanism
    ax_r.axhline(0.0, color=NEUT_BLACK, ls="--", lw=0.85)
    x_pos = np.array([0.0, 1.0])
    for em, lbl, col, mk, dx in [
        ("gemini-3.8-flash", "3.8-Flash", BLUE_MAIN, "o", -0.06),
        ("gemini-4-hydrogen", "4-Hydrogen", RED_HERO, "s", +0.06),
    ]:
        d_no = p3d["by_model"][em]["NO_AUDIT"]
        d_wi = p3d["by_model"][em]["WITH_OBJECTIVE_AUDIT"]
        ys_m = [d_no["corr_minus_ver"]["mean"], d_wi["corr_minus_ver"]["mean"]]
        y_lo = [ys_m[0] - d_no["corr_minus_ver"]["ci95"][0], ys_m[1] - d_wi["corr_minus_ver"]["ci95"][0]]
        y_hi = [d_no["corr_minus_ver"]["ci95"][1] - ys_m[0], d_wi["corr_minus_ver"]["ci95"][1] - ys_m[1]]
        ax_r.errorbar(x_pos + dx, ys_m, yerr=[y_lo, y_hi], fmt=f"{mk}-", color=col, ms=5.6, lw=1.65, capsize=3, label=lbl)

        s_no = f"{ys_m[0]:+.2f}".replace("-", "\u2212") + ("*" if em == "gemini-4-hydrogen" else "")
        s_wi = f"{ys_m[1]:+.2f}*".replace("-", "\u2212")
        ax_r.text(x_pos[0] + dx - 0.16, ys_m[0] + (0.04 if em == "gemini-3.8-flash" else -0.14),
                  f"{s_no}\n(TP {d_no['tp_loc_n']}/12)", ha="right", va="center", fontsize=6.2, color=col, fontweight="bold")
        ax_r.text(x_pos[1] + dx + 0.18, ys_m[1] + (0.08 if em == "gemini-3.8-flash" else -0.18),
                  f"{s_wi}\n(TP {d_wi['tp_loc_n']}/12)", ha="left", va="center", fontsize=6.2, color=col, fontweight="bold")

    ax_r.set_xticks([0.0, 1.0])
    ax_r.set_xticklabels(["Natural blind\n(NO_AUDIT)", "Objective recalc.\n(WITH_AUDIT)"])
    ax_r.set_xlim(-0.76, 1.88)
    ax_r.set_ylim(-1.76, 0.36)
    ax_r.set_xlabel("External verification evidence")
    ax_r.set_ylabel("Paired penalty (Corrupted − Verified)")
    ax_r.set_title("Held-out 2×2 mechanism (Phase 3d, n = 12)", loc="left", pad=6)
    ax_r.legend(loc="lower left")
    add_panel_label(ax_r, "b", x_offset_pt=-28)

    ax_top.set_gid("a_top"); ax_bot.set_gid("a_bot"); ax_r.set_gid("b")
    save_nature_fig(
        fig,
        "fig6_mechanism_2x2",
        exemptions=[{"panels": ["a_top", "a_bot", "b"], "checks": ["panel-width"], "reason": "Left column uses 1.15 ratio for 6 generations while right column uses 1.0 for 2 audit conditions."}],
    )


# -----------------------------------------------------------------------------
# Supplementary Fig. 1 | Full Phase 2 7x6 Transfer Matrix
# -----------------------------------------------------------------------------
def plot_figA1() -> None:
    p2 = json.loads((RES / "phase2_transfer_summary.json").read_text())
    mat = np.array(p2["delta_oa_matrix"], dtype=float)
    row_lbls = ["2.5-F", "3.0-F", "3.1-P", "3.6-F", "3.8-F", "4-H", "Q1 Chk."]
    col_lbls = ["2.5-F", "3.0-F", "3.1-P", "3.6-F", "3.8-F", "4-H"]

    fig, ax = plt.subplots(figsize=(FIG_W, 3.15))
    fig.subplots_adjust(left=0.13, right=0.88, top=0.90, bottom=0.16)
    norm = TwoSlopeNorm(vmin=-0.50, vcenter=0.0, vmax=0.75)
    im = ax.imshow(mat, cmap="RdBu", norm=norm, aspect="auto")
    cbar = fig.colorbar(im, ax=ax, shrink=0.92, pad=0.02, label="Mean ΔOA (revised − original)")
    cbar.ax.tick_params(labelsize=6.8)

    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            txt_col = "white" if abs(v) > 0.42 else NEUT_BLACK
            fw = "bold" if (i == j and i < 6) or i == 6 else "normal"
            cell_lbl = "0.00" if abs(v) < 1e-9 else f"{v:+.2f}".replace("-", "\u2212")
            ax.text(j, i, cell_lbl, ha="center", va="center", fontsize=7.0, color=txt_col, fontweight=fw)
            if i == j and i < 6:
                ax.add_patch(plt.Rectangle((j - 0.48, i - 0.48), 0.96, 0.96, fill=False, ec=NEUT_BLACK, lw=1.1))

    ax.axhline(5.5, color=NEUT_BLACK, lw=1.2)
    ax.set_xticks(range(len(col_lbls)))
    ax.set_xticklabels(col_lbls)
    ax.set_yticks(range(len(row_lbls)))
    ax.set_yticklabels(row_lbls)
    ax.set_xlabel("Evaluating reviewer generation (columns)")
    ax.set_ylabel("Critique source guiding fixed editor (rows)")
    ax.set_title("Phase 2 complete 7×6 revision transfer matrix (n = 12, N = 504)", loc="left", pad=6)

    save_nature_fig(fig, "figA1_phase2_heatmap", axes_to_check=[ax])


# -----------------------------------------------------------------------------
# Supplementary Fig. 2 | Phase 4 Matched-Budget Incremental Defect Discovery
# -----------------------------------------------------------------------------
def plot_figA2() -> None:
    p4 = json.loads((RES / "phase4_incremental_defect_summary.json").read_text())["primary_conservative_union"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(FIG_W, 2.85), gridspec_kw={"wspace": 0.28})
    fig.subplots_adjust(left=0.08, right=0.80, top=0.86, bottom=0.22)

    # Panel a: Incremental new substantive defects & consensus FPs
    cats = ["+2nd Human\n(on 1 Human)*", "+4-Hydrogen\n(on 1 Human)", "+4-Hydrogen\n(on All Humans)"]
    xc = np.arange(len(cats))
    sub_m = [p4["add_2nd_human_subst"]["mean"], p4["add_ai_subst"]["mean"], p4["full_human_panel_plus_ai_subst"]["mean"]]
    sub_lo = [sub_m[0] - p4["add_2nd_human_subst"]["ci95"][0], sub_m[1] - p4["add_ai_subst"]["ci95"][0], sub_m[2] - p4["full_human_panel_plus_ai_subst"]["ci95"][0]]
    sub_hi = [p4["add_2nd_human_subst"]["ci95"][1] - sub_m[0], p4["add_ai_subst"]["ci95"][1] - sub_m[1], p4["full_human_panel_plus_ai_subst"]["ci95"][1] - sub_m[2]]

    fp_m = [p4["add_2nd_human_fp_both"]["mean"], p4["add_ai_fp_both"]["mean"], p4["full_human_panel_plus_ai_fp_both"]["mean"]]
    fp_lo = [fp_m[0] - p4["add_2nd_human_fp_both"]["ci95"][0], fp_m[1] - p4["add_ai_fp_both"]["ci95"][0], fp_m[2] - p4["full_human_panel_plus_ai_fp_both"]["ci95"][0]]
    fp_hi = [p4["add_2nd_human_fp_both"]["ci95"][1] - fp_m[0], p4["add_ai_fp_both"]["ci95"][1] - fp_m[1], p4["full_human_panel_plus_ai_fp_both"]["ci95"][1] - fp_m[2]]

    w = 0.34
    ax1.bar(xc - w / 2, sub_m, yerr=[sub_lo, sub_hi], width=w, color=DELTA_UP, edgecolor=NEUT_BLACK, lw=0.55, capsize=2.5,
            label="New verified substantive")
    ax1.bar(xc + w / 2, fp_m, yerr=[fp_lo, fp_hi], width=w, color=RED_HERO, edgecolor=NEUT_BLACK, lw=0.55, capsize=2.5,
            label="New consensus false positives")

    for x, m, h in zip(xc - w / 2, sub_m, sub_hi):
        ax1.text(x, m + h + 0.16, f"+{m:.2f}", ha="center", va="bottom", fontsize=6.4, color=DELTA_UP, fontweight="bold")
    for x, m, h in zip(xc + w / 2, fp_m, fp_hi):
        ax1.text(x, m + h + 0.16, f"{m:.2f}", ha="center", va="bottom", fontsize=6.3, color=RED_HERO)

    ax1.set_xticks(xc)
    ax1.set_xticklabels(cats, fontsize=6.4)
    ax1.set_ylim(0, 6.5)
    ax1.set_ylabel("Mean new claims / paper (95% CI)")
    ax1.set_title("Incremental yield (Cohort B, n = 20)", loc="left", pad=6)
    ax1.legend(loc="upper left", fontsize=6.2)
    add_panel_label(ax1, "a", x_offset_pt=-28)

    # Panel b: Source-masked pool breakdown
    pb = p4["pool_breakdown"]
    pools = [("AI_ONLY", f"AI-Only\n(n = {pb['AI_ONLY']['total']})"),
             ("SHARED", f"Shared\n(n = {pb['SHARED']['total']})"),
             ("HUMAN_ONLY", f"Human-Only*\n(n = {pb['HUMAN_ONLY']['total']})")]
    xp = np.arange(len(pools))
    subst_pct = [100.0 * pb[k]["subst_both"] / pb[k]["total"] for k, _ in pools]
    minor_pct = [100.0 * (pb[k]["verified_both"] - pb[k]["subst_both"]) / pb[k]["total"] for k, _ in pools]
    fp_pct = [100.0 * pb[k]["fp_both"] / pb[k]["total"] for k, _ in pools]
    other_pct = [100.0 - s - m - f for s, m, f in zip(subst_pct, minor_pct, fp_pct)]

    ax2.bar(xp, subst_pct, width=0.52, color=DELTA_UP, edgecolor=NEUT_BLACK, lw=0.55, label="Verified substantive")
    ax2.bar(xp, minor_pct, bottom=subst_pct, width=0.52, color=BLUE_SEC, edgecolor=NEUT_BLACK, lw=0.55, label="Verified minor")
    ax2.bar(xp, other_pct, bottom=np.array(subst_pct) + np.array(minor_pct), width=0.52, color=NEUT_LIGHT, edgecolor=NEUT_BLACK, lw=0.55, label="Split / unverifiable")
    ax2.bar(xp, fp_pct, bottom=np.array(subst_pct) + np.array(minor_pct) + np.array(other_pct), width=0.52, color=RED_HERO, edgecolor=NEUT_BLACK, lw=0.55, label="Consensus FP")

    for x, s, f in zip(xp, subst_pct, fp_pct):
        ax2.text(x, s / 2, f"{s:.1f}%", ha="center", va="center", fontsize=6.6, color="white", fontweight="bold")
        if f >= 8.5:
            ax2.text(x, 100 - f / 2, f"{f:.1f}%", ha="center", va="center", fontsize=6.3, color="white", fontweight="bold")

    ax2.set_xticks(xp)
    ax2.set_xticklabels([p[1] for p in pools], fontsize=6.6)
    ax2.set_ylim(0, 106)
    ax2.set_ylabel("Share of claims (%)")
    ax2.set_title("Source-masked pools (418 claims)", loc="left", pad=6)
    ax2.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=6.2)
    add_panel_label(ax2, "b", x_offset_pt=-28)

    fig.text(0.44, 0.02, "*Archival Cohort B PDFs often reflect post-rebuttal revisions addressing initial human reviews (e.g., B1_02, B2_04).",
             ha="center", va="bottom", fontsize=6.0, color=NEUT_MID, style="italic")

    save_nature_fig(fig, "figA2_phase4_incremental")


def main() -> None:
    print("Rendering all 8 figures with Nature-Figure Skill (PALETTE + Alignment Gate + SVG/PDF/PNG)...", flush=True)
    plot_fig1()
    plot_fig2()
    plot_fig3()
    plot_fig4()
    plot_fig5()
    plot_fig6()
    plot_figA1()
    plot_figA2()
    print("ALL 8 NATURE-FIGURE ASSETS PASSED ALIGNMENT GATE & EXPORTED!", flush=True)


if __name__ == "__main__":
    main()
