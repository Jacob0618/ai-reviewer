#!/usr/bin/env python3
"""Replot Figure 5 (3-panel publication figure) integrating Reviewer Point 2:
  A. 7x6 Cross-Generational Revision Transfer Matrix (Mean Delta on 1-10 scale)
  B. Evaluator Fixed Effect vs. Within-(Paper, Evaluator) Source Effect (12-Paper Paired Bootstrap 95% CIs)
  C. Orthogonal Balanced ANOVA Variance Decomposition (R^2) & Unconfounded Direction Test
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
FIGS = ROOT / "paper" / "figures"

MODELS_6 = [
    ("gemini-2.5-flash", "2.5-Flash"),
    ("gemini-3-flash-preview", "3.0-Flash"),
    ("gemini-3.1-pro-preview", "3.1-Pro"),
    ("gemini-3.6-flash", "3.6-Flash"),
    ("gemini-3.8-flash", "3.8-Flash"),
    ("gemini-4-hydrogen", "4-Hydro"),
]
SOURCES_7 = [
    ("cond_25", "2.5-Flash"),
    ("cond_30", "3.0-Flash"),
    ("cond_31p", "3.1-Pro"),
    ("cond_36", "3.6-Flash"),
    ("cond_38", "3.8-Flash"),
    ("cond_40", "4-Hydro"),
    ("cond_q1", "Q1 Checklist"),
]


def main() -> None:
    p1 = [json.loads(l) for l in (RESULTS / "reviews_phase1.jsonl").read_text().splitlines() if l.strip()]
    orig = {}
    for r in p1:
        if r["prompt_id"] == "P2_classic_10pt":
            rev = r.get("review") or {}
            orig[(r["paper_id"], r["model_id"])] = float(rev.get("overall_score") or rev.get("overall_rating"))

    p2 = [json.loads(l) for l in (RESULTS / "phase2_evals.jsonl").read_text().splitlines() if l.strip()]
    papers = sorted({r["paper_id"] for r in p2})
    deltas = {(r["paper_id"], r["cond_id"], r["eval_model"]): float(r["overall_score"]) - orig[(r["paper_id"], r["eval_model"])] for r in p2}

    diag = json.loads((RESULTS / "review_audit_diagnostics.json").read_text())["point2"]

    mat = np.zeros((7, 6))
    for i, (cid, _) in enumerate(SOURCES_7):
        for j, (em, _) in enumerate(MODELS_6):
            mat[i, j] = np.mean([deltas[(p, cid, em)] for p in papers])

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 9.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, axes = plt.subplots(1, 3, figsize=(15.4, 4.9), gridspec_kw={"width_ratios": [1.28, 1.15, 0.95]})
    plt.subplots_adjust(left=0.075, right=0.985, top=0.84, bottom=0.16, wspace=0.38)

    # ---------- PANEL A: 7x6 Heatmap ----------
    ax = axes[0]
    im = ax.imshow(mat, cmap="RdYlGn", vmin=-0.55, vmax=0.80, aspect="auto")
    for i in range(7):
        for j in range(6):
            v = mat[i, j]
            col = "white" if abs(v) > 0.58 else "#111111"
            fw = "bold" if (i == j or j == 5 or i == 6) else "normal"
            ax.text(j, i, f"{v:+.2f}", ha="center", va="center", fontsize=8.4, color=col, fontweight=fw)
    # Subtle horizontal line separating single-model sources from Q1 Checklist
    ax.axhline(5.5, color="#222222", linewidth=1.3, linestyle="--")
    # Highlight Gen 4 evaluator column
    ax.axvline(4.5, color="#B71C1C", linewidth=1.3, linestyle="-")

    ax.set_xticks(range(6))
    ax.set_xticklabels([lbl for _, lbl in MODELS_6], fontsize=8.2, rotation=24, ha="right")
    ax.set_yticks(range(7))
    ax.set_yticklabels([lbl for _, lbl in SOURCES_7], fontsize=8.4)
    ax.set_xlabel("Blind Evaluator Generation", fontsize=9.1, labelpad=4)
    ax.set_ylabel("Feedback Source (Fixed Editor: 3.6-Flash)", fontsize=9.1)
    ax.set_title("A. 7 × 6 Revision Transfer Matrix (Δ Score)", fontsize=10.2, fontweight="bold", pad=10)
    cbar = fig.colorbar(im, ax=ax, fraction=0.042, pad=0.03)
    cbar.ax.tick_params(labelsize=7.8)

    # ---------- PANEL B: Evaluator FE vs Within-(Paper, Eval) Source Effect ----------
    ax = axes[1]
    y = np.arange(6)
    e_means = [diag["eval_fe"][m]["mean"] for m, _ in MODELS_6]
    e_lo = [diag["eval_fe"][m]["mean"] - diag["eval_fe"][m]["ci"][0] for m, _ in MODELS_6]
    e_hi = [diag["eval_fe"][m]["ci"][1] - diag["eval_fe"][m]["mean"] for m, _ in MODELS_6]

    s_keys = ["cond_25", "cond_30", "cond_31p", "cond_36", "cond_38", "cond_40"]
    s_means = [diag["src_stats"][k]["within_pe"][0] for k in s_keys]
    s_lo = [diag["src_stats"][k]["within_pe"][0] - diag["src_stats"][k]["within_pe"][1] for k in s_keys]
    s_hi = [diag["src_stats"][k]["within_pe"][2] - diag["src_stats"][k]["within_pe"][0] for k in s_keys]

    ax.axvline(0, color="#333333", linewidth=0.9, linestyle="-")
    ax.errorbar(e_means, y - 0.16, xerr=[e_lo, e_hi], fmt="o", markersize=6.2, color="#1565C0", ecolor="#1565C0", elinewidth=1.4, capsize=3.0, label="Evaluator FE (mean over 6 sources)")
    ax.errorbar(s_means, y + 0.16, xerr=[s_lo, s_hi], fmt="s", markersize=5.6, color="#E65100", ecolor="#E65100", elinewidth=1.4, capsize=3.0, label="Source FE (within paper×eval)")

    # Highlight Gen 4 evaluator collapse
    ax.annotate(
        "Gen 4 Eval FE:\n−0.06 [−0.24, +0.13]\n(Self 4.0 = 0.00)",
        xy=(e_means[5], 5 - 0.16),
        xytext=(0.30, 4.92),
        fontsize=7.8,
        fontweight="bold",
        color="#0D47A1",
        ha="left",
        va="center",
        bbox=dict(boxstyle="round,pad=0.28", fc="#E3F2FD", ec="#1565C0", lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#1565C0", lw=1.0),
    )

    ax.set_yticks(y)
    ax.set_yticklabels([lbl for _, lbl in MODELS_6], fontsize=8.5)
    ax.set_ylim(5.65, -1.25)
    ax.set_xlim(-0.38, 1.00)
    ax.set_xlabel("Score Delta (pts, 12-Paper Bootstrap 95% CI)", fontsize=8.9)
    ax.set_title("B. Evaluator FE vs. Source FE (Unconfounded)", fontsize=10.2, fontweight="bold", pad=10)
    ax.legend(loc="upper center", ncol=1, fontsize=7.5, frameon=True, framealpha=0.95, edgecolor="#CCCCCC")
    ax.grid(axis="x", linestyle="--", alpha=0.3)

    # ---------- PANEL C: Balanced ANOVA Variance Decomposition (R^2) ----------
    ax = axes[2]
    r2 = diag["anova_r2"]
    cats = ["Paper FE\n(n = 12)", "Evaluator FE\n(6 Gens)", "Source × Eval\nInteraction", "Source FE\n(6 Gens)"]
    vals = [100 * r2["paper"], 100 * r2["evaluator"], 100 * r2["source_x_eval"], 100 * r2["source"]]
    cols = ["#607D8B", "#1565C0", "#7E57C2", "#E65100"]

    yc = np.arange(len(cats))
    ax.barh(yc, vals, height=0.56, color=cols, alpha=0.88, edgecolor="#263238", linewidth=0.7)
    for i, v in enumerate(vals):
        ax.text(v + 0.6, i, f"{v:.1f}%", va="center", ha="left", fontsize=8.6, fontweight="bold", color="#222222")

    # Callout box with unconfounded directional tests
    info_txt = (
        "Within-(Paper, Eval) Tests (12-Paper Boot):\n"
        "• Interior Fwd − Bwd: +0.069 [−0.054, +0.179]\n"
        "  (Wilcoxon p = 0.266, n.s.)\n"
        "• Signed Gap (Eval − Src): +0.003/gen (p = 0.66)\n"
        "• Eval FE R² is 6.8× larger than Source FE R²"
    )
    ax.text(
        0.04, 0.04, info_txt,
        transform=ax.transAxes,
        fontsize=7.3,
        va="bottom", ha="left",
        bbox=dict(boxstyle="round,pad=0.35", fc="#FAFAFA", ec="#90A4AE", lw=0.85),
    )

    ax.set_yticks(yc)
    ax.set_yticklabels(cats, fontsize=8.3)
    ax.invert_yaxis()
    ax.set_xlim(0, 31.5)
    ax.set_ylim(4.6, -0.6)
    ax.set_xlabel("Share of Δ Variance Explained (% R²)", fontsize=8.9)
    ax.set_title("C. Balanced ANOVA (N = 432 Cells)", fontsize=10.2, fontweight="bold", pad=10)
    ax.grid(axis="x", linestyle="--", alpha=0.3)

    fig.suptitle(
        "Phase 2 Faithfulness-Constrained Revision Transfer: Evaluator Collapse Dominates Source Obsolescence",
        fontsize=11.4,
        fontweight="bold",
        y=0.97,
    )

    out_path = FIGS / "fig5_revision_transfer.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
