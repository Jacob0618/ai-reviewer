"""Phase 3d: Generate publication-grade 300 DPI Figure 6 — Counterfactual Factor Decomposition
and the Anti-Fabrication Phase Transition across 6 Gemini generations.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

ROOT = Path("/Users/qixuansun/Desktop/ai reviewer")
SUMMARY_PATH = ROOT / "results" / "phase3_factor_summary.json"
OUT_FIG = ROOT / "paper" / "figures" / "fig6_factor_decomposition.png"

MODELS = [
    ("gemini-2.5-flash", "2.5-Flash"),
    ("gemini-3-flash-preview", "3.0-Flash"),
    ("gemini-3.1-pro-preview", "3.1-Pro"),
    ("gemini-3.6-flash", "3.6-Flash"),
    ("gemini-3.8-flash", "3.8-Flash"),
    ("gemini-4-hydrogen", "4-Hydro"),
]

CONDS = [
    ("E2_ablations_mechanism", "E2: Mechanism Ablations", "experimental"),
    ("E5_efficiency_overhead", "E5: Efficiency & Compute", "experimental"),
    ("E1_baselines_sota", "E1: Strong Baselines", "experimental"),
    ("E4_scale_ood_generalization", "E4: Scale & OOD", "experimental"),
    ("E3_stat_rigor_seeds", "E3: 5-Seed Stat Rigor", "experimental"),
    ("N3_scope_honesty_limitations", "N3: Honesty & Scope", "non_experimental"),
    ("N2_method_formalism_clarity", "N2: Algo & Notation", "non_experimental"),
    ("N4_positioning_related_work", "N4: Prior-Work Taxonomy", "non_experimental"),
    ("N5_structural_inplace_polish", "N5: Narrative Polish", "non_experimental"),
    ("N1_theory_proofs", "N1: Theory & Proofs", "non_experimental"),
    ("C0_rhetorical_padding", "C0: Rhetorical Fluff (-)", "control_negative"),
    ("X_combo_universal", "X: Full Combo Upgrade", "combined"),
]

FAM_COLOR = {
    "experimental": "#1d4e89",
    "non_experimental": "#2a9d8f",
    "control_negative": "#d62828",
    "combined": "#7b2cbf",
}


def main() -> None:
    data = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    conds_data = data["conditions"]
    eval_sum = data["evaluator_summary"]

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "axes.titlesize": 9.8,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.8,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
    })

    fig = plt.figure(figsize=(17.2, 6.1), dpi=300)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.35, 1.08, 1.02], wspace=0.40)

    # ---------- Panel (a): 12x6 Heatmap ----------
    ax0 = fig.add_subplot(gs[0, 0])
    mat = np.zeros((len(CONDS), len(MODELS)))
    pmat = np.ones((len(CONDS), len(MODELS)))
    for i, (cid, _, _) in enumerate(CONDS):
        for j, (mid, _) in enumerate(MODELS):
            cell = conds_data[cid]["cells"][mid]
            mat[i, j] = cell["mean_d_oa"]
            pmat[i, j] = cell["wilcoxon_p"]

    im = ax0.imshow(mat, cmap="RdBu", vmin=-0.95, vmax=0.95, aspect="auto")
    ax0.set_xticks(range(len(MODELS)))
    ax0.set_xticklabels([lbl for _, lbl in MODELS], rotation=22, ha="right")
    ax0.set_yticks(range(len(CONDS)))
    ax0.set_yticklabels([lbl for _, lbl, _ in CONDS])

    for i in range(len(CONDS)):
        for j in range(len(MODELS)):
            val = mat[i, j]
            star = "*" if pmat[i, j] < 0.05 else ""
            txt_col = "white" if abs(val) >= 0.52 else "#111111"
            ax0.text(j, i, f"{val:+.2f}{star}", ha="center", va="center", color=txt_col, fontsize=7.6, fontweight="bold" if star else "normal")

    # Group separator lines
    for y_sep in [4.5, 9.5]:
        ax0.axhline(y_sep, color="#222222", lw=1.2, ls="--")
    # Highlight 4-Hydro column
    ax0.axvline(4.5, color="#b5172c", lw=1.6, ls="-")
    ax0.set_title("(a) 12×6 Causal Factor Effect Matrix (ΔOA, 1–10)", pad=8)
    cbar = fig.colorbar(im, ax=ax0, fraction=0.042, pad=0.02)
    cbar.set_label("Mean ΔOA (* p < 0.05)", fontsize=7.8)

    # ---------- Panel (b): Old5 vs Gen-4 Phase Transition Scatter ----------
    ax1 = fig.add_subplot(gs[0, 1])
    # Shaded quadrants
    ax1.axhspan(0.0, 0.35, xmin=0.0, xmax=1.0, color="#e9f7ef", alpha=0.55, zorder=0)
    ax1.axhspan(-1.02, 0.0, xmin=0.22, xmax=1.0, color="#fdecea", alpha=0.45, zorder=0)
    ax1.axhline(0.0, color="#333333", lw=1.0, ls="--", zorder=1)
    ax1.axvline(0.0, color="#888888", lw=0.8, ls=":", zorder=1)

    # Custom label offsets to guarantee zero overlap
    offsets = {
        "E2_ablations_mechanism": (8, 4),
        "N3_scope_honesty_limitations": (-18, -14),
        "E5_efficiency_overhead": (8, 4),
        "N2_method_formalism_clarity": (8, 5),
        "N4_positioning_related_work": (-66, -3),
        "N5_structural_inplace_polish": (-54, -4),
        "E1_baselines_sota": (8, -3),
        "E4_scale_ood_generalization": (8, -6),
        "C0_rhetorical_padding": (8, 4),
        "N1_theory_proofs": (-52, -4),
        "X_combo_universal": (-24, 9),
        "E3_stat_rigor_seeds": (-68, -14),
    }
    short_names = {
        "E2_ablations_mechanism": "E2 Ablations",
        "N3_scope_honesty_limitations": "N3 Honesty/Scope",
        "E5_efficiency_overhead": "E5 Efficiency",
        "N2_method_formalism_clarity": "N2 Algo/Notation",
        "N4_positioning_related_work": "N4 Prior-Work",
        "N5_structural_inplace_polish": "N5 Polish",
        "E1_baselines_sota": "E1 Baselines",
        "E4_scale_ood_generalization": "E4 Scale/OOD",
        "C0_rhetorical_padding": "C0 Fluff (-)",
        "N1_theory_proofs": "N1 Theory",
        "X_combo_universal": "X Combo",
        "E3_stat_rigor_seeds": "E3 5-Seed Stats",
    }
    markers = {"experimental": "o", "non_experimental": "s", "control_negative": "X", "combined": "D"}

    for cid, _, fam in CONDS:
        r = conds_data[cid]
        x = r["mean_old5"]
        y = r["mean_g4"]
        ax1.scatter(x, y, s=68, color=FAM_COLOR[fam], marker=markers[fam], edgecolors="white", linewidth=0.9, zorder=4)
        dx, dy = offsets[cid]
        ax1.annotate(
            short_names[cid],
            xy=(x, y),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=7.3,
            fontweight="bold" if cid in {"E2_ablations_mechanism", "N3_scope_honesty_limitations", "E3_stat_rigor_seeds", "X_combo_universal"} else "normal",
            color=FAM_COLOR[fam],
        )

    ax1.set_xlim(-0.08, 0.83)
    ax1.set_ylim(-1.04, 0.36)
    ax1.set_xlabel("Gen 2.5–3.8 Mean ΔOA (Legacy/Mid Reward)")
    ax1.set_ylabel("Gen 4 (4-Hydrogen) Mean ΔOA")
    ax1.set_title("(b) Anti-Fabrication Sign Flip: Legacy vs. Gen 4", pad=8)

    ax1.text(0.01, 0.27, "Universal Safe Zone\n(Rewarded across all gens)", fontsize=7.2, color="#1b5e20", fontweight="bold")
    ax1.text(0.32, -0.25, "Forensic Sign-Flip Zone\n(Boosts Gen 2.5–3.8;\nPenalized by Gen 4)", fontsize=7.0, color="#9b1c1c", fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.25", fc="#fff5f5", ec="#e5989b", lw=0.7, alpha=0.9))

    handles = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=FAM_COLOR["experimental"], markersize=7, label="Experimental (E1–E5)"),
        plt.Line2D([0], [0], marker="s", color="w", markerfacecolor=FAM_COLOR["non_experimental"], markersize=7, label="Non-Exp (N1–N5)"),
        plt.Line2D([0], [0], marker="X", color="w", markerfacecolor=FAM_COLOR["control_negative"], markersize=7, label="Negative Control (C0)"),
        plt.Line2D([0], [0], marker="D", color="w", markerfacecolor=FAM_COLOR["combined"], markersize=6.5, label="Combo (X)"),
    ]
    ax1.legend(handles=handles, loc="lower left", fontsize=6.8, frameon=True, framealpha=0.95)
    ax1.grid(alpha=0.22)

    # ---------- Panel (c): Generational Trajectory + Forensic Detection ----------
    ax2 = fig.add_subplot(gs[0, 2])
    xs = np.arange(len(MODELS))
    exp5 = [eval_sum[m]["exp5_mean"] for m, _ in MODELS]
    non5 = [eval_sum[m]["nonexp5_mean"] for m, _ in MODELS]
    c0 = [eval_sum[m]["c0_mean"] for m, _ in MODELS]
    xc = [eval_sum[m]["xcombo_mean"] for m, _ in MODELS]
    for_rate = [eval_sum[m]["forensic_rate_pct"] for m, _ in MODELS]

    ax2.axhline(0.0, color="#444444", lw=0.9, ls="--")
    l1, = ax2.plot(xs, exp5, "-o", color="#1d4e89", lw=2.0, markersize=5.5, label="Exp5 Mean (E1–E5)")
    l2, = ax2.plot(xs, non5, "-s", color="#2a9d8f", lw=2.0, markersize=5.5, label="Non-Exp5 Mean (N1–N5)")
    l3, = ax2.plot(xs, xc, "--D", color="#7b2cbf", lw=1.6, markersize=5.0, label="X_Combo Upgrade")
    l4, = ax2.plot(xs, c0, ":X", color="#d62828", lw=1.7, markersize=6.0, label="C0 Rhetorical Fluff (-)")

    ax2.set_xticks(xs)
    ax2.set_xticklabels([lbl for _, lbl in MODELS], rotation=22, ha="right")
    ax2.set_ylabel("Mean ΔOA Across Interventions (1–10)")
    ax2.set_ylim(-0.98, 1.48)
    ax2.grid(alpha=0.22)

    ax2b = ax2.twinx()
    ax2b.bar(xs, for_rate, width=0.48, color="#e76f51", alpha=0.19, zorder=0)
    l5, = ax2b.plot(xs, for_rate, "-^", color="#c8553d", lw=1.6, markersize=5.0, alpha=0.88, label="Forensic Flag Rate (%)")
    ax2b.set_ylabel("Forensic Inconsistency Flag Rate (%)", color="#a83c24")
    ax2b.tick_params(axis="y", labelcolor="#a83c24")
    ax2b.set_ylim(0, 125)
    ax2b.annotate("87.5%", xy=(5, 87.5), xytext=(3.85, 102), fontsize=7.8, fontweight="bold", color="#a83c24",
                  arrowprops=dict(arrowstyle="->", color="#a83c24", lw=0.9))

    ax2.set_title("(c) Family Gain Decay vs. Forensic Surge", pad=8)
    lines = [l1, l2, l3, l4, l5]
    ax2.legend(lines, [l.get_label() for l in lines], loc="upper left", ncol=2, fontsize=6.4, frameon=True, framealpha=0.94, columnspacing=0.8)

    fig.subplots_adjust(left=0.140, right=0.950, top=0.89, bottom=0.14)
    fig.savefig(OUT_FIG, dpi=300)
    plt.close(fig)
    print(f"Saved {OUT_FIG} ({OUT_FIG.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
