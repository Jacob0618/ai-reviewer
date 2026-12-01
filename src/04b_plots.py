from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

ROOT = Path(__file__).resolve().parent.parent
SUMMARY_PATH = ROOT / "results" / "analysis_summary.json"
FIG_DIR = ROOT / "paper" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

ALL_MODELS = [
    "gemini-2.5-flash",
    "gemini-3-flash-preview",
    "gemini-3.1-flash-lite",
    "gemini-3.1-pro-preview",
    "gemini-3.6-flash",
    "gemini-3.8-flash",
    "gemini-4-hydrogen",
]
THINKING_MODELS = [
    "gemini-2.5-flash",
    "gemini-3-flash-preview",
    "gemini-3.1-pro-preview",
    "gemini-3.6-flash",
    "gemini-3.8-flash",
    "gemini-4-hydrogen",
]
SHORT = {
    "gemini-2.5-flash": "2.5-Flash",
    "gemini-3-flash-preview": "3.0-Flash",
    "gemini-3.1-flash-lite": "3.1-Lite*",
    "gemini-3.1-pro-preview": "3.1-Pro",
    "gemini-3.6-flash": "3.6-Flash",
    "gemini-3.8-flash": "3.8-Flash",
    "gemini-4-hydrogen": "4-Hydro",
}
ASPECT_PRETTY = {
    "novelty_conceptual": "Novelty (Conceptual)",
    "novelty_incremental": "Novelty (Incremental)",
    "theory_rigor": "Theory & Proof Rigor",
    "method_clarity": "Method Clarity",
    "experimental_design": "Experimental Design",
    "baselines_fairness": "Baselines & Fairness",
    "ablations_mechanism": "Ablations & Mechanism",
    "scale_generalization": "Scale & Generalization",
    "statistical_rigor": "Statistical Rigor",
    "efficiency_compute": "Efficiency & Compute",
    "writing_structure": "Writing & Consistency",
    "related_work": "Related Work Coverage",
    "limitations_ethics": "Limitations & Ethics",
    "reproducibility_code": "Reproducibility & Code",
    "empirical_gains": "Empirical Gains",
    "overclaiming_scope": "Overclaiming & Scope",
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})


def plot_fig1(s: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.3))
    x = np.arange(len(ALL_MODELS))
    labels = [SHORT[m] for m in ALL_MODELS]

    # (a) P1 vs P3 OA + Clear Accept bars
    ax = axes[0]
    p1 = s["rq1"]["by_prompt"]["P1_iclr2027_4pt"]["models"]
    p3 = s["rq1"]["by_prompt"]["P3_constructive_4pt"]["models"]
    oa_p1 = [p1[m]["mean_oa"] for m in ALL_MODELS]
    oa_p3 = [p3[m]["mean_oa"] for m in ALL_MODELS]
    ca_p1 = [p1[m]["clear_accept_rate"] * 100 for m in ALL_MODELS]

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.bar(x, ca_p1, width=0.45, color="#cbd5e1", alpha=0.65, label="P1 Clear Accept (=4, %)")
    ax2.set_ylabel("Clear Accept Rate (=4, %)", color="#64748b")
    ax2.set_ylim(0, 95)
    ax2.tick_params(axis="y", colors="#64748b")

    ax.plot(x, oa_p3, "-s", color="#0f766e", lw=2.2, ms=6, label="P3 Constructive (1–4)")
    ax.plot(x, oa_p1, "-o", color="#b91c1c", lw=2.4, ms=6.5, label="P1 ICLR 2027 (1–4)")
    for xi, v1, v3 in zip(x, oa_p1, oa_p3):
        ax.annotate(f"{v1:.2f}", (xi, v1), xytext=(0, -13), textcoords="offset points", ha="center", fontsize=7.8, color="#991b1b", fontweight="bold")
        ax.annotate(f"{v3:.2f}", (xi, v3), xytext=(0, 6), textcoords="offset points", ha="center", fontsize=7.5, color="#0f766e")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=28, ha="right", fontsize=8.5)
    ax.set_ylim(2.15, 4.15)
    ax.set_ylabel("Mean Overall Score (1–4)")
    ax.set_title("(a) Generational Harshness & Prompt Shift")
    ax.set_zorder(ax2.get_zorder() + 1)
    ax.patch.set_visible(False)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="lower left", fontsize=7.5, frameon=True, framealpha=0.9)

    # (b) Cohort zero-leakage invariance (P1)
    ax = axes[1]
    coh_cfg = [
        ("A_iclr2027_oa3", "Cohort A: ICLR 2027 OA≈3 (n=20)", "#2563eb", "-o"),
        ("B_iclr_human_text", "Cohort B: ICLR 17–25 Human (n=20)", "#7c3aed", "-^"),
        ("C_arxiv_fresh_202611", "Cohort C: Nov 2026 arXiv (n=10)", "#d97706", "-D"),
    ]
    for cid, lbl, col, sty in coh_cfg:
        vals = [s["rq1"]["by_cohort_p1"][cid][m]["mean_oa"] for m in ALL_MODELS]
        ax.plot(x, vals, sty, color=col, lw=2.0, ms=5.5, label=lbl)
    hu_a = s["rq1"]["human_alignment"]["gemini-4-hydrogen"]["cohortA_human_mean"]
    ax.axhline(hu_a, ls="--", color="#334155", lw=1.3, label=f"Cohort A Human Mean ({hu_a:.2f})")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=28, ha="right", fontsize=8.5)
    ax.set_ylim(2.15, 4.15)
    ax.set_ylabel("Mean Overall Score (P1, 1–4)")
    ax.set_title("(b) Zero-Leakage Robustness Across Cohorts")
    ax.legend(loc="lower left", fontsize=7.4, frameon=True, framealpha=0.9)

    # (c) Thinking tokens vs OA & High-Severity Weaknesses
    ax = axes[2]
    thk = [p1[m]["mean_think"] / 1000.0 for m in ALL_MODELS]
    hsev = [s["rq2"]["grounding_p1"][m]["high_sev_weakness_share"] * 100 for m in ALL_MODELS]
    cols = ["#94a3b8" if "lite" in m else ("#dc2626" if "hydrogen" in m else "#2563eb") for m in ALL_MODELS]
    ax.scatter(thk, oa_p1, s=[v * 5.5 for v in hsev], c=cols, alpha=0.85, edgecolors="#0f172a", lw=1.0)
    offsets = {
        "gemini-2.5-flash": (8, 4), "gemini-3-flash-preview": (-14, 12), "gemini-3.1-flash-lite": (-4, -24),
        "gemini-3.1-pro-preview": (8, -14), "gemini-3.6-flash": (8, 6), "gemini-3.8-flash": (-16, -22),
        "gemini-4-hydrogen": (-56, 12),
    }
    for m, tx, oy, hs in zip(ALL_MODELS, thk, oa_p1, hsev):
        dx, dy = offsets[m]
        ax.annotate(f"{SHORT[m]}\n({hs:.0f}% high-sev)", (tx, oy), xytext=(dx, dy),
                    textcoords="offset points", fontsize=7.4, fontweight="bold" if "hydrogen" in m else "normal")
    ax.set_xlabel("Mean Thinking Tokens (×1,000, P1)")
    ax.set_ylabel("Mean Overall Score (P1, 1–4)")
    ax.set_xlim(-0.35, 4.85)
    ax.set_ylim(2.35, 3.75)
    ax.set_title("(c) Thinking Budget vs. Score & Severity")
    ax.text(0.04, 0.06, "Bubble size = % High-Severity Weaknesses\nPooled thinking–weakness ρ = +0.67 (p < 1e-39)\n*3.1-Lite = Non-Thinking control",
            transform=ax.transAxes, fontsize=7.3, bbox=dict(boxstyle="round,pad=0.35", fc="#f8fafc", ec="#cbd5e1"))

    plt.tight_layout()
    out = FIG_DIR / "fig1_harshness_trajectory.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out}")


def plot_fig2(s: dict) -> None:
    # Sort 16 aspects by delta (4-Hydrogen - 2.5-Flash) descending
    trends = s["rq2"]["aspect_trends_p1"]
    ordered_asps = sorted(trends.keys(), key=lambda a: trends[a]["delta_40_25"], reverse=True)
    prev = s["rq2"]["p1_weakness_prevalence"]
    mat = np.array([[prev[m][a] * 100 for m in ALL_MODELS] for a in ordered_asps])

    fig = plt.figure(figsize=(14.2, 6.2))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.45, 1.0], height_ratios=[1.0, 1.0], wspace=0.28, hspace=0.36)

    # (a) Heatmap spanning left column
    ax_h = fig.add_subplot(gs[:, 0])
    sns.heatmap(
        mat, ax=ax_h, cmap="YlOrRd", vmin=0, vmax=75, annot=True, fmt=".0f",
        annot_kws={"size": 7.8}, cbar_kws={"label": "Weakness Prevalence (% of 50 Papers)", "shrink": 0.85},
        xticklabels=[SHORT[m] for m in ALL_MODELS],
        yticklabels=[f"{ASPECT_PRETTY[a]} ({trends[a]['delta_40_25']*100:+.0f}pp)" for a in ordered_asps],
        linewidths=0.4, linecolor="white",
    )
    ax_h.set_xticklabels(ax_h.get_xticklabels(), rotation=28, ha="right", fontsize=8.5)
    ax_h.set_yticklabels(ax_h.get_yticklabels(), fontsize=8.3)
    ax_h.set_title("(a) 16-Aspect Weakness Prevalence Across Generations (P1, %)")

    # (b) Top-right: Emerging vs Decaying Trajectories (6 Thinking Models)
    ax_t = fig.add_subplot(gs[0, 1])
    xt = np.arange(len(THINKING_MODELS))
    t_lbls = [SHORT[m] for m in THINKING_MODELS]
    emerge = [
        ("baselines_fairness", "Baselines & Fairness (+22pp)", "#b91c1c", "-o"),
        ("writing_structure", "Writing & Consistency (+26pp)", "#dc2626", "--s"),
        ("statistical_rigor", "Statistical Rigor (+18pp)", "#ea580c", ":^"),
    ]
    decay = [
        ("scale_generalization", "Scale & Gen. (-30pp, ρ=-0.90)", "#1d4ed8", "-D"),
        ("limitations_ethics", "Limitations & Ethics (-28pp)", "#0284c7", "--v"),
    ]
    for a, lbl, col, sty in emerge + decay:
        vals = [prev[m][a] * 100 for m in THINKING_MODELS]
        ax_t.plot(xt, vals, sty, color=col, lw=2.0, ms=5, label=lbl)
    ax_t.set_xticks(xt)
    ax_t.set_xticklabels(t_lbls, rotation=22, ha="right", fontsize=8.2)
    ax_t.set_ylabel("Prevalence (%)")
    ax_t.set_ylim(-2, 84)
    ax_t.set_title("(b) Taste Pivot: Forensic Surge vs. Boilerplate Decay")
    ax_t.legend(loc="upper left", fontsize=6.7, ncol=2, frameon=True, framealpha=0.94, columnspacing=0.8)

    # (c) Bottom-right: Severity Inflation & Appendix Auditing vs Human
    ax_b = fig.add_subplot(gs[1, 1])
    x_all = np.arange(len(ALL_MODELS) + 1)
    lbl_all = [SHORT[m] for m in ALL_MODELS] + ["Human\n(B1+B2)"]
    g = s["rq2"]["grounding_p1"]
    hsev_vals = [g[m]["high_sev_weakness_share"] * 100 for m in ALL_MODELS] + [0.0]
    app_vals = [g[m]["reviews_targeting_appendix"] * 100 for m in ALL_MODELS] + [s["rq4"]["human_grounding"]["B_all"]["targets_appendix_rate"] * 100]

    w = 0.36
    ax_b.bar(x_all[:-1] - w / 2, hsev_vals[:-1], width=w, color="#dc2626", alpha=0.85, label="High-Severity Weakness Share (%)")
    ax_b.bar(x_all + w / 2, app_vals, width=w, color="#2563eb", alpha=0.82, label="Reviews Auditing Appendix (%)")
    for xi, v in zip(x_all[:-1], hsev_vals[:-1]):
        ax_b.text(xi - w / 2, v + 1.5, f"{v:.0f}", ha="center", fontsize=7.0, color="#991b1b")
    for xi, v in zip(x_all, app_vals):
        ax_b.text(xi + w / 2, v + 1.5, f"{v:.0f}", ha="center", fontsize=7.0, color="#1e40af")
    ax_b.set_xticks(x_all)
    ax_b.set_xticklabels(lbl_all, rotation=25, ha="right", fontsize=8.0)
    ax_b.set_ylim(0, 102)
    ax_b.set_ylabel("Percentage (%)")
    ax_b.set_title("(c) Severity Escalation & Appendix-Auditing Explosion")
    ax_b.legend(loc="upper left", fontsize=7.3, frameon=True, framealpha=0.9)

    out = FIG_DIR / "fig2_aspect_evolution.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out}")


def plot_fig3(s: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.9))
    lbls = [SHORT[m] for m in ALL_MODELS]

    rho = np.array(s["rq3"]["oa_spearman"])
    jacc = np.array(s["rq3"]["weakness_aspect_jaccard"])

    sns.heatmap(
        rho, ax=axes[0], cmap="Blues", vmin=0.25, vmax=1.0, annot=True, fmt=".2f",
        annot_kws={"size": 8.5}, xticklabels=lbls, yticklabels=lbls, square=True,
        cbar_kws={"label": "Spearman ρ (OA Score)", "shrink": 0.82}, linewidths=0.5,
    )
    axes[0].set_title("(a) Overall Score Rank Agreement (Spearman ρ)")
    axes[0].set_xticklabels(axes[0].get_xticklabels(), rotation=30, ha="right")
    # Highlight modern ranking cluster (3.1-Pro .. 4-Hydro)
    axes[0].add_patch(plt.Rectangle((3, 3), 4, 4, fill=False, edgecolor="#b91c1c", lw=2.2))

    sns.heatmap(
        jacc, ax=axes[1], cmap="YlGnBu", vmin=0.20, vmax=0.60, annot=True, fmt=".2f",
        annot_kws={"size": 8.5}, xticklabels=lbls, yticklabels=lbls, square=True,
        cbar_kws={"label": "Weakness Aspect Jaccard", "shrink": 0.82}, linewidths=0.5,
    )
    axes[1].set_title("(b) Weakness Critique Overlap (Aspect Jaccard)")
    axes[1].set_xticklabels(axes[1].get_xticklabels(), rotation=30, ha="right")
    # Highlight 4-Hydro row/col breakout
    axes[1].add_patch(plt.Rectangle((0, 6), 6, 1, fill=False, edgecolor="#dc2626", lw=2.2))
    axes[1].add_patch(plt.Rectangle((6, 0), 1, 6, fill=False, edgecolor="#dc2626", lw=2.2))

    fig.suptitle("Cross-Generational Hivemind Split: Tighter Score Ranking, Divergent Forensic Reasoning in Gen 4",
                 fontsize=11, fontweight="bold", y=1.02)
    plt.tight_layout()
    out = FIG_DIR / "fig3_hivemind_matrix.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out}")


def plot_fig4(s: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.4), gridspec_kw={"width_ratios": [1.3, 1.0]})

    # (a) Four-Quadrant Scatter on Cohort B (x = AI 4-Hydrogen prevalence, y = Human prevalence; arrow from 2.5 -> 4.0)
    ax = axes[0]
    quads = s["rq4"]["four_quadrants"]
    q_colors = {
        "Q1_Generational_Invariant": "#15803d",
        "Q3_Frontier_Emerging": "#dc2626",
        "Q3_Legacy_Decaying": "#2563eb",
        "Q4_Human_Unique": "#9333ea",
        "Q2_AI_Persistent_Bias": "#ea580c",
        "Q0_Rare_Both": "#64748b",
    }
    q_labels = {
        "Q1_Generational_Invariant": "Q1: Generational Invariants",
        "Q3_Frontier_Emerging": "Q3a: Frontier-Emerging (Gen 4↑)",
        "Q3_Legacy_Decaying": "Q3b: Legacy-Decaying (Gen 4↓)",
        "Q4_Human_Unique": "Q4: Human-Unique (AI Blindspot)",
        "Q0_Rare_Both": "Rare in Both",
    }
    ax.axvline(35, ls="--", color="#94a3b8", lw=1.1)
    ax.axhline(40, ls="--", color="#94a3b8", lw=1.1)
    ax.fill_between([35, 92], 40, 102, color="#dcfce7", alpha=0.30)
    ax.fill_between([-4, 35], 40, 102, color="#f3e8ff", alpha=0.30)

    seen = set()
    # Custom nudges to prevent overlapping text
    nudges = {
        "theory_rigor": (-4, 8), "ablations_mechanism": (-8, -14), "experimental_design": (5, 5),
        "efficiency_compute": (6, -5), "writing_structure": (-12, 8), "baselines_fairness": (5, -10),
        "scale_generalization": (-36, 7), "limitations_ethics": (6, 4), "method_clarity": (6, -3),
        "overclaiming_scope": (6, 4), "novelty_incremental": (6, 4), "related_work": (6, -11),
        "novelty_conceptual": (6, 4), "empirical_gains": (6, -10), "reproducibility_code": (6, -4),
        "statistical_rigor": (6, -6),
    }
    for a, d in quads.items():
        q = d["quadrant"]
        col = q_colors.get(q, "#64748b")
        x25 = d["ai_B_v25"] * 100
        x40 = d["ai_B_v40"] * 100
        yh = d["human_B_all"] * 100
        lbl = q_labels.get(q, q) if q not in seen else None
        seen.add(q)
        if abs(x40 - x25) >= 12:
            ax.annotate("", xy=(x40, yh), xytext=(x25, yh),
                        arrowprops=dict(arrowstyle="->", color=col, lw=1.3, alpha=0.75))
            ax.scatter([x25], [yh], s=26, facecolors="white", edgecolors=col, lw=1.2, zorder=3)
        ax.scatter([x40], [yh], s=68, color=col, edgecolors="#0f172a", lw=0.7, label=lbl, zorder=4)
        dx, dy = nudges.get(a, (5, 4))
        ax.annotate(ASPECT_PRETTY[a].replace(" & ", "/"), (x40, yh), xytext=(dx, dy),
                    textcoords="offset points", fontsize=7.4, color="#0f172a",
                    fontweight="bold" if q in ("Q1_Generational_Invariant", "Q4_Human_Unique") else "normal")

    ax.set_xlim(-4, 90)
    ax.set_ylim(-2, 102)
    ax.set_xlabel("AI Weakness Prevalence in 4-Hydrogen (%, arrows show 2.5 → 4.0 shift)")
    ax.set_ylabel("Human Reviewer Prevalence on Cohort B (%)")
    ax.set_title("(a) Four-Quadrant Taxonomy: AI Persistence vs. Human Ground Truth")
    ax.legend(loc="lower right", fontsize=7.4, frameon=True, framealpha=0.95)

    # (b) Pre-ChatGPT (B1) vs ICLR 2025 (B2) Sensitivity Check
    ax = axes[1]
    al = s["rq4"]["model_human_alignment"]
    xm = np.arange(len(ALL_MODELS))
    b1_rec = [al[m]["B1_pre_chatgpt"]["human_recall"] * 100 for m in ALL_MODELS]
    b2_rec = [al[m]["B2_iclr2025"]["human_recall"] * 100 for m in ALL_MODELS]
    b1_jac = [al[m]["B1_pre_chatgpt"]["jaccard"] * 100 for m in ALL_MODELS]
    b2_jac = [al[m]["B2_iclr2025"]["jaccard"] * 100 for m in ALL_MODELS]

    ax.plot(xm, b1_rec, "-o", color="#0f766e", lw=2.2, ms=6, label="Recall of Pre-ChatGPT Humans (B1, 2017–20)")
    ax.plot(xm, b2_rec, "--s", color="#14b8a6", lw=2.0, ms=5.5, label="Recall of ICLR 2025 Humans (B2)")
    ax.plot(xm, b1_jac, "-^", color="#7c3aed", lw=2.2, ms=6, label="Jaccard vs. Pre-ChatGPT Humans (B1)")
    ax.plot(xm, b2_jac, "--D", color="#a78bfa", lw=2.0, ms=5.5, label="Jaccard vs. ICLR 2025 Humans (B2)")
    for xi, r1, j1 in zip(xm, b1_rec, b1_jac):
        if xi in (0, 2, 6):
            dy_r = -14 if xi == 0 else (7 if xi == 6 else 8)
            dy_j = -14 if xi != 6 else -15
            ax.annotate(f"{r1:.1f}%", (xi, r1), xytext=(0, dy_r), textcoords="offset points", ha="center", fontsize=7.6, color="#0f766e", fontweight="bold")
            ax.annotate(f"{j1:.1f}%", (xi, j1), xytext=(0, dy_j), textcoords="offset points", ha="center", fontsize=7.6, color="#6d28d9", fontweight="bold")
    ax.set_xticks(xm)
    ax.set_xticklabels([SHORT[m] for m in ALL_MODELS], rotation=28, ha="right", fontsize=8.5)
    ax.set_ylim(16, 54)
    ax.set_ylabel("Paper-Level Aspect Alignment (%)")
    ax.set_title("(b) Pre-ChatGPT vs. ICLR 2025 Human Alignment")
    ax.legend(loc="upper left", fontsize=7.3, frameon=True, framealpha=0.92)

    plt.tight_layout()
    out = FIG_DIR / "fig4_four_quadrants.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out}")


def main() -> None:
    s = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    plot_fig1(s)
    plot_fig2(s)
    plot_fig3(s)
    plot_fig4(s)
    print("All 4 Phase-1 figures generated successfully.")


if __name__ == "__main__":
    main()
