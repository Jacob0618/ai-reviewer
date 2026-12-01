#!/usr/bin/env python3
"""Generate publication-grade 3-panel Figure 7: Controlled E3_VERIFIED vs E3_CORRUPTED
Paired Counterfactual Verification & Two-Stage Emergence (Detection vs. Score Gating)."""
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
FIGS.mkdir(parents=True, exist_ok=True)

MODELS_6 = [
    ("gemini-2.5-flash", "2.5\nFlash"),
    ("gemini-3-flash-preview", "3.0\nFlash"),
    ("gemini-3.1-pro-preview", "3.1\nPro"),
    ("gemini-3.6-flash", "3.6\nFlash"),
    ("gemini-3.8-flash", "3.8\nFlash"),
    ("gemini-4-hydrogen", "4.0\nHydro"),
]


def main() -> None:
    s = json.loads((RESULTS / "phase3b_clean_audit_summary.json").read_text())
    bm = s["by_model"]
    bet = s["by_error_type"]

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.9,
    })

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.65), gridspec_kw={"width_ratios": [1.20, 1.22, 1.0]})
    plt.subplots_adjust(left=0.052, right=0.985, top=0.83, bottom=0.17, wspace=0.40)

    x = np.arange(len(MODELS_6))
    labels = [lbl for _, lbl in MODELS_6]

    # ---------- PANEL A: Paired Score Delta (Verified vs Corrupted) ----------
    ax = axes[0]
    w = 0.36
    dv = [bm[m]["dVer"][0] for m, _ in MODELS_6]
    dv_lo = [bm[m]["dVer"][0] - bm[m]["dVer"][1] for m, _ in MODELS_6]
    dv_hi = [bm[m]["dVer"][2] - bm[m]["dVer"][0] for m, _ in MODELS_6]
    dc = [bm[m]["dCorr"][0] for m, _ in MODELS_6]
    dc_lo = [bm[m]["dCorr"][0] - bm[m]["dCorr"][1] for m, _ in MODELS_6]
    dc_hi = [bm[m]["dCorr"][2] - bm[m]["dCorr"][0] for m, _ in MODELS_6]

    b1 = ax.bar(x - w/2, dv, width=w, color="#2E8B57", alpha=0.88, label="E3_VERIFIED (Exact Python Math)", edgecolor="#1B5E20", linewidth=0.7)
    b2 = ax.bar(x + w/2, dc, width=w, color="#C62828", alpha=0.86, label="E3_CORRUPTED (Single Planted Error)", edgecolor="#7F0000", linewidth=0.7)
    ax.errorbar(x - w/2, dv, yerr=[dv_lo, dv_hi], fmt="none", ecolor="#1B5E20", elinewidth=1.1, capsize=2.8, zorder=5)
    ax.errorbar(x + w/2, dc, yerr=[dc_lo, dc_hi], fmt="none", ecolor="#7F0000", elinewidth=1.1, capsize=2.8, zorder=5)
    ax.axhline(0, color="#333333", linewidth=0.9, zorder=2)

    # Annotate Gen 4 paired gap cleanly
    ax.annotate(
        "Paired Δ = −0.92**\n(p = 0.0098, 10/12 neg)",
        xy=(5 + w/2, -0.67),
        xytext=(2.95, -1.25),
        fontsize=8.3,
        fontweight="bold",
        color="#8E0000",
        ha="center",
        bbox=dict(boxstyle="round,pad=0.28", fc="#FFEBEE", ec="#C62828", lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#8E0000", lw=1.1, connectionstyle="arc3,rad=0.18"),
    )
    # Add compact bar values for Gen 4
    ax.text(5 - w/2, 0.63, "+0.25", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#1B5E20")
    ax.text(5 + w/2, -1.04, "−0.67", ha="center", va="top", fontsize=8.0, fontweight="bold", color="#8E0000")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylim(-1.45, 1.52)
    ax.set_ylabel("Mean Score Change vs. Original (1–10)", fontsize=9.2)
    ax.set_title("A. Paired Score Impact (12-Paper Bootstrap 95% CI)", fontsize=10.2, fontweight="bold", pad=9)
    ax.legend(loc="upper left", fontsize=7.8, frameon=True, framealpha=0.92, edgecolor="#CCCCCC")
    ax.grid(axis="y", linestyle="--", alpha=0.3)

    # ---------- PANEL B: Two-Stage Emergence (Detection vs Score Gating) ----------
    ax = axes[1]
    tp_pct = [100.0 * bm[m]["tp_exact_hit_both"] / 12.0 for m, _ in MODELS_6]
    fp_pct = [100.0 * bm[m]["fp_table_s1_both"] / 12.0 for m, _ in MODELS_6]
    pen = [-(bm[m]["paired_corr_minus_ver"][0]) for m, _ in MODELS_6]  # positive = penalty for error

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_color("#D84315")

    l1 = ax.plot(x, tp_pct, marker="o", markersize=6.5, linewidth=2.2, color="#1565C0", label="Exact Localization TP% (Corrupted)", zorder=5)
    l2 = ax.plot(x, fp_pct, marker="s", markersize=5.0, linewidth=1.6, linestyle="--", color="#2E7D32", label="False-Positive Math Flag% (Verified)", zorder=4)
    bars_p = ax2.bar(x, pen, width=0.42, color="#FF7043", alpha=0.35, edgecolor="#D84315", linewidth=0.9, label="Paired Error Penalty −(C − V)", zorder=2)

    for xi, tp in zip(x, tp_pct):
        off = 5.5 if xi != 4 else 6.0
        if xi == 5:
            ax.text(xi - 0.15, tp + 4.5, f"{tp:.0f}%", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#0D47A1")
        else:
            ax.text(xi, tp + off, f"{tp:.0f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#0D47A1")

    # Callout on 3.8-Flash: Detection without Score Gating!
    ax.annotate(
        "Stage 2 (3.8-Flash):\n83% detected, weak\nscore penalty (0.17 pts)",
        xy=(4, 83.3),
        xytext=(1.75, 68.0),
        fontsize=7.8,
        color="#333333",
        ha="center",
        bbox=dict(boxstyle="round,pad=0.26", fc="#FFF8E1", ec="#F9A825", lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#795548", lw=1.0, connectionstyle="arc3,rad=-0.12"),
    )
    ax.text(2.5, -13.5, "0% False Positives on Verified across all 6 generations (κ = 1.000)", ha="center", va="bottom", fontsize=7.6, color="#1B5E20", style="italic")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylim(-18, 122)
    ax2.set_ylim(-0.22, 1.48)
    ax2.axhline(0, color="#D84315", linewidth=0.6, linestyle=":", alpha=0.6)
    ax.set_ylabel("Blind Audit Rate (% of 12 Papers)", fontsize=9.2, color="#1565C0")
    ax2.set_ylabel("Paired Error Penalty: Ver − Corr (pts)", fontsize=8.8, color="#BF360C")
    ax.set_title("B. Two-Stage Emergence: Detection vs. Score Gating", fontsize=10.2, fontweight="bold", pad=9)
    # Combined legend
    handles = l1 + l2 + [bars_p]
    lbls = [h.get_label() for h in handles]
    ax.legend(handles, lbls, loc="upper left", fontsize=7.3, frameon=True, framealpha=0.92, edgecolor="#CCCCCC")
    ax.grid(axis="y", linestyle="--", alpha=0.25)

    # ---------- PANEL C: Breakdown by Planted Error Subtype ----------
    ax = axes[2]
    etypes = [
        ("TYPE_A_IMPOSSIBLE_TP", "Type A\nImpossible\nt(4) / p-val"),
        ("TYPE_B_IMPOSSIBLE_CI", "Type B\nMean Outside\n95% CI"),
        ("TYPE_C_CROSS_TABLE", "Type C\nCross-Table\nContradiction"),
    ]
    xe = np.arange(len(etypes))
    w3 = 0.26

    # Old-4 (2.5-3.6) mean, 3.8-Flash, 4-Hydrogen paired (Corr - Ver)
    old4_ids = ["gemini-2.5-flash", "gemini-3-flash-preview", "gemini-3.1-pro-preview", "gemini-3.6-flash"]
    v_old4 = [np.mean([bet[et][m]["C_minus_V"] for m in old4_ids]) for et, _ in etypes]
    v_38 = [bet[et]["gemini-3.8-flash"]["C_minus_V"] for et, _ in etypes]
    v_40 = [bet[et]["gemini-4-hydrogen"]["C_minus_V"] for et, _ in etypes]
    tp_38 = [bet[et]["gemini-3.8-flash"]["tp_both"] for et, _ in etypes]
    tp_40 = [bet[et]["gemini-4-hydrogen"]["tp_both"] for et, _ in etypes]

    ax.bar(xe - w3, v_old4, width=w3, color="#90A4AE", edgecolor="#455A64", linewidth=0.7, label="Gens 2.5–3.6 Mean")
    ax.bar(xe, v_38, width=w3, color="#FB8C00", alpha=0.88, edgecolor="#E65100", linewidth=0.7, label="3.8-Flash")
    ax.bar(xe + w3, v_40, width=w3, color="#B71C1C", alpha=0.90, edgecolor="#7F0000", linewidth=0.7, label="4-Hydrogen")
    ax.axhline(0, color="#333333", linewidth=0.9)

    for i in range(len(etypes)):
        # Annotate Gen 4 bar & TP count cleanly
        y4 = v_40[i]
        ax.text(xe[i] + w3, y4 - 0.06, f"{y4:+.2f}\n({tp_40[i]}/4)", ha="center", va="top", fontsize=7.6, fontweight="bold", color="#7F0000")
        y38 = v_38[i]
        if y38 >= 0:
            ax.text(xe[i], y38 + 0.04, f"{y38:+.2f}\n({tp_38[i]}/4)", ha="center", va="bottom", fontsize=7.3, color="#BF360C")
        else:
            ax.text(xe[i], y38 - 0.06, f"{y38:+.2f}\n({tp_38[i]}/4)", ha="center", va="top", fontsize=7.3, color="#BF360C")

    ax.set_xticks(xe)
    ax.set_xticklabels([lbl for _, lbl in etypes], fontsize=8.3)
    ax.set_ylim(-1.95, 0.90)
    ax.set_ylabel("Paired Score Shift: Corr − Ver (pts)", fontsize=9.2)
    ax.set_title("C. Error Subtype Sensitivity (TP/4)", fontsize=10.2, fontweight="bold", pad=9)
    ax.legend(loc="upper right", fontsize=7.6, frameon=True, framealpha=0.92, edgecolor="#CCCCCC")
    ax.grid(axis="y", linestyle="--", alpha=0.3)

    fig.suptitle(
        "Controlled Minimal-Pair Verification (E3_VERIFIED vs. E3_CORRUPTED, n = 12 Papers × 6 Gens = 144 Blind Reviews)",
        fontsize=11.4,
        fontweight="bold",
        y=0.97,
    )

    out_path = FIGS / "fig7_e3_paired_verification.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
