from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
P1_REVIEWS = ROOT / "results" / "reviews_phase1.jsonl"
P2_EVALS = ROOT / "results" / "phase2_evals.jsonl"
P2_REVS = ROOT / "results" / "phase2_revisions.jsonl"
OUT_JSON = ROOT / "results" / "phase2_transfer_summary.json"
FIG_OUT = ROOT / "paper" / "figures" / "fig5_revision_transfer.png"

CONDS = [
    ("cond_25", "Rev by 2.5-Flash", "gemini-2.5-flash"),
    ("cond_30", "Rev by 3.0-Flash", "gemini-3-flash-preview"),
    ("cond_31p", "Rev by 3.1-Pro", "gemini-3.1-pro-preview"),
    ("cond_36", "Rev by 3.6-Flash", "gemini-3.6-flash"),
    ("cond_38", "Rev by 3.8-Flash", "gemini-3.8-flash"),
    ("cond_40", "Rev by 4-Hydro", "gemini-4-hydrogen"),
    ("cond_q1", "Rev by Q1 Checklist", "Q1_INVARIANT_CHECKLIST"),
]
EVAL_MODELS = [
    ("gemini-2.5-flash", "2.5-Flash"),
    ("gemini-3-flash-preview", "3.0-Flash"),
    ("gemini-3.1-pro-preview", "3.1-Pro"),
    ("gemini-3.6-flash", "3.6-Flash"),
    ("gemini-3.8-flash", "3.8-Flash"),
    ("gemini-4-hydrogen", "4-Hydro"),
]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})


def load_jsonl(p: Path) -> List[Dict[str, Any]]:
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def main() -> None:
    base_revs = {
        (r["paper_id"], r["model_id"]): r["review"]
        for r in load_jsonl(P1_REVIEWS)
        if r["prompt_id"] == "P2_classic_10pt"
    }
    evals = load_jsonl(P2_EVALS)
    revs_meta = load_jsonl(P2_REVS)
    papers = sorted({r["paper_id"] for r in revs_meta})

    # Map (paper_id, cond_id, eval_model) -> eval rec
    ev_map = {(e["paper_id"], e["cond_id"], e["eval_model"]): e for e in evals}

    n_c, n_e = len(CONDS), len(EVAL_MODELS)
    delta_oa = np.zeros((n_c, n_e))
    delta_snd = np.zeros((n_c, n_e))
    delta_prs = np.zeros((n_c, n_e))
    neg_rate = np.zeros((n_c, n_e))
    pos_rate = np.zeros((n_c, n_e))
    p_vals = np.ones((n_c, n_e))
    cell_details = {}

    for i, (cid, clbl, src_m) in enumerate(CONDS):
        for j, (em, elbl) in enumerate(EVAL_MODELS):
            diffs_oa, diffs_s, diffs_p = [], [], []
            for pid in papers:
                if (pid, cid, em) not in ev_map:
                    continue
                b = base_revs[(pid, em)]
                e = ev_map[(pid, cid, em)]
                diffs_oa.append(float(e["overall_score"]) - float(b["overall_score"]))
                if e.get("soundness") is not None and b.get("soundness") is not None:
                    diffs_s.append(float(e["soundness"]) - float(b["soundness"]))
                if e.get("presentation") is not None and b.get("presentation") is not None:
                    diffs_p.append(float(e["presentation"]) - float(b["presentation"]))
            arr = np.array(diffs_oa, dtype=float)
            delta_oa[i, j] = round(float(arr.mean()), 4)
            delta_snd[i, j] = round(float(np.mean(diffs_s)), 4) if diffs_s else 0.0
            delta_prs[i, j] = round(float(np.mean(diffs_p)), 4) if diffs_p else 0.0
            neg_rate[i, j] = round(float((arr < 0).mean()), 4)
            pos_rate[i, j] = round(float((arr > 0).mean()), 4)
            if np.any(arr != 0):
                _, p = stats.wilcoxon(arr)
                p_vals[i, j] = round(float(p), 4)
            cell_details[f"{cid}->{em}"] = {
                "n": len(arr),
                "mean_delta_oa": delta_oa[i, j],
                "std_delta_oa": round(float(arr.std(ddof=1)), 4) if len(arr) > 1 else 0.0,
                "pos_rate": pos_rate[i, j],
                "neg_rate": neg_rate[i, j],
                "wilcoxon_p": p_vals[i, j],
                "mean_delta_soundness": delta_snd[i, j],
                "mean_delta_presentation": delta_prs[i, j],
            }

    # Aggregate summary metrics for the 6x6 model-to-model block
    block6 = delta_oa[:6, :]
    self_gains = [float(block6[k, k]) for k in range(6)]
    fwd_vals = [float(block6[i, j]) for i in range(6) for j in range(6) if j > i]
    bwd_vals = [float(block6[i, j]) for i in range(6) for j in range(6) if j < i]
    row_means = {CONDS[i][0]: round(float(delta_oa[i, :].mean()), 4) for i in range(n_c)}
    row_to_40 = {CONDS[i][0]: round(float(delta_oa[i, 5]), 4) for i in range(n_c)}
    col_means = {EVAL_MODELS[j][0]: round(float(delta_oa[:, j].mean()), 4) for j in range(n_e)}

    # Per-paper pooled Wilcoxon comparing Q1 vs legacy (2.5 & 3.0) across all 6 evaluators
    q1_all, leg_all = [], []
    for pid in papers:
        for em, _ in EVAL_MODELS:
            b = float(base_revs[(pid, em)]["overall_score"])
            if (pid, "cond_q1", em) in ev_map and (pid, "cond_25", em) in ev_map:
                q1_all.append(float(ev_map[(pid, "cond_q1", em)]["overall_score"]) - b)
                leg_all.append(float(ev_map[(pid, "cond_25", em)]["overall_score"]) - b)
    q1_vs_25_p = float(stats.wilcoxon(np.array(q1_all) - np.array(leg_all))[1]) if np.any(np.array(q1_all) != np.array(leg_all)) else 1.0

    summary = {
        "n_papers": len(papers),
        "n_evals": len(evals),
        "cost_revisions_usd": round(sum(r.get("cost_usd", 0) for r in revs_meta), 4),
        "cost_evals_usd": round(sum(e.get("cost_usd", 0) for e in evals), 4),
        "conds": [c[0] for c in CONDS],
        "eval_models": [e[0] for e in EVAL_MODELS],
        "delta_oa_matrix": delta_oa.tolist(),
        "delta_soundness_matrix": delta_snd.tolist(),
        "delta_presentation_matrix": delta_prs.tolist(),
        "pos_rate_matrix": pos_rate.tolist(),
        "neg_rate_matrix": neg_rate.tolist(),
        "wilcoxon_p_matrix": p_vals.tolist(),
        "aggregates": {
            "mean_self_gain": round(float(np.mean(self_gains)), 4),
            "mean_forward_transfer": round(float(np.mean(fwd_vals)), 4),
            "mean_backward_transfer": round(float(np.mean(bwd_vals)), 4),
            "mean_neg_rate_6x6": round(float(neg_rate[:6, :].mean()), 4),
            "mean_neg_rate_forward": round(float(np.mean([neg_rate[i, j] for i in range(6) for j in range(6) if j > i])), 4),
            "row_mean_delta_oa": row_means,
            "row_delta_on_4_hydrogen": row_to_40,
            "col_mean_delta_oa": col_means,
            "q1_vs_25_pooled_wilcoxon_p": round(q1_vs_25_p, 4),
        },
        "cells": cell_details,
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {OUT_JSON}")

    # Print readable matrix
    print("\n=== Phase 2 Revision Transfer Matrix (Mean Δ OA on 1-10 scale, n=12 papers) ===")
    hdr = "Condition           | " + " | ".join(f"{el:9s}" for _, el in EVAL_MODELS) + " | Mean Δ  | Neg%"
    print(hdr)
    print("-" * len(hdr))
    for i, (cid, clbl, _) in enumerate(CONDS):
        vals = " | ".join(f"{delta_oa[i,j]:+9.2f}" for j in range(n_e))
        print(f"{clbl:19s} | {vals} | {delta_oa[i].mean():+7.2f} | {neg_rate[i].mean()*100:4.1f}%")
    print("\nAggregates:", json.dumps(summary["aggregates"], indent=2))

    # Plot Fig 5 (2-panel: Left 7x6 Heatmap, Right Mean Transfer & Gain on 4-Hydro bar comparison)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.1), gridspec_kw={"width_ratios": [1.35, 1.0]})

    ax = axes[0]
    vmax = max(0.8, float(np.max(np.abs(delta_oa))) + 0.1)
    annot = np.empty((n_c, n_e), dtype=object)
    for i in range(n_c):
        for j in range(n_e):
            star = "*" if p_vals[i, j] < 0.05 else ""
            annot[i, j] = f"{delta_oa[i,j]:+.2f}{star}\n({neg_rate[i,j]*100:.0f}%↓)"
    sns.heatmap(
        delta_oa, ax=ax, cmap="RdBu_r", center=0.0, vmin=-vmax, vmax=vmax,
        annot=annot, fmt="", annot_kws={"size": 7.6},
        xticklabels=[e[1] for e in EVAL_MODELS],
        yticklabels=[c[1] for c in CONDS],
        cbar_kws={"label": "Mean Δ Overall Score (1–10 Scale)", "shrink": 0.85},
        linewidths=0.6, linecolor="white",
    )
    ax.axhline(6, color="#0f172a", lw=2.0)
    for k in range(6):
        ax.add_patch(plt.Rectangle((k, k), 1, 1, fill=False, edgecolor="#0f172a", lw=1.6, ls="--"))
    ax.set_xlabel("Evaluating Gemini Generation (Blind Re-Review)")
    ax.set_ylabel("Revision Advice Source (Fixed 3.6-Flash Editor)")
    ax.set_title("(a) 7×6 Cross-Generational Revision Transfer Matrix (*p<0.05; %↓=Harm Rate)")

    # Right panel: All-6 Mean Gain vs Gain on 4-Hydro + Soundness Gain
    ax2 = axes[1]
    y = np.arange(n_c)
    h = 0.28
    mean_all = [delta_oa[i, :].mean() for i in range(n_c)]
    gain_40 = [delta_oa[i, 5] for i in range(n_c)]
    snd_all = [delta_snd[i, :].mean() for i in range(n_c)]

    ax2.axvline(0, color="#334155", lw=1.0)
    ax2.barh(y - h, mean_all, height=h, color="#2563eb", alpha=0.88, label="Mean Δ OA (All 6 Evaluators)")
    ax2.barh(y, gain_40, height=h, color="#dc2626", alpha=0.88, label="Δ OA on Frontier 4-Hydro")
    ax2.barh(y + h, snd_all, height=h, color="#0f766e", alpha=0.80, label="Mean Δ Soundness (1–4 Scale)")
    for yi, m_v, g_v in zip(y, mean_all, gain_40):
        ax2.text(m_v + (0.02 if m_v >= 0 else -0.02), yi - h, f"{m_v:+.2f}", va="center",
                 ha="left" if m_v >= 0 else "right", fontsize=7.5, color="#1e40af", fontweight="bold")
        ax2.text(g_v + (0.02 if g_v >= 0 else -0.02), yi, f"{g_v:+.2f}", va="center",
                 ha="left" if g_v >= 0 else "right", fontsize=7.5, color="#991b1b")
    ax2.set_yticks(y)
    ax2.set_yticklabels([c[1] for c in CONDS], fontsize=8.5)
    ax2.invert_yaxis()
    ax2.set_xlim(-0.35, 0.44)
    ax2.set_xlabel("Mean Score Change (Δ vs. Original Manuscript P₀)")
    ax2.set_title("(b) Revision Utility Across Evaluators & Frontier 4-Hydro")
    ax2.legend(loc="lower left", fontsize=7.2, frameon=True, framealpha=0.94)

    plt.tight_layout()
    fig.savefig(FIG_OUT)
    plt.close(fig)
    print(f"Saved {FIG_OUT}")


if __name__ == "__main__":
    main()
