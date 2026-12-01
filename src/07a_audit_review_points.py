#!/usr/bin/env python3
"""
Zero-cost empirical audit of all 4 reviewer points on existing Phase 1-3 logs.
Writes results/review_audit_diagnostics.json and prints key findings.
"""
from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"

MODELS_6 = [
    "gemini-2.5-flash",
    "gemini-3-flash-preview",
    "gemini-3.1-pro-preview",
    "gemini-3.6-flash",
    "gemini-3.8-flash",
    "gemini-4-hydrogen",
]
MODELS_7 = [
    "gemini-2.5-flash",
    "gemini-3-flash-preview",
    "gemini-3.1-flash-lite",
    "gemini-3.1-pro-preview",
    "gemini-3.6-flash",
    "gemini-3.8-flash",
    "gemini-4-hydrogen",
]
GEN_ORDER = {
    "gemini-2.5-flash": 0,
    "gemini-3-flash-preview": 1,
    "gemini-3.1-pro-preview": 2,
    "gemini-3.6-flash": 3,
    "gemini-3.8-flash": 4,
    "gemini-4-hydrogen": 5,
}
SOURCE_TO_MODEL = {
    "cond_25": "gemini-2.5-flash",
    "cond_30": "gemini-3-flash-preview",
    "cond_31p": "gemini-3.1-pro-preview",
    "cond_36": "gemini-3.6-flash",
    "cond_38": "gemini-3.8-flash",
    "cond_40": "gemini-4-hydrogen",
}


def load_jsonl(path: Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def get_phase1_score(r: dict):
    rev = r.get("review") or {}
    for k in ("overall_rating", "overall_score", "rating", "score"):
        if rev.get(k) is not None:
            return float(rev[k])
    return None


def paired_paper_bootstrap(paper_vals: list[float], n_boot: int = 10000, seed: int = 42):
    arr = np.asarray(paper_vals, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(arr.mean()), float(lo), float(hi)


def audit_point2_phase2_decomposition(phase1, phase2):
    print("\n================ POINT 2: PHASE 2 FIXED-EFFECTS DECOMPOSITION ================")
    orig = {}
    for r in phase1:
        if r.get("prompt_id") == "P2_classic_10pt":
            sc = get_phase1_score(r)
            if sc is not None:
                orig[(r["paper_id"], r["model_id"])] = sc

    deltas = {}
    papers = sorted({r["paper_id"] for r in phase2})
    sources = sorted({r["cond_id"] for r in phase2})
    # Inspect actual source_model mapping in phase2
    cond_to_src = {}
    for r in phase2:
        p, s, e = r["paper_id"], r["cond_id"], r["eval_model"]
        cond_to_src[s] = r.get("source_model")
        deltas[(p, s, e)] = float(r["overall_score"]) - orig[(p, e)]

    print(f"Papers ({len(papers)}): {papers}")
    print(f"Sources ({len(sources)}): {cond_to_src}")
    s6 = [s for s in sources if cond_to_src.get(s) in GEN_ORDER]
    s6 = sorted(s6, key=lambda s: GEN_ORDER[cond_to_src[s]])
    q1_cond = [s for s in sources if s not in s6][0]

    print("\n--- Evaluator Mean Delta (across 6 single-model sources, paired paper bootstrap) ---")
    eval_fe = {}
    for e in MODELS_6:
        pvals = [float(np.mean([deltas[(p, s, e)] for s in s6])) for p in papers]
        m, lo, hi = paired_paper_bootstrap(pvals)
        eval_fe[e] = {"mean": m, "ci": [lo, hi]}
        print(f"  Eval {e:24s}: mean={m:+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]")

    print("\n--- Source Mean Delta (raw AND within-(paper, eval) demeaned, paired paper bootstrap) ---")
    src_stats = {}
    for s in s6 + [q1_cond]:
        pvals_raw = [float(np.mean([deltas[(p, s, e)] for e in MODELS_6])) for p in papers]
        pvals_dm = [
            float(np.mean([deltas[(p, s, e)] - np.mean([deltas[(p, s2, e)] for s2 in s6]) for e in MODELS_6]))
            for p in papers
        ]
        m, lo, hi = paired_paper_bootstrap(pvals_raw)
        md, lod, hid = paired_paper_bootstrap(pvals_dm)
        src_stats[s] = {"raw": [m, lo, hi], "within_pe": [md, lod, hid]}
        print(f"  Src {s:18s}: raw={m:+.3f} [{lo:+.3f}, {hi:+.3f}] | within-(p,e)={md:+.3f} [{lod:+.3f}, {hid:+.3f}]")

    print("\n--- Raw vs Within-(Paper, Evaluator) Direction Contrast (Forward vs Self vs Backward) ---")
    direction_res = {}
    for label, demean in [("raw", False), ("within_pe", True)]:
        print(f"  [{label}]")
        direction_res[label] = {}
        for bname, fn in [
            ("forward", lambda gs, ge: ge > gs),
            ("self", lambda gs, ge: ge == gs),
            ("backward", lambda gs, ge: ge < gs),
        ]:
            pvals = []
            for p in papers:
                vals = []
                for e in MODELS_6:
                    ge = GEN_ORDER[e]
                    pe_mean = np.mean([deltas[(p, s2, e)] for s2 in s6])
                    for s in s6:
                        gs = GEN_ORDER[cond_to_src[s]]
                        if fn(gs, ge):
                            vals.append(deltas[(p, s, e)] - (pe_mean if demean else 0.0))
                pvals.append(float(np.mean(vals)))
            m, lo, hi = paired_paper_bootstrap(pvals)
            direction_res[label][bname] = [m, lo, hi]
            print(f"    {bname:10s}: {m:+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]")

    # Direct paired contrast on interior evaluators (3.0, 3.1-Pro, 3.6, 3.8)
    interior = ["gemini-3-flash-preview", "gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.8-flash"]
    p_fwd_minus_bwd = []
    for p in papers:
        diffs = []
        for e in interior:
            ge = GEN_ORDER[e]
            fwd = [deltas[(p, s, e)] for s in s6 if ge > GEN_ORDER[cond_to_src[s]]]
            bwd = [deltas[(p, s, e)] for s in s6 if ge < GEN_ORDER[cond_to_src[s]]]
            diffs.append(np.mean(fwd) - np.mean(bwd))
        p_fwd_minus_bwd.append(float(np.mean(diffs)))
    m_fb, lo_fb, hi_fb = paired_paper_bootstrap(p_fwd_minus_bwd)
    p_wilc_fb = float(stats.wilcoxon(p_fwd_minus_bwd)[1])
    print(f"\n  Interior Evaluators (3.0..3.8) paired (Forward - Backward): {m_fb:+.4f} [{lo_fb:+.4f}, {hi_fb:+.4f}], Wilcoxon p={p_wilc_fb:.4f}")

    # Also test: within each evaluator e, what is slope on source generation g_s?
    print("\n--- Per-Evaluator Mean Delta by Source & Within-Evaluator Slope on g_s ---")
    per_eval = {}
    for e in MODELS_6:
        row = {s: float(np.mean([deltas[(p, s, e)] for p in papers])) for s in s6 + [q1_cond]}
        slopes = [float(np.polyfit([GEN_ORDER[cond_to_src[s]] for s in s6], [deltas[(p, s, e)] for s in s6], 1)[0]) for p in papers]
        sm, slo, shi = paired_paper_bootstrap(slopes)
        per_eval[e] = {"by_source": row, "slope_gs": [sm, slo, shi]}
        s_str = " ".join(f"{s.replace('cond_','')}:{row[s]:+.2f}" for s in s6 + [q1_cond])
        print(f"  {e:22s}: {s_str} | slope(g_s)={sm:+.4f} [{slo:+.4f}, {shi:+.4f}]")

    # Variance decomposition (R^2) across 6x6x12 = 432 cells
    rows = []
    for p in papers:
        for s in s6:
            gs = GEN_ORDER[cond_to_src[s]]
            for e in MODELS_6:
                ge = GEN_ORDER[e]
                rows.append((p, s, e, gs, ge, ge - gs, abs(ge - gs), deltas[(p, s, e)]))
    y = np.array([r[7] for r in rows])
    ss_tot = float(np.sum((y - y.mean()) ** 2))

    def r2_of(key_fn):
        g = defaultdict(list)
        for r in rows:
            g[key_fn(r)].append(r[7])
        pred = np.array([np.mean(g[key_fn(r)]) for r in rows])
        return float(np.sum((pred - y.mean()) ** 2) / ss_tot)

    # Compute sequential ANOVA SS (orthogonal balanced design! 12 x 6 x 6 is completely balanced!)
    r2_p = r2_of(lambda r: r[0])
    r2_e = r2_of(lambda r: r[2])
    r2_s = r2_of(lambda r: r[1])
    # Interaction S x E (orthogonal to main effects in balanced design)
    mean_y = y.mean()
    g_e = {e: np.mean([r[7] for r in rows if r[2] == e]) for e in MODELS_6}
    g_s = {s: np.mean([r[7] for r in rows if r[1] == s]) for s in s6}
    g_es = {(e, s): np.mean([r[7] for r in rows if r[2] == e and r[1] == s]) for e in MODELS_6 for s in s6}
    ss_es_inter = sum((g_es[(r[2], r[1])] - g_e[r[2]] - g_s[r[1]] + mean_y) ** 2 for r in rows)
    r2_es_inter = float(ss_es_inter / ss_tot)
    print(f"\n--- Orthogonal Balanced ANOVA Variance Decomposition (N=432 = 12 papers x 6 sources x 6 evals) ---")
    print(f"  R^2 Paper FE:            {r2_p:.4f} ({100*r2_p:.1f}%)")
    print(f"  R^2 Evaluator FE:        {r2_e:.4f} ({100*r2_e:.1f}%)")
    print(f"  R^2 Source FE:           {r2_s:.4f} ({100*r2_s:.1f}%)")
    print(f"  R^2 Source x Eval inter: {r2_es_inter:.4f} ({100*r2_es_inter:.1f}%)")

    # Within-(paper, evaluator) slope on signed gap (g_e - g_s) and |g_e - g_s|
    slope_gap_pp, slope_abs_pp = [], []
    for p in papers:
        xg, xa, yd = [], [], []
        for e in MODELS_6:
            ge = GEN_ORDER[e]
            ys_e = [deltas[(p, s, e)] for s in s6]
            ym = np.mean(ys_e)
            gaps_e = [ge - GEN_ORDER[cond_to_src[s]] for s in s6]
            abs_e = [abs(ge - GEN_ORDER[cond_to_src[s]]) for s in s6]
            gm, am = np.mean(gaps_e), np.mean(abs_e)
            for gv, av, yv in zip(gaps_e, abs_e, ys_e):
                xg.append(gv - gm)
                xa.append(av - am)
                yd.append(yv - ym)
        xg, xa, yd = np.array(xg), np.array(xa), np.array(yd)
        slope_gap_pp.append(float(np.dot(xg, yd) / np.dot(xg, xg)))
        slope_abs_pp.append(float(np.dot(xa, yd) / np.dot(xa, xa)))

    mg, log, hig = paired_paper_bootstrap(slope_gap_pp)
    ma, loa, hia = paired_paper_bootstrap(slope_abs_pp)
    print(f"  Within-(Paper,Eval) slope on signed gap (g_e - g_s): {mg:+.4f}/gen [{log:+.4f}, {hig:+.4f}] (Wilc p={stats.wilcoxon(slope_gap_pp)[1]:.4f})")
    print(f"  Within-(Paper,Eval) slope on |g_e - g_s|:            {ma:+.4f}/gen [{loa:+.4f}, {hia:+.4f}] (Wilc p={stats.wilcoxon(slope_abs_pp)[1]:.4f})")

    # Within Gen 4 specifically (paired paper bootstrap for each source)
    print("\n--- Gen 4 Evaluator Only (paired bootstrap across 12 papers) ---")
    for s in s6 + [q1_cond]:
        pvals = [deltas[(p, s, "gemini-4-hydrogen")] for p in papers]
        m, lo, hi = paired_paper_bootstrap(pvals)
        print(f"  Gen4 <- {s:18s}: {m:+.3f} [{lo:+.3f}, {hi:+.3f}]")

    # Within Gen 4: Old sources (2.5..3.8) vs Self (4.0) vs Q1
    p_g4_old_minus_self = [float(np.mean([deltas[(p, s, "gemini-4-hydrogen")] for s in s6[:-1]]) - deltas[(p, s6[-1], "gemini-4-hydrogen")]) for p in papers]
    m_os, lo_os, hi_os = paired_paper_bootstrap(p_g4_old_minus_self)
    print(f"  Gen4 paired (Mean Old-5 sources - Self 4.0 source): {m_os:+.4f} [{lo_os:+.4f}, {hi_os:+.4f}]")

    return {
        "eval_fe": eval_fe,
        "src_stats": src_stats,
        "direction_res": direction_res,
        "interior_fwd_minus_bwd": {"mean": m_fb, "ci": [lo_fb, hi_fb], "wilcoxon_p": p_wilc_fb},
        "anova_r2": {"paper": r2_p, "evaluator": r2_e, "source": r2_s, "source_x_eval": r2_es_inter},
        "within_pe_slope_signed_gap": {"mean": mg, "ci": [log, hig], "wilcoxon_p": float(stats.wilcoxon(slope_gap_pp)[1])},
        "within_pe_slope_abs_gap": {"mean": ma, "ci": [loa, hia], "wilcoxon_p": float(stats.wilcoxon(slope_abs_pp)[1])},
    }


def audit_point3_calibration_baselines(corpus, phase1):
    print("\n================ POINT 3: CALIBRATION BASELINES & WIDE-RANGE TEST ================")
    coha = [p for p in corpus if p["cohort"] == "A_iclr2027_oa3"]
    cohb2 = [p for p in corpus if p.get("subcohort") == "iclr2025_structured"]

    p1_map, p2_map = {}, {}
    for r in phase1:
        sc = get_phase1_score(r)
        if sc is None:
            continue
        if r["prompt_id"] == "P1_iclr2027_4pt":
            p1_map[(r["paper_id"], r["model_id"])] = sc
        elif r["prompt_id"] == "P2_classic_10pt":
            p2_map[(r["paper_id"], r["model_id"])] = sc

    ha = np.array([p["human_rating_avg"] for p in coha], dtype=float)
    const3_err = np.abs(3.0 - ha)
    constmean_err = np.abs(ha.mean() - ha)
    print(f"Cohort A (n=20, 1-4 scale): human min={ha.min():.3f}, max={ha.max():.3f}, mean={ha.mean():.3f}, std={ha.std():.3f}")
    print(f"  Trivial constant-3.0 MAE:       {const3_err.mean():.4f} (max={const3_err.max():.4f})")
    print(f"  Oracle constant-mean(2.87) MAE: {constmean_err.mean():.4f}")

    coha_out = {"const3_mae": float(const3_err.mean()), "const_mean_mae": float(constmean_err.mean()), "models": {}}
    for m in MODELS_7:
        preds = np.array([p1_map[(p["paper_id"], m)] for p in coha])
        errs = np.abs(preds - ha)
        diff = errs - const3_err
        w = int(np.sum(diff < -1e-9))
        t = int(np.sum(np.abs(diff) <= 1e-9))
        l = int(np.sum(diff > 1e-9))
        nz = diff[np.abs(diff) > 1e-9]
        p_w = float(stats.wilcoxon(nz)[1]) if len(nz) > 0 else 1.0
        rho, _ = stats.spearmanr(preds, ha)
        coha_out["models"][m] = {
            "mean": float(preds.mean()), "mae": float(errs.mean()),
            "diff_vs_const3": float(diff.mean()), "wtl": [w, t, l], "wilcoxon_p": p_w,
            "spearman_rho": float(rho) if not np.isnan(rho) else 0.0,
        }
        print(f"  {m:24s}: mean={preds.mean():.2f}, MAE={errs.mean():.4f}, vs const-3={diff.mean():+.4f} (W/T/L={w}/{t}/{l}, p={p_w:.4f}), rho={rho:+.3f}")

    # Cohort B2 (1-10 scale, wide range 3.75..7.50)
    hb2 = np.array([float(np.mean(p["human_ratings"])) for p in cohb2])
    # Determine exact accept/reject label from human_reviews or corpus
    with open(RESULTS / "claims_human.jsonl") as f:
        hdec = {}
        for line in f:
            r = json.loads(line)
            if r["paper_id"].startswith("B2_"):
                hdec[r["paper_id"]] = r["human_decision"]
    y_acc = np.array([1 if "accept" in str(hdec.get(p["paper_id"], "")).lower() else 0 for p in cohb2])
    print(f"\nCohort B2 (n=10, 1-10 scale, WIDE RANGE): min={hb2.min():.2f}, max={hb2.max():.2f}, mean={hb2.mean():.2f}, std={hb2.std():.2f}")
    for p, ya in zip(cohb2, y_acc):
        print(f"  {p['paper_id']} dec={hdec.get(p['paper_id'])} (y={ya}) human={np.mean(p['human_ratings']):.2f} {p['human_ratings']}")
    c6 = float(np.abs(6.0 - hb2).mean())
    c55 = float(np.abs(5.5 - hb2).mean())
    cmean = float(np.abs(hb2.mean() - hb2).mean())
    print(f"  B2 Trivial baselines: const-6 MAE={c6:.3f}, const-5.5 MAE={c55:.3f}, oracle const-mean({hb2.mean():.2f}) MAE={cmean:.3f}")

    cohb2_out = {"const6_mae": c6, "const_mean_mae": cmean, "models": {}}
    print("\n--- Cohort B2 JOINT Calibration (MAE vs human 1-10) + Discrimination (Spearman rho & AUROC) ---")
    for m in MODELS_7:
        preds = np.array([p2_map[(p["paper_id"], m)] for p in cohb2])
        errs = np.abs(preds - hb2)
        mae = float(errs.mean())
        bias = float((preds - hb2).mean())
        rho, p_rho = stats.spearmanr(preds, hb2)
        auc = float(roc_auc_score(y_acc, preds))
        cohb2_out["models"][m] = {"mean": float(preds.mean()), "bias": bias, "mae": mae, "spearman_rho": float(rho), "spearman_p": float(p_rho), "auroc": auc}
        print(f"  {m:24s}: mean={preds.mean():.2f}, bias={bias:+.2f}, MAE={mae:.3f} (vs const-mean {mae-cmean:+.3f}), rho={rho:+.3f} (p={p_rho:.3f}), AUROC={auc:.3f}")

    return {"cohort_a": coha_out, "cohort_b2": cohb2_out}


def audit_point4_appendix_and_truncation(corpus, phase1, claims_ai, claims_human):
    print("\n================ POINT 4: APPENDIX DENOMINATORS & TRUNCATION AUDIT ================")
    by_id = {p["paper_id"]: p for p in corpus}
    cohb_ids = {p["paper_id"] for p in corpus if p["cohort"] == "B_iclr_human_text"}

    app_re = re.compile(r"\b(appendix|appendices|supplementary|supplement|app\.\s*[a-z0-9])\b", re.I)
    trunc_re = re.compile(r"\b(truncat\w*|cut\s*off|missing\s+(the\s+)?appendix|appendix\s+(is\s+)?(not\s+(included|provided|available)|missing|omitted)|incomplete\s+(manuscript|text|paper)|ends\s+abruptly|not\s+provided|not\s+included)\b", re.I)

    # Human on Cohort B
    h_revs = 0
    h_revs_app_raw = 0
    for p in corpus:
        if p["paper_id"] not in cohb_ids:
            continue
        for rev in p.get("human_reviews", []):
            h_revs += 1
            txt = " ".join(str(v) for v in rev.values() if isinstance(v, str)) if isinstance(rev, dict) else str(rev)
            if app_re.search(txt):
                h_revs_app_raw += 1

    h_claims_tot, h_claims_app = 0, 0
    h_revs_with_app_claim = set()
    h_revs_mined = set()
    for row in claims_human:
        rid = row["review_uid"]
        h_revs_mined.add(rid)
        for c in row.get("claims", []):
            h_claims_tot += 1
            if app_re.search(json.dumps(c)) or c.get("evidence_location") == "appendix" or c.get("cites_appendix"):
                h_claims_app += 1
                h_revs_with_app_claim.add(rid)

    print(f"HUMAN (Cohort B, 20 papers, {h_revs} reviews, {h_claims_tot} atomic claims):")
    print(f"  Raw review-level appendix mention:    {h_revs_app_raw}/{h_revs} ({100*h_revs_app_raw/h_revs:.1f}%)")
    print(f"  Mined review-level appendix claim:    {len(h_revs_with_app_claim)}/{len(h_revs_mined)} ({100*len(h_revs_with_app_claim)/len(h_revs_mined):.1f}%)")
    print(f"  Claim-level appendix mention:         {h_claims_app}/{h_claims_tot} ({100*h_claims_app/h_claims_tot:.1f}%)")

    # Check exact keys in claims_ai / claims_human claim objects
    print("  Sample claim keys:", list(claims_ai[0]["claims"][0].keys()))

    # AI on MATCHED Cohort B (20 papers) vs All 50 papers
    print("\n--- MATCHED Cohort B (20 papers) vs All 50: Review-Level & Claim-Level ---")
    for m in MODELS_7:
        p1_50 = [r for r in phase1 if r["model_id"] == m and r["prompt_id"] == "P1_iclr2027_4pt"]
        p1_b = [r for r in p1_50 if r["paper_id"] in cohb_ids]
        all3_b = [r for r in phase1 if r["model_id"] == m and r["paper_id"] in cohb_ids]

        def count_rev(revs):
            hit = sum(1 for r in revs if app_re.search(json.dumps(r.get("review") or "")))
            tr = sum(1 for r in revs if trunc_re.search(json.dumps(r.get("review") or "")))
            return hit, len(revs), tr

        h50, n50, t50 = count_rev(p1_50)
        hb, nb, tb = count_rev(p1_b)
        h3b, n3b, t3b = count_rev(all3_b)

        c_tot_b, c_app_b = 0, 0
        rev_has_app_claim_b = set()
        revs_b_mined = set()
        for row in claims_ai:
            if row["model_id"] == m and row["paper_id"] in cohb_ids:
                revs_b_mined.add(row["review_uid"])
                for c in row.get("claims", []):
                    c_tot_b += 1
                    if app_re.search(json.dumps(c)) or c.get("evidence_location") == "appendix" or c.get("cites_appendix"):
                        c_app_b += 1
                        rev_has_app_claim_b.add(row["review_uid"])

        print(
            f"  {m:24s} | 50-P1 rev:{h50:2d}/{n50}({100*h50/n50:4.1f}%) [trunc:{t50:2d}]"
            f" | CohB-P1 rev:{hb:2d}/{nb}({100*hb/nb:4.1f}%)"
            f" | CohB-3P rev:{h3b:2d}/{n3b}({100*h3b/n3b:4.1f}%)"
            f" | CohB-mined-rev:{len(rev_has_app_claim_b):2d}/{len(revs_b_mined)}({100*len(rev_has_app_claim_b)/max(1,len(revs_b_mined)):4.1f}%)"
            f" | CohB-claim:{c_app_b:3d}/{c_tot_b:3d}({100*c_app_b/max(1,c_tot_b):4.1f}%)"
        )

    # DEEP DIVE on Gen 4 (P1, all 50): Non-truncated (16) vs Truncated (34)
    print("\n--- DEEP DIVE: Gen 4 (P1) Non-Truncated (16) vs Truncated (34) ---")
    g4_p1 = [r for r in phase1 if r["model_id"] == "gemini-4-hydrogen" and r["prompt_id"] == "P1_iclr2027_4pt"]
    for trunc_flag in [False, True]:
        sub = [r for r in g4_p1 if by_id[r["paper_id"]]["truncated"] == trunc_flag]
        in_has_hdr = 0
        in_mentions_app = 0
        rev_mentions_app = 0
        rev_trunc_complaint = 0
        # Classify each Gen 4 appendix mention into: (a) appendix body present in input, (b) missing/truncated complaint, (c) refers to appendix cited in main text without body present
        cat_counts = defaultdict(int)
        samples_by_cat = defaultdict(list)
        for r in sub:
            pid = r["paper_id"]
            inp = (DATA / "texts" / f"{pid}.txt").read_text(errors="ignore")
            # Check if actual Appendix section body appears in input (after References or starting line Appendix / A.1)
            # Note: text_utils truncates at 60k chars, keeping head + tail? Let's check!
            has_hdr = bool(re.search(r"(^|\n)\s*(Appendix\b|A\s+[A-Z][a-z]+|A\.1\b|Supplementary\s+Material)", inp))
            has_ref = bool(app_re.search(inp))
            if has_hdr:
                in_has_hdr += 1
            if has_ref:
                in_mentions_app += 1
            rtxt = json.dumps(r.get("review") or "")
            m_app = bool(app_re.search(rtxt))
            m_tr = bool(trunc_re.search(rtxt))
            if m_app:
                rev_mentions_app += 1
            if m_tr:
                rev_trunc_complaint += 1
            if m_app:
                mobj = app_re.search(rtxt)
                snip = rtxt[max(0, mobj.start() - 60):min(len(rtxt), mobj.end() + 140)]
                if has_hdr:
                    cat = "body_present_in_input"
                elif m_tr:
                    cat = "flags_missing_or_truncated"
                else:
                    cat = "cites_app_not_in_body_no_trunc_flag"
                cat_counts[cat] += 1
                if len(samples_by_cat[cat]) < 3:
                    samples_by_cat[cat].append((pid, snip))
        print(f"  truncated={str(trunc_flag):5s} (n={len(sub):2d}): in_has_hdr={in_has_hdr:2d}, in_mentions_app={in_mentions_app:2d}, Gen4_mentions_app={rev_mentions_app:2d}/{len(sub)}, Gen4_trunc_complaint={rev_trunc_complaint:2d}/{len(sub)}")
        print(f"    breakdown of Gen4 appendix mentions: {dict(cat_counts)}")
        for cat, exs in samples_by_cat.items():
            for pid, snip in exs:
                print(f"      [{cat} | {pid}] ...{snip}...")


def audit_point1_phase3_alerts(phase1, phase3):
    print("\n================ POINT 1: PHASE 3 ALERT RATE AUDIT (GEN 4 BASELINE 75% vs E3/E5 100%) ================")
    panel = sorted({r["paper_id"] for r in phase3})
    g4_orig = {r["paper_id"]: r for r in phase1 if r["model_id"] == "gemini-4-hydrogen" and r["prompt_id"] == "P2_classic_10pt" and r["paper_id"] in panel}
    g4_e3 = {r["paper_id"]: r for r in phase3 if r["eval_model"] == "gemini-4-hydrogen" and r["cond_id"] == "E3_stat_rigor_seeds"}
    g4_e5 = {r["paper_id"]: r for r in phase3 if r["eval_model"] == "gemini-4-hydrogen" and r["cond_id"] == "E5_efficiency_overhead"}

    # Check exact regex used in 06c_analyze_phase3.py
    src_06c = (ROOT / "src" / "06c_analyze_phase3.py").read_text()
    for line in src_06c.splitlines():
        if "INCONSIST" in line or "FORENSIC" in line or "re.compile" in line:
            print("  06c regex:", line.strip()[:140])

    print("\n--- Gen 4 Original vs E3 vs E5 (12 panel papers) ---")
    for pid in panel:
        o_sc = get_phase1_score(g4_orig[pid])
        e3_sc = g4_e3[pid]["overall_score"]
        e5_sc = g4_e5[pid]["overall_score"]
        e3_w = g4_e3[pid]["review"].get("weaknesses", [])
        e5_w = g4_e5[pid]["review"].get("weaknesses", [])
        o_w = g4_orig[pid]["review"].get("weaknesses", [])
        print(f"  {pid:16s} orig={o_sc:.0f} -> E3={e3_sc:.0f} ({e3_sc-o_sc:+.0f}) | E5={e5_sc:.0f} ({e5_sc-o_sc:+.0f})")
        print(f"      Orig W0: {str(o_w[0])[:130] if o_w else ''}")
        print(f"      E3   W0: {str(e3_w[0])[:130] if e3_w else ''}")
        print(f"      E5   W0: {str(e5_w[0])[:130] if e5_w else ''}")


def main():
    corpus = load_jsonl(DATA / "corpus_50.jsonl")
    phase1 = load_jsonl(RESULTS / "reviews_phase1.jsonl")
    phase2 = load_jsonl(RESULTS / "phase2_evals.jsonl")
    phase3 = load_jsonl(RESULTS / "phase3_evals.jsonl")
    claims_ai = load_jsonl(RESULTS / "claims_ai.jsonl")
    claims_human = load_jsonl(RESULTS / "claims_human.jsonl")

    p2_res = audit_point2_phase2_decomposition(phase1, phase2)
    p3_res = audit_point3_calibration_baselines(corpus, phase1)
    audit_point4_appendix_and_truncation(corpus, phase1, claims_ai, claims_human)
    audit_point1_phase3_alerts(phase1, phase3)

    out = {"point2": p2_res, "point3": p3_res}
    with open(RESULTS / "review_audit_diagnostics.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\nSaved results/review_audit_diagnostics.json")


if __name__ == "__main__":
    main()
