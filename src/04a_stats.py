from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy import stats
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import cohen_kappa_score, roc_auc_score
from sklearn.metrics.pairwise import cosine_similarity

ROOT = Path(__file__).resolve().parent.parent
CORPUS_PATH = ROOT / "data" / "corpus_50.jsonl"
REVIEWS_PATH = ROOT / "results" / "reviews_phase1.jsonl"
CLAIMS_AI_PATH = ROOT / "results" / "claims_ai.jsonl"
CLAIMS_HU_PATH = ROOT / "results" / "claims_human.jsonl"
OUT_JSON = ROOT / "results" / "analysis_summary.json"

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
MODEL_SHORT = {
    "gemini-2.5-flash": "2.5-Flash",
    "gemini-3-flash-preview": "3.0-Flash",
    "gemini-3.1-flash-lite": "3.1-Lite",
    "gemini-3.1-pro-preview": "3.1-Pro",
    "gemini-3.6-flash": "3.6-Flash",
    "gemini-3.8-flash": "3.8-Flash",
    "gemini-4-hydrogen": "4-Hydrogen",
}
PROMPTS = ["P1_iclr2027_4pt", "P3_constructive_4pt", "P2_classic_10pt"]
ASPECTS = [
    "novelty_conceptual", "novelty_incremental", "theory_rigor", "method_clarity",
    "experimental_design", "baselines_fairness", "ablations_mechanism",
    "scale_generalization", "statistical_rigor", "efficiency_compute",
    "writing_structure", "related_work", "limitations_ethics",
    "reproducibility_code", "empirical_gains", "overclaiming_scope",
]


def load_jsonl(p: Path) -> List[Dict[str, Any]]:
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def safe_float(x: Any) -> float:
    return float(x) if x is not None and not (isinstance(x, float) and math.isnan(x)) else float("nan")


def compute_rq1(corpus: Dict[str, Dict], reviews: List[Dict]) -> Dict[str, Any]:
    paper_ids = sorted(corpus.keys())
    by_pm = defaultdict(dict)
    for r in reviews:
        by_pm[(r["prompt_id"], r["model_id"])][r["paper_id"]] = r

    rq1: Dict[str, Any] = {"by_prompt": {}, "by_cohort_p1": {}, "human_alignment": {}, "thinking_coupling": {}}

    for pid in PROMPTS:
        is_10 = "10pt" in pid
        acc_thr = 6 if is_10 else 3
        hi_thr = 8 if is_10 else 4
        m_stats = {}
        score_mat = []
        for m in ALL_MODELS:
            rs = [by_pm[(pid, m)][p] for p in paper_ids]
            oas = np.array([r["review"]["overall_score"] for r in rs], dtype=float)
            score_mat.append(oas)
            thk = np.array([(r.get("usage") or {}).get("thoughts_tokens") or 0 for r in rs], dtype=float)
            out_tok = np.array([(r.get("usage") or {}).get("output_tokens") or 0 for r in rs], dtype=float)
            wks = np.array([len(r["review"].get("weaknesses") or []) for r in rs], dtype=float)
            strs = np.array([len(r["review"].get("strengths") or []) for r in rs], dtype=float)
            snd = [r["review"].get("soundness") for r in rs if r["review"].get("soundness") is not None]
            inf = [r["review"].get("informativeness") for r in rs if r["review"].get("informativeness") is not None]
            prs = [r["review"].get("presentation") for r in rs if r["review"].get("presentation") is not None]
            cnf = [r["review"].get("confidence") for r in rs if r["review"].get("confidence") is not None]
            m_stats[m] = {
                "mean_oa": round(float(oas.mean()), 4),
                "std_oa": round(float(oas.std(ddof=1)), 4),
                "median_oa": float(np.median(oas)),
                "accept_rate": round(float((oas >= acc_thr).mean()), 4),
                "clear_accept_rate": round(float((oas >= hi_thr).mean()), 4),
                "reject_rate": round(float((oas < acc_thr).mean()), 4),
                "mean_think": round(float(thk.mean()), 1),
                "mean_out_tok": round(float(out_tok.mean()), 1),
                "mean_weaknesses": round(float(wks.mean()), 3),
                "mean_strengths": round(float(strs.mean()), 3),
                "mean_soundness": round(float(np.mean(snd)), 3) if snd else None,
                "mean_informativeness": round(float(np.mean(inf)), 3) if inf else None,
                "mean_presentation": round(float(np.mean(prs)), 3) if prs else None,
                "mean_confidence": round(float(np.mean(cnf)), 3) if cnf else None,
            }
        # Friedman test across all 7 models
        chi2, p_fr = stats.friedmanchisquare(*score_mat)
        # Pairwise Wilcoxon vs 2.5-flash and vs 4-hydrogen (Holm-Bonferroni)
        idx_25 = ALL_MODELS.index("gemini-2.5-flash")
        idx_40 = ALL_MODELS.index("gemini-4-hydrogen")
        pw_vs_25, pw_vs_40 = {}, {}
        for i, m in enumerate(ALL_MODELS):
            if i != idx_25:
                diff = score_mat[i] - score_mat[idx_25]
                stat, p = stats.wilcoxon(diff) if np.any(diff != 0) else (0.0, 1.0)
                pw_vs_25[m] = {"delta": round(float(diff.mean()), 4), "p_raw": float(p)}
            if i != idx_40:
                diff = score_mat[idx_40] - score_mat[i]
                stat, p = stats.wilcoxon(diff) if np.any(diff != 0) else (0.0, 1.0)
                pw_vs_40[m] = {"delta": round(float(diff.mean()), 4), "p_raw": float(p)}
        for d in (pw_vs_25, pw_vs_40):
            keys_sorted = sorted(d.keys(), key=lambda k: d[k]["p_raw"])
            n_cmp = len(keys_sorted)
            for rank, k in enumerate(keys_sorted):
                d[k]["p_holm"] = min(1.0, d[k]["p_raw"] * (n_cmp - rank))

        # Generational Spearman rho across 6 thinking models (300 paper-model obs)
        gen_x, oa_y = [], []
        for g_idx, m in enumerate(THINKING_MODELS, 1):
            for p in paper_ids:
                gen_x.append(g_idx)
                oa_y.append(by_pm[(pid, m)][p]["review"]["overall_score"])
        rho_gen, p_gen = stats.spearmanr(gen_x, oa_y)

        rq1["by_prompt"][pid] = {
            "models": m_stats,
            "friedman_chi2": round(float(chi2), 3),
            "friedman_p": float(p_fr),
            "gen_spearman_rho": round(float(rho_gen), 4),
            "gen_spearman_p": float(p_gen),
            "wilcoxon_vs_25": pw_vs_25,
            "wilcoxon_40_vs_others": pw_vs_40,
        }

    # Cohort breakdown for P1
    cohorts = sorted({p["cohort"] for p in corpus.values()})
    for c in cohorts:
        pids_c = [pid for pid, p in corpus.items() if p["cohort"] == c]
        rq1["by_cohort_p1"][c] = {}
        for m in ALL_MODELS:
            oas = [by_pm[("P1_iclr2027_4pt", m)][p]["review"]["overall_score"] for p in pids_c]
            rq1["by_cohort_p1"][c][m] = {
                "n": len(oas),
                "mean_oa": round(float(np.mean(oas)), 3),
                "accept_rate": round(float(np.mean([x >= 3 for x in oas])), 3),
                "clear_accept_rate": round(float(np.mean([x == 4 for x in oas])), 3),
            }

    # Human alignment: Cohort A (ICLR 2027 OA~3.0 on 1-4 scale) & Cohort B2 (ICLR 2025 5 Acc / 5 Rej on 1-10 scale)
    pids_a = [pid for pid, p in corpus.items() if p["subcohort"] == "iclr2027_oa3"]
    pids_b2 = [pid for pid, p in corpus.items() if p["subcohort"] == "iclr2025_structured"]
    for m in ALL_MODELS:
        # Cohort A P1 vs human_rating_avg (4-point scale)
        ai_a = np.array([by_pm[("P1_iclr2027_4pt", m)][p]["review"]["overall_score"] for p in pids_a], dtype=float)
        hu_a = np.array([corpus[p]["human_rating_avg"] for p in pids_a], dtype=float)
        # Cohort B2 P2 (10-pt) & P1 (4-pt) vs human_rating_avg & human_decision
        ai_b2_p2 = np.array([by_pm[("P2_classic_10pt", m)][p]["review"]["overall_score"] for p in pids_b2], dtype=float)
        ai_b2_p1 = np.array([by_pm[("P1_iclr2027_4pt", m)][p]["review"]["overall_score"] for p in pids_b2], dtype=float)
        hu_b2 = np.array([corpus[p]["human_rating_avg"] for p in pids_b2], dtype=float)
        y_b2 = np.array([1 if corpus[p]["human_decision"] == "Accept" else 0 for p in pids_b2])
        rho_b2, p_b2 = stats.spearmanr(ai_b2_p2, hu_b2)
        auc_p2 = float(roc_auc_score(y_b2, ai_b2_p2))
        auc_p1 = float(roc_auc_score(y_b2, ai_b2_p1))
        rq1["human_alignment"][m] = {
            "cohortA_human_mean": round(float(hu_a.mean()), 3),
            "cohortA_ai_p1_mean": round(float(ai_a.mean()), 3),
            "cohortA_bias": round(float((ai_a - hu_a).mean()), 3),
            "cohortA_mae": round(float(np.abs(ai_a - hu_a).mean()), 3),
            "cohortB2_p2_auroc": round(auc_p2, 3),
            "cohortB2_p1_auroc": round(auc_p1, 3),
            "cohortB2_p2_spearman": round(float(rho_b2), 3),
            "cohortB2_p2_spearman_p": round(float(p_b2), 4),
            "cohortB2_p2_acc_mean": round(float(ai_b2_p2[y_b2 == 1].mean()), 2),
            "cohortB2_p2_rej_mean": round(float(ai_b2_p2[y_b2 == 0].mean()), 2),
            "cohortB2_human_mean": round(float(hu_b2.mean()), 2),
            "cohortB2_p2_bias": round(float((ai_b2_p2 - hu_b2).mean()), 2),
        }

    # Thinking token coupling across thinking models on P1 & P2
    for pid in ["P1_iclr2027_4pt", "P2_classic_10pt"]:
        thk_all, oa_all, wk_all = [], [], []
        within_paper_r = []
        for p in paper_ids:
            t_p, o_p = [], []
            for m in THINKING_MODELS:
                r = by_pm[(pid, m)][p]
                t = (r.get("usage") or {}).get("thoughts_tokens") or 0
                o = r["review"]["overall_score"]
                w = len(r["review"].get("weaknesses") or [])
                thk_all.append(t); oa_all.append(o); wk_all.append(w)
                t_p.append(t); o_p.append(o)
            if len(set(o_p)) > 1:
                within_paper_r.append(stats.spearmanr(t_p, o_p)[0])
        r_to, p_to = stats.spearmanr(thk_all, oa_all)
        r_tw, p_tw = stats.spearmanr(thk_all, wk_all)
        rq1["thinking_coupling"][pid] = {
            "pooled_think_oa_rho": round(float(r_to), 4),
            "pooled_think_oa_p": float(p_to),
            "pooled_think_wk_rho": round(float(r_tw), 4),
            "pooled_think_wk_p": float(p_tw),
            "mean_within_paper_rho": round(float(np.mean(within_paper_r)), 4),
            "n_papers_nonconst": len(within_paper_r),
        }
    return rq1


def compute_rq2(claims_ai: List[Dict], reviews: List[Dict]) -> Dict[str, Any]:
    # Group claims by prompt, model, paper
    score_lookup = {(r["paper_id"], r["model_id"], r["prompt_id"]): r["review"]["overall_score"] for r in reviews}
    by_pm = defaultdict(list)
    for rec in claims_ai:
        by_pm[(rec["prompt_id"], rec["model_id"])].append(rec)

    rq2: Dict[str, Any] = {"p1_weakness_prevalence": {}, "p1_strength_prevalence": {}, "grounding_p1": {}, "aspect_trends_p1": {}, "score_impact_p1": {}}

    for pol, out_key in [("weakness", "p1_weakness_prevalence"), ("strength", "p1_strength_prevalence")]:
        for m in ALL_MODELS:
            recs = by_pm[("P1_iclr2027_4pt", m)]
            n = len(recs)
            prev = {}
            for a in ASPECTS:
                cnt = sum(1 for r in recs if any(c["aspect"] == a and c["polarity"] == pol for c in r["claims"]))
                prev[a] = round(cnt / n, 4)
            rq2[out_key][m] = prev

    # Grounding & appendix targeting per model (P1 and All prompts)
    for m in ALL_MODELS:
        recs = by_pm[("P1_iclr2027_4pt", m)]
        all_c = [c for r in recs for c in r["claims"]]
        w_c = [c for c in all_c if c["polarity"] == "weakness"]
        n_all = max(1, len(all_c))
        n_w = max(1, len(w_c))
        rq2["grounding_p1"][m] = {
            "n_claims": len(all_c),
            "claims_per_review": round(len(all_c) / len(recs), 2),
            "weakness_share": round(len(w_c) / n_all, 4),
            "high_sev_weakness_share": round(sum(1 for c in w_c if c["severity"] == "high") / n_w, 4),
            "verbatim_grounded_rate": round(sum(1 for c in all_c if c["evidence_type"] == "verbatim_grounded") / n_all, 4),
            "specific_contextual_rate": round(sum(1 for c in all_c if c["evidence_type"] == "specific_contextual") / n_all, 4),
            "generic_template_rate": round(sum(1 for c in all_c if c["evidence_type"] == "generic_template") / n_all, 4),
            "targets_appendix_rate": round(sum(1 for c in all_c if c["targets_appendix"]) / n_all, 4),
            "reviews_targeting_appendix": round(sum(1 for r in recs if any(c["targets_appendix"] for c in r["claims"])) / len(recs), 4),
        }

    # Trend across 6 thinking models for each weakness aspect (P1)
    for a in ASPECTS:
        vals = [rq2["p1_weakness_prevalence"][m][a] for m in THINKING_MODELS]
        rho, p = stats.spearmanr(range(1, 7), vals)
        delta_40_25 = vals[-1] - vals[0]
        # Pooled P1+P2+P3 mean across 6 thinking models
        pooled_vals = []
        for m in THINKING_MODELS:
            recs_all = by_pm[("P1_iclr2027_4pt", m)] + by_pm[("P2_classic_10pt", m)] + by_pm[("P3_constructive_4pt", m)]
            pooled_vals.append(sum(1 for r in recs_all if any(c["aspect"] == a and c["polarity"] == "weakness" for c in r["claims"])) / len(recs_all))
        rq2["aspect_trends_p1"][a] = {
            "mean_thinking": round(float(np.mean(vals)), 4),
            "min_thinking": round(float(np.min(vals)), 4),
            "max_thinking": round(float(np.max(vals)), 4),
            "std_thinking": round(float(np.std(vals)), 4),
            "v25": vals[0],
            "v40": vals[-1],
            "delta_40_25": round(float(delta_40_25), 4),
            "spearman_rho": round(float(rho), 4) if not math.isnan(rho) else 0.0,
            "spearman_p": round(float(p), 4) if not math.isnan(p) else 1.0,
            "pooled_3prompt_mean": round(float(np.mean(pooled_vals)), 4),
            "pooled_3prompt_delta": round(float(pooled_vals[-1] - pooled_vals[0]), 4),
        }

    # Score impact of each weakness aspect under P1 (point-biserial delta + OLS with model FE across 350 P1 reviews)
    p1_recs = [r for r in claims_ai if r["prompt_id"] == "P1_iclr2027_4pt"]
    y = np.array([score_lookup[(r["paper_id"], r["model_id"], "P1_iclr2027_4pt")] for r in p1_recs], dtype=float)
    # Demean y by model (model fixed effect) to remove generational mean harshness
    m_means = {m: np.mean([score_lookup[(r["paper_id"], m, "P1_iclr2027_4pt")] for r in p1_recs if r["model_id"] == m]) for m in ALL_MODELS}
    y_dm = np.array([y[i] - m_means[r["model_id"]] for i, r in enumerate(p1_recs)])
    X = np.zeros((len(p1_recs), len(ASPECTS)))
    for i, r in enumerate(p1_recs):
        w_asps = {c["aspect"] for c in r["claims"] if c["polarity"] == "weakness"}
        for j, a in enumerate(ASPECTS):
            if a in w_asps:
                X[i, j] = 1.0
    # Multivariate OLS with intercept on model-demeaned OA
    X_int = np.column_stack([np.ones(len(p1_recs)), X])
    beta, _, _, _ = np.linalg.lstsq(X_int, y_dm, rcond=None)
    resid = y_dm - X_int @ beta
    s2 = float(np.sum(resid ** 2) / (len(p1_recs) - X_int.shape[1]))
    se = np.sqrt(np.diag(s2 * np.linalg.pinv(X_int.T @ X_int)))
    for j, a in enumerate(ASPECTS):
        pres = X[:, j] == 1
        d_raw = float(y_dm[pres].mean() - y_dm[~pres].mean()) if pres.sum() >= 5 and (~pres).sum() >= 5 else 0.0
        t_stat = float(beta[j + 1] / se[j + 1]) if se[j + 1] > 0 else 0.0
        p_val = float(2 * (1 - stats.t.cdf(abs(t_stat), df=len(p1_recs) - X_int.shape[1])))
        rq2["score_impact_p1"][a] = {
            "n_present": int(pres.sum()),
            "raw_demeaned_delta": round(d_raw, 4),
            "ols_beta": round(float(beta[j + 1]), 4),
            "ols_se": round(float(se[j + 1]), 4),
            "ols_p": round(p_val, 4),
        }
    return rq2


def compute_rq3(claims_ai: List[Dict], reviews: List[Dict]) -> Dict[str, Any]:
    # Pairwise 7x7 agreement matrices on P1 (aspect Jaccard, TF-IDF weakness cosine, OA Spearman, Accept kappa)
    p1_rev = {(r["model_id"], r["paper_id"]): r["review"]["overall_score"] for r in reviews if r["prompt_id"] == "P1_iclr2027_4pt"}
    p1_clm = {(r["model_id"], r["paper_id"]): r["claims"] for r in claims_ai if r["prompt_id"] == "P1_iclr2027_4pt"}
    paper_ids = sorted({r["paper_id"] for r in reviews})

    # Fit single TF-IDF vectorizer over all P1 weakness claim texts
    docs = {}
    corpus_texts = []
    keys = []
    for m in ALL_MODELS:
        for p in paper_ids:
            txt = " ".join(c["claim"] for c in p1_clm[(m, p)] if c["polarity"] == "weakness")
            docs[(m, p)] = txt
            corpus_texts.append(txt)
            keys.append((m, p))
    vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=2)
    mat_tfidf = vec.fit_transform(corpus_texts)
    key_to_idx = {k: i for i, k in enumerate(keys)}

    n_m = len(ALL_MODELS)
    jacc_w = np.eye(n_m)
    tfidf_w = np.eye(n_m)
    oa_rho = np.eye(n_m)
    acc_kap = np.eye(n_m)

    for i, m1 in enumerate(ALL_MODELS):
        for j, m2 in enumerate(ALL_MODELS):
            if i >= j:
                continue
            j_vals, c_vals = [], []
            s1, s2 = [], []
            for p in paper_ids:
                a1 = {c["aspect"] for c in p1_clm[(m1, p)] if c["polarity"] == "weakness"}
                a2 = {c["aspect"] for c in p1_clm[(m2, p)] if c["polarity"] == "weakness"}
                union = len(a1 | a2)
                j_vals.append(len(a1 & a2) / union if union else 1.0)
                v1 = mat_tfidf[key_to_idx[(m1, p)]]
                v2 = mat_tfidf[key_to_idx[(m2, p)]]
                c_vals.append(float(cosine_similarity(v1, v2)[0, 0]))
                s1.append(p1_rev[(m1, p)])
                s2.append(p1_rev[(m2, p)])
            jacc_w[i, j] = jacc_w[j, i] = round(float(np.mean(j_vals)), 4)
            tfidf_w[i, j] = tfidf_w[j, i] = round(float(np.mean(c_vals)), 4)
            r_val = float(stats.spearmanr(s1, s2)[0])
            oa_rho[i, j] = oa_rho[j, i] = round(r_val, 4)
            b1 = [1 if x >= 3 else 0 for x in s1]
            b2 = [1 if x >= 3 else 0 for x in s2]
            k_val = float(cohen_kappa_score(b1, b2)) if len(set(b1)) > 1 or len(set(b2)) > 1 else 1.0
            acc_kap[i, j] = acc_kap[j, i] = round(k_val, 4)

    # Also compute within-model cross-prompt Jaccard (stability across P1, P2, P3)
    clm_all = {(r["model_id"], r["prompt_id"], r["paper_id"]): r["claims"] for r in claims_ai}
    prompt_stab = {}
    for m in ALL_MODELS:
        vals = []
        for p in paper_ids:
            for p_a, p_b in [("P1_iclr2027_4pt", "P2_classic_10pt"), ("P1_iclr2027_4pt", "P3_constructive_4pt"), ("P2_classic_10pt", "P3_constructive_4pt")]:
                a1 = {c["aspect"] for c in clm_all[(m, p_a, p)] if c["polarity"] == "weakness"}
                a2 = {c["aspect"] for c in clm_all[(m, p_b, p)] if c["polarity"] == "weakness"}
                vals.append(len(a1 & a2) / len(a1 | a2) if (a1 | a2) else 1.0)
        prompt_stab[m] = round(float(np.mean(vals)), 4)

    return {
        "models": ALL_MODELS,
        "weakness_aspect_jaccard": jacc_w.tolist(),
        "weakness_tfidf_cosine": tfidf_w.tolist(),
        "oa_spearman": oa_rho.tolist(),
        "accept_kappa": acc_kap.tolist(),
        "within_model_cross_prompt_jaccard": prompt_stab,
    }


def compute_rq4(corpus: Dict[str, Dict], claims_ai: List[Dict], claims_hu: List[Dict]) -> Dict[str, Any]:
    # Cohort B papers (n=20): B1 Pre-ChatGPT (n=10) + B2 ICLR 2025 (n=10)
    b_papers = [pid for pid, p in corpus.items() if p["cohort"] == "B_iclr_human_text"]
    b1_papers = [pid for pid in b_papers if corpus[pid]["subcohort"] == "iclr_pre_chatgpt"]
    b2_papers = [pid for pid in b_papers if corpus[pid]["subcohort"] == "iclr2025_structured"]

    hu_by_paper = defaultdict(list)
    for rec in claims_hu:
        hu_by_paper[rec["paper_id"]].extend(rec["claims"])

    ai_p1 = {(r["model_id"], r["paper_id"]): r["claims"] for r in claims_ai if r["prompt_id"] == "P1_iclr2027_4pt"}

    # Human grounding stats (B1 vs B2)
    hu_grounding = {}
    for label, pids in [("B_all", b_papers), ("B1_pre_chatgpt", b1_papers), ("B2_iclr2025", b2_papers)]:
        recs_sub = [r for r in claims_hu if r["paper_id"] in set(pids)]
        cs = [c for r in recs_sub for c in r["claims"]]
        ws = [c for c in cs if c["polarity"] == "weakness"]
        hu_grounding[label] = {
            "n_reviews": len(recs_sub),
            "claims_per_review": round(len(cs) / len(recs_sub), 2),
            "weakness_share": round(len(ws) / len(cs), 4),
            "verbatim_grounded_rate": round(sum(1 for c in cs if c["evidence_type"] == "verbatim_grounded") / len(cs), 4),
            "generic_template_rate": round(sum(1 for c in cs if c["evidence_type"] == "generic_template") / len(cs), 4),
            "targets_appendix_rate": round(sum(1 for c in cs if c["targets_appendix"]) / len(cs), 4),
        }

    # Per-model paper-level alignment with Human weaknesses (Jaccard, Recall of human, Precision) on B_all, B1, B2
    model_hu_align = {}
    for m in ALL_MODELS:
        res_m = {}
        for label, pids in [("B_all", b_papers), ("B1_pre_chatgpt", b1_papers), ("B2_iclr2025", b2_papers)]:
            jaccs, recs, precs = [], [], []
            for p in pids:
                hu_w = {c["aspect"] for c in hu_by_paper[p] if c["polarity"] == "weakness"}
                ai_w = {c["aspect"] for c in ai_p1[(m, p)] if c["polarity"] == "weakness"}
                inter = len(hu_w & ai_w)
                union = len(hu_w | ai_w)
                jaccs.append(inter / union if union else 0.0)
                recs.append(inter / len(hu_w) if hu_w else 0.0)
                precs.append(inter / len(ai_w) if ai_w else 0.0)
            res_m[label] = {
                "jaccard": round(float(np.mean(jaccs)), 4),
                "human_recall": round(float(np.mean(recs)), 4),
                "precision": round(float(np.mean(precs)), 4),
            }
        model_hu_align[m] = res_m

    # Four-Quadrant Taxonomy over 16 weakness aspects (on Cohort B for apple-to-apple human comparison, + 50-paper AI stats)
    quadrants = {}
    for a in ASPECTS:
        hu_all = np.mean([1 if any(c["aspect"] == a and c["polarity"] == "weakness" for c in hu_by_paper[p]) else 0 for p in b_papers])
        hu_b1 = np.mean([1 if any(c["aspect"] == a and c["polarity"] == "weakness" for c in hu_by_paper[p]) else 0 for p in b1_papers])
        hu_b2 = np.mean([1 if any(c["aspect"] == a and c["polarity"] == "weakness" for c in hu_by_paper[p]) else 0 for p in b2_papers])
        ai_b_by_gen = [np.mean([1 if any(c["aspect"] == a and c["polarity"] == "weakness" for c in ai_p1[(m, p)]) else 0 for p in b_papers]) for m in THINKING_MODELS]
        ai_mean = float(np.mean(ai_b_by_gen))
        ai_min = float(np.min(ai_b_by_gen))
        ai_std = float(np.std(ai_b_by_gen))
        ai_25, ai_40 = float(ai_b_by_gen[0]), float(ai_b_by_gen[-1])
        # Stability index: persistent across all 6 thinking generations vs drifting
        gen_delta = ai_40 - ai_25
        # Quadrant assignment (transparent rule):
        # High Human: hu_all >= 0.40; High AI Persistent: ai_mean >= 0.35 and ai_min >= 0.20 and abs(gen_delta) < 0.25
        if abs(gen_delta) >= 0.20 or (ai_std >= 0.12 and ai_min < 0.20):
            quad = "Q3_Frontier_Emerging" if gen_delta > 0 else "Q3_Legacy_Decaying"
        elif ai_mean >= 0.35 and hu_all >= 0.40:
            quad = "Q1_Generational_Invariant"
        elif ai_mean >= 0.35 and hu_all < 0.40:
            quad = "Q2_AI_Persistent_Bias"
        elif hu_all >= 0.40 and ai_mean < 0.35:
            quad = "Q4_Human_Unique"
        else:
            quad = "Q0_Rare_Both"
        quadrants[a] = {
            "human_B_all": round(float(hu_all), 4),
            "human_B1_pre_chatgpt": round(float(hu_b1), 4),
            "human_B2_iclr2025": round(float(hu_b2), 4),
            "ai_B_mean": round(ai_mean, 4),
            "ai_B_min": round(ai_min, 4),
            "ai_B_std": round(ai_std, 4),
            "ai_B_v25": round(ai_25, 4),
            "ai_B_v40": round(ai_40, 4),
            "ai_B_delta": round(gen_delta, 4),
            "ai_human_gap": round(ai_mean - float(hu_all), 4),
            "quadrant": quad,
        }

    return {
        "human_grounding": hu_grounding,
        "model_human_alignment": model_hu_align,
        "four_quadrants": quadrants,
    }


def main() -> None:
    corpus = {p["paper_id"]: p for p in load_jsonl(CORPUS_PATH)}
    reviews = load_jsonl(REVIEWS_PATH)
    claims_ai = load_jsonl(CLAIMS_AI_PATH)
    claims_hu = load_jsonl(CLAIMS_HU_PATH)

    summary = {
        "meta": {
            "n_papers": len(corpus),
            "n_ai_reviews": len(reviews),
            "n_ai_claims": sum(len(r["claims"]) for r in claims_ai),
            "n_human_reviews": len(claims_hu),
            "n_human_claims": sum(len(r["claims"]) for r in claims_hu),
            "cost_reviews_usd": round(sum(r.get("cost_usd", 0) for r in reviews), 4),
            "cost_claims_ai_usd": round(sum(r.get("cost_usd", 0) for r in claims_ai), 4),
            "cost_claims_hu_usd": round(sum(r.get("cost_usd", 0) for r in claims_hu), 4),
        },
        "rq1": compute_rq1(corpus, reviews),
        "rq2": compute_rq2(claims_ai, reviews),
        "rq3": compute_rq3(claims_ai, reviews),
        "rq4": compute_rq4(corpus, claims_ai, claims_hu),
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {OUT_JSON}")

    # Compact console readout of key highlights
    print("\n=== RQ1 Highlights ===")
    for pid in PROMPTS:
        r = summary["rq1"]["by_prompt"][pid]
        print(f"{pid}: Friedman chi2={r['friedman_chi2']} (p={r['friedman_p']:.2e}) | Gen rho={r['gen_spearman_rho']} (p={r['gen_spearman_p']:.2e})")
    print("Thinking coupling (P1):", summary["rq1"]["thinking_coupling"]["P1_iclr2027_4pt"])
    print("Human alignment (Cohort A bias / B2 AUROC & rho):")
    for m in ALL_MODELS:
        h = summary["rq1"]["human_alignment"][m]
        print(f"  {MODEL_SHORT[m]:10s} | A_bias={h['cohortA_bias']:+.2f} (MAE={h['cohortA_mae']:.2f}) | B2_P2_AUC={h['cohortB2_p2_auroc']:.3f} rho={h['cohortB2_p2_spearman']:+.3f} (Acc={h['cohortB2_p2_acc_mean']:.1f}, Rej={h['cohortB2_p2_rej_mean']:.1f})")

    print("\n=== RQ2 Grounding Shift (P1) ===")
    for m in ALL_MODELS:
        g = summary["rq2"]["grounding_p1"][m]
        print(f"  {MODEL_SHORT[m]:10s} | claims/rev={g['claims_per_review']:4.1f} | verbatim={g['verbatim_grounded_rate']*100:4.1f}% | generic={g['generic_template_rate']*100:4.1f}% | high_sev_wk={g['high_sev_weakness_share']*100:4.1f}% | appdx_rev={g['reviews_targeting_appendix']*100:4.1f}%")
    print("  Human B1   |", summary["rq4"]["human_grounding"]["B1_pre_chatgpt"])
    print("  Human B2   |", summary["rq4"]["human_grounding"]["B2_iclr2025"])

    print("\n=== RQ2 Top Emerging & Decaying Weakness Aspects (P1, 2.5 -> 4.0) ===")
    tr = sorted(summary["rq2"]["aspect_trends_p1"].items(), key=lambda kv: kv[1]["delta_40_25"], reverse=True)
    for a, d in tr:
        imp = summary["rq2"]["score_impact_p1"][a]
        print(f"  {a:22s} | 2.5={d['v25']*100:4.0f}% -> 4.0={d['v40']*100:4.0f}% (d={d['delta_40_25']*100:+4.0f}pp, rho={d['spearman_rho']:+.2f}) | beta={imp['ols_beta']:+.3f} (p={imp['ols_p']:.3f})")

    print("\n=== RQ4 Four-Quadrant Taxonomy (Cohort B, n=20) ===")
    for a, q in sorted(summary["rq4"]["four_quadrants"].items(), key=lambda kv: (kv[1]["quadrant"], -kv[1]["human_B_all"])):
        print(f"  {q['quadrant']:26s} | {a:22s} | Hu={q['human_B_all']*100:4.0f}% (B1={q['human_B1_pre_chatgpt']*100:3.0f}%, B2={q['human_B2_iclr2025']*100:3.0f}%) | AI={q['ai_B_mean']*100:4.0f}% (2.5={q['ai_B_v25']*100:3.0f}%->4.0={q['ai_B_v40']*100:3.0f}%)")

    print("\n=== RQ4 Model-Human Paper-Level Alignment (B1 Pre-ChatGPT vs B2 ICLR 2025) ===")
    for m in ALL_MODELS:
        al = summary["rq4"]["model_human_alignment"][m]
        print(f"  {MODEL_SHORT[m]:10s} | B1 Jacc={al['B1_pre_chatgpt']['jaccard']:.3f} Rec={al['B1_pre_chatgpt']['human_recall']:.3f} | B2 Jacc={al['B2_iclr2025']['jaccard']:.3f} Rec={al['B2_iclr2025']['human_recall']:.3f}")


if __name__ == "__main__":
    main()
