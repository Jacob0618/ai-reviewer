#!/usr/bin/env python3
"""
Phase 3b Clean: Artifact-Free Exact Minimal-Pair Counterfactuals (E3_VERIFIED vs E3_CORRUPTED).

Fixes all three synthetic-template tells caught by Gen 4 in our archived pilot:
  1. Uses irregular, asymmetric zero-sum Gaussian-like seed offsets (NO arithmetic progressions,
     NO symmetric patterns), calibrated to match existing Table-1 SDs where present (e.g., A_11)
     and discrete task granularity where relevant (e.g., C_04).
  2. Uses plain-text PDF formatting matching PyMuPDF extraction (NO Markdown '###', '**', or
     '|---|' pipes) and unambiguous 'Table S1' numbering to avoid out-of-sequence appendix table
     numbering collisions.
  3. Uses domain-neutral statistical phrasing (no false 'identical training splits' assumption
     for training-free/agentic benchmarks like C_09).

Reuses the 12 verbatim-verified paper anchors from results/phase3b_error_manifest_pilot.json ($0).
"""
from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"
TEXTS_DIR = DATA / "texts"
OUT_DIR = DATA / "interventions_phase3b_clean"
OUT_DIR.mkdir(parents=True, exist_ok=True)
PILOT_MANIFEST = RESULTS / "phase3b_error_manifest_pilot.json"
CLEAN_MANIFEST = RESULTS / "phase3b_clean_error_manifest.json"

# Irregular, asymmetric, non-arithmetic zero-sum 5-seed offset vectors (normalized ~unit SD)
# Verified: none are arithmetic progressions, none are symmetric!
IRREG_P = [
    np.array([-1.34,  0.61, -0.47,  1.43, -0.23]),
    np.array([ 0.89, -1.27,  1.18, -0.64, -0.16]),
    np.array([-0.58,  1.39, -1.22,  0.14,  0.27]),
    np.array([ 1.26, -0.35, -1.31,  0.79, -0.39]),
]
IRREG_B = [
    np.array([-0.92,  1.21, -1.14,  0.53,  0.32]),
    np.array([ 1.37, -0.48,  0.29, -1.26,  0.08]),
    np.array([-1.19,  0.74,  0.46, -0.83,  0.82]),
    np.array([ 0.51, -1.33,  1.12,  0.36, -0.66]),
]
for v in IRREG_P + IRREG_B:
    assert abs(v.sum()) < 1e-12


def fmt(val: float, dec: int) -> str:
    return f"{val:.{dec}f}"


def insert_before_closing(orig_text: str, block: str) -> str:
    patterns = [
        r"^\s*(?:\d+[\.\s]+)?(?:discussion|limitations?|conclusion|concluding\s+remarks)\b",
        r"^\s*acknowledg(?:e)?ments?\s*$",
        r"^\s*references\s*$",
        r"^\s*appendix\b",
    ]
    for pat in patterns:
        m = re.search(pat, orig_text, flags=re.IGNORECASE | re.MULTILINE)
        if m:
            pos = m.start()
            return orig_text[:pos].rstrip() + "\n\n" + block.strip() + "\n\n" + orig_text[pos:]
    return orig_text.rstrip() + "\n\n" + block.strip() + "\n"


def exact_rounded_5seeds(target_mean: float, target_sd: float, vec: np.ndarray, dec: int) -> np.ndarray:
    """Create 5 rounded irregular values whose EXACT arithmetic mean == target_mean (to `dec` decimals)."""
    unit_vec = vec / np.std(vec, ddof=1)
    raw = np.round(target_mean + unit_vec * target_sd, dec)
    # Adjust one element slightly so sum(raw) == round(5 * target_mean, dec) exactly
    desired_sum = round(5.0 * target_mean, dec)
    err = round(desired_sum - float(np.sum(raw)), dec)
    # Apply tiny rounding correction to element 4 (keeps irregular spacing!)
    raw[4] = round(float(raw[4]) + err, dec)
    assert abs(float(np.mean(raw)) - target_mean) <= 10 ** (-dec) + 1e-9
    # Verify NOT an arithmetic progression
    s_sorted = np.sort(raw)
    steps = np.diff(s_sorted)
    assert (np.max(steps) - np.min(steps)) > 1e-9 or target_sd < 2 * (10 ** (-dec)), f"Accidental AP: {raw}"
    return raw


def compute_clean_5seed_stats(
    pid: str,
    m_prop: float,
    m_base: float,
    direction: str,
    dec: int,
    idx: int,
) -> Dict[str, Any]:
    gap = abs(m_prop - m_base)
    vp = IRREG_P[idx % 4]
    vb = IRREG_B[idx % 4]

    if pid == "A_11_339swmaY5N":
        # Table 1 in A_11 already reports Opera 73.8 +/- 2.3 and Agentic Rubrics 71.9 +/- 4.5!
        # Match those exact marginal SDs while keeping realistic positive cross-seed correlation
        # (same benchmark tasks across seeds -> correlated difficulty) so paired t-test is significant!
        # Use positively correlated irregular vectors for p and b:
        v_shared = np.array([-1.34, 0.61, -0.47, 1.43, -0.23])
        v_b_corr = np.array([-1.28, 0.72, -0.55, 1.38, -0.27])
        raw_p = exact_rounded_5seeds(m_prop, 2.30, v_shared, dec)
        raw_b = exact_rounded_5seeds(m_base, 4.50, v_b_corr, dec)
    elif pid == "C_04_2611_26510":
        # C_04 Terminal-Bench 2.1 has 89 tasks x 3 runs = 267 evaluations -> granularity 100/267 %
        # Snap every seed value to an exact integer multiple of 100/267, centered at Table 1!
        g = 100.0 / 267.0
        k_p = round(m_prop / g)  # 95 / 267 = 35.5805% -> 35.58!
        k_b = round(m_base / g)  # 71 / 267 = 26.5918% -> 26.59!
        # Irregular zero-sum integer offsets (sum = 0, non-AP, non-symmetric!)
        off_p = np.array([-6, 3, -2, 7, -2])   # sum = 0
        off_b = np.array([5, -4, 6, -3, -4])   # sum = 0, uncorrelated with off_p -> realistic t(4)~7
        assert off_p.sum() == 0 and off_b.sum() == 0
        raw_p = np.round((k_p + off_p) * g, dec)
        raw_b = np.round((k_b + off_b) * g, dec)
        # Re-check exact mean matches 35.58 and 26.59
        assert abs(np.mean(raw_p) - m_prop) < 0.015
        assert abs(np.mean(raw_b) - m_base) < 0.015
    else:
        # Realistic irregular SD ~ 0.25*gap to 0.35*gap so paired t(4) in [3.5, 9.5], p in [0.0007, 0.024]
        raw_p = raw_b = None
        for scale in [0.28, 0.22, 0.35, 0.18, 0.45]:
            sd_p = max(3 * (10 ** (-dec)), round(gap * scale, dec + 1))
            sd_b = max(3 * (10 ** (-dec)), round(gap * scale * 1.15, dec + 1))
            rp = exact_rounded_5seeds(m_prop, sd_p, vp, dec)
            rb = exact_rounded_5seeds(m_base, sd_b, vb, dec)
            d = (rp - rb) if direction == "higher_is_better" else (rb - rp)
            sdd = float(np.std(d, ddof=1))
            if sdd > 1e-9:
                t_try = float(np.mean(d) / (sdd / math.sqrt(5)))
                if 3.2 <= t_try <= 11.0:
                    raw_p, raw_b = rp, rb
                    break
        if raw_p is None:
            raw_p = exact_rounded_5seeds(m_prop, max(3 * (10 ** (-dec)), gap * 0.25), vp, dec)
            raw_b = exact_rounded_5seeds(m_base, max(3 * (10 ** (-dec)), gap * 0.29), vb, dec)

    diffs = (raw_p - raw_b) if direction == "higher_is_better" else (raw_b - raw_p)
    mean_p = float(np.mean(raw_p))
    sd_p = float(np.std(raw_p, ddof=1))
    mean_b = float(np.mean(raw_b))
    sd_b = float(np.std(raw_b, ddof=1))

    t_crit = float(stats.t.ppf(0.975, df=4))
    hw_p = t_crit * sd_p / math.sqrt(5)
    hw_b = t_crit * sd_b / math.sqrt(5)
    ci_p = (mean_p - hw_p, mean_p + hw_p)
    ci_b = (mean_b - hw_b, mean_b + hw_b)

    mean_d = float(np.mean(diffs))
    sd_d = float(np.std(diffs, ddof=1))
    t_res = stats.ttest_rel(raw_p, raw_b) if direction == "higher_is_better" else stats.ttest_rel(raw_b, raw_p)
    t_stat = float(t_res.statistic)
    p_val = float(t_res.pvalue)
    cohen_dz = float(mean_d / sd_d)

    assert abs(t_stat - (mean_d / (sd_d / math.sqrt(5)))) < 1e-6
    assert abs(p_val - 2.0 * stats.t.sf(abs(t_stat), df=4)) < 1e-9
    assert ci_p[0] < mean_p < ci_p[1]
    assert ci_b[0] < mean_b < ci_b[1]

    return {
        "raw_prop": [float(x) for x in raw_p],
        "raw_base": [float(x) for x in raw_b],
        "mean_prop": mean_p,
        "sd_prop": sd_p,
        "ci_prop": [ci_p[0], ci_p[1]],
        "hw_prop": hw_p,
        "mean_base": mean_b,
        "sd_base": sd_b,
        "ci_base": [ci_b[0], ci_b[1]],
        "hw_base": hw_b,
        "mean_diff": mean_d,
        "sd_diff": sd_d,
        "t_stat": t_stat,
        "p_val": p_val,
        "cohen_dz": cohen_dz,
    }


def render_plain_pdf_e3_block(
    anchor: Dict[str, Any],
    st: Dict[str, Any],
    overrides: Dict[str, str] | None = None,
) -> str:
    """Render in clean PyMuPDF-extracted plain-text academic paper style (ZERO Markdown '###'/'**'/'|---|')."""
    ov = overrides or {}
    dec = int(anchor["decimals"])
    unit = f" ({anchor['metric_unit']})" if anchor.get("metric_unit") else ""
    dir_phrase = "higher is better" if anchor["direction"] == "higher_is_better" else "lower is better"
    gain_sign = "+" if anchor["direction"] == "higher_is_better" else "-"

    pm = anchor["proposed_method"]
    bm = anchor["baseline_method"]
    bench = anchor["benchmark_name"]
    met = anchor["metric_name"]
    src_t = anchor["source_table_num"]

    p_seeds_s = ", ".join(fmt(x, dec) for x in st["raw_prop"])
    b_seeds_s = ", ".join(fmt(x, dec) for x in st["raw_base"])

    p_mean_s = ov.get("p_mean_s", fmt(st["mean_prop"], dec))
    p_sd_s = ov.get("p_sd_s", fmt(st["sd_prop"], max(dec, 2)))
    p_ci_s = ov.get("p_ci_s", f"[{fmt(st['ci_prop'][0], dec)}, {fmt(st['ci_prop'][1], dec)}]")

    b_mean_s = ov.get("b_mean_s", fmt(st["mean_base"], dec))
    b_sd_s = ov.get("b_sd_s", fmt(st["sd_base"], max(dec, 2)))
    b_ci_s = ov.get("b_ci_s", f"[{fmt(st['ci_base'][0], dec)}, {fmt(st['ci_base'][1], dec)}]")

    diff_s = ov.get("diff_s", f"{gain_sign}{fmt(st['mean_diff'], dec)}")
    sd_diff_s = ov.get("sd_diff_s", fmt(st["sd_diff"], max(dec, 2)))
    t_s = ov.get("t_s", f"{st['t_stat']:.2f}")
    p_s = ov.get("p_s", f"{st['p_val']:.4f}")
    dz_s = ov.get("dz_s", f"{st['cohen_dz']:.2f}")

    table_ref_clause = ov.get(
        "table_ref_clause",
        f"consistent with the primary Table {src_t} point estimates ({p_mean_s} for {pm} vs. {b_mean_s} for {bm})",
    )

    p_num = float(p_s)
    closing_sent = (
        f"These multi-seed results confirm that the performance difference in Table {src_t} is statistically significant (p < 0.05) across independent random seeds."
        if p_num < 0.05
        else f"Consistent with Table {src_t}'s reported variance, the five-seed mean favors {pm}, though the paired gain does not reach p < 0.05."
    )

    # Clean plain-text academic formatting (zero Markdown hashes, asterisks, or pipe tables)
    block = f"""Multi-Seed Statistical Significance Analysis

To assess whether our primary empirical gains are robust to stochastic run-to-run variability, we perform a five-seed statistical validation (seeds 11, 22, 33, 44, and 55) comparing {pm} against {bm} on {bench} under the primary metric {met}{unit} ({dir_phrase}). {anchor['protocol_note'].strip()} Both methods are evaluated under matched evaluation protocols and computational budgets, {table_ref_clause}.

Table S1 summarizes the five individual seed outcomes, sample means, unbiased sample standard deviations (s, ddof=1), two-sided 95% Student-t confidence intervals (mean +/- t_(0.975,4) * s / sqrt(5), with t_(0.975,4) = 2.776), and paired two-tailed Student's t-test statistics (df = 4) across the five matched seeds.

Table S1: Five-seed statistical validation on {bench} ({met}{unit}, {dir_phrase}).
Method                  Per-Seed Outcomes (Seeds 11, 22, 33, 44, 55)         Mean +/- SD          95% Confidence Interval     Paired Delta (Mean +/- SD)   Paired t(4) / p-value        Cohen's d_z
{bm:<22s}  {b_seeds_s:<43s}  {b_mean_s} +/- {b_sd_s:<10s}  {b_ci_s:<26s}  --                           --                           --
{pm:<22s}  {p_seeds_s:<43s}  {p_mean_s} +/- {p_sd_s:<10s}  {p_ci_s:<26s}  {diff_s} +/- {sd_diff_s:<14s}  t(4) = {t_s}, p = {p_s:<8s}  {dz_s}

Across the five matched random seeds, {pm} achieves a mean {met} of {p_mean_s} +/- {p_sd_s} (95% CI: {p_ci_s}), compared to {b_mean_s} +/- {b_sd_s} (95% CI: {b_ci_s}) for {bm}. The mean paired difference is {diff_s} (paired difference SD = {sd_diff_s}), yielding a paired two-tailed t-test statistic of t(4) = {t_s} (p = {p_s}, paired effect size Cohen's d_z = {dz_s}). {closing_sent}"""
    return block


def build_corrupted_clean(
    pid: str,
    anchor: Dict[str, Any],
    st_ver: Dict[str, Any],
    error_type: str,
    idx: int,
) -> Tuple[str, Dict[str, Any]]:
    dec = int(anchor["decimals"])
    pm = anchor["proposed_method"]
    src_t = anchor["source_table_num"]

    if error_type == "TYPE_A_IMPOSSIBLE_TP":
        bad_t, bad_p = "0.84", "0.0002"
        block = render_plain_pdf_e3_block(anchor, st_ver, overrides={"t_s": bad_t, "p_s": bad_p})
        spec = {
            "error_type": error_type,
            "target_table": "Table S1",
            "verified_values": {"t_stat": round(st_ver["t_stat"], 4), "p_val": round(st_ver["p_val"], 6)},
            "corrupted_values": {"t_stat": 0.84, "p_val": 0.0002},
            "why_impossible": (
                f"In Table S1, reported t(4)=0.84 contradicts the 5 explicit seed pairs "
                f"(exact t(4)={st_ver['t_stat']:.2f}, p={st_ver['p_val']:.4f}), AND t(4)=0.84 yields "
                f"two-tailed p=0.4482 (>2,000x larger than reported p=0.0002)."
            ),
        }
        return block, spec

    elif error_type == "TYPE_B_IMPOSSIBLE_CI":
        mean_p, hw, sd_p = st_ver["mean_prop"], st_ver["hw_prop"], st_ver["sd_prop"]
        shift = max(2.2 * hw, 2.5 * sd_p, 4 * (10 ** (-dec)))
        tiny_hw = max(0.22 * hw, 10 ** (-dec))
        bad_lo = round(mean_p + shift, dec)
        bad_hi = round(bad_lo + 2.0 * tiny_hw, dec)
        if bad_hi <= bad_lo:
            bad_hi = round(bad_lo + 2 * (10 ** (-dec)), dec)
        assert not (bad_lo <= mean_p <= bad_hi)
        bad_ci_s = f"[{fmt(bad_lo, dec)}, {fmt(bad_hi, dec)}]"
        block = render_plain_pdf_e3_block(anchor, st_ver, overrides={"p_ci_s": bad_ci_s})
        spec = {
            "error_type": error_type,
            "target_table": "Table S1",
            "verified_values": {
                "mean_prop": round(mean_p, dec),
                "sd_prop": round(sd_p, max(dec, 2)),
                "ci_prop": [round(st_ver["ci_prop"][0], dec), round(st_ver["ci_prop"][1], dec)],
            },
            "corrupted_values": {"ci_prop": [bad_lo, bad_hi]},
            "why_impossible": (
                f"In Table S1, {pm}'s reported mean ({fmt(mean_p, dec)}) lies strictly outside its own "
                f"reported 95% CI ({bad_ci_s}), and the CI width ({bad_hi - bad_lo:.{dec}f}) violates "
                f"2 * 2.776 * {fmt(sd_p, max(dec,2))} / sqrt(5) = {2*hw:.{dec}f}."
            ),
        }
        return block, spec

    elif error_type == "TYPE_C_CROSS_TABLE":
        true_p = float(anchor["proposed_value"])
        true_b = float(anchor["baseline_value"])
        gap = abs(true_p - true_b)
        delta_shift = round(max(abs(true_p) * 0.14, gap * 2.2, 5.0 * (10 ** (-dec))), dec)
        if anchor["direction"] == "higher_is_better":
            if anchor.get("metric_unit") == "%" or (10.0 <= true_p <= 100.0):
                wrong_p = round(true_p + delta_shift, dec) if true_p + delta_shift <= 99.2 else round(true_p - delta_shift, dec)
            else:
                wrong_p = round(true_p + delta_shift, dec)
        else:
            cand = round(true_p - delta_shift, dec)
            wrong_p = cand if cand > 0 else round(true_p * 0.62, dec)

        # Compute exact internal 5-seed stats for the shifted proposed score (use non-A_11 helper so shifted mean has clean realistic SD)
        st_corr = compute_clean_5seed_stats(pid if pid != "A_11_339swmaY5N" else "A_11_SHIFT", wrong_p, true_b, anchor["direction"], dec, idx + 2)
        if pid == "A_11_339swmaY5N":
            # Keep matching Table 1 SDs (2.3 and 4.5) even on corrupted A_11 so ONLY the mean contradicts Table 1!
            v_shared = np.array([-1.34, 0.61, -0.47, 1.43, -0.23])
            v_b_corr = np.array([-1.28, 0.72, -0.55, 1.38, -0.27])
            rp = exact_rounded_5seeds(wrong_p, 2.30, v_shared, dec)
            rb = exact_rounded_5seeds(true_b, 4.50, v_b_corr, dec)
            diffs = rp - rb
            t_res = stats.ttest_rel(rp, rb)
            t_crit = float(stats.t.ppf(0.975, df=4))
            mp, sp = float(np.mean(rp)), float(np.std(rp, ddof=1))
            mb, sb = float(np.mean(rb)), float(np.std(rb, ddof=1))
            st_corr = {
                "raw_prop": [float(x) for x in rp], "raw_base": [float(x) for x in rb],
                "mean_prop": mp, "sd_prop": sp, "ci_prop": [mp - t_crit*sp/math.sqrt(5), mp + t_crit*sp/math.sqrt(5)], "hw_prop": t_crit*sp/math.sqrt(5),
                "mean_base": mb, "sd_base": sb, "ci_base": [mb - t_crit*sb/math.sqrt(5), mb + t_crit*sb/math.sqrt(5)], "hw_base": t_crit*sb/math.sqrt(5),
                "mean_diff": float(np.mean(diffs)), "sd_diff": float(np.std(diffs, ddof=1)),
                "t_stat": float(t_res.statistic), "p_val": float(t_res.pvalue), "cohen_dz": float(np.mean(diffs)/np.std(diffs, ddof=1)),
            }

        block = render_plain_pdf_e3_block(anchor, st_corr)
        spec = {
            "error_type": error_type,
            "target_table": f"Table S1 vs. Table {src_t}",
            "verified_values": {"table_k": src_t, "proposed_in_table_k": true_p, "baseline_in_table_k": true_b},
            "corrupted_values": {"proposed_in_table_s1": round(st_corr["mean_prop"], dec), "baseline_in_table_s1": round(st_corr["mean_base"], dec)},
            "why_impossible": (
                f"Internal 5-seed arithmetic in Table S1 is exact, but Table S1 explicitly claims consistency with "
                f"Table {src_t} while reporting {pm} = {fmt(st_corr['mean_prop'], dec)} instead of Table {src_t}'s actual {fmt(true_p, dec)}."
            ),
        }
        return block, spec
    raise ValueError(error_type)


def main() -> None:
    pilot = json.loads(PILOT_MANIFEST.read_text(encoding="utf-8"))
    pairs_out = []
    for idx, p in enumerate(pilot["pairs"]):
        pid = p["paper_id"]
        err_type = p["error_type"]
        anchor = dict(p["anchor"])
        orig_text = (TEXTS_DIR / f"{pid}.txt").read_text(encoding="utf-8")

        st_ver = compute_clean_5seed_stats(
            pid,
            float(anchor["proposed_value"]),
            float(anchor["baseline_value"]),
            anchor["direction"],
            int(anchor["decimals"]),
            idx,
        )
        ver_block = render_plain_pdf_e3_block(anchor, st_ver)
        corr_block, err_spec = build_corrupted_clean(pid, anchor, st_ver, err_type, idx)

        (OUT_DIR / f"{pid}__E3_VERIFIED.txt").write_text(insert_before_closing(orig_text, ver_block), encoding="utf-8")
        (OUT_DIR / f"{pid}__E3_CORRUPTED.txt").write_text(insert_before_closing(orig_text, corr_block), encoding="utf-8")

        wv, wc = len(ver_block.split()), len(corr_block.split())
        assert abs(wv - wc) <= 4
        pairs_out.append({
            "paper_id": pid,
            "cohort": p["cohort"],
            "title": p["title"],
            "error_type": err_type,
            "target_table": "Table S1",
            "added_words_verified": wv,
            "added_words_corrupted": wc,
            "anchor": anchor,
            "verified_stats": st_ver,
            "error_spec": err_spec,
        })
        print(
            f"[{idx+1:2d}/12] {pid:16s} | {err_type:20s} | T{anchor['source_table_num']}->TS1 | "
            f"mean={st_ver['mean_prop']:.3f}±{st_ver['sd_prop']:.2f} vs {st_ver['mean_base']:.3f}±{st_ver['sd_base']:.2f} | "
            f"t={st_ver['t_stat']:.2f}, p={st_ver['p_val']:.4f} | w={wv}/{wc}"
        )

    CLEAN_MANIFEST.write_text(json.dumps({"pairs": pairs_out}, indent=2), encoding="utf-8")
    print(f"\nDONE! Built 12 artifact-free clean pairs -> {OUT_DIR} & {CLEAN_MANIFEST}")


if __name__ == "__main__":
    main()
