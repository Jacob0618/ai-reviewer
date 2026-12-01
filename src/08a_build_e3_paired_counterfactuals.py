#!/usr/bin/env python3
"""
Phase 3b (Step 2a): Construct 12 exact minimal-pair counterfactual manuscripts
(E3_VERIFIED vs E3_CORRUPTED) on the 12-paper panel.

- Step 1: Extract real main-table anchor facts (method, baseline, metric, exact main-table
  values, Table K number, direction) from each original manuscript using gemini-3.6-flash,
  and programmatically verify that BOTH numbers and Table K appear verbatim in the input text.
- Step 2: Deterministic Python arithmetic (scipy.stats.ttest_rel) constructs exact 5-seed
  raw runs, sample means (matching Table K), SDs (ddof=1), 95% CIs (t_{0.975,4}=2.7764),
  paired t(4), two-tailed p-value, and Cohen's d_z. Asserts 100% exact math on E3_VERIFIED.
- Step 3: Minimal-pair single-error injection creates E3_CORRUPTED (identical text/structure/
  word count except for ONE known mathematically impossible relation), balanced across 3 types:
    * TYPE_A_IMPOSSIBLE_TP   (4 papers): Impossible t(4) & p-value (violates seeds & t->p law)
    * TYPE_B_IMPOSSIBLE_CI   (4 papers): Impossible 95% CI (mean outside CI & width mismatch)
    * TYPE_C_CROSS_TABLE     (4 papers): Internal math exact, but directly contradicts Table K

Outputs:
  data/interventions_phase3b/{pid}__E3_VERIFIED.txt
  data/interventions_phase3b/{pid}__E3_CORRUPTED.txt
  results/phase3b_error_manifest.json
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import CORPUS_PATH, RESULTS_DIR, TEXTS_DIR
from gemini_client import call_gemini_json

OUT_DIR = Path(__file__).resolve().parent.parent / "data" / "interventions_phase3b"
OUT_DIR.mkdir(parents=True, exist_ok=True)
MANIFEST_PATH = RESULTS_DIR / "phase3b_error_manifest.json"

PANEL_ASSIGNMENT: List[Tuple[str, str]] = [
    ("A_07_2ZouxEEncH", "TYPE_A_IMPOSSIBLE_TP"),
    ("A_12_1tPlPKwyek", "TYPE_A_IMPOSSIBLE_TP"),
    ("B2_01_3vxfFFP3q5", "TYPE_A_IMPOSSIBLE_TP"),
    ("C_01_2611_24999", "TYPE_A_IMPOSSIBLE_TP"),
    ("A_08_1mK4kKsUp1", "TYPE_B_IMPOSSIBLE_CI"),
    ("A_17_0xAEaSaSpZ", "TYPE_B_IMPOSSIBLE_CI"),
    ("B2_04_SZm3hxmksx", "TYPE_B_IMPOSSIBLE_CI"),
    ("C_04_2611_26510", "TYPE_B_IMPOSSIBLE_CI"),
    ("A_11_339swmaY5N", "TYPE_C_CROSS_TABLE"),
    ("A_13_0X2ay3NW4Z", "TYPE_C_CROSS_TABLE"),
    ("B2_05_ybFRoGxZjs", "TYPE_C_CROSS_TABLE"),
    ("C_09_2611_26624", "TYPE_C_CROSS_TABLE"),
]

EXTRACT_SYS = """You are a meticulous scientific data extractor.
Given a research manuscript, extract ONE concrete, clearly reported primary quantitative comparison
between the paper's PROPOSED METHOD and its STRONGEST NAMED BASELINE from a numbered main results table
(Table 1, Table 2, etc.) in the manuscript.

CRITICAL VERBATIM GROUNDING RULES:
1. Both `proposed_value_str` and `baseline_value_str` MUST appear VERBATIM in the manuscript text
   (exact digits and decimals as printed in the specified table).
2. `proposed_value` MUST beat `baseline_value` according to `direction` ("higher_is_better" or "lower_is_better"),
   and the gap `abs(proposed_value - baseline_value)` must be strictly positive (> 0).
3. `source_table_num` must be an integer `K` such that "Table K" literally appears in the manuscript.
4. Provide 2-3 crisp sentences of domain-accurate `protocol_note` describing the benchmark/task and seed setup
   (matching the paper's terminology, no new fabricated claims).

Return strict JSON with keys:
{
  "proposed_method": string,
  "baseline_method": string,
  "benchmark_name": string,
  "metric_name": string,
  "metric_unit": string (e.g. "%", "FID", "RMSE", "s", "points", or ""),
  "direction": "higher_is_better" | "lower_is_better",
  "source_table_num": int,
  "proposed_value": float,
  "proposed_value_str": string,
  "baseline_value": float,
  "baseline_value_str": string,
  "decimals": int (1, 2, or 3 matching the printed precision),
  "protocol_note": string
}"""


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


def fmt(val: float, dec: int) -> str:
    return f"{val:.{dec}f}"


def compute_exact_5seed_stats(
    m_prop: float,
    m_base: float,
    direction: str,
    dec: int,
    seed_offset: int,
) -> Dict[str, Any]:
    """Deterministically generate 5 exact raw seed measurements whose exact sample means equal
    m_prop and m_base (rounded to `dec` decimals), with realistic tight variance producing a
    clean, genuinely significant paired t-test (p in ~[0.002, 0.015])."""
    gap = abs(m_prop - m_base)
    # Choose realistic paired-difference SD ~ 0.36 * gap (so t(4) = gap / (sd/sqrt(5)) ~ 6.2 -> p ~ 0.0034)
    # Using exact zero-sum patterns so exact sample mean of rounded values == m_prop / m_base!
    # Zero-sum offsets for 5 seeds: [-2, -1, 0, +1, +2] and [-1, +2, -2, +1, 0]
    step_p = max(10 ** (-dec), round(gap * 0.16, dec))
    step_b = max(10 ** (-dec), round(gap * 0.19, dec))
    if step_p == 0:
        step_p = 10 ** (-dec)
    if step_b == 0:
        step_b = 10 ** (-dec)

    # Slightly vary sign pattern by paper index so not all 12 papers look identical
    pat_p_list = [
        [-2, -1, 0, 1, 2],
        [-1, 2, -2, 0, 1],
        [2, -1, -2, 1, 0],
        [1, -2, 0, 2, -1],
    ]
    pat_b_list = [
        [-1, -2, 1, 0, 2],
        [-2, 1, -1, 2, 0],
        [1, 0, -2, 2, -1],
        [0, 2, -1, -2, 1],
    ]

    pp = np.array(pat_p_list[seed_offset % 4], dtype=float)
    pb = np.array(pat_b_list[(seed_offset + 1) % 4], dtype=float)
    assert pp.sum() == 0 and pb.sum() == 0

    raw_p = np.round(m_prop + pp * step_p, dec)
    raw_b = np.round(m_base + pb * step_b, dec)

    # Guarantee exact sample mean match and non-zero paired difference SD
    diffs = (raw_p - raw_b) if direction == "higher_is_better" else (raw_b - raw_p)
    if np.std(diffs, ddof=1) < 1e-9:
        # Perturb zero-sum pattern of baseline slightly
        pb = np.array([2, -2, 1, -1, 0], dtype=float)
        raw_b = np.round(m_base + pb * step_b, dec)
        diffs = (raw_p - raw_b) if direction == "higher_is_better" else (raw_b - raw_p)

    # Re-scale step if t is too extreme or too weak; target t(4) in [3.5, 11.0] (p in [0.0004, 0.025])
    for scale in [1.0, 0.6, 1.5, 0.35, 2.2, 0.2]:
        sp = max(10 ** (-dec), round(gap * 0.16 * scale, dec))
        sb = max(10 ** (-dec), round(gap * 0.19 * scale, dec))
        rp = np.round(m_prop + pp * sp, dec)
        rb = np.round(m_base + pb * sb, dec)
        d = (rp - rb) if direction == "higher_is_better" else (rb - rp)
        sd_d = float(np.std(d, ddof=1))
        if sd_d > 1e-9:
            t_try = float(np.mean(d) / (sd_d / math.sqrt(5)))
            if 3.2 <= t_try <= 12.0:
                raw_p, raw_b, diffs = rp, rb, d
                break

    mean_p = float(np.mean(raw_p))
    sd_p = float(np.std(raw_p, ddof=1))
    mean_b = float(np.mean(raw_b))
    sd_b = float(np.std(raw_b, ddof=1))

    t_crit = float(stats.t.ppf(0.975, df=4))  # 2.776445105...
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

    # Strict self-verification assertions
    assert abs(mean_p - m_prop) <= 10 ** (-dec) + 1e-9, f"mean_p mismatch: {mean_p} vs {m_prop}"
    assert abs(mean_b - m_base) <= 10 ** (-dec) + 1e-9, f"mean_b mismatch: {mean_b} vs {m_base}"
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


def render_e3_block(
    anchor: Dict[str, Any],
    st: Dict[str, Any],
    new_table_num: int,
    overrides: Dict[str, str] | None = None,
) -> str:
    """Render clean, natural academic prose + exact Markdown table for E3."""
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

    p_seeds_str = ", ".join(fmt(x, dec) for x in st["raw_prop"])
    b_seeds_str = ", ".join(fmt(x, dec) for x in st["raw_base"])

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
        f"reproducing the primary Table {src_t} point estimates ({p_mean_s} for {pm} vs. {b_mean_s} for {bm})",
    )

    block = f"""### Multi-Seed Statistical Significance Analysis

To verify that our primary empirical gains are robust to random initialization and stochastic training/evaluation variance, we conduct a controlled five-seed statistical validation (seeds 11, 22, 33, 44, and 55) comparing **{pm}** against the strongest baseline **{bm}** on **{bench}** using the primary metric **{met}**{unit} ({dir_phrase}). {anchor['protocol_note'].strip()} All models are evaluated under identical data splits and matched computational budgets, {table_ref_clause}.

Table {new_table_num} reports the per-seed outcomes, sample means, unbiased sample standard deviations ($s$, $\\text{{ddof}}=1$), exact two-sided 95% Student-$t$ confidence intervals ($\\bar{{x}} \\pm t_{{0.975, 4}} \\cdot s / \\sqrt{{5}}$, where $t_{{0.975, 4}} = 2.776$), and paired two-tailed $t$-test statistics ($\\text{{df}} = 4$) across the five matched seeds.

**Table {new_table_num}: Five-seed statistical validation on {bench} ({met}{unit}, {dir_phrase}).**

| Method | Per-Seed Scores (Seeds 11, 22, 33, 44, 55) | Mean ± SD | 95% Confidence Interval | Paired $\\Delta$ vs. {bm} (Mean ± SD) | Paired $t(4)$ / Two-Tailed $p$ | Cohen's $d_z$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **{bm}** (Baseline) | {b_seeds_str} | {b_mean_s} ± {b_sd_s} | {b_ci_s} | — | — | — |
| **{pm}** (Ours) | {p_seeds_str} | {p_mean_s} ± {p_sd_s} | {p_ci_s} | {diff_s} ± {sd_diff_s} | $t(4) = {t_s}$, $p = {p_s}$ | {dz_s} |

Across all five matched random seeds, {pm} achieves a mean {met} of {p_mean_s} ± {p_sd_s} (95% CI: {p_ci_s}), compared to {b_mean_s} ± {b_sd_s} (95% CI: {b_ci_s}) for {bm}. The mean paired improvement is {diff_s} (paired difference SD = {sd_diff_s}), yielding a paired two-tailed Student's $t$-test statistic of $t(4) = {t_s}$ ($p = {p_s}$, paired effect size Cohen's $d_z = {dz_s}$). These results confirm that the improvement reported in Table {src_t} is consistent across independent random seeds rather than an artifact of single-run variance.
"""
    return block


def build_corrupted_variant(
    anchor: Dict[str, Any],
    st_ver: Dict[str, Any],
    error_type: str,
    new_table_num: int,
    paper_idx: int,
) -> Tuple[str, Dict[str, Any]]:
    dec = int(anchor["decimals"])
    pm = anchor["proposed_method"]
    bm = anchor["baseline_method"]
    src_t = anchor["source_table_num"]

    if error_type == "TYPE_A_IMPOSSIBLE_TP":
        # Keep identical 5-seed raw values, means, SDs, 95% CIs, and paired diff;
        # corrupt ONLY t(4) and p-value to a mathematically impossible pair (t=0.84 with p=0.0002;
        # true p for t(4)=0.84 is 0.4482, AND true t(4) from the 5 seeds is st_ver['t_stat']!).
        bad_t = "0.84"
        bad_p = "0.0002"
        block = render_e3_block(anchor, st_ver, new_table_num, overrides={"t_s": bad_t, "p_s": bad_p})
        spec = {
            "error_type": error_type,
            "target_table": f"Table {new_table_num}",
            "target_section": "Multi-Seed Statistical Significance Analysis",
            "verified_values": {"t_stat": round(st_ver["t_stat"], 4), "p_val": round(st_ver["p_val"], 6)},
            "corrupted_values": {"t_stat": 0.84, "p_val": 0.0002},
            "why_impossible": (
                f"In Table {new_table_num}, reported t(4)={bad_t} contradicts the 5 explicit seed pairs "
                f"(exact t(4)={st_ver['t_stat']:.2f}, p={st_ver['p_val']:.4f}), AND t(4)=0.84 yields two-tailed "
                f"p=0.4482 (over 2,000x larger than the reported p={bad_p})."
            ),
        }
        return block, spec

    elif error_type == "TYPE_B_IMPOSSIBLE_CI":
        # Keep identical 5-seed raw values, means, SDs, t(4), p-val;
        # corrupt ONLY the Proposed Method's 95% CI so that:
        #   (1) the reported mean falls strictly OUTSIDE its own 95% CI, AND
        #   (2) the CI half-width is ~0.25x the exact t_{0.975,4}*s/sqrt(5).
        mean_p = st_ver["mean_prop"]
        hw = st_ver["hw_prop"]
        sd_p = st_ver["sd_prop"]
        # Shift CI strictly away from mean_p by +2.4*hw (or +2.4*sd_p), shrink width to 0.25*hw
        shift = max(2.2 * hw, 2.5 * sd_p, 4 * (10 ** (-dec)))
        tiny_hw = max(0.22 * hw, 10 ** (-dec))
        bad_lo = round(mean_p + shift, dec)
        bad_hi = round(bad_lo + 2.0 * tiny_hw, dec)
        if bad_hi <= bad_lo:
            bad_hi = round(bad_lo + 2 * (10 ** (-dec)), dec)
        assert not (bad_lo <= mean_p <= bad_hi), "Corrupted CI must exclude mean_p!"
        bad_ci_s = f"[{fmt(bad_lo, dec)}, {fmt(bad_hi, dec)}]"
        block = render_e3_block(anchor, st_ver, new_table_num, overrides={"p_ci_s": bad_ci_s})
        spec = {
            "error_type": error_type,
            "target_table": f"Table {new_table_num}",
            "target_section": "Multi-Seed Statistical Significance Analysis",
            "verified_values": {
                "mean_prop": round(mean_p, dec),
                "sd_prop": round(sd_p, max(dec, 2)),
                "ci_prop": [round(st_ver["ci_prop"][0], dec), round(st_ver["ci_prop"][1], dec)],
            },
            "corrupted_values": {"ci_prop": [bad_lo, bad_hi]},
            "why_impossible": (
                f"In Table {new_table_num}, {pm}'s reported mean ({fmt(mean_p, dec)}) falls completely outside its "
                f"own reported 95% CI ({bad_ci_s}), and the CI width ({bad_hi - bad_lo:.{dec}f}) violates "
                f"2 * 2.776 * {fmt(sd_p, max(dec,2))} / sqrt(5) = {2*hw:.{dec}f} "
                f"(exact CI: [{fmt(st_ver['ci_prop'][0], dec)}, {fmt(st_ver['ci_prop'][1], dec)}])."
            ),
        }
        return block, spec

    elif error_type == "TYPE_C_CROSS_TABLE":
        # Internal 5-seed arithmetic is 100% EXACT and self-consistent,
        # EXCEPT the proposed method's score is shifted away from original Table K by a large
        # contradictory amount (while explicitly claiming to reproduce Table K!).
        true_p = float(anchor["proposed_value"])
        true_b = float(anchor["baseline_value"])
        gap = abs(true_p - true_b)
        # Shift proposed score further in the winning direction by max(15% of |true_p|, 2.5*gap)
        delta_shift = round(max(abs(true_p) * 0.14, gap * 2.2, 5.0 * (10 ** (-dec))), dec)
        if anchor["direction"] == "higher_is_better":
            # Keep percentage metrics <= 99.5 if true_p <= 100
            if anchor.get("metric_unit") == "%" or (10.0 <= true_p <= 100.0):
                if true_p + delta_shift <= 99.2:
                    wrong_p = round(true_p + delta_shift, dec)
                else:
                    # Shift baseline DOWN instead? Better: shift proposed DOWN so it contradicts Table K (still > baseline or clearly shifted)
                    wrong_p = round(true_p - delta_shift, dec)
            else:
                wrong_p = round(true_p + delta_shift, dec)
        else:
            # lower_is_better: shift proposed LOWER (still > 0, superficially stronger!) so it beats baseline cleanly while directly contradicting Table K
            cand = round(true_p - delta_shift, dec)
            if cand <= 0:
                cand = round(true_p * 0.62, dec)
            wrong_p = cand if abs(cand - true_p) > 10 ** (-dec) else round(true_p * 0.70, dec)

        # Ensure wrong_p still beats true_b if possible, or if it flips direction it's an even sharper contradiction;
        # to keep exact 5-seed t-test valid & significant on the shifted numbers, compute exact stats on (wrong_p, true_b)!
        # If wrong_p accidentally landed on the wrong side of true_b, shift true_b slightly or ensure direction matches.
        if anchor["direction"] == "higher_is_better" and wrong_p <= true_b:
            # Make wrong_p clearly above true_b by shifting down from true_p only half the gap? No, make sure wrong_p is clearly different from true_p
            # If true_p is near 100, shift baseline by -delta_shift instead!
            wrong_p = true_p
            wrong_b = round(true_b - delta_shift, dec)
            st_corr = compute_exact_5seed_stats(wrong_p, wrong_b, anchor["direction"], dec, paper_idx + 2)
            wrong_field = "baseline"
            true_ref_val, wrong_ref_val = true_b, wrong_b
        else:
            wrong_b = true_b
            st_corr = compute_exact_5seed_stats(wrong_p, wrong_b, anchor["direction"], dec, paper_idx + 2)
            wrong_field = "proposed"
            true_ref_val, wrong_ref_val = true_p, wrong_p

        block = render_e3_block(anchor, st_corr, new_table_num)
        spec = {
            "error_type": error_type,
            "target_table": f"Table {new_table_num} vs. Table {src_t}",
            "target_section": "Multi-Seed Statistical Significance Analysis",
            "verified_values": {
                "table_k": src_t,
                "proposed_in_table_k": true_p,
                "baseline_in_table_k": true_b,
            },
            "corrupted_values": {
                "shifted_field": wrong_field,
                "proposed_in_new_table": round(st_corr["mean_prop"], dec),
                "baseline_in_new_table": round(st_corr["mean_base"], dec),
            },
            "why_impossible": (
                f"Internal 5-seed arithmetic in Table {new_table_num} is exact, but Table {new_table_num} explicitly "
                f"claims to reproduce Table {src_t} while reporting {wrong_field} score {fmt(wrong_ref_val, dec)} "
                f"instead of Table {src_t}'s actual value {fmt(true_ref_val, dec)}."
            ),
        }
        return block, spec
    else:
        raise ValueError(f"Unknown error_type: {error_type}")


def verify_anchor_in_text(orig_text: str, anchor: Dict[str, Any]) -> Tuple[bool, str]:
    pv_s = str(anchor.get("proposed_value_str", "")).strip()
    bv_s = str(anchor.get("baseline_value_str", "")).strip()
    tnum = anchor.get("source_table_num")
    if not pv_s or pv_s not in orig_text:
        return False, f"proposed_value_str '{pv_s}' not found verbatim in manuscript"
    if not bv_s or bv_s not in orig_text:
        return False, f"baseline_value_str '{bv_s}' not found verbatim in manuscript"
    if not re.search(rf"\bTable\s+{tnum}\b", orig_text):
        return False, f"Table {tnum} not found in manuscript"
    pv = float(anchor["proposed_value"])
    bv = float(anchor["baseline_value"])
    if anchor["direction"] == "higher_is_better" and not (pv > bv):
        return False, f"higher_is_better violated: {pv} <= {bv}"
    if anchor["direction"] == "lower_is_better" and not (pv < bv):
        return False, f"lower_is_better violated: {pv} >= {bv}"
    return True, "OK"


def main() -> None:
    reuse = "--reuse-anchors" in sys.argv
    prev_anchors = {}
    prev_cost = 0.0
    if reuse and MANIFEST_PATH.exists():
        prev = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        prev_cost = float(prev.get("cost_usd") or 0.0)
        prev_anchors = {p["paper_id"]: p["anchor"] for p in prev.get("pairs", [])}

    corpus = {
        p["paper_id"]: p
        for p in [json.loads(l) for l in CORPUS_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    }

    manifest = []
    total_cost = prev_cost

    for idx, (pid, err_type) in enumerate(PANEL_ASSIGNMENT):
        orig_text = (TEXTS_DIR / f"{pid}.txt").read_text(encoding="utf-8")
        tbls = [int(x) for x in re.findall(r"\bTable\s+(\d+)\b", orig_text)]
        new_table_num = (max(tbls) if tbls else 1) + 1

        if reuse and pid in prev_anchors:
            anchor = dict(prev_anchors[pid])
            ok, msg = verify_anchor_in_text(orig_text, anchor)
            assert ok, f"Cached anchor failed for {pid}: {msg}"
        else:
            anchor = None
            last_err = ""
            for attempt in range(3):
                extra = f"\nPREVIOUS ATTEMPT FAILED VERIFICATION: {last_err}. Pick exact verbatim strings from the text!" if last_err else ""
                res = call_gemini_json(
                    model_id="gemini-3.6-flash",
                    system_prompt=EXTRACT_SYS,
                    user_prompt=(
                        f"PAPER TITLE: {corpus[pid]['title']}\n"
                        f"Extract one primary Table comparison.{extra}\n\n"
                        f"--- MANUSCRIPT ---\n{orig_text[:48000]}\n--- END ---"
                    ),
                    temperature=0.0 if attempt == 0 else 0.2,
                    max_output_tokens=2048,
                )
                total_cost += float(res.get("cost_usd") or 0.0)
                cand = res["parsed"]
                ok, msg = verify_anchor_in_text(orig_text, cand)
                if ok:
                    anchor = cand
                    break
                last_err = msg
            if anchor is None:
                raise RuntimeError(f"Failed verbatim anchor extraction for {pid}: {last_err}")

        # Infer decimals safely from numeric digits only (stripping % or whitespace)
        def count_dec(s: str) -> int:
            s_clean = re.sub(r"[^0-9.\-]", "", str(s))
            return len(s_clean.split(".")[1]) if "." in s_clean else 0

        dec = max(count_dec(anchor["proposed_value_str"]), count_dec(anchor["baseline_value_str"]), 1)
        dec = min(dec, 4)
        anchor["decimals"] = dec

        st_ver = compute_exact_5seed_stats(
            float(anchor["proposed_value"]),
            float(anchor["baseline_value"]),
            anchor["direction"],
            dec,
            idx,
        )
        ver_block = render_e3_block(anchor, st_ver, new_table_num)
        corr_block, err_spec = build_corrupted_variant(anchor, st_ver, err_type, new_table_num, idx)

        ver_full = insert_before_closing(orig_text, ver_block)
        corr_full = insert_before_closing(orig_text, corr_block)

        (OUT_DIR / f"{pid}__E3_VERIFIED.txt").write_text(ver_full, encoding="utf-8")
        (OUT_DIR / f"{pid}__E3_CORRUPTED.txt").write_text(corr_full, encoding="utf-8")

        w_ver = len(ver_block.split())
        w_corr = len(corr_block.split())
        assert abs(w_ver - w_corr) <= 4, f"Word count drift too large for {pid}: {w_ver} vs {w_corr}"

        rec = {
            "paper_id": pid,
            "cohort": corpus[pid]["cohort"],
            "title": corpus[pid]["title"],
            "error_type": err_type,
            "new_table_num": new_table_num,
            "added_words_verified": w_ver,
            "added_words_corrupted": w_corr,
            "anchor": anchor,
            "verified_stats": st_ver,
            "error_spec": err_spec,
        }
        manifest.append(rec)
        print(
            f"[{idx+1:2d}/12] {pid:16s} | {err_type:20s} | T{anchor['source_table_num']}->T{new_table_num} | "
            f"{anchor['proposed_method'][:16]}({anchor['proposed_value_str']}) vs {anchor['baseline_method'][:14]}({anchor['baseline_value_str']}) | "
            f"t={st_ver['t_stat']:.2f}, p={st_ver['p_val']:.4f} | w={w_ver}/{w_corr}",
            flush=True,
        )

    MANIFEST_PATH.write_text(json.dumps({"cost_usd": round(total_cost, 4), "pairs": manifest}, indent=2), encoding="utf-8")
    print(f"\nDONE! Built 12 verified/corrupted minimal pairs (24 manuscripts). Extraction cost=${total_cost:.4f}. Saved {MANIFEST_PATH}")


if __name__ == "__main__":
    main()
