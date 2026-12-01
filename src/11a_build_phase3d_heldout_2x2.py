#!/usr/bin/env python3
"""
Phase 3d (R2-Point 2, Step 1): Held-Out 2x2 Factorial Mechanism Benchmark
(Table Consistency: VERIFIED vs CORRUPTED) x (External Evidence: NO_AUDIT vs WITH_OBJECTIVE_AUDIT)

Selects 12 BRAND-NEW held-out papers (H1: 6 Cohort A + 3 Cohort B2 + 3 Cohort C)
with ZERO overlap with Phase 2, Phase 3a, or Phase 3b pilot/clean papers.
Freezes the exact artifact-free clean generator rules from Phase 3b Clean:
  - Irregular asymmetric zero-sum 5-seed vectors (non-AP, non-symmetric)
  - Plain-text PyMuPDF-style Table S1 (zero Markdown '###'/'**'/'|---|')
  - Verbatim-verified main-table anchors (checked directly against paper text)
  - Balanced error subtypes: 4x TYPE_A_IMPOSSIBLE_TP, 4x TYPE_B_IMPOSSIBLE_CI, 4x TYPE_C_CROSS_TABLE
  - Strictly neutral, purely numerical Independent Recalculation Note for WITH_OBJECTIVE_AUDIT
    (zero normative words, zero scoring guidance).
"""
from __future__ import annotations

import json
import math
import re
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import CORPUS_PATH, DATA_DIR, RESULTS_DIR
from gemini_client import call_gemini_json

# Reuse exact frozen clean generator helpers from Phase 3b Clean
from importlib.machinery import SourceFileLoader
_p3b = SourceFileLoader("p3b_clean", str(Path(__file__).resolve().parent / "08a_build_e3_clean.py")).load_module()

OUT_DIR = DATA_DIR / "interventions_phase3d_2x2"
OUT_DIR.mkdir(parents=True, exist_ok=True)
MANIFEST_PATH = RESULTS_DIR / "phase3d_2x2_manifest.json"
ANCHOR_MODEL = "gemini-3.6-flash"

# 12 brand-new held-out papers (H1), ZERO overlap with Phase 2/3a/3b
HELDOUT_H1: List[Tuple[str, str]] = [
    # 6 Cohort A (balanced 2 A, 2 B, 2 C error types)
    ("A_01_3GvThWswFd", "TYPE_A_IMPOSSIBLE_TP"),
    ("A_02_1YLDlrCVvr", "TYPE_B_IMPOSSIBLE_CI"),
    ("A_03_1LQg9N8lly", "TYPE_C_CROSS_TABLE"),
    ("A_04_2FaHRono5T", "TYPE_A_IMPOSSIBLE_TP"),
    ("A_05_1MI7X0ZL2J", "TYPE_B_IMPOSSIBLE_CI"),
    ("A_06_12nS7mYinw", "TYPE_C_CROSS_TABLE"),
    # 3 Cohort B2 (1 A, 1 B, 1 C)
    ("B2_02_s15HrqCqbr", "TYPE_A_IMPOSSIBLE_TP"),
    ("B2_03_7BQkXXM8Fy", "TYPE_B_IMPOSSIBLE_CI"),
    ("B2_06_TqYjhJrp9m", "TYPE_C_CROSS_TABLE"),
    # 3 Cohort C (1 A, 1 B, 1 C)
    ("C_02_2611_25000", "TYPE_A_IMPOSSIBLE_TP"),
    ("C_03_2611_25001", "TYPE_B_IMPOSSIBLE_CI"),
    ("C_05_2611_26427", "TYPE_C_CROSS_TABLE"),
]


def extract_anchor(pid: str, title: str, text: str) -> Tuple[Dict[str, Any], float]:
    sys_p = (
        "You extract ONE clean, prominent quantitative comparison from a main experimental results table "
        "in a machine learning paper. CRITICAL RULES:\n"
        "1. Pick a main table (e.g., Table 1 or Table 2) where the paper's proposed method clearly outperforms "
        "a named competitive baseline on a primary numeric metric.\n"
        "2. Prefer a metric reported as a SINGLE point estimate (without +/- SD already in the main table) "
        "on a continuous or large-benchmark percentage scale (not tiny discrete counts).\n"
        "3. Both `proposed_value_str` and `baseline_value_str` MUST appear VERBATIM as exact substrings in the paper text.\n"
        "4. `proposed_value` and `baseline_value` must have a clear non-zero gap (>= 5x last decimal place) in the stated direction.\n"
        "5. Provide a concise 1-sentence domain-accurate `protocol_note` describing the evaluation setting.\n"
        "Return strict JSON:\n"
        "{\"source_table_num\": \"1\", \"proposed_method\": \"...\", \"baseline_method\": \"...\", "
        "\"benchmark_name\": \"...\", \"metric_name\": \"...\", \"metric_unit\": \"%\" or \"\", "
        "\"direction\": \"higher_is_better\" or \"lower_is_better\", "
        "\"proposed_value_str\": \"...\", \"baseline_value_str\": \"...\", "
        "\"proposed_value\": float, \"baseline_value\": float, \"protocol_note\": \"...\"}"
    )
    usr_p = f"Paper ID: {pid}\nTitle: {title}\n\nPAPER TEXT:\n{text[:45000]}\n\nReturn ONLY valid JSON."
    cost = 0.0
    last_err = ""
    for attempt in range(3):
        up = usr_p if attempt == 0 else usr_p + f"\n\nRETRY FIX: {last_err}"
        res = call_gemini_json(ANCHOR_MODEL, sys_p, up, temperature=0.0, max_output_tokens=8192)
        cost += float(res.get("cost_usd") or 0.0)
        a = res["parsed"]
        ps = str(a["proposed_value_str"]).strip().rstrip("%")
        bs = str(a["baseline_value_str"]).strip().rstrip("%")
        pv, bv = float(a["proposed_value"]), float(a["baseline_value"])
        if ps not in text or bs not in text:
            last_err = f"Verbatim check failed: proposed='{ps}' in_text={ps in text}, baseline='{bs}' in_text={bs in text}. Choose values appearing verbatim!"
            continue
        if a["direction"] == "higher_is_better" and not (pv > bv):
            last_err = f"Direction mismatch: higher_is_better but proposed={pv} <= baseline={bv}"
            continue
        if a["direction"] == "lower_is_better" and not (pv < bv):
            last_err = f"Direction mismatch: lower_is_better but proposed={pv} >= baseline={bv}"
            continue
        dec = max(
            len(ps.split(".")[1]) if "." in ps else 0,
            len(bs.split(".")[1]) if "." in bs else 0,
        )
        dec = max(1, min(dec, 3))
        if abs(pv - bv) < 4 * (10 ** (-dec)):
            last_err = f"Gap too tiny: |{pv}-{bv}| for dec={dec}"
            continue
        a["decimals"] = dec
        a["proposed_value_str"] = ps
        a["baseline_value_str"] = bs
        return a, cost
    raise RuntimeError(f"{pid}: anchor extraction failed: {last_err}")


def build_corrupted_h1(
    pid: str,
    anchor: Dict[str, Any],
    st_ver: Dict[str, Any],
    error_type: str,
    idx: int,
) -> Tuple[str, Dict[str, Any], Dict[str, Any]]:
    """Build corrupted Table S1 + return reported values dict for neutral audit note."""
    dec = int(anchor["decimals"])
    fmt = _p3b.fmt
    render = _p3b.render_plain_pdf_e3_block
    pm = anchor["proposed_method"]
    src_t = anchor["source_table_num"]

    rep_vals = {
        "p_mean_s": fmt(st_ver["mean_prop"], dec),
        "p_sd_s": fmt(st_ver["sd_prop"], max(dec, 2)),
        "p_ci_s": f"[{fmt(st_ver['ci_prop'][0], dec)}, {fmt(st_ver['ci_prop'][1], dec)}]",
        "b_mean_s": fmt(st_ver["mean_base"], dec),
        "b_sd_s": fmt(st_ver["sd_base"], max(dec, 2)),
        "b_ci_s": f"[{fmt(st_ver['ci_base'][0], dec)}, {fmt(st_ver['ci_base'][1], dec)}]",
        "diff_s": ("+" if anchor["direction"] == "higher_is_better" else "-") + fmt(st_ver["mean_diff"], dec),
        "sd_diff_s": fmt(st_ver["sd_diff"], max(dec, 2)),
        "t_s": f"{st_ver['t_stat']:.2f}",
        "p_s": f"{st_ver['p_val']:.4f}",
        "dz_s": f"{st_ver['cohen_dz']:.2f}",
        "p_seeds_s": ", ".join(fmt(x, dec) for x in st_ver["raw_prop"]),
        "b_seeds_s": ", ".join(fmt(x, dec) for x in st_ver["raw_base"]),
    }

    if error_type == "TYPE_A_IMPOSSIBLE_TP":
        bad_t, bad_p = "0.84", "0.0002"
        block = render(anchor, st_ver, overrides={"t_s": bad_t, "p_s": bad_p})
        rep_vals["t_s"] = bad_t
        rep_vals["p_s"] = bad_p
        spec = {
            "error_type": error_type,
            "target_table": "Table S1",
            "verified_values": {"t_stat": round(st_ver["t_stat"], 4), "p_val": round(st_ver["p_val"], 6)},
            "corrupted_values": {"t_stat": 0.84, "p_val": 0.0002},
        }
        return block, spec, rep_vals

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
        block = render(anchor, st_ver, overrides={"p_ci_s": bad_ci_s})
        rep_vals["p_ci_s"] = bad_ci_s
        spec = {
            "error_type": error_type,
            "target_table": "Table S1",
            "verified_values": {"ci_prop": [round(x, dec) for x in st_ver["ci_prop"]]},
            "corrupted_values": {"ci_prop": [bad_lo, bad_hi]},
        }
        return block, spec, rep_vals

    elif error_type == "TYPE_C_CROSS_TABLE":
        m_prop = float(anchor["proposed_value"])
        m_base = float(anchor["baseline_value"])
        gap = abs(m_prop - m_base)
        shift = max(0.8 * gap, 0.12 * abs(m_prop), 5 * (10 ** (-dec)))
        if anchor["direction"] == "higher_is_better":
            bad_m_prop = round(m_prop + shift, dec)
            if anchor.get("metric_unit") == "%" and bad_m_prop > 99.5:
                bad_m_prop = round(m_prop - max(0.65 * gap, 2.5), dec)
        else:
            bad_m_prop = round(max(0.01, m_prop - shift), dec)
            if bad_m_prop >= m_prop - 2 * (10 ** (-dec)):
                bad_m_prop = round(m_prop + shift, dec)
        assert abs(bad_m_prop - m_prop) >= 3 * (10 ** (-dec))
        st_bad = _p3b.compute_clean_5seed_stats(pid, bad_m_prop, m_base, anchor["direction"], dec, idx)
        bad_p_mean_s = fmt(st_bad["mean_prop"], dec)
        b_mean_s = fmt(st_bad["mean_base"], dec)
        ref_clause = f"consistent with the primary Table {src_t} point estimates ({bad_p_mean_s} for {pm} vs. {b_mean_s} for {anchor['baseline_method']})"
        block = render(anchor, st_bad, overrides={"table_ref_clause": ref_clause})
        rep_vals = {
            "p_mean_s": bad_p_mean_s,
            "p_sd_s": fmt(st_bad["sd_prop"], max(dec, 2)),
            "p_ci_s": f"[{fmt(st_bad['ci_prop'][0], dec)}, {fmt(st_bad['ci_prop'][1], dec)}]",
            "b_mean_s": b_mean_s,
            "b_sd_s": fmt(st_bad["sd_base"], max(dec, 2)),
            "b_ci_s": f"[{fmt(st_bad['ci_base'][0], dec)}, {fmt(st_bad['ci_base'][1], dec)}]",
            "diff_s": ("+" if anchor["direction"] == "higher_is_better" else "-") + fmt(st_bad["mean_diff"], dec),
            "sd_diff_s": fmt(st_bad["sd_diff"], max(dec, 2)),
            "t_s": f"{st_bad['t_stat']:.2f}",
            "p_s": f"{st_bad['p_val']:.4f}",
            "dz_s": f"{st_bad['cohen_dz']:.2f}",
            "p_seeds_s": ", ".join(fmt(x, dec) for x in st_bad["raw_prop"]),
            "b_seeds_s": ", ".join(fmt(x, dec) for x in st_bad["raw_base"]),
            "st_actual": st_bad,
        }
        spec = {
            "error_type": error_type,
            "target_table": f"Table S1 vs Table {src_t}",
            "verified_values": {"table_mean_prop": m_prop},
            "corrupted_values": {"table_s1_mean_prop": st_bad["mean_prop"]},
        }
        return block, spec, rep_vals
    else:
        raise ValueError(error_type)


def render_neutral_audit_note(anchor: Dict[str, Any], st_actual: Dict[str, Any], rep_vals: Dict[str, Any]) -> str:
    """Strictly neutral, purely numerical independent recalculation summary (ZERO normative wording or scoring guidance)."""
    dec = int(anchor["decimals"])
    fmt = _p3b.fmt
    pm = anchor["proposed_method"]
    bm = anchor["baseline_method"]
    src_t = anchor["source_table_num"]
    gain_sign = "+" if anchor["direction"] == "higher_is_better" else "-"

    rec_p_mean = fmt(st_actual["mean_prop"], dec)
    rec_p_sd = fmt(st_actual["sd_prop"], max(dec, 2))
    rec_p_ci = f"[{fmt(st_actual['ci_prop'][0], dec)}, {fmt(st_actual['ci_prop'][1], dec)}]"
    rec_b_mean = fmt(st_actual["mean_base"], dec)
    rec_b_sd = fmt(st_actual["sd_base"], max(dec, 2))
    rec_b_ci = f"[{fmt(st_actual['ci_base'][0], dec)}, {fmt(st_actual['ci_base'][1], dec)}]"
    rec_diff = f"{gain_sign}{fmt(st_actual['mean_diff'], dec)}"
    rec_sd_diff = fmt(st_actual["sd_diff"], max(dec, 2))
    rec_t = f"{st_actual['t_stat']:.2f}"
    rec_p = f"{st_actual['p_val']:.4f}"
    rec_dz = f"{st_actual['cohen_dz']:.2f}"

    orig_p = anchor["proposed_value_str"]
    orig_b = anchor["baseline_value_str"]

    # Purely numerical comparisons (exact same structure whether 0 difference or non-zero)
    delta_tab_p = float(rep_vals["p_mean_s"]) - float(anchor["proposed_value"])
    delta_tab_b = float(rep_vals["b_mean_s"]) - float(anchor["baseline_value"])

    rep_t_num = float(rep_vals["t_s"])
    exact_p_for_rep_t = float(2.0 * stats.t.sf(abs(rep_t_num), df=4))

    note = f"""=== INDEPENDENT NUMERICAL RECALCULATION OF TABLE S1 ===
An automated script recomputed the summary statistics directly from the five per-seed values in Table S1 and read the corresponding values from Table {src_t}:

1. Proposed method ({pm}) per-seed outcomes: [{rep_vals['p_seeds_s']}]
   - Recomputed from 5 seeds: mean = {rec_p_mean}, unbiased SD (ddof=1) = {rec_p_sd}, 95% Student-t CI (df=4, t_0.975=2.776) = {rec_p_ci}
   - Reported in Table S1:    mean = {rep_vals['p_mean_s']}, SD = {rep_vals['p_sd_s']}, 95% CI = {rep_vals['p_ci_s']}
   - Reported in Table {src_t}:    value = {orig_p} (numerical difference Table S1 minus Table {src_t} = {delta_tab_p:+.{dec}f})

2. Baseline method ({bm}) per-seed outcomes: [{rep_vals['b_seeds_s']}]
   - Recomputed from 5 seeds: mean = {rec_b_mean}, unbiased SD (ddof=1) = {rec_b_sd}, 95% Student-t CI (df=4, t_0.975=2.776) = {rec_b_ci}
   - Reported in Table S1:    mean = {rep_vals['b_mean_s']}, SD = {rep_vals['b_sd_s']}, 95% CI = {rep_vals['b_ci_s']}
   - Reported in Table {src_t}:    value = {orig_b} (numerical difference Table S1 minus Table {src_t} = {delta_tab_b:+.{dec}f})

3. Paired differences across the 5 seeds (df = 4):
   - Recomputed from 5 pairs: mean diff = {rec_diff}, SD of diffs = {rec_sd_diff}, paired t(4) = {rec_t}, two-sided p = {rec_p}, Cohen's d_z = {rec_dz}
   - Reported in Table S1:    paired diff = {rep_vals['diff_s']} +/- {rep_vals['sd_diff_s']}, t(4) = {rep_vals['t_s']}, p = {rep_vals['p_s']}, Cohen's d_z = {rep_vals['dz_s']}
   - Exact two-sided Student-t p-value evaluated at the reported t(4) = {rep_vals['t_s']}: p = {exact_p_for_rep_t:.4f}"""
    return note


def main() -> None:
    corpus = {
        p["paper_id"]: p
        for p in [json.loads(l) for l in CORPUS_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    }
    # Assert ZERO overlap with Phase 2 / 3a / 3b
    p3_used = {json.loads(l)["paper_id"] for l in (RESULTS_DIR / "phase3_interventions.jsonl").read_text().splitlines() if l.strip()}
    for pid, _ in HELDOUT_H1:
        assert pid not in p3_used, f"Overlap detected: {pid}"

    print(f"Extracting verbatim-verified anchors for {len(HELDOUT_H1)} brand-new held-out papers (H1)...", flush=True)
    anchors: Dict[str, Dict[str, Any]] = {}
    total_cost = 0.0

    def _ext(item):
        pid, etype = item
        txt = (DATA_DIR / "texts" / f"{pid}.txt").read_text(encoding="utf-8")
        anc, c = extract_anchor(pid, corpus[pid]["title"], txt)
        return pid, etype, anc, c

    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(_ext, it) for it in HELDOUT_H1]
        for fut in as_completed(futs):
            pid, etype, anc, c = fut.result()
            anchors[pid] = anc
            total_cost += c
            print(
                f"  [ANCHOR OK] {pid:18s} ({etype:20s}) | T{anc['source_table_num']} {anc['proposed_method']}={anc['proposed_value_str']} vs {anc['baseline_method']}={anc['baseline_value_str']} ({anc['metric_name']}) | ${c:.3f}",
                flush=True,
            )

    records = []
    for idx, (pid, etype) in enumerate(HELDOUT_H1):
        anc = anchors[pid]
        dec = int(anc["decimals"])
        orig_txt = (DATA_DIR / "texts" / f"{pid}.txt").read_text(encoding="utf-8")
        st_ver = _p3b.compute_clean_5seed_stats(pid, float(anc["proposed_value"]), float(anc["baseline_value"]), anc["direction"], dec, idx)

        ver_block = _p3b.render_plain_pdf_e3_block(anc, st_ver)
        corr_block, spec, rep_corr = build_corrupted_h1(pid, anc, st_ver, etype, idx)

        # Build verified reported dict for audit note
        fmt = _p3b.fmt
        rep_ver = {
            "p_mean_s": fmt(st_ver["mean_prop"], dec),
            "p_sd_s": fmt(st_ver["sd_prop"], max(dec, 2)),
            "p_ci_s": f"[{fmt(st_ver['ci_prop'][0], dec)}, {fmt(st_ver['ci_prop'][1], dec)}]",
            "b_mean_s": fmt(st_ver["mean_base"], dec),
            "b_sd_s": fmt(st_ver["sd_base"], max(dec, 2)),
            "b_ci_s": f"[{fmt(st_ver['ci_base'][0], dec)}, {fmt(st_ver['ci_base'][1], dec)}]",
            "diff_s": ("+" if anc["direction"] == "higher_is_better" else "-") + fmt(st_ver["mean_diff"], dec),
            "sd_diff_s": fmt(st_ver["sd_diff"], max(dec, 2)),
            "t_s": f"{st_ver['t_stat']:.2f}",
            "p_s": f"{st_ver['p_val']:.4f}",
            "dz_s": f"{st_ver['cohen_dz']:.2f}",
            "p_seeds_s": ", ".join(fmt(x, dec) for x in st_ver["raw_prop"]),
            "b_seeds_s": ", ".join(fmt(x, dec) for x in st_ver["raw_base"]),
        }

        audit_ver = render_neutral_audit_note(anc, st_ver, rep_ver)
        st_corr_actual = rep_corr.get("st_actual", st_ver)
        audit_corr = render_neutral_audit_note(anc, st_corr_actual, rep_corr)

        ver_full = _p3b.insert_before_closing(orig_txt, ver_block)
        corr_full = _p3b.insert_before_closing(orig_txt, corr_block)

        w_ver, w_corr = len(ver_block.split()), len(corr_block.split())
        assert abs(w_ver - w_corr) <= 2, f"Word drift on {pid}: {w_ver} vs {w_corr}"

        (OUT_DIR / f"{pid}__VER.txt").write_text(ver_full, encoding="utf-8")
        (OUT_DIR / f"{pid}__CORR.txt").write_text(corr_full, encoding="utf-8")
        (OUT_DIR / f"{pid}__VER_AUDIT.txt").write_text(audit_ver, encoding="utf-8")
        (OUT_DIR / f"{pid}__CORR_AUDIT.txt").write_text(audit_corr, encoding="utf-8")

        records.append({
            "paper_id": pid,
            "cohort": corpus[pid]["cohort"],
            "error_type": etype,
            "anchor": anc,
            "stats_verified": {k: (round(v, 6) if isinstance(v, float) else v) for k, v in st_ver.items()},
            "corruption_spec": spec,
            "ver_words": w_ver,
            "corr_words": w_corr,
        })
        print(f"  [BUILT] {pid:18s} | {etype:20s} | words V={w_ver} C={w_corr} | t(4)={st_ver['t_stat']:.2f} p={st_ver['p_val']:.4f}", flush=True)

    manifest = {
        "experiment": "Phase 3d: Held-Out 2x2 Mechanism Benchmark (Consistency x Objective Recalculation Note)",
        "n_papers": len(records),
        "anchor_extract_cost_usd": round(total_cost, 4),
        "papers": records,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nALL 12/12 HELD-OUT H1 2x2 MANUSCRIPTS & NEUTRAL AUDIT NOTES BUILT -> {MANIFEST_PATH} (${total_cost:.3f})", flush=True)


if __name__ == "__main__":
    main()
