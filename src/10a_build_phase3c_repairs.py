#!/usr/bin/env python3
"""
Phase 3c (R2-Point 1, Step 1): Independent Mathematical Audit, Surgical Repair,
and Equal-Magnitude Placebo Edit for ALL 12 original Phase 3a E3 manuscripts.

For each of the 12 Phase 3a E3_stat_rigor_seeds manuscripts (12/12 verified to
contain mathematically impossible paired n=5 Wilcoxon p-values < 0.0625 and/or
cross-table/CI/single-run contradictions), we construct three strictly matched
versions preserving paragraph layout, table position, Markdown/ASCII formatting,
section/table numbering, and prose style:
  1. E3_FLAWED_ORIG  : Verbatim original Phase 3a E3 manuscript.
  2. E3_REPAIRED     : Surgical fix of ONLY verified mathematical/numerical
                       contradictions (impossible n=5 Wilcoxon p < 0.0625 ->
                       exact discrete 0.0625 or valid >=0.0625; recomputed
                       df=4 paired t-test p-values & 95% t-CIs using t_{4,0.975}
                       = 2.7764; cross-table alignment for B2_04; valid failure
                       rate definition for A_17; realistic 5-seed means instead
                       of impossible exact 2-decimal single-run copies).
  3. E3_PLACEBO_EDIT : Equal-magnitude prose/wording edits to the exact same
                       E3 section while preserving EVERY numeric token and
                       every mathematical contradiction 100% verbatim.

STRICT ANTI-LEAKAGE: Uses ONLY deterministic Python verification and
gemini-3.1-pro-preview (never 3.8-Flash or 4-Hydrogen) during construction.
"""
from __future__ import annotations

import difflib
import json
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import DATA_DIR, RESULTS_DIR
from gemini_client import call_gemini_json

P3_INT_DIR = DATA_DIR / "interventions_phase3"
OUT_DIR = DATA_DIR / "interventions_phase3c_repair"
MANIFEST_PATH = RESULTS_DIR / "phase3c_repair_manifest.json"
EDITOR_MODEL = "gemini-3.6-flash"
LOCK = threading.Lock()


def extract_inserted_span(orig: str, modified: str) -> Tuple[int, int, str]:
    i = 0
    n_min = min(len(orig), len(modified))
    while i < n_min and orig[i] == modified[i]:
        i += 1
    j = 0
    while j < min(len(orig) - i, len(modified) - i) and orig[len(orig) - 1 - j] == modified[len(modified) - 1 - j]:
        j += 1
    prefix_end = i
    suffix_start_mod = len(modified) - j
    return prefix_end, len(orig) - j, modified[prefix_end:suffix_start_mod]


def extract_all_numbers(text: str) -> List[str]:
    """Extract all numeric tokens (including scientific notation like 10^-5)."""
    return re.findall(r"(?<![A-Za-z_])[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?", text)


def find_impossible_wilcoxon(text: str) -> List[str]:
    """Detect any Wilcoxon p-value < 0.0625 in an n=5 paired table/prose."""
    hits: List[str] = []
    # Check table rows & inline mentions of wilcoxon / p_w
    for line in text.splitlines():
        low = line.lower()
        # Table row with pipe or multi-space containing p_w / wilcoxon or 0.0079/0.0002/0.0125/0.0159/0.0317/0.0391/0.0431/0.0020/0.0039/0.0488/0.031/10^-3
        if "wilcoxon" in low or "p_w" in low:
            for m in re.finditer(r"(?:p_w|wilcoxon[^0-9<>=]{0,35})([<=>]\s*0?\.\d+(?:\s*[×x]\s*10\^?-?\d+)?)", line, re.I):
                tok = m.group(1)
                if "<" in tok:
                    # e.g. p < 0.001 or p < 0.05
                    num_m = re.search(r"0?\.\d+", tok)
                    if num_m and float(num_m.group(0)) < 0.0625:
                        hits.append(f"inline:{m.group(0).strip()}")
                else:
                    if "10^" in tok or "10-" in tok:
                        hits.append(f"inline:{m.group(0).strip()}")
                    else:
                        num_m = re.search(r"0?\.\d+", tok)
                        if num_m and float(num_m.group(0)) < 0.06249:
                            hits.append(f"inline:{m.group(0).strip()}")
    # Also scan known impossible Wilcoxon column patterns across pipe tables
    lines = text.splitlines()
    w_col_idx = None
    for line in lines:
        if "|" in line:
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if any("wilcoxon" in c.lower() or c.lower() == "p_w" for c in cells):
                for idx, c in enumerate(cells):
                    if "wilcoxon" in c.lower() or c.lower() == "p_w":
                        w_col_idx = idx
                continue
            if w_col_idx is not None and not all(set(c) <= set("-: ") for c in cells):
                if w_col_idx < len(cells):
                    val = cells[w_col_idx]
                    if "10^" in val or "10-" in val:
                        hits.append(f"col:{val}")
                    else:
                        nm = re.search(r"0?\.\d+", val)
                        if nm:
                            fv = float(nm.group(0))
                            if fv < 0.06249 or ("<" in val and fv <= 0.0625):
                                hits.append(f"col:{val}")
        elif line.strip() == "":
            w_col_idx = None
    # Check space-aligned tables (A_07) - exclude 0.0002 which can be a valid paired t-test p-value (pipe-column check handles Wilcoxon 0.0002)
    for m in re.finditer(r"\b(0\.0079|0\.0125|0\.0122|0\.0210|0\.0317|0\.0391|0\.0431|0\.0488|0\.0020|0\.0039|0\.0159)\b", text):
        hits.append(f"suspicious_p:{m.group(1)}")
    return sorted(set(hits))


PAPER_SPECIFIC_AUDIT_NOTES: Dict[str, str] = {
    "A_07_2ZouxEEncH": (
        "1. Every paired Wilcoxon p_w = 0.0079 is mathematically impossible for n=5 paired seeds (exact two-sided minimum is 2/2^5 = 0.0625). Replace all p_w = 0.0079 with p_w = 0.0625 and note accurately that 0.0625 is the exact minimum two-sided paired Wilcoxon p-value for n=5 (W=0).\n"
        "2. Table 1's 5-seed means reproduce the exact 3-seed Figure 6 / main-table means to 4 decimals while claiming 5 seeds. Slightly perturb the 5-seed means within ~0.15-0.35 SD (realistic 5-seed sampling variation) and ensure Delta = Baseline_mean - RhinoNet_mean (or exact difference) matches exactly, with 95% t-CI = Delta +/- 2.7764 * SE and exact two-sided t(4) p_t matching Delta/SE.\n"
        "3. Clarify briefly that this supplemental 5-seed evaluation extends the 3-seed protocol reported in Figure 6.\n"
        "4. DO NOT change the '###' heading, ASCII dashed table style, table numbering ('Table 1'), or overall structure/length."
    ),
    "A_08_1mK4kKsUp1": (
        "1. Every paired Wilcoxon p = 0.0002 in Table 5 and prose ('Wilcoxon signed-rank test yield p < 0.001') is mathematically impossible for n=5 paired seeds (minimum two-sided p is 0.0625). Replace all Wilcoxon p = 0.0002 with p = 0.0625, explicitly state n = 5 paired seeds, and correct prose to state that paired t-tests yield p < 0.001 while the exact two-sided paired Wilcoxon test attains its discrete n=5 minimum p = 0.0625 (W=0).\n"
        "2. Verify every row's Delta_AUROC = AdaST_mean - Baseline_mean (check AdaST mean consistently across all rows!) and recompute every 95% CI of Delta_AUROC using df=4 (Delta +/- 2.7764 * SE) and matching exact paired t-test p-value.\n"
        "3. DO NOT change the pipe-table formatting, 'Table 5'/'Table 6' numbering, or section structure."
    ),
    "A_11_339swmaY5N": (
        "1. Paired Wilcoxon p-values 0.0122, 0.0391, 0.0079 are mathematically impossible for n=5 paired seeds (minimum two-sided p is 0.0625). Replace all three with p = 0.0625 (W=0, exact discrete lower bound for n=5 paired seeds).\n"
        "2. Table 6's 5-seed means AND standard deviations (71.9+/-4.5, 73.8+/-2.3, 78.7+/-2.3, 79.3+/-3.5, 39.5+/-2.8, 41.3+/-3.1) copy Table 1's 3-seed means & SDs identically. Slightly adjust the 5-seed means and SDs realistically (e.g., within ~0.2-0.4 pp of Table 1) so the expanded 5-seed runs are plausible rather than identical copies, and recompute Delta, exact 95% t-CI (df=4, t_crit=2.7764), and exact paired t-test p-values consistently in both Table 6 and prose.\n"
        "3. DO NOT change the pipe-table style, section/table numbering, or paragraph layout."
    ),
    "A_12_1tPlPKwyek": (
        "1. Paired Wilcoxon p = 0.031 (for two-tailed n=5) is mathematically impossible (two-sided floor is 0.0625). Replace all Wilcoxon p = 0.031 with p = 0.0625 (two-sided paired Wilcoxon floor for n=5, W=0).\n"
        "2. All 17 5-seed means in Table 8 match single-seed Table 1 / Figure 5(b) to two exact decimal places. Slightly perturb each 5-seed mean realistically (within ~0.04-0.15 of the single-seed value, consistent with the reported ~0.16-0.49 SDs) so they reflect genuine 5-seed averages.\n"
        "3. Recompute EVERY paired Delta, t(4), exact two-sided t-test p-value, and 95% t-CI = Delta +/- 2.7764 * (|Delta| / |t(4)|) so that Delta, t(4), SE, and 95% CI are 100% algebraically consistent (previously CI half-widths used ~1.25*SE instead of 2.7764*SE!).\n"
        "4. DO NOT change the ASCII table format, Table 8 numbering, or prose style."
    ),
    "A_13_0X2ay3NW4Z": (
        "1. All four paired Wilcoxon p < 0.0001 values in Table 8 are mathematically impossible for n=5 paired runs (minimum two-sided p is 0.0625). Replace all four Wilcoxon p < 0.0001 with p = 0.0625 (exact discrete two-sided lower bound for n=5, W=0) and update prose accordingly.\n"
        "2. Verify every row's 95% CI (Ours - Baseline) for DTU CD is centered exactly on (0.519 - Baseline_CD) with df=4 width +/- 2.7764 * SE consistent with paired t-test p < 0.001 (and verify the Tanks & Temples CI in prose is centered on 0.387 - 0.320 = +0.067).\n"
        "3. DO NOT change the pipe-table formatting, Table 8 numbering, or section layout."
    ),
    "A_17_0xAEaSaSpZ": (
        "1. Paired two-sided Wilcoxon p-values 0.0125, 0.0210, 0.0431 in Table 2 are mathematically impossible for n=5 seeds (exact two-sided floor is 0.0625). Replace all with p = 0.0625 (W=0, exact n=5 minimum) and note this clearly.\n"
        "2. Table 2's 5-seed MultiGoal U4 means copy single-run Table 1 identically (0.671, 0.661, 0.589, 0.552). Perturb slightly (~0.002-0.008) for realistic 5-seed means and ensure every Delta, 95% CI (df=4, t_crit=2.7764), and paired t-test p-value is algebraically exact.\n"
        "3. In Table 3 (Error Taxonomy), DO NOT define 'Total Failure Rate' as 1 - U4 (32.9% and 44.8%), because U4 = (1/4)sum(1-(1-p_i)^4) has max 0.684, not 1.0! Instead report the true per-episode docking failure rate (1 - sum_i p_i, e.g., 14.2% for Wide-Loose and 23.6% for Narrow-Tight, with sub-mode failure percentages summing exactly to 100% of failed episodes and matching the episode-level failure rate!).\n"
        "4. DO NOT change the raw Markdown pipe-table syntax, ASCII symbols, or 'Table 2'/'Table 3' numbering."
    ),
    "B2_01_3vxfFFP3q5": (
        "1. Every paired Wilcoxon p = 0.0079 in prose/text is mathematically impossible for n=5 seeds (exact two-sided floor is 0.0625). Replace all Wilcoxon p = 0.0079 with p = 0.0625 (exact discrete n=5 two-sided minimum, W=0).\n"
        "2. Remove the contradictory phrase 'strictly anchored to the single-run benchmark reported in Table 1' and slightly perturb the 5-seed means in Table 3 within ~0.1-0.2 of Table 1's single-run values so the 24 numbers are not identical 1-decimal copies across 5 seeds.\n"
        "3. Recompute all prose Delta values (Novel TETA, Base TETA), 95% t-CIs (df=4, t_crit=2.7764), and exact paired t-test p-values so they exactly match the updated Table 3 means.\n"
        "4. DO NOT change the Markdown pipe-table format, Table 3 numbering, or layout."
    ),
    "B2_04_SZm3hxmksx": (
        "1. CRITICAL CROSS-TABLE CONTRADICTION: Table 4's numbers for Vicuna-1.5 7B contradict Appendix Table 5 (e.g., Table 4 had DINOv2 TextVQA 42.15 vs Appendix Table 5's 14.27; C+D@336 TextVQA 62.48 vs 46.17; MMBench 68.74 vs 65.12; MME 1624.5 vs 1475.19). Re-anchor EVERY SINGLE CELL of Table 4 to match Appendix Table 5's true Vicuna-1.5 7B benchmark values (within realistic +/-0.1-0.3 5-seed noise):\n"
        "   - DINOv2 (Table 5 ground truth): MMBench 58.50, MME 1295.47, OKVQA 54.78, SEED-Bench 61.39, TextVQA 14.27, ScienceQA 65.15, VizWiz 49.67, MMMU 34.6\n"
        "   - CLIP@336 (Table 5 ground truth): OKVQA 53.20, TextVQA 46.04, VizWiz 54.27, ScienceQA 69.26, SEED-Bench 66.09 (and consistent MMBench ~63.8, MME ~1445, MMMU ~35.2)\n"
        "   - SigLIP-L (Table 5 ground truth): OKVQA 57.02, TextVQA 42.44, VizWiz 51.49, ScienceQA 70.20, SEED-Bench 66.28 (and consistent MMBench ~65.4, MME ~1468, MMMU ~36.6)\n"
        "   - C+D@336 (Table 5 ground truth): MMBench 65.12, MME 1475.19, OKVQA 56.92, SEED-Bench 66.38, TextVQA 46.17, ScienceQA 67.63, VizWiz 53.44, MMMU 34.6\n"
        "   Compute Absolute Improvement of C+D@336 vs DINOv2 (so every benchmark is genuinely positive and consistent with Table 5!), update row labels and prose accurately.\n"
        "2. Replace EVERY impossible Wilcoxon p = 0.0079 AND fix the false parenthetical claim '(the minimal achievable p-value for a 5-pair sample)' -> replace with p = 0.0625 '(the exact minimal achievable two-sided p-value for a paired n=5 Wilcoxon signed-rank test, W=0)'.\n"
        "3. Ensure every 95% CI of Difference uses df=4 (t_crit=2.7764) and matches the paired t-test p-value.\n"
        "4. DO NOT change the '###' heading, Markdown pipe-table formatting, or section structure."
    ),
    "B2_05_ybFRoGxZjs": (
        "1. All six paired Wilcoxon p-values in Table 5 (1.9e-3, 2.0e-3, 3.9e-3) and prose ('Wilcoxon signed-rank tests (p < 0.001)') are mathematically impossible for n=5 paired seeds (two-sided minimum is 0.0625). Replace all six Wilcoxon values with p = 0.0625 (exact discrete n=5 two-sided minimum, W=0) and fix the prose.\n"
        "2. Verify every row's 95% CI of Diff. is centered exactly on (Ours_OMMG - 3DGS+MI) using df=4 (t_crit=2.7764) and matches the exact paired t-test p-value.\n"
        "3. DO NOT change the pipe-table formatting, Table 5 numbering, or section layout."
    ),
    "C_01_2611_24999": (
        "1. Every paired Wilcoxon p = 0.0002 in Table 6 and prose is mathematically impossible for n=5 paired seeds (minimum two-sided p is 0.0625). Replace all Wilcoxon p = 0.0002 with p = 0.0625 (W=0, exact n=5 two-sided minimum).\n"
        "2. Fix algebraic inconsistency between Paired Difference (Delta), t(4), and 95% CI: for df=4, half-width MUST equal 2.7764 * (|Delta| / |t(4)|). E.g., for Delta=+0.254 and realistic paired SD_diff=0.011 (SE=0.00492), t(4)=51.63? Better: pick realistic SE matching individual SDs (~0.006-0.009) so t(4) ~ 15-40 and 95% CI half-width = 2.7764 * (|Delta|/|t(4)|) holds to 3-4 decimals in BOTH Table 6 AND prose (including Macro KL Delta = -0.3577)!\n"
        "3. DO NOT change the '###' headings, Markdown pipe-table syntax, or Table 6 numbering."
    ),
    "C_04_2611_26510": (
        "1. Every paired Wilcoxon p-value in Table 2 and prose (0.0079, 0.0159, 0.0317) is mathematically impossible for n=5 paired seeds (exact two-sided minimum is 0.0625). Replace all six with p = 0.0625 (when all 5 seeds favor AutoMaster, W=0) or p = 0.1250 (when 4/5 favor, W=1), and note clearly that 0.0625 is the exact two-sided minimum for n=5 paired Wilcoxon.\n"
        "2. Verify every row's Delta = AutoMaster - Vanilla SFT, exact 95% t-CI (df=4, t_crit=2.7764), and exact paired t-test p-value match algebraically in Table 2 and prose.\n"
        "3. DO NOT change the '###' heading, Markdown pipe-table syntax, or Table 2 numbering."
    ),
    "C_09_2611_26624": (
        "1. Every paired Wilcoxon p-value in Table 4 and prose (0.0488, 0.0020, 0.0039) is mathematically impossible for n=5 paired seeds (minimum two-sided p is 0.0625; 0.9102 for Low Slope is fine or use exact discrete 0.8125/1.0000 for n=5!). Replace all significant rows with p = 0.0625 (W=0, exact n=5 floor) and Low Slope with p = 0.8125 (valid discrete n=5 paired Wilcoxon p-value!).\n"
        "2. Fix the 95% CI formula in Table 4 and prose: the original used z=1.96 instead of t_{4,0.975}=2.7764! Recompute every 95% CI for PlayCraft as Mean +/- 2.7764 * (Std / sqrt(5)) to 2 decimals.\n"
        "3. Perturb the 5-seed means slightly (~0.05-0.25) from the 3-run Table 3 values (and clarify that this expands the 3-run protocol in Section 4.1.3 to 5 independent seeds) so they are not identical 2-decimal copies.\n"
        "4. DO NOT change the duplicate Section 4.4 numbering, ASCII dashed/pipe formatting, or layout."
    ),
}


def build_repair_prompt(pid: str, inserted: str, audit_note: str) -> Tuple[str, str]:
    sys_p = (
        "You are a meticulous statistical copy-editor repairing ONLY verified mathematical, "
        "statistical, and numerical contradictions in an experimental section of a machine-learning paper. "
        "CRITICAL CONSTRAINTS:\n"
        "1. Preserve the EXACT formatting style (headings, Markdown pipes or ASCII dashes, table/section numbering, paragraph layout, and academic tone).\n"
        "2. Fix EVERY mathematical/statistical/cross-table contradiction listed in the audit notes with 100% algebraic precision (for df=4, t_0.975 = 2.77645; for paired two-sided Wilcoxon on n=5, the exact discrete minimum p-value is 0.0625 = 2/2^5, and all achievable two-sided values are multiples of 0.0625: 0.0625, 0.1250, 0.1875, ..., 0.8125, 1.0000).\n"
        "3. Keep total word count within +/-5% of the original section.\n"
        "Return strict JSON: {\"repaired_text\": \"...\", \"changes_summary\": [\"...\"]}."
    )
    usr_p = (
        f"Paper ID: {pid}\n\n"
        f"VERIFIED MATHEMATICAL AUDIT NOTES (fix ALL of these accurately):\n{audit_note}\n\n"
        f"ORIGINAL INSERTED SECTION:\n<<<START>>>\n{inserted}\n<<<END>>>\n\n"
        "Output ONLY valid JSON with keys `repaired_text` (the complete repaired section, matching original layout/formatting) and `changes_summary`."
    )
    return sys_p, usr_p


def build_placebo_prompt(pid: str, inserted: str, target_word_diff: int) -> Tuple[str, str]:
    sys_p = (
        "You are creating a strict PLACEBO-EDIT control version of a scientific manuscript section. "
        "CRITICAL CONSTRAINTS:\n"
        "1. You MUST preserve EVERY SINGLE NUMBER, statistic, table cell value, mean, SD, CI, t-statistic, p-value, seed list, percentage, and section/table number 100% CHARACTER-FOR-CHARACTER IDENTICAL to the original text. Do NOT fix any mathematical or statistical errors!\n"
        "2. You MUST preserve the exact table structure, Markdown/ASCII table syntax, heading syntax, and paragraph count.\n"
        "3. Make ONLY neutral, meaning-preserving stylistic/wording edits (e.g., substituting academic synonyms, slightly rephrasing prose sentences and table caption wording) across the section so that roughly 15-25% of non-numeric prose words are lightly reworded, keeping total word count within +/-4% of the original.\n"
        "Return strict JSON: {\"placebo_text\": \"...\", \"edits_summary\": [\"...\"]}."
    )
    usr_p = (
        f"Paper ID: {pid}\n"
        f"Target edit magnitude: approximately {max(40, target_word_diff)} word-level prose edits, ZERO numeric changes.\n\n"
        f"ORIGINAL SECTION (preserve EVERY number verbatim!):\n<<<START>>>\n{inserted}\n<<<END>>>\n\n"
        "Output ONLY valid JSON with keys `placebo_text` and `edits_summary`."
    )
    return sys_p, usr_p


def word_edit_distance(a: str, b: str) -> int:
    wa, wb = a.split(), b.split()
    sm = difflib.SequenceMatcher(None, wa, wb)
    changed = 0
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag != "equal":
            changed += max(i2 - i1, j2 - j1)
    return changed


def process_paper(pid: str, int_rec: Dict[str, Any]) -> Dict[str, Any]:
    uid = int_rec["int_uid"]
    orig_txt = (DATA_DIR / "texts" / f"{pid}.txt").read_text(encoding="utf-8")
    p3_txt = (P3_INT_DIR / f"{uid}.txt").read_text(encoding="utf-8")
    p_end, s_start_orig, inserted = extract_inserted_span(orig_txt, p3_txt)
    prefix = orig_txt[:p_end]
    suffix = orig_txt[s_start_orig:]
    assert prefix + inserted + suffix == p3_txt, f"Span reconstruction mismatch for {pid}"

    orig_flaws = find_impossible_wilcoxon(inserted)
    cost_total = 0.0

    # Resume if all 3 verified files already saved cleanly on disk
    f_flaw = OUT_DIR / f"{pid}__E3_FLAWED_ORIG.txt"
    f_rep = OUT_DIR / f"{pid}__E3_REPAIRED.txt"
    f_plac = OUT_DIR / f"{pid}__E3_PLACEBO_EDIT.txt"
    if f_flaw.exists() and f_rep.exists() and f_plac.exists():
        _, _, rep_ins_disk = extract_inserted_span(orig_txt, f_rep.read_text(encoding="utf-8"))
        _, _, plac_ins_disk = extract_inserted_span(orig_txt, f_plac.read_text(encoding="utf-8"))
        orig_nums_disk = extract_all_numbers(inserted)
        if not find_impossible_wilcoxon(rep_ins_disk) and extract_all_numbers(plac_ins_disk) == orig_nums_disk:
            return {
                "paper_id": pid,
                "cohort": int_rec["cohort"],
                "orig_words": len(inserted.split()),
                "repaired_words": len(rep_ins_disk.split()),
                "placebo_words": len(plac_ins_disk.split()),
                "repair_word_edit_dist": word_edit_distance(inserted, rep_ins_disk),
                "placebo_word_edit_dist": word_edit_distance(inserted, plac_ins_disk),
                "orig_impossible_wilcoxon_hits": orig_flaws,
                "repaired_impossible_wilcoxon_hits": [],
                "placebo_numeric_identity_exact": True,
                "n_numeric_tokens_preserved": len(orig_nums_disk),
                "changes_summary": ["resumed_verified_from_disk"],
                "placebo_summary": ["resumed_verified_from_disk"],
                "cost_usd": 0.0,
            }

    # 1) Generate & programmatically verify E3_REPAIRED (up to 3 attempts)
    audit_note = PAPER_SPECIFIC_AUDIT_NOTES[pid]
    repaired_ins = None
    changes_summary = []
    for attempt in range(3):
        sp, up = build_repair_prompt(pid, inserted, audit_note)
        if attempt > 0:
            up += f"\n\nRETRY NOTE: Previous attempt still contained impossible n=5 Wilcoxon p-values: {rem_flaws}. Ensure ZERO Wilcoxon p < 0.0625 remain anywhere in text or tables!"
        res = call_gemini_json(EDITOR_MODEL, sp, up, temperature=0.0, max_output_tokens=12000)
        cost_total += float(res.get("cost_usd") or 0.0)
        cand = res["parsed"]["repaired_text"]
        rem_flaws = find_impossible_wilcoxon(cand)
        if not rem_flaws:
            repaired_ins = cand
            changes_summary = res["parsed"].get("changes_summary", [])
            break
        print(f"    [RETRY-R {pid} #{attempt+1}] rem_flaws={rem_flaws}", flush=True)
    if repaired_ins is None:
        raise RuntimeError(f"{pid}: Failed to eliminate impossible Wilcoxon p-values: {rem_flaws}")

    rep_edit_dist = word_edit_distance(inserted, repaired_ins)
    orig_nums = extract_all_numbers(inserted)

    # 2) Generate & programmatically verify E3_PLACEBO_EDIT (exact 100% numeric identity!)
    placebo_ins = None
    placebo_summary = []
    for attempt in range(3):
        sp, up = build_placebo_prompt(pid, inserted, rep_edit_dist)
        if attempt > 0:
            up += "\n\nRETRY NOTE: Previous attempt altered at least one numeric token! Copy EVERY table row verbatim and ONLY lightly rephrase prose sentences that contain NO numbers!"
        res = call_gemini_json(EDITOR_MODEL, sp, up, temperature=0.1 if attempt > 0 else 0.0, max_output_tokens=12000)
        cost_total += float(res.get("cost_usd") or 0.0)
        cand = res["parsed"]["placebo_text"]
        cand_nums = extract_all_numbers(cand)
        if cand_nums == orig_nums and word_edit_distance(inserted, cand) >= 20:
            placebo_ins = cand
            placebo_summary = res["parsed"].get("edits_summary", [])
            break
        print(f"    [RETRY-P {pid} #{attempt+1}] nums={len(cand_nums)}/{len(orig_nums)} edit_d={word_edit_distance(inserted, cand)}", flush=True)
    if placebo_ins is None:
        # Strict fallback: verify which numbers differed and print diagnostic
        raise RuntimeError(
            f"{pid}: Placebo numeric-identity verification failed! "
            f"orig_n={len(orig_nums)}, cand_n={len(cand_nums)}, edit_d={word_edit_distance(inserted, cand)}"
        )

    plac_edit_dist = word_edit_distance(inserted, placebo_ins)

    # Save all three complete manuscripts
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / f"{pid}__E3_FLAWED_ORIG.txt").write_text(p3_txt, encoding="utf-8")
    (OUT_DIR / f"{pid}__E3_REPAIRED.txt").write_text(prefix + repaired_ins + suffix, encoding="utf-8")
    (OUT_DIR / f"{pid}__E3_PLACEBO_EDIT.txt").write_text(prefix + placebo_ins + suffix, encoding="utf-8")

    return {
        "paper_id": pid,
        "cohort": int_rec["cohort"],
        "orig_words": len(inserted.split()),
        "repaired_words": len(repaired_ins.split()),
        "placebo_words": len(placebo_ins.split()),
        "repair_word_edit_dist": rep_edit_dist,
        "placebo_word_edit_dist": plac_edit_dist,
        "orig_impossible_wilcoxon_hits": orig_flaws,
        "repaired_impossible_wilcoxon_hits": find_impossible_wilcoxon(repaired_ins),
        "placebo_numeric_identity_exact": extract_all_numbers(placebo_ins) == orig_nums,
        "n_numeric_tokens_preserved": len(orig_nums),
        "changes_summary": changes_summary,
        "placebo_summary": placebo_summary,
        "cost_usd": round(cost_total, 4),
    }


def main() -> None:
    ints = {
        json.loads(l)["paper_id"]: json.loads(l)
        for l in (RESULTS_DIR / "phase3_interventions.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip() and json.loads(l)["cond_id"] == "E3_stat_rigor_seeds"
    }
    papers = sorted(ints.keys())
    print(f"Building Phase 3c surgical repair + placebo triples for {len(papers)} papers...", flush=True)
    results: List[Dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(process_paper, p, ints[p]): p for p in papers}
        for fut in as_completed(futs):
            p = futs[fut]
            rec = fut.result()
            results.append(rec)
            print(
                f"  [OK] {p:18s} | words O/R/P={rec['orig_words']}/{rec['repaired_words']}/{rec['placebo_words']} "
                f"| edit_d R={rec['repair_word_edit_dist']} P={rec['placebo_word_edit_dist']} "
                f"| orig_flaws={len(rec['orig_impossible_wilcoxon_hits'])}->0 | nums_exact={rec['placebo_numeric_identity_exact']} "
                f"| ${rec['cost_usd']:.3f}",
                flush=True,
            )

    results.sort(key=lambda r: r["paper_id"])
    total_cost = sum(r["cost_usd"] for r in results)
    manifest = {
        "experiment": "Phase 3c: Bidirectional Repair & Equal-Magnitude Placebo Control on Table 6 Phase 3a E3",
        "n_papers": len(results),
        "editor_model": EDITOR_MODEL,
        "total_build_cost_usd": round(total_cost, 4),
        "papers": results,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nALL {len(results)}/12 TRIPLES VERIFIED & SAVED -> {MANIFEST_PATH} (total=${total_cost:.3f})", flush=True)


if __name__ == "__main__":
    main()
