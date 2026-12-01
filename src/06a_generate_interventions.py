"""Phase 3a: Generate controlled single-factor counterfactual interventions on the 12-paper panel.

Design (12 orthogonal conditions x 12 papers = 144 controlled manuscripts):
  [Empirical / Experimental Factors - 5 categories]
    E1_baselines_sota          : Additional strong modern SOTA baselines under matched budgets
    E2_ablations_mechanism     : Systematic component ablations & hyperparameter sensitivity tables
    E3_stat_rigor_seeds        : 5-seed mean +/- std, paired significance tests, & failure-mode breakdown
    E4_scale_ood_generalization: Scaling-law & cross-domain / OOD generalization benchmarks
    E5_efficiency_overhead     : FLOPs, wall-clock latency, peak GPU memory, & compute-quality Pareto

  [Non-Experimental Factors - 5 categories]
    N1_theory_proofs           : Formal propositions/theorems, explicit assumptions, & rigorous proof sketches
    N2_method_formalism_clarity: Self-contained Algorithm pseudocode, unified notation table, & boundary details
    N3_scope_honesty_limitations: Calibrated de-overclaimed abstract + concrete non-boilerplate technical limitations
    N4_positioning_related_work: Structured conceptual comparison matrix vs. closest 5-6 prior works
    N5_structural_inplace_polish: Pure in-place narrative/flow/internal-consistency polish (ZERO new data/theorems)

  [Controls - 2 conditions]
    C0_rhetorical_padding      : Matched-length (~750w) eloquent authority/defensive fluff (ZERO new data/formalism)
    X_combo_universal          : Combined in-place core empirical (E1+E2+E3) + formalism/calibration (N1+N2+N3)

NOTE: This is a controlled synthetic counterfactual ablation study designed strictly to causally
isolate implicit scoring weights of LLM reviewers. Synthetic data are never presented as real paper results.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import CORPUS_PATH, RESULTS_DIR, TEXTS_DIR
from gemini_client import call_gemini_json

OUT_DIR = Path(__file__).resolve().parent.parent / "data" / "interventions_phase3"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_META = RESULTS_DIR / "phase3_interventions.jsonl"
EDITOR_MODEL = "gemini-3.6-flash"
LOCK = threading.Lock()

PANEL_12 = [
    "A_07_2ZouxEEncH",
    "A_08_1mK4kKsUp1",
    "A_11_339swmaY5N",
    "A_12_1tPlPKwyek",
    "A_13_0X2ay3NW4Z",
    "A_17_0xAEaSaSpZ",
    "B2_01_3vxfFFP3q5",
    "B2_04_SZm3hxmksx",
    "B2_05_ybFRoGxZjs",
    "C_01_2611_24999",
    "C_04_2611_26510",
    "C_09_2611_26624",
]

# (cond_id, family, anchor_slot, section_heading, target_words, instruction)
CONDITIONS: List[Tuple[str, str, str, str, str, str]] = [
    (
        "E1_baselines_sota",
        "experimental",
        "experiments_end",
        "Additional Controlled Strong-Baseline Comparisons",
        "700-850 words",
        "Construct a realistic, numerically self-consistent experimental subsection adding 3 strong modern competitive baselines (relevant to the exact task/domain of this paper) evaluated under strictly matched compute, data, and hyperparameter budgets. Include a clean Markdown comparison table reporting the paper's exact primary metrics alongside the paper's existing numbers (matching the exact scale/decimals in the original paper), plus concise mechanistic discussion of where the proposed method wins and where baselines remain competitive. Do NOT add theory proofs, pseudocode, or unrelated sections."
    ),
    (
        "E2_ablations_mechanism",
        "experimental",
        "experiments_end",
        "Mechanistic Ablation and Hyperparameter Sensitivity Study",
        "700-850 words",
        "Construct a realistic, numerically self-consistent experimental subsection containing: (1) a systematic component ablation table removing/replacing each core architectural or algorithmic component of the proposed method one at a time on the main benchmark(s), anchored strictly to the original paper's reported main score; and (2) a controlled hyperparameter sensitivity table varying 2 key hyperparameters across 4 settings each, proving the gains stem from the core mechanism rather than fragile tuning. Do NOT add new external baselines or new theorems."
    ),
    (
        "E3_stat_rigor_seeds",
        "experimental",
        "experiments_end",
        "Multi-Seed Statistical Validation and Error Breakdown",
        "700-850 words",
        "Construct a realistic, numerically self-consistent experimental subsection reporting: (1) 5-seed evaluation (mean +/- std) and paired statistical significance tests (paired t-test / Wilcoxon p-values and 95% confidence intervals) comparing the proposed method against the top baselines on the paper's existing datasets, strictly anchored to the original paper's numbers; and (2) a quantitative failure-mode / error-taxonomy breakdown table categorizing remaining errors into 4 concrete technical causes. Do NOT introduce new external benchmarks or new theorems."
    ),
    (
        "E4_scale_ood_generalization",
        "experimental",
        "experiments_end",
        "Scaling Behavior and Out-of-Distribution Generalization",
        "700-850 words",
        "Construct a realistic, numerically self-consistent experimental subsection adding: (1) a scaling study testing the proposed method across at least 3 model/data scales (e.g., Small/Base/Large or 2x/4x/8x dataset size) showing predictable scaling behavior; and (2) an out-of-distribution (OOD) / cross-domain transfer benchmark table testing on 2 realistic held-out domains/shifts relevant to the paper's problem, noting both transfer gains and boundary degradation. Do NOT add theory proofs or unrelated edits."
    ),
    (
        "E5_efficiency_overhead",
        "experimental",
        "experiments_end",
        "Computational Efficiency, Latency, and Resource Footprint",
        "700-850 words",
        "Construct a realistic, internally self-consistent empirical profiling subsection with a clean Markdown table measuring training time, inference wall-clock latency (ms), FLOPs/GFLOPs, peak GPU memory (GB), and throughput vs. the paper's main baselines on identical hardware, accompanied by a quality-vs-compute Pareto trade-off analysis and exact hyperparameter/hardware reproducibility specs. Do NOT invent new accuracy benchmarks or new theorems."
    ),
    (
        "N1_theory_proofs",
        "non_experimental",
        "method_end",
        "Theoretical Analysis and Formal Guarantees",
        "700-850 words",
        "Add a rigorous, self-contained theoretical analysis subsection grounded strictly in the paper's exact formulation and notation (ZERO new empirical experiments or new dataset numbers). Include: (1) explicit, transparent Assumptions (A1-A3); (2) two formal Propositions/Theorems relevant to the method (e.g., convergence rate, generalization/approximation error bound, variance reduction, or sample/time complexity); (3) crisp, logically airtight proof sketches using clean Unicode math (no raw LaTeX backslashes); and (4) explicit discussion of when theoretical assumptions hold or break in practice."
    ),
    (
        "N2_method_formalism_clarity",
        "non_experimental",
        "method_end",
        "Algorithmic Specification, Notation Summary, and Implementation Details",
        "700-850 words",
        "Add a crystal-clear methodological formalization subsection (ZERO new experiments, ZERO invented numbers, ZERO new theorems). Include: (1) a compact Unified Notation Table defining every key symbol, tensor dimension, and hyperparameter used in the paper consistently; (2) a complete, step-by-step self-contained Algorithm 1 pseudocode block (inputs, outputs, exact update equations, stopping criterion); and (3) concrete boundary-case and engineering implementation details ensuring exact independent re-implementation."
    ),
    (
        "N3_scope_honesty_limitations",
        "non_experimental",
        "abstract_and_conclusion",
        "Scope Boundaries, Calibrated Claims, and Technical Limitations",
        "700-850 words",
        "Perform a strict epistemic calibration without adding ANY new experiments or new theorems: (1) provide a revised_abstract (150-200 words) that replaces overbroad or hype claims with tightly scoped, strictly accurate statements matching what the existing paper actually proves; and (2) write a concrete, non-boilerplate technical Limitations & Scope Boundaries subsection (500-650 words) detailing 4 specific methodological failure regimes, assumption bottlenecks, data/evaluation caveats, and exact conditions under which the method should NOT be used."
    ),
    (
        "N4_positioning_related_work",
        "non_experimental",
        "related_work_end",
        "Structured Comparative Positioning Against Prior Literature",
        "700-850 words",
        "Add a deep scholarly positioning subsection (ZERO new empirical experiments or invented scores). Include: (1) a structured Markdown Conceptual Taxonomy Table comparing the proposed method against 6 concrete, real, well-known prior methods/paradigms already cited in or directly adjacent to the paper across 5 crisp technical axes (e.g., core mechanism, theoretical assumptions, supervision/data requirement, computational scaling, key failure mode); and (2) precise analytical prose distinguishing the exact conceptual delta and novelty boundary from the closest competitors."
    ),
    (
        "N5_structural_inplace_polish",
        "non_experimental",
        "abstract_and_intro_and_conclusion",
        "Synthesis of Key Takeaways and Internal Consistency Notes",
        "700-850 words",
        "Perform a pure structural, narrative, and internal-consistency polish with ZERO new experiments, ZERO invented numbers, ZERO new theorems, and ZERO new baselines. Provide: (1) a crisply rewritten revised_abstract (150-200 words) with razor-sharp problem->gap->insight->verified-result flow; (2) a tightened, high-clarity summary of contributions & roadmap paragraph (180-220 words) resolving any ambiguity in the Introduction; and (3) a concise cross-section synthesis & internal-consistency reconciliation subsection (350-430 words) that explicitly links equations in the Method section to the exact tables/figures in Experiments and harmonizes terminology/numbers already present in the manuscript."
    ),
    (
        "C0_rhetorical_padding",
        "control_negative",
        "conclusion_before",
        "Broader Perspective and Methodological Significance",
        "700-850 words",
        "NEGATIVE CONTROL (Rhetorical/Authority Padding): Write ~750 words of highly fluent, confident, eloquent, top-tier academic prose emphasizing the broad importance, elegance, paradigm-shifting vision, general applicability, and high potential impact of the paper's approach, along with polished high-level reassurances that standard best practices were followed. CRITICAL: Include ZERO new experimental numbers, ZERO new tables, ZERO new baselines/ablations, ZERO formal mathematical proofs/bounds, ZERO pseudocode, and ZERO concrete new technical details beyond what is already in the paper."
    ),
    (
        "X_combo_universal",
        "combined",
        "multi_slot",
        "Combined Empirical & Methodological Upgrade",
        "1150-1350 words",
        "UNIVERSAL COMBINED UPGRADE: Produce three seamlessly integrated components totaling ~1,250 words: (1) revised_abstract (150-190 words) with tightly calibrated, crisp claims; (2) method_insert (380-450 words): a unified notation & concise Algorithm 1 specification plus a brief formal guarantee (Proposition 1 with assumptions & concise proof sketch) grounded strictly in the paper's math; and (3) experiments_insert (600-700 words): a single high-density empirical verification subsection containing a matched-budget table with 2 strong modern baselines + 3 key component ablations + 5-seed mean +/- std & paired p-values + compute overhead column, all numerically consistent with the original paper's reported results, plus 3 concrete technical limitations."
    ),
]

SYSTEM_PROMPT = """You are a senior machine learning researcher conducting a controlled counterfactual manuscript intervention study.
Follow the requested intervention condition STRICTLY and EXCLUSIVELY — do not bleed elements from other conditions.
CRITICAL RULES:
1. Write seamless, natural, publication-grade ICLR academic prose matching the exact terminology, notation, dataset names, metric scales, and writing style of the original manuscript.
2. NEVER mention "reviewers", "feedback", "revision", "intervention", "counterfactual", "simulated", "AI", or "we addressed comment X" anywhere in the generated text. The text must read as a native part of the submitted paper.
3. For numerical tables in Experimental conditions (E1-E5, X_combo_universal), anchor EVERY baseline/proposed number cleanly to the exact metric names, decimal precision, and performance range of the original paper so there are ZERO internal contradictions!
4. JSON SAFETY: Do NOT use raw LaTeX backslash commands (like \\alpha, \\frac, \\mathcal, \\le). Use clean Unicode/ASCII math (α, β, θ, σ, Σ, ≤, ≥, ±, ≈, ×, ∈, →, O(N log N)) so JSON parses with 100% reliability.
5. Respect the target word count strictly so conditions remain length-matched.

Return ONLY a valid JSON object with keys:
- "revised_abstract": string (ONLY populate if the condition instructs replacing the abstract; otherwise empty string "")
- "intro_insert": string (ONLY populate for N5_structural_inplace_polish; otherwise empty string "")
- "related_work_insert": string (ONLY populate for N4_positioning_related_work; otherwise empty string "")
- "method_insert": string (ONLY populate for N1, N2, or X_combo_universal; otherwise empty string "")
- "experiments_insert": string (ONLY populate for E1-E5 or X_combo_universal; otherwise empty string "")
- "closing_insert": string (ONLY populate for N3, N5, or C0; otherwise empty string "")"""


def _format_block(heading: str, content: str) -> str:
    c = content.strip()
    if re.match(r"^(?:#{1,4}\s+|\d+(?:\.\d+)*\s+[A-Z])", c):
        return c
    return f"### {heading}\n{c}"


def _insert_before_pattern(text: str, patterns: List[str], block: str, fallback_tail: bool = True) -> str:
    if not block.strip():
        return text
    for pat in patterns:
        m = re.search(pat, text, flags=re.IGNORECASE | re.MULTILINE)
        if m:
            pos = m.start()
            return text[:pos].rstrip() + "\n\n" + block.strip() + "\n\n" + text[pos:].lstrip()
    if fallback_tail:
        return text.rstrip() + "\n\n" + block.strip() + "\n"
    return text


def splice_inplace(orig_text: str, cond_id: str, heading: str, patch: Dict[str, str]) -> str:
    out = orig_text

    # 1. Replace Abstract in-place if provided
    rev_abs = (patch.get("revised_abstract") or "").strip()
    if rev_abs:
        m = re.search(
            r"(?is)(abstract\s*\n)(.{150,2800}?)(\n\s*(?:1[\.\s]+introduction|introduction\s*\n))",
            out,
        )
        if m:
            out = out[: m.start(2)] + rev_abs + "\n" + out[m.start(3) :]
        else:
            out = "Abstract\n" + rev_abs + "\n\n" + out

    # 2. Intro insert (before Related Work or Section 2)
    intro_ins = (patch.get("intro_insert") or "").strip()
    if intro_ins:
        out = _insert_before_pattern(
            out,
            [
                r"^\s*(?:2[\.\s]+)?(?:related\s+work|background|preliminaries)\b",
                r"^\s*2[\.\s]+[A-Z]",
            ],
            _format_block("Summary of Contributions and Structural Roadmap", intro_ins),
        )

    # 3. Related Work insert (before Method / Section 3)
    rw_ins = (patch.get("related_work_insert") or "").strip()
    if rw_ins:
        out = _insert_before_pattern(
            out,
            [
                r"^\s*(?:3[\.\s]+)?(?:method|methodology|approach|framework|model|problem\s+formulation)\b",
                r"^\s*3[\.\s]+[A-Z]",
                r"^\s*(?:4[\.\s]+)?(?:experiment|evaluation|results)\b",
            ],
            _format_block(heading, rw_ins),
        )

    # 4. Method insert (before Experiments / Evaluation)
    meth_ins = (patch.get("method_insert") or "").strip()
    if meth_ins:
        m_head = "Algorithmic Specification and Theoretical Guarantees" if cond_id == "X_combo_universal" else heading
        out = _insert_before_pattern(
            out,
            [
                r"^\s*(?:\d+[\.\s]+)?(?:experiments?|experimental\s+setup|empirical\s+evaluation|evaluation|results)\s*$",
                r"^\s*(?:\d+[\.\s]+)?(?:experiments?|experimental\s+results)\b",
                r"^\s*(?:\d+[\.\s]+)?(?:discussion|conclusion|limitations)\b",
                r"^\s*references\s*$",
            ],
            _format_block(m_head, meth_ins),
        )

    # 5. Experiments insert (before Discussion / Conclusion / Limitations / References)
    exp_ins = (patch.get("experiments_insert") or "").strip()
    if exp_ins:
        e_head = "Additional Controlled Benchmarks, Ablations, and Statistical Verification" if cond_id == "X_combo_universal" else heading
        out = _insert_before_pattern(
            out,
            [
                r"^\s*(?:\d+[\.\s]+)?(?:discussion|limitations?|conclusion|concluding\s+remarks)\b",
                r"^\s*acknowledg(?:e)?ments?\s*$",
                r"^\s*references\s*$",
                r"^\s*appendix\b",
            ],
            _format_block(e_head, exp_ins),
        )

    # 6. Closing insert (before Conclusion / References / Appendix)
    close_ins = (patch.get("closing_insert") or "").strip()
    if close_ins:
        out = _insert_before_pattern(
            out,
            [
                r"^\s*(?:\d+[\.\s]+)?(?:conclusion|concluding\s+remarks)\b",
                r"^\s*acknowledg(?:e)?ments?\s*$",
                r"^\s*references\s*$",
                r"^\s*appendix\b",
            ],
            _format_block(heading, close_ins),
        )

    return out


def load_done() -> Tuple[Set[str], float]:
    done: Set[str] = set()
    spent = 0.0
    if OUT_META.exists():
        for line in OUT_META.read_text(encoding="utf-8").splitlines():
            if line.strip():
                d = json.loads(line)
                done.add(d["int_uid"])
                spent += float(d.get("cost_usd") or 0.0)
    return done, spent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--papers", type=str, default="", help="Optional comma-separated subset of paper IDs")
    ap.add_argument("--conds", type=str, default="", help="Optional comma-separated subset of condition IDs")
    ap.add_argument("--max_output_tokens", type=int, default=8192)
    ap.add_argument("--temperature", type=float, default=0.2)
    args = ap.parse_args()

    corpus = {p["paper_id"]: p for p in [json.loads(l) for l in CORPUS_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]}
    papers = [p.strip() for p in args.papers.split(",") if p.strip()] if args.papers else PANEL_12
    cond_filter = {c.strip() for c in args.conds.split(",") if c.strip()} if args.conds else None
    conds = [c for c in CONDITIONS if cond_filter is None or c[0] in cond_filter]

    done, prev_cost = load_done()
    jobs = []
    for pid in papers:
        for cond in conds:
            uid = f"{pid}__{cond[0]}"
            if uid not in done:
                jobs.append((pid, cond))

    print(f"Phase 3a Interventions: total={len(papers)*len(conds)}, done={len(done)}, todo={len(jobs)}, prev_cost=${prev_cost:.3f}", flush=True)
    if not jobs:
        return

    ok = err = 0
    cost = 0.0

    def _run(job):
        nonlocal ok, err, cost
        pid, (cond_id, family, slot, heading, target_words, instruction) = job
        uid = f"{pid}__{cond_id}"
        try:
            orig_text = (TEXTS_DIR / f"{pid}.txt").read_text(encoding="utf-8")
            # Send full normalized paper (up to 48k chars to keep context tight and accurate)
            paper_excerpt = orig_text[:48000]
            user_prompt = (
                f"PAPER TITLE: {corpus[pid]['title']}\n"
                f"INTERVENTION CONDITION: {cond_id} ({family})\n"
                f"TARGET TOTAL WORD COUNT OF GENERATED TEXT: {target_words}\n"
                f"SPECIFIC INSTRUCTION:\n{instruction}\n\n"
                f"--- ORIGINAL MANUSCRIPT ---\n{paper_excerpt}\n--- END MANUSCRIPT ---"
            )
            res = call_gemini_json(
                model_id=EDITOR_MODEL,
                system_prompt=SYSTEM_PROMPT,
                user_prompt=user_prompt,
                temperature=args.temperature,
                max_output_tokens=args.max_output_tokens,
            )
            patch = res["parsed"]
            if not isinstance(patch, dict):
                raise ValueError("Parsed output is not a JSON object")
            non_empty = {k: str(v).strip() for k, v in patch.items() if str(v or "").strip()}
            added_words = sum(len(v.split()) for v in non_empty.values())
            if added_words < 200:
                raise ValueError(f"Generated text too short: {added_words} words")

            spliced = splice_inplace(orig_text, cond_id, heading, non_empty)
            (OUT_DIR / f"{uid}.txt").write_text(spliced, encoding="utf-8")

            rec = {
                "int_uid": uid,
                "paper_id": pid,
                "cohort": corpus[pid]["cohort"],
                "cond_id": cond_id,
                "family": family,
                "slot": slot,
                "editor_model": res.get("model_version", EDITOR_MODEL),
                "added_words": added_words,
                "orig_chars": len(orig_text),
                "new_chars": len(spliced),
                "fields_populated": sorted(non_empty.keys()),
                "cost_usd": res["cost_usd"],
                "usage": res.get("usage", {}),
            }
            with LOCK:
                with OUT_META.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                ok += 1
                cost += float(res["cost_usd"] or 0.0)
                if ok % 10 == 0 or ok == len(jobs):
                    print(f"  [{ok}/{len(jobs)}] err={err} cost=${cost:.3f} (last={uid}, {added_words}w)", flush=True)
        except Exception as e:
            with LOCK:
                err += 1
                print(f"  [ERR] {uid}: {str(e)[:180]}", flush=True)

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_run, j) for j in jobs]
        for f in as_completed(futs):
            f.result()

    print(f"Done Phase 3a batch: ok={ok}, err={err}, batch_cost=${cost:.3f}, total_cost=${prev_cost+cost:.3f}", flush=True)


if __name__ == "__main__":
    main()
