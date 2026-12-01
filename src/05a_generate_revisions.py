from __future__ import annotations

import argparse
import json
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Set

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import CORPUS_PATH, RESULTS_DIR, TEXTS_DIR
from gemini_client import call_gemini_json

REVIEWS_PATH = RESULTS_DIR / "reviews_phase1.jsonl"
REVISIONS_DIR = Path(__file__).resolve().parent.parent / "data" / "revisions"
REVISIONS_DIR.mkdir(parents=True, exist_ok=True)
OUT_META = RESULTS_DIR / "phase2_revisions.jsonl"
EDITOR_MODEL = "gemini-3.6-flash"
LOCK = threading.Lock()

PANEL_12 = [
    # Cohort A: ICLR 2027 OA~3.0 (6 papers)
    "A_07_2ZouxEEncH",
    "A_08_1mK4kKsUp1",
    "A_11_339swmaY5N",
    "A_12_1tPlPKwyek",
    "A_13_0X2ay3NW4Z",
    "A_17_0xAEaSaSpZ",
    # Cohort B2: ICLR 2025 borderline/reject (3 papers)
    "B2_01_3vxfFFP3q5",
    "B2_04_SZm3hxmksx",
    "B2_05_ybFRoGxZjs",
    # Cohort C: Fresh Nov 2026 arXiv zero-leakage (3 papers)
    "C_01_2611_24999",
    "C_04_2611_26510",
    "C_09_2611_26624",
]

CONDITIONS = [
    ("cond_25", "gemini-2.5-flash"),
    ("cond_30", "gemini-3-flash-preview"),
    ("cond_31p", "gemini-3.1-pro-preview"),
    ("cond_36", "gemini-3.6-flash"),
    ("cond_38", "gemini-3.8-flash"),
    ("cond_40", "gemini-4-hydrogen"),
    ("cond_q1", "Q1_INVARIANT_CHECKLIST"),
]

Q1_CHECKLIST_TEXT = """EMPIRICALLY MINED CROSS-GENERATIONAL & HUMAN-ALIGNED REVISION CHECKLIST:
1. [Q1 Invariant - Theory & Proof Rigor]: State all formal assumptions, boundary conditions, and exact mathematical definitions explicitly; clarify any gap between theoretical objectives and practical implementation.
2. [Q1 Invariant - Ablations & Mechanism]: Explicitly articulate the causal mechanism behind each architectural or algorithmic component using only the paper's existing ablations/analyses, distinguishing what is empirically isolated vs. hypothesized.
3. [Q1 Invariant - Experimental Design & Efficiency]: Clarify evaluation protocols, metric definitions, compute/memory complexity, and hyperparameter budgets clearly and transparently.
4. [Q3a Frontier-Emerging - Baselines, Statistical Rigor & Internal Consistency]: Audit the manuscript for any internal inconsistencies (notation mismatches, table/text discrepancies, unclear baseline fairness comparisons, missing variance/significance caveats) and clarify exact comparison protocols.
5. [Q4 Human-Unique Priorities - Method Clarity, Anti-Overclaiming & Related Work]: Ensure algorithmic steps are crystal-clear and self-contained; calibrate all claims strictly to the scope actually demonstrated (remove overclaiming); sharpen conceptual positioning relative to closest prior work.
Note: Do NOT add generic boilerplate promises to 'scale to larger models later' or perfunctory ethics filler; focus strictly on forensic clarity, methodological rigor, and honest claim calibration."""

SYSTEM_PROMPT = """You are a meticulous, ethical senior machine learning researcher revising your own paper manuscript before camera-ready/resubmission based strictly on the provided critique/checklist.
CRITICAL SCIENTIFIC INTEGRITY RULES:
1. NEVER fabricate, invent, or alter ANY experimental numbers, new benchmark scores, new datasets, new ablations, or new theorems that are not already supported by the original paper.
2. Instead, perform deep, faithful, publication-grade manuscript improvements: sharpen framing and scope, eliminate overclaiming, clarify mathematical notation/assumptions/derivations, resolve internal inconsistencies between text/tables/equations, explicitly explain baseline fairness and evaluation protocols, deepen mechanistic interpretation of existing results, document compute/reproducibility details already implied by the paper, and tighten prose.
3. Write EVERY revised/added passage in seamless, natural top-tier ICLR academic prose. NEVER mention "reviewers", "feedback", "revision", "AI", or "we addressed comment X" anywhere in the output.
4. Target roughly 650–900 words TOTAL across all 5 fields (balanced, concise, high-density academic prose).
5. IMPORTANT JSON SAFETY: Avoid raw LaTeX backslash commands (use plain text or Unicode math symbols like α, β, θ, Σ, O(N log N)) so the JSON parses cleanly without invalid escapes.

Return ONLY a valid JSON object with these 5 string keys:
- "revised_abstract": A sharpened, self-contained replacement Abstract (140–220 words) faithfully reflecting the paper's exact scope and validated results.
- "contributions_and_positioning": A crisp paragraph (120–170 words) clarifying exact contributions, conceptual distinction from prior work, and calibrated scope boundaries.
- "method_and_theory_clarification": A technical subsection (150–210 words) clarifying notation, formal assumptions, algorithmic details, and complexity/design choices.
- "experimental_protocol_and_analysis": A technical subsection (150–210 words) clarifying baseline fairness, evaluation protocol, statistical/variance caveats, and mechanistic interpretation of existing results.
- "limitations_and_consistency_notes": A candid Discussion/Limitations paragraph (100–150 words) addressing internal caveats, reproducibility details, and honest failure modes."""


def format_review_guidance(rev: Dict[str, Any]) -> str:
    rv = rev["review"]
    lines = ["PEER REVIEW FEEDBACK TO ADDRESS:"]
    lines.append("Weaknesses:")
    for i, w in enumerate(rv.get("weaknesses") or [], 1):
        if isinstance(w, dict):
            lines.append(f"{i}. [{w.get('severity','med')}] {w.get('point','')} (Evidence: {w.get('evidence','')})")
        else:
            lines.append(f"{i}. {w}")
    qs = rv.get("questions") or []
    if qs:
        lines.append("\nQuestions:")
        for i, q in enumerate(qs[:6], 1):
            lines.append(f"{i}. {q}")
    return "\n".join(lines)


def splice_revision(orig_text: str, patch: Dict[str, str]) -> str:
    # Replace Abstract if detectable, otherwise prepend cleanly; insert clarified subsections seamlessly before References/Appendix
    out = orig_text
    rev_abs = (patch.get("revised_abstract") or "").strip()
    if rev_abs:
        m = re.search(r"(?is)(abstract\s*\n)(.{150,2600}?)(\n\s*(?:1[\.\s]+introduction|introduction\s*\n))", out)
        if m:
            out = out[:m.start(2)] + rev_abs + "\n" + out[m.start(3):]
        else:
            out = f"Abstract\n{rev_abs}\n\n" + out

    addendum = (
        "\n\nClarification of Contributions and Positioning.\n"
        + (patch.get("contributions_and_positioning") or "").strip()
        + "\n\nFormal Assumptions, Notation, and Complexity Details.\n"
        + (patch.get("method_and_theory_clarification") or "").strip()
        + "\n\nExperimental Protocol, Baseline Fairness, and Mechanistic Analysis.\n"
        + (patch.get("experimental_protocol_and_analysis") or "").strip()
        + "\n\nLimitations, Scope Boundaries, and Reproducibility.\n"
        + (patch.get("limitations_and_consistency_notes") or "").strip()
        + "\n\n"
    )
    ref_m = re.search(r"(?im)^\s*(references|bibliography|acknowledgments|ethics statement|reproducibility statement)\s*$", out)
    if ref_m:
        out = out[:ref_m.start()] + addendum + out[ref_m.start():]
    else:
        out = out + addendum
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()

    corpus = {p["paper_id"]: p for p in [json.loads(l) for l in CORPUS_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]}
    p2_revs = {
        (r["paper_id"], r["model_id"]): r
        for r in [json.loads(l) for l in REVIEWS_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
        if r["prompt_id"] == "P2_classic_10pt"
    }

    done: Set[str] = set()
    if OUT_META.exists():
        for l in OUT_META.read_text(encoding="utf-8").splitlines():
            if l.strip():
                done.add(json.loads(l)["rev_uid"])

    jobs = []
    for pid in PANEL_12:
        for cid, src in CONDITIONS:
            uid = f"{pid}__{cid}"
            if uid not in done:
                jobs.append((uid, pid, cid, src))

    print(f"Phase 2a Revisions: total={len(PANEL_12)*len(CONDITIONS)}, done={len(done)}, todo={len(jobs)}", flush=True)
    if not jobs:
        return

    ok = err = 0
    cost = 0.0

    def _run(job):
        nonlocal ok, err, cost
        uid, pid, cid, src = job
        try:
            orig_text = (TEXTS_DIR / f"{pid}.txt").read_text(encoding="utf-8")
            guidance = Q1_CHECKLIST_TEXT if src == "Q1_INVARIANT_CHECKLIST" else format_review_guidance(p2_revs[(pid, src)])
            user_prompt = (
                f"PAPER TITLE: {corpus[pid]['title']}\n\n"
                f"{guidance}\n\n"
                f"ORIGINAL MANUSCRIPT TEXT:\n{orig_text[:45000]}"
            )
            res = call_gemini_json(
                model_id=EDITOR_MODEL,
                system_prompt=SYSTEM_PROMPT,
                user_prompt=user_prompt,
                temperature=0.2,
                max_output_tokens=8192,
            )
            patch = res["parsed"]
            revised_text = splice_revision(orig_text, patch)
            rev_path = REVISIONS_DIR / f"{uid}.txt"
            rev_path.write_text(revised_text, encoding="utf-8")
            patch_words = sum(len(str(patch.get(k) or "").split()) for k in [
                "revised_abstract", "contributions_and_positioning",
                "method_and_theory_clarification", "experimental_protocol_and_analysis",
                "limitations_and_consistency_notes",
            ])
            rec = {
                "rev_uid": uid,
                "paper_id": pid,
                "cohort": corpus[pid]["cohort"],
                "cond_id": cid,
                "source_model": src,
                "editor_model": res["model_version"],
                "orig_chars": len(orig_text),
                "revised_chars": len(revised_text),
                "patch_words": patch_words,
                "cost_usd": res["cost_usd"],
            }
            with LOCK:
                with OUT_META.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                ok += 1
                cost += res["cost_usd"]
                if ok % 12 == 0 or ok == len(jobs):
                    print(f"  [revisions] {ok}/{len(jobs)} ok, {err} err | cost=${cost:.4f}", flush=True)
        except Exception as e:
            with LOCK:
                err += 1
                print(f"  ERROR {uid}: {str(e)[:120]}", flush=True)

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for fut in as_completed([ex.submit(_run, j) for j in jobs]):
            fut.result()
    print(f"Finished Phase 2a revisions: ok={ok}, err={err}, cost=${cost:.4f}", flush=True)


if __name__ == "__main__":
    main()
