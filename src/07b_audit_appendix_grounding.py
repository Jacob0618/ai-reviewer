#!/usr/bin/env python3
"""
Point 4 Audit: Programmatically verify every specific Appendix / Section / Table / Theorem
citation in Gen 4 (and all 7 models) P1 reviews against the EXACT input text fed to the model
(data/texts/{pid}.txt). Also explains why truncated inputs (34) had more appendix headers than
non-truncated inputs (16) by inspecting head+tail truncation in text_utils.py.
"""
from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"

# Extract specific appendix references from review text (e.g., "Appendix A.3", "Appendix O.2", "Appendix Table 6", "Appendix B")
SPEC_APP_RE = re.compile(
    r"\b(?:Appendix|Appendices|App\.)\s+(?:Section\s+|Sec\.\s+|Table\s+|Tables\s+|Figure\s+|Fig\.\s+|Theorem\s+|Lemma\s+|Algorithm\s+)?([A-Z](?:\.\d+)*|\d+(?:\.\d+)*)",
    re.I,
)
# Extract specific Table/Figure/Theorem/Eq numbers mentioned alongside Appendix
APP_SENT_RE = re.compile(r"[^.!?\n]*\b(?:appendix|appendices|supplementary|supplement|app\.)\b[^.!?\n]*[.!?]?", re.I)


def load_jsonl(p: Path):
    with open(p) as f:
        return [json.loads(l) for l in f if l.strip()]


def inspect_truncation_marker(corpus):
    has_marker = 0
    trunc_has_tail_app = 0
    nontrunc_has_app = 0
    for p in corpus:
        txt = (DATA / "texts" / f"{p['paper_id']}.txt").read_text(errors="ignore")
        marker = "[...MIDDLE TRUNCATED" in txt or "TRUNCATED" in txt
        if marker:
            has_marker += 1
        # Check if an actual appendix section exists (heading-like line)
        has_app_body = bool(
            re.search(
                r"(^|\n)\s*(?:Appendix(?:\s+[A-Z0-9])?|A\s+[A-Z][a-zA-Z]|A\.1\s+[A-Z]|Supplementary\s+Material)",
                txt,
            )
        )
        if p["truncated"] and has_app_body:
            trunc_has_tail_app += 1
        if (not p["truncated"]) and has_app_body:
            nontrunc_has_app += 1
    print(f"Truncation marker present in texts: {has_marker}/50")
    print(f"Truncated (34) with appendix body in input:     {trunc_has_tail_app}/34")
    print(f"Non-truncated (16) with appendix body in input: {nontrunc_has_app}/16")
    # Also check how text_utils truncates
    tu = (ROOT / "src" / "text_utils.py").read_text()
    for line in tu.splitlines():
        if "TRUNCATED" in line or "head" in line.lower() or "tail" in line.lower() or "60" in line:
            print("  text_utils:", line.strip())


def audit_gen4_appendix_citations(corpus, phase1):
    by_id = {p["paper_id"]: p for p in corpus}
    g4_p1 = [r for r in phase1 if r["model_id"] == "gemini-4-hydrogen" and r["prompt_id"] == "P1_iclr2027_4pt"]

    stats_by_trunc = {False: Counter(), True: Counter()}
    citation_records = []

    for r in g4_p1:
        pid = r["paper_id"]
        trunc = bool(by_id[pid]["truncated"])
        inp = (DATA / "texts" / f"{pid}.txt").read_text(errors="ignore")
        # Split input into head vs tail if truncated
        if "TRUNCATED" in inp:
            parts = re.split(r"\[[^\]]*TRUNCATED[^\]]*\]", inp, maxsplit=1)
            head_txt = parts[0]
            tail_txt = parts[1] if len(parts) > 1 else ""
        else:
            head_txt = inp
            tail_txt = ""

        # Review text
        rev = r.get("review") or {}
        rev_str = json.dumps(rev)
        sents = APP_SENT_RE.findall(rev_str)
        if not sents:
            stats_by_trunc[trunc]["no_app_mention"] += 1
            continue

        stats_by_trunc[trunc]["mentions_app"] += 1
        # Extract all specific appendix identifiers cited by Gen 4
        specs = sorted(set(SPEC_APP_RE.findall(rev_str)))

        # Classify each paper's appendix citations against actual input text
        # 1) Does the specific identifier (e.g., "Appendix O.2" or "\nO.2 " or "Appendix A" or "A.1") appear in input?
        # 2) Is it grounded in an actual appendix BODY in input, OR only a forward-reference in main text, OR flagged as missing/truncated, OR completely absent from input (hallucinated)?
        missing_flag = bool(re.search(r"\b(not\s+(?:included|provided|available|present)|omitted|missing|absent|truncated|cut\s*off)\b", " ".join(sents), re.I))

        paper_cites = []
        for sp in specs:
            # Check if literal token appears in input (e.g. "Appendix A.3" or "A.3" or "Appendix B")
            sp_esc = re.escape(sp)
            # Check section body heading in input (e.g. line starting with sp or "Appendix sp")
            in_body_hdr = bool(re.search(rf"(^|\n)\s*(?:Appendix\s+)?{sp_esc}(?:\b|\s|:|\.)", inp))
            in_tail = bool(tail_txt and re.search(rf"\b(?:Appendix\s+|App\.\s+|Section\s+|Table\s+|Theorem\s+)?{sp_esc}\b", tail_txt, re.I))
            in_head_ref = bool(re.search(rf"\b(?:Appendix|Appendices|App\.|Section|Sec\.|Table|Theorem|Lemma|Figure|Fig\.)\s*{sp_esc}\b", head_txt, re.I))
            in_anywhere = bool(re.search(rf"\b{sp_esc}\b", inp))
            if in_body_hdr or in_tail:
                grounding = "grounded_in_input_body_or_tail"
            elif in_head_ref:
                grounding = "forward_ref_only_in_main_text"
            elif in_anywhere:
                grounding = "token_in_input_weak"
            else:
                grounding = "NOT_FOUND_IN_INPUT"
            paper_cites.append({"spec": sp, "grounding": grounding})

        citation_records.append({
            "paper_id": pid,
            "truncated": trunc,
            "has_tail": bool(tail_txt),
            "missing_flag_in_sent": missing_flag,
            "n_specs": len(specs),
            "specs": paper_cites,
            "sample_sent": sents[0][:240],
        })

    # Summarize grounding counts across all specific appendix citations
    cite_counts = Counter()
    cite_by_trunc = {False: Counter(), True: Counter()}
    not_found_cases = []
    fwd_only_cases = []
    for rec in citation_records:
        for c in rec["specs"]:
            cite_counts[c["grounding"]] += 1
            cite_by_trunc[rec["truncated"]][c["grounding"]] += 1
            if c["grounding"] == "NOT_FOUND_IN_INPUT":
                not_found_cases.append((rec["paper_id"], rec["truncated"], c["spec"], rec["sample_sent"]))
            elif c["grounding"] == "forward_ref_only_in_main_text":
                fwd_only_cases.append((rec["paper_id"], rec["truncated"], c["spec"], rec["sample_sent"]))

    print("\n=== Gen 4 (P1) Specific Appendix Citation Grounding Audit ===")
    print(f"Papers mentioning appendix: {len(citation_records)}/50 (non-trunc={stats_by_trunc[False]['mentions_app']}/16, trunc={stats_by_trunc[True]['mentions_app']}/34)")
    print(f"Total specific appendix labels cited (e.g. Appendix A.2, Table 6): {sum(cite_counts.values())}")
    for k, v in cite_counts.most_common():
        print(f"  {k:34s}: {v:3d} ({100*v/max(1,sum(cite_counts.values())):5.1f}%) | non-trunc={cite_by_trunc[False][k]:2d}, trunc={cite_by_trunc[True][k]:2d}")

    print(f"\nNOT_FOUND_IN_INPUT cases ({len(not_found_cases)}):")
    for pid, tr, sp, sent in not_found_cases:
        print(f"  [{pid} trunc={tr}] spec='{sp}' | {sent[:180]}")

    print(f"\nSample forward_ref_only_in_main_text cases ({len(fwd_only_cases)} total, showing 8):")
    for pid, tr, sp, sent in fwd_only_cases[:8]:
        print(f"  [{pid} trunc={tr}] spec='{sp}' | {sent[:180]}")

    # Check how paper_draft.md got "86%" (43/50) earlier! Let's check 04a_stats.py!
    src_04a = (ROOT / "src" / "04a_stats.py").read_text()
    for line in src_04a.splitlines():
        if "appendix" in line.lower():
            print("  04a_stats:", line.strip()[:140])

    with open(RESULTS / "appendix_grounding_audit.json", "w") as f:
        json.dump({"cite_counts": dict(cite_counts), "records": citation_records}, f, indent=2)
    print("\nSaved results/appendix_grounding_audit.json")


def main():
    corpus = load_jsonl(DATA / "corpus_50.jsonl")
    phase1 = load_jsonl(RESULTS / "reviews_phase1.jsonl")
    inspect_truncation_marker(corpus)
    audit_gen4_appendix_citations(corpus, phase1)


if __name__ == "__main__":
    main()
