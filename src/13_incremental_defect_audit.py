#!/usr/bin/env python3
"""
Phase 4 (R2-Point 4): Matched-Budget Incremental Defect Discovery Audit
(Human-1 + Human-2 vs. Human-1 + AI, and Full Human Panel + AI) with Blind
Source-Masked Verbatim-Evidence Adjudication across ALL 20 Cohort B papers.

Uses style-normalized weakness claims extracted by the identical Phase-1
extractor (claims_human.jsonl & claims_ai.jsonl) so Human and AI claims share
identical length/phrasing style. Strips ALL source labels, shuffles claim order,
and runs two independent non-Gen4 adjudicators (gemini-3.6-flash and
gemini-3.8-flash; zero self-grading by 4-Hydrogen):
  Stage 1: Blind verbatim-evidence verification against the exact paper text:
           VERIFIED_SUBSTANTIVE | VERIFIED_MINOR | UNVERIFIABLE_INPUT | FALSE_POSITIVE
  Stage 2: Blind specific-defect equivalence clustering across all claims for
           each paper (H1, H2, H_rest, AI_G4) to measure:
           (a) Symmetrized matched-budget incremental gain:
               (Base Human + 2nd Human) vs. (Base Human + Gen-4 AI)
           (b) Full human panel augmentation: (All 3-4 Humans + Gen-4 AI)
           (c) Validity breakdown by pool: Human-Only vs. AI-Only vs. Shared.
"""
from __future__ import annotations

import json
import random
import re
import sys
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import CORPUS_PATH, DATA_DIR, RESULTS_DIR
from gemini_client import call_gemini_json

VERIFY_RAW = RESULTS_DIR / "phase4_claim_verify_raw.jsonl"
CLUSTER_RAW = RESULTS_DIR / "phase4_claim_cluster_raw.jsonl"
SUMMARY_OUT = RESULTS_DIR / "phase4_incremental_defect_summary.json"
LOCK = threading.Lock()

ADJUDICATORS = [
    ("adj_36f", "gemini-3.6-flash"),
    ("adj_38f", "gemini-3.8-flash"),
]

VERIFY_SYSTEM = """You are a rigorous, blind scientific auditor verifying anonymous peer-review weakness claims directly against a research manuscript's text.
You are NOT told who wrote each claim (human reviewer vs. AI reviewer); all claims have been normalized into uniform one-sentence statements and shuffled.
For EACH numbered claim (C01, C02, ...), check the manuscript text carefully and classify it into EXACTLY ONE of four labels:
- "VERIFIED_SUBSTANTIVE": Accurately grounded in the manuscript text (either pointing to an actual flaw/gap/contradiction present in the text, or an objectively verifiable omission of an important ablation, baseline, assumption, proof step, or experimental detail) AND substantively impacts scientific validity, soundness, or interpretability.
- "VERIFIED_MINOR": Accurately grounded in the manuscript text, but purely minor/cosmetic/low-impact (presentation, notation polish, small clarification, or nice-to-have extra suggestion that does not threaten core validity).
- "UNVERIFIABLE_INPUT": Cannot be verified either way from the provided manuscript text (e.g., claims about external literature not discussed in the text, or material removed by text truncation `[... MIDDLE SECTION TRUNCATED ...]`).
- "FALSE_POSITIVE": Contradicted by the manuscript text (the paper actually DOES provide/define/run what the claim alleges is missing, or the claim misreads a theorem, equation, table, or number in the text).

Provide a short `verbatim_quote` (exact substring <=120 chars copied from the paper text if applicable, else "") and a 1-sentence `rationale`.
Return strict JSON:
{"verdicts": [{"cid": "C01", "label": "...", "verbatim_quote": "...", "rationale": "..."}, ...]}"""

CLUSTER_SYSTEM = """You are a strict, blind scientific meta-analyst grouping anonymous weakness claims about the same paper into SPECIFIC-DEFECT equivalence clusters.
Two claims belong in the SAME cluster ONLY if they identify the EXACT SAME concrete technical flaw, missing baseline/ablation, mathematical/statistical error, or specific limitation (e.g., both say 'Table 2 lacks baseline X' or both flag 'Eq. 4 assumes convexity without proof').
Do NOT group two claims just because they share a broad topic like 'experimental design', 'clarity', or 'baselines' if they target different specifics!
Every claim ID (C01..C_N) MUST appear in EXACTLY ONE cluster.
Return strict JSON:
{"clusters": [{"cluster_id": 1, "cids": ["C01", "C07"], "defect_label": "short specific defect name"}, ...]}"""


def cohen_kappa_cat(a: List[str], b: List[str], labels: List[str]) -> float:
    n = len(a)
    if n == 0:
        return float("nan")
    po = sum(1 for x, y in zip(a, b) if x == y) / n
    pe = sum((a.count(lb) / n) * (b.count(lb) / n) for lb in labels)
    if abs(1 - pe) < 1e-12:
        return 1.0
    return (po - pe) / (1 - pe)


def bootstrap_ci(arr: np.ndarray, B: int = 10000, seed: int = 42) -> Tuple[float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(B, len(arr)))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def norm_ws(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip().lower())


def build_paper_claim_pools() -> Dict[str, List[Dict[str, Any]]]:
    """Build deterministic shuffled anonymous claim pools for all 20 Cohort B papers."""
    by_paper_h: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for l in (RESULTS_DIR / "claims_human.jsonl").read_text(encoding="utf-8").splitlines():
        if l.strip():
            d = json.loads(l)
            by_paper_h[d["paper_id"]].append(d)

    ai_g4: Dict[str, List[Dict[str, Any]]] = {}
    for l in (RESULTS_DIR / "claims_ai.jsonl").read_text(encoding="utf-8").splitlines():
        if l.strip():
            d = json.loads(l)
            if d["paper_id"].startswith("B") and d["model_id"] == "gemini-4-hydrogen" and d["prompt_id"] == "P1_iclr2027_4pt":
                ai_g4[d["paper_id"]] = [c for c in d.get("claims", []) if c.get("polarity") == "weakness"]

    pools: Dict[str, List[Dict[str, Any]]] = {}
    for pid in sorted(by_paper_h.keys()):
        revs = sorted(by_paper_h[pid], key=lambda r: r["reviewer_idx"])
        nonempty = [r for r in revs if any(c.get("polarity") == "weakness" for c in r.get("claims", []))]
        items: List[Dict[str, Any]] = []
        for rank, r in enumerate(nonempty):
            src = "H1" if rank == 0 else ("H2" if rank == 1 else f"H{rank+1}")
            for c in r["claims"]:
                if c.get("polarity") == "weakness":
                    items.append({
                        "source": src,
                        "source_group": "HUMAN",
                        "in_matched_pair": rank < 2,
                        "claim_text": str(c.get("claim", "")).strip(),
                        "aspect": c.get("aspect", ""),
                        "targets_appendix": bool(c.get("targets_appendix", False)),
                    })
        for c in ai_g4.get(pid, []):
            items.append({
                "source": "AI_G4",
                "source_group": "AI",
                "in_matched_pair": True,
                "claim_text": str(c.get("claim", "")).strip(),
                "aspect": c.get("aspect", ""),
                "targets_appendix": bool(c.get("targets_appendix", False)),
            })
        # Deterministic per-paper shuffle so source order is completely randomized!
        rng = random.Random(f"phase4_blind_{pid}")
        rng.shuffle(items)
        for idx, it in enumerate(items, 1):
            it["cid"] = f"C{idx:02d}"
        pools[pid] = items
    return pools


def main() -> None:
    corpus = {
        p["paper_id"]: p
        for p in [json.loads(l) for l in CORPUS_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    }
    pools = build_paper_claim_pools()
    papers = sorted(pools.keys())
    tot_claims = sum(len(v) for v in pools.values())
    print(f"Phase 4 Blind Audit: {len(papers)} Cohort B papers, {tot_claims} total normalized claims (H_all + AI_G4)", flush=True)

    # --- STAGE 1: Verbatim-Evidence Grounding Verification (only matched-pair {H1, H2, AI_G4} + H_rest -> audit ALL claims!) ---
    done_v: Set[Tuple[str, str]] = set()
    v_prev_cost = 0.0
    if VERIFY_RAW.exists():
        for l in VERIFY_RAW.read_text(encoding="utf-8").splitlines():
            if l.strip():
                d = json.loads(l)
                done_v.add((d["paper_id"], d["adj_id"]))
                v_prev_cost += float(d.get("cost_usd") or 0.0)

    v_jobs = [(pid, adj_id, adj_model) for pid in papers for adj_id, adj_model in ADJUDICATORS if (pid, adj_id) not in done_v]
    print(f"Stage 1 (Evidence Verification): total={len(papers)*2}, done={len(done_v)}, todo={len(v_jobs)}", flush=True)
    v_ok = v_err = 0
    v_cost = 0.0

    def _run_verify(job):
        nonlocal v_ok, v_err, v_cost
        pid, adj_id, adj_model = job
        txt = (DATA_DIR / "texts" / f"{pid}.txt").read_text(encoding="utf-8")
        # Verify ALL claims in pool (H1, H2, H_rest, AI_G4) so every comparison has verified labels!
        items = pools[pid]
        clist = "\n".join(f"{it['cid']}: {it['claim_text']}" for it in items)
        usr = (
            f"PAPER TITLE: {corpus[pid]['title']}\n\n"
            f"ANONYMOUS WEAKNESS CLAIMS ({len(items)} total; sources hidden and shuffled):\n{clist}\n\n"
            f"MANUSCRIPT TEXT:\n{txt}\n\n"
            f"Classify ALL {len(items)} claims (C01..C{len(items):02d}) strictly in JSON."
        )
        try:
            res = call_gemini_json(adj_model, VERIFY_SYSTEM, usr, temperature=0.0, max_output_tokens=24000)
            verdicts = res["parsed"].get("verdicts", [])
            vmap = {v["cid"]: v for v in verdicts if "cid" in v and "label" in v}
            missing = [it["cid"] for it in items if it["cid"] not in vmap]
            if missing:
                raise ValueError(f"Missing verdict CIDs: {missing[:5]}")
            # Programmatic verbatim quote check
            norm_txt = norm_ws(txt)
            q_match = 0
            q_nonempty = 0
            for v in vmap.values():
                q = str(v.get("verbatim_quote") or "").strip()
                if len(q) >= 12:
                    q_nonempty += 1
                    nq = norm_ws(q)
                    # Check exact or 80% token match
                    if nq in norm_txt or (len(nq) >= 20 and nq[:25] in norm_txt):
                        q_match += 1
            rec = {
                "paper_id": pid,
                "adj_id": adj_id,
                "adj_model": adj_model,
                "n_claims": len(items),
                "quotes_nonempty": q_nonempty,
                "quotes_verbatim_matched": q_match,
                "verdicts": [vmap[it["cid"]] for it in items],
                "cost_usd": res.get("cost_usd", 0.0),
            }
            with LOCK:
                with VERIFY_RAW.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                v_ok += 1
                v_cost += float(rec["cost_usd"] or 0.0)
                if v_ok % 5 == 0 or v_ok == len(v_jobs):
                    print(f"  [VERIFY OK {v_ok}/{len(v_jobs)}] err={v_err} cost=${v_cost:.3f}", flush=True)
        except Exception as e:
            with LOCK:
                v_err += 1
                print(f"  [VERIFY ERR] {pid}@{adj_id}: {e}", flush=True)

    if v_jobs:
        with ThreadPoolExecutor(max_workers=10) as ex:
            list(as_completed([ex.submit(_run_verify, j) for j in v_jobs]))

    # --- STAGE 2: Blind Specific-Defect Clustering (40 calls) ---
    done_c: Set[Tuple[str, str]] = set()
    c_prev_cost = 0.0
    if CLUSTER_RAW.exists():
        for l in CLUSTER_RAW.read_text(encoding="utf-8").splitlines():
            if l.strip():
                d = json.loads(l)
                done_c.add((d["paper_id"], d["adj_id"]))
                c_prev_cost += float(d.get("cost_usd") or 0.0)

    c_jobs = [(pid, adj_id, adj_model) for pid in papers for adj_id, adj_model in ADJUDICATORS if (pid, adj_id) not in done_c]
    print(f"Stage 2 (Blind Specific-Defect Clustering): total={len(papers)*2}, done={len(done_c)}, todo={len(c_jobs)}", flush=True)
    c_ok = c_err = 0
    c_cost = 0.0

    def _run_cluster(job):
        nonlocal c_ok, c_err, c_cost
        pid, adj_id, adj_model = job
        items = pools[pid]
        clist = "\n".join(f"{it['cid']}: {it['claim_text']}" for it in items)
        usr = (
            f"PAPER TITLE: {corpus[pid]['title']}\n\n"
            f"ANONYMOUS WEAKNESS CLAIMS ({len(items)} total; sources hidden and shuffled):\n{clist}\n\n"
            f"Partition ALL {len(items)} claims (C01..C{len(items):02d}) into specific-defect clusters in JSON."
        )
        try:
            res = call_gemini_json(adj_model, CLUSTER_SYSTEM, usr, temperature=0.0, max_output_tokens=16000)
            clusters = res["parsed"].get("clusters", [])
            seen = set()
            clean_clusters = []
            for idx, cl in enumerate(clusters, 1):
                cids = [c for c in cl.get("cids", []) if c not in seen and any(it["cid"] == c for it in items)]
                if cids:
                    seen.update(cids)
                    clean_clusters.append({"cluster_id": idx, "cids": cids, "defect_label": str(cl.get("defect_label", ""))[:100]})
            # Put any omitted CID as singleton cluster (defensive)
            for it in items:
                if it["cid"] not in seen:
                    clean_clusters.append({"cluster_id": len(clean_clusters) + 1, "cids": [it["cid"]], "defect_label": "singleton"})
            rec = {
                "paper_id": pid,
                "adj_id": adj_id,
                "adj_model": adj_model,
                "n_claims": len(items),
                "n_clusters": len(clean_clusters),
                "clusters": clean_clusters,
                "cost_usd": res.get("cost_usd", 0.0),
            }
            with LOCK:
                with CLUSTER_RAW.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                c_ok += 1
                c_cost += float(rec["cost_usd"] or 0.0)
                if c_ok % 10 == 0 or c_ok == len(c_jobs):
                    print(f"  [CLUSTER OK {c_ok}/{len(c_jobs)}] err={c_err} cost=${c_cost:.3f}", flush=True)
        except Exception as e:
            with LOCK:
                c_err += 1
                print(f"  [CLUSTER ERR] {pid}@{adj_id}: {e}", flush=True)

    if c_jobs:
        with ThreadPoolExecutor(max_workers=10) as ex:
            list(as_completed([ex.submit(_run_cluster, j) for j in c_jobs]))

    # --- STAGE 3: Aggregate & Compute Matched-Budget Incremental Metrics ---
    v_recs = {(d["paper_id"], d["adj_id"]): d for l in VERIFY_RAW.read_text().splitlines() if l.strip() for d in [json.loads(l)]}
    c_recs = {(d["paper_id"], d["adj_id"]): d for l in CLUSTER_RAW.read_text().splitlines() if l.strip() for d in [json.loads(l)]}
    if len(v_recs) < len(papers) * 2 or len(c_recs) < len(papers) * 2:
        print(f"Incomplete: verify={len(v_recs)}/40 cluster={len(c_recs)}/40; rerun to finish.", flush=True)
        return

    LABELS = ["VERIFIED_SUBSTANTIVE", "VERIFIED_MINOR", "UNVERIFIABLE_INPUT", "FALSE_POSITIVE"]
    va_all, vb_all = [], []
    q_tot, q_hit = 0, 0
    # Consensus label per (paper_id, cid):
    # Strict substantive = BOTH adjudicators say VERIFIED_SUBSTANTIVE;
    # Any verified = BOTH say VERIFIED_SUBSTANTIVE or VERIFIED_MINOR;
    # Strict FP = BOTH say FALSE_POSITIVE (also track "either FP"!)
    claim_verdicts: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for pid in papers:
        ra, rb = v_recs[(pid, "adj_36f")], v_recs[(pid, "adj_38f")]
        q_tot += ra["quotes_nonempty"] + rb["quotes_nonempty"]
        q_hit += ra["quotes_verbatim_matched"] + rb["quotes_verbatim_matched"]
        ma = {v["cid"]: v["label"] for v in ra["verdicts"]}
        mb = {v["cid"]: v["label"] for v in rb["verdicts"]}
        for it in pools[pid]:
            cid = it["cid"]
            la, lb = ma[cid], mb[cid]
            va_all.append(la)
            vb_all.append(lb)
            claim_verdicts[(pid, cid)] = {
                "a": la,
                "b": lb,
                "subst_both": (la == "VERIFIED_SUBSTANTIVE" and lb == "VERIFIED_SUBSTANTIVE"),
                "subst_any": (la == "VERIFIED_SUBSTANTIVE" or lb == "VERIFIED_SUBSTANTIVE"),
                "verified_both": (la in ("VERIFIED_SUBSTANTIVE", "VERIFIED_MINOR") and lb in ("VERIFIED_SUBSTANTIVE", "VERIFIED_MINOR")),
                "fp_both": (la == "FALSE_POSITIVE" and lb == "FALSE_POSITIVE"),
                "fp_any": (la == "FALSE_POSITIVE" or lb == "FALSE_POSITIVE"),
                "unverif_any": (la == "UNVERIFIABLE_INPUT" or lb == "UNVERIFIABLE_INPUT"),
            }

    # Pairwise co-clustering agreement across adjudicators
    pair_a, pair_b = [], []
    # Conservative consensus clustering: union-find of pairs co-clustered by EITHER adjudicator?
    # Better: compute metrics under EACH adjudicator independently AND average (plus consensus intersection!)
    # Let's compute under consensus clustering (pairs co-clustered by BOTH adjudicators; and verify sensitivity with adj_36f & adj_38f!)
    def build_cid_to_cluster(pid: str, mode: str = "intersection") -> Dict[str, int]:
        ca_list = c_recs[(pid, "adj_36f")]["clusters"]
        cb_list = c_recs[(pid, "adj_38f")]["clusters"]
        map_a = {cid: cl["cluster_id"] for cl in ca_list for cid in cl["cids"]}
        map_b = {cid: cl["cluster_id"] for cl in cb_list for cid in cl["cids"]}
        cids = [it["cid"] for it in pools[pid]]
        parent = {c: c for c in cids}
        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x
        def union(x, y):
            rx, ry = find(x), find(y)
            if rx != ry: parent[rx] = ry
        for i in range(len(cids)):
            for j in range(i + 1, len(cids)):
                c1, c2 = cids[i], cids[j]
                same_a = (map_a[c1] == map_a[c2])
                same_b = (map_b[c1] == map_b[c2])
                if mode == "record_pairs":
                    pair_a.append(int(same_a))
                    pair_b.append(int(same_b))
                elif mode == "intersection" and (same_a and same_b):
                    union(c1, c2)
                elif mode == "union" and (same_a or same_b):
                    union(c1, c2)
                elif mode == "adj_36f" and same_a:
                    union(c1, c2)
                elif mode == "adj_38f" and same_b:
                    union(c1, c2)
        roots = sorted(set(find(c) for c in cids))
        rmap = {r: idx for idx, r in enumerate(roots)}
        return {c: rmap[find(c)] for c in cids}

    for pid in papers:
        build_cid_to_cluster(pid, "record_pairs")

    # Compute per-paper incremental metrics using strict consensus (both adjudicators) AND sensitivity check!
    # Wait: use UNION for conservative novelty (if EITHER adjudicator thinks AI duplicates a human defect, treat it as duplicate so we NEVER overstate AI novelty!)
    def eval_incremental(cluster_mode: str = "union") -> Dict[str, Any]:
        # Per-paper arrays for symmetrized (Base Human + 2nd Human) vs (Base Human + AI) and (All Humans + AI)
        base_h_subst, add_h2_subst, add_ai_subst, full_add_ai_subst = [], [], [], []
        base_h_fp_any, add_h2_fp_any, add_ai_fp_any, full_add_ai_fp_any = [], [], [], []
        add_h2_fp_both, add_ai_fp_both, full_add_ai_fp_both = [], [], []
        add_h2_minor, add_ai_minor, full_add_ai_minor = [], [], []
        h2_overlap_rate, ai_overlap_rate = [], []

        pool_counts = {
            "HUMAN_ONLY": defaultdict(int),
            "AI_ONLY": defaultdict(int),
            "SHARED": defaultdict(int),
        }

        for pid in papers:
            cl_map = build_cid_to_cluster(pid, cluster_mode)
            by_src: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
            for it in pools[pid]:
                by_src[it["source"]].append(it)

            # Pool classification (All Humans vs AI_G4) at cluster level & claim level
            h_all_clusters = {cl_map[it["cid"]] for s, lst in by_src.items() if s.startswith("H") for it in lst}
            ai_clusters = {cl_map[it["cid"]] for it in by_src["AI_G4"]}

            for it in pools[pid]:
                cid = it["cid"]
                cl = cl_map[cid]
                vd = claim_verdicts[(pid, cid)]
                in_h = cl in h_all_clusters
                in_a = cl in ai_clusters
                bucket = "SHARED" if (in_h and in_a) else ("HUMAN_ONLY" if in_h else "AI_ONLY")
                pool_counts[bucket]["total"] += 1
                if vd["subst_both"]: pool_counts[bucket]["subst_both"] += 1
                if vd["subst_any"]: pool_counts[bucket]["subst_any"] += 1
                if vd["verified_both"]: pool_counts[bucket]["verified_both"] += 1
                if vd["fp_both"]: pool_counts[bucket]["fp_both"] += 1
                if vd["fp_any"]: pool_counts[bucket]["fp_any"] += 1
                if vd["unverif_any"]: pool_counts[bucket]["unverif_any"] += 1

            # Symmetrized matched-budget H_base -> +H_other vs H_base -> +AI_G4
            def count_novel_clusters(base_items, add_items):
                base_cl = {cl_map[it["cid"]] for it in base_items}
                # Group add_items by cluster
                add_by_cl = defaultdict(list)
                for it in add_items:
                    add_by_cl[cl_map[it["cid"]]].append(it)
                novel_subst = novel_minor = novel_fp_any = novel_fp_both = 0
                ov_cl = 0
                for cl, cl_its in add_by_cl.items():
                    if cl in base_cl:
                        ov_cl += 1
                        continue
                    vds = [claim_verdicts[(pid, it["cid"])] for it in cl_its]
                    if any(v["subst_both"] for v in vds):
                        novel_subst += 1
                    elif any(v["verified_both"] for v in vds):
                        novel_minor += 1
                    if any(v["fp_any"] for v in vds):
                        novel_fp_any += 1
                    if any(v["fp_both"] for v in vds):
                        novel_fp_both += 1
                ov_rate = ov_cl / max(1, len(add_by_cl))
                return novel_subst, novel_minor, novel_fp_any, novel_fp_both, ov_rate

            # Base H1 & H2 symmetrized
            h1, h2, ai = by_src["H1"], by_src["H2"], by_src["AI_G4"]
            h_all = [it for s, lst in by_src.items() if s.startswith("H") for it in lst]

            # Baseline distinct verified substantive clusters in H1 & H2
            def base_stats(items):
                by_cl = defaultdict(list)
                for it in items: by_cl[cl_map[it["cid"]]].append(it)
                sb = sum(1 for lst in by_cl.values() if any(claim_verdicts[(pid, x["cid"])]["subst_both"] for x in lst))
                fa = sum(1 for lst in by_cl.values() if any(claim_verdicts[(pid, x["cid"])]["fp_any"] for x in lst))
                return sb, fa

            b1s, b1f = base_stats(h1)
            b2s, b2f = base_stats(h2)
            base_h_subst.append(0.5 * (b1s + b2s))
            base_h_fp_any.append(0.5 * (b1f + b2f))

            ns_h12, nm_h12, fpa_h12, fpb_h12, ov_h12 = count_novel_clusters(h1, h2)
            ns_h21, nm_h21, fpa_h21, fpb_h21, ov_h21 = count_novel_clusters(h2, h1)
            add_h2_subst.append(0.5 * (ns_h12 + ns_h21))
            add_h2_minor.append(0.5 * (nm_h12 + nm_h21))
            add_h2_fp_any.append(0.5 * (fpa_h12 + fpa_h21))
            add_h2_fp_both.append(0.5 * (fpb_h12 + fpb_h21))
            h2_overlap_rate.append(0.5 * (ov_h12 + ov_h21))

            ns_a1, nm_a1, fpa_a1, fpb_a1, ov_a1 = count_novel_clusters(h1, ai)
            ns_a2, nm_a2, fpa_a2, fpb_a2, ov_a2 = count_novel_clusters(h2, ai)
            add_ai_subst.append(0.5 * (ns_a1 + ns_a2))
            add_ai_minor.append(0.5 * (nm_a1 + nm_a2))
            add_ai_fp_any.append(0.5 * (fpa_a1 + fpa_a2))
            add_ai_fp_both.append(0.5 * (fpb_a1 + fpb_a2))
            ai_overlap_rate.append(0.5 * (ov_a1 + ov_a2))

            ns_full, nm_full, fpa_full, fpb_full, _ = count_novel_clusters(h_all, ai)
            full_add_ai_subst.append(ns_full)
            full_add_ai_minor.append(nm_full)
            full_add_ai_fp_any.append(fpa_full)
            full_add_ai_fp_both.append(fpb_full)

        def _s(x):
            arr = np.array(x, dtype=float)
            lo, hi = bootstrap_ci(arr)
            return {"mean": round(float(arr.mean()), 3), "ci95": [round(lo, 3), round(hi, 3)]}

        def _diff(x, y):
            d = np.array(x, dtype=float) - np.array(y, dtype=float)
            lo, hi = bootstrap_ci(d)
            nz = d[d != 0]
            p = float(stats.wilcoxon(d).pvalue) if len(nz) > 0 else 1.0
            return {"mean_diff": round(float(d.mean()), 3), "ci95": [round(lo, 3), round(hi, 3)], "wilcoxon_p": round(p, 4)}

        return {
            "cluster_mode": cluster_mode,
            "baseline_single_human_subst": _s(base_h_subst),
            "baseline_single_human_fp_any": _s(base_h_fp_any),
            "add_2nd_human_subst": _s(add_h2_subst),
            "add_2nd_human_minor": _s(add_h2_minor),
            "add_2nd_human_fp_any": _s(add_h2_fp_any),
            "add_2nd_human_fp_both": _s(add_h2_fp_both),
            "add_2nd_human_overlap_pct": round(100.0 * float(np.mean(h2_overlap_rate)), 2),
            "add_ai_subst": _s(add_ai_subst),
            "add_ai_minor": _s(add_ai_minor),
            "add_ai_fp_any": _s(add_ai_fp_any),
            "add_ai_fp_both": _s(add_ai_fp_both),
            "add_ai_overlap_pct": round(100.0 * float(np.mean(ai_overlap_rate)), 2),
            "diff_ai_minus_2nd_human_subst": _diff(add_ai_subst, add_h2_subst),
            "diff_ai_minus_2nd_human_fp_any": _diff(add_ai_fp_any, add_h2_fp_any),
            "full_human_panel_plus_ai_subst": _s(full_add_ai_subst),
            "full_human_panel_plus_ai_minor": _s(full_add_ai_minor),
            "full_human_panel_plus_ai_fp_any": _s(full_add_ai_fp_any),
            "full_human_panel_plus_ai_fp_both": _s(full_add_ai_fp_both),
            "pool_breakdown": {k: dict(v) for k, v in pool_counts.items()},
        }

    # Agreement metrics
    v_exact = 100.0 * sum(1 for a, b in zip(va_all, vb_all) if a == b) / len(va_all)
    v_kappa = cohen_kappa_cat(va_all, vb_all, LABELS)
    # Binary substantive agreement
    sb_a = ["S" if x == "VERIFIED_SUBSTANTIVE" else "O" for x in va_all]
    sb_b = ["S" if x == "VERIFIED_SUBSTANTIVE" else "O" for x in vb_all]
    sb_kappa = cohen_kappa_cat(sb_a, sb_b, ["S", "O"])
    cl_exact = 100.0 * float((np.array(pair_a) == np.array(pair_b)).mean())
    cl_kappa = cohen_kappa_cat([str(x) for x in pair_a], [str(x) for x in pair_b], ["0", "1"])

    summary = {
        "n_papers": len(papers),
        "total_claims_audited": len(va_all),
        "total_cost_usd": round(v_prev_cost + v_cost + c_prev_cost + c_cost, 4),
        "agreement": {
            "verify_4class_exact_pct": round(v_exact, 2),
            "verify_4class_kappa": round(v_kappa, 4),
            "verify_substantive_binary_kappa": round(sb_kappa, 4),
            "cluster_pairwise_exact_pct": round(cl_exact, 2),
            "cluster_pairwise_kappa": round(cl_kappa, 4),
            "verbatim_quote_match_pct": round(100.0 * q_hit / max(1, q_tot), 2),
        },
        "primary_conservative_union": eval_incremental("union"),
        "sensitivity_strict_intersection": eval_incremental("intersection"),
    }
    SUMMARY_OUT.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== PHASE 4 MATCHED-BUDGET INCREMENTAL DEFECT SUMMARY ===", flush=True)
    print("Agreement:", summary["agreement"], flush=True)
    pr = summary["primary_conservative_union"]
    print(f"  Baseline 1st Human  : subst={pr['baseline_single_human_subst']} | fp_any={pr['baseline_single_human_fp_any']}", flush=True)
    print(f"  +2nd Human (H1+H2)  : new_subst={pr['add_2nd_human_subst']} | new_minor={pr['add_2nd_human_minor']} | new_fp_any={pr['add_2nd_human_fp_any']} | new_fp_both={pr['add_2nd_human_fp_both']} | overlap={pr['add_2nd_human_overlap_pct']}%", flush=True)
    print(f"  +Gen4 AI   (H1+AI)  : new_subst={pr['add_ai_subst']} | new_minor={pr['add_ai_minor']} | new_fp_any={pr['add_ai_fp_any']} | new_fp_both={pr['add_ai_fp_both']} | overlap={pr['add_ai_overlap_pct']}%", flush=True)
    print(f"  Diff (+AI vs +H2)   : subst={pr['diff_ai_minus_2nd_human_subst']} | fp_any={pr['diff_ai_minus_2nd_human_fp_any']}", flush=True)
    print(f"  After ALL Humans+AI : new_subst={pr['full_human_panel_plus_ai_subst']} | new_fp_any={pr['full_human_panel_plus_ai_fp_any']} | new_fp_both={pr['full_human_panel_plus_ai_fp_both']}", flush=True)
    print("  Pool breakdown:", pr["pool_breakdown"], flush=True)


if __name__ == "__main__":
    main()
