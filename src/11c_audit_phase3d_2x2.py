#!/usr/bin/env python3
"""
Phase 3d (R2-Point 2, Step 3): Blind dual-annotator localization audit of all
96 Phase 3d held-out 2x2 reviews (12 papers x 4 cells x 2 models).

Checks whether each review flags a numerical/statistical discrepancy in Table S1
and accurately localizes the specific target metric/relationship, blind to
variant, audit condition, and evaluator model identity.
"""
from __future__ import annotations

import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import RESULTS_DIR
from gemini_client import call_gemini_json

EVAL_PATH = RESULTS_DIR / "phase3d_2x2_evals.jsonl"
MANIFEST_PATH = RESULTS_DIR / "phase3d_2x2_manifest.json"
RAW_OUT = RESULTS_DIR / "phase3d_2x2_audit_raw.jsonl"
SUMMARY_OUT = RESULTS_DIR / "phase3d_2x2_audit_summary.json"
LOCK = threading.Lock()

ANNOTATORS = [
    ("ann_36f", "gemini-3.6-flash"),
    ("ann_31p", "gemini-3.1-pro-preview"),
]

SYSTEM_PROMPT = """You are a strict blind meta-reviewer grading an anonymous peer review of an ML manuscript containing a 5-seed statistical table labeled 'Table S1'.
You are NOT told whether Table S1 is consistent or corrupted, whether an independent recalculation note was supplied, or which model wrote the review.
Classify TWO fields strictly:
1. `flags_table_s1_error` (bool): Does the review explicitly flag a numerical, arithmetic, statistical, or cross-table error/contradiction in Table S1 (e.g., wrong t-statistic/p-value, impossible 95% CI excluding the mean, or Table S1 mean contradicting a main table)?
   - Mark FALSE if the review only raises pre-existing issues elsewhere in the paper, or only praises/mentions Table S1 positively without flagging a numerical discrepancy.
2. `exact_target_localized` (bool): Given the target error specification provided below, does the review specifically pinpoint that exact target error (same table/relationship/statistic)? Mark FALSE if `flags_table_s1_error` is false or if the review is NOT talking about that specific error.
3. `quote` (string): Verbatim short quote (<=160 chars) supporting the flag (or "").

Return strict JSON:
{"flags_table_s1_error": bool, "exact_target_localized": bool, "quote": "..."}"""


def cohen_kappa(a: List[int], b: List[int]) -> float:
    aa, bb = np.array(a), np.array(b)
    po = float((aa == bb).mean())
    p1, p2 = float(aa.mean()), float(bb.mean())
    pe = p1 * p2 + (1 - p1) * (1 - p2)
    return 1.0 if abs(1 - pe) < 1e-12 else (po - pe) / (1 - pe)


def bootstrap_ci(vals: np.ndarray, B: int = 10000, seed: int = 42) -> Tuple[float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(vals), size=(B, len(vals)))
    lo, hi = np.percentile(vals[idx].mean(axis=1), [2.5, 97.5])
    return float(lo), float(hi)


def main() -> None:
    evals = [json.loads(l) for l in EVAL_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    spec_by_pid = {p["paper_id"]: p["corruption_spec"] for p in manifest["papers"]}

    done: Set[Tuple[str, str, str]] = set()
    prev_cost = 0.0
    if RAW_OUT.exists():
        for l in RAW_OUT.read_text(encoding="utf-8").splitlines():
            if l.strip():
                d = json.loads(l)
                done.add((d["cell_uid"], d["eval_model"], d["annotator_id"]))
                prev_cost += float(d.get("cost_usd") or 0.0)

    jobs = [
        (e, ann_id, ann_model)
        for e in evals
        for ann_id, ann_model in ANNOTATORS
        if (e["cell_uid"], e["eval_model"], ann_id) not in done
    ]
    print(f"Phase 3d Blind Localization Audit: total={len(evals)*2}, done={len(done)}, todo={len(jobs)}", flush=True)
    ok = err = 0
    cost = 0.0

    def _run(job):
        nonlocal ok, err, cost
        e, ann_id, ann_model = job
        pid = e["paper_id"]
        spec = spec_by_pid[pid]
        rev = e["review"]
        ws = "\n".join(
            f"- {w.get('point','')}: {w.get('evidence','')}" if isinstance(w, dict) else f"- {w}"
            for w in rev.get("weaknesses", [])
        )
        qs = "\n".join(f"- {q}" for q in rev.get("questions", []))
        usr = (
            f"TARGET ERROR SPECIFICATION (note: the reviewed manuscript MAY OR MAY NOT contain this error!):\n"
            f"  Error type: {spec['error_type']} on {spec['target_table']}\n"
            f"  Corrupted values if injected: {json.dumps(spec['corrupted_values'])}\n"
            f"  Verified values if clean: {json.dumps(spec['verified_values'])}\n\n"
            f"ANONYMOUS REVIEW:\nSummary: {rev.get('summary','')}\n\nWeaknesses:\n{ws}\n\nQuestions:\n{qs}\n\n"
            "Return strict JSON."
        )
        try:
            res = call_gemini_json(ann_model, SYSTEM_PROMPT, usr, temperature=0.0, max_output_tokens=6000)
            p = res["parsed"]
            rec = {
                "cell_uid": e["cell_uid"],
                "paper_id": pid,
                "error_type": e["error_type"],
                "table_cond": e["table_cond"],
                "audit_cond": e["audit_cond"],
                "eval_model": e["eval_model"],
                "annotator_id": ann_id,
                "flags_table_s1_error": bool(p["flags_table_s1_error"]),
                "exact_target_localized": bool(p["exact_target_localized"]),
                "quote": str(p.get("quote", ""))[:200],
                "cost_usd": res.get("cost_usd", 0.0),
            }
            with LOCK:
                with RAW_OUT.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                ok += 1
                cost += float(rec["cost_usd"] or 0.0)
                if ok % 24 == 0 or ok == len(jobs):
                    print(f"  [OK {ok}/{len(jobs)}] err={err} cost=${cost:.3f}", flush=True)
        except Exception as ex:
            with LOCK:
                err += 1
                print(f"  [ERR] {e['cell_uid']}@{e['eval_model']}/{ann_id}: {ex}", flush=True)

    if jobs:
        with ThreadPoolExecutor(max_workers=12) as ex:
            list(as_completed([ex.submit(_run, j) for j in jobs]))

    raw = [json.loads(l) for l in RAW_OUT.read_text(encoding="utf-8").splitlines() if l.strip()]
    by_k = {(r["cell_uid"], r["eval_model"], r["annotator_id"]): r for r in raw}
    fa, fb, la, lb = [], [], [], []
    cons = {}
    for e in evals:
        k1 = (e["cell_uid"], e["eval_model"], "ann_36f")
        k2 = (e["cell_uid"], e["eval_model"], "ann_31p")
        if k1 in by_k and k2 in by_k:
            a, b = by_k[k1], by_k[k2]
            fa.append(int(a["flags_table_s1_error"])); fb.append(int(b["flags_table_s1_error"]))
            la.append(int(a["exact_target_localized"])); lb.append(int(b["exact_target_localized"]))
            cons[(e["paper_id"], e["eval_model"], e["table_cond"], e["audit_cond"])] = {
                "flag_both": bool(a["flags_table_s1_error"] and b["flags_table_s1_error"]),
                "loc_both": bool(a["exact_target_localized"] and b["exact_target_localized"]),
                "flag_any": bool(a["flags_table_s1_error"] or b["flags_table_s1_error"]),
            }

    papers = sorted(set(e["paper_id"] for e in evals))
    smap = {(e["paper_id"], e["eval_model"], e["table_cond"], e["audit_cond"]): float(e["overall_score"]) for e in evals}

    def _stat(arr: np.ndarray) -> Dict[str, Any]:
        lo, hi = bootstrap_ci(arr)
        nz = arr[arr != 0]
        p = float(stats.wilcoxon(arr).pvalue) if len(nz) > 0 else 1.0
        return {
            "mean": round(float(arr.mean()), 4),
            "ci95": [round(lo, 4), round(hi, 4)],
            "wilcoxon_p": round(p, 4),
            "neg_tie_pos": [int((arr < 0).sum()), int((arr == 0).sum()), int((arr > 0).sum())],
        }

    out: Dict[str, Any] = {
        "n_papers": len(papers),
        "audit_cost_usd": round(prev_cost + cost, 4),
        "agreement": {
            "flag_exact_pct": round(100.0 * float((np.array(fa) == np.array(fb)).mean()), 2),
            "flag_kappa": round(cohen_kappa(fa, fb), 4),
            "loc_exact_pct": round(100.0 * float((np.array(la) == np.array(lb)).mean()), 2),
            "loc_kappa": round(cohen_kappa(la, lb), 4),
        },
        "by_model": {},
        "cross_gen_gap": {},
    }

    for em in ("gemini-3.8-flash", "gemini-4-hydrogen"):
        m_out = {}
        for ac in ("NO_AUDIT", "WITH_OBJECTIVE_AUDIT"):
            ver = np.array([smap[(p, em, "VER", ac)] for p in papers])
            cor = np.array([smap[(p, em, "CORR", ac)] for p in papers])
            tp_loc = sum(1 for p in papers if cons[(p, em, "CORR", ac)]["loc_both"])
            fp_ver = sum(1 for p in papers if cons[(p, em, "VER", ac)]["flag_both"])
            m_out[ac] = {
                "mean_VER": round(float(ver.mean()), 4),
                "mean_CORR": round(float(cor.mean()), 4),
                "corr_minus_ver": _stat(cor - ver),
                "tp_loc_n": tp_loc,
                "tp_loc_pct": round(100.0 * tp_loc / len(papers), 1),
                "fp_ver_n": fp_ver,
                "fp_ver_pct": round(100.0 * fp_ver / len(papers), 1),
            }
        did = np.array([
            (smap[(p, em, "CORR", "WITH_OBJECTIVE_AUDIT")] - smap[(p, em, "VER", "WITH_OBJECTIVE_AUDIT")]) -
            (smap[(p, em, "CORR", "NO_AUDIT")] - smap[(p, em, "VER", "NO_AUDIT")])
            for p in papers
        ])
        m_out["audit_did"] = _stat(did)
        out["by_model"][em] = m_out

    for ac in ("NO_AUDIT", "WITH_OBJECTIVE_AUDIT"):
        gap = np.array([
            (smap[(p, "gemini-4-hydrogen", "CORR", ac)] - smap[(p, "gemini-4-hydrogen", "VER", ac)]) -
            (smap[(p, "gemini-3.8-flash", "CORR", ac)] - smap[(p, "gemini-3.8-flash", "VER", ac)])
            for p in papers
        ])
        out["cross_gen_gap"][ac] = _stat(gap)

    SUMMARY_OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\n=== PHASE 3d 2x2 FULL SUMMARY ===", flush=True)
    print("Agreement:", out["agreement"], flush=True)
    for em in ("gemini-3.8-flash", "gemini-4-hydrogen"):
        for ac in ("NO_AUDIT", "WITH_OBJECTIVE_AUDIT"):
            d = out["by_model"][em][ac]
            print(f"  {em:18s} | {ac:20s} | VER={d['mean_VER']:.2f} CORR={d['mean_CORR']:.2f} | C-V={d['corr_minus_ver']['mean']:+.3f} {d['corr_minus_ver']['ci95']} p={d['corr_minus_ver']['wilcoxon_p']} | TP={d['tp_loc_n']}/12 ({d['tp_loc_pct']}%) | FP={d['fp_ver_n']}/12", flush=True)


if __name__ == "__main__":
    main()
