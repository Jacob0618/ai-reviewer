from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Set

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import CORPUS_PATH, RESULTS_DIR
from gemini_client import call_gemini_json

REVIEWS_PATH = RESULTS_DIR / "reviews_phase1.jsonl"
CLAIMS_AI_PATH = RESULTS_DIR / "claims_ai.jsonl"
CLAIMS_HUMAN_PATH = RESULTS_DIR / "claims_human.jsonl"
EXTRACTOR_MODEL = "gemini-3.6-flash"
LOCK = threading.Lock()

ASPECTS = [
    "novelty_conceptual",
    "novelty_incremental",
    "theory_rigor",
    "method_clarity",
    "experimental_design",
    "baselines_fairness",
    "ablations_mechanism",
    "scale_generalization",
    "statistical_rigor",
    "efficiency_compute",
    "writing_structure",
    "related_work",
    "limitations_ethics",
    "reproducibility_code",
    "empirical_gains",
    "overclaiming_scope",
]

SYSTEM_PROMPT = f"""You are a precise scientific peer-review annotator.
Decompose the given peer review into atomic evaluative claims (each representing one distinct strength or weakness).
Return ONLY a valid JSON object with key "claims": a list of objects, each having:
- "aspect": strictly one of {json.dumps(ASPECTS)}
- "polarity": strictly "strength" or "weakness"
- "severity": strictly "high", "medium", or "low"
- "evidence_type": strictly one of:
    "verbatim_grounded" (cites a specific section, equation, table, figure, metric value, or theorem),
    "specific_contextual" (addresses a specific technical component of this paper without explicit citation),
    "generic_template" (boilerplate critique/praise applicable to almost any paper, e.g., 'test on larger models')
- "targets_appendix": boolean (true if the claim mentions or relies on appendix/supplementary material)
- "claim": concise 1-sentence canonical English summary (8-22 words)
Keep claims faithful to the review without inventing points. Aim for 5-14 atomic claims per review."""


def format_ai_review(rec: Dict[str, Any]) -> str:
    rv = rec["review"]
    lines = [f"Summary: {rv.get('summary', '')}", "Strengths:"]
    for s in rv.get("strengths") or []:
        if isinstance(s, dict):
            lines.append(f"- {s.get('point', '')} [Evidence: {s.get('evidence', '')}; Impact: {s.get('impact', '')}]")
        else:
            lines.append(f"- {s}")
    lines.append("Weaknesses:")
    for w in rv.get("weaknesses") or []:
        if isinstance(w, dict):
            lines.append(f"- {w.get('point', '')} [Evidence: {w.get('evidence', '')}; Severity: {w.get('severity', '')}]")
        else:
            lines.append(f"- {w}")
    return "\n".join(lines)


def format_human_review(hr: Dict[str, Any]) -> str:
    if "raw_text" in hr:
        return str(hr["raw_text"])[:10000]
    parts = []
    for k in ("summary", "strengths", "weaknesses", "questions"):
        v = hr.get(k)
        if v:
            parts.append(f"{k.upper()}:\n{v}")
    return "\n\n".join(parts)[:10000]


def clean_claims(raw_claims: Any) -> List[Dict[str, Any]]:
    valid_aspects = set(ASPECTS)
    out = []
    for c in (raw_claims if isinstance(raw_claims, list) else []):
        if not isinstance(c, dict):
            continue
        asp = str(c.get("aspect") or "").strip()
        pol = str(c.get("polarity") or "").strip().lower()
        if asp not in valid_aspects or pol not in ("strength", "weakness"):
            continue
        sev = str(c.get("severity") or "medium").strip().lower()
        if sev not in ("high", "medium", "low"):
            sev = "medium"
        ev = str(c.get("evidence_type") or "specific_contextual").strip().lower()
        if ev not in ("verbatim_grounded", "specific_contextual", "generic_template"):
            ev = "specific_contextual"
        out.append({
            "aspect": asp,
            "polarity": pol,
            "severity": sev,
            "evidence_type": ev,
            "targets_appendix": bool(c.get("targets_appendix")),
            "claim": str(c.get("claim") or "").strip()[:240],
        })
    return out


def load_done(path: Path) -> Set[str]:
    done: Set[str] = set()
    if path.exists():
        for l in path.read_text(encoding="utf-8").splitlines():
            if l.strip():
                done.add(json.loads(l)["review_uid"])
    return done


def process_jobs(jobs: List[Dict[str, Any]], out_path: Path, workers: int) -> None:
    done = load_done(out_path)
    todo = [j for j in jobs if j["review_uid"] not in done]
    print(f"Claim Mining ({out_path.name}): total={len(jobs)}, done={len(jobs)-len(todo)}, todo={len(todo)}", flush=True)
    if not todo:
        return

    ok = 0
    err = 0
    cost = 0.0

    def _run(job: Dict[str, Any]) -> None:
        nonlocal ok, err, cost
        try:
            res = call_gemini_json(
                model_id=EXTRACTOR_MODEL,
                system_prompt=SYSTEM_PROMPT,
                user_prompt=f"PEER REVIEW TEXT:\n{job['text']}",
                temperature=0.0,
                max_output_tokens=4096,
            )
            claims = clean_claims(res["parsed"].get("claims"))
            rec = {k: v for k, v in job.items() if k != "text"}
            rec["extractor_model"] = res["model_version"]
            rec["cost_usd"] = res["cost_usd"]
            rec["claims"] = claims
            with LOCK:
                with out_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                ok += 1
                cost += res["cost_usd"]
                if ok % 25 == 0 or ok == len(todo):
                    print(f"  [{out_path.name}] {ok}/{len(todo)} ok, {err} err | cost=${cost:.4f}", flush=True)
        except Exception as e:
            with LOCK:
                err += 1
                print(f"  ERROR {job['review_uid']}: {str(e)[:120]}", flush=True)

    with ThreadPoolExecutor(max_workers=workers) as ex:
        for fut in as_completed([ex.submit(_run, j) for j in todo]):
            fut.result()
    print(f"Finished {out_path.name}: ok={ok}, err={err}, cost=${cost:.4f}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--human-only", action="store_true")
    args = ap.parse_args()

    # 1. Human reviews from Cohort B
    corpus = [json.loads(l) for l in CORPUS_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    human_jobs = []
    for p in corpus:
        for i, hr in enumerate(p.get("human_reviews") or []):
            txt = format_human_review(hr)
            if len(txt) < 100:
                continue
            human_jobs.append({
                "review_uid": f"H|{p['paper_id']}|r{i+1}",
                "paper_id": p["paper_id"],
                "cohort": p["cohort"],
                "subcohort": p["subcohort"],
                "reviewer_idx": i + 1,
                "human_decision": p.get("human_decision"),
                "text": txt,
            })
    process_jobs(human_jobs, CLAIMS_HUMAN_PATH, workers=args.workers)

    if args.human_only or not REVIEWS_PATH.exists():
        return

    # 2. AI reviews from Phase 1
    ai_jobs = []
    for l in REVIEWS_PATH.read_text(encoding="utf-8").splitlines():
        if not l.strip():
            continue
        r = json.loads(l)
        ai_jobs.append({
            "review_uid": f"AI|{r['paper_id']}|{r['model_id']}|{r['prompt_id']}",
            "paper_id": r["paper_id"],
            "cohort": r["cohort"],
            "subcohort": r["subcohort"],
            "model_id": r["model_id"],
            "model_label": r["model_label"],
            "model_gen": r["model_gen"],
            "model_thinking": r["model_thinking"],
            "prompt_id": r["prompt_id"],
            "overall_score": r["review"].get("overall_score"),
            "text": format_ai_review(r),
        })
    process_jobs(ai_jobs, CLAIMS_AI_PATH, workers=args.workers)


if __name__ == "__main__":
    main()
