from __future__ import annotations

import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import DATA_DIR, TEXTS_DIR
from text_utils import (
    download_pdf,
    extract_pdf_text,
    norm_title,
    search_arxiv_by_title,
    truncate_paper_text,
)

OUT_PATH = DATA_DIR / "cohort_b.jsonl"
TARGET_B1 = 10
TARGET_B2 = 10

HF_B1 = "https://datasets-server.huggingface.co/rows?dataset=pawin205/iclr-2017-2020-peer-review-with-thinking-trace&config=default&split=train"
HF_B2 = "https://datasets-server.huggingface.co/rows?dataset=smallari/openreview-iclr-peer-reviews&config=default&split=raw"


def collect_b1(existing: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    b1 = [x for x in existing if x["subcohort"] == "iclr_pre_chatgpt"]
    if len(b1) >= TARGET_B1:
        return b1
    seen_titles = {norm_title(x["title"]) for x in b1}
    by_year: Dict[str, int] = defaultdict(int)
    for x in b1:
        by_year[x["published"]] += 1

    # Sample spread offsets across all 16,825 rows to cover 2017-2020
    offsets = [5000, 7500, 10500, 12500, 14500, 16000, 0, 500, 2000]
    for off in offsets:
        if len(b1) >= TARGET_B1:
            break
        r = requests.get(f"{HF_B1}&offset={off}&length=15", timeout=30)
        if r.status_code != 200:
            continue
        rows = r.json().get("rows") or []
        for item in rows:
            if len(b1) >= TARGET_B1:
                break
            row = item["row"]
            title = (row.get("title") or "").strip()
            nt = norm_title(title)
            if not nt or nt in seen_titles:
                continue
            src = (row.get("source") or "iclr_pre").lower()
            if by_year[src] >= 3:
                continue
            ft = (row.get("full_text") or "").strip()
            refs = [x.strip() for x in (row.get("reference_reviews") or []) if isinstance(x, str) and len(x.strip()) > 200]
            if len(ft) < 15000 or len(refs) < 3:
                continue

            norm_text, raw_len, truncated = truncate_paper_text(ft)
            idx = len(b1) + 1
            paper_id = f"B1_{idx:02d}_{src}"
            (TEXTS_DIR / f"{paper_id}.txt").write_text(norm_text, encoding="utf-8")
            rec = {
                "paper_id": paper_id,
                "cohort": "B_iclr_human_text",
                "subcohort": "iclr_pre_chatgpt",
                "source_id": f"{src}_{off}_{item['row_idx']}",
                "arxiv_id": None,
                "title": title,
                "abstract": (row.get("abstract") or "").strip(),
                "primary_area": src,
                "published": src,
                "pages": None,
                "raw_char_len": raw_len,
                "char_len": len(norm_text),
                "truncated": truncated,
                "has_appendix": bool(re.search(r"\bappendix\b", ft, re.I)),
                "human_ratings": [],
                "human_rating_avg": None,
                "human_rating_std": None,
                "human_decision": None,
                "human_reviews": [{"raw_text": txt} for txt in refs[:4]],
            }
            b1.append(rec)
            seen_titles.add(nt)
            by_year[src] += 1
            with OUT_PATH.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(f"[B1 {len(b1)}/{TARGET_B1}] {paper_id} | n_rev={len(rec['human_reviews'])} | {title[:55]}")
        time.sleep(0.4)
    return b1


def collect_b2(existing: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    b2 = [x for x in existing if x["subcohort"] == "iclr2025_structured"]
    if len(b2) >= TARGET_B2:
        return b2
    seen_ids = {x["source_id"] for x in b2}
    n_acc = sum(1 for x in b2 if "accept" in (x.get("human_decision") or "").lower())
    n_rej = sum(1 for x in b2 if "reject" in (x.get("human_decision") or "").lower())

    # ICLR 2025 entries sit near tail of the 19,076-row dataset
    offsets = [18000, 18050, 18150, 18250, 18400, 18600, 18800, 17500, 17700, 17900, 17000, 17200]
    for off in offsets:
        if len(b2) >= TARGET_B2:
            break
        try:
            r = requests.get(f"{HF_B2}&offset={off}&length=15", timeout=30)
        except Exception as e:
            print(f"  Warn B2 off={off}: {e}", flush=True)
            time.sleep(1.0)
            continue
        if r.status_code != 200:
            print(f"  Warn B2 off={off}: HTTP {r.status_code}", flush=True)
            continue
        for item in r.json().get("rows") or []:
            if len(b2) >= TARGET_B2:
                break
            row = item["row"]
            if str(row.get("year")) != "2025":
                continue
            pid = str(row.get("paper_id") or "")
            if not pid or pid in seen_ids:
                continue
            dec = str(row.get("decision") or "")
            is_acc = "accept" in dec.lower()
            is_rej = "reject" in dec.lower()
            if not (is_acc or is_rej):
                continue
            if is_acc and n_acc >= 5:
                continue
            if is_rej and n_rej >= 5:
                continue
            revs = row.get("reviews") or []
            if len(revs) < 3:
                continue

            title = (row.get("title") or "").strip()
            ax = search_arxiv_by_title(title, delay=0.15)
            if not ax:
                continue
            pdf_path = download_pdf(ax["arxiv_id"], delay=0.35)
            if not pdf_path:
                continue
            try:
                full_text, pages, has_appendix = extract_pdf_text(pdf_path)
            except Exception:
                continue
            if pages < 6 or pages > 50 or len(full_text) < 12000:
                continue

            norm_text, raw_len, truncated = truncate_paper_text(full_text)
            ratings = []
            cleaned_revs = []
            for rv in revs[:4]:
                m = re.search(r"(\d+(?:\.\d+)?)", str(rv.get("rating") or ""))
                if m:
                    ratings.append(float(m.group(1)))
                cleaned_revs.append({
                    "rating": rv.get("rating"),
                    "confidence": rv.get("confidence"),
                    "summary": rv.get("summary") or "",
                    "strengths": rv.get("strengths") or "",
                    "weaknesses": rv.get("weaknesses") or "",
                    "questions": rv.get("questions") or "",
                })
            idx = len(b2) + 1
            paper_id = f"B2_{idx:02d}_{pid}"
            (TEXTS_DIR / f"{paper_id}.txt").write_text(norm_text, encoding="utf-8")
            rec = {
                "paper_id": paper_id,
                "cohort": "B_iclr_human_text",
                "subcohort": "iclr2025_structured",
                "source_id": pid,
                "arxiv_id": ax["arxiv_id"],
                "title": title,
                "abstract": (row.get("abstract") or "").strip(),
                "primary_area": "iclr2025",
                "published": ax["published"],
                "pages": pages,
                "raw_char_len": raw_len,
                "char_len": len(norm_text),
                "truncated": truncated,
                "has_appendix": has_appendix,
                "human_ratings": ratings,
                "human_rating_avg": sum(ratings) / len(ratings) if ratings else None,
                "human_rating_std": None,
                "human_decision": dec,
                "human_reviews": cleaned_revs,
            }
            b2.append(rec)
            seen_ids.add(pid)
            if is_acc:
                n_acc += 1
            else:
                n_rej += 1
            with OUT_PATH.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(f"[B2 {len(b2)}/{TARGET_B2}] {paper_id} | {dec} | OA={rec['human_rating_avg']} | arXiv:{ax['arxiv_id']}")
        time.sleep(0.4)
    return b2


def main() -> None:
    existing = []
    if OUT_PATH.exists():
        existing = [json.loads(l) for l in OUT_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    b1 = collect_b1(existing)
    existing = [json.loads(l) for l in OUT_PATH.read_text(encoding="utf-8").splitlines() if l.strip()] if OUT_PATH.exists() else []
    b2 = collect_b2(existing)
    print(f"Done Cohort B: B1={len(b1)}/{TARGET_B1}, B2={len(b2)}/{TARGET_B2}")


if __name__ == "__main__":
    main()
