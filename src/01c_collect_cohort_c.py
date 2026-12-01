from __future__ import annotations

import html
import json
import re
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, List

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import CORPUS_PATH, DATA_DIR, TEXTS_DIR
from text_utils import (
    HEADERS,
    download_pdf,
    extract_pdf_text,
    norm_title,
    truncate_paper_text,
)

OUT_PATH = DATA_DIR / "cohort_c.jsonl"
TARGET_N = 10
CATS = ["cs.LG", "cs.CL", "cs.CV", "cs.AI"]


def fetch_fresh_arxiv_rss(cat: str) -> List[Dict[str, Any]]:
    url = f"https://arxiv.org/list/{cat}/recent?skip=0&show=100"
    r = requests.get(url, headers=HEADERS, timeout=25)
    if r.status_code != 200:
        return []
    pair_re = re.compile(
        r'href\s*=\s*"/abs/(2611\.\d{4,5})".*?Title:</span>\s*(.*?)\s*</div>',
        re.S | re.I,
    )
    out = []
    seen = set()
    for arxiv_id, raw_t in pair_re.findall(r.text):
        if arxiv_id in seen:
            continue
        seen.add(arxiv_id)
        title = re.sub(r"<[^>]+>", " ", raw_t)
        title = re.sub(r"\s+", " ", html.unescape(title)).strip()
        if re.search(r"\b(survey|review|tutorial|position paper|editorial)\b", title, re.I):
            continue
        out.append({"arxiv_id": arxiv_id, "title": title, "published": "2026-11", "abstract": "", "cat": cat})
    return out


def collect_c() -> List[Dict[str, Any]]:
    existing = []
    if OUT_PATH.exists():
        existing = [json.loads(l) for l in OUT_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    if len(existing) >= TARGET_N:
        print(f"Cohort C already complete ({len(existing)} papers).", flush=True)
        return existing

    used_ids = {x.get("arxiv_id") for x in existing if x.get("arxiv_id")}
    used_titles = {norm_title(x["title"]) for x in existing}
    for p in (DATA_DIR / "cohort_a.jsonl", DATA_DIR / "cohort_b.jsonl"):
        if p.exists():
            for l in p.read_text(encoding="utf-8").splitlines():
                if l.strip():
                    d = json.loads(l)
                    if d.get("arxiv_id"):
                        used_ids.add(d["arxiv_id"])
                    used_titles.add(norm_title(d.get("title", "")))

    quotas = {"cs.LG": 3, "cs.CL": 3, "cs.CV": 2, "cs.AI": 2}
    counts = {c: sum(1 for x in existing if x.get("primary_area") == c) for c in CATS}
    collected = list(existing)

    for cat in CATS:
        if counts[cat] >= quotas[cat]:
            continue
        cands = fetch_fresh_arxiv_rss(cat)
        print(f"RSS {cat}: {len(cands)} fresh 2611.* candidates", flush=True)
        time.sleep(0.3)
        for c in cands:
            if counts[cat] >= quotas[cat] or len(collected) >= TARGET_N:
                break
            if c["arxiv_id"] in used_ids or norm_title(c["title"]) in used_titles:
                continue
            pdf_path = download_pdf(c["arxiv_id"], delay=0.45)
            if not pdf_path:
                continue
            try:
                full_text, pages, has_appendix = extract_pdf_text(pdf_path)
            except Exception:
                continue
            if pages < 8 or pages > 32 or len(full_text) < 15000:
                continue

            norm_text, raw_len, truncated = truncate_paper_text(full_text)
            paper_id = f"C_{len(collected) + 1:02d}_{c['arxiv_id'].replace('.', '_')}"
            (TEXTS_DIR / f"{paper_id}.txt").write_text(norm_text, encoding="utf-8")
            rec = {
                "paper_id": paper_id,
                "cohort": "C_arxiv_fresh_202611",
                "subcohort": f"arxiv_{cat}",
                "source_id": c["arxiv_id"],
                "arxiv_id": c["arxiv_id"],
                "title": c["title"],
                "abstract": c["abstract"],
                "primary_area": cat,
                "published": "2026-11",
                "pages": pages,
                "raw_char_len": raw_len,
                "char_len": len(norm_text),
                "truncated": truncated,
                "has_appendix": has_appendix,
                "human_ratings": [],
                "human_rating_avg": None,
                "human_rating_std": None,
                "human_decision": None,
                "human_reviews": [],
            }
            collected.append(rec)
            used_ids.add(c["arxiv_id"])
            used_titles.add(norm_title(c["title"]))
            counts[cat] += 1
            with OUT_PATH.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(f"[C {len(collected)}/{TARGET_N}] {paper_id} | {cat} | ({pages}p) | {c['title'][:50]}", flush=True)
    print(f"Done Cohort C: {len(collected)}/{TARGET_N}", flush=True)
    return collected


def merge_corpus() -> None:
    all_recs = []
    for fn in ("cohort_a.jsonl", "cohort_b.jsonl", "cohort_c.jsonl"):
        p = DATA_DIR / fn
        if p.exists():
            for l in p.read_text(encoding="utf-8").splitlines():
                if l.strip():
                    all_recs.append(json.loads(l))
    with CORPUS_PATH.open("w", encoding="utf-8") as f:
        for r in all_recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Merged corpus written to {CORPUS_PATH}: total={len(all_recs)} papers.", flush=True)


if __name__ == "__main__":
    collect_c()
    merge_corpus()
