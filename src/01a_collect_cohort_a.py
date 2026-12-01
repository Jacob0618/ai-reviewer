from __future__ import annotations

import json
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import DATA_DIR, TEXTS_DIR
from text_utils import (
    download_pdf,
    extract_pdf_text,
    fetch_arxiv_month_index,
    norm_title,
    search_arxiv_by_title,
    truncate_paper_text,
)

ICLR2027_URL = (
    "https://media.githubusercontent.com/media/papercopilot/paperlists/main/iclr/iclr2027.json"
)
OUT_PATH = DATA_DIR / "cohort_a.jsonl"
TARGET_N = 20


def fetch_iclr2027_candidates(byte_limit: int = 12_000_000) -> List[Dict[str, Any]]:
    cache_path = DATA_DIR / "iclr2027_head.raw"
    if cache_path.exists() and cache_path.stat().st_size > 2_000_000:
        raw = cache_path.read_text(encoding="utf-8", errors="ignore")
    else:
        print(f"Streaming up to {byte_limit // 1_000_000} MB of iclr2027.json ...", flush=True)
        chunks = bytearray()
        try:
            with requests.get(
                ICLR2027_URL,
                headers={"Range": f"bytes=0-{byte_limit - 1}"},
                stream=True,
                timeout=60,
            ) as r:
                if r.status_code not in (200, 206):
                    raise RuntimeError(f"Failed to fetch iclr2027.json: HTTP {r.status_code}")
                for ch in r.iter_content(chunk_size=131072):
                    if ch:
                        chunks.extend(ch)
                        if len(chunks) >= byte_limit:
                            break
        except Exception as e:
            print(f"Stream ended early ({e}); keeping {len(chunks)} bytes.", flush=True)
        raw = chunks.decode("utf-8", errors="ignore")
        if len(raw) > 2_000_000:
            cache_path.write_text(raw, encoding="utf-8")
    # Truncate cleanly at last complete object boundary "\n    },"
    last_sep = raw.rfind("\n    },")
    if last_sep == -1:
        raise RuntimeError("Could not find JSON object boundary")
    arr_str = raw[: last_sep + 6] + "\n]"
    records = json.loads(arr_str)
    print(f"Parsed {len(records)} raw ICLR 2027 records.", flush=True)

    filtered = []
    for rec in records:
        if rec.get("status") != "Active" or rec.get("track") != "main":
            continue
        ravg = rec.get("rating_avg")
        if not isinstance(ravg, list) or not ravg:
            continue
        mean_r = float(ravg[0])
        ratings_str = rec.get("rating") or ""
        valid_r = [float(x) for x in ratings_str.split(";") if x.strip() and x.strip().lower() != "null"]
        if len(valid_r) < 3:
            continue
        if 2.66 <= mean_r <= 3.34:
            rec["_ratings_list"] = valid_r
            filtered.append(rec)
    print(f"Filtered {len(filtered)} Active OA~3.0 (2.66-3.34, >=3 reviews) candidates.")
    return filtered


def main() -> None:
    if OUT_PATH.exists():
        existing = [json.loads(line) for line in OUT_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
        if len(existing) >= TARGET_N:
            print(f"Cohort A already complete ({len(existing)} papers).")
            return
    else:
        existing = []

    seen_ids = {x["source_id"] for x in existing}
    area_counts: Dict[str, int] = defaultdict(int)
    for x in existing:
        area_counts[x["primary_area"]] += 1

    cands = fetch_iclr2027_candidates()
    rng = random.Random(42)
    by_area: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for c in cands:
        area = (c.get("primary_area") or "other").strip().lower()
        by_area[area].append(c)
    for area in by_area:
        rng.shuffle(by_area[area])

    # Round-robin across primary areas for broad topic coverage
    areas = sorted(by_area.keys())
    rng.shuffle(areas)
    ordered: List[Dict[str, Any]] = []
    max_len = max(len(v) for v in by_area.values())
    for idx in range(max_len):
        for area in areas:
            if idx < len(by_area[area]):
                ordered.append(by_area[area][idx])

    print("Building local arXiv 2026-09/2026-10 title index...", flush=True)
    ax_index = fetch_arxiv_month_index(
        ["cs.LG", "cs.CL", "cs.CV", "cs.AI"],
        ["2026-09", "2026-10"],
    )

    # First prioritize instant hash matches against arXiv index; fallback to OpenAlex
    matched_first = [r for r in ordered if norm_title(r["title"]) in ax_index]
    fallback_rest = [r for r in ordered if norm_title(r["title"]) not in ax_index]
    print(f"Instant exact hash matches against arXiv index: {len(matched_first)}", flush=True)

    collected = list(existing)
    tried = 0
    for rec in matched_first + fallback_rest:
        if len(collected) >= TARGET_N:
            break
        sid = rec["id"]
        if sid in seen_ids:
            continue
        area = (rec.get("primary_area") or "other").strip().lower()
        if area_counts[area] >= 3:
            continue

        tried += 1
        title = rec["title"].strip()
        nt = norm_title(title)
        if nt in ax_index:
            ax = ax_index[nt]
        else:
            ax = search_arxiv_by_title(title, delay=0.15)
            if not ax:
                continue
        pub_year = str(ax.get("published") or "")[:4]
        if pub_year not in ("2025", "2026"):
            continue
        pdf_path = download_pdf(ax["arxiv_id"], delay=0.7)
        if not pdf_path:
            continue
        try:
            full_text, pages, has_appendix = extract_pdf_text(pdf_path)
        except Exception as e:
            print(f"  PDF extract error for {ax['arxiv_id']}: {e}")
            continue
        if pages < 6 or pages > 50 or len(full_text) < 12000:
            continue

        norm_text, raw_len, truncated = truncate_paper_text(full_text)
        paper_id = f"A_{len(collected) + 1:02d}_{sid}"
        (TEXTS_DIR / f"{paper_id}.txt").write_text(norm_text, encoding="utf-8")

        item = {
            "paper_id": paper_id,
            "cohort": "A_iclr2027_oa3",
            "subcohort": "iclr2027_oa3",
            "source_id": sid,
            "arxiv_id": ax["arxiv_id"],
            "title": title,
            "abstract": rec.get("abstract") or ax.get("abstract", ""),
            "primary_area": area,
            "published": ax["published"],
            "pages": pages,
            "raw_char_len": raw_len,
            "char_len": len(norm_text),
            "truncated": truncated,
            "has_appendix": has_appendix,
            "human_ratings": rec["_ratings_list"],
            "human_rating_avg": float(rec["rating_avg"][0]),
            "human_rating_std": float(rec["rating_avg"][1]),
            "human_soundness_avg": float(rec["soundness_avg"][0]) if rec.get("soundness_avg") else None,
            "human_informativeness_avg": float(rec["informativeness_avg"][0]) if rec.get("informativeness_avg") else None,
            "human_presentation_avg": float(rec["presentation_avg"][0]) if rec.get("presentation_avg") else None,
            "human_confidence_avg": float(rec["confidence_avg"][0]) if rec.get("confidence_avg") else None,
            "human_wc_strengths_avg": float(rec["wc_strengths_avg"][0]) if rec.get("wc_strengths_avg") else None,
            "human_wc_weaknesses_avg": float(rec["wc_weaknesses_avg"][0]) if rec.get("wc_weaknesses_avg") else None,
            "human_reviews": [],
        }
        collected.append(item)
        seen_ids.add(sid)
        area_counts[area] += 1
        with OUT_PATH.open("a", encoding="utf-8") as f:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
        print(
            f"[{len(collected)}/{TARGET_N}] (tried={tried}) {paper_id} | OA={item['human_rating_avg']:.2f} "
            f"| arXiv:{ax['arxiv_id']} ({pages}p) | {area[:32]}"
        )

    print(f"Done Cohort A: {len(collected)}/{TARGET_N} papers saved to {OUT_PATH}")


if __name__ == "__main__":
    main()
