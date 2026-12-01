from __future__ import annotations

import html
import re
import time
import urllib.parse
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import fitz
import requests

from config import MAX_TEXT_CHARS, PDFS_DIR

HEADERS = {"User-Agent": "AI-Reviewer-Evolution-Study/1.0 (mailto:research@example.org)"}
ARXIV_RE = re.compile(r"arxiv\.org/(?:abs|pdf)/(\d{4}\.\d{4,5})", re.I)


def norm_title(title: str) -> str:
    s = html.unescape(title or "")
    s = re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()
    return re.sub(r"\s+", " ", s)


def titles_match(t1: str, t2: str) -> bool:
    n1, n2 = norm_title(t1), norm_title(t2)
    if not n1 or not n2:
        return False
    if n1 == n2:
        return True
    toks1, toks2 = set(n1.split()), set(n2.split())
    if len(toks1) >= 4 and toks1 == toks2:
        return True
    overlap = len(toks1 & toks2) / max(len(toks1 | toks2), 1)
    return overlap >= 0.90


def fetch_arxiv_month_index(cats: List[str], months: List[str]) -> Dict[str, Dict[str, str]]:
    """Build norm_title -> {arxiv_id, title, month, cat} from arxiv.org/list HTML pages."""
    index: Dict[str, Dict[str, str]] = {}
    pair_re = re.compile(
        r'href\s*=\s*"/abs/(\d{4}\.\d{4,5})".*?Title:</span>\s*(.*?)\s*</div>',
        re.S | re.I,
    )
    for cat in cats:
        for ym in months:
            url = f"https://arxiv.org/list/{cat}/{ym}?skip=0&show=2000"
            try:
                r = requests.get(url, headers=HEADERS, timeout=30)
                if r.status_code != 200:
                    continue
                count = 0
                for aid, raw_t in pair_re.findall(r.text):
                    clean_t = re.sub(r"<[^>]+>", " ", raw_t)
                    clean_t = re.sub(r"\s+", " ", html.unescape(clean_t)).strip()
                    nt = norm_title(clean_t)
                    if nt and nt not in index:
                        index[nt] = {"arxiv_id": aid, "arxiv_title": clean_t, "published": ym, "cat": cat}
                        count += 1
                print(f"  Indexed {cat}/{ym}: +{count} papers (total={len(index)})", flush=True)
            except Exception as e:
                print(f"  Warn {cat}/{ym}: {e}", flush=True)
            time.sleep(0.3)
    return index


def search_arxiv_by_title(title: str, delay: float = 0.15) -> Optional[Dict[str, Any]]:
    """Fast arXiv ID lookup via HuggingFace Papers API + OpenAlex fallback."""
    time.sleep(delay)
    # 1. HuggingFace Papers search (fast, direct arXiv IDs)
    try:
        r_hf = requests.get(
            "https://huggingface.co/api/papers/search?q=" + urllib.parse.quote(title[:120]),
            headers=HEADERS,
            timeout=15,
        )
        if r_hf.status_code == 200:
            for h in (r_hf.json() or [])[:5]:
                p = h.get("paper") or {}
                pt = p.get("title") or ""
                pid = str(p.get("id") or "")
                if re.match(r"^\d{4}\.\d{4,5}$", pid) and titles_match(title, pt):
                    return {
                        "arxiv_id": pid,
                        "arxiv_title": pt,
                        "published": str(p.get("publishedAt") or ""),
                        "abstract": str(p.get("summary") or ""),
                        "pdf_url": f"https://arxiv.org/pdf/{pid}.pdf",
                    }
    except Exception:
        pass
    # 2. OpenAlex fallback
    q = urllib.parse.quote(title[:200])
    url = f"https://api.openalex.org/works?search={q}&per-page=5"
    try:
        r = requests.get(url, headers=HEADERS, timeout=15)
        if r.status_code != 200:
            return None
        for w in r.json().get("results") or []:
            wt = w.get("title") or ""
            if not titles_match(title, wt):
                continue
            arxiv_id = None
            for loc in w.get("locations") or []:
                for field in ("landing_page_url", "pdf_url"):
                    u = loc.get(field) or ""
                    m = ARXIV_RE.search(u)
                    if m:
                        arxiv_id = m.group(1)
                        break
                if arxiv_id:
                    break
            if not arxiv_id:
                doi = str((w.get("ids") or {}).get("doi") or "")
                m = re.search(r"arxiv\.(\d{4}\.\d{4,5})", doi, re.I)
                if m:
                    arxiv_id = m.group(1)
            if arxiv_id:
                return {
                    "arxiv_id": arxiv_id,
                    "arxiv_title": wt,
                    "published": str(w.get("publication_date") or w.get("publication_year") or ""),
                    "abstract": "",
                    "pdf_url": f"https://arxiv.org/pdf/{arxiv_id}.pdf",
                }
    except Exception:
        return None
    return None


def download_pdf(arxiv_id: str, delay: float = 0.4) -> Optional[Path]:
    safe_id = arxiv_id.replace("/", "_")
    out_path = PDFS_DIR / f"{safe_id}.pdf"
    if out_path.exists() and out_path.stat().st_size > 10_000:
        return out_path
    time.sleep(delay)
    url = f"https://arxiv.org/pdf/{arxiv_id}.pdf"
    try:
        r = requests.get(url, headers=HEADERS, timeout=35)
        if r.status_code == 200 and r.content[:4] == b"%PDF":
            out_path.write_bytes(r.content)
            return out_path
    except Exception:
        return None
    return None


def extract_pdf_text(pdf_path: Path) -> Tuple[str, int, bool]:
    doc = fitz.open(str(pdf_path))
    pages = len(doc)
    chunks: List[str] = []
    for i, page in enumerate(doc):
        txt = page.get_text("text")
        chunks.append(f"\n--- PAGE {i + 1} ---\n{txt}")
    doc.close()
    full_text = "\n".join(chunks)
    full_text = re.sub(r"\n{3,}", "\n\n", full_text).strip()
    has_appendix = bool(re.search(r"\n\s*(?:Appendix|A\s+Appendix|Supplementary Material)", full_text, re.I))
    return full_text, pages, has_appendix


def truncate_paper_text(text: str, max_chars: int = MAX_TEXT_CHARS) -> Tuple[str, int, bool]:
    raw_len = len(text)
    if raw_len <= max_chars:
        return text, raw_len, False
    head = text[: int(max_chars * 0.85)]
    tail = text[-int(max_chars * 0.13) :]
    combined = (
        f"{head}\n\n[... MIDDLE SECTION TRUNCATED FOR LENGTH ({raw_len} total chars) ...]\n\n{tail}"
    )
    return combined, raw_len, True
