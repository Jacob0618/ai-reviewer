from __future__ import annotations

import os
from pathlib import Path

ROOT_DIR = Path("/Users/qixuansun/Desktop/ai reviewer")
DATA_DIR = ROOT_DIR / "data"
TEXTS_DIR = DATA_DIR / "texts"
PDFS_DIR = DATA_DIR / "pdfs"
RESULTS_DIR = ROOT_DIR / "results"
FIGURES_DIR = ROOT_DIR / "paper" / "figures"
CORPUS_PATH = DATA_DIR / "corpus_50.jsonl"

for _d in (DATA_DIR, TEXTS_DIR, PDFS_DIR, RESULTS_DIR, FIGURES_DIR):
    _d.mkdir(parents=True, exist_ok=True)


def load_api_key() -> str:
    env_path = ROOT_DIR / ".env"
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())
    key = os.environ.get("VERTEX_API_KEY", "").strip()
    if not key:
        raise RuntimeError("VERTEX_API_KEY not found in .env or environment")
    return key


API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"

# 7 strictly verified, non-aliased Gemini models spanning 6 generations.
# Pricing: USD per 1M tokens (Nov 2026 rates; thinking tokens billed as output).
MODELS = [
    {
        "id": "gemini-2.5-flash",
        "label": "2.5-Flash",
        "gen": 2.5,
        "thinking": True,
        "in_price": 0.30,
        "out_price": 2.50,
    },
    {
        "id": "gemini-3-flash-preview",
        "label": "3.0-Flash",
        "gen": 3.0,
        "thinking": True,
        "in_price": 0.50,
        "out_price": 3.00,
    },
    {
        "id": "gemini-3.1-flash-lite",
        "label": "3.1-Flash-Lite",
        "gen": 3.1,
        "thinking": False,
        "in_price": 0.25,
        "out_price": 1.50,
    },
    {
        "id": "gemini-3.1-pro-preview",
        "label": "3.1-Pro",
        "gen": 3.1,
        "thinking": True,
        "in_price": 2.00,
        "out_price": 12.00,
    },
    {
        "id": "gemini-3.6-flash",
        "label": "3.6-Flash",
        "gen": 3.6,
        "thinking": True,
        "in_price": 0.75,
        "out_price": 3.75,
    },
    {
        "id": "gemini-3.8-flash",
        "label": "3.8-Flash",
        "gen": 3.8,
        "thinking": True,
        "in_price": 0.75,
        "out_price": 3.75,
    },
    {
        "id": "gemini-4-hydrogen",
        "label": "4-Hydrogen",
        "gen": 4.0,
        "thinking": True,
        "in_price": 1.50,
        "out_price": 7.50,
    },
]

MODEL_BY_ID = {m["id"]: m for m in MODELS}
BUDGET_USD_SOFT = 200.0
BUDGET_USD_HARD = 300.0
MAX_TEXT_CHARS = 60000
