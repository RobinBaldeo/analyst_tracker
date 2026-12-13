"""Paths, settings and secrets."""
from __future__ import annotations

import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]

CONFIG_FILE = ROOT / "configs" / "config.yaml"
RAW_DIR = ROOT / "data" / "raw" / "fmp"
YAHOO_RAW_DIR = ROOT / "data" / "raw" / "yahoo"
INTERIM_DIR = ROOT / "data" / "interim"
PROCESSED_DIR = ROOT / "data" / "processed"
REF_DIR = ROOT / "data" / "ref"
ARTIFACTS_DIR = ROOT / "artifacts"

FIRM_MAP_FILE = REF_DIR / "firm_map.csv"
FIRM_LINEAGE_FILE = REF_DIR / "firm_lineage.csv"
COMPANY_ALIASES_FILE = REF_DIR / "company_aliases.csv"
LLM_CACHE_FILE = INTERIM_DIR / "llm_cache.jsonl"
CLEAN_FILE = PROCESSED_DIR / "calls_clean.parquet"
DROPPED_FILE = PROCESSED_DIR / "calls_dropped.parquet"
PRICE_FILLS_FILE = PROCESSED_DIR / "price_fills.parquet"   # daily closes taken from Yahoo


def load_config(path: Path = CONFIG_FILE) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_env(path: Path = ROOT / ".env") -> None:
    """Copy KEY=VALUE lines from .env into os.environ (existing values win)."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, _, value = line.partition("=")
        os.environ.setdefault(name.strip(), value.strip().strip('"').strip("'"))


def read_tickers(path: str | Path) -> list[str]:
    lines = [ln.split("#", 1)[0] for ln in Path(path).read_text(encoding="utf-8").splitlines()]
    return [t.strip().upper() for t in " ".join(lines).replace(",", " ").split() if t.strip()]
