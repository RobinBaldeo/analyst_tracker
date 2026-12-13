"""Spec §10 — write artifacts/review_sample.csv for human review.

For each ticker: a fixed-seed random sample of 10 tier-A, 10 tier-B and 10
dropped rows (the dropped rows spread across drop reasons, round-robin),
with every §9 column plus the drop reasons.

    python scripts/make_review_sample.py
"""
from __future__ import annotations

import sys

import pandas as pd

from ar.config import ARTIFACTS_DIR, PROCESSED_DIR, load_config


def stratified(dropped: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """Up to n rows, taking one from each drop reason in turn."""
    pools = {reason: g.sample(frac=1, random_state=seed)
             for reason, g in sorted(dropped.groupby("drop_reason"), key=lambda kv: kv[0])}
    picked, i = [], 0
    while len(picked) < n and any(i < len(g) for g in pools.values()):
        for g in pools.values():
            if i < len(g) and len(picked) < n:
                picked.append(g.iloc[i])
        i += 1
    return pd.DataFrame(picked)


def main() -> int:
    cfg = load_config()["review_sample"]
    seed, n = int(cfg["seed"]), int(cfg["per_group"])
    clean = pd.read_parquet(PROCESSED_DIR / "calls_clean.parquet")
    dropped = pd.concat([pd.read_parquet(PROCESSED_DIR / "calls_dropped.parquet"),
                         pd.read_parquet(PROCESSED_DIR / "calls_not_12m.parquet")], ignore_index=True)

    parts = []
    for sym in sorted(set(clean["symbol"]) | set(dropped["symbol"])):
        c = clean[clean["symbol"] == sym]
        for tier in ("A", "B"):
            g = c[c["tier"] == tier]
            parts.append(g.sample(min(n, len(g)), random_state=seed).assign(sample_group=f"tier_{tier}"))
        d = dropped[dropped["symbol"] == sym]
        parts.append(stratified(d, n, seed).assign(sample_group="dropped"))

    sample = pd.concat(parts, ignore_index=True)
    lead = ["sample_group", "symbol", "call_id", "drop_reason", "all_reasons", "tier", "title_status",
            "news_title", "firm", "api_firm_original", "target", "api_target_original", "adj_target",
            "call_date", "price_at_call", "price_when_posted"]
    sample = sample[lead + [c for c in sample.columns if c not in lead]]
    sample.insert(0, "reviewer_ok", "")
    sample.insert(1, "reviewer_note", "")
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    out = ARTIFACTS_DIR / "review_sample.csv"
    sample.to_csv(out, index=False)
    print(f"Wrote {out} ({len(sample)} rows)")
    print(sample.groupby(["symbol", "sample_group"]).size().unstack(fill_value=0).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
