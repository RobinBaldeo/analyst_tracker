"""Run the ranking tool (spec/SPEC_ranking_tool.md).

    python -m ar.rank.cli --tickers configs/pilot5.txt
    python -m ar.rank.cli --tickers configs/top60.txt --as-of 2025-12-31

Scores every call in data/processed/calls_clean.parquet (-> data/processed/ranking_calls.parquet)
and writes artifacts/ranking/{SYMBOL}_ranking.csv/.md, charts/{SYMBOL}_ranking.png and
all_rankings.csv for the tickers given (default: every stock in the clean table).
Prices come from the FMP cache; nothing is downloaded if the cache is complete.
"""
from __future__ import annotations

import argparse
import sys
from datetime import date

import pandas as pd

from ..config import CLEAN_FILE, FIRM_MAP_FILE, PROCESSED_DIR, ROOT, load_config, load_env, read_tickers
from ..firms import is_reviewed, load_firm_map
from ..prices import load_prices
from .rank import rank_stock
from .report import OUT_DIR, stamp, to_csv, write_symbol
from .score import score_calls
from .select import pick_last, prefilter

RANKING_CONFIG_FILE = ROOT / "configs" / "ranking.yaml"
CALLS_FILE = PROCESSED_DIR / "ranking_calls.parquet"
KEEP = ["call_id", "symbol", "firm", "call_date", "published_ts", "tier", "is_reiteration", "action", "rating",
        "target", "adj_target", "price_at_call", "price_at_call_date", "data_source"]


def last_close(prices: pd.DataFrame, as_of: pd.Timestamp) -> float | None:
    p = prices[prices["date"] <= as_of]
    return float(p["close"].iloc[-1]) if len(p) else None


def build(calls: pd.DataFrame, prices: dict, cfg: dict, as_of: pd.Timestamp) -> pd.DataFrame:
    if "data_source" not in calls:                 # clean files from before Yahoo was added are FMP only
        calls = calls.assign(data_source="fmp")
    df = prefilter(calls[KEEP], cfg, as_of)
    df = score_calls(df, prices, int(cfg["window_days"]), as_of, int(cfg.get("hold_days", 30)))
    df = pick_last(df, int(cfg["n_calls"]), int(cfg.get("min_calls_to_rank", cfg["n_calls"])),
                   int(cfg.get("ranked_call_gap_days", 0)))
    df["as_of"] = as_of
    return df


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tickers", help="ticker file (default: every stock in the clean table)")
    ap.add_argument("--as-of", help="YYYY-MM-DD (default: last price date)")
    ap.add_argument("--refresh", action="store_true", help="re-download prices")
    args = ap.parse_args(argv)
    load_env()
    cfg = load_config(RANKING_CONFIG_FILE)
    n = int(cfg["n_calls"])

    calls = pd.read_parquet(CLEAN_FILE)
    symbols = sorted(calls["symbol"].unique())
    tickers = read_tickers(args.tickers) if args.tickers else symbols
    missing = sorted(set(tickers) - set(symbols))
    if missing:
        print(f"no clean calls for: {', '.join(missing)} (run the cleaning step for them first)")
    tickers = [t for t in tickers if t in symbols]
    prices = load_prices(symbols, args.refresh)
    as_of = pd.Timestamp(args.as_of) if args.as_of else max(p["date"].max() for p in prices.values() if len(p))

    df = build(calls, prices, cfg, as_of)
    df.to_parquet(CALLS_FILE, index=False)
    fm = load_firm_map(FIRM_MAP_FILE)
    draft = fm is None or not is_reviewed(fm)
    run_date = date.today()

    tables = []
    for sym in tickers:
        t = rank_stock(df[df["symbol"] == sym], n, last_close(prices[sym], as_of))
        write_symbol(sym, t, df[df["symbol"] == sym], prices[sym], n, cfg, as_of, run_date, draft)
        tables.append(t.assign(symbol=sym))
        r = t[t["ranked"] == 1]
        best = f"best {r.iloc[0]['firm']} ({r.iloc[0]['avg_closest_gap_pct']:.1f}%)" if len(r) else "no ranked firm"
        print(f"{sym}: {len(r)} ranked, {int((t['ranked'] == 0).sum())} not ranked; {best}")
    if tables:
        allr = pd.concat(tables, ignore_index=True)
        to_csv(stamp(allr[["symbol"] + [c for c in allr.columns if c != "symbol"]], as_of, run_date),
               OUT_DIR / "all_rankings.csv")
    print(f"as of {as_of:%Y-%m-%d}: {int(df['used_in_ranking'].sum())} of {len(df)} calls used; "
          f"reasons: {df['reason'].value_counts().to_dict()}")
    print(f"wrote {CALLS_FILE.relative_to(ROOT)} and artifacts/ranking/ for {len(tickers)} stocks"
          + (" (DRAFT: firm_map.csv not reviewed)" if draft else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
