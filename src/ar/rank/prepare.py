"""One command from tickers to report data (used by the stock-report skill).

    python -m ar.rank.prepare GOOGL WM --name reports
    python -m ar.rank.prepare NVDA --name nvda --refresh      # re-download FMP data for NVDA first

1. adds any new ticker to the universe file (configs/top60_plus.txt),
2. re-runs the cleaning step on the whole universe if a ticker is not in calls_clean.parquet yet
   (or --refresh / --reclean); cached tickers cost no API calls, new ones a few FMP calls and
   a few cents of Haiku,
3. re-runs the ranking (python -m ar.rank.cli) on the universe,
4. writes the report files for the tickers given to artifacts/ranking/overview/<name>/,
5. prints a per-ticker check (clean calls, wrong-company drops, firms ranked) and the file list.

The cleaning step overwrites calls_clean.parquet with exactly the universe's tickers, which is
why every run cleans the whole universe file rather than only the new tickers.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from ..config import CLEAN_FILE as CLEAN, DROPPED_FILE as DROPPED, PROCESSED_DIR, ROOT, load_config, load_env, read_tickers
from ..fmp import FMPClient
from ..yahoo import YahooClient, YahooError
from . import cli as rank_cli
from .overview import build as build_overview

UNIVERSE = ROOT / "configs" / "top60_plus.txt"


def add_to_universe(tickers: list[str], path: Path) -> list[str]:
    have = set(read_tickers(path)) if path.exists() else set()
    new = [t for t in tickers if t not in have]
    if new:
        text = path.read_text(encoding="utf-8") if path.exists() else "# Report universe\n"
        path.write_text(text.rstrip("\n") + "\n" + "\n".join(new) + "\n", encoding="utf-8")
    return new


def refresh(tickers: list[str]) -> None:
    """Re-download news, profile, prices and splits (FMP) and calls and prices (Yahoo) for these tickers only."""
    cfg = load_config()
    fmp = FMPClient(refresh=True)
    yahoo = YahooClient(refresh=True)
    for t in tickers:
        fmp.price_target_news(t)
        fmp.profile(t)
        fmp.eod_prices(t, cfg["prices_from"])
        fmp.splits(t)
        try:
            yahoo.upgrades_downgrades(t)
            yahoo.eod_prices(t, cfg["prices_from"])
        except YahooError as e:
            print(f"  {t}: Yahoo refresh failed ({e}); the cached Yahoo data (if any) is used")
    print(f"refreshed FMP and Yahoo data for {', '.join(tickers)} ({fmp.api_calls} FMP API calls, "
          f"{yahoo.downloads} Yahoo downloads)")


def check(tickers: list[str], out: Path) -> int:
    clean = pd.read_parquet(CLEAN)
    dropped = pd.read_parquet(DROPPED) if DROPPED.exists() else pd.DataFrame(columns=["symbol", "drop_reason"])
    summary = {r["symbol"]: r for r in json.loads((out / "summary.json").read_text(encoding="utf-8"))["rows"]}
    warnings = 0
    print("\nticker  clean  of which yahoo  wrong_company  firms_ranked  street_firms  company")
    for t in tickers:
        n_clean = int((clean["symbol"] == t).sum())
        n_yahoo = int(((clean["symbol"] == t) & (clean["data_source"] == "yahoo")).sum()) \
            if "data_source" in clean else 0
        d = dropped[dropped["symbol"] == t]
        wrong = int((d["drop_reason"] == "wrong_company").sum())
        s = summary.get(t, {})
        print(f"{t:7s} {n_clean:5d}  {n_yahoo:14d}  {wrong:13d}  {s.get('firms_ranked', 0):12d}  {s.get('street_firms', 0):12d}  "
              f"{s.get('company', '?')}")
        if n_clean < 20:
            warnings += 1
            print(f"  WARNING {t}: only {n_clean} clean calls - the ranking rests on very little data")
        if wrong and wrong >= 0.2 * (n_clean + wrong):
            warnings += 1
            print(f"  WARNING {t}: {wrong} calls dropped as wrong_company - headlines may use a name that is "
                  f"not an alias yet (add it to data/ref/company_aliases.csv and rerun with --reclean)")
    return warnings


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tickers", nargs="+")
    ap.add_argument("--name", help="report folder under artifacts/ranking/overview (default: tickers joined)")
    ap.add_argument("--universe", default=str(UNIVERSE), help="ticker file the cleaning and ranking run on")
    ap.add_argument("--refresh", action="store_true", help="re-download FMP data for these tickers first")
    ap.add_argument("--reclean", action="store_true", help="re-run cleaning even if every ticker is present")
    args = ap.parse_args(argv)
    load_env()
    tickers = [t.strip().upper().replace(".", "-") for t in args.tickers]   # BRK.B -> BRK-B (FMP style)
    universe = Path(args.universe)
    name = args.name or "_".join(tickers).lower()

    new = add_to_universe(tickers, universe)
    if new:
        print(f"added to {universe.name}: {', '.join(new)}")
    if args.refresh:
        refresh(tickers)
    present = set(pd.read_parquet(CLEAN, columns=["symbol"])["symbol"]) if CLEAN.exists() else set()
    if args.refresh or args.reclean or set(tickers) - present:
        from ..build_clean import main as clean_main
        print("cleaning the universe ...")
        rc = clean_main(["--tickers", str(universe), "--allow-unreviewed-firm-map"])
        if rc not in (0, None):
            print(f"cleaning failed (exit {rc})", file=sys.stderr)
            return rc
    present = set(pd.read_parquet(CLEAN, columns=["symbol"])["symbol"])
    missing = [t for t in tickers if t not in present]
    if missing:
        print(f"no clean calls for {', '.join(missing)} (FMP has no price-target news, or every row was dropped)",
              file=sys.stderr)
        tickers = [t for t in tickers if t in present]
        if not tickers:
            return 1

    print("ranking ...")
    rank_cli.main(["--tickers", str(universe)])
    out = build_overview(tickers, name)
    warnings = check(tickers, out)
    print("\nreport files (upload these, in this order):")
    for f in ("summary", "prices", "ranking", "calls", "latest", "track", "revisions", "context"):
        print(f"  {(out / (f + '.json')).resolve()}")
    print(f"\n{len(tickers)} ticker(s) ready" + (f", {warnings} warning(s) above" if warnings else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
