"""Build the clean analyst-call tables (spec §4–§9).

    python -m ar.build_clean --tickers configs/pilot5.txt

Reads cached FMP downloads from data/raw/fmp/ and Yahoo downloads from data/raw/yahoo/
(downloading only what is missing), writes data/interim/, data/processed/ and artifacts/.
A rerun makes no API and no LLM calls.

FMP is the primary source. Yahoo fills what FMP is missing: daily closes missing inside FMP's
range (ar.prices.daily_closes) and price-target calls FMP's cleaned set does not have
(ar.yahoo_calls). Every call row has data_source = "fmp" or "yahoo". --no-yahoo runs FMP alone. The first run writes data/ref/firm_map.csv and stops until
Robin has reviewed it (mark rows reviewed=1).
"""
from __future__ import annotations

import argparse
import hashlib
import math
import sys
from collections import Counter

import pandas as pd

from . import report
from .config import (CLEAN_FILE, COMPANY_ALIASES_FILE, DROPPED_FILE, FIRM_LINEAGE_FILE, FIRM_MAP_FILE,
                     INTERIM_DIR, PRICE_FILLS_FILE, PROCESSED_DIR, load_config, load_env, read_tickers)
from .firms import (FirmResolver, is_reviewed, load_firm_map, load_lineage, propose_new_names,
                    seed_firm_map)
from .fmp import FMPClient
from .llm import HaikuClient
from .parse_titles import FIELDS, merge_llm, parse_title
from .prices import call_date, daily_closes, price_at_call, published_et, split_factor_after, split_frame
from .validate_calls import assign_status, company_names, mentions, validate, wrong_company
from .yahoo import YahooClient, YahooError
from .yahoo_calls import clean_yahoo, firm_names, yahoo_frame

# One column set for calls_clean, calls_dropped and calls_not_12m, so every row has every column.
OUTPUT_COLUMNS = [
    "call_id", "symbol", "firm", "call_date", "published_ts",
    "target", "adj_target", "prev_target", "adj_prev_target", "action", "rating",
    "price_at_call", "price_at_call_date", "aggressiveness",
    "title_status", "tier", "is_reiteration", "source", "data_source", "news_url", "news_title",
    "api_firm_original", "api_target_original", "api_original_values", "firm_api",
    "price_when_posted", "price_when_posted_bad", "adj_mismatch",
    "t_type", "t_firm", "t_target", "regex_pattern", "parsed_by",
    "drop_reason", "all_reasons", "dup_of",
]


# --------------------------------------------------------------------------- #
# Raw rows
# --------------------------------------------------------------------------- #
def raw_frame(rows: list[dict], symbol: str) -> pd.DataFrame:
    cols = ["publishedDate", "newsURL", "newsTitle", "priceTarget", "adjPriceTarget",
            "priceWhenPosted", "newsPublisher", "analystCompany"]
    df = pd.DataFrame(rows)
    for c in cols:
        if c not in df:
            df[c] = None
    out = pd.DataFrame({
        "symbol": symbol,
        "published_raw": df["publishedDate"].astype(str),
        "published_ts": pd.to_datetime(df["publishedDate"], utc=True, errors="coerce"),
        "news_title": df["newsTitle"],
        "news_url": df["newsURL"],
        "source": df["newsPublisher"],
        "api_firm_raw": df["analystCompany"],
        "api_target": pd.to_numeric(df["priceTarget"], errors="coerce"),
        "api_adj_target": pd.to_numeric(df["adjPriceTarget"], errors="coerce"),
        "price_when_posted": pd.to_numeric(df["priceWhenPosted"], errors="coerce"),
    })
    seen: Counter = Counter()
    ids = []
    for r in df[cols].itertuples(index=False):
        h = hashlib.sha1("|".join([symbol] + [str(v) for v in r]).encode("utf-8")).hexdigest()[:12]
        seen[h] += 1
        ids.append(f"{symbol}-{h}" + (f"-{seen[h]}" if seen[h] > 1 else ""))
    out.insert(0, "call_id", ids)
    return out


# --------------------------------------------------------------------------- #
# §4 parse
# --------------------------------------------------------------------------- #
def parse_frame(raw: pd.DataFrame, resolver: FirmResolver, names: list[str], llm=None) -> pd.DataFrame:
    regex = [parse_title(title, resolver, mentions_company=lambda t: mentions(t, names))
             for title in raw["news_title"]]
    if hasattr(llm, "prefetch_titles"):       # send the headlines Haiku must read in parallel, then use the cache
        llm.prefetch_titles([p["title_clean"] for p in regex if p["needs_llm"]])
    parsed = []
    for p in regex:
        llm_result = llm.parse_title(p["title_clean"]) if (llm is not None and p["needs_llm"]) else None
        p = merge_llm(p, llm_result)
        p["llm_pending"] = bool(p["needs_llm"] and llm_result is None)
        parsed.append(p)
    cols = FIELDS + ["regex_pattern", "type_flag", "title_clean", "parsed_by", "llm_pending"]
    return pd.concat([raw.reset_index(drop=True), pd.DataFrame(parsed)[cols]], axis=1)


# --------------------------------------------------------------------------- #
# §5–§6 per ticker
# --------------------------------------------------------------------------- #
def clean_symbol(df: pd.DataFrame, symbol: str, names: list[str], own_tickers: set[str],
                 prices: pd.DataFrame, splits: pd.DataFrame, resolver: FirmResolver,
                 cfg: dict) -> pd.DataFrame:
    df = df.copy()

    def firm_of(raw):
        if not isinstance(raw, str) or not raw.strip():
            return None
        return resolver.firm(raw) or raw.strip()

    df["firm_title"] = df["t_firm"].map(firm_of)
    df["firm_api"] = df["api_firm_raw"].map(firm_of)

    status = df.apply(lambda r: assign_status(r, float(cfg["target_match_tolerance"])), axis=1)
    df = pd.concat([df, pd.DataFrame(list(status), index=df.index)], axis=1)
    df["prev_target"] = df["t_prev_target"]
    df["action"] = df["t_action"]
    df["rating"] = df["t_rating"]

    # §6 dates, prices, splits
    trading_days = pd.DatetimeIndex(prices["date"])
    pub_dates, call_dates, pac, pac_dates = [], [], [], []
    for ts in df["published_ts"]:
        if pd.isna(ts):
            pub_dates.append(None); call_dates.append(None); pac.append(None); pac_dates.append(None)
            continue
        pub_dates.append(published_et(ts)[0])
        call_dates.append(call_date(ts, trading_days))
        d, close = price_at_call(prices, ts)          # last close before published_ts
        pac.append(close); pac_dates.append(d)
    df["pub_date"], df["call_date"] = pub_dates, call_dates
    df["price_at_call"], df["price_at_call_date"] = pac, pac_dates

    factors = [split_factor_after(splits, d) if d is not None else 1.0 for d in df["pub_date"]]
    df["split_factor"] = factors
    df["adj_target"] = df["target"] / df["split_factor"]
    df["adj_prev_target"] = df["prev_target"] / df["split_factor"]
    fmp_factor = df["api_target"] / df["api_adj_target"]
    df["adj_mismatch"] = ((df["split_factor"] / fmp_factor - 1).abs()
                          > float(cfg["adj_mismatch_tolerance"])).fillna(False).astype(int)
    df["aggressiveness"] = [
        math.log(a / p) if pd.notna(a) and pd.notna(p) and a > 0 and p > 0 else None
        for a, p in zip(df["adj_target"], df["price_at_call"])]

    df["wrong_company"] = [wrong_company(t, c, names, own_tickers)
                           for t, c in zip(df["title_clean"], df["t_company"])]
    # a bank does not publish targets on itself: such a "firm" is the subject company put in the firm field
    df["self_coverage"] = [int(isinstance(f, str) and f.strip().lower() in names) for f in df["firm"]]

    not_12m_types = set(cfg.get("not_12m_types", ["long_term", "scenario"]))
    df = validate(df, cfg, not_12m_types)

    df["api_firm_original"] = df["api_firm_raw"]
    df["api_target_original"] = df["api_target"]
    df["data_source"] = "fmp"
    return df


def route(df: pd.DataFrame):
    """Split into (clean, dropped, not_12m); every row lands in exactly one."""
    clean = df[df["drop_reason"].isna()]
    not12 = df[df["drop_reason"] == "not_12m"]
    dropped = df[df["drop_reason"].notna() & (df["drop_reason"] != "not_12m")]
    return clean[OUTPUT_COLUMNS], dropped[OUTPUT_COLUMNS], not12[OUTPUT_COLUMNS]


# --------------------------------------------------------------------------- #
def own_ticker_set(symbol: str, aliases: pd.DataFrame) -> set[str]:
    """The ticker plus ticker-like aliases (e.g. GOOG for GOOGL), for the "(TICKER)" check."""
    out = {symbol.upper()}
    for a in aliases.loc[aliases["ticker"] == symbol, "alias"]:
        if a.replace(".", "").isalpha() and len(a) <= 5:
            out.add(a.upper())
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tickers", required=True, help="file with one ticker per line")
    ap.add_argument("--refresh", action="store_true", help="re-download FMP and Yahoo data instead of using data/raw")
    ap.add_argument("--no-yahoo", action="store_true", help="FMP only: no Yahoo price fills or calls")
    ap.add_argument("--allow-unreviewed-firm-map", action="store_true",
                    help="build anyway before firm_map.csv is reviewed (outputs are marked DRAFT)")
    args = ap.parse_args(argv)

    load_env()
    cfg = load_config()
    tickers = read_tickers(args.tickers)
    fmp = FMPClient(refresh=args.refresh)
    yahoo = None if args.no_yahoo else YahooClient(refresh=args.refresh)
    llm = HaikuClient(cfg)
    aliases = pd.read_csv(COMPANY_ALIASES_FILE, dtype=str)
    lineage = load_lineage(FIRM_LINEAGE_FILE)

    # ---- raw ----
    raw_by, meta, failures, yahoo_rows, fills = {}, {}, {}, {}, []
    for sym in tickers:
        try:
            rows = fmp.price_target_news(sym)
            prof = fmp.profile(sym)
            prices, filled = daily_closes(sym, cfg["prices_from"], fmp, yahoo)
            splits = split_frame(fmp.splits(sym))
        except RuntimeError as e:
            failures[sym] = str(e)
            print(f"{sym}: skipped - {e}", file=sys.stderr)
            continue
        fills.append(filled)
        if yahoo is not None:
            try:
                yahoo_rows[sym] = yahoo.upgrades_downgrades(sym)
            except YahooError as e:
                print(f"{sym}: no Yahoo calls - {e}", file=sys.stderr)
        raw_by[sym] = raw_frame(rows, sym)
        names = company_names(sym, prof.get("companyName", ""), aliases)
        meta[sym] = {"names": names, "own": own_ticker_set(sym, aliases),
                     "prices": prices, "splits": splits, "company": prof.get("companyName", "")}
    if not raw_by:
        print("No ticker could be loaded.", file=sys.stderr)
        return 1
    INTERIM_DIR.mkdir(parents=True, exist_ok=True)
    all_raw = pd.concat(raw_by.values(), ignore_index=True)
    all_raw.to_parquet(INTERIM_DIR / "raw_calls.parquet", index=False)

    # ---- §4 parse (regex, then Haiku) ----
    firm_map = load_firm_map(FIRM_MAP_FILE)
    first_map = firm_map is None
    if first_map:
        firm_map = seed_firm_map()
    api_names = [n for n in all_raw["api_firm_raw"] if isinstance(n, str) and n.strip()]
    resolver0 = FirmResolver(firm_map, lineage, extra_spellings=api_names)
    parsed_by = {sym: parse_frame(raw_by[sym], resolver0, meta[sym]["names"], llm) for sym in raw_by}
    all_parsed = pd.concat(parsed_by.values(), ignore_index=True)
    all_parsed.drop(columns=["published_ts"]).to_parquet(INTERIM_DIR / "parsed_titles.parquet", index=False)

    # ---- §7 firm map ----
    title_names = [n for n in all_parsed["t_firm"] if isinstance(n, str) and n.strip()]
    yahoo_names = [n for rows in yahoo_rows.values() for n in firm_names(rows)]
    new_rows = propose_new_names(firm_map, api_names + title_names + yahoo_names, api_names, llm)
    if len(new_rows) or first_map:
        firm_map = pd.concat([firm_map, new_rows], ignore_index=True)
        firm_map = firm_map.sort_values(["canonical_firm", "raw_name"], key=lambda s: s.str.lower())
        FIRM_MAP_FILE.parent.mkdir(parents=True, exist_ok=True)
        firm_map.to_csv(FIRM_MAP_FILE, index=False)
    reviewed = is_reviewed(firm_map)
    if not reviewed and not args.allow_unreviewed_firm_map:
        print(f"Wrote {FIRM_MAP_FILE} ({len(firm_map)} names, {len(new_rows)} new). "
              "Review it, set reviewed=1 on the rows you have checked, and run again.")
        return 2

    resolver = FirmResolver(firm_map, lineage, extra_spellings=api_names)

    # ---- §5–§6 ----
    decided = []
    for sym, parsed in parsed_by.items():
        m = meta[sym]
        decided.append(clean_symbol(parsed, sym, m["names"], m["own"], m["prices"], m["splits"], resolver, cfg))
    all_df = pd.concat(decided, ignore_index=True)
    clean, dropped, not12 = route(all_df)
    assert len(clean) + len(dropped) + len(not12) == len(all_raw), "row accounting failed"

    # ---- Yahoo calls: added only where FMP's cleaned set has no call from that firm ----
    ydone = [clean_yahoo(yahoo_frame(rows, sym), meta[sym]["prices"], meta[sym]["splits"], resolver, cfg,
                         clean[clean["symbol"] == sym], OUTPUT_COLUMNS)
             for sym, rows in yahoo_rows.items() if sym in meta]
    ydf = pd.concat(ydone, ignore_index=True) if ydone else pd.DataFrame(columns=OUTPUT_COLUMNS)
    y_clean, y_dropped = ydf[ydf["drop_reason"].isna()], ydf[ydf["drop_reason"].notna()]
    assert len(y_clean) + len(y_dropped) == sum(len(r) for s, r in yahoo_rows.items() if s in meta), \
        "Yahoo row accounting failed"
    fmp_clean = clean
    clean = pd.concat([clean, y_clean], ignore_index=True) if len(y_clean) else clean
    dropped = pd.concat([dropped, y_dropped], ignore_index=True) if len(y_dropped) else dropped

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    clean.to_parquet(CLEAN_FILE, index=False)
    dropped.to_parquet(DROPPED_FILE, index=False)
    pd.concat(fills, ignore_index=True).to_parquet(PRICE_FILLS_FILE, index=False)
    not12.to_parquet(PROCESSED_DIR / "calls_not_12m.parquet", index=False)
    all_df.drop(columns=["published_ts"]).assign(published_ts=all_df["published_ts"].astype(str)) \
        .to_parquet(INTERIM_DIR / "calls_decided.parquet", index=False)

    report.write_reports(all_df, cfg=cfg, fmp=fmp, llm=llm, failures=failures,
                         firm_map=firm_map, new_firm_names=new_rows, draft=not reviewed)

    print(f"FMP rows: {len(all_raw)} raw -> {len(fmp_clean)} clean "
          f"(A {int((fmp_clean['tier'] == 'A').sum())}, B {int((fmp_clean['tier'] == 'B').sum())}), "
          f"{len(dropped) - len(y_dropped)} dropped, {len(not12)} not_12m")
    if yahoo is not None:
        n_fill = sum(len(f) for f in fills)
        print(f"Yahoo rows: {len(ydf)} -> {len(y_clean)} added to the clean calls; dropped "
              f"{y_dropped['drop_reason'].value_counts().to_dict()}; {n_fill} daily closes filled; "
              f"{yahoo.downloads} Yahoo downloads this run")
    print(f"FMP API calls this run: {fmp.api_calls}; LLM calls this run: {llm.calls} "
          f"(cache hits {llm.cache_hits}, pending {llm.pending}"
          + (f", unavailable: {llm.unavailable_reason}" if llm.unavailable_reason else "") + ")")
    if not reviewed:
        print("DRAFT: firm_map.csv has not been reviewed yet.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
