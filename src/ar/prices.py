"""§6 — prices, splits, and the price at the call.

- call_date: publishedDate in US/Eastern. After 16:00 ET -> the next trading
  day. A timestamp of exactly 00:00:00 (UTC, as FMP sends it) is date-only:
  that date is used as is. (Used for the date window, dedup and coverage.)
- price_at_call: the last official close BEFORE published_ts (no look-ahead):
    pre-market / intraday     -> previous trading day's close
    at or after 16:00 ET      -> that day's close
    date-only 00:00:00 stamp  -> previous trading day's close
  Our split-adjusted close; priceWhenPosted is never used for scoring.
- adj_target: target / (product of split factors for splits after the
  publication date).
"""
from __future__ import annotations

from datetime import date, time
from zoneinfo import ZoneInfo

import pandas as pd

from .config import load_config
from .fmp import FMPClient
from .yahoo import YahooClient, YahooError

ET = ZoneInfo("America/New_York")
MARKET_CLOSE = time(16, 0)


def price_frame(rows: list[dict]) -> pd.DataFrame:
    """FMP historical-price-eod/full rows -> DataFrame(date, close), sorted by date."""
    if not rows:
        return pd.DataFrame({"date": pd.Series(dtype="datetime64[ns]"), "close": pd.Series(dtype=float)})
    df = pd.DataFrame(rows)[["date", "close"]]
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    return df.dropna().sort_values("date").drop_duplicates("date").reset_index(drop=True)


def split_frame(rows: list[dict]) -> pd.DataFrame:
    """FMP splits rows -> DataFrame(date, factor) where factor = numerator / denominator."""
    if not rows:
        return pd.DataFrame({"date": pd.Series(dtype="datetime64[ns]"), "factor": pd.Series(dtype=float)})
    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    df["factor"] = df["numerator"].astype(float) / df["denominator"].astype(float)
    return df[["date", "factor"]].sort_values("date").reset_index(drop=True)


def published_et(published) -> tuple[date, bool]:
    """(publication date in US/Eastern, is_after_close). Date-only stamps are never after close."""
    ts = pd.Timestamp(published)
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    utc = ts.tz_convert("UTC")
    if (utc.hour, utc.minute, utc.second, utc.microsecond) == (0, 0, 0, 0):
        return utc.date(), False
    et = utc.tz_convert(ET)
    return et.date(), et.time() > MARKET_CLOSE


def call_date(published, trading_days: pd.DatetimeIndex) -> date:
    d, after_close = published_et(published)
    if after_close:
        later = trading_days[trading_days > pd.Timestamp(d)]
        if len(later):
            return later[0].date()
        return (pd.Timestamp(d) + pd.tseries.offsets.BDay(1)).date()
    return d


def price_at_call(prices: pd.DataFrame, published) -> tuple[date | None, float | None]:
    """(trading date, close) of the last official close before the publication time."""
    ts = pd.Timestamp(published)
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    utc = ts.tz_convert("UTC")
    if (utc.hour, utc.minute, utc.second, utc.microsecond) == (0, 0, 0, 0):
        earlier = prices[prices["date"] < pd.Timestamp(utc.date())]          # date-only
    else:
        et = utc.tz_convert(ET)
        if et.time() >= MARKET_CLOSE:
            earlier = prices[prices["date"] <= pd.Timestamp(et.date())]      # that day's close
        else:
            earlier = prices[prices["date"] < pd.Timestamp(et.date())]       # previous close
    if earlier.empty:
        return None, None
    row = earlier.iloc[-1]
    return row["date"].date(), float(row["close"])


def split_factor_after(splits: pd.DataFrame, pub_date: date) -> float:
    """Product of split factors for splits dated after pub_date (1.0 if none)."""
    after = splits[splits["date"] > pd.Timestamp(pub_date)]
    factor = 1.0
    for f in after["factor"]:
        factor *= f
    return factor


FILL_AGREEMENT = 0.005   # Yahoo may fill FMP's gaps only if the two agree within 0.5% on shared days


def daily_closes(symbol: str, start: str, fmp: FMPClient, yahoo: YahooClient | None = None,
                 log=print) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(closes, fills): FMP's split-adjusted daily closes, with Yahoo filling FMP's missing parts.

    - FMP fails or has no prices -> Yahoo's series is used whole.
    - Otherwise Yahoo adds only trading days missing inside FMP's own date range, and only when the
      two series agree on the days they share (so a different split adjustment can't leak in).
    `fills` lists the (symbol, date, close) rows that came from Yahoo.
    """
    empty = pd.DataFrame({"symbol": pd.Series(dtype=object), "date": pd.Series(dtype="datetime64[ns]"),
                          "close": pd.Series(dtype=float)})
    fmp_error = None
    try:
        f = price_frame(fmp.eod_prices(symbol, start))
    except RuntimeError as e:
        f, fmp_error = price_frame([]), e
    if yahoo is None:
        if fmp_error:
            raise fmp_error
        return f, empty
    try:
        y = price_frame(yahoo.eod_prices(symbol, start))
    except YahooError as e:
        if fmp_error:
            raise fmp_error
        log(f"  {symbol}: Yahoo prices unavailable ({e}); using FMP only")
        return f, empty
    if f.empty:
        if y.empty:
            if fmp_error:
                raise fmp_error
            return f, empty
        log(f"  {symbol}: no FMP prices" + (f" ({fmp_error})" if fmp_error else "") + "; using Yahoo's")
        return y, y.assign(symbol=symbol)[["symbol", "date", "close"]]
    y_in = y[(y["date"] >= f["date"].min()) & (y["date"] <= f["date"].max())]
    both = f.merge(y_in, on="date", suffixes=("_f", "_y"))
    if len(both) and float((both["close_f"] / both["close_y"] - 1).abs().median()) > FILL_AGREEMENT:
        log(f"  {symbol}: FMP and Yahoo closes disagree (different adjustment?); not filling from Yahoo")
        return f, empty
    gaps = y_in[~y_in["date"].isin(f["date"])]
    if gaps.empty:
        return f, empty
    out = pd.concat([f, gaps], ignore_index=True).sort_values("date").reset_index(drop=True)
    return out, gaps.assign(symbol=symbol)[["symbol", "date", "close"]]


def load_prices(symbols, refresh: bool = False, use_yahoo: bool = True) -> dict[str, pd.DataFrame]:
    """Daily split-adjusted closes per symbol: FMP first, Yahoo filling gaps (both from their caches)."""
    cfg = load_config()
    fmp = FMPClient(refresh=refresh)
    yahoo = YahooClient(refresh=refresh) if use_yahoo else None
    return {s: daily_closes(s, cfg["prices_from"], fmp, yahoo)[0] for s in sorted(set(symbols))}
