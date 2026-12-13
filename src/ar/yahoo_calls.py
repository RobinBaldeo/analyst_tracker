"""Yahoo price-target calls: normalise, check, and merge under the FMP calls.

FMP is the primary source. A Yahoo call is added only when FMP's cleaned calls have no call from
the same firm on the same stock within `yahoo_match_days` calendar days; otherwise it is dropped as
`in_fmp` (dup_of = the FMP call_id). Every row carries data_source = "yahoo".

Yahoo rows are structured (firm, target, prior target, grades), so they skip the headline checks
and enter as tier B. Their own checks, in this order (the first that applies is the drop_reason):

  before_start   call_date before config start_date
  no_target      Yahoo gives no price target (a rating change only)
  no_price_data  no close before the call date
  out_of_band    adj_target / price_at_call outside config target_band
  duplicate      same firm, within dedup_window_days and dedup_target_tolerance of an earlier Yahoo row
  in_fmp         FMP already has this firm's call (see above)

Dates: Yahoo's timestamp is when Yahoo recorded the action, often hours after the note came out,
so a row is treated as date-only on its US/Eastern date: the price at the call is the close of the
trading day before (never a close the analyst could not have seen).
Targets are as published, so they are split-adjusted here like FMP's (target / later split factors).
"""
from __future__ import annotations

import hashlib
import math
from collections import Counter

import pandas as pd

from .prices import ET, call_date, price_at_call, split_factor_after

YAHOO_REASONS = ["before_start", "no_target", "no_price_data", "out_of_band", "duplicate", "in_fmp"]
RATING_ACTION = {"up": "upgraded", "down": "downgraded", "init": "initiated"}
PT_ACTION = {"Raises": "raised", "Lowers": "lowered"}


def firm_names(rows: list[dict]) -> list[str]:
    return [r["firm"].strip() for r in rows if isinstance(r.get("firm"), str) and r["firm"].strip()]


def action_of(rating_action, pt_action) -> str:
    if rating_action in RATING_ACTION:
        return RATING_ACTION[rating_action]
    if pt_action in PT_ACTION:
        return PT_ACTION[pt_action]
    if pt_action == "Maintains":
        return "reiterated" if rating_action == "reit" else "maintained"
    return "other"


def yahoo_frame(rows: list[dict], symbol: str) -> pd.DataFrame:
    """Raw Yahoo rows -> one row per action with a stable call_id."""
    df = pd.DataFrame(rows, columns=["grade_ts", "firm", "to_grade", "from_grade", "action", "pt_action",
                                     "target", "prior_target"])
    seen: Counter = Counter()
    ids = []
    for r in df.itertuples(index=False):
        h = hashlib.sha1("|".join([symbol, "yahoo"] + [str(v) for v in r]).encode("utf-8")).hexdigest()[:12]
        seen[h] += 1
        ids.append(f"{symbol}-y{h}" + (f"-{seen[h]}" if seen[h] > 1 else ""))
    df.insert(0, "call_id", ids)
    df.insert(1, "symbol", symbol)
    return df


def clean_yahoo(raw: pd.DataFrame, prices: pd.DataFrame, splits: pd.DataFrame, resolver, cfg: dict,
                fmp_clean: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """One stock's Yahoo rows with the calls_clean columns plus drop_reason / all_reasons / dup_of."""
    if raw.empty:
        return pd.DataFrame(columns=columns)
    df = raw.copy()
    trading_days = pd.DatetimeIndex(prices["date"])
    et_dates = [pd.Timestamp(t).tz_convert(ET).date() for t in df["grade_ts"]]
    # date-only stamp (00:00 UTC on the ET date): call_date = that date, price = the close before it
    df["published_ts"] = [pd.Timestamp(d).tz_localize("UTC") for d in et_dates]
    df["call_date"] = [call_date(ts, trading_days) for ts in df["published_ts"]]
    pac = [price_at_call(prices, ts) for ts in df["published_ts"]]
    df["price_at_call_date"] = [p[0] for p in pac]
    df["price_at_call"] = [p[1] for p in pac]

    df["firm_api"] = [resolver.firm(f) or str(f).strip() for f in df["firm"]]
    df["firm"] = df["firm_api"]
    tgt = df["target"].astype(float)
    prior = df["prior_target"].astype(float)
    df["target"] = tgt.where(tgt > 0)
    df["prev_target"] = prior.where(prior > 0)
    factor = pd.Series([split_factor_after(splits, d) for d in et_dates], index=df.index)
    df["adj_target"] = df["target"] / factor
    df["adj_prev_target"] = df["prev_target"] / factor
    df["action"] = [action_of(a, p) for a, p in zip(df["action"], df["pt_action"])]
    df["rating"] = df["to_grade"]
    same = (df["prev_target"].notna() & ((df["target"] / df["prev_target"] - 1).abs()
                                         <= float(cfg["dedup_target_tolerance"])))
    df["is_reiteration"] = ((df["pt_action"] == "Maintains") | same).astype(int)
    df["aggressiveness"] = [math.log(a / p) if pd.notna(a) and pd.notna(p) and a > 0 and p > 0 else None
                            for a, p in zip(df["adj_target"], df["price_at_call"])]

    lo, hi = cfg["target_band"]
    ratio = df["adj_target"] / df["price_at_call"]
    flags = pd.DataFrame(index=df.index)
    flags["no_target"] = df["target"].isna()
    flags["no_price_data"] = df["price_at_call"].isna()
    flags["out_of_band"] = ~flags["no_target"] & ~flags["no_price_data"] & ~ratio.between(lo, hi)
    flags["before_start"] = pd.to_datetime(df["call_date"]) < pd.Timestamp(cfg["start_date"])
    df["dup_of"] = None

    # Yahoo-internal duplicates: same firm, close in time and target, among rows still alive
    alive = ~flags[["no_target", "no_price_data", "out_of_band"]].any(axis=1)
    flags["duplicate"] = False
    win, tol = int(cfg["dedup_window_days"]), float(cfg["dedup_target_tolerance"])
    order = df[alive].assign(_d=pd.to_datetime(df["call_date"])).sort_values(["firm", "_d", "grade_ts", "call_id"])
    for _, g in order.groupby("firm", sort=False):
        kept = []
        for idx, d, t, cid in zip(g.index, g["_d"], g["adj_target"], g["call_id"]):
            hit = next((k for k in kept if (d - k[0]).days <= win and abs(t / k[1] - 1) <= tol), None)
            if hit:
                flags.at[idx, "duplicate"] = True
                df.at[idx, "dup_of"] = hit[2]
            else:
                kept.append((d, t, cid))

    # FMP wins: same stock, same firm, within yahoo_match_days
    flags["in_fmp"] = False
    days = int(cfg.get("yahoo_match_days", 3))
    f = fmp_clean.assign(_d=pd.to_datetime(fmp_clean["call_date"]))
    by_firm = {k: g for k, g in f.groupby("firm")}
    for idx, firm, d in zip(df.index, df["firm"], pd.to_datetime(df["call_date"])):
        g = by_firm.get(firm)
        if g is None:
            continue
        near = g[(g["_d"] - d).abs() <= pd.Timedelta(days=days)]
        if len(near):
            flags.at[idx, "in_fmp"] = True
            if df.at[idx, "dup_of"] is None:
                df.at[idx, "dup_of"] = near.iloc[(near["_d"] - d).abs().argmin()]["call_id"]

    df["all_reasons"] = [";".join(r for r in YAHOO_REASONS if row[r]) or None for _, row in flags.iterrows()]
    df["drop_reason"] = [next((r for r in YAHOO_REASONS if row[r]), None) for _, row in flags.iterrows()]
    df.loc[~flags["duplicate"] & ~flags["in_fmp"], "dup_of"] = None

    df["tier"] = "B"
    df["title_status"] = "yahoo"
    df["source"] = "Yahoo Finance"
    df["data_source"] = "yahoo"
    df["api_firm_original"] = raw["firm"]
    df["api_target_original"] = raw["target"]
    df["published_ts"] = pd.to_datetime(df["published_ts"], utc=True)
    for c in columns:
        if c not in df:
            df[c] = None
    return df[columns]
