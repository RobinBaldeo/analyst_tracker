"""SPEC_ranking_tool §4 - score each call against the 252 trading days after price_at_call_date.

Prices are FMP split-adjusted closes, so the target used is `adj_target` (the
target restated for later splits). Prices after `as_of` are cut off first, so a
call is `matured` only if its whole window is known by `as_of`.

After a hit (after_hit): the closes on the trading days after the first close at or beyond the
target, up to `hold_days` calendar days later. hold_avg_vs_target_pct = their average vs the target;
hold_share_beyond_pct = share of them still at or beyond it (above for a bullish target, below for
a bearish one); held = 1 if their average stayed at or beyond the target, set only once all
`hold_days` have passed by as_of (hold_complete = 1).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

HOLD_COLUMNS = ["hold_avg_close", "hold_avg_vs_target_pct", "hold_share_beyond_pct", "hold_days_n",
                "hold_complete", "held"]
SCORE_COLUMNS = ["matured", "boldness_pct", "closest_gap_pct", "closest_date", "days_to_closest", "hit",
                 "first_hit_date", "gap_12m_pct", "window_end_date"] + HOLD_COLUMNS


def after_hit(dates: np.ndarray, close: np.ndarray, k: int, target: float, bullish: bool,
              hold_days: int) -> dict:
    """How the price did in the `hold_days` calendar days after the first close at or beyond the
    target (index k). Empty dict if no trading day after the hit is known yet."""
    end = dates[k] + np.timedelta64(int(hold_days), "D")
    j = int(np.searchsorted(dates, end, "right"))
    w = close[k + 1: j]
    if not len(w):
        return {}
    avg = float(w.mean())
    beyond = w >= target if bullish else w <= target
    complete = int(dates[-1] >= end)
    return {"hold_avg_close": avg, "hold_avg_vs_target_pct": (avg / target - 1) * 100,
            "hold_share_beyond_pct": float(beyond.mean() * 100), "hold_days_n": int(len(w)),
            "hold_complete": complete,
            "held": (int(avg >= target) if bullish else int(avg <= target)) if complete else None}


DATE_COLUMNS = ["closest_date", "first_hit_date", "window_end_date"]


def score_symbol(calls: pd.DataFrame, prices: pd.DataFrame | None, window_days: int,
                 hold_days: int = 30) -> pd.DataFrame:
    if prices is None:
        prices = pd.DataFrame({"date": pd.Series(dtype="datetime64[ns]"), "close": pd.Series(dtype=float)})
    dates = prices["date"].to_numpy(dtype="datetime64[ns]")
    close = prices["close"].to_numpy(dtype=float)
    n = len(close)
    rows = []
    for r in calls.itertuples():
        target, pac = float(r.adj_target), float(r.price_at_call)
        rec = dict.fromkeys(SCORE_COLUMNS)
        rec["boldness_pct"] = (target / pac - 1) * 100
        i0 = -1
        if pd.notna(r.price_at_call_date):
            i0 = int(np.searchsorted(dates, np.datetime64(pd.Timestamp(r.price_at_call_date), "ns"), "right")) - 1
        rec["matured"] = int(i0 >= 0 and i0 + window_days < n)
        if rec["matured"]:
            window = close[i0 + 1: i0 + window_days + 1]            # trading days 1..252
            reached = np.flatnonzero(window >= target if target >= pac else window <= target)
            if reached.size:
                k = int(reached[0])
                rec["closest_gap_pct"], rec["hit"] = 0.0, 1
                rec["first_hit_date"] = dates[i0 + 1 + k]
                rec.update(after_hit(dates, close, i0 + 1 + k, target, target >= pac, hold_days))
            else:
                k = int(np.argmin(np.abs(window / target - 1)))     # first day of the smallest gap
                rec["closest_gap_pct"], rec["hit"] = float(abs(window[k] / target - 1) * 100), 0
            rec["closest_date"] = dates[i0 + 1 + k]
            rec["days_to_closest"] = k + 1
            rec["gap_12m_pct"] = float((window[-1] / target - 1) * 100)
            rec["window_end_date"] = dates[i0 + window_days]
        rows.append(rec)
    out = pd.DataFrame(rows, index=calls.index, columns=SCORE_COLUMNS)
    for c in DATE_COLUMNS:
        out[c] = pd.to_datetime(out[c])
    for c in ("boldness_pct", "closest_gap_pct", "gap_12m_pct", "hold_avg_close", "hold_avg_vs_target_pct",
              "hold_share_beyond_pct"):
        out[c] = out[c].astype(float)
    for c in ("hit", "days_to_closest", "hold_days_n", "hold_complete", "held"):
        out[c] = out[c].astype("Int64")
    out["matured"] = out["matured"].astype(int)
    return out


def score_calls(calls: pd.DataFrame, prices: dict[str, pd.DataFrame], window_days: int,
                as_of: pd.Timestamp | None = None, hold_days: int = 30) -> pd.DataFrame:
    parts = []
    for sym, g in calls.groupby("symbol", sort=False):
        p = prices.get(sym)
        if p is not None and as_of is not None:
            p = p[p["date"] <= as_of]
        parts.append(score_symbol(g, p, window_days, hold_days))
    scored = pd.concat(parts).reindex(calls.index) if parts else pd.DataFrame(columns=SCORE_COLUMNS)
    return pd.concat([calls, scored], axis=1)
