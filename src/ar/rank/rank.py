"""SPEC_ranking_tool §5 - rank the firms on one stock by the mean closest gap of their last (up to) 3 calls.

A firm is ranked on the matured calls it has, from `min_calls_to_rank` up to `n_calls`
(select.pick_last decides which). Every listed firm also gets its most recent prediction
as of `as_of` (latest_*), matured or not, reiterations included: it is the firm's current view.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# (wide-column suffix, source column)
CALL_FIELDS = [("date", "call_date"), ("target", "adj_target"), ("price_at_call", "price_at_call"),
               ("boldness_pct", "boldness_pct"), ("closest_gap_pct", "closest_gap_pct"),
               ("closest_date", "closest_date"), ("hit", "hit"), ("gap_12m_pct", "gap_12m_pct"),
               ("hold_vs_target_pct", "hold_avg_vs_target_pct"), ("hold_share_pct", "hold_share_beyond_pct"),
               ("held", "held")]
LATEST_COLUMNS = ["latest_date", "latest_target", "latest_rating", "latest_action", "latest_vs_close_pct"]
AVG_COLUMNS = ["avg_closest_gap_pct", "hits", "hits_held", "avg_days_to_closest", "avg_boldness_pct",
               "avg_gap_12m_pct"]
NOT_LISTED = ("tier_excluded", "after_as_of")          # not a call by this firm on this stock as of as_of
NOT_SCORED = NOT_LISTED + ("reiteration_excluded",)


def columns(n: int) -> list[str]:
    cols = ["rank", "firm", "n_matured_calls", "ranked", "n_calls_used"]
    for k in range(1, n + 1):
        cols += [f"call{k}_{s}" for s, _ in CALL_FIELDS]
    return cols + LATEST_COLUMNS + AVG_COLUMNS


def rank_stock(calls: pd.DataFrame, n: int, last_close: float | None = None) -> pd.DataFrame:
    """calls: one symbol's rows after select.pick_last. One row per firm, ranked firms first.
    last_close: the stock's close on as_of, for latest_vs_close_pct."""
    listed = calls[~calls["reason"].isin(NOT_LISTED)]
    rows = []
    for firm, g in listed.groupby("firm", sort=True):
        scored = g[~g["reason"].isin(NOT_SCORED + ("too_close", "not_matured"))]
        shown = g[g["call_slot"].notna()].sort_values("call_slot")
        row = {"firm": firm, "n_matured_calls": int(scored["matured"].sum()),
               "ranked": int((g["reason"] == "used").any()), "n_calls_used": int((g["reason"] == "used").sum())}
        for r in shown.itertuples():
            for s, src in CALL_FIELDS:
                row[f"call{int(r.call_slot)}_{s}"] = getattr(r, src)
        last = g.sort_values(["call_date", "published_ts", "call_id"]).iloc[-1]
        row.update(latest_date=last["call_date"], latest_target=last["adj_target"], latest_rating=last["rating"],
                   latest_action=last["action"],
                   latest_vs_close_pct=(last["adj_target"] / last_close - 1) * 100 if last_close else np.nan)
        if row["ranked"]:
            row.update(avg_closest_gap_pct=shown["closest_gap_pct"].mean(), hits=int(shown["hit"].sum()),
                       hits_held=int(shown["held"].fillna(0).astype(int).sum()) if "held" in shown else 0,
                       avg_days_to_closest=float(shown["days_to_closest"].astype(float).mean()),
                       avg_boldness_pct=shown["boldness_pct"].mean(), avg_gap_12m_pct=shown["gap_12m_pct"].mean())
        rows.append(row)
    t = pd.DataFrame(rows, columns=columns(n)[1:])
    ranked = t[t["ranked"] == 1].sort_values(["avg_closest_gap_pct", "hits", "avg_boldness_pct", "firm"],
                                             ascending=[True, False, False, True])
    ranked = ranked.assign(rank=np.arange(1, len(ranked) + 1))
    unranked = t[t["ranked"] == 0].sort_values(["n_matured_calls", "firm"], ascending=[False, True])
    out = pd.concat([ranked, unranked], ignore_index=True)
    for c in ("rank", "hits", "hits_held") + tuple(f"call{k}_{s}" for k in range(1, n + 1) for s in ("hit", "held")):
        out[c] = out[c].astype("Int64")
    for c in ("latest_rating", "latest_action"):
        out[c] = out[c].astype(object).where(out[c].notna(), None)
    return out[columns(n)]
