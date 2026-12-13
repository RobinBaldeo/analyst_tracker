"""SPEC_ranking_tool §3 - which calls count.

Two passes, with scoring (score.py) in between because "last 3" needs `matured`:

  prefilter()  tier_excluded, after_as_of, reiteration_excluded, then the spacing rule (too_close)
  pick_last()  not_matured, within_gap_of_used (closer than gap_days to a picked call), older_than_last_3,
               firm_not_ranked (fewer than min_calls_to_rank), used

Every call gets exactly one `reason`; `used_in_ranking` is 1 only for reason "used".
`call_slot` 1..n numbers the calls shown for a firm, oldest first.
"""
from __future__ import annotations

import pandas as pd

ORDER = ["symbol", "firm", "call_date", "published_ts", "call_id"]
EXCLUDED = ("tier_excluded", "reiteration_excluded", "after_as_of")   # never listed on the stock


def prefilter(calls: pd.DataFrame, cfg: dict, as_of: pd.Timestamp | None) -> pd.DataFrame:
    df = calls.reset_index(drop=True).copy()
    df["call_date"] = pd.to_datetime(df["call_date"])
    df["reason"] = pd.Series([None] * len(df), dtype=object)
    df["kept_call_id"] = pd.Series([None] * len(df), dtype=object)
    df.loc[~df["tier"].isin(cfg["tiers"]), "reason"] = "tier_excluded"
    if as_of is not None:      # before the reiteration check: nothing after as_of may show anywhere
        df.loc[df["reason"].isna() & (df["call_date"] > as_of), "reason"] = "after_as_of"
    if not cfg["include_reiterations"]:
        df.loc[df["reason"].isna() & (df["is_reiteration"] == 1), "reason"] = "reiteration_excluded"
    space(df, int(cfg["min_gap_days"]))
    return df


def space(df: pd.DataFrame, min_gap_days: int) -> None:
    """Per firm x stock, keep the first call, then only calls >= min_gap_days after the last kept one."""
    live = df[df["reason"].isna()].sort_values(ORDER)
    for _, g in live.groupby(["symbol", "firm"], sort=False):
        kept_date, kept_id = None, None
        for idx, d, cid in zip(g.index, g["call_date"], g["call_id"]):
            if kept_date is None or (d - kept_date).days >= min_gap_days:
                kept_date, kept_id = d, cid
            else:
                df.at[idx, "reason"] = "too_close"
                df.at[idx, "kept_call_id"] = kept_id


def pick_last(df: pd.DataFrame, n: int, min_rank: int | None = None, gap_days: int = 0) -> pd.DataFrame:
    """After scoring: each firm's n most recent matured calls on a stock, at least `gap_days` apart.

    Picks backward from the firm's newest matured call: the newest, then the newest call made at least
    `gap_days` calendar days before the last pick, and so on, up to n. With gap_days = 365 the picked
    calls' 12-month scoring windows don't overlap. A skipped call newer than the oldest pick gets
    reason `within_gap_of_used`; older ones `older_than_last_{n}`. A firm with fewer than `min_rank`
    (default n) picks is listed but not ranked."""
    min_rank = n if min_rank is None else min_rank
    df = df.copy()
    df.loc[df["reason"].isna() & (df["matured"] == 0), "reason"] = "not_matured"
    mat = df[df["reason"].isna()].sort_values(ORDER)
    df["call_slot"] = pd.array([pd.NA] * len(df), dtype="Int64")
    for _, g in mat.groupby(["symbol", "firm"], sort=False):
        picks = []
        for idx, d in zip(g.index[::-1], g["call_date"].iloc[::-1]):           # newest first
            if len(picks) == n:
                break
            if not picks or (picks[-1][1] - d).days >= gap_days:
                picks.append((idx, d))
        oldest = picks[-1][1]
        chosen = [i for i, _ in picks]
        for idx, d in zip(g.index, g["call_date"]):
            if idx not in chosen:
                older = len(picks) == n and d < oldest                             # beyond the n-th pick
                df.at[idx, "reason"] = f"older_than_last_{n}" if older else "within_gap_of_used"
        full = len(picks) >= min_rank
        for slot, idx in enumerate(reversed(chosen), start=1):                   # call1 = oldest
            df.at[idx, "call_slot"] = slot
            df.at[idx, "reason"] = "used" if full else "firm_not_ranked"
    df["used_in_ranking"] = (df["reason"] == "used").astype(int)
    return df
