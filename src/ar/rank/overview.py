"""Data files for the ranking overview page (spec/SPEC_ranking_tool.md outputs, reshaped).

    python -m ar.rank.overview BA                                   # -> artifacts/ranking/overview/BA/
    python -m ar.rank.overview GOOGL MSFT WM V AMZN WFC BA --name reports

Reads data/processed/ranking_calls.parquet (written by `python -m ar.rank.cli`), the cached FMP
prices and company profiles, and writes one set of files for all the symbols given, each
{"rows": [...], "meta": [...]} with this file's code in meta so a reader can rerun it.
Every row has a `symbol` column (except context.json, which covers all stocks):

  summary.json      one row per stock: company, as_of, last close, call counts, Street view
  prices.json       daily split-adjusted close from 2 months before the stock's first call
  ranking.json      one row per firm x stock (ranked first), as {SYMBOL}_ranking.csv, with latest prediction
  calls.json        every call with its score and the ranking decision
  latest.json       each firm's latest target in the 365 days up to as_of
  track.json        one row per firm x stock: every target it set (reiterations aside) and how many
                    were met, never met or are still open - the firm's track record
  revisions.json    one row per stock x window (30, 90, 180 days to as_of): how many firms raised,
                    lowered or kept their target, or started coverage, in that window
  context.json      all stocks: hit rate and closest gap by boldness bucket and by call year

Track record (calls.json `outcome`, track.json): every call except tier-excluded ones and
reiterations is listed (`in_track`); it is `counted` unless it came within 30 days of the firm's
previous counted call on the stock (the ranking's spacing, reason `too_close`), so a string of
updates during one move counts once. A call is `met` once a daily close reaches its target
within 252 trading days of the call (even if the window is still running), `missed` when the
whole window has passed without that, and `open` otherwise (`days_left` trading days to go).
For a met target, hold_* (score.after_hit) say how the price did in the `hold_days` calendar days
after it was first reached; track.json counts the met targets whose average close over those days
stayed at or beyond the target (`held`, of `held_decided` whose days have all passed).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import ARTIFACTS_DIR, CLEAN_FILE, PROCESSED_DIR, RAW_DIR, ROOT, load_config
from ..prices import load_prices
from .cli import CALLS_FILE, RANKING_CONFIG_FILE
from .rank import rank_stock
from .score import HOLD_COLUMNS, after_hit

OUT = ARTIFACTS_DIR / "ranking" / "overview"
LISTED_OUT = ("tier_excluded", "reiteration_excluded")   # not a call the firm can be scored on
CALL_COLUMNS = ["symbol", "call_id", "firm", "firm_rank", "call_date", "action", "rating", "tier", "is_reiteration",
                "adj_target", "price_at_call", "boldness_pct", "matured", "closest_gap_pct", "closest_date",
                "close_at_closest", "days_to_closest", "hit", "first_hit_date", "gap_12m_pct", "window_end_date",
                "reason", "kept_call_id", "call_slot", "used_in_ranking",
                "analyst", "in_track", "counted", "outcome", "outcome_date", "best_close", "best_gap_pct", "best_date",
                "days_left", "news_url", "data_source"] + HOLD_COLUMNS
TRACK_OUT = ("tier_excluded", "reiteration_excluded", "after_as_of")


def clean(v):
    if v is None or v is pd.NaT or v is pd.NA or (isinstance(v, float) and np.isnan(v)):
        return None
    if isinstance(v, pd.Timestamp):
        return v.strftime("%Y-%m-%d")
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, (np.floating, float)):
        return round(float(v), 4)
    return v


def records(df: pd.DataFrame) -> list[dict]:
    return [{k: clean(v) for k, v in r.items()} for r in df.to_dict("records")]


def write(path: Path, rows: list[dict], inputs: str) -> None:
    code = Path(__file__).read_text(encoding="utf-8")
    meta = [{"label": "overview.py", "value": code, "type": "code", "lang": "python"},
            {"label": "Input", "value": inputs}]
    path.write_text(json.dumps({"rows": rows, "meta": meta}, ensure_ascii=False, separators=(",", ":")),
                    encoding="utf-8")


def company_name(sym: str) -> str:
    path = RAW_DIR / "profile" / f"{sym}.json"
    if path.exists():
        prof = json.loads(path.read_text(encoding="utf-8"))
        prof = prof[0] if isinstance(prof, list) and prof else prof
        if isinstance(prof, dict) and prof.get("companyName"):
            return prof["companyName"]
    return sym


def analyst_names(sym: str, calls: pd.DataFrame) -> pd.Series:
    """Analyst name per call, from the raw FMP news row it came from (news URL + firm as FMP spelled it)."""
    path = RAW_DIR / "price_target_news" / f"{sym}.json"
    clean_rows = pd.read_parquet(CLEAN_FILE, columns=["call_id", "news_url", "api_firm_original"])
    meta = calls[["call_id"]].merge(clean_rows, on="call_id", how="left").set_index("call_id")
    names, by_url = {}, {}
    if path.exists():
        for r in json.loads(path.read_text(encoding="utf-8")):
            name = (r.get("analystName") or "").strip()
            if name:
                names[(r.get("newsURL"), r.get("analystCompany"))] = name
                by_url.setdefault(r.get("newsURL"), set()).add(name)
    def one(cid):
        url, firm = meta.at[cid, "news_url"], meta.at[cid, "api_firm_original"]
        if (url, firm) in names:
            return names[(url, firm)]
        alt = by_url.get(url, set())
        return next(iter(alt)) if len(alt) == 1 else None
    return pd.Series([one(c) for c in calls["call_id"]], index=calls.index, dtype=object), \
        meta["news_url"].reindex(calls["call_id"]).to_numpy()


def outcomes(calls: pd.DataFrame, prices: pd.DataFrame, window: int, hold_days: int = 30) -> pd.DataFrame:
    """Met / missed / open for every call, using the prices known by as_of (already cut)."""
    dates = prices["date"].to_numpy(dtype="datetime64[ns]")
    close = prices["close"].to_numpy(dtype=float)
    n = len(close)
    rows = []
    for r in calls.itertuples():
        rec = {"outcome": None, "outcome_date": None, "best_close": None, "best_gap_pct": None,
               "best_date": None, "days_left": None}
        if pd.notna(r.price_at_call_date) and pd.notna(r.adj_target) and pd.notna(r.price_at_call):
            target, pac = float(r.adj_target), float(r.price_at_call)
            i0 = int(np.searchsorted(dates, np.datetime64(pd.Timestamp(r.price_at_call_date), "ns"), "right")) - 1
            end = min(i0 + window, n - 1)
            w = close[i0 + 1: end + 1]
            if i0 >= 0 and len(w):
                reached = np.flatnonzero(w >= target if target >= pac else w <= target)
                if reached.size:
                    k = int(reached[0])
                    rec.update(outcome="met", outcome_date=pd.Timestamp(dates[i0 + 1 + k]), best_gap_pct=0.0)
                    rec.update(after_hit(dates, close, i0 + 1 + k, target, target >= pac, hold_days))
                else:
                    k = int(np.argmin(np.abs(w / target - 1)))
                    rec.update(outcome="missed" if i0 + window < n else "open",
                               best_gap_pct=float(abs(w[k] / target - 1) * 100))
                    if rec["outcome"] == "open":
                        rec["days_left"] = int(i0 + window - (n - 1))
                rec["best_close"], rec["best_date"] = float(w[k]), pd.Timestamp(dates[i0 + 1 + k])
            elif i0 >= 0:
                rec.update(outcome="open", days_left=window)
        rows.append(rec)
    out = pd.DataFrame(rows, index=calls.index, columns=["outcome", "outcome_date", "best_close", "best_gap_pct",
                                                         "best_date", "days_left"] + HOLD_COLUMNS)
    for c in ("hold_days_n", "hold_complete", "held"):
        out[c] = out[c].astype("Int64")
    return out


REVISION_WINDOWS = (30, 90, 180)
REVISION_TOLERANCE = 0.005      # a target within 0.5% of the firm's previous one is unchanged


def revisions(calls: pd.DataFrame, as_of: pd.Timestamp, tiers) -> pd.DataFrame:
    """Per window: each firm that set a target in the `days` up to as_of, its newest target there
    against its last target before the window began - raised, lowered, unchanged, or new coverage
    (no earlier target). Every firm counts once; reiterations count (as unchanged)."""
    c = calls[calls["tier"].isin(tiers) & (calls["call_date"] <= as_of) & calls["adj_target"].notna()]
    c = c.sort_values(["call_date", "published_ts", "call_id"])
    rows = []
    for days in REVISION_WINDOWS:
        start = as_of - pd.Timedelta(days=days)
        inside = c[c["call_date"] > start].groupby("firm")["adj_target"].last()
        before = c[c["call_date"] <= start].groupby("firm")["adj_target"].last().reindex(inside.index)
        ch = inside / before - 1
        raised, lowered = int((ch > REVISION_TOLERANCE).sum()), int((ch < -REVISION_TOLERANCE).sum())
        new = int(before.isna().sum())
        firms = len(inside)
        pct = lambda k: 100 * k / firms if firms else None
        rows.append({"window_days": days, "from_date": start + pd.Timedelta(days=1), "firms": firms,
                     "raised": raised, "lowered": lowered, "unchanged": firms - raised - lowered - new,
                     "new_coverage": new, "raised_pct": pct(raised), "lowered_pct": pct(lowered),
                     "unchanged_pct": pct(firms - raised - lowered - new), "new_pct": pct(new),
                     "median_change_pct": float(ch.median() * 100) if ch.notna().any() else None})
    return pd.DataFrame(rows)


def track(calls: pd.DataFrame) -> pd.DataFrame:
    """Per firm: every counted target it set and how it turned out (updates within 30 days listed apart)."""
    t = calls[calls["in_track"] == 1].sort_values(["call_date", "published_ts", "call_id"])
    rows = []
    for firm, listed in t.groupby("firm", sort=False):
        names = [x for x in listed["analyst"].iloc[::-1].dropna().unique()]
        g = listed[listed["counted"] == 1]
        met, missed, opn = (int((g["outcome"] == o).sum()) for o in ("met", "missed", "open"))
        hm = g[(g["outcome"] == "met") & (g["hold_complete"] == 1)]
        rows.append({"firm": firm, "firm_rank": listed["firm_rank"].iloc[0],
                     "analyst_latest": names[0] if names else None,
                     "analysts": "; ".join(names) if names else None, "targets": len(g),
                     "updates_not_counted": len(listed) - len(g), "met": met,
                     "missed": missed, "open": opn, "decided": met + missed,
                     "met_rate_pct": 100 * met / (met + missed) if met + missed else None,
                     "held": int(hm["held"].sum()), "held_decided": len(hm),
                     "hold_avg_vs_target_pct": float(hm["hold_avg_vs_target_pct"].mean()) if len(hm) else None,
                     "first_call": g["call_date"].min(), "last_call": g["call_date"].max(),
                     "record": "".join({"met": "M", "missed": "X", "open": "o"}.get(o, "?") for o in g["outcome"])})
    out = pd.DataFrame(rows, columns=["firm", "firm_rank", "analyst_latest", "analysts", "targets",
                                      "updates_not_counted", "met", "missed",
                                      "open", "decided", "met_rate_pct", "held", "held_decided",
                                      "hold_avg_vs_target_pct", "first_call", "last_call", "record"])
    out["_r"] = out["met_rate_pct"].fillna(-1)
    return out.sort_values(["decided", "_r", "targets", "firm"], ascending=[False, False, False, True]) \
        .drop(columns="_r").reset_index(drop=True)


def stock(sym: str, allc: pd.DataFrame, prices: pd.DataFrame, cfg: dict, as_of: pd.Timestamp) -> dict:
    n = int(cfg["n_calls"])
    calls = allc[allc["symbol"] == sym].copy()
    prices = prices[prices["date"] <= as_of]
    last_close = float(prices["close"].iloc[-1])

    # ranking (firms with 1-2 matured calls ranked on those; latest_* = most recent prediction)
    t = rank_stock(calls, n, last_close)
    last_used = calls[calls["reason"] == "used"].groupby("firm")["call_date"].max().rename("last_scored_call")
    t = t.join(last_used, on="firm")

    close_on = prices.set_index("date")["close"]
    calls = calls.join(t.set_index("firm")["rank"].rename("firm_rank"), on="firm")
    calls["close_at_closest"] = close_on.reindex(calls["closest_date"]).to_numpy()
    calls["analyst"], calls["news_url"] = analyst_names(sym, calls)
    calls["in_track"] = (~calls["reason"].isin(TRACK_OUT)).astype(int)
    calls["counted"] = ((calls["in_track"] == 1) & (calls["reason"] != "too_close")).astype(int)
    calls = calls.drop(columns=[c for c in HOLD_COLUMNS if c in calls])     # recomputed for every met target
    calls = calls.join(outcomes(calls, prices, int(cfg["window_days"]), int(cfg.get("hold_days", 30))))
    calls.loc[calls["in_track"] == 0, ["outcome", "outcome_date", "best_close", "best_gap_pct", "best_date",
                                       "days_left"] + HOLD_COLUMNS] = None
    tr = track(calls)
    c = calls.sort_values(["call_date", "firm"])[CALL_COLUMNS].rename(columns={"adj_target": "target"})

    p = prices[prices["date"] >= calls["call_date"].min() - pd.DateOffset(months=2)][["date", "close"]]

    # latest target per firm, last 365 days (tier A/B, reiterations included: it is the firm's current view)
    recent = calls[(calls["call_date"] > as_of - pd.Timedelta(days=365)) & (calls["tier"].isin(cfg["tiers"]))
                   & (calls["call_date"] <= as_of)]
    latest = recent.sort_values(["call_date", "published_ts", "call_id"]).groupby("firm").tail(1)
    latest = latest.assign(upside_pct=(latest["adj_target"] / last_close - 1) * 100)
    latest = latest.sort_values(["firm_rank", "firm"], na_position="last")
    latest = latest[["firm", "firm_rank", "call_date", "adj_target", "rating", "action", "upside_pct"]] \
        .rename(columns={"adj_target": "target"})

    ranked = t[t["ranked"] == 1]
    top = ranked.iloc[0] if len(ranked) else None
    med = float(latest["target"].median()) if len(latest) else None
    summary = {
        "symbol": sym, "company": company_name(sym), "as_of": as_of, "last_close": last_close,
        "last_close_date": prices["date"].iloc[-1], "calls_total": len(calls),
        "calls_matured": int(calls["matured"].sum()), "calls_used": int(calls["used_in_ranking"].sum()),
        "firms_ranked": len(ranked), "firms_not_ranked": int((t["ranked"] == 0).sum()),
        "firms_ranked_full": int((ranked["n_calls_used"] == n).sum()),
        "firms_ranked_partial": int((ranked["n_calls_used"] < n).sum()),
        "top_firm": None if top is None else top["firm"],
        "top_firm_avg_gap_pct": None if top is None else top["avg_closest_gap_pct"],
        "top_firm_calls_used": None if top is None else top["n_calls_used"],
        "top_firm_last_scored_call": None if top is None else top["last_scored_call"],
        "street_firms": len(latest), "street_median_target": med,
        "street_low_target": float(latest["target"].min()) if len(latest) else None,
        "street_high_target": float(latest["target"].max()) if len(latest) else None,
        "street_median_upside_pct": (med / last_close - 1) * 100 if med else None,
        "ranked_median_gap_pct": float(ranked["avg_closest_gap_pct"].median()) if len(ranked) else None,
        "track_targets": int(tr["targets"].sum()), "track_met": int(tr["met"].sum()),
        "track_missed": int(tr["missed"].sum()), "track_open": int(tr["open"].sum()),
        "track_met_rate_pct": 100 * tr["met"].sum() / tr["decided"].sum() if tr["decided"].sum() else None,
        "track_held": int(tr["held"].sum()), "track_held_decided": int(tr["held_decided"].sum()),
        "track_held_rate_pct": 100 * tr["held"].sum() / tr["held_decided"].sum() if tr["held_decided"].sum() else None,
        "hold_days": int(cfg.get("hold_days", 30)),
    }
    tag = lambda df: df.assign(symbol=sym)[["symbol"] + [x for x in df.columns if x != "symbol"]]
    return {"summary": pd.DataFrame([summary]), "prices": tag(p), "ranking": tag(t), "calls": c,
            "latest": tag(latest), "track": tag(tr), "revisions": tag(revisions(calls, as_of, cfg["tiers"]))}


def context(allc: pd.DataFrame) -> pd.DataFrame:
    m = allc[(allc["matured"] == 1) & ~allc["reason"].isin(LISTED_OUT + ("after_as_of", "too_close"))].copy()
    labels = ["under 5%", "5-10%", "10-15%", "15-20%", "20-30%", "30%+"]
    m["group"] = pd.cut(m["boldness_pct"].abs(), [0, 5, 10, 15, 20, 30, np.inf], right=False,
                        labels=labels).astype(str)
    m["year"] = m["call_date"].dt.year.astype(str)
    rows = []
    for kind, col, order in (("boldness", "group", labels), ("year", "year", sorted(m["year"].unique()))):
        g = m.groupby(col).agg(calls=("hit", "size"), hit_rate_pct=("hit", "mean"),
                               avg_closest_gap_pct=("closest_gap_pct", "mean")).reindex(order)
        for key, r in g.iterrows():
            rows.append({"kind": kind, "group": key, "calls": int(r["calls"]), "hit_rate_pct": r["hit_rate_pct"] * 100,
                         "avg_closest_gap_pct": r["avg_closest_gap_pct"], "stocks": int(allc["symbol"].nunique())})
    return pd.DataFrame(rows)


def build(symbols: list[str], name: str) -> Path:
    cfg = load_config(RANKING_CONFIG_FILE)
    allc = pd.read_parquet(CALLS_FILE)
    as_of = pd.Timestamp(allc["as_of"].iloc[0])
    missing = [s for s in symbols if s not in set(allc["symbol"])]
    if missing:
        sys.exit(f"not in {CALLS_FILE}: {', '.join(missing)}; clean them and run python -m ar.rank.cli first")
    prices = load_prices(symbols)
    parts = [stock(s, allc, prices[s], cfg, as_of) for s in symbols]
    out = OUT / name
    out.mkdir(parents=True, exist_ok=True)
    src = f"{CALLS_FILE.relative_to(ROOT)} (as of {as_of:%Y-%m-%d}), FMP daily prices and profiles for " \
          + ", ".join(symbols)
    for key in ("summary", "prices", "ranking", "calls", "latest", "track", "revisions"):
        write(out / f"{key}.json", records(pd.concat([p[key] for p in parts], ignore_index=True)), src)
    write(out / "context.json", records(context(allc)),
          f"{CALLS_FILE.relative_to(ROOT)} (as of {as_of:%Y-%m-%d}): matured, spaced calls on all stocks")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("symbols", nargs="*", default=["BA"])
    ap.add_argument("--name", help="output folder name (default: the symbol, if one)")
    args = ap.parse_args(argv)
    symbols = [s.upper() for s in args.symbols]
    name = args.name or (symbols[0] if len(symbols) == 1 else "set")
    print("wrote", build(symbols, name).relative_to(ROOT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
