"""SPEC_ranking_tool §8 on hand-built price series and calls."""
import numpy as np
import pandas as pd
import pytest

from ar.rank.cli import build
from ar.rank.rank import rank_stock
from ar.rank.score import score_calls
from ar.rank.select import prefilter

CFG = {"tiers": ["A", "B"], "include_reiterations": False, "min_gap_days": 30, "n_calls": 3, "window_days": 252}
DATES = pd.bdate_range("2022-01-03", periods=1200)
FAR = DATES[-1]


def prices(values) -> pd.DataFrame:
    return pd.DataFrame({"date": DATES[:len(values)], "close": np.asarray(values, dtype=float)})


def call(day, target, price=100.0, firm="F", cid=None, sym="XYZ", tier="A", reit=0) -> dict:
    """A call published before the open on DATES[day]; its price_at_call is the close of DATES[day - 1]."""
    d = DATES[day]
    return {"call_id": cid or f"{firm}-{day}", "symbol": sym, "firm": firm, "call_date": d,
            "published_ts": pd.Timestamp(d, tz="UTC") + pd.Timedelta(hours=13), "tier": tier,
            "is_reiteration": reit, "action": "raised", "rating": None, "target": target, "adj_target": target,
            "price_at_call": price, "price_at_call_date": DATES[day - 1]}


def run(rows, close, as_of=FAR, cfg=CFG) -> pd.DataFrame:
    return build(pd.DataFrame(rows), {"XYZ": prices(close)}, cfg, pd.Timestamp(as_of))


def score_one(target, path, price=100.0) -> pd.Series:
    close = np.full(400, price)
    close[10:10 + len(path)] = path            # day 1 of the window is index 10 (price_at_call_date = 9)
    df = score_calls(pd.DataFrame([call(10, target, price)]), {"XYZ": prices(close)}, 252)
    return df.iloc[0]


def test_spacing_keeps_first_of_each_cluster():
    days = {d: DATES.get_loc(pd.Timestamp(d)) for d in ["2022-01-10", "2022-01-18", "2022-01-27", "2022-03-07"]}
    rows = [call(i, 110, cid=d) for d, i in days.items()]
    df = prefilter(pd.DataFrame(rows), CFG, None).set_index("call_id")
    assert df["reason"].isna().tolist() == [True, False, False, True]
    assert df.loc["2022-01-18", "reason"] == df.loc["2022-01-27", "reason"] == "too_close"
    assert df.loc["2022-01-18", "kept_call_id"] == df.loc["2022-01-27", "kept_call_id"] == "2022-01-10"


def test_bullish_hit():
    path = np.linspace(101, 112, 50)
    r = score_one(110, path)
    first = int(np.flatnonzero(path >= 110)[0])
    assert r.boldness_pct == pytest.approx(10)
    assert r.closest_gap_pct == 0 and r.hit == 1
    assert r.first_hit_date == r.closest_date == DATES[10 + first]
    assert r.days_to_closest == first + 1


def test_bullish_miss():
    path = np.concatenate([np.linspace(100, 105, 30), np.linspace(105, 95, 30)])
    r = score_one(110, path)
    assert r.hit == 0 and pd.isna(r.first_hit_date)
    assert r.closest_gap_pct == pytest.approx(100 * (1 - 105 / 110), abs=1e-9)      # 4.545...
    assert r.closest_date == DATES[10 + 29]                                          # the peak day
    assert r.gap_12m_pct == pytest.approx((100 / 110 - 1) * 100)                    # day 252 back at 100


def test_bearish_hit():
    r = score_one(90, np.linspace(99, 88, 40))
    assert r.boldness_pct == pytest.approx(-10)
    assert r.hit == 1 and r.closest_gap_pct == 0


def test_not_matured():
    close = np.full(300, 100.0)
    df = run([call(10, 110, cid="old"), call(100, 110, cid="young")], close).set_index("call_id")
    assert df.loc["old", "matured"] == 1          # window ends at index 9 + 252 = 261 < 300
    assert df.loc["young", "matured"] == 0
    assert df.loc["young", "reason"] == "not_matured"
    assert pd.isna(df.loc["young", "closest_gap_pct"])


def test_last_3_of_5_oldest_first():
    rows = [call(10 + 40 * k, 110, cid=f"c{k}") for k in range(5)]
    df = run(rows, np.full(1200, 100.0)).set_index("call_id")
    assert df.loc[["c0", "c1"], "reason"].tolist() == ["older_than_last_3"] * 2
    assert df.loc[["c2", "c3", "c4"], "call_slot"].tolist() == [1, 2, 3]
    assert df.loc[["c2", "c3", "c4"], "used_in_ranking"].tolist() == [1, 1, 1]
    t = rank_stock(df.reset_index(), 3)
    assert t.loc[0, "call1_date"] == DATES[90] and t.loc[0, "call3_date"] == DATES[170]


def test_ranked_calls_12_months_apart_picked_back_from_newest():
    # calls ~2 months apart over 4 years; with a 365-day gap, the picks walk back from the newest
    days = list(range(10, 1000, 40))
    rows = [call(d, 110, cid=f"d{d}") for d in days]
    df = run(rows, np.full(1200, 100.0), cfg={**CFG, "ranked_call_gap_days": 365}).set_index("call_id")
    used = df[df["used_in_ranking"] == 1].sort_values("call_slot")
    dates = list(used["call_date"])
    assert len(used) == 3 and list(used["call_slot"]) == [1, 2, 3]
    assert all((b - a).days >= 365 for a, b in zip(dates, dates[1:]))
    newest_matured = df[df["matured"] == 1]["call_date"].max()
    assert dates[-1] == newest_matured
    between = df[(df["matured"] == 1) & (df["call_date"] > dates[0]) & (df["used_in_ranking"] == 0)]
    assert set(between["reason"]) == {"within_gap_of_used"}
    assert set(df[(df["matured"] == 1) & (df["call_date"] < dates[0])]["reason"]) == {"older_than_last_3"}


def test_gap_leaves_firm_with_fewer_calls():
    # three calls within one year: only the newest counts, the others are within the gap
    rows = [call(10, 110, cid="a"), call(60, 110, cid="b"), call(110, 110, cid="c")]
    df = run(rows, np.full(1200, 100.0), cfg={**CFG, "min_calls_to_rank": 1, "ranked_call_gap_days": 365})
    df = df.set_index("call_id")
    assert df.loc["c", "reason"] == "used" and df.loc["c", "call_slot"] == 1
    assert df.loc[["a", "b"], "reason"].tolist() == ["within_gap_of_used"] * 2


def test_fewer_than_3_not_ranked():
    rows = [call(10, 110, cid="a"), call(60, 110, cid="b")]
    df = run(rows, np.full(1200, 100.0))
    t = rank_stock(df, 3)
    assert t.loc[0, "ranked"] == 0 and pd.isna(t.loc[0, "rank"]) and t.loc[0, "n_matured_calls"] == 2
    assert set(df["reason"]) == {"firm_not_ranked"} and df["used_in_ranking"].sum() == 0


def test_ranking_order_and_tie_breaks():
    close = np.full(1200, 100.0)
    close[300:320] = 130.0                       # one spike reaches every target up to 130
    rows = []
    # A and B: all hit (gap 0, 3 hits); B is bolder -> B first.  C: one miss.  D: worse miss.
    for firm, targets in {"A": [110, 110, 110], "B": [125, 125, 125], "C": [110, 110, 150],
                          "D": [110, 110, 200]}.items():
        rows += [call(100 + 40 * k, tg, firm=firm) for k, tg in enumerate(targets)]
    t = rank_stock(run(rows, close), 3)
    assert t["firm"].tolist() == ["B", "A", "C", "D"]
    assert t["rank"].tolist() == [1, 2, 3, 4]
    assert t.loc[2, "hits"] == 2 and t.loc[2, "avg_closest_gap_pct"] == pytest.approx((1 - 130 / 150) * 100 / 3)


def test_as_of_drops_calls_not_matured_by_then():
    rows = [call(10 + 60 * k, 110, cid=f"c{k}") for k in range(8)]
    close = np.full(1200, 100.0)
    now = run(rows, close)
    year_back = run(rows, close, as_of=DATES[9 + 252 + 60 * 4])      # c0..c4 matured by then
    assert now["matured"].sum() == 8
    assert year_back.set_index("call_id")["matured"].to_dict() == {f"c{k}": int(k <= 4) for k in range(8)}
    assert year_back.set_index("call_id").loc[["c2", "c3", "c4"], "reason"].eq("used").all()
    late = year_back.set_index("call_id").loc[["c5", "c6", "c7"], "reason"]
    assert late.isin(["not_matured", "after_as_of"]).all()


def test_reiterations_and_tiers_excluded():
    rows = [call(10, 110, cid="r", reit=1), call(60, 110, cid="t", tier="C")]
    df = run(rows, np.full(1200, 100.0)).set_index("call_id")
    assert df.loc["r", "reason"] == "reiteration_excluded" and df.loc["t", "reason"] == "tier_excluded"


def test_min_calls_to_rank_ranks_firms_on_the_calls_they_have():
    cfg = {**CFG, "min_calls_to_rank": 1}
    rows = [call(10, 110, firm="Two", cid="a"), call(60, 110, firm="Two", cid="b"),
            call(10, 110, firm="Three", cid="c"), call(60, 110, firm="Three", cid="d"),
            call(110, 110, firm="Three", cid="e")]
    close = np.full(1200, 100.0)
    close[200:210] = 115.0                       # every target is reached
    df = run(rows, close, cfg=cfg)
    t = rank_stock(df, 3).set_index("firm")
    assert t.loc["Two", "ranked"] == 1 and t.loc["Two", "n_calls_used"] == 2 and t.loc["Two", "hits"] == 2
    assert pd.isna(t.loc["Two", "call3_date"])
    assert t.loc["Three", "rank"] == 1 and t.loc["Two", "rank"] == 2      # same gap (0): more hits first
    assert set(df["reason"]) == {"used"}


def test_latest_prediction_is_the_newest_call_scored_or_not():
    close = np.full(1200, 100.0)
    rows = [call(10, 110, cid="old"), call(1100, 130, cid="new_unmatured"),
            call(1150, 140, cid="reit", reit=1)]                    # newest is a reiteration
    df = run(rows, close)
    t = rank_stock(df, 3, last_close=125.0).iloc[0]
    assert t["latest_date"] == DATES[1150] and t["latest_target"] == 140
    assert t["latest_vs_close_pct"] == pytest.approx(12.0)
    later = run(rows, close, as_of=DATES[1120])                   # as_of hides calls after it
    assert rank_stock(later, 3).iloc[0]["latest_target"] == 130


def test_outcomes_met_missed_open():
    from ar.rank.overview import outcomes
    d = pd.bdate_range("2024-01-01", periods=20)
    prices = pd.DataFrame({"date": d, "close": [100.0] * 5 + [110.0] + [100.0] * 14})
    calls = pd.DataFrame({
        "adj_target": [108.0, 120.0, 120.0, 90.0],
        "price_at_call": [100.0, 100.0, 100.0, 100.0],
        "price_at_call_date": [d[0], d[0], d[15], d[0]],
    })
    o = outcomes(calls, prices, window=10)
    assert list(o["outcome"]) == ["met", "missed", "open", "missed"]
    assert o.loc[0, "outcome_date"] == d[5] and o.loc[0, "best_gap_pct"] == 0.0
    assert abs(o.loc[1, "best_gap_pct"] - (1 - 110 / 120) * 100) < 1e-9 and o.loc[1, "best_date"] == d[5]
    assert o.loc[2, "days_left"] == 15 + 10 - 19 and o.loc[2, "best_close"] == 100.0


def test_after_hit_average_and_share_over_30_days():
    from ar.rank.score import after_hit
    d = pd.bdate_range("2024-01-01", periods=60).to_numpy(dtype="datetime64[ns]")
    close = np.full(60, 100.0)
    close[10] = 110.0                       # first close at the target
    close[11:17] = 112.0                    # 6 days above, then back below
    close[17:] = 105.0
    r = after_hit(d, close, 10, 110.0, True, 30)
    n = int(((d > d[10]) & (d <= d[10] + np.timedelta64(30, "D"))).sum())        # trading days in 30 calendar days
    assert r["hold_days_n"] == n and r["hold_complete"] == 1
    assert r["hold_share_beyond_pct"] == pytest.approx(600 / n)
    avg = (6 * 112.0 + (n - 6) * 105.0) / n
    assert r["hold_avg_vs_target_pct"] == pytest.approx((avg / 110 - 1) * 100)
    assert r["held"] == 0                   # the average fell back below the target


def test_after_hit_bearish_and_incomplete():
    from ar.rank.score import after_hit
    d = pd.bdate_range("2024-01-01", periods=15).to_numpy(dtype="datetime64[ns]")
    close = np.full(15, 85.0)               # stays below a bearish 90 target
    r = after_hit(d, close, 5, 90.0, False, 30)
    assert r["hold_share_beyond_pct"] == 100 and r["hold_complete"] == 0 and r["held"] is None
    assert after_hit(d, close, 14, 90.0, False, 30) == {}         # no day after the hit yet


def test_scored_hit_carries_hold_columns():
    path = np.concatenate([np.linspace(101, 112, 20), np.full(100, 115.0)])
    r = score_one(110, path)
    assert r.hit == 1 and r.held == 1 and r.hold_share_beyond_pct == 100
    assert r.hold_avg_vs_target_pct > 0


def test_revisions_count_each_firm_once_against_its_previous_target():
    from ar.rank.overview import revisions
    as_of = pd.Timestamp("2025-06-30")
    rows = [("A", "2025-01-10", 100), ("A", "2025-06-10", 110), ("A", "2025-06-20", 120),   # raised (100 -> 120)
            ("B", "2025-02-01", 100), ("B", "2025-06-25", 90),                            # lowered
            ("C", "2025-03-01", 100), ("C", "2025-06-05", 100.2),                         # unchanged (within 0.5%)
            ("D", "2025-06-15", 50),                                                      # new coverage
            ("E", "2025-04-15", 80),                                                      # outside 30 days
            ("F", "2025-06-20", 70, "C")]                                                 # tier excluded
    df = pd.DataFrame([{"firm": r[0], "call_date": pd.Timestamp(r[1]), "adj_target": float(r[2]),
                        "tier": r[3] if len(r) > 3 else "A", "published_ts": pd.Timestamp(r[1]),
                        "call_id": f"{r[0]}{i}"} for i, r in enumerate(rows)])
    r = revisions(df, as_of, ["A", "B"]).set_index("window_days")
    w = r.loc[30]
    assert (w.firms, w.raised, w.lowered, w.unchanged, w.new_coverage) == (4, 1, 1, 1, 1)
    assert w.raised_pct == 25 and w.median_change_pct == pytest.approx(0.2)    # changes +20, -10, +0.2
    assert r.loc[90].firms == 5 and r.loc[90].new_coverage == 2               # E has no target before Apr 1
