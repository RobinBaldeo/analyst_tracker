from datetime import date

import pandas as pd

from ar.build_clean import OUTPUT_COLUMNS
from ar.firms import FirmResolver, seed_firm_map
from ar.prices import daily_closes
from ar.yahoo import YahooError
from ar.yahoo_calls import action_of, clean_yahoo, yahoo_frame

CFG = {"target_band": [0.5, 2.0], "start_date": "2022-01-01", "dedup_window_days": 3,
       "dedup_target_tolerance": 0.005, "yahoo_match_days": 3}


def prices(start="2024-01-01", n=200, close=100.0):
    d = pd.bdate_range(start, periods=n)
    return pd.DataFrame({"date": d, "close": [close] * n})


NO_SPLITS = pd.DataFrame({"date": pd.Series(dtype="datetime64[ns]"), "factor": pd.Series(dtype=float)})
EMPTY_FMP = pd.DataFrame(columns=OUTPUT_COLUMNS)


def row(ts, firm="Barclays", target=110.0, prior=100.0, action="main", pt="Raises"):
    return {"grade_ts": ts, "firm": firm, "to_grade": "Overweight", "from_grade": "Overweight",
            "action": action, "pt_action": pt, "target": target, "prior_target": prior}


def run(rows, fmp=EMPTY_FMP, splits=NO_SPLITS, px=None):
    resolver = FirmResolver(seed_firm_map())
    return clean_yahoo(yahoo_frame(rows, "XYZ"), prices() if px is None else px, splits, resolver, CFG,
                       fmp, OUTPUT_COLUMNS)


def test_date_only_uses_close_before_the_day():
    # recorded 21:55 UTC = 16:55 ET on Wed 2024-03-06: still dated Mar 6, priced at Tue Mar 5's close
    px = prices()
    px.loc[px["date"] == "2024-03-05", "close"] = 95.0
    px.loc[px["date"] == "2024-03-06", "close"] = 120.0
    out = run([row("2024-03-06T21:55:00+00:00")], px=px)
    r = out.iloc[0]
    assert r["call_date"] == date(2024, 3, 6)
    assert r["price_at_call"] == 95.0 and r["price_at_call_date"] == date(2024, 3, 5)
    assert r["data_source"] == "yahoo" and r["tier"] == "B" and pd.isna(r["drop_reason"])


def test_late_evening_utc_is_previous_et_day():
    out = run([row("2024-03-07T01:52:00+00:00")])          # 20:52 ET on Mar 6
    assert out.iloc[0]["call_date"] == date(2024, 3, 6)


def test_targets_are_split_adjusted():
    splits = pd.DataFrame({"date": [pd.Timestamp("2024-06-10")], "factor": [10.0]})
    out = run([row("2024-03-06T15:00:00+00:00", target=1100.0, prior=1000.0)], splits=splits,
              px=prices(close=100.0))
    r = out.iloc[0]
    assert r["target"] == 1100.0 and r["adj_target"] == 110.0 and r["adj_prev_target"] == 100.0
    assert pd.isna(r["drop_reason"])


def test_reiteration_and_actions():
    out = run([row("2024-03-06T15:00:00+00:00", target=100.0, prior=100.0, pt="Maintains", action="reit"),
               row("2024-05-06T15:00:00+00:00", firm="UBS", action="up", pt="Raises")])
    assert list(out["is_reiteration"]) == [1, 0]
    assert list(out["action"]) == ["reiterated", "upgraded"]
    assert action_of("main", None) == "other" and action_of("init", "Announces") == "initiated"


def test_drop_reasons():
    out = run([row("2024-03-06T15:00:00+00:00", target=0.0, prior=0.0, pt=None),   # rating change only
               row("2024-03-08T15:00:00+00:00", firm="UBS", target=338.0),        # out of band
               row("2024-04-08T15:00:00+00:00", firm="Mizuho"),
               row("2024-04-09T15:00:00+00:00", firm="Mizuho"),                   # same call again
               row("2023-12-01T15:00:00+00:00", firm="HSBC")],                    # before prices exist
              )
    reasons = dict(zip(out["firm"], out["drop_reason"]))
    assert reasons["Barclays"] == "no_target" and reasons["UBS"] == "out_of_band"
    assert reasons["HSBC"] == "no_price_data"
    miz = out[out["firm"] == "Mizuho"].sort_values("call_date")
    assert pd.isna(miz.iloc[0]["drop_reason"]) and miz.iloc[1]["drop_reason"] == "duplicate"
    assert miz.iloc[1]["dup_of"] == miz.iloc[0]["call_id"]


def test_fmp_wins_same_firm_within_window():
    fmp = pd.DataFrame([{**{c: None for c in OUTPUT_COLUMNS}, "call_id": "XYZ-fmp1", "symbol": "XYZ",
                         "firm": "J.P. Morgan", "call_date": date(2024, 3, 5)}])
    out = run([row("2024-03-07T15:00:00+00:00", firm="JP Morgan"),       # same firm (seed map), 2 days later
               row("2024-03-20T15:00:00+00:00", firm="JP Morgan"),       # 15 days later: a new call
               row("2024-03-07T15:00:00+00:00", firm="Barclays")], fmp=fmp)
    jp = out[out["firm"] == "J.P. Morgan"].sort_values("call_date")
    assert jp.iloc[0]["drop_reason"] == "in_fmp" and jp.iloc[0]["dup_of"] == "XYZ-fmp1"
    assert pd.isna(jp.iloc[1]["drop_reason"])
    assert pd.isna(out[out["firm"] == "Barclays"].iloc[0]["drop_reason"])


class FakeFMP:
    def __init__(self, rows=None, error=None):
        self.rows, self.error = rows or [], error

    def eod_prices(self, symbol, start):
        if self.error:
            raise RuntimeError(self.error)
        return self.rows


class FakeYahoo:
    def __init__(self, rows=None, error=False):
        self.rows, self.error = rows or [], error

    def eod_prices(self, symbol, start):
        if self.error:
            raise YahooError("down")
        return self.rows


def rows(dates, close=100.0):
    return [{"date": d, "close": close} for d in dates]


def test_price_gap_filled_only_inside_fmp_range():
    days = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2024-01-01", periods=6)]
    fmp = FakeFMP(rows([d for d in days[:5] if d != days[2]]))          # FMP misses day 3 and has no day 6
    out, fills = daily_closes("XYZ", "2024-01-01", fmp, FakeYahoo(rows(days)), log=lambda m: None)
    assert len(out) == 5 and list(fills["date"].dt.strftime("%Y-%m-%d")) == [days[2]]


def test_no_fill_when_series_disagree():
    days = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2024-01-01", periods=5)]
    fmp = FakeFMP(rows([d for d in days if d != days[2]], close=100.0))
    out, fills = daily_closes("XYZ", "2024-01-01", fmp, FakeYahoo(rows(days, close=50.0)), log=lambda m: None)
    assert len(out) == 4 and fills.empty


def test_yahoo_whole_series_when_fmp_fails_and_fmp_alone_when_yahoo_fails():
    days = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2024-01-01", periods=5)]
    out, fills = daily_closes("XYZ", "2024-01-01", FakeFMP(error="HTTP 402"), FakeYahoo(rows(days)),
                              log=lambda m: None)
    assert len(out) == 5 and len(fills) == 5
    out, fills = daily_closes("XYZ", "2024-01-01", FakeFMP(rows(days)), FakeYahoo(error=True), log=lambda m: None)
    assert len(out) == 5 and fills.empty
