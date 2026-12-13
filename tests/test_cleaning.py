"""Spec §11 — cleaning tests, using real headlines from the AAPL and GOOGL pulls."""
from datetime import date

import pandas as pd
import pytest

from ar.build_clean import clean_symbol, own_ticker_set, parse_frame, raw_frame, route
from ar.config import COMPANY_ALIASES_FILE, FIRM_LINEAGE_FILE, load_config
from ar.firms import FirmResolver, load_lineage, seed_firm_map
from ar.prices import call_date, price_at_call, split_frame
from ar.validate_calls import company_names

CFG = load_config()
ALIASES = pd.read_csv(COMPANY_ALIASES_FILE, dtype=str)
COMPANY = {"AAPL": "Apple Inc.", "GOOGL": "Alphabet Inc."}
GOOGL_SPLITS = [{"date": "2022-07-18", "numerator": 20, "denominator": 1}]


def rec(title, firm, target, published="2026-11-03T14:00:00.000Z", pwp=150.0, adj=None):
    return {"publishedDate": published, "newsURL": f"https://example.com/{abs(hash(title + published))}",
            "newsTitle": title, "analystName": None, "priceTarget": target,
            "adjPriceTarget": target if adj is None else adj, "priceWhenPosted": pwp,
            "newsPublisher": "test", "analystCompany": firm}


def run(symbol, rows, close=150.0, splits=None):
    names = company_names(symbol, COMPANY[symbol], ALIASES)
    prices = pd.DataFrame({"date": pd.bdate_range("2021-01-01", "2026-12-31"), "close": close})
    resolver = FirmResolver(seed_firm_map(), load_lineage(FIRM_LINEAGE_FILE),
                            extra_spellings=[r["analystCompany"] for r in rows])
    parsed = parse_frame(raw_frame(rows, symbol), resolver, names, llm=None)
    return clean_symbol(parsed, symbol, names, own_ticker_set(symbol, ALIASES), prices,
                        split_frame(splits or []), resolver, CFG)


def one(symbol, title, firm, target, **kw):
    close = kw.pop("close", 150.0)
    splits = kw.pop("splits", None)
    return run(symbol, [rec(title, firm, target, **kw)], close=close, splits=splits).iloc[0]


# --------------------------------------------------------------------------- #
def test_thefly_corrects_firm():
    r = one("GOOGL", "Alphabet price target raised to $435 from $395 at Roth Capital", "UBS", 435, close=330)
    assert r.title_status == "corrected"
    assert r.firm == "Roth Capital"
    assert r.target == 435 and r.prev_target == 395
    assert r.tier == "A"


def test_streetinsider_corrects_firm_and_strips_trailing_quote():
    r = one("AAPL", "Apple (AAPL) PT Raised to $315 at JPMorgan, 'Robust iPhone Demand'", "Stephens", 315, close=250)
    assert r.title_status == "corrected"
    assert r.firm == "J.P. Morgan"
    assert r.target == 315


def test_firm_only_with_other_api_firm_is_unverifiable():
    r = one("AAPL", "Evercore ISI Reiterates Outperform Rating on Apple (AAPL)", "UBS", 380, close=330)
    assert r.title_status == "firm_only"
    assert r.drop_reason == "unverifiable_target"


def test_firm_only_matching_api_firm_is_tier_b():
    r = one("GOOGL", "Stifel Reiterates Buy Rating on Alphabet (GOOGL)", "Stifel", 200, close=170, pwp=170)
    assert r.title_status == "firm_only"
    assert pd.isna(r.drop_reason)
    assert r.tier == "B"


def test_other_company_in_subject_is_wrong_company():
    r = one("AAPL", "Skyworks price target lowered to $105 from $140 at Craig-Hallum", "Craig-Hallum", 105, close=150)
    assert r.drop_reason == "wrong_company"


def test_headline_about_other_company_and_bad_price():
    r = one("GOOGL", "Microsoft Earnings Are Imminent; Here Are The Recent Forecast Changes From Wall Street's "
                     "Most Accurate Analysts", "Wedbush", 600, close=170, pwp=56.48,
            published="2024-10-30T04:55:00.000Z")
    assert r.drop_reason == "wrong_company"
    assert "price_mismatch" in r.all_reasons.split(";")


def test_best_buy_headline_under_googl_is_wrong_company():
    r = one("GOOGL", "Best Buy Likely To Report Lower Q1 Earnings; Here Are The Recent Forecast Changes From "
                     "Wall Street's Most Accurate Analysts", "Telsey Advisory", 85, close=170, pwp=170)
    assert r.drop_reason == "wrong_company"


def test_recession_scenario_is_not_12m():
    r = one("AAPL", "Goldman Cuts Apple Price Target, Sees Stock Plunging to $82 if Deeper Recession",
            "Goldman Sachs", 82, close=150, published="2022-06-01T12:00:00.000Z")
    assert r.t_type == "scenario"
    assert r.drop_reason == "not_12m"


def test_pre_split_target_is_divided_by_20():
    r = one("GOOGL", "Alphabet (GOOGL) PT Lowered to $2,900 at Piper Sandler", "Piper Sandler", 2900,
            close=120, pwp=120, adj=145, published="2022-04-27T12:00:00.000Z", splits=GOOGL_SPLITS)
    assert r.target == 2900
    assert r.adj_target == pytest.approx(145.0)
    assert r.adj_mismatch == 0


def test_same_call_from_two_outlets_is_deduplicated():
    rows = [
        rec("Alphabet price target lowered to $122 from $135 at Piper Sandler", "Piper Sandler", 122,
            published="2022-10-25T00:00:00.000Z", pwp=104),
        rec("Alphabet (GOOGL) PT Lowered to $122 at Piper Sandler", "Piper Sandler", 122,
            published="2022-10-25T21:11:00.000Z", pwp=104),
    ]
    df = run("GOOGL", rows, close=104, splits=GOOGL_SPLITS)
    kept, dup = df[df.drop_reason.isna()], df[df.drop_reason == "duplicate"]
    assert len(kept) == 1 and len(dup) == 1
    assert kept.iloc[0].published_ts == pd.Timestamp("2022-10-25T00:00:00Z")   # earliest kept
    assert dup.iloc[0].dup_of == kept.iloc[0].call_id


def test_update_prefix_is_stripped():
    r = one("AAPL", "UPDATE: Apple (AAPL) PT Raised to $190 at Raymond James", "Raymond James", 190,
            close=160, published="2022-01-28T12:00:00.000Z")
    assert r.firm == "Raymond James"
    assert r.target == 190
    assert r.title_status == "confirmed"


def test_decimal_targets():
    r = one("AAPL", "Apple price target lowered to $276.47 from $283.36 at Jefferies", "Jefferies", 276.47,
            close=230)
    assert r.target == pytest.approx(276.47)
    assert r.prev_target == pytest.approx(283.36)


def test_every_row_lands_in_exactly_one_output():
    rows = [
        rec("Alphabet price target raised to $435 from $395 at Roth Capital", "UBS", 435),
        rec("Evercore ISI Reiterates Outperform Rating on Apple (AAPL)", "UBS", 380),
        rec("Goldman Cuts Apple Price Target, Sees Stock Plunging to $82 if Deeper Recession", "Goldman Sachs", 82),
        rec("", "UBS", 200),
    ]
    df = run("GOOGL", rows, close=330)
    clean, dropped, not12 = route(df)
    ids = list(clean.call_id) + list(dropped.call_id) + list(not12.call_id)
    assert sorted(ids) == sorted(df.call_id)


# --------------------------------------------------------------------------- #
# Single-firm commentary and roundups
# --------------------------------------------------------------------------- #
class FakeHaiku:
    """Stands in for llm.HaikuClient: returns a fixed answer per headline."""
    def __init__(self, answers):
        self.answers = answers

    def parse_title(self, title):
        return self.answers.get(title)


def run_with_llm(symbol, rows, answers, close=150.0):
    names = company_names(symbol, COMPANY[symbol], ALIASES)
    prices = pd.DataFrame({"date": pd.bdate_range("2021-01-01", "2026-12-31"), "close": close})
    resolver = FirmResolver(seed_firm_map(), load_lineage(FIRM_LINEAGE_FILE),
                            extra_spellings=[r["analystCompany"] for r in rows])
    parsed = parse_frame(raw_frame(rows, symbol), resolver, names, llm=FakeHaiku(answers))
    return clean_symbol(parsed, symbol, names, own_ticker_set(symbol, ALIASES), prices,
                        split_frame([]), resolver, CFG)


def haiku(t_type, firm=None, target=None):
    return {"t_firm": firm, "t_company": None, "t_target": target, "t_prev_target": None,
            "t_action": "other", "t_rating": None, "t_type": t_type}


def test_says_firm_commentary_matching_fmp_firm_is_tier_b_reiteration():
    r = one("AAPL", "Apple's July App Store revenue up 13%, says UBS", "UBS", 240, close=200, pwp=201)
    assert r.regex_pattern == "says_firm" and r.t_type == "single_firm_commentary"
    assert pd.isna(r.drop_reason)
    assert r.tier == "B" and r.is_reiteration == 1


def test_commentary_with_other_fmp_firm_is_dropped():
    r = one("AAPL", "Apple's July App Store revenue up 13%, says UBS", "Wedbush", 240, close=200, pwp=201)
    assert r.drop_reason == "unverifiable_target"


def test_commentary_must_pass_price_check():
    r = one("AAPL", "Apple's July App Store revenue up 13%, says UBS", "UBS", 240, close=200, pwp=260)
    assert r.drop_reason == "price_mismatch"


def test_haiku_single_firm_commentary_is_tier_b_reiteration():
    # Same shape as "Microsoft added to Q4 'Tactical Ideas list' at Wells Fargo".
    title = "Alphabet added to Q4 'Tactical Ideas list' at Wells Fargo"
    df = run_with_llm("GOOGL", [rec(title, "Wells Fargo", 200, pwp=150)],
                      {title: haiku("single_firm_commentary", firm="Wells Fargo")})
    r = df.iloc[0]
    assert r.parsed_by == "llm" and r.t_firm == "Wells Fargo"
    assert r.tier == "B" and r.is_reiteration == 1


def test_sameday_roundup_is_kept_as_tier_b():
    title = "Alphabet To $145? These Analysts Cut Price Targets On Alphabet After Downbeat Q3 Results"
    r = run_with_llm("GOOGL", [rec(title, "Barclays", 145, pwp=150)], {title: haiku("roundup")}).iloc[0]
    assert r.t_type == "roundup" and r.title_status == "api_only"
    assert pd.isna(r.drop_reason) and r.tier == "B" and r.is_reiteration == 0


def test_sameday_roundup_must_pass_price_check():
    title = "Alphabet To $145? These Analysts Cut Price Targets On Alphabet After Downbeat Q3 Results"
    r = run_with_llm("GOOGL", [rec(title, "Barclays", 145, pwp=190)], {title: haiku("roundup")}).iloc[0]
    assert r.drop_reason == "price_mismatch"


def test_recap_roundup_is_dropped_as_roundup():
    title = "Alphabet Likely To Report Higher Q3 Earnings; Here Are The Recent Forecast Changes From Wall Street's Most Accurate Analysts"
    r = run_with_llm("GOOGL", [rec(title, "Barclays", 145, pwp=150)], {title: haiku("roundup")}).iloc[0]
    assert r.drop_reason == "roundup"


def test_roundup_dropped_when_setting_is_off():
    title = "Alphabet To $145? These Analysts Cut Price Targets On Alphabet After Downbeat Q3 Results"
    names = company_names("GOOGL", COMPANY["GOOGL"], ALIASES)
    prices = pd.DataFrame({"date": pd.bdate_range("2021-01-01", "2026-12-31"), "close": 150.0})
    rows = [rec(title, "Barclays", 145, pwp=150)]
    resolver = FirmResolver(seed_firm_map(), load_lineage(FIRM_LINEAGE_FILE), extra_spellings=["Barclays"])
    parsed = parse_frame(raw_frame(rows, "GOOGL"), resolver, names, llm=FakeHaiku({title: haiku("roundup")}))
    r = clean_symbol(parsed, "GOOGL", names, own_ticker_set("GOOGL", ALIASES), prices, split_frame([]),
                     resolver, {**CFG, "keep_sameday_roundups": False}).iloc[0]
    assert r.drop_reason == "roundup"


def test_reiterates_rating_is_normal_tier_b_not_reiteration_flag():
    r = one("GOOGL", "Stifel Reiterates Buy Rating on Alphabet (GOOGL)", "Stifel", 200, close=170, pwp=170)
    assert r.tier == "B" and r.is_reiteration == 0


def test_kept_rows_have_parse_columns_filled():
    rows = [rec("Alphabet price target raised to $435 from $395 at Roth Capital", "UBS", 435, pwp=330),
            rec("Why Alphabet Shares Are Falling Today", "Barclays", 330, pwp=330)]
    df = run("GOOGL", rows, close=330)
    clean, _, _ = route(df)
    assert len(clean) == 2
    for col in ("t_type", "regex_pattern", "parsed_by"):
        assert clean[col].notna().all(), col
    assert set(clean["regex_pattern"]) == {"thefly_pt", "none"}
    assert clean.loc[clean.regex_pattern == "thefly_pt", "t_firm"].iloc[0] == "Roth Capital"


# --------------------------------------------------------------------------- #
# price_at_call: the last official close before published_ts (no look-ahead)
# --------------------------------------------------------------------------- #
PRICES = pd.DataFrame({"date": pd.to_datetime(["2026-11-02", "2026-11-03", "2026-11-04", "2026-11-05"]),
                       "close": [100.0, 101.0, 102.0, 103.0]})
DAYS = pd.DatetimeIndex(PRICES["date"])


def test_after_hours_uses_that_days_close():
    # 2026-11-03 22:30 UTC = 17:30 ET, after the 16:00 close
    assert price_at_call(PRICES, "2026-11-03T22:30:00.000Z") == (date(2026, 11, 3), 101.0)
    assert call_date("2026-11-03T22:30:00.000Z", DAYS) == date(2026, 11, 4)   # call_date unchanged


def test_intraday_uses_previous_close():
    assert price_at_call(PRICES, "2026-11-03T15:00:00.000Z") == (date(2026, 11, 2), 100.0)   # 10:00 ET


def test_premarket_uses_previous_close():
    assert price_at_call(PRICES, "2026-11-03T12:00:00.000Z") == (date(2026, 11, 2), 100.0)   # 07:00 ET


def test_midnight_timestamp_is_date_only_and_uses_previous_close():
    assert call_date("2026-11-03T00:00:00.000Z", DAYS) == date(2026, 11, 3)
    assert price_at_call(PRICES, "2026-11-03T00:00:00.000Z") == (date(2026, 11, 2), 100.0)


def test_weekend_uses_fridays_close():
    prices = pd.DataFrame({"date": pd.to_datetime(["2026-11-06", "2026-11-09"]), "close": [10.0, 11.0]})
    assert price_at_call(prices, "2026-11-07T00:00:00.000Z") == (date(2026, 11, 6), 10.0)     # Saturday
    assert price_at_call(prices, "2026-11-08T15:00:00.000Z") == (date(2026, 11, 6), 10.0)     # Sunday


def test_googl_goldman_example_uses_prior_close():
    # GOOGL Goldman 2024-04-26 05:22 UTC (01:22 ET) -> 2024-04-25 close, not 2024-04-26's $171.95.
    prices = pd.DataFrame({"date": pd.to_datetime(["2024-04-24", "2024-04-25", "2024-04-26"]),
                           "close": [159.13, 156.00, 171.95]})
    assert price_at_call(prices, "2024-04-26T05:22:00.000Z") == (date(2024, 4, 25), 156.00)


def test_firm_led_rating_action_is_not_commentary():
    r = one("GOOGL", "Morgan Stanley ups Alphabet target, elevates to top pick", "Morgan Stanley",
            200, close=170, pwp=170)
    assert r.regex_pattern == "firm_at_start"
    assert r.t_type == "official_12m" and r.is_reiteration == 0


def test_subject_company_in_firm_field_is_self_coverage():
    r = one("AAPL", "These Analysts Increase Their Forecasts On Apple After Better-Than-Expected Q3 Earnings",
            "Apple", 160, close=150, pwp=150)
    assert "self_coverage" in r.all_reasons.split(";")
    assert pd.notna(r.drop_reason)


def test_company_name_without_ampersand_still_matches():
    names = company_names("JNJ", "Johnson & Johnson", ALIASES)
    from ar.validate_calls import wrong_company
    assert not wrong_company("Johnson  Johnson (JNJ) PT Raised to $190 at Argus", "Johnson  Johnson", names, {"JNJ"})
    assert not wrong_company("Johnson & Johnson price target raised to $190 at Argus", "Johnson & Johnson", names, {"JNJ"})
    assert wrong_company("Pfizer price target raised to $30 at Argus", "Pfizer", names, {"JNJ"})
