"""§4.3 status, §5 validity checks, §8 trust tiers.

Input: one DataFrame per ticker with the raw API fields, the parsed title
fields, canonical firms and prices (see build_clean.clean_symbol). Every
check that fires is recorded in all_reasons; drop_reason is the first one in
REASON_ORDER.
"""
from __future__ import annotations

import math
import re

import pandas as pd

REASON_ORDER = [
    "unverifiable_target",   # §5.1 (also single-firm commentary whose firm is missing or not FMP's)
    "wrong_company",         # §5.2
    "self_coverage",         # the "firm" is the covered company itself (FMP fills the subject into the firm field)
    "roundup",               # recap roundup (restates earlier calls), or any roundup if keep_sameday_roundups is off
    "price_mismatch",        # §5.3 row that must pass the price check is >10% off our close
    "price_unverifiable",    # §5.3 such a row has no priceWhenPosted to check
    "not_12m",               # §5.4 long-term or scenario numbers only
    "out_of_band",           # §5.5
    "no_price_data",         # no close on/after the call date, so §5.3/§5.5 can't be checked
    "duplicate",             # §5.6
    "before_start",          # §5.7
    "no_title",              # §8 not tier A or B
]
STATUS_RANK = {"confirmed": 0, "corrected": 1, "firm_only": 2, "api_only": 3, "no_title": 4}
HEADLINE_VERIFIED = {"confirmed", "corrected", "firm_only"}

# Roundups that restate earlier calls under a later date ("Here's a look at recent price target changes
# by the most accurate analysts", "... ahead of earnings"). Their publish date is not the call date, so
# they stay dropped. Other roundups ("These analysts boost price targets after Q4", "Top 5 initiations
# for Monday") report that day's calls, one FMP row per firm, and are kept when
# keep_sameday_roundups is on: api_only, tier B, and they must pass the price check (§5.3).
RECAP_ROUNDUP = re.compile(
    r"most accurate analysts|accurate analyst|recent (?:price[- ]target|forecast|rating)s? (?:changes|cuts|hikes|revisions)"
    r"|here'?s a look at|revise forecasts|ahead of (?:its |the )?(?:q[1-4]|earnings|print|results|report)"
    r"|gears? up for|likely to report|earnings preview", re.I)

TICKER_IN_PARENS = re.compile(r"\((?:(?:NASDAQ|NYSE|NYSEAMERICAN|AMEX|OTC)\s*:\s*)?([A-Z]{1,5}(?:\.[A-Z])?)\)")


# --------------------------------------------------------------------------- #
# Company names (§5.2)
# --------------------------------------------------------------------------- #
def company_names(symbol: str, profile_name: str, aliases: pd.DataFrame | None) -> list[str]:
    names = {symbol.lower()}
    if profile_name:
        short = re.sub(r"^the\s+", "", profile_name.strip(), flags=re.I)
        short = re.sub(r"[,.]?\s+(inc|incorporated|corp|corporation|co|company|ltd|limited|plc|pbc|"
                       r"holdings|group|sa|ag|nv)\.?$", "", short, flags=re.I)
        names.add(short.lower())
    if aliases is not None and len(aliases):
        names.update(a.strip().lower() for a in aliases.loc[aliases["ticker"] == symbol, "alias"])
    return sorted(n for n in names if n)


def _norm(s: str) -> str:
    """Treat "&" as a space and collapse runs of spaces: FMP titles sometimes lose the "&"
    ("Johnson  Johnson (JNJ) PT Raised ..."), which must still match "johnson & johnson"."""
    return re.sub(r"\s+", " ", s.replace("&", " ")).strip()


def mentions(text, names: list[str]) -> bool:
    if not isinstance(text, str) or not text:
        return False
    low = _norm(text.lower().replace("’", "'"))
    for n in map(_norm, names):
        # optional "s" for possessives written without an apostrophe ("Microsofts Results")
        if re.search(rf"(?<![a-z0-9]){re.escape(n)}s?(?![a-z0-9])", low):
            return True
    return False


def first_other_ticker(title: str, own_tickers: set[str]) -> str | None:
    """The first "(TICKER)" in the title if it is not one of ours."""
    m = TICKER_IN_PARENS.search(title or "")
    if m and m.group(1).upper() not in own_tickers:
        return m.group(1)
    return None


def wrong_company(title_clean: str, t_company, names: list[str], own_tickers: set[str]) -> bool:
    if not title_clean:
        return False
    if not mentions(title_clean, names):
        return True                                   # none of the ticker's names appear
    if isinstance(t_company, str) and t_company.strip() and not mentions(t_company, names):
        return True                                   # the headline is about another company
    return first_other_ticker(title_clean, own_tickers) is not None


# --------------------------------------------------------------------------- #
# §4.3 status
# --------------------------------------------------------------------------- #
def _differs(a, b, tol: float) -> bool:
    if a is None or b is None or (isinstance(a, float) and math.isnan(a)) or (isinstance(b, float) and math.isnan(b)):
        return not (pd.isna(a) and pd.isna(b))
    if b == 0:
        return a != 0
    return abs(float(a) / float(b) - 1) > tol


def assign_status(row, tol: float) -> dict:
    title, firm_t, firm_api = row["title_clean"], row["firm_title"], row["firm_api"]
    t_target, api_target = row["t_target"], row["api_target"]
    has_firm, has_target = pd.notna(firm_t), pd.notna(t_target)

    if not title:
        status = "no_title"
    elif has_firm and has_target:
        same = (firm_t == firm_api) and not _differs(t_target, api_target, tol)
        status = "confirmed" if same else "corrected"
    elif has_firm:
        status = "firm_only"
    else:
        status = "api_only"     # includes target-only headlines ("Stock Receives A $195 Price Target")

    firm = firm_t if has_firm else firm_api
    target = t_target if has_target else api_target
    originals = []
    if has_firm and firm_t != firm_api:
        originals.append(f"firm={row['api_firm_raw']}")
    if has_target and _differs(t_target, api_target, tol):
        originals.append(f"target={api_target}")
    return {"title_status": status, "firm": firm, "target": target,
            "api_original_values": "; ".join(originals)}


# --------------------------------------------------------------------------- #
# §5 checks and §8 tiers
# --------------------------------------------------------------------------- #
def validate(df: pd.DataFrame, cfg: dict, not_12m_types: set[str]) -> pd.DataFrame:
    df = df.copy()
    tol_price = float(cfg["price_tolerance"])
    lo, hi = (float(x) for x in cfg["target_band"])
    start = pd.Timestamp(cfg["start_date"]).date()
    keep_roundups = bool(cfg.get("keep_sameday_roundups", False))
    reasons: list[list[str]] = []
    pwp_bad = []

    for r in df.itertuples():
        rs = []
        commentary = r.t_type == "single_firm_commentary"
        if r.title_status == "firm_only" and r.firm_title != r.firm_api:
            rs.append("unverifiable_target")
        elif commentary and (pd.isna(r.firm_title) or r.firm_title != r.firm_api):
            rs.append("unverifiable_target")        # commentary is kept only for FMP's own firm
        if r.wrong_company:
            rs.append("wrong_company")
        if getattr(r, "self_coverage", 0):
            rs.append("self_coverage")
        if r.t_type == "roundup" and (not keep_roundups or RECAP_ROUNDUP.search(r.title_clean or "")):
            rs.append("roundup")

        bad = None
        if pd.notna(r.price_when_posted) and pd.notna(r.price_at_call) and r.price_at_call > 0:
            bad = abs(r.price_when_posted / r.price_at_call - 1) > tol_price
        pwp_bad.append(int(bool(bad)))
        must_pass = commentary or r.title_status not in HEADLINE_VERIFIED
        if must_pass:                                   # headline-verified targets are only flagged
            if bad:
                rs.append("price_mismatch")
            elif pd.isna(r.price_when_posted) and r.title_status in ("api_only", "firm_only"):
                rs.append("price_unverifiable")

        if r.t_type in not_12m_types:
            rs.append("not_12m")

        if pd.isna(r.price_at_call) or pd.isna(r.adj_target):
            rs.append("no_price_data")
        elif not (lo <= r.adj_target / r.price_at_call <= hi):
            rs.append("out_of_band")

        if pd.notna(r.call_date) and r.call_date < start:
            rs.append("before_start")
        if r.title_status == "no_title":
            rs.append("no_title")
        reasons.append(rs)

    df["price_when_posted_bad"] = pwp_bad
    df["_reasons"] = reasons
    df["dup_of"] = None
    _mark_duplicates(df, cfg)

    df["all_reasons"] = df["_reasons"].map(lambda rs: ";".join(sorted(set(rs), key=REASON_ORDER.index)))
    df["drop_reason"] = df["_reasons"].map(
        lambda rs: min(rs, key=REASON_ORDER.index) if rs else None)
    # Tier A: headline confirms firm and target. Tier B: firm_only / api_only, plus
    # single-firm commentary (FMP's firm, price check passed) flagged is_reiteration = 1.
    df["is_reiteration"] = (df["t_type"] == "single_firm_commentary").astype(int)
    df["tier"] = None
    keep = df["drop_reason"].isna()
    df.loc[keep & df["title_status"].isin(["confirmed", "corrected"]), "tier"] = "A"
    df.loc[keep & df["title_status"].isin(["firm_only", "api_only"]), "tier"] = "B"
    df.loc[keep & (df["is_reiteration"] == 1), "tier"] = "B"
    return df.drop(columns="_reasons")


def _mark_duplicates(df: pd.DataFrame, cfg: dict) -> None:
    """§5.6 among rows no other rule dropped: same firm + stock + adj target (±tol) within N days."""
    window = int(cfg["dedup_window_days"])
    tol = float(cfg["dedup_target_tolerance"])
    cand = df[df["_reasons"].map(len) == 0].copy()
    if cand.empty:
        return
    cand["_rank"] = cand["title_status"].map(STATUS_RANK)
    cand = cand.sort_values(["_rank", "published_ts", "call_id"])
    taken: set = set()
    for idx, k in cand.iterrows():
        if idx in taken:
            continue
        same = cand[(cand.index != idx) & (~cand.index.isin(taken))
                    & (cand["symbol"] == k["symbol"]) & (cand["firm"] == k["firm"])]
        if same.empty:
            continue
        close_target = (same["adj_target"] / k["adj_target"] - 1).abs() <= tol
        close_date = same["call_date"].map(lambda d: abs((d - k["call_date"]).days) <= window)
        for j in same[close_target & close_date].index:
            taken.add(j)
            df.at[j, "dup_of"] = k["call_id"]
            df.at[j, "_reasons"].append("duplicate")   # the stored list is mutated in place
