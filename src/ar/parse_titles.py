"""§4 — read the headline.

Regex first (free). Titles the regex can't read, and titles with a weak
"maybe not a 12-month target" signal, go to Claude Haiku (see llm.py).

parse_title() returns the §4.1 fields plus:
    regex_pattern  which pattern matched ("none" if none, "no_title" if the title is empty)
    needs_llm      True if Haiku should read this title
    type_flag      the weak keyword that made t_type uncertain, if any

t_type values: official_12m, long_term, scenario, single_firm_commentary,
roundup, not_a_call (and no_title for an empty title). Regex headlines that
only name a firm's view ("..., says UBS", "... - Goldman Sachs", "Barclays
still doesn't like ...") are single_firm_commentary, the same type Haiku
gives such headlines.
"""
from __future__ import annotations

import re

FIELDS = ["t_firm", "t_company", "t_target", "t_prev_target", "t_action", "t_rating", "t_type"]

PREFIX = re.compile(r"^\s*(?:update|updated|correction|corrected)\s*\d*\s*[:\-–]\s*", re.I)
NUM = r"[\d,]+(?:\.\d+)?"
PRICE = rf"\$\s?(?P<pt>{NUM})"
PREV = rf"(?:\s+from\s+\$\s?(?P<prev>{NUM}))?"
MOVE = (r"(?P<move>raised|lowered|cut|increased|decreased|reduced|boosted|trimmed|lifted|"
        r"maintained|reiterated|set)")
FIRM_AT_START = r"[A-Z][A-Za-z0-9.&'/ -]{0,40}?"
RATING_VERBS = r"Maintains|Reiterates|Upgrades|Downgrades|Initiates|Assumes|Resumes|Reinstates|Starts|Sticks"
TARGET_VERBS = r"Raises|Lowers|Cuts|Boosts|Lifts|Trims|Bumps|Hikes|Slashes"

I = re.IGNORECASE


def _p(name, rx, flags=0, firm_first=False, known_firm=False, firm_group="firm"):
    return {"name": name, "rx": re.compile(rx, flags), "firm_first": firm_first,
            "known_firm": known_firm, "firm_group": firm_group}


# Order matters: the first pattern that matches (and passes its guards) wins.
PATTERNS = [
    # TheFly: "Alphabet price target raised to $435 from $395 at Roth Capital"
    _p("thefly_pt", rf"^(?P<subject>.+?)\s+price target\s+{MOVE}\s+to\s+{PRICE}{PREV}\s+at\s+(?P<firm>.+)$", I),
    # StreetInsider: "Apple (AAPL) PT Raised to $315 at JPMorgan, 'Robust iPhone Demand'"
    _p("streetinsider_pt", rf"^(?P<subject>.+?)\s+PT\s+(?:{MOVE}\s+)?to\s+{PRICE}{PREV}\s+at\s+(?P<firm>.+)$", I),
    # TipRanks: "Microsoft (MSFT) Stock: $371 Price Target From Argus"
    _p("tipranks_pt", rf"^(?P<subject>.+?)\s+Stock(?:\s+Price)?(?:\s+\([^)]*\))?:\s+{PRICE}\s+"
                      rf"(?:Price\s+)?Target(?:\s+From\s+(?P<firm>.+?))?(?:\s+And\s+.+?\s+Rating)?$", I),
    # "Apple Stock Receives A $195 Price Target (AAPL)"
    _p("receives_pt", rf"^(?P<subject>.+?)\s+Stock\s+Receives\s+an?\s+{PRICE}\s+Price\s+Target", I),
    # Benzinga: "Mizuho Maintains Buy on Microsoft, Lowers Price Target to $340"
    _p("benzinga_pt", rf"^(?P<firm>{FIRM_AT_START})\s+(?P<verb>{RATING_VERBS})\s+(?P<subject>[^;]*?),?\s+"
                      rf"(?P<move>(?i:raises|lowers|maintains|sets|announces|cuts|boosts|trims))\s+"
                      rf"(?i:price target)\s+(?i:to|of|at)\s+{PRICE}", firm_first=True),
    # "Goldman Raises Apple Price Target To $230" (firm must be a known firm)
    _p("firm_target_pt", rf"^(?P<firm>{FIRM_AT_START})\s+(?P<move>{TARGET_VERBS})\s+(?P<subject>.+?)\s+"
                         rf"(?i:price target)\s+(?i:to)\s+{PRICE}", firm_first=True, known_firm=True),
    # "Dan Ives Hikes Apple Price Target To $310" (firm only if the name is a known firm)
    _p("generic_pt", rf"^(?P<who>.+?)\s+(?P<move>(?i:hikes|raises|lifts|boosts|cuts|lowers|trims|slashes))\s+"
                     rf"(?P<subject>.+?)\s+(?i:price target)\s+(?i:to)\s+{PRICE}", firm_group="who"),
    # TheFly rating change: "Microsoft downgraded to Hold from Buy at Stifel"
    _p("thefly_rating", r"^(?P<subject>.+?)\s+(?P<verb>upgraded|downgraded|initiated|assumed|resumed|"
                        r"reinstated|reiterated|started)\b.*?\s+at\s+(?P<firm>.+)$", I),
    # TheFly lowercase: "Wolfe starts Alphabet at Outperform, sees upside to estimates"
    _p("thefly_firm_action", rf"^(?P<firm>{FIRM_AT_START})\s+(?P<verb>starts|initiates|upgrades|downgrades|"
                             rf"reiterates|resumes|reinstates|assumes)\s+(?P<subject>.+?)\s+(?:at|to|with)\s+",
       firm_first=True),
    # "Goldman Cuts Apple Price Target, Sees Stock Plunging to $82 ..." (no target stated)
    _p("firm_target_verb", rf"^(?P<firm>{FIRM_AT_START})\s+(?P<move>{TARGET_VERBS})\b(?P<subject>[^;]*)$",
       firm_first=True, known_firm=True),
    # "KeyBanc Reiterates Underweight Rating on Apple (AAPL)"
    _p("firm_rating", rf"^(?P<firm>{FIRM_AT_START})\s+(?P<verb>{RATING_VERBS})\b(?P<subject>[^;]*)$",
       firm_first=True),
    # TipRanks: "Apple (AAPL) Receives a Buy from Monness"
    _p("receives_rating", r"^(?P<subject>.+?)\s+Receives\s+an?\s+[A-Za-z-]+(?:\s+[A-Za-z-]+)?\s+"
                          r"(?:Rating\s+)?from\s+(?P<firm>.+)$", I),
    # Commentary naming a firm at the end: "..., says UBS" / "... - Goldman Sachs"
    _p("says_firm", r"^(?P<subject>.+?),?\s+(?i:says)\s+(?P<firm>[A-Z][A-Za-z0-9.&' -]{0,40})$", known_firm=True),
    _p("dash_firm", r"^(?P<subject>.+?)\s+-\s+(?P<firm>[A-Z][A-Za-z0-9.&' ]{0,40})$", known_firm=True),
]

# Regex patterns whose headlines report one firm's view, not a price-target/rating action.
COMMENTARY_PATTERNS = {"says_firm", "dash_firm", "firm_at_start"}
# A firm-led headline with one of these words reports a rating/target action, not commentary
# ("Melius ... upgrades to Buy", "Morgan Stanley ups Microsoft target").
CALL_ACTION = re.compile(
    r"\b(upgrad\w*|downgrad\w*|initiat\w*|price target|PT|target|raises?|raised|lowers?|lowered|"
    r"cuts?|boosts?|lifts?|trims?|hikes?|ups|slash\w*)\b", re.IGNORECASE)
# The only t_type changes Haiku may make to a headline the regex already read.
LLM_TYPE_OVERRIDES = {"long_term", "scenario", "roundup"}

RATINGS = {
    "buy", "strong buy", "sell", "strong sell", "hold", "neutral", "outperform", "underperform",
    "overweight", "underweight", "equal weight", "equal-weight", "market perform", "sector perform",
    "sector weight", "peer perform", "in-line", "in line", "market outperform", "sector outperform",
    "market weight", "accumulate", "reduce", "positive", "negative", "speculative buy", "moderate buy",
    "perform", "add", "top pick", "conviction buy", "market underperform", "sector underperform",
}
RATING_WORD = r"(?P<r>[A-Z][A-Za-z-]*(?:\s+[A-Z][A-Za-z-]*)?)"
RATING_RX = [re.compile(rx) for rx in (
    rf"\bto\s+{RATING_WORD}\s+from\b",
    rf"\bwith\s+an?\s+{RATING_WORD}",
    rf"\bMaintains\s+{RATING_WORD}\s+on\b",
    rf"\bReiterates\s+{RATING_WORD}\s+Rating\b",
    rf"\bSticks\s+to\s+Its\s+{RATING_WORD}\s+Rating\b",
    rf"\bReceives\s+an?\s+{RATING_WORD}\s+(?:Rating\s+)?from\b",
    rf"\bAnd\s+{RATING_WORD}\s+Rating\b",
    rf"\b(?:at|to)\s+{RATING_WORD}(?=\s*(?:,|;|$|\s+from|\s+at|\s+on|\s+-))",
)]

ACTION_WORDS = {
    "raised": "raised", "raises": "raised", "increased": "raised", "boosted": "raised", "boosts": "raised",
    "lifted": "raised", "lifts": "raised", "hikes": "raised", "bumps": "raised",
    "lowered": "lowered", "lowers": "lowered", "cut": "lowered", "cuts": "lowered", "decreased": "lowered",
    "reduced": "lowered", "trimmed": "lowered", "trims": "lowered", "slashes": "lowered",
    "initiated": "initiated", "initiates": "initiated", "starts": "initiated", "started": "initiated",
    "assumed": "initiated", "assumes": "initiated", "resumed": "initiated", "resumes": "initiated",
    "reinstated": "initiated", "reinstates": "initiated",
    "upgraded": "upgraded", "upgrades": "upgraded",
    "downgraded": "downgraded", "downgrades": "downgraded",
    "reiterated": "reiterated", "reiterates": "reiterated", "sticks": "reiterated",
    "maintained": "maintained", "maintains": "maintained",
}

# §4.2 step 3. Strong signals decide t_type without the LLM; weak ones send the
# title to Haiku to confirm (and stay official_12m if Haiku is unavailable).
STRONG_TYPE_FLAGS = [
    (re.compile(r"\bby\s+(?:the\s+end\s+of\s+)?(?:20\d\d|fiscal\s+20\d\d)\b", I), "long_term"),
    (re.compile(r"\b(?:bull|bear|base)[- ]case\b", I), "scenario"),
    (re.compile(r"\bif\b[^.]*\brecession\b", I), "scenario"),
    (re.compile(rf"\$\s?{NUM}\s*(?:trillion|tn)\b", I), "long_term"),
    (re.compile(r"\bcould\s+(?:reach|hit|fall|drop|rise|climb|soar|plunge)\b[^$]*\$", I), "scenario"),
    (re.compile(r"\bplung\w*\s+to\s+\$", I), "scenario"),
]
WEAK_TYPE_FLAGS = [
    re.compile(r"\blong[- ]term\b", I), re.compile(r"\bmulti[- ]year\b", I),
    re.compile(r"\b\d+[- ]year\b", I), re.compile(r"\bscenario\b", I),
    re.compile(r"\bmarket\s+cap\b", I), re.compile(r"\bvaluation\b", I),
    re.compile(r"\bcould\s+(?:reach|hit|fall)\b", I),
]


def clean_title(title) -> str:
    if not isinstance(title, str):
        return ""
    t = title.replace("’", "'").replace("‘", "'").replace("�", "'")
    t = PREFIX.sub("", t.strip())
    return re.sub(r"\s+", " ", t).strip()


def to_number(text):
    if text is None:
        return None
    try:
        return float(str(text).replace(",", "").replace("$", "").strip())
    except ValueError:
        return None


def find_rating(title: str):
    for rx in RATING_RX:
        for m in rx.finditer(title):
            r = m.group("r").strip()
            if r.lower() in RATINGS:
                return r
            first = r.split()[0]
            if first.lower() in RATINGS:
                return first
    return None


def classify_type(title: str):
    """(t_type, weak_flag). t_type is official_12m unless a strong flag fires."""
    for rx, t_type in STRONG_TYPE_FLAGS:
        if rx.search(title):
            return t_type, None
    for rx in WEAK_TYPE_FLAGS:
        m = rx.search(title)
        if m:
            return "official_12m", m.group(0)
    return "official_12m", None


def _subject_company(subject: str | None) -> str | None:
    if not subject:
        return None
    s = re.sub(r"\((?:NASDAQ|NYSE|NYSEAMERICAN)?:?\s*[A-Z.]+\)", "", subject)
    s = re.sub(r"\b(?:stock|shares)\b.*$", "", s, flags=I)
    s = re.sub(r"^\s*(?:on|in)\s+", "", s.strip(), flags=I)
    # Benzinga "Maintains Buy on Microsoft" -> "Microsoft" (only when the words before "on" are a rating)
    m = re.match(r"^(?P<rating>[A-Za-z -]+?)\s+(?:Rating\s+)?on\s+(?P<rest>.+)$", s)
    if m and m.group("rating").strip().lower() in RATINGS:
        s = m.group("rest")
    return s.strip(" ,:;'") or None


def parse_title(title, firms, mentions_company=None) -> dict:
    """Parse one headline with regex.

    firms: a firms.FirmResolver (known firm spellings).
    mentions_company: optional callable(text) -> bool; firm-first patterns are
        skipped when the "firm" text is really the company ("Apple In Focus After ...").
    """
    out = {f: None for f in FIELDS}
    out.update(regex_pattern="none", needs_llm=False, type_flag=None, title_clean="")
    t = clean_title(title)
    out["title_clean"] = t
    if not t:
        out.update(regex_pattern="no_title", t_type="no_title", t_action="other")
        return out

    out["t_type"], out["type_flag"] = classify_type(t)
    out["t_rating"] = find_rating(t)

    for p in PATTERNS:
        m = p["rx"].search(t)
        if not m:
            continue
        g = m.groupdict()
        raw_firm = g.get(p["firm_group"])
        firm, known = (firms.match_title_firm(raw_firm) if raw_firm else (None, False))
        if p["firm_group"] == "who":
            firm = firm if known else None          # a person's name is not a firm
        elif p["known_firm"] and not known:
            continue
        if p["firm_first"] and mentions_company is not None and raw_firm and mentions_company(raw_firm):
            continue
        out["regex_pattern"] = p["name"]
        out["t_firm"] = firm or None
        out["t_target"] = to_number(g.get("pt"))
        out["t_prev_target"] = to_number(g.get("prev"))
        word = (g.get("move") or g.get("verb") or "").lower()
        out["t_action"] = ACTION_WORDS.get(word, "other")
        out["t_company"] = _subject_company(g.get("subject"))
        if p["name"] in COMMENTARY_PATTERNS and out["t_type"] == "official_12m" and not CALL_ACTION.search(t):
            out["t_type"] = "single_firm_commentary"
        out["needs_llm"] = out["type_flag"] is not None
        return out

    # Fallback: free-form headline that starts with a known firm ("Barclays still doesn't like ...").
    firm = firms.firm_at_start(t)
    if firm and not (mentions_company and mentions_company(firm)):
        out.update(regex_pattern="firm_at_start", t_firm=firm, t_action="other",
                   needs_llm=out["type_flag"] is not None)
        if out["t_type"] == "official_12m" and not CALL_ACTION.search(t):
            out["t_type"] = "single_firm_commentary"
        return out

    out["t_action"] = "other"
    out["needs_llm"] = True        # nothing usable: ask Haiku
    return out


def merge_llm(parsed: dict, llm_result: dict | None) -> dict:
    """Fold a Haiku result into a regex result; sets parsed_by (regex | llm | none).

    If the regex found a pattern, Haiku was only asked to confirm a weak
    long-term/scenario keyword: it may change t_type to long_term, scenario or
    roundup, and nothing else. Otherwise Haiku's fields are used as they are.
    """
    if parsed.get("regex_pattern") == "no_title":
        parsed["parsed_by"] = "none"
        return parsed
    regex_read = parsed.get("regex_pattern") != "none"
    if not llm_result:
        parsed["parsed_by"] = "regex" if regex_read else "none"
        if not regex_read:
            parsed["t_type"] = parsed.get("t_type") or "official_12m"
        return parsed
    if regex_read:
        if llm_result.get("t_type") in LLM_TYPE_OVERRIDES:
            parsed["t_type"] = llm_result["t_type"]
        parsed["parsed_by"] = "regex"
        return parsed
    for f in FIELDS:
        v = llm_result.get(f)
        if f in ("t_target", "t_prev_target"):
            v = to_number(v)
        parsed[f] = v
    parsed["parsed_by"] = "llm"
    return parsed
