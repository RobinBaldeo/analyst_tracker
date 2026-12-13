"""Download FMP price-target news, validate each record against its newsTitle,
and write a clean flat file (CSV) per ticker.

The newsTitle is the source of truth for analystCompany, priceTarget,
adjPriceTarget and priceWhenPosted when the title contains that information;
otherwise the API value is kept. newsURL is dropped from the flat file.

Usage (from the project root):
    .venv/Scripts/python.exe script/fetch_clean_targets.py AAPL MSFT WM
    .venv/Scripts/python.exe script/fetch_clean_targets.py --offline AAPL
        (--offline re-cleans data/raw/<SYM>_price_targets_raw.json without calling the API)

Outputs:
    data/raw/<SYM>_price_targets_raw.json   untouched API download
    data/clean/<SYM>_price_targets.csv      cleaned flat file

Extra columns in the flat file:
    previousPriceTarget  "from $Y" in the title, when present
    titleStatus          confirmed      title agrees with the API values
                         corrected      title overrode one or more API values
                         no_title_data  title has no firm or price to check against
                         other_company  title is about a different company; left as is
                         firm_unverified  commentary title mentions a different firm
                                        than the API (e.g. "..., says UBS"); left as is
    correctedFields      fields overwritten from the title, ";"-separated
    apiOriginalValues    the API values that were overwritten
"""
import json
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
CLEAN_DIR = ROOT / "data" / "clean"
BASE = "https://financialmodelingprep.com/stable"

OUTPUT_COLUMNS = [
    "symbol", "publishedDate", "newsTitle", "analystName", "analystCompany",
    "priceTarget", "adjPriceTarget", "previousPriceTarget", "priceWhenPosted",
    "newsPublisher", "newsBaseURL",
    "titleStatus", "correctedFields", "apiOriginalValues",
]

# Alternate firm names -> one canonical name. Names that differ only by
# punctuation or generic words (see FIRM_NOISE) already match without an entry.
FIRM_ALIASES = {
    "citi": "Citigroup",
    "jpmorgan": "J.P. Morgan",
    "baird": "Robert W. Baird",
    "bernstein socgen": "Bernstein",
    "societe generale bernstein": "Bernstein",
    "bofa": "Bank of America Securities",
    "b of a": "Bank of America Securities",
    "bank of america": "Bank of America Securities",
    "goldman": "Goldman Sachs",
    "exane bnp paribas": "BNP Paribas",
    "stifel": "Stifel Nicolaus",
    "loop": "Loop Capital Markets",
    "mizuho": "Mizuho Securities",
    "deutsche": "Deutsche Bank",
    "evercore": "Evercore ISI",
    "truist": "Truist Financial",
    "canaccord": "Canaccord Genuity",
    "cowen": "TD Cowen",
    "rothschild & co redburn": "Redburn Partners",
    "redburn atlantic": "Redburn Partners",
    "seaport": "Seaport Global",
    "wolfe": "Wolfe Research",
    "ms": "Morgan Stanley",
    "citizens": "Citizens JMP",
    "jmp": "Citizens JMP",
}

# Brand names headlines use instead of the legal company name.
COMPANY_BRANDS = {
    "GOOGL": ["google"],
    "GOOG": ["google"],
    "META": ["facebook"],
}

# Generic words ignored when comparing two firm names.
FIRM_NOISE = {"securities", "capital", "markets", "group", "co", "and",
              "partners", "llc", "inc", "isi", "research"}

# Words that end the firm name in "... at <Firm> Post WWDC 2026" style titles.
FIRM_STOP = re.compile(
    r"\s+(?:post|following|after|ahead|amid|on|citing|as|despite|"
    r"in|for|with|due)\b.*$|\s*[;,(–—].*$|\s+-\s.*$",
    re.IGNORECASE,
)

PRICE = r"\$(?P<pt>[\d,]+(?:\.\d+)?)"
PREV = r"(?:\s+from\s+\$(?P<prev>[\d,]+(?:\.\d+)?))?"
MOVE = r"(?:raised|lowered|cut|increased|decreased|reduced|boosted|trimmed|maintained|set)"
# A firm name at the start of a headline: short, starts with a capital, no
# sentence punctuation. Verbs are case-sensitive ("Maintains", not "maintains").
FIRM_AT_START = r"[A-Z][A-Za-z0-9.&'/ -]{0,40}?"
FIRM_VERB = (r"(?:Maintains|Reiterates|Upgrades|Downgrades|Initiates|Assumes|"
             r"Resumes|Reinstates|Starts|Sticks)")

# (name, regex, firm_first, require_known_firm)
# Patterns with require_known_firm=True are commentary headlines ("..., says UBS",
# "... - Goldman Sachs"): they name a firm but do not state it made this call,
# so they can confirm analystCompany but never overwrite it.
# Groups: subject (the company part of the title), firm, pt, prev.
PATTERNS = [
    # TheFly: "Apple price target raised to $320 from $279 at Goldman Sachs"
    ("thefly_pt", re.compile(
        rf"^(?P<subject>.+?)\s+price target\s+{MOVE}\s+to\s+{PRICE}{PREV}\s+at\s+(?P<firm>.+)$",
        re.IGNORECASE), False, False),
    # StreetInsider: "Apple (AAPL) PT Raised to $380 at Bernstein SocGen Group"
    ("streetinsider_pt", re.compile(
        rf"^(?P<subject>.+?)\s+PT\s+(?:{MOVE}\s+)?to\s+{PRICE}{PREV}\s+at\s+(?P<firm>.+)$",
        re.IGNORECASE), False, False),
    # TipRanks: "Microsoft (MSFT) Stock: $371 Price Target From Argus"
    #           "Apple (AAPL) Stock: $185 Target And Overweight Rating"
    ("tipranks_pt", re.compile(
        rf"^(?P<subject>.+?)\s+Stock(?:\s+Price)?(?:\s+\([^)]*\))?:\s+{PRICE}\s+(?:Price\s+)?Target"
        rf"(?:\s+From\s+(?P<firm>.+?))?(?:\s+And\s+.+)?$",
        re.IGNORECASE), False, False),
    # "Apple Stock Receives A $195 Price Target (AAPL)"
    ("receives_pt", re.compile(
        rf"^(?P<subject>.+?)\s+Stock\s+Receives\s+an?\s+{PRICE}\s+Price\s+Target",
        re.IGNORECASE), False, False),
    # Benzinga: "Mizuho Maintains Buy on Microsoft, Lowers Price Target to $340"
    ("benzinga_pt", re.compile(
        rf"^(?P<firm>{FIRM_AT_START})\s+{FIRM_VERB}\b(?P<subject>[^;]*?),?\s+"
        rf"(?i:raises|lowers|maintains|sets|announces|cuts|boosts|trims)\s+"
        rf"(?i:price target)\s+(?i:to|of|at)\s+{PRICE}"), True, False),
    # TheFly rating change: "Microsoft downgraded to Hold from Buy at Stifel"
    ("thefly_rating", re.compile(
        r"^(?P<subject>.+?)\s+(?:upgraded|downgraded|initiated|assumed|resumed|"
        r"reinstated|reiterated)\b.*?\s+at\s+(?P<firm>.+)$",
        re.IGNORECASE), False, False),
    # "KeyBanc Reiterates Underweight Rating on Apple (AAPL)"
    ("firm_rating", re.compile(
        rf"^(?P<firm>{FIRM_AT_START})\s+{FIRM_VERB}\b(?P<subject>[^;]*)$"), True, False),
    # TheFly lowercase: "Wolfe starts Alphabet at Outperform, sees upside to estimates"
    ("thefly_firm_action", re.compile(
        rf"^(?P<firm>{FIRM_AT_START})\s+(?:starts|initiates|upgrades|downgrades|reiterates|"
        rf"resumes|reinstates|assumes)\s+(?P<subject>.+?)\s+(?:at|to|with)\s+"), True, False),
    # TipRanks: "Apple (AAPL) Receives a Buy from Monness"
    ("receives_rating", re.compile(
        r"^(?P<subject>.+?)\s+Receives\s+an?\s+[A-Za-z-]+(?:\s+[A-Za-z-]+)?\s+"
        r"(?:Rating\s+)?from\s+(?P<firm>.+)$", re.IGNORECASE), False, False),
    # "Apple's new features improve 'usability' ..., says UBS"
    ("says_firm", re.compile(
        r"^(?P<subject>.+?),?\s+(?i:says)\s+(?P<firm>[A-Z][A-Za-z0-9.&' -]{0,40})$"), False, True),
    # "Apple (AAPL) Lead Times Increase in January Due to Omicron - Goldman Sachs"
    ("dash_firm", re.compile(
        r"^(?P<subject>.+?)\s+-\s+(?P<firm>[A-Z][A-Za-z0-9.&' ]{0,40})$"), False, True),
]


# --------------------------------------------------------------------------- #
# Download
# --------------------------------------------------------------------------- #
def load_api_key() -> str:
    """FMP_API_KEY from the environment, else from the project's .env file."""
    if os.environ.get("FMP_API_KEY"):
        return os.environ["FMP_API_KEY"]
    env_file = ROOT / ".env"
    if env_file.exists():
        for line in env_file.read_text().splitlines():
            name, _, value = line.partition("=")
            if name.strip() == "FMP_API_KEY":
                return value.strip().strip('"').strip("'")
    sys.exit("FMP_API_KEY not set and not found in .env")


def fetch_price_targets(symbol: str, key: str) -> list[dict]:
    rows, page = [], 0
    while True:
        r = requests.get(f"{BASE}/price-target-news",
                         params={"symbol": symbol, "page": page, "limit": 100},
                         headers={"apikey": key}, timeout=30)
        r.raise_for_status()
        batch = r.json()
        if not batch:
            break
        rows.extend(batch)
        page += 1
        time.sleep(0.25)  # stay well under the rate limit
    return rows


def fetch_company_name(symbol: str, key: str | None) -> str:
    """Company name from the FMP profile; empty string if unavailable."""
    if not key:
        return ""
    try:
        r = requests.get(f"{BASE}/profile", params={"symbol": symbol},
                         headers={"apikey": key}, timeout=30)
        r.raise_for_status()
        data = r.json()
        return data[0].get("companyName", "") if data else ""
    except (requests.RequestException, ValueError, KeyError, IndexError):
        return ""


# --------------------------------------------------------------------------- #
# Firm names
# --------------------------------------------------------------------------- #
def norm_firm(name) -> str:
    """'D.A. Davidson & Co.' -> 'da davidson'; drops '(US)' style parentheses."""
    text = re.sub(r"\([^)]*\)", " ", str(name).lower())
    text = re.sub(r"[.']", "", text).replace("&", " and ")
    return " ".join(w for w in re.sub(r"[^a-z0-9 ]", " ", text).split() if w not in FIRM_NOISE)


ALIAS_BY_NORM = {norm_firm(k): v for k, v in FIRM_ALIASES.items()}


def firm_id(name) -> str:
    """Identity used to decide whether two firm names are the same firm."""
    n = norm_firm(name)
    return norm_firm(ALIAS_BY_NORM.get(n, name))


class FirmMatcher:
    """Maps firm strings from titles to one display name per firm."""

    def __init__(self, api_firms):
        firms = [f for f in api_firms if isinstance(f, str) and f.strip()]
        # Display name per firm: the API's most common spelling, else the alias target.
        self.display = {}
        for firm, _ in Counter(firms).most_common():
            self.display.setdefault(firm_id(firm), firm)
        for canonical in FIRM_ALIASES.values():
            self.display.setdefault(firm_id(canonical), canonical)
        # Every known spelling, longest first, for prefix matching.
        spellings = set(firms) | set(FIRM_ALIASES) | set(FIRM_ALIASES.values())
        self.known = sorted({norm_firm(s): s for s in spellings if norm_firm(s)}.items(),
                            key=lambda kv: len(kv[0]), reverse=True)

    def match(self, raw: str):
        """(display_name, is_known_firm) for a firm string taken from a title.

        Matches the longest known name the string starts with, so trailing text
        such as "Post WWDC 2026" is ignored; otherwise trims at stop words.
        """
        raw = str(raw).strip().rstrip(".")
        n = norm_firm(raw)
        for known_norm, spelling in self.known:
            if n == known_norm or n.startswith(known_norm + " "):
                return self.display.get(firm_id(spelling), spelling), True
        return FIRM_STOP.sub("", raw).strip(), False

    def at_start_of(self, title: str):
        """Known firm that the title starts with ('Barclays still doesn't like ...')."""
        lower = title.lower()
        for _, spelling in self.known:
            s = spelling.lower()
            if lower.startswith(s) and (len(lower) == len(s) or lower[len(s)] in " :'"):
                return self.display.get(firm_id(spelling), spelling)
        return None


# --------------------------------------------------------------------------- #
# Title parsing
# --------------------------------------------------------------------------- #
def company_keys(symbol: str, company_name: str) -> list[str]:
    """Lower-case strings that identify the company in a headline."""
    short = re.sub(r"[,.]?\s+(inc|incorporated|corp|corporation|co|company|ltd|"
                   r"limited|plc|pbc|holdings|group|sa|ag|nv)\.?$", "",
                   company_name.strip(), flags=re.IGNORECASE)
    keys = {f"({symbol.lower()})", f": {symbol.lower()})", symbol.lower(),
            *COMPANY_BRANDS.get(symbol.upper(), [])}
    if short:
        keys.add(short.lower())
        keys.add(short.split()[0].lower())
    return sorted(keys)


def mentions_company(text, keys: list[str]) -> bool:
    text = f" {str(text).lower()} "
    for k in keys:
        if re.search(rf"(?<![a-z0-9]){re.escape(k)}(?![a-z0-9])", text):
            return True
    return False


def parse_title(title, firms: FirmMatcher, keys: list[str]):
    """Return a dict with firm/pt/prev and 'about_company', or None if nothing usable."""
    if not isinstance(title, str) or not title.strip():
        return None
    title = title.strip()

    for _, rx, firm_first, require_known in PATTERNS:
        m = rx.search(title)
        if not m:
            continue
        g = m.groupdict()
        firm, known = firms.match(g["firm"]) if g.get("firm") else (None, False)
        if require_known and not known:
            continue
        if firm_first and mentions_company(g["firm"], keys):
            continue  # "Apple In Focus After Credit Suisse Upgrades ..." is not a firm
        return {"firm": firm, "pt": g.get("pt"), "prev": g.get("prev"),
                "about_company": mentions_company(g.get("subject") or title, keys),
                "firm_authoritative": not require_known}

    # Fallback: free-form headline that starts with a known firm name
    # ("Barclays still doesn't like Apple shares"). Commentary: confirm only.
    firm = firms.at_start_of(title)
    if firm:
        return {"firm": firm, "pt": None, "prev": None,
                "about_company": mentions_company(title, keys),
                "firm_authoritative": False}
    return None


def to_price(text):
    return float(text.replace(",", "")) if text else None


def differs(a, b) -> bool:
    if pd.isna(a) or pd.isna(b):
        return not (pd.isna(a) and pd.isna(b))
    return abs(float(a) - float(b)) > 0.005


# --------------------------------------------------------------------------- #
# Cleaning
# --------------------------------------------------------------------------- #
def clean_records(rows: list[dict], symbol: str, company_name: str) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    for col in OUTPUT_COLUMNS:
        if col not in df.columns:
            df[col] = None
    df["analystCompany"] = df["analystCompany"].astype(object)

    firms = FirmMatcher(df["analystCompany"].dropna())
    keys = company_keys(symbol, company_name)

    statuses, corrected, originals = [], [], []
    for i, row in df.iterrows():
        parsed = parse_title(row["newsTitle"], firms, keys)
        if parsed is None:
            statuses.append("no_title_data"); corrected.append(""); originals.append("")
            continue
        if not parsed["about_company"]:
            statuses.append("other_company"); corrected.append(""); originals.append("")
            continue

        fixes, before = [], []

        # Firm: overwrite only when the title names a different firm, not a
        # different spelling of the same firm, and only from headlines that
        # state the firm made the call. Commentary headlines are flagged.
        api_firm = row["analystCompany"]
        if parsed["firm"] and firm_id(parsed["firm"]) != firm_id(api_firm):
            if not parsed["firm_authoritative"]:
                statuses.append("firm_unverified"); corrected.append("")
                originals.append(f"title mentions {parsed['firm']}")
                continue
            fixes.append("analystCompany"); before.append(f"analystCompany={api_firm}")
            df.at[i, "analystCompany"] = parsed["firm"]

        # Price target. adjPriceTarget is the split-adjusted target, so it is
        # set to the title's target scaled by the API's own adj/raw ratio
        # (ratio 1 when there was no split, i.e. the title's number).
        title_pt = to_price(parsed["pt"])
        if title_pt is not None:
            api_pt, api_adj = row["priceTarget"], row["adjPriceTarget"]
            ratio = (float(api_adj) / float(api_pt)
                     if pd.notna(api_pt) and pd.notna(api_adj) and float(api_pt) > 0 else 1.0)
            title_adj = round(title_pt * ratio, 2)
            if differs(title_pt, api_pt):
                fixes.append("priceTarget"); before.append(f"priceTarget={api_pt}")
                df.at[i, "priceTarget"] = title_pt
            if differs(title_adj, api_adj):
                fixes.append("adjPriceTarget"); before.append(f"adjPriceTarget={api_adj}")
                df.at[i, "adjPriceTarget"] = title_adj

        prev = to_price(parsed["prev"])
        if prev is not None:
            df.at[i, "previousPriceTarget"] = prev

        # priceWhenPosted: none of the headline formats carry the stock price,
        # so the API value is always kept.

        statuses.append("corrected" if fixes else "confirmed")
        corrected.append(";".join(fixes))
        originals.append("; ".join(before))

    df["titleStatus"], df["correctedFields"], df["apiOriginalValues"] = statuses, corrected, originals
    df["publishedDate"] = pd.to_datetime(df["publishedDate"], errors="coerce")
    df = df.sort_values("publishedDate", ascending=False)
    return df[OUTPUT_COLUMNS]  # newsURL and anything else not listed is dropped


# --------------------------------------------------------------------------- #
def main(args: list[str]) -> None:
    offline = "--offline" in args
    symbols = [a.upper() for a in args if not a.startswith("--")] or ["AAPL"]
    key = None if offline else load_api_key()
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    CLEAN_DIR.mkdir(parents=True, exist_ok=True)

    for symbol in symbols:
        raw_file = RAW_DIR / f"{symbol}_price_targets_raw.json"
        name_file = RAW_DIR / f"{symbol}_company_name.txt"
        if offline:
            if not raw_file.exists():
                print(f"{symbol}: no raw file at {raw_file.relative_to(ROOT)}")
                continue
            rows = json.loads(raw_file.read_text())
            company_name = name_file.read_text().strip() if name_file.exists() else ""
        else:
            rows = fetch_price_targets(symbol, key)
            raw_file.write_text(json.dumps(rows, indent=2))
            company_name = fetch_company_name(symbol, key)
            name_file.write_text(company_name)
        if not rows:
            print(f"{symbol}: no price-target records")
            continue

        df = clean_records(rows, symbol, company_name)
        out = CLEAN_DIR / f"{symbol}_price_targets.csv"
        df.to_csv(out, index=False)

        counts = df["titleStatus"].value_counts().to_dict()
        print(f"{symbol}: {len(df)} records -> {out.relative_to(ROOT)}  {counts}")


if __name__ == "__main__":
    main(sys.argv[1:])
