"""§7 — firm names (data/ref/firm_map.csv) and firm lineage (data/ref/firm_lineage.csv).

firm_map.csv columns:
    raw_name        a firm name as it appears in FMP's analystCompany or in a headline
    canonical_firm  the one name used for that firm
    proposed_by     seed (spec §7.1 table) | rule (name normalisation) | llm (Claude Haiku)
    reviewed        0 until Robin has checked the row, then 1

The first build writes the file and stops until at least one row is marked
reviewed=1. Later builds add only new names (reviewed=0) and keep going.
"""
from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

import pandas as pd

# Spec §7.1 plus names needed by firm_lineage.csv and spellings seen in the pilot pulls.
SEED_FIRM_MAP = {
    "JPMorgan": "J.P. Morgan", "JP Morgan": "J.P. Morgan", "J.P. Morgan": "J.P. Morgan",
    "BofA": "Bank of America", "BofA Securities": "Bank of America",
    "Bank of America Securities": "Bank of America", "Bank of America": "Bank of America",
    "B of A Securities": "Bank of America",
    "Citi": "Citigroup", "Citigroup": "Citigroup",
    "Baird": "Robert W. Baird", "Robert W. Baird": "Robert W. Baird",
    "Canaccord": "Canaccord Genuity", "Canaccord Genuity": "Canaccord Genuity",
    "DA Davidson": "D.A. Davidson", "D.A. Davidson": "D.A. Davidson",
    "Evercore ISI": "Evercore ISI", "Evercore ISI Group": "Evercore ISI", "Evercore": "Evercore ISI",
    "Bernstein": "Bernstein", "Bernstein SocGen Group": "Bernstein",
    "Redburn Atlantic": "Redburn", "Rothschild & Co Redburn": "Redburn", "Redburn Partners": "Redburn",
    "Stifel": "Stifel", "Stifel Nicolaus": "Stifel",
    "Truist": "Truist", "Truist Securities": "Truist", "Truist Financial": "Truist",
    "Mizuho": "Mizuho", "Mizuho Securities": "Mizuho",
    "Loop": "Loop Capital", "Loop Capital": "Loop Capital", "Loop Capital Markets": "Loop Capital",
    "Cowen": "TD Cowen", "Cowen & Co.": "TD Cowen", "TD Cowen": "TD Cowen",
    # Names that firm_lineage.csv refers to; kept separate here so lineage decides.
    "JMP Securities": "JMP Securities", "Citizens JMP": "Citizens", "Citizens": "Citizens",
    "MKM Partners": "MKM Partners", "Roth MKM": "Roth Capital", "Roth Capital": "Roth Capital",
    "Roth Capital Partners": "Roth Capital",
    "Credit Suisse": "Credit Suisse", "UBS": "UBS", "Societe Generale": "Societe Generale",
    # Other variants seen in the AAPL / MSFT / GOOGL / HD / MCD pulls.
    "Exane BNP Paribas": "BNP Paribas", "BNP Paribas Exane": "BNP Paribas", "BNP Paribas": "BNP Paribas",
    "Seaport Global": "Seaport Research Partners", "Seaport Research": "Seaport Research Partners",
    "Seaport Research Partners": "Seaport Research Partners",
    "Telsey": "Telsey Advisory", "Telsey Advisory": "Telsey Advisory", "Telsey Advisory Group": "Telsey Advisory",
    "China Renaissance": "China Renaissance", "China Renaissance Securities (US) Inc.": "China Renaissance",
    "Gordon Haskett": "Gordon Haskett", "Gordon Haskett Capital Corporation": "Gordon Haskett",
    "Goldman": "Goldman Sachs", "Goldman Sachs": "Goldman Sachs",
    "Deutsche": "Deutsche Bank", "Deutsche Bank": "Deutsche Bank",
    "Wolfe": "Wolfe Research", "Wolfe Research": "Wolfe Research",
    "KeyBanc": "KeyBanc", "KeyBanc Capital Markets": "KeyBanc",
    "Tigress Financial": "Tigress Financial", "Tigress Financial Partners": "Tigress Financial",
}

LEGAL_SUFFIX = re.compile(r"\s*\([^)]*\)|,?\s+(?:inc|incorporated|corp|corporation|llc|ltd|limited|plc)\.?$",
                          re.IGNORECASE)


def tidy_name(name: str) -> str:
    """'China Renaissance Securities (US) Inc.' -> 'China Renaissance Securities'"""
    prev = None
    while prev != name:
        prev, name = name, LEGAL_SUFFIX.sub("", name).strip()
    return name

# Generic words ignored when comparing two firm names.
NOISE = {"securities", "capital", "markets", "group", "co", "and", "partners", "llc",
         "inc", "isi", "research", "the", "ltd", "limited", "plc"}

# Words that end a firm name in "... at <Firm> Post WWDC 2026" style headlines.
FIRM_STOP = re.compile(
    r"\s+(?:post|following|after|ahead|amid|on|citing|as|despite|in|for|with|due|says|sees)\b.*$"
    r"|\s*[;,(:'\"‘’“”–—].*$|\s+-\s.*$",
    re.IGNORECASE,
)


def norm(name) -> str:
    """'D.A. Davidson & Co. (US)' -> 'da davidson'"""
    text = re.sub(r"\([^)]*\)", " ", str(name).lower())
    text = re.sub(r"[.'’]", "", text).replace("&", " and ")
    return " ".join(w for w in re.sub(r"[^a-z0-9 ]", " ", text).split() if w not in NOISE)


def load_firm_map(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    if "reviewed" not in df:
        df["reviewed"] = "0"
    if "proposed_by" not in df:
        df["proposed_by"] = ""
    return df[["raw_name", "canonical_firm", "proposed_by", "reviewed"]]


def seed_firm_map() -> pd.DataFrame:
    return pd.DataFrame([{"raw_name": r, "canonical_firm": c, "proposed_by": "seed", "reviewed": "0"}
                         for r, c in SEED_FIRM_MAP.items()])


def is_reviewed(firm_map: pd.DataFrame) -> bool:
    return bool((firm_map["reviewed"].astype(str).str.strip() == "1").any())


def load_lineage(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=["old_firm", "new_firm", "effective_date", "treat_as"])
    return pd.read_csv(path, dtype=str, keep_default_na=False)


class FirmResolver:
    """Raw firm strings -> canonical firm -> firm with lineage applied."""

    def __init__(self, firm_map: pd.DataFrame, lineage: pd.DataFrame | None = None,
                 extra_spellings=()):
        self.by_raw: dict[str, str] = {}
        self.by_norm: dict[str, str] = {}
        for raw, canonical in zip(firm_map["raw_name"], firm_map["canonical_firm"]):
            if raw and canonical:
                self.by_raw.setdefault(raw.strip().lower(), canonical)
                if norm(raw):
                    self.by_norm.setdefault(norm(raw), canonical)
        spellings = {s.strip() for s in list(firm_map["raw_name"]) + list(extra_spellings)
                     if isinstance(s, str) and s.strip() and norm(s)}
        # Deterministic order (longest first, then alphabetical) so reruns give identical output.
        self.spellings = sorted(spellings, key=lambda s: (-len(s), s))
        self.norm_spellings = sorted(((norm(s), s) for s in spellings),
                                     key=lambda kv: (-len(kv[0]), kv[0], -len(kv[1]), kv[1]))
        self.exact = {s.lower(): s for s in sorted(spellings)}
        self.lineage = {}
        if lineage is not None:
            for r in lineage.itertuples():
                if str(r.treat_as).strip().lower() == "same":
                    self.lineage[r.old_firm.strip()] = r.new_firm.strip()

    def canonical(self, raw) -> str | None:
        """Canonical firm for a raw name, or None if the name is not in the map."""
        if not isinstance(raw, str) or not raw.strip():
            return None
        c = self.by_raw.get(raw.strip().lower())
        return c if c is not None else self.by_norm.get(norm(raw))

    def firm(self, raw) -> str | None:
        """Canonical firm with lineage applied (treat_as = same merges old into new)."""
        c = self.canonical(raw)
        if c is None:
            return None
        seen = set()
        while c in self.lineage and c not in seen:
            seen.add(c)
            c = self.lineage[c]
        return c

    def match_title_firm(self, raw: str) -> tuple[str, bool]:
        """Firm text from a headline -> (firm name, is_known_firm).

        Uses the longest known spelling the text starts with, so trailing words
        such as "Post WWDC 2026" are ignored; otherwise trims at stop words.
        """
        raw = str(raw).strip().strip("'\"").rstrip(".")
        if raw.lower() in self.exact:
            return self.exact[raw.lower()], True
        n = norm(raw)
        for known_norm, spelling in self.norm_spellings:
            if n == known_norm or n.startswith(known_norm + " "):
                return spelling, True
        return FIRM_STOP.sub("", raw).strip(), False

    def firm_at_start(self, title: str) -> str | None:
        """Known firm a headline starts with ("Barclays still doesn't like Apple")."""
        lower = title.lower()
        for spelling in self.spellings:
            s = spelling.lower()
            if lower.startswith(s) and (len(lower) == len(s) or lower[len(s)] in " :'’"):
                return spelling
        return None

    def is_known(self, raw) -> bool:
        return self.canonical(raw) is not None


def propose_new_names(firm_map: pd.DataFrame, names: list[str], api_names: list[str],
                      llm=None) -> pd.DataFrame:
    """Rows for raw names not yet in firm_map (reviewed=0)."""
    resolver = FirmResolver(firm_map)
    new = sorted({n.strip() for n in names if isinstance(n, str) and n.strip()
                  and n.strip().lower() not in resolver.by_raw})
    if not new:
        return firm_map.iloc[0:0]

    rows, unresolved = [], []
    for name in new:
        c = resolver.by_norm.get(norm(name))
        if c:
            rows.append({"raw_name": name, "canonical_firm": c, "proposed_by": "rule", "reviewed": "0"})
        else:
            unresolved.append(name)

    llm_map = None
    if unresolved and llm is not None and llm.available:
        canonical = sorted(set(firm_map["canonical_firm"]))
        llm_map = llm.group_firms(canonical, unresolved)
    if llm_map:
        for name in unresolved:
            rows.append({"raw_name": name, "canonical_firm": llm_map.get(name, name),
                         "proposed_by": "llm", "reviewed": "0"})
    else:
        # Rule fallback: group by normalised name; the API's most common spelling names the group.
        counts = Counter(n for n in api_names if isinstance(n, str))
        groups: dict[str, list[str]] = {}
        for name in unresolved:
            groups.setdefault(norm(name), []).append(name)
        for members in groups.values():
            canonical = tidy_name(max(members, key=lambda m: (counts.get(m, 0), -len(m))))
            for name in members:
                rows.append({"raw_name": name, "canonical_firm": canonical,
                             "proposed_by": "rule", "reviewed": "0"})
    return pd.DataFrame(rows, columns=["raw_name", "canonical_firm", "proposed_by", "reviewed"])
