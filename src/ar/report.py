"""§9 data-quality outputs: artifacts/data_quality_by_ticker.csv and data_quality_report.md."""
from __future__ import annotations

from datetime import datetime

import pandas as pd

from .config import ARTIFACTS_DIR
from .validate_calls import REASON_ORDER


def md_table(df: pd.DataFrame, index: bool = True) -> str:
    """DataFrame -> GitHub markdown table (no extra dependency)."""
    if index:
        df = df.reset_index()
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for row in df.itertuples(index=False):
        cells = []
        for v in row:
            if isinstance(v, float):
                cells.append("" if pd.isna(v) else f"{v:,.4g}" if abs(v) < 1 else f"{v:,.0f}")
            else:
                cells.append("" if v is None else str(v).replace("|", "/"))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _year(d) -> int | None:
    return d.year if d is not None and not pd.isna(d) else None


def by_ticker(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for sym, g in df.groupby("symbol", sort=False):
        kept = g[g["drop_reason"].isna()]
        rec = {
            "symbol": sym,
            "raw_rows": len(g),
            "kept_A": int((kept["tier"] == "A").sum()),
            "kept_B": int((kept["tier"] == "B").sum()),
            "kept_B_target": int(((kept["tier"] == "B") & (kept["is_reiteration"] == 0)).sum()),
            "kept_B_reiteration": int(((kept["tier"] == "B") & (kept["is_reiteration"] == 1)).sum()),
            "not_12m": int((g["drop_reason"] == "not_12m").sum()),
            "dropped": int((g["drop_reason"].notna() & (g["drop_reason"] != "not_12m")).sum()),
        }
        for r in REASON_ORDER:
            if r != "not_12m":
                rec[f"dropped_{r}"] = int((g["drop_reason"] == r).sum())
        rec["unique_firms_kept"] = kept["firm"].nunique()
        years = kept["call_date"].map(_year).value_counts().sort_index()
        rec["kept_calls_per_year"] = "; ".join(f"{int(y)}:{n}" for y, n in years.items())
        rows.append(rec)
    return pd.DataFrame(rows)


def write_reports(df: pd.DataFrame, cfg: dict, fmp, llm, failures: dict, firm_map: pd.DataFrame,
                  new_firm_names: pd.DataFrame, draft: bool) -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    tick = by_ticker(df)
    tick.to_csv(ARTIFACTS_DIR / "data_quality_by_ticker.csv", index=False)

    kept = df[df["drop_reason"].isna()].copy()
    kept["year"] = kept["call_date"].map(_year)
    df = df.copy()
    df["year"] = df["call_date"].map(_year)

    out = ["# Data quality report — analyst price-target cleaning", ""]
    out.append(f"Generated {datetime.now():%Y-%m-%d %H:%M} from `python -m ar.build_clean`. "
               f"Spec: `spec/SPEC_data_cleaning.md`.")
    out.append("")
    if draft:
        out += ["> **DRAFT** — `data/ref/firm_map.csv` has not been reviewed yet (no row has `reviewed=1`). "
                "Firm groupings may change after review.", ""]
    if llm.pending or llm.unavailable_reason:
        out += [f"> **LLM step incomplete** — {llm.pending} headline(s) needed Claude Haiku but did not get it"
                + (f" ({llm.unavailable_reason})" if llm.unavailable_reason else "")
                + ". Those rows were classified from regex only: unreadable headlines count as `api_only`, "
                  "and weak long-term/scenario keywords were left as `official_12m`.", ""]
    if failures:
        out += ["> **Tickers not loaded:** " + "; ".join(f"{k}: {v}" for k, v in failures.items()), ""]

    b = kept["tier"] == "B"
    totals = {"raw rows": len(df),
              "kept tier A": int((kept["tier"] == "A").sum()),
              "kept tier B": int(b.sum()),
              "  tier B — normal targets": int((b & (kept["is_reiteration"] == 0)).sum()),
              "  tier B — is_reiteration (single-firm commentary)": int((b & (kept["is_reiteration"] == 1)).sum()),
              "not_12m (long-term / scenario)": int((df["drop_reason"] == "not_12m").sum()),
              "dropped": int((df["drop_reason"].notna() & (df["drop_reason"] != "not_12m")).sum()),
              "  of which roundup (first reason)": int((df["drop_reason"] == "roundup").sum()),
              "roundup headlines (any reason)": int((df["t_type"] == "roundup").sum())}
    out += ["## Summary", "", md_table(pd.Series(totals, name="rows").to_frame()), ""]

    out += ["## By ticker", "", md_table(tick[["symbol", "raw_rows", "kept_A", "kept_B", "kept_B_target",
                                               "kept_B_reiteration", "not_12m", "dropped",
                                               "dropped_roundup", "unique_firms_kept"]], index=False), ""]

    out += ["## Headline type (t_type)", "",
            md_table(pd.crosstab(df["t_type"].fillna("(missing)"), df["symbol"], margins=True,
                                 margins_name="total")), "",
            "Roundups are dropped as `roundup` unless an earlier rule fired first "
            "(often `wrong_company`, because a roundup names several companies). "
            "Single-firm commentary is kept as tier B with `is_reiteration = 1` only when the "
            "headline's firm is FMP's firm and the price check passes.", ""]

    reasons = df["drop_reason"].value_counts().reindex(REASON_ORDER).dropna().astype(int)
    out += ["## Drop reasons (first rule that fired)", "",
            md_table(reasons.rename("rows").to_frame().rename_axis("drop_reason")), ""]
    every = df["all_reasons"].str.split(";").explode().replace("", pd.NA).dropna().value_counts()
    out += ["Every rule that fired (a row can count more than once):", "",
            md_table(every.rename("rows").to_frame().rename_axis("rule")), ""]

    status = pd.crosstab(df["symbol"], df["title_status"])
    out += ["## Headline status", "", md_table(status), ""]

    has_both = df[df["firm_title"].notna() & df["firm_api"].notna()]
    mism = has_both["firm_title"] != has_both["firm_api"]
    out += ["## Firm-label mismatch rate", "",
            f"Rows where the headline names a firm: {len(has_both)}. "
            f"FMP's `analystCompany` names a different firm in {int(mism.sum())} of them "
            f"({(mism.mean() if len(has_both) else 0):.1%}).", ""]
    if len(has_both):
        by_pub = has_both.assign(mismatch=mism).groupby("source")["mismatch"].agg(["count", "sum", "mean"])
        by_pub.columns = ["rows with headline firm", "mismatches", "mismatch rate"]
        out += [md_table(by_pub.sort_values("rows with headline firm", ascending=False)), ""]

    out += ["## Coverage by year (kept calls / raw rows)", ""]
    cov_k = kept.pivot_table(index="year", columns="symbol", values="call_id", aggfunc="count", fill_value=0)
    cov_r = df.pivot_table(index="year", columns="symbol", values="call_id", aggfunc="count", fill_value=0)
    cov = cov_r.copy().astype(object)
    for c in cov_r.columns:
        for y in cov_r.index:
            k = int(cov_k.at[y, c]) if (y in cov_k.index and c in cov_k.columns) else 0
            cov.at[y, c] = f"{k} / {int(cov_r.at[y, c])}"
    cov.index = cov.index.astype(int)
    out += [md_table(cov), ""]

    out += ["## Calls per firm per year (kept)", ""]
    per_firm = kept.pivot_table(index="firm", columns="year", values="call_id", aggfunc="count", fill_value=0)
    if len(per_firm):
        per_firm.columns = [int(c) for c in per_firm.columns]
        per_firm["total"] = per_firm.sum(axis=1)
        out += [md_table(per_firm.sort_values("total", ascending=False)), ""]

    out += ["## Headline parsing", ""]
    parsed = df["parsed_by"].value_counts()
    patterns = df["regex_pattern"].fillna("(none)").value_counts()
    out += [md_table(parsed.rename("rows").to_frame().rename_axis("parsed_by")), "",
            md_table(patterns.rename("rows").to_frame().rename_axis("regex_pattern")), "",
            f"Headlines with a weak long-term/scenario keyword: {int(df['type_flag'].notna().sum())} "
            f"(confirmed by Haiku only when the LLM step runs).", ""]

    out += ["## LLM (Claude Haiku) and API usage", "",
            f"- Model: `{llm.model}`",
            f"- LLM calls this run: {llm.calls} (cache hits: {llm.cache_hits}; cached results on disk: {len(llm.cache)})",
            f"- Tokens this run: {llm.input_tokens:,} in / {llm.output_tokens:,} out; "
            f"cost this run: ${llm.cost_usd:.4f}",
            f"- All cached LLM results ({llm.cached_usage['records']} records, "
            f"{llm.cached_usage['with_usage']} with recorded usage): "
            f"{llm.cached_usage['input_tokens']:,} in / {llm.cached_usage['output_tokens']:,} out tokens, "
            f"${llm.cached_cost_usd:.4f}"
            + ("" if llm.cached_usage["with_usage"] == llm.cached_usage["records"]
               else " (records written before usage was logged are not counted)"),
            f"- Headlines still waiting for the LLM: {llm.pending}"
            + (f" — {llm.unavailable_reason}" if llm.unavailable_reason else ""),
            f"- FMP API calls this run: {fmp.api_calls}", ""]

    out += ["## Firm map", "",
            f"- `data/ref/firm_map.csv`: {len(firm_map)} raw names -> {firm_map['canonical_firm'].nunique()} firms; "
            f"{int((firm_map['reviewed'].astype(str) != '1').sum())} not yet reviewed.",
            f"- New names added this run: {len(new_firm_names)}", ""]
    if len(new_firm_names):
        out += [md_table(new_firm_names[["raw_name", "canonical_firm", "proposed_by"]], index=False), ""]

    (ARTIFACTS_DIR / "data_quality_report.md").write_text("\n".join(out), encoding="utf-8")
