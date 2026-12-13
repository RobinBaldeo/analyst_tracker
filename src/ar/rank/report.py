"""SPEC_ranking_tool §6 - per-stock CSV, markdown and chart, plus all_rankings.csv."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from ..config import ARTIFACTS_DIR

OUT_DIR = ARTIFACTS_DIR / "ranking"
COLORS = ["#E45756", "#F58518", "#54A24B", "#4C78A8", "#B279A2"]


def stamp(t: pd.DataFrame, as_of, run_date) -> pd.DataFrame:
    return t.assign(as_of=pd.Timestamp(as_of).date().isoformat(), run_date=run_date.isoformat())


def to_csv(t: pd.DataFrame, path: Path) -> None:
    t = t.copy()
    for c in t.columns:
        if pd.api.types.is_datetime64_any_dtype(t[c]):
            t[c] = t[c].dt.strftime("%Y-%m-%d")
        elif pd.api.types.is_float_dtype(t[c]):
            t[c] = t[c].round(4)
    t.to_csv(path, index=False, lineterminator="\n")


def _call_cell(row, k: int) -> str:
    d = row.get(f"call{k}_date")
    if d is None or pd.isna(d):
        return ""
    cell = (f"{d:%b %y}: ${row[f'call{k}_target']:,.0f} → {row[f'call{k}_closest_gap_pct']:.1f}% "
            f"({row[f'call{k}_closest_date']:%b %y})")
    return cell + (" ✅" if row[f"call{k}_hit"] == 1 else "")


def _latest_cell(row) -> str:
    d = row.get("latest_date")
    if d is None or pd.isna(d):
        return ""
    cell = f"{d:%d %b %y}: ${row['latest_target']:,.0f}"
    if pd.notna(row.get("latest_vs_close_pct")):
        cell += f" ({row['latest_vs_close_pct']:+.0f}% vs close)"
    return cell


def markdown(sym: str, t: pd.DataFrame, n: int, cfg: dict, as_of, run_date, draft: bool) -> str:
    ranked = t[t["ranked"] == 1]
    min_rank = int(cfg.get("min_calls_to_rank", n))
    lines = [f"# {sym} - analyst ranking by closeness", "",
             f"As of {pd.Timestamp(as_of):%Y-%m-%d} (only calls whose 12-month window ended by then) · "
             f"run {run_date.isoformat()}", "",
             f"Each firm's last {n} matured calls on {sym} (firms with fewer are ranked on the "
             f"{min_rank if min_rank < n else n}+ they have), at least {cfg['min_gap_days']} days apart. "
             "A call cell reads: call month: target → closest gap (month of the closest point), "
             "✅ = the price reached the target within 12 months. Ranked by average closeness (lower is better); "
             "ties go to more hits, then the bolder firm. Targets and prices are split-adjusted. "
             "Latest = the firm's most recent target as of the as-of date (scored or not), vs the last close.", ""]
    if draft:
        lines += ["**DRAFT:** firm names come from `data/ref/firm_map.csv`, which has not been reviewed.", ""]
    if len(ranked):
        hdr = ["Rank", "Firm"] + [f"Call {k}" for k in range(1, n + 1)] + \
              ["Latest prediction", "Avg closeness", "Hits", "Bold", "12m gap"]
        lines += ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
        for _, r in ranked.iterrows():
            cells = [str(r["rank"]), r["firm"]] + [_call_cell(r, k) for k in range(1, n + 1)] + \
                    [_latest_cell(r), f"{r['avg_closest_gap_pct']:.1f}%", f"{r['hits']} of {r['n_calls_used']}",
                     f"{r['avg_boldness_pct']:+.0f}%", f"{r['avg_gap_12m_pct']:+.0f}%"]
            lines.append("| " + " | ".join(c.replace("|", "/") for c in cells) + " |")
        lines += ["", "Bold = average of target / price at call − 1. 12m gap = average of price on day 252 / "
                  "target − 1 (negative = targets were too high)."]
    else:
        lines.append(f"_No firm has a matured call on {sym} yet._")
    un = t[t["ranked"] == 0]
    if len(un):
        lines += ["", "## Not ranked (no scorable call yet)", "", "| Firm | Matured calls | Latest prediction |",
                  "|---|---|---|"]
        lines += [f"| {r['firm']} | {r['n_matured_calls']} | {_latest_cell(r)} |" for _, r in un.iterrows()]
    lines += ["", f"![chart](charts/{sym}_ranking.png)", ""]
    return "\n".join(lines)


def chart(sym: str, t: pd.DataFrame, calls: pd.DataFrame, prices: pd.DataFrame, n: int, top: int,
          as_of, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    firms = list(t[t["ranked"] == 1].head(top)["firm"])
    used = calls[calls["firm"].isin(firms) & (calls["reason"] == "used")]
    start = (used["call_date"].min() if len(used) else pd.Timestamp(as_of) - pd.DateOffset(years=2)) \
        - pd.DateOffset(months=2)
    p = prices[(prices["date"] >= start) & (prices["date"] <= pd.Timestamp(as_of))]
    close_on = p.set_index("date")["close"]

    fig, ax = plt.subplots(figsize=(11, 5.5))
    ax.plot(p["date"], p["close"], color="#333333", lw=1.1, label="price (split-adjusted close)")
    for firm, color in zip(firms, COLORS):
        c = used[used["firm"] == firm]
        ax.scatter(c["call_date"], c["adj_target"], s=28, color=color, zorder=4,
                   label=f"#{int(t.loc[t['firm'] == firm, 'rank'].iloc[0])} {firm}")
        ax.hlines(c["adj_target"], c["call_date"], c["window_end_date"], colors=color, lw=1.4, alpha=0.7)
        ax.scatter(c["closest_date"], close_on.reindex(c["closest_date"]).to_numpy(), marker="x", s=40,
                   color=color, zorder=5)
    ax.set_title(f"{sym}: top-{len(firms)} firms' last {n} targets (dot = call, line = 12-month window, "
                 f"x = closest point)", fontsize=10)
    ax.set_ylabel("USD")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, loc="upper left", frameon=False)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120, metadata={"Software": None})
    plt.close(fig)


def write_symbol(sym, t, calls, prices, n, cfg, as_of, run_date, draft, out_dir: Path = OUT_DIR) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    to_csv(stamp(t, as_of, run_date), out_dir / f"{sym}_ranking.csv")
    (out_dir / f"{sym}_ranking.md").write_text(markdown(sym, t, n, cfg, as_of, run_date, draft),
                                               encoding="utf-8", newline="\n")
    chart(sym, t, calls, prices, n, int(cfg.get("chart_top_firms", 5)), as_of,
          out_dir / "charts" / f"{sym}_ranking.png")
