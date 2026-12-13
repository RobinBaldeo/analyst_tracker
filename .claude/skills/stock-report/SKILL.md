---
name: stock-report
description: Build the analyst ranking report page for one or more stock tickers in this project - which research firms' 12-month price targets came closest to the price, each firm's last 3 scored calls and latest prediction, the Street's current targets, and the caveats - published as a Claude Data dashboard with a stock picker. Use when the user gives tickers (or company names) and asks for a report, overview, ranking or "the same report as before", or asks to add tickers to / refresh an existing report.
---

# Stock report

Turns tickers into the published report page (the same page as the GOOGL/MSFT/WM/V/AMZN/WFC/BA report).
Two parts: **prepare** the data with one command, then **publish** it with the claude-artifacts tools.
Everything runs from the project root with `.venv/Scripts/python.exe`.

## 1. Tickers

- Use FMP tickers: Visa is `V`, Alphabet `GOOGL`, Berkshire `BRK-B` (dot becomes dash; the script does this too).
- If the user gives company names, map them to tickers yourself; ask only if a name is genuinely ambiguous.
- One report holds any number of stocks; the page has a picker. Default: one report for all the tickers in the request.

## 2. Prepare the data

```
.venv/Scripts/python.exe -m ar.rank.prepare T1 T2 ... --name <short-folder-name>
```

It adds new tickers to `configs/top60_plus.txt`, re-runs cleaning on that whole universe only when a ticker is
new (new tickers cost a few FMP calls, two Yahoo downloads and a few cents of Haiku; cached ones cost nothing),
re-runs the ranking,
writes eight JSON files to `artifacts/ranking/overview/<name>/`, and prints a check table plus the file paths.
It can take a few minutes when it cleans; use a long timeout.

Calls come from FMP first; Yahoo Finance adds the calls FMP doesn't have (the check table's "of which yahoo"
column; those calls have no analyst name or article link). If Yahoo is down, the run carries on with FMP alone.

- `--refresh` re-downloads FMP and Yahoo data for these tickers first. Use it when the user asks for current or
  fresh data, or when the report's as-of date (printed) is clearly old.
- **WARNING: only N clean calls** - keep going, but tell the user the ranking for that stock rests on little data.
- **WARNING: ... wrong_company** - headlines may use a name the alias list lacks (e.g. "Google" for GOOGL).
  Look at the dropped titles:
  `.venv/Scripts/python.exe -c "import pandas as pd; d=pd.read_parquet('data/processed/calls_dropped.parquet'); print(d[(d.symbol=='T')&(d.drop_reason=='wrong_company')].news_title.head(20).to_string())"`
  If they really are about the company, add `T,<name in lowercase>` lines to `data/ref/company_aliases.csv`
  and rerun with `--reclean`. If they are about other companies, the drops are right.
- A ticker with no clean calls is skipped with a message; tell the user.

## 3. Publish

Read the claude-artifacts `guide` (`topic: "pages"`, and `intent: "other"`) once per session before the first publish.
The page is a **Data** dashboard. Its type slug in this account is `7dfcf06e-b15d-4b48-aeaf-1d6edfc6d7a0`
(if that fails, call `guide` with `intent: "other"` and use the type titled "Data").
Read the Data type's `artifact-type/reference/one-writer.md` only if you change `page.html`.

### New report

1. `create_from_type` with the Data slug and title `Analyst ranking reports - T1, T2, ...`.
2. `upload_asset` the eight files printed by prepare (names `summary.json`, `prices.json`, `ranking.json`,
   `calls.json`, `latest.json`, `track.json`, `revisions.json`, `context.json`). Keep each returned `url`.
3. Get the time: `date -u +%Y-%m-%dT%H:%M:%SZ`.
4. Read `.claude/skills/stock-report/page.html` (this folder) and send ONE `db_write` with these ops (all `set`):
   - `dash/meta`: `{"title": "<same title>", "lang": "en"}`
   - `datasets/<id>` for each row of the table below:
     `{"title", "description", "source": {"kind": "file", "url": "<url>", "name": "<id>.json", "format": "json"},
       "updated": {"at": "<time>", "by": "Claude (analyst_tracker ranking run)"}, "fixed": true}`
   - `files/index.html`: `{"text": <page.html, verbatim>}`

| id | title | description |
|---|---|---|
| summary | Headline figures per stock | One row per stock: company, last close, call counts, top-ranked firm, track-record totals and the Street's latest targets. |
| prices | Daily close per stock | FMP split-adjusted daily closes (Yahoo fills any day FMP is missing) up to the as-of date, from two months before each stock's first call. |
| ranking | Firm ranking per stock | One row per firm and stock: its last (up to) 3 scored calls, their averages and its latest prediction; ranked firms first. |
| calls | Calls, scored | Every cleaned price-target call on these stocks (from FMP, plus Yahoo Finance for calls FMP lacks) with its analyst, its 12-month score, whether its target was met, and why it was or wasn't used in the ranking. |
| latest | Latest target per firm | Each firm's most recent target per stock in the 365 days up to the as-of date, with upside to the last close. |
| track | Track record per firm | One row per firm and stock: every target it set (reiterations aside; updates within 30 days of its previous counted target are listed but not counted) and how many were met within 12 months, never met, or are still open. |
| revisions | Firms raising vs lowering targets | One row per stock and period (last 30, 90 and 180 days): how many firms with a target in the period raised, lowered or kept it against their previous target, or started coverage. |
| context | Hit rate by boldness and year, all stocks | Across all <N> stocks in the run: share of scored targets reached within 12 months, by distance from the price and by call year. |

(`<N>` = the `stocks` value in context.json.)

### Adding tickers to, or refreshing, an existing report

The user gives the report's link or says "update the report". Run prepare with ALL the report's tickers (old and
new) and the same `--name`. Then: `db_get` each `datasets/<id>` for its version, `upload_asset` the eight files (`set` `datasets/track` or `datasets/revisions` if the report
has no such dataset yet), and
one `db_write` of `update` ops with `ifVersion`, changing only `source.url` and `updated.at`
(and the title in `dash/meta` if the ticker list in it changed). Leave `files/index.html` alone: the person may
have edited its words. Delete nothing.

### Check

`db_whoami` gives the user id; read `data/users/<id>/check` (re-read if it says `checking`) and `data/users/<id>/runs`.
`passed` is done. `not_shown` means the tab is hidden: say the check hasn't run yet. `failed` or a `runs` entry:
fix what it names (the page code is in page.html; keep page.html and the stored page in step).

## 4. Tell the user

Give the link first, then a short table per stock from `summary.json` / `ranking.json`: last close, Street median
target and % vs close, firms ranked, top 3 firms (mark ones ranked on 1-2 calls, and ones whose latest prediction
is more than a year old), and the track record: targets met / never met / open, plus the firms with the best and
worst met rate among those with at least 3 decided targets. Then, briefly:
- any prepare warnings (thin data, wrong-company drops) and skipped tickers;
- the ranking rewards timid targets and lucky timing (the page's last section shows how much); it describes the
  past, it doesn't forecast who will be right;
- outputs are DRAFT while `data/ref/firm_map.csv` is unreviewed;
- the page is a snapshot as of the printed date, and everyone who can open it can read its attached data files.

## Notes

- Never print or log `FMP_API_KEY` or `ANTHROPIC_API_KEY` (they are in `.env`).
- The ranking rules live in `configs/ranking.yaml` (`n_calls`, `min_calls_to_rank`, `min_gap_days`, `window_days`)
  and `spec/SPEC_ranking_tool.md`; change them only if the user asks.
- Code: `src/ar/rank/` (`prepare.py`, `cli.py`, `select.py`, `score.py`, `rank.py`, `overview.py`); tests in
  `tests/test_rank.py`.
