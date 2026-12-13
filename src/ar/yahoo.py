"""Yahoo Finance downloads (via yfinance), cached as raw JSON under data/raw/yahoo/<dataset>/<SYMBOL>.json.

Yahoo is the secondary source: it only fills what FMP is missing. Like the FMP cache, a raw
file is written once and reread on later runs; refresh=True downloads it again.

yfinance is not an official API and can break or be rate-limited, so every failure is raised
as YahooError and callers carry on with FMP data alone.
"""
from __future__ import annotations

import json
import time

import pandas as pd

from .config import YAHOO_RAW_DIR


class YahooError(RuntimeError):
    pass


class YahooClient:
    def __init__(self, refresh: bool = False):
        self.refresh = refresh
        self.downloads = 0

    def _cached(self, dataset: str, symbol: str, fetch):
        path = YAHOO_RAW_DIR / dataset / f"{symbol}.json"
        if path.exists() and not self.refresh:
            return json.loads(path.read_text(encoding="utf-8"))
        try:
            import yfinance as yf
            data = fetch(yf.Ticker(symbol))
        except Exception as e:                      # network, parsing, rate limit: Yahoo is optional
            raise YahooError(f"Yahoo {dataset} {symbol}: {type(e).__name__}: {e}") from e
        self.downloads += 1
        time.sleep(0.5)                              # be gentle with an unofficial endpoint
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=1), encoding="utf-8")
        return data

    def upgrades_downgrades(self, symbol: str) -> list[dict]:
        """Every rating / price-target action Yahoo lists for the stock.

        grade_ts is the UTC time Yahoo recorded the action (often hours after the note came out).
        Targets are as published, NOT split-adjusted. A target of 0 means none was given.
        """
        def fetch(t):
            df = t.upgrades_downgrades
            if df is None or len(df) == 0:
                return []
            df = df.reset_index()
            ts = pd.to_datetime(df["GradeDate"])
            ts = ts.dt.tz_localize("UTC") if ts.dt.tz is None else ts.dt.tz_convert("UTC")
            out = []
            for r, t_utc in zip(df.to_dict("records"), ts):
                out.append({
                    "grade_ts": t_utc.isoformat(),
                    "firm": r.get("Firm"),
                    "to_grade": r.get("ToGrade") or None,
                    "from_grade": r.get("FromGrade") or None,
                    "action": r.get("Action") or None,
                    "pt_action": r.get("priceTargetAction") or None,
                    "target": float(r.get("currentPriceTarget") or 0),
                    "prior_target": float(r.get("priorPriceTarget") or 0),
                })
            return out
        return self._cached("upgrades_downgrades", symbol, fetch)

    def eod_prices(self, symbol: str, start: str) -> list[dict]:
        """Daily closes, split-adjusted but not dividend-adjusted (the same basis as FMP's close)."""
        def fetch(t):
            h = t.history(start=start, auto_adjust=False, actions=False)
            if h is None or len(h) == 0:
                return []
            dates = h.index.tz_localize(None) if h.index.tz is not None else h.index
            return [{"date": d.strftime("%Y-%m-%d"), "close": float(c)}
                    for d, c in zip(dates, h["Close"]) if pd.notna(c)]
        return self._cached("historical_price_eod", symbol, fetch)
