"""FMP downloads, cached as raw JSON under data/raw/fmp/<dataset>/<SYMBOL>.json.

Raw files are written once and never modified; a rerun reads them and makes
no API calls unless refresh=True. The API key goes in the `apikey` header,
never in a URL, so it cannot end up in a logged or printed URL.
"""
from __future__ import annotations

import json
import os
import time

import requests

from .config import RAW_DIR

BASE = "https://financialmodelingprep.com/stable"


class FMPClient:
    def __init__(self, refresh: bool = False):
        self.refresh = refresh
        self.api_calls = 0
        self._key = None

    def _get(self, endpoint: str, params: dict):
        if self._key is None:
            self._key = os.environ.get("FMP_API_KEY")
            if not self._key:
                raise SystemExit("FMP_API_KEY is not set (add it to .env)")
        self.api_calls += 1
        r = requests.get(f"{BASE}/{endpoint}", params=params,
                         headers={"apikey": self._key}, timeout=60)
        if r.status_code != 200:
            # The body explains plan restrictions ("Restricted Endpoint", "Premium Query Parameter").
            raise RuntimeError(f"FMP {endpoint} {params.get('symbol')}: HTTP {r.status_code}: {r.text[:200]}")
        time.sleep(0.25)  # stay well under the rate limit
        return r.json()

    def _cached(self, dataset: str, symbol: str, fetch):
        path = RAW_DIR / dataset / f"{symbol}.json"
        if path.exists() and not self.refresh:
            return json.loads(path.read_text(encoding="utf-8"))
        data = fetch()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=1), encoding="utf-8")
        return data

    def price_target_news(self, symbol: str) -> list[dict]:
        def fetch():
            rows, page = [], 0
            while True:
                batch = self._get("price-target-news", {"symbol": symbol, "page": page, "limit": 100})
                if not batch:
                    return rows
                rows.extend(batch)
                page += 1
        return self._cached("price_target_news", symbol, fetch)

    def profile(self, symbol: str) -> dict:
        data = self._cached("profile", symbol, lambda: self._get("profile", {"symbol": symbol}))
        return data[0] if data else {}

    def eod_prices(self, symbol: str, start: str) -> list[dict]:
        """Daily OHLC; FMP's close in this series is split-adjusted."""
        return self._cached("historical_price_eod_full", symbol,
                            lambda: self._get("historical-price-eod/full", {"symbol": symbol, "from": start}))

    def splits(self, symbol: str) -> list[dict]:
        return self._cached("splits", symbol, lambda: self._get("splits", {"symbol": symbol}))
