"""Pull ALL price-target records for one ticker from FMP and summarize by firm.

Usage:
    pip install requests pandas
    export FMP_API_KEY=your_key        (Windows: set FMP_API_KEY=your_key)
    python fmp_all_targets.py AAPL
"""
import os
import sys
import time

import pandas as pd
import requests

symbol = sys.argv[1] if len(sys.argv) > 1 else "ANT"
key = os.environ["FMP_API_KEY"]
url = "https://financialmodelingprep.com/stable/price-target-news"

rows, page = [], 0
while True:
    r = requests.get(url, params={"symbol": symbol, "page": page, "limit": 100},
                     headers={"apikey": key}, timeout=30)
    r.raise_for_status()
    batch = r.json()
    if not batch:
        break
    rows.extend(batch)
    print(f"page {page}: {len(batch)} records (total {len(rows)})")
    page += 1
    time.sleep(0.25)  # stay well under the rate limit

df = pd.DataFrame(rows)
df["publishedDate"] = pd.to_datetime(df["publishedDate"])
df.to_csv(f"{symbol}_price_targets.csv", index=False)

print(f"\n{symbol}: {len(df)} records, {df['analystCompany'].nunique()} firms")
print(f"Date range: {df['publishedDate'].min().date()} -> {df['publishedDate'].max().date()}")
print("\nCalls per firm:")
print(df["analystCompany"].value_counts().to_string())
print(f"\nSaved to {symbol}_price_targets.csv")