# ============================================================
# PORTFOLIOPILOT — SPRINT 1
# File: sprint1/fetch_sectors.py
#
# Fetches sector, industry, company name and market cap
# for all 100 tickers from yfinance.
#
# Saves to:
#   portfolio_data/daily/cleaned_outputs/sector_map.csv
#   portfolio_data/daily/cleaned_outputs/market_caps.csv
#
# HOW TO RUN:
#   cd C:\Users\rubso\OneDrive\Desktop\mscproject\PortfolioPilot
#   python sprint1/fetch_sectors.py
# ============================================================

import os
import pandas as pd
import yfinance as yf
import time
import warnings
warnings.filterwarnings("ignore")

# ============================================================
# PATHS
# ============================================================

ROOT  = os.path.join(
    r"C:\Users\rubso\OneDrive\Desktop\mscproject",
    "PortfolioPilot"
)
BASE  = os.path.join(ROOT, "portfolio_data")
CLEAN = os.path.join(BASE, "daily", "cleaned_outputs")

# ============================================================
# LOAD TICKERS FROM PREPROCESSED FILE
# ============================================================

daily_path = os.path.join(CLEAN, "daily_cleaned_preprocessed.csv")
df         = pd.read_csv(daily_path, usecols=["Ticker"])
tickers    = df["Ticker"].unique().tolist()

print(f"Fetching sector and market cap data for {len(tickers)} tickers")
print("This takes about 3 to 5 minutes...")
print()

# ============================================================
# FETCH FUNCTION
# ============================================================

sector_rows = []
mcap_rows   = []

for i, ticker in enumerate(sorted(tickers)):
    try:
        info = yf.Ticker(ticker).info

        sector   = info.get("sector",       "Unknown")
        industry = info.get("industry",     "Unknown")
        name     = info.get("longName",     ticker)
        mcap     = info.get("marketCap",    None)
        currency = info.get("currency",     "GBp")

        sector_rows.append({
            "Ticker":   ticker,
            "Name":     name,
            "Sector":   sector,
            "Industry": industry,
            "Currency": currency
        })

        mcap_rows.append({
            "Ticker":    ticker,
            "MarketCap": mcap,
            "Currency":  currency
        })

        print(f"  {i+1:>3}/{len(tickers)}  {ticker:<14} "
              f"{sector:<25} {name[:35]}")

        # Small delay to avoid rate limiting
        time.sleep(0.15)

    except Exception as e:
        print(f"  {i+1:>3}/{len(tickers)}  {ticker:<14} "
              f"ERROR: {str(e)[:50]}")
        sector_rows.append({
            "Ticker":   ticker,
            "Name":     ticker,
            "Sector":   "Unknown",
            "Industry": "Unknown",
            "Currency": "GBp"
        })
        mcap_rows.append({
            "Ticker":    ticker,
            "MarketCap": None,
            "Currency":  "GBp"
        })

# ============================================================
# SAVE
# ============================================================

sector_df = pd.DataFrame(sector_rows).set_index("Ticker")
mcap_df   = pd.DataFrame(mcap_rows).set_index("Ticker")

sector_path = os.path.join(CLEAN, "sector_map.csv")
mcap_path   = os.path.join(CLEAN, "market_caps.csv")

sector_df.to_csv(sector_path)
mcap_df.to_csv(mcap_path)

print()
print("=" * 55)
print("SECTOR FETCH COMPLETE")
print("=" * 55)
print(f"Tickers processed: {len(sector_rows)}")
print(f"Sector map saved:  {sector_path}")
print(f"Market caps saved: {mcap_path}")
print()

# Sector summary
sector_counts = sector_df["Sector"].value_counts()
print("Sector breakdown:")
for sector, count in sector_counts.items():
    print(f"  {sector:<30} {count} stocks")

print()
print("Next step: re-run sprint1/eda.py to generate charts 6 and 7")
