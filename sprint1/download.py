# ============================================================
# PORTFOLIOPILOT — SPRINT 1
# File: sprint1/download.py
#
# Step 1: Data Collection
# Downloads FTSE 100/250 stock data at three frequencies:
#   Daily:  100 stocks, 2021-01-01 to 2025-12-31
#   Hourly:  50 stocks, last 1 year (Yahoo Finance limit)
#   Minute:  10 stocks, last 7 days (Yahoo Finance limit)
#
# HOW TO RUN:
#   cd C:\Users\rubso\OneDrive\Desktop\mscproject\PortfolioPilot
#   python sprint1/download.py
#
# After running, check the failed tickers in the output.
# Send them and we will build the replacement map.
# Do not move to preprocess.py until all downloads are clean.
# ============================================================

import os
import sys
import pandas as pd
import yfinance as yf
import warnings
warnings.filterwarnings("ignore")

# ============================================================
# PATHS
# ============================================================

# Root of the whole project
ROOT = os.path.join(
    r"C:\Users\rubso\OneDrive\Desktop\mscproject",
    "PortfolioPilot"
)

BASE = os.path.join(ROOT, "portfolio_data")

FOLDERS = {
    "daily_raw":  os.path.join(BASE, "daily",  "raw"),
    "hourly_raw": os.path.join(BASE, "hourly", "raw"),
    "minute_raw": os.path.join(BASE, "minute", "raw"),
}

for path in FOLDERS.values():
    os.makedirs(path, exist_ok=True)

print("Folder structure ready:")
print(BASE)
print()

# ============================================================
# DATE RANGE
# Hardcoded for reproducibility.
# Validation period (Jan 2026 onwards) is kept separate
# and will only be used in Sprint 4.
# ============================================================

START_DATE = "2021-01-01"
END_DATE   = "2025-12-31"

# ============================================================
# TICKER LISTS
# 60 FTSE 100 + 40 FTSE 250 = 100 daily tickers
# Selected to give broad sector coverage so that:
#   - Sector breakdown charts are meaningful
#   - Portfolio models have genuine diversification
#   - Results are representative of the UK market
# ============================================================

FTSE100_TICKERS = [
    # Energy (6)
    "SHEL.L", "BP.L",   "SSE.L",  "SGE.L",  "TLW.L",  "ENQ.L",
    # Financials (10)
    "HSBA.L", "LLOY.L", "BARC.L", "NWG.L",  "STAN.L",
    "AV.L",   "LGEN.L", "PRU.L",  "ADM.L",  "III.L",
    # Healthcare (6)
    "AZN.L",  "GSK.L",  "HIK.L",  "NXT.L",  "OCDO.L", "EVR.L",
    # Consumer Staples (6)
    "ULVR.L", "BATS.L", "IMB.L",  "ABF.L",  "TSCO.L", "MKS.L",
    # Consumer Cyclical (6)
    "JD.L",   "AUTO.L", "WPP.L",  "IHG.L",  "WTB.L",  "FERG.L",
    # Industrials (8)
    "BAE.L",  "RR.L",   "IMI.L",  "WEIR.L",
    "SMT.L",  "CRH.L",  "DGE.L",  "EXPN.L",
    # Technology (4)
    "SAGE.L", "BEZ.L",  "SGSN.L", "CTEC.L",
    # Utilities (6)
    "NG.L",   "UU.L",   "SVT.L",  "CNA.L",  "DRX.L",  "INF.L",
    # Real Estate (4)
    "LAND.L", "BLND.L", "SGRO.L", "BBOX.L",
    # Basic Materials (4)
    "RIO.L",  "AAL.L",  "ANTO.L", "MNDI.L",
]

FTSE250_TICKERS = [
    # Financials (8)
    "ABDN.L", "JUP.L",  "MNG.L",  "ICAG.L",
    "OSB.L",  "HGT.L",  "APAX.L", "EGL.L",
    # Industrials (8)
    "BAB.L",  "CHG.L",  "RWI.L",  "VCT.L",
    "TRI.L",  "SPX.L",  "CLG.L",  "HARL.L",
    # Consumer Cyclical (6)
    "TED.L",  "SHOE.L", "CMB.L",  "GAW.L",  "PETS.L", "GVC.L",
    # Healthcare (4)
    "HCM.L",  "NBI.L",  "EKF.L",  "PAY.L",
    # Technology (4)
    "FNX.L",  "BOWL.L", "DARK.L", "SAFE.L",
    # Energy (4)
    "CHAR.L", "RKH.L",  "SOU.L",  "HIOG.L",
    # Real Estate (4)
    "SUPR.L", "CREI.L", "API.L",  "PCTN.L",
    # Consumer Defensive (2)
    "FCCN.L", "MCB.L",
]

# Combined lists
DAILY_TICKERS  = FTSE100_TICKERS + FTSE250_TICKERS
HOURLY_TICKERS = DAILY_TICKERS[:50]
MINUTE_TICKERS = DAILY_TICKERS[:10]

print(f"Daily tickers:  {len(DAILY_TICKERS)}")
print(f"Hourly tickers: {len(HOURLY_TICKERS)}")
print(f"Minute tickers: {len(MINUTE_TICKERS)}")
print()

# ============================================================
# DOWNLOAD FUNCTION
# ============================================================

def download_tickers(tickers, interval, raw_folder,
                     dataset_name, start=None, end=None):
    """
    Downloads price data for a list of tickers.
    Saves each ticker as an individual CSV in raw_folder.
    Returns a summary of successes and failures.
    """
    print(f"{'='*55}")
    print(f"Downloading: {dataset_name.upper()}")
    if start:
        print(f"Date range:  {start} to {end}")
    print(f"Interval:    {interval}")
    print(f"Tickers:     {len(tickers)}")
    print(f"{'='*55}")

    success = []
    failed  = []
    rows    = []

    for ticker in tickers:
        try:
            if interval == "1d":
                df = yf.download(
                    ticker,
                    start=start,
                    end=end,
                    interval=interval,
                    progress=False,
                    auto_adjust=False,
                    threads=False
                )
            elif interval == "60m":
                df = yf.download(
                    ticker,
                    period="1y",
                    interval=interval,
                    progress=False,
                    auto_adjust=False,
                    threads=False
                )
            else:
                # 1m — Yahoo Finance allows 7 days max
                df = yf.download(
                    ticker,
                    period="7d",
                    interval=interval,
                    progress=False,
                    auto_adjust=False,
                    threads=False
                )

            # Flatten MultiIndex columns if present
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)

            # Require at least 10 rows to count as success
            if df.empty or len(df) < 10:
                print(f"  FAILED   {ticker:<12} no data returned")
                failed.append(ticker)
                rows.append({
                    "Ticker": ticker,
                    "Status": "FAILED",
                    "Rows":   0,
                    "Reason": "No data returned"
                })
                continue

            # Add ticker column and save
            df.index.name = "Date"
            safe_name = ticker.replace(".", "_")
            filepath  = os.path.join(raw_folder, f"{safe_name}.csv")
            df.to_csv(filepath)

            print(f"  OK       {ticker:<12} {len(df):>5} rows")
            success.append(ticker)
            rows.append({
                "Ticker": ticker,
                "Status": "OK",
                "Rows":   len(df),
                "Reason": ""
            })

        except Exception as e:
            print(f"  FAILED   {ticker:<12} {str(e)[:60]}")
            failed.append(ticker)
            rows.append({
                "Ticker": ticker,
                "Status": "FAILED",
                "Rows":   0,
                "Reason": str(e)[:60]
            })

    # Save download report
    report_path = os.path.join(
        BASE, f"{dataset_name}_download_report.csv"
    )
    pd.DataFrame(rows).to_csv(report_path, index=False)

    print()
    print(f"Result: {len(success)} success, {len(failed)} failed")
    if failed:
        print(f"Failed: {failed}")
    print(f"Report saved: {report_path}")
    print()

    return {"success": success, "failed": failed}


# ============================================================
# RUN DOWNLOADS
# ============================================================

print("Starting downloads...")
print("This will take 15 to 25 minutes. Do not interrupt.")
print()

daily_results = download_tickers(
    tickers=DAILY_TICKERS,
    interval="1d",
    raw_folder=FOLDERS["daily_raw"],
    dataset_name="daily",
    start=START_DATE,
    end=END_DATE
)

hourly_results = download_tickers(
    tickers=HOURLY_TICKERS,
    interval="60m",
    raw_folder=FOLDERS["hourly_raw"],
    dataset_name="hourly"
)

minute_results = download_tickers(
    tickers=MINUTE_TICKERS,
    interval="1m",
    raw_folder=FOLDERS["minute_raw"],
    dataset_name="minute"
)

# ============================================================
# FINAL SUMMARY
# ============================================================

print()
print("=" * 55)
print("FINAL DOWNLOAD SUMMARY")
print("=" * 55)
print(f"Daily  — {len(daily_results['success'])}/100 success"
      f"  |  {len(daily_results['failed'])} failed")
print(f"Hourly — {len(hourly_results['success'])}/50  success"
      f"  |  {len(hourly_results['failed'])} failed")
print(f"Minute — {len(minute_results['success'])}/10  success"
      f"  |  {len(minute_results['failed'])} failed")

print()
print("TICKERS TO FIX:")
print(f"Daily:  {daily_results['failed']  or 'None'}")
print(f"Hourly: {hourly_results['failed'] or 'None'}")
print(f"Minute: {minute_results['failed'] or 'None'}")

print()
print("Next step:")
print("Send the failed tickers list above.")
print("We will build sprint1/fix_tickers.py to replace and redownload.")
print("Do not run preprocess.py until all downloads are confirmed clean.")
