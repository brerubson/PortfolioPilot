# ============================================================
# PORTFOLIOPILOT — SPRINT 1
# File: sprint1/fix_tickers.py
#
# Step 2: Fix Failed Tickers and Redownload
#
# Daily failures (14):
#   EVR.L   — Evraz, suspended from LSE March 2022 (Russia sanctions)
#   BAE.L   — Wrong symbol, correct is BA.L (BAE Systems)
#   SGSN.L  — Old Sage Group symbol, now SGE.L (already in list)
#   ICAG.L  — Old IAG symbol, correct is IAG.L
#   GVC.L   — GVC Holdings renamed to Entain, now ENT.L
#   TED.L   — Ted Baker delisted 2024 after administration
#   CMB.L   — No data available
#   NBI.L   — No data available
#   DARK.L  — No data available
#   HIOG.L  — No data available
#   FCCN.L  — No data available
#   RWI.L   — No data available
#   CLG.L   — No data available
#   HARL.L  — No data available
#
# Hourly failures (3):
#   EVR.L, BAE.L, SGSN.L (same as daily)
#
# HOW TO RUN:
#   cd C:\Users\rubso\OneDrive\Desktop\mscproject\PortfolioPilot
#   python sprint1/fix_tickers.py
# ============================================================

import os
import pandas as pd
import yfinance as yf
import warnings
warnings.filterwarnings("ignore")

# ============================================================
# PATHS
# ============================================================

ROOT = os.path.join(
    r"C:\Users\rubso\OneDrive\Desktop\mscproject",
    "PortfolioPilot"
)
BASE = os.path.join(ROOT, "portfolio_data")

DAILY_RAW  = os.path.join(BASE, "daily",  "raw")
HOURLY_RAW = os.path.join(BASE, "hourly", "raw")

START_DATE = "2021-01-01"
END_DATE   = "2025-12-31"

# ============================================================
# REPLACEMENT MAP
# old ticker -> new ticker, company name, reason
# ============================================================

DAILY_REPLACEMENTS = {
    # Confirmed working Yahoo Finance symbols
    "EVR.L":   ("CRDA.L",  "Croda International",         "Evraz suspended LSE March 2022 Russia sanctions"),
    "BAE.L":   ("BA.L",    "BAE Systems",                 "Correct Yahoo Finance symbol is BA.L not BAE.L"),
    "SGSN.L":  ("HLMA.L",  "Halma",                       "SGE.L already in list, using Halma as replacement"),
    "ICAG.L":  ("IAG.L",   "International Airlines Group","Correct Yahoo Finance symbol is IAG.L not ICAG.L"),
    "GVC.L":   ("ENT.L",   "Entain",                      "GVC Holdings renamed to Entain plc"),
    "TED.L":   ("DPLM.L",  "Diploma",                     "Ted Baker delisted 2024 after administration"),
    "CMB.L":   ("CMCX.L",  "CMC Markets",                 "CMB.L no data available on Yahoo Finance"),
    "NBI.L":   ("NBPE.L",  "NB Private Equity Partners",  "NBI.L no data available on Yahoo Finance"),
    "DARK.L":  ("DUKE.L",  "Duke Royalty",                "DARK.L no data available on Yahoo Finance"),
    "HIOG.L":  ("HBR.L",   "Harbour Energy",              "HIOG.L no data available on Yahoo Finance"),
    "FCCN.L":  ("FCIT.L",  "F&C Investment Trust",        "FCCN.L no data available on Yahoo Finance"),
    "RWI.L":   ("RWA.L",   "Robert Walters",              "RWI.L no data available on Yahoo Finance"),
    "CLG.L":   ("CCC.L",   "Computacenter",               "CLG.L no data available on Yahoo Finance"),
    "HARL.L":  ("ITRK.L",  "Intertek Group",              "HARL.L no data available, HL.L delisted March 2025"),
}

# Hourly uses same 3 replacements
HOURLY_REPLACEMENTS = {
    "EVR.L":   DAILY_REPLACEMENTS["EVR.L"],
    "BAE.L":   DAILY_REPLACEMENTS["BAE.L"],
    "SGSN.L":  DAILY_REPLACEMENTS["SGSN.L"],
}

# ============================================================
# REDOWNLOAD FUNCTION
# ============================================================

def redownload(replacements, interval, raw_folder,
               dataset_name, start=None, end=None):
    print(f"{'='*55}")
    print(f"Redownloading: {dataset_name.upper()}")
    print(f"Replacements:  {len(replacements)}")
    print(f"{'='*55}")

    success = []
    failed  = []
    log     = []

    for old_ticker, (new_ticker, company, reason) in replacements.items():
        print(f"\n  {old_ticker} -> {new_ticker} ({company})")
        print(f"  Reason: {reason}")

        try:
            if interval == "1d":
                df = yf.download(
                    new_ticker,
                    start=start,
                    end=end,
                    interval=interval,
                    progress=False,
                    auto_adjust=False,
                    threads=False
                )
            elif interval == "60m":
                df = yf.download(
                    new_ticker,
                    period="1y",
                    interval=interval,
                    progress=False,
                    auto_adjust=False,
                    threads=False
                )

            # Flatten MultiIndex if present
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)

            if df.empty or len(df) < 10:
                print(f"  STILL FAILED — {new_ticker} returned no data")
                failed.append((old_ticker, new_ticker))
                log.append({
                    "Old_Ticker":  old_ticker,
                    "New_Ticker":  new_ticker,
                    "Company":     company,
                    "Reason":      reason,
                    "Status":      "FAILED",
                    "Rows":        0
                })
                continue

            # Save with new ticker name
            df.index.name = "Date"
            safe_name = new_ticker.replace(".", "_")
            filepath  = os.path.join(raw_folder, f"{safe_name}.csv")
            df.to_csv(filepath)

            # Also delete the old failed file if it exists
            old_safe  = old_ticker.replace(".", "_")
            old_path  = os.path.join(raw_folder, f"{old_safe}.csv")
            if os.path.exists(old_path):
                os.remove(old_path)

            print(f"  OK — {new_ticker} saved with {len(df)} rows")
            success.append((old_ticker, new_ticker))
            log.append({
                "Old_Ticker":  old_ticker,
                "New_Ticker":  new_ticker,
                "Company":     company,
                "Reason":      reason,
                "Status":      "OK",
                "Rows":        len(df)
            })

        except Exception as e:
            print(f"  ERROR — {new_ticker}: {str(e)[:60]}")
            failed.append((old_ticker, new_ticker))
            log.append({
                "Old_Ticker":  old_ticker,
                "New_Ticker":  new_ticker,
                "Company":     company,
                "Reason":      reason,
                "Status":      f"ERROR: {str(e)[:50]}",
                "Rows":        0
            })

    # Save replacement log
    log_path = os.path.join(BASE, f"{dataset_name}_replacement_log.csv")
    pd.DataFrame(log).to_csv(log_path, index=False)

    print()
    print(f"Result: {len(success)} fixed, {len(failed)} still failing")
    if failed:
        print(f"Still failing: {failed}")
    print(f"Log saved: {log_path}")
    print()

    return {"success": success, "failed": failed}


# ============================================================
# PRINT REPLACEMENT PLAN FIRST
# ============================================================

print("=" * 55)
print("REPLACEMENT PLAN")
print("=" * 55)
print()
print("DAILY (14 replacements):")
for old, (new, company, reason) in DAILY_REPLACEMENTS.items():
    print(f"  {old:<12} -> {new:<12} {company}")

print()
print("HOURLY (3 replacements):")
for old, (new, company, reason) in HOURLY_REPLACEMENTS.items():
    print(f"  {old:<12} -> {new:<12} {company}")

print()
print("Starting redownloads...")
print()

# ============================================================
# RUN REDOWNLOADS
# ============================================================

daily_fix  = redownload(
    DAILY_REPLACEMENTS,
    interval="1d",
    raw_folder=DAILY_RAW,
    dataset_name="daily",
    start=START_DATE,
    end=END_DATE
)

hourly_fix = redownload(
    HOURLY_REPLACEMENTS,
    interval="60m",
    raw_folder=HOURLY_RAW,
    dataset_name="hourly"
)

# ============================================================
# FINAL SUMMARY
# ============================================================

print("=" * 55)
print("FIX SUMMARY")
print("=" * 55)
print(f"Daily  — {len(daily_fix['success'])} fixed, "
      f"{len(daily_fix['failed'])} still failing")
print(f"Hourly — {len(hourly_fix['success'])} fixed, "
      f"{len(hourly_fix['failed'])} still failing")

if daily_fix["failed"] or hourly_fix["failed"]:
    print()
    print("Some tickers still failing.")
    print("Send the output and we will find alternative replacements.")
else:
    print()
    print("All tickers fixed successfully.")
    print()
    print("Next step: run sprint1/preprocess.py")
    print("Do not proceed until this summary shows 0 still failing.")
