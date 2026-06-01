# ============================================================
# PORTFOLIOPILOT — SPRINT 1
# File: sprint1/preprocess.py
#
# Step 3: Data Preprocessing and Feature Engineering
#
# What this file does:
#   1. Loads all raw CSV files for daily, hourly and minute
#   2. Cleans each dataset (duplicates, types, sorting)
#   3. Computes return representations:
#        - Simple returns
#        - Log returns (used for all portfolio models)
#        - Z-scored log returns (used for ML features)
#   4. Engineers features: MA5, MA10, EMA10
#   5. Saves combined cleaned CSVs to cleaned_outputs folder
#   6. Saves summary statistics and missing value reports
#   7. Saves normalisation comparison stats for the dashboard
#
# HOW TO RUN:
#   cd C:\Users\rubso\OneDrive\Desktop\mscproject\PortfolioPilot
#   python sprint1/preprocess.py
#
# Outputs saved to:
#   portfolio_data/daily/cleaned_outputs/
#   portfolio_data/hourly/cleaned_outputs/
#   portfolio_data/minute/cleaned_outputs/
# ============================================================

import os
import sys
import numpy as np
import pandas as pd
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

PATHS = {
    "daily": {
        "raw":     os.path.join(BASE, "daily",  "raw"),
        "clean":   os.path.join(BASE, "daily",  "cleaned_outputs"),
    },
    "hourly": {
        "raw":     os.path.join(BASE, "hourly", "raw"),
        "clean":   os.path.join(BASE, "hourly", "cleaned_outputs"),
    },
    "minute": {
        "raw":     os.path.join(BASE, "minute", "raw"),
        "clean":   os.path.join(BASE, "minute", "cleaned_outputs"),
    },
}

for freq in PATHS.values():
    os.makedirs(freq["clean"], exist_ok=True)

print("Output folders ready.")
print()

# ============================================================
# MISSING DATA THRESHOLD
# Tickers with more than this % of missing Close values
# are excluded from the combined dataset
# ============================================================

MISSING_THRESHOLD = 0.20   # 20%

# ============================================================
# CLEANING FUNCTION
# ============================================================

def clean_ticker_df(df, ticker, freq):
    """
    Cleans a single ticker dataframe.
    Returns cleaned df or None if too much data is missing.
    """
    # Reset index if Date is the index
    if df.index.name == "Date" or df.index.name == "Datetime":
        df = df.reset_index()

    # Rename index column if needed
    date_col = None
    for col in df.columns:
        if col.lower() in ["date", "datetime"]:
            date_col = col
            break

    if date_col is None:
        print(f"    WARNING: No date column found for {ticker} — skipping")
        return None

    df = df.rename(columns={date_col: "Date"})
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce", utc=True)
    df["Date"] = df["Date"].dt.tz_localize(None)

    # Keep only relevant columns
    keep_cols = ["Date", "Open", "High", "Low", "Close", "Volume"]
    existing  = [c for c in keep_cols if c in df.columns]
    df        = df[existing].copy()

    # Convert price and volume columns to numeric
    for col in ["Open", "High", "Low", "Close", "Volume"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Drop rows with missing Date or Close
    df = df.dropna(subset=["Date", "Close"])

    # Remove duplicates
    df = df.drop_duplicates(subset=["Date"])

    # Sort by date
    df = df.sort_values("Date").reset_index(drop=True)

    # Add ticker column
    df.insert(0, "Ticker", ticker)

    # Check missing threshold
    total_expected = len(df)
    missing_pct    = df["Close"].isna().sum() / total_expected if total_expected > 0 else 1.0

    if missing_pct > MISSING_THRESHOLD:
        print(f"    EXCLUDED: {ticker} — {missing_pct*100:.1f}% missing Close values")
        return None

    return df

# ============================================================
# FEATURE ENGINEERING FUNCTION
# ============================================================

def add_features(df):
    """
    Adds return representations and technical features
    per ticker group.
    """
    result = []

    for ticker, group in df.groupby("Ticker"):
        g = group.copy().sort_values("Date").reset_index(drop=True)

        # Simple returns
        g["simple_return"] = g["Close"].pct_change()

        # Log returns
        g["log_return"] = np.log(g["Close"] / g["Close"].shift(1))

        # Z-scored log returns (per ticker)
        lr_mean = g["log_return"].mean()
        lr_std  = g["log_return"].std()
        if lr_std > 0:
            g["log_return_zscore"] = (g["log_return"] - lr_mean) / lr_std
        else:
            g["log_return_zscore"] = 0.0

        # Z-scored Close price (per ticker)
        c_mean = g["Close"].mean()
        c_std  = g["Close"].std()
        if c_std > 0:
            g["close_zscore"] = (g["Close"] - c_mean) / c_std
        else:
            g["close_zscore"] = 0.0

        # Moving averages (only meaningful for daily)
        g["MA5"]  = g["Close"].rolling(window=5,  min_periods=1).mean()
        g["MA10"] = g["Close"].rolling(window=10, min_periods=1).mean()
        g["EMA10"] = g["Close"].ewm(span=10, adjust=False).mean()

        result.append(g)

    return pd.concat(result, ignore_index=True)

# ============================================================
# MAIN PREPROCESSING FUNCTION
# ============================================================

def preprocess_frequency(freq_name):
    print(f"{'='*55}")
    print(f"Processing: {freq_name.upper()}")
    print(f"{'='*55}")

    raw_folder   = PATHS[freq_name]["raw"]
    clean_folder = PATHS[freq_name]["clean"]

    # Load all raw CSVs
    csv_files = [f for f in os.listdir(raw_folder) if f.endswith(".csv")]
    print(f"Raw files found: {len(csv_files)}")
    print()

    all_dfs  = []
    excluded = []
    included = []

    for csv_file in sorted(csv_files):
        ticker   = csv_file.replace(".csv", "").replace("_", ".")
        filepath = os.path.join(raw_folder, csv_file)

        try:
            df = pd.read_csv(filepath, low_memory=False)

            if df.empty:
                print(f"  EMPTY:    {ticker}")
                excluded.append(ticker)
                continue

            cleaned = clean_ticker_df(df, ticker, freq_name)

            if cleaned is None:
                excluded.append(ticker)
                continue

            print(f"  OK:       {ticker:<14} {len(cleaned):>5} rows")
            all_dfs.append(cleaned)
            included.append(ticker)

        except Exception as e:
            print(f"  ERROR:    {ticker} — {str(e)[:60]}")
            excluded.append(ticker)

    if not all_dfs:
        print(f"No valid data for {freq_name}. Check raw folder.")
        return None

    print()
    print(f"Included: {len(included)} tickers")
    print(f"Excluded: {len(excluded)} tickers")
    if excluded:
        print(f"Excluded list: {excluded}")
    print()

    # Combine all tickers
    combined = pd.concat(all_dfs, ignore_index=True)
    print(f"Combined shape before features: {combined.shape}")

    # Add features
    combined = add_features(combined)
    print(f"Combined shape after features:  {combined.shape}")

    # ── Save combined cleaned CSV
    out_path = os.path.join(
        clean_folder, f"{freq_name}_cleaned_preprocessed.csv"
    )
    combined.to_csv(out_path, index=False)
    print(f"Saved: {out_path}")

    # ── Save missing value report
    missing_report = combined.groupby("Ticker").apply(
        lambda x: x.isnull().sum()
    ).reset_index()
    missing_report.to_csv(
        os.path.join(clean_folder, f"{freq_name}_missing_report.csv"),
        index=False
    )

    # ── Save summary statistics
    summary_rows = []
    for ticker, group in combined.groupby("Ticker"):
        if "log_return" in group.columns:
            lr = group["log_return"].dropna()
            summary_rows.append({
                "Ticker":           ticker,
                "Rows":             len(group),
                "Start_Date":       group["Date"].min().strftime("%Y-%m-%d"),
                "End_Date":         group["Date"].max().strftime("%Y-%m-%d"),
                "Mean_Close":       round(group["Close"].mean(), 4),
                "Std_Close":        round(group["Close"].std(), 4),
                "Mean_LogReturn":   round(lr.mean(), 6),
                "Std_LogReturn":    round(lr.std(), 6),
                "Skew_LogReturn":   round(lr.skew(), 4),
                "Kurt_LogReturn":   round(lr.kurtosis(), 4),
                "Ann_Return_%":     round(lr.mean() * 252 * 100, 4),
                "Ann_Volatility_%": round(lr.std() * np.sqrt(252) * 100, 4),
            })

    summary_df = pd.DataFrame(summary_rows).sort_values(
        "Ann_Return_%", ascending=False
    )
    summary_df.to_csv(
        os.path.join(clean_folder, f"{freq_name}_summary_stats.csv"),
        index=False
    )
    print(f"Summary stats saved: {len(summary_df)} tickers")

    # ── Save normalisation comparison (first ticker as example)
    example_ticker = included[0]
    eg = combined[combined["Ticker"] == example_ticker].copy()
    norm_compare = eg[[
        "Date", "Ticker", "Close",
        "simple_return", "log_return", "log_return_zscore"
    ]].dropna()
    norm_compare.to_csv(
        os.path.join(
            clean_folder,
            f"{freq_name}_normalisation_comparison_{example_ticker.replace('.','_')}.csv"
        ),
        index=False
    )
    print(f"Normalisation comparison saved for: {example_ticker}")
    print()

    return combined, summary_df, included, excluded


# ============================================================
# RUN PREPROCESSING
# ============================================================

print("Starting preprocessing...")
print()

results = {}

for freq in ["daily", "hourly", "minute"]:
    out = preprocess_frequency(freq)
    if out is not None:
        combined, summary, included, excluded = out
        results[freq] = {
            "combined":  combined,
            "summary":   summary,
            "included":  included,
            "excluded":  excluded,
        }

# ============================================================
# FINAL SUMMARY
# ============================================================

print()
print("=" * 55)
print("PREPROCESSING COMPLETE")
print("=" * 55)
for freq, res in results.items():
    print(f"{freq.upper():<8} "
          f"{len(res['included'])} tickers included, "
          f"{len(res['excluded'])} excluded | "
          f"Shape: {res['combined'].shape}")

print()
print("Files saved per frequency:")
print("  daily_cleaned_preprocessed.csv")
print("  daily_summary_stats.csv")
print("  daily_missing_report.csv")
print("  daily_normalisation_comparison_<ticker>.csv")
print("  (same for hourly and minute)")
print()
print("Next step: sprint1/eda.py")
print("Run exploratory analysis before moving to Sprint 2.")
