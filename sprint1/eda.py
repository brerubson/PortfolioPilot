# ============================================================
# PORTFOLIOPILOT — SPRINT 1
# File: sprint1/eda.py
#
# Exploratory Data Analysis — generates all Sprint 1 charts
#
# Charts generated:
#   1.  Normalisation comparison histogram (SHEL.L example)
#   2.  Individual stock price history with MA10 (SHEL.L)
#   3.  Return distribution with normal curve overlay
#   4.  Missing data heatmap
#   5.  Correlation matrix heatmap (log returns)
#   6.  Sector breakdown pie chart
#   7.  Average annual return by sector bar chart
#   8.  Risk vs Return scatter — full universe
#   9.  Top 10 and Bottom 10 stocks by annual return
#   10. Volatility distribution across all stocks
#
# All charts saved as PNG to:
#   portfolio_data/daily/figures/
#
# HOW TO RUN:
#   cd C:\Users\rubso\OneDrive\Desktop\mscproject\PortfolioPilot
#   python sprint1/eda.py
# ============================================================

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy import stats
import warnings
warnings.filterwarnings("ignore")

# ============================================================
# PATHS
# ============================================================

ROOT    = os.path.join(
    r"C:\Users\rubso\OneDrive\Desktop\mscproject",
    "PortfolioPilot"
)
BASE    = os.path.join(ROOT, "portfolio_data")
CLEAN   = os.path.join(BASE, "daily", "cleaned_outputs")
FIGURES = os.path.join(BASE, "daily", "figures")
os.makedirs(FIGURES, exist_ok=True)

# ============================================================
# LOAD DATA
# ============================================================

print("Loading cleaned daily data...")
daily_path = os.path.join(CLEAN, "daily_cleaned_preprocessed.csv")
df = pd.read_csv(daily_path)
df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
df = df.dropna(subset=["Date", "Close"]).sort_values(
    ["Ticker", "Date"]
).reset_index(drop=True)

print(f"Loaded: {df.shape[0]:,} rows, {df['Ticker'].nunique()} tickers")

# Load summary stats
summary_path = os.path.join(CLEAN, "daily_summary_stats.csv")
summary = pd.read_csv(summary_path)

# Build price and return matrices
price_matrix = df.pivot(
    index="Date", columns="Ticker", values="Close"
).sort_index()
price_matrix = price_matrix.dropna(
    thresh=int(0.8 * len(price_matrix)), axis=1
)
return_matrix = np.log(
    price_matrix / price_matrix.shift(1)
).dropna()

tickers = return_matrix.columns.tolist()
print(f"Return matrix: {return_matrix.shape}")

# Load sector map if available
sector_path = os.path.join(CLEAN, "sector_map.csv")
sector_df   = None
if os.path.exists(sector_path):
    sector_df = pd.read_csv(sector_path, index_col="Ticker")
    print("Sector map loaded.")
else:
    print("Sector map not found — sector charts will be skipped.")

print()

# ============================================================
# STYLE
# ============================================================

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor":   "white",
    "axes.grid":        True,
    "grid.alpha":       0.25,
    "font.family":      "sans-serif",
    "axes.spines.top":  False,
    "axes.spines.right":False,
})

def save_fig(name):
    path = os.path.join(FIGURES, f"{name}.png")
    plt.savefig(path, dpi=150, bbox_inches="tight",
                facecolor="white")
    plt.close()
    print(f"Saved: {path}")

# ============================================================
# CHART 1 — NORMALISATION COMPARISON
# ============================================================

print("\nChart 1: Normalisation comparison...")

example = "SHEL_L" if "SHEL_L" in df["Ticker"].values else tickers[0].replace(".", "_")
example_clean = example
# try with dot
example_dot = example.replace("_", ".")
eg = df[df["Ticker"] == example_dot].copy()
if eg.empty:
    eg = df[df["Ticker"] == example].copy()

eg = eg.dropna(subset=["Close"]).sort_values("Date")
simple = eg["Close"].pct_change().dropna()
log_r  = np.log(eg["Close"] / eg["Close"].shift(1)).dropna()
zscore = (log_r - log_r.mean()) / log_r.std()

fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle(
    f"Normalisation Comparison — {example_dot}\n"
    "Justification for choosing log returns for portfolio models",
    fontsize=13, fontweight="bold"
)

for ax, data, label, color in zip(
    axes,
    [simple, log_r, zscore],
    ["Simple Returns", "Log Returns", "Z-scored Log Returns"],
    ["steelblue", "darkgreen", "darkorange"]
):
    ax.hist(data, bins=60, color=color, alpha=0.75, edgecolor="white")
    # Overlay normal curve
    mu, sigma = data.mean(), data.std()
    x = np.linspace(data.min(), data.max(), 200)
    ax.plot(x, stats.norm.pdf(x, mu, sigma) * len(data) * (data.max()-data.min())/60,
            color="black", linewidth=1.5, linestyle="--", label="Normal curve")
    ax.set_title(label, fontsize=11, fontweight="bold")
    ax.set_xlabel("Return Value")
    ax.set_ylabel("Frequency")
    ax.legend(fontsize=9)
    ax.text(0.97, 0.95, f"Skew: {data.skew():.3f}\nKurt: {data.kurtosis():.3f}",
            transform=ax.transAxes, ha="right", va="top",
            fontsize=9, bbox=dict(boxstyle="round", facecolor="white", alpha=0.8))

plt.tight_layout()
save_fig("01_normalisation_comparison")

# ============================================================
# CHART 2 — INDIVIDUAL STOCK PRICE HISTORY
# ============================================================

print("Chart 2: Individual stock price history...")

eg2 = df[df["Ticker"] == example_dot].copy()
if eg2.empty:
    eg2 = df[df["Ticker"] == example].copy()
eg2 = eg2.sort_values("Date")

fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
fig.suptitle(
    f"{example_dot} — Price History and Daily Returns (2021-2025)",
    fontsize=13, fontweight="bold"
)

# Price chart
axes[0].plot(eg2["Date"], eg2["Close"], color="steelblue",
             linewidth=1.2, label="Close Price")
if "MA10" in eg2.columns:
    axes[0].plot(eg2["Date"], eg2["MA10"], color="orange",
                 linewidth=1, linestyle="--", label="MA10", alpha=0.8)
axes[0].set_ylabel("Price (GBp)")
axes[0].legend(fontsize=10)
axes[0].set_title("Closing Price with 10-day Moving Average")

# Returns chart
if "log_return" in eg2.columns:
    ret_data = eg2["log_return"].dropna()
    colors   = ["#2ecc71" if r >= 0 else "#e74c3c" for r in ret_data]
    axes[1].bar(eg2["Date"].iloc[1:], ret_data, color=colors,
                width=1, alpha=0.7)
    axes[1].axhline(0, color="black", linewidth=0.8)
    axes[1].set_ylabel("Log Return")
    axes[1].set_xlabel("Date")
    axes[1].set_title("Daily Log Returns")

plt.tight_layout()
save_fig("02_price_history_returns")

# ============================================================
# CHART 3 — RETURN DISTRIBUTION WITH NORMAL CURVE
# ============================================================

print("Chart 3: Return distribution...")

all_returns = return_matrix.values.flatten()
all_returns = all_returns[~np.isnan(all_returns)]

fig, ax = plt.subplots(figsize=(10, 6))
ax.hist(all_returns, bins=120, color="steelblue", alpha=0.7,
        edgecolor="white", density=True, label="Observed returns")

mu, sigma = all_returns.mean(), all_returns.std()
x = np.linspace(all_returns.min(), all_returns.max(), 300)
ax.plot(x, stats.norm.pdf(x, mu, sigma), color="red",
        linewidth=2, label="Normal distribution")

ax.set_xlim(-0.12, 0.12)
ax.set_title(
    "Distribution of Daily Log Returns — All 100 FTSE Stocks\n"
    "Fat tails visible — returns are not perfectly normally distributed",
    fontsize=12, fontweight="bold"
)
ax.set_xlabel("Daily Log Return")
ax.set_ylabel("Density")
ax.legend(fontsize=10)
ax.text(0.98, 0.95,
        f"Observations: {len(all_returns):,}\n"
        f"Mean: {mu:.5f}\nStd: {sigma:.5f}\n"
        f"Skew: {stats.skew(all_returns):.3f}\n"
        f"Kurtosis: {stats.kurtosis(all_returns):.3f}",
        transform=ax.transAxes, ha="right", va="top",
        fontsize=9,
        bbox=dict(boxstyle="round", facecolor="lightyellow", alpha=0.9))

plt.tight_layout()
save_fig("03_return_distribution")

# ============================================================
# CHART 4 — MISSING DATA HEATMAP
# ============================================================

print("Chart 4: Missing data heatmap...")

missing_pct = price_matrix.isnull().mean() * 100
missing_sorted = missing_pct.sort_values(ascending=False)

fig, ax = plt.subplots(figsize=(14, 6))
colors = ["#e74c3c" if v > 5 else "#f39c12" if v > 0 else "#2ecc71"
          for v in missing_sorted.values]
bars = ax.bar(range(len(missing_sorted)), missing_sorted.values,
              color=colors, edgecolor="white", linewidth=0.3)
ax.axhline(20, color="red", linestyle="--", linewidth=1.5,
           label="20% exclusion threshold")
ax.set_xticks(range(len(missing_sorted)))
ax.set_xticklabels(missing_sorted.index, rotation=90, fontsize=6)
ax.set_ylabel("Missing Close Values (%)")
ax.set_title(
    "Missing Data per Ticker — Daily Dataset\n"
    "Tickers above 20% threshold excluded from models",
    fontsize=12, fontweight="bold"
)
ax.legend(fontsize=10)

green_p = mpatches.Patch(color="#2ecc71", label="0% missing")
amber_p = mpatches.Patch(color="#f39c12", label="1-5% missing")
red_p   = mpatches.Patch(color="#e74c3c", label=">5% missing")
ax.legend(handles=[green_p, amber_p, red_p], fontsize=9)

plt.tight_layout()
save_fig("04_missing_data")

# ============================================================
# CHART 5 — CORRELATION MATRIX HEATMAP
# ============================================================

print("Chart 5: Correlation matrix...")

# Use top 40 tickers by data completeness for readability
top40  = return_matrix.dropna(axis=1).iloc[:, :40]
corr   = top40.corr()

fig, ax = plt.subplots(figsize=(16, 14))
im = ax.imshow(corr.values, cmap="RdYlGn", vmin=-1, vmax=1,
               aspect="auto")
plt.colorbar(im, ax=ax, shrink=0.8, label="Correlation")
ax.set_xticks(range(len(corr.columns)))
ax.set_yticks(range(len(corr.columns)))
ax.set_xticklabels(corr.columns, rotation=90, fontsize=7)
ax.set_yticklabels(corr.columns, fontsize=7)
ax.set_title(
    "Correlation Matrix — Log Returns (Top 40 Stocks)\n"
    "Darker green = more correlated | "
    "Low correlation = better diversification",
    fontsize=12, fontweight="bold"
)
plt.tight_layout()
save_fig("05_correlation_matrix")

# ============================================================
# CHART 6 — SECTOR BREAKDOWN PIE
# ============================================================

if sector_df is not None:
    print("Chart 6: Sector breakdown pie chart...")

    sector_counts = sector_df["Sector"].value_counts()
    colors_pie    = plt.cm.Set3(np.linspace(0, 1, len(sector_counts)))

    fig, ax = plt.subplots(figsize=(10, 8))
    wedges, texts, autotexts = ax.pie(
        sector_counts.values,
        labels=sector_counts.index,
        autopct="%1.1f%%",
        colors=colors_pie,
        startangle=140,
        pctdistance=0.82
    )
    for text in autotexts:
        text.set_fontsize(9)
    ax.set_title(
        "FTSE Universe — Stocks by Sector\n"
        f"Total: {sector_counts.sum()} stocks across "
        f"{len(sector_counts)} sectors",
        fontsize=12, fontweight="bold"
    )
    plt.tight_layout()
    save_fig("06_sector_breakdown_pie")
else:
    print("Chart 6: Skipped — no sector map.")

# ============================================================
# CHART 7 — AVERAGE ANNUAL RETURN BY SECTOR
# ============================================================

if sector_df is not None:
    print("Chart 7: Average return by sector...")

    ann_returns = (return_matrix.mean() * 252 * 100)
    ann_df      = ann_returns.reset_index()
    ann_df.columns = ["Ticker", "Ann_Return_%"]
    ann_df["Sector"] = ann_df["Ticker"].map(
        sector_df["Sector"]
    )
    sector_avg = ann_df.groupby("Sector")["Ann_Return_%"].mean(
    ).sort_values()

    colors_bar = [
        "#2ecc71" if v >= 0 else "#e74c3c"
        for v in sector_avg.values
    ]

    fig, ax = plt.subplots(figsize=(12, 7))
    ax.barh(sector_avg.index, sector_avg.values,
            color=colors_bar, edgecolor="white")
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Average Annual Return (%)")
    ax.set_title(
        "Average Annual Return by Sector (2021-2025)\n"
        "Green = positive average return | Red = negative",
        fontsize=12, fontweight="bold"
    )
    for i, (val, label) in enumerate(
        zip(sector_avg.values, sector_avg.index)
    ):
        ax.text(
            val + (0.3 if val >= 0 else -0.3),
            i,
            f"{val:.1f}%",
            va="center",
            ha="left" if val >= 0 else "right",
            fontsize=9
        )
    plt.tight_layout()
    save_fig("07_sector_avg_return")
else:
    print("Chart 7: Skipped — no sector map.")

# ============================================================
# CHART 8 — RISK VS RETURN SCATTER — FULL UNIVERSE
# ============================================================

print("Chart 8: Risk vs return scatter...")

ann_ret = (return_matrix.mean() * 252 * 100)
ann_vol = (return_matrix.std() * np.sqrt(252) * 100)
sharpe  = (ann_ret - 5) / ann_vol

scatter_df = pd.DataFrame({
    "Ticker":  return_matrix.columns,
    "Return":  ann_ret.values,
    "Vol":     ann_vol.values,
    "Sharpe":  sharpe.values
})

fig, ax = plt.subplots(figsize=(13, 8))
sc = ax.scatter(
    scatter_df["Vol"],
    scatter_df["Return"],
    c=scatter_df["Sharpe"],
    cmap="RdYlGn",
    s=60, alpha=0.8, edgecolors="grey", linewidth=0.3,
    vmin=-1, vmax=1.5
)
plt.colorbar(sc, ax=ax, label="Sharpe Ratio")

# Label top and bottom 5
top5    = scatter_df.nlargest(5, "Return")
bottom5 = scatter_df.nsmallest(5, "Return")
for _, row in pd.concat([top5, bottom5]).iterrows():
    ax.annotate(
        row["Ticker"],
        (row["Vol"], row["Return"]),
        textcoords="offset points",
        xytext=(5, 3),
        fontsize=7, color="black"
    )

ax.axhline(5, color="black", linestyle=":", linewidth=1,
           label="Risk-Free Rate 5%")
ax.set_xlabel("Annual Volatility (%)", fontsize=11)
ax.set_ylabel("Annual Return (%)", fontsize=11)
ax.set_title(
    "Risk vs Return — All 100 FTSE Stocks (2021-2025)\n"
    "Colour = Sharpe Ratio | Top-left = ideal (high return, low risk)",
    fontsize=12, fontweight="bold"
)
ax.legend(fontsize=10)
plt.tight_layout()
save_fig("08_risk_return_scatter")

# ============================================================
# CHART 9 — TOP 10 AND BOTTOM 10 BY ANNUAL RETURN
# ============================================================

print("Chart 9: Top and bottom stocks by annual return...")

scatter_df_sorted = scatter_df.sort_values("Return", ascending=True)
top10    = scatter_df.nlargest(10, "Return").sort_values("Return")
bottom10 = scatter_df.nsmallest(10, "Return").sort_values("Return")
combined = pd.concat([bottom10, top10])

colors_cb = [
    "#2ecc71" if v >= 0 else "#e74c3c"
    for v in combined["Return"]
]

fig, ax = plt.subplots(figsize=(12, 8))
ax.barh(combined["Ticker"], combined["Return"],
        color=colors_cb, edgecolor="white")
ax.axvline(0, color="black", linewidth=0.8)
ax.set_xlabel("Annual Return (%)")
ax.set_title(
    "Top 10 and Bottom 10 FTSE Stocks by Annual Return (2021-2025)",
    fontsize=12, fontweight="bold"
)
for i, (val, ticker) in enumerate(
    zip(combined["Return"], combined["Ticker"])
):
    ax.text(
        val + (0.3 if val >= 0 else -0.3),
        i,
        f"{val:.1f}%",
        va="center",
        ha="left" if val >= 0 else "right",
        fontsize=9
    )
plt.tight_layout()
save_fig("09_top_bottom_stocks")

# ============================================================
# CHART 10 — VOLATILITY DISTRIBUTION
# ============================================================

print("Chart 10: Volatility distribution...")

fig, ax = plt.subplots(figsize=(10, 6))
ax.hist(ann_vol.values, bins=30, color="steelblue",
        alpha=0.8, edgecolor="white")
ax.axvline(ann_vol.mean(), color="red", linewidth=2,
           linestyle="--",
           label=f"Mean volatility: {ann_vol.mean():.1f}%")
ax.set_xlabel("Annual Volatility (%)")
ax.set_ylabel("Number of Stocks")
ax.set_title(
    "Distribution of Annual Volatility — All 100 FTSE Stocks\n"
    "Shows spread of risk across the universe",
    fontsize=12, fontweight="bold"
)
ax.legend(fontsize=10)
plt.tight_layout()
save_fig("10_volatility_distribution")

# ============================================================
# FINAL SUMMARY
# ============================================================

print()
print("=" * 55)
print("EDA COMPLETE — All charts saved")
print("=" * 55)
print(f"Location: {FIGURES}")
print()
print("Charts generated:")
charts = [
    "01_normalisation_comparison.png",
    "02_price_history_returns.png",
    "03_return_distribution.png",
    "04_missing_data.png",
    "05_correlation_matrix.png",
    "06_sector_breakdown_pie.png   (if sector map exists)",
    "07_sector_avg_return.png      (if sector map exists)",
    "08_risk_return_scatter.png",
    "09_top_bottom_stocks.png",
    "10_volatility_distribution.png",
]
for c in charts:
    print(f"  {c}")

print()
print("Next step: Sprint 2 — portfolio model building")
print("Run: python sprint2/models.py")
