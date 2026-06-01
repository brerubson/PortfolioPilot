# ============================================================
# PORTFOLIOPILOT — SPRINT 2
# File: sprint2/charts.py
# Full version with ALL 17 charts
# ============================================================

import os
import json
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
warnings.filterwarnings("ignore")

# ============================================================
# PATHS
# ============================================================

ROOT    = r"C:\Users\rubso\OneDrive\Desktop\mscproject\PortfolioPilot"
BASE    = os.path.join(ROOT, "portfolio_data")
CLEAN   = os.path.join(BASE, "daily", "cleaned_outputs")
OUTDIR  = os.path.join(BASE, "sprint2_outputs")
FIGURES = os.path.join(BASE, "sprint2_figures")
os.makedirs(FIGURES, exist_ok=True)

# ============================================================
# STYLE
# ============================================================

plt.rcParams.update({
    "figure.facecolor":  "white",
    "axes.facecolor":    "white",
    "axes.grid":         True,
    "grid.alpha":        0.3,
    "font.family":       "sans-serif",
    "axes.spines.top":   False,
    "axes.spines.right": False,
})

MODEL_COLORS = {
    "Equal Weight":    "#95a5a6",
    "Mean-Variance":   "#e74c3c",
    "Max Sharpe":      "#2ecc71",
    "Min Variance":    "#3498db",
    "Black-Litterman": "#9b59b6",
    "FTSE 100":        "#2c3e50",
}

charts_saved = []

def save_fig(name, dpi=200):
    path = os.path.join(FIGURES, f"{name}.png")
    plt.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close()
    charts_saved.append(name)
    print(f"  Saved: {name}.png")

# ============================================================
# LOAD DATA — graceful fallback for missing files
# ============================================================

def load_csv(filename, **kwargs):
    path = os.path.join(OUTDIR, filename)
    if os.path.exists(path):
        return pd.read_csv(path, **kwargs)
    print(f"  WARNING: {filename} not found — related charts will be skipped")
    return pd.DataFrame()

print("Loading data for charts...")
cum_df        = load_csv("cumulative_returns.csv",   index_col=0, parse_dates=True)
weights_df    = load_csv("portfolio_weights.csv",    index_col=0)
frontier_df   = load_csv("efficient_frontier.csv")
master_df     = load_csv("master_results.csv")
profile_df    = load_csv("profile_results.csv")
rebal_df      = load_csv("rebalancing_results.csv")
rf_imp        = load_csv("rf_feature_importance.csv")
rf_sigs       = load_csv("rf_signals.csv")
gru_sigs      = load_csv("gru_signals.csv")
prophet_sigs  = load_csv("prophet_signals.csv")
combined_sigs = load_csv("signals_combined.csv")

ml_scores_path = os.path.join(OUTDIR, "ml_model_scores.json")
if os.path.exists(ml_scores_path):
    with open(ml_scores_path) as f:
        ml_scores = json.load(f)
else:
    ml_scores = None
    print("  WARNING: ml_model_scores.json not found — charts 11 & 12 will be skipped")

print(f"Loaded {len(combined_sigs)} stocks\n")

# ============================================================
# 1-9 PORTFOLIO CHARTS
# ============================================================

print("Generating Portfolio Charts...")

# 01 Cumulative Returns
if not cum_df.empty:
    print("01. Cumulative Returns...")
    fig, ax = plt.subplots(figsize=(14, 7))
    for col in cum_df.columns:
        if col == "FTSE 100":
            ax.plot(cum_df.index, cum_df[col], color="black", lw=2.5, ls="--", label="FTSE 100 Benchmark")
        else:
            base  = col.split(" (")[0]
            color = MODEL_COLORS.get(base, "steelblue")
            ax.plot(cum_df.index, cum_df[col], lw=1.8, label=col, color=color)
    ax.set_title("Cumulative Returns — All Strategies vs FTSE 100", fontsize=13, fontweight="bold")
    ax.set_ylabel("Growth of £1")
    ax.legend(fontsize=9, loc="upper left")
    save_fig("01_cumulative_returns")

# 02 Efficient Frontier
if not frontier_df.empty and not master_df.empty:
    print("02. Efficient Frontier...")
    fig, ax = plt.subplots(figsize=(12, 7))
    ax.plot(frontier_df["Vol_%"], frontier_df["Return_%"], color="black", lw=2.5, label="Efficient Frontier")
    scatter_colors = [MODEL_COLORS.get(m.split(" (")[0], "steelblue") for m in master_df["Model"]]
    ax.scatter(master_df["Annual_Volatility_%"], master_df["Annual_Return_%"],
               s=160, color=scatter_colors, zorder=5)
    for _, row in master_df.iterrows():
        ax.annotate(row["Model"].split(" (")[0],
                    (row["Annual_Volatility_%"], row["Annual_Return_%"]),
                    textcoords="offset points", xytext=(6, 4), fontsize=8)
    ax.set_xlabel("Annual Volatility (%)")
    ax.set_ylabel("Annual Return (%)")
    ax.set_title("Efficient Frontier with Portfolio Positions")
    ax.legend()
    save_fig("02_efficient_frontier")

# 03 Portfolio Weights
if not weights_df.empty:
    print("03. Portfolio Weights...")
    model_cols = [c for c in weights_df.columns if c != "Unnamed: 0"]
    if model_cols:
        fig, axes = plt.subplots(1, len(model_cols), figsize=(5 * len(model_cols), 6))
        if len(model_cols) == 1:
            axes = [axes]
        for ax, col in zip(axes, model_cols):
            w     = weights_df[col].dropna()
            w     = w[w > 0.005].sort_values(ascending=False).head(12)
            color = MODEL_COLORS.get(col.split(" (")[0], "steelblue")
            ax.barh(w.index[::-1], w.values[::-1], color=color, alpha=0.85)
            ax.set_title(col, fontsize=10, fontweight="bold")
            for i, (ticker, val) in enumerate(zip(w.index[::-1], w.values[::-1])):
                ax.text(val + 0.005, i, f"{val*100:.1f}%", va="center", fontsize=8)
        fig.suptitle("Portfolio Weights — Top Holdings per Strategy", fontsize=13, fontweight="bold")
        plt.tight_layout()
        save_fig("03_portfolio_weights")

# 04 Rebalancing Comparison
if not rebal_df.empty:
    print("04. Rebalancing Comparison...")
    fig, ax = plt.subplots(figsize=(12, 6))
    rebal_order = ["Buy and Hold", "Weekly", "Monthly", "Yearly"]
    for model in rebal_df["Model"].unique():
        sub     = rebal_df[rebal_df["Model"] == model]
        sharpes = []
        for freq in rebal_order:
            match = sub[sub["Rebalancing"] == freq]["Sharpe_Ratio"].values
            sharpes.append(match[0] if len(match) > 0 else 0)
        ax.plot(rebal_order, sharpes, marker="o", label=model)
    ax.set_ylabel("Sharpe Ratio")
    ax.set_title("Rebalancing Strategy Comparison")
    ax.legend()
    save_fig("04_rebalancing_comparison")

# 05 Risk-Return by Profile
if not profile_df.empty:
    print("05. Risk-Return by Profile...")
    fig, ax = plt.subplots(figsize=(10, 6))
    for profile in profile_df["Profile"].unique():
        sub = profile_df[profile_df["Profile"] == profile]
        ax.scatter(sub["Annual_Volatility_%"], sub["Annual_Return_%"], s=100, label=profile)
    ax.set_xlabel("Annual Volatility (%)")
    ax.set_ylabel("Annual Return (%)")
    ax.set_title("Risk-Return by Investor Profile")
    ax.legend()
    save_fig("05_risk_return_by_profile")

# 06 Sharpe Ratio by Profile
if not profile_df.empty and "Sharpe_Ratio" in profile_df.columns:
    print("06. Sharpe Ratio by Profile...")
    fig, ax = plt.subplots(figsize=(10, 6))
    pivot   = profile_df.pivot_table(index="Model", columns="Profile", values="Sharpe_Ratio")
    pivot.plot(kind="bar", ax=ax, colormap="Set2")
    ax.set_title("Sharpe Ratio by Model and Investor Profile")
    ax.set_ylabel("Sharpe Ratio")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=30, ha="right")
    ax.legend(title="Profile")
    plt.tight_layout()
    save_fig("06_sharpe_by_profile")

# 07 Max Drawdown Comparison
if not master_df.empty and "Max_Drawdown_%" in master_df.columns:
    print("07. Max Drawdown Comparison...")
    fig, ax = plt.subplots(figsize=(10, 6))
    colors  = [MODEL_COLORS.get(m.split(" (")[0], "steelblue") for m in master_df["Model"]]
    ax.bar(master_df["Model"], master_df["Max_Drawdown_%"], color=colors, alpha=0.85)
    ax.set_ylabel("Max Drawdown (%)")
    ax.set_title("Maximum Drawdown by Strategy")
    ax.set_xticklabels(master_df["Model"], rotation=30, ha="right")
    plt.tight_layout()
    save_fig("07_max_drawdown")

# 08 Sharpe vs Sortino
if not master_df.empty and "Sortino_Ratio" in master_df.columns:
    print("08. Sharpe vs Sortino...")
    fig, ax = plt.subplots(figsize=(10, 6))
    x       = np.arange(len(master_df))
    width   = 0.35
    ax.bar(x - width/2, master_df["Sharpe_Ratio"],  width, label="Sharpe",  color="#2ecc71", alpha=0.85)
    ax.bar(x + width/2, master_df["Sortino_Ratio"], width, label="Sortino", color="#3498db", alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(master_df["Model"], rotation=30, ha="right")
    ax.set_ylabel("Ratio")
    ax.set_title("Sharpe vs Sortino Ratio by Strategy")
    ax.legend()
    plt.tight_layout()
    save_fig("08_sharpe_vs_sortino")

# 09 Annual Return by Strategy
if not master_df.empty and "Annual_Return_%" in master_df.columns:
    print("09. Annual Return by Strategy...")
    fig, ax = plt.subplots(figsize=(10, 6))
    colors  = ["#2ecc71" if r >= 0 else "#e74c3c" for r in master_df["Annual_Return_%"]]
    ax.bar(master_df["Model"], master_df["Annual_Return_%"], color=colors, alpha=0.85)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_ylabel("Annual Return (%)")
    ax.set_title("Annual Return by Strategy")
    ax.set_xticklabels(master_df["Model"], rotation=30, ha="right")
    plt.tight_layout()
    save_fig("09_annual_return")

# ============================================================
# 10-17 ML CHARTS
# ============================================================

print("\nGenerating ML Charts...")

# 10 RF Feature Importance
if not rf_imp.empty:
    print("10. RF Feature Importance...")
    label_map = {
        "lag_60_mean": "60-day Momentum",  "lag_60_std":  "60-day Volatility",
        "lag_20_mean": "20-day Momentum",  "lag_20_std":  "20-day Volatility",
        "lag_10_mean": "10-day Momentum",  "lag_5_mean":  "5-day Momentum",
        "lag_5_std":   "5-day Volatility", "momentum":    "Momentum Signal",
        "lag_1":       "Lag 1",            "lag_2":       "Lag 2",
        "lag_3":       "Lag 3",
    }
    rf_imp["Label"]   = rf_imp["Feature"].map(label_map).fillna(rf_imp["Feature"])
    rf_imp_sorted     = rf_imp.sort_values("Importance", ascending=True)
    fig, ax = plt.subplots(figsize=(11, 7))
    ax.barh(rf_imp_sorted["Label"], rf_imp_sorted["Importance"], color="#2ecc71")
    ax.set_title("Random Forest — Feature Importance")
    ax.set_xlabel("Importance")
    plt.tight_layout()
    save_fig("10_rf_feature_importance")

# 11 Directional Accuracy
if ml_scores is not None:
    print("11. Directional Accuracy...")
    models_ml = ["Random Forest", "GRU", "Prophet"]
    accs = []
    for m in models_ml:
        key = m.lower().replace(" ", "_")
        val = ml_scores.get(key, {}).get("directional_accuracy", None)
        accs.append(val if val is not None else 50.0)
    fig, ax = plt.subplots(figsize=(9, 6))
    bars = ax.bar(models_ml, accs,
                  color=["#2ecc71" if a >= 50 else "#e74c3c" for a in accs])
    ax.axhline(50, color="black", ls="--", label="50% Random Baseline")
    ax.set_ylim(0, max(accs) * 1.15)
    for bar, val in zip(bars, accs):
        ax.text(bar.get_x() + bar.get_width()/2, val + 0.8,
                f"{val}%", ha="center", fontweight="bold")
    ax.set_ylabel("Directional Accuracy (%)")
    ax.set_title("ML Models — Directional Accuracy")
    ax.legend()
    save_fig("11_ml_directional_accuracy")

# 12 R2 Score Comparison
if ml_scores is not None:
    print("12. R2 Score Comparison...")
    models_ml = ["Random Forest", "GRU", "Prophet"]
    r2s = []
    for m in models_ml:
        key = m.lower().replace(" ", "_")
        val = ml_scores.get(key, {}).get("r2", None)
        r2s.append(val if val is not None else 0.0)
    fig, ax = plt.subplots(figsize=(9, 6))
    bars = ax.bar(models_ml, r2s,
                  color=["#2ecc71" if r >= 0 else "#e74c3c" for r in r2s])
    ax.axhline(0, color="black", lw=0.8)
    for bar, val in zip(bars, r2s):
        ax.text(bar.get_x() + bar.get_width()/2, val + 0.005,
                f"{val:.4f}", ha="center", fontweight="bold", fontsize=9)
    ax.set_ylabel("R² Score")
    ax.set_title("ML Models — R² Score")
    plt.tight_layout()
    save_fig("12_ml_r2_scores")

# 13 Signal Distribution per Model
if not rf_sigs.empty and not gru_sigs.empty and not prophet_sigs.empty:
    print("13. Signal Distribution...")
    signal_order = ["BUY", "HOLD", "AVOID"]
    model_sigs   = [("RF", rf_sigs), ("GRU", gru_sigs), ("Prophet", prophet_sigs)]
    x     = np.arange(len(signal_order))
    width = 0.25
    fig, ax = plt.subplots(figsize=(11, 6))
    for i, (name, sigs_df) in enumerate(model_sigs):
        counts = sigs_df["Signal"].value_counts()
        vals   = [counts.get(s, 0) for s in signal_order]
        bars   = ax.bar(x + i * width, vals, width, label=name, alpha=0.85)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                    str(val), ha="center", fontsize=8)
    ax.set_xticks(x + width)
    ax.set_xticklabels(signal_order)
    ax.set_ylabel("Number of Stocks")
    ax.set_title("Signal Distribution by Model (RF / GRU / Prophet)")
    ax.legend()
    plt.tight_layout()
    save_fig("13_signal_distribution")

# 14 Predicted Return Distribution
if not rf_sigs.empty and "Predicted_30d_%" in rf_sigs.columns:
    print("14. Predicted Return Distribution...")
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=False)
    for ax, (name, sigs_df) in zip(axes, [("RF", rf_sigs), ("GRU", gru_sigs), ("Prophet", prophet_sigs)]):
        vals = sigs_df["Predicted_30d_%"].dropna()
        ax.hist(vals, bins=30, color="#3498db", alpha=0.8, edgecolor="white")
        ax.axvline(0, color="black", lw=1, ls="--")
        ax.set_title(f"{name} — Predicted 30d Return")
        ax.set_xlabel("Predicted Return (%)")
        ax.set_ylabel("Count")
    plt.suptitle("Distribution of Predicted 30-Day Returns", fontsize=13, fontweight="bold")
    plt.tight_layout()
    save_fig("14_predicted_return_distribution")

# 15 Combined Signals
if not combined_sigs.empty:
    print("15. Combined Signals...")
    comb_counts   = combined_sigs["Combined_Signal"].value_counts()
    signal_palette = {
        "STRONG BUY (all 3)":   "#1a7a1a",
        "BUY (2/3 agree)":      "#2ecc71",
        "HOLD":                 "#f39c12",
        "AVOID (2/3 agree)":    "#e74c3c",
        "STRONG AVOID (all 3)": "#7b0000",
    }
    colors = [signal_palette.get(s, "#95a5a6") for s in comb_counts.index]
    fig, ax = plt.subplots(figsize=(11, 6))
    bars = ax.bar(comb_counts.index, comb_counts.values, color=colors, alpha=0.9)
    for bar, val in zip(bars, comb_counts.values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                str(val), ha="center", fontweight="bold")
    ax.set_title("Combined Signal Agreement (RF + GRU + Prophet)")
    ax.set_ylabel("Number of Stocks")
    ax.set_xticklabels(comb_counts.index, rotation=20, ha="right")
    plt.tight_layout()
    save_fig("15_combined_signals")

# 16 Top BUY Stocks — Predicted Return Bar Chart
if not combined_sigs.empty and "RF_Pred_%" in combined_sigs.columns:
    print("16. Top BUY Stocks...")
    buys = combined_sigs[
        combined_sigs["Combined_Signal"].isin(["STRONG BUY (all 3)", "BUY (2/3 agree)"])
    ].copy()
    buys["Avg_Pred_%"] = buys[["RF_Pred_%", "GRU_Pred_%", "Prophet_Pred_%"]].mean(axis=1)
    buys = buys.sort_values("Avg_Pred_%", ascending=False).head(15)
    if not buys.empty:
        fig, ax = plt.subplots(figsize=(12, 6))
        ax.barh(buys["Ticker"][::-1], buys["Avg_Pred_%"][::-1], color="#2ecc71", alpha=0.85)
        ax.axvline(0, color="black", lw=0.8)
        ax.set_xlabel("Average Predicted 30-Day Return (%)")
        ax.set_title("Top BUY Stocks — Average Predicted Return Across Models")
        plt.tight_layout()
        save_fig("16_top_buy_stocks")

# 17 Model Signal Overlap Heatmap
if not combined_sigs.empty:
    print("17. Model Signal Overlap Heatmap...")
    encode  = {"BUY": 1, "HOLD": 0, "AVOID": -1, "NO DATA": 0}
    heat_df = pd.DataFrame({
        "RF":      combined_sigs["RF_Signal"].map(encode),
        "GRU":     combined_sigs["GRU_Signal"].map(encode),
        "Prophet": combined_sigs["Prophet_Signal"].map(encode),
    }, index=combined_sigs["Ticker"])
    fig, ax = plt.subplots(figsize=(14, max(6, len(heat_df) * 0.18)))
    im = ax.imshow(heat_df.T.values, aspect="auto", cmap="RdYlGn", vmin=-1, vmax=1)
    ax.set_yticks([0, 1, 2])
    ax.set_yticklabels(["RF", "GRU", "Prophet"])
    ax.set_xticks(range(len(heat_df)))
    ax.set_xticklabels(heat_df.index, rotation=90, fontsize=7)
    ax.set_title("Model Signal Overlap — All Stocks (Green=BUY, Red=AVOID)")
    plt.colorbar(im, ax=ax, shrink=0.5)
    plt.tight_layout()
    save_fig("17_model_signal_overlap")

# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n" + "=" * 80)
print(f"CHARTS COMPLETE — {len(charts_saved)}/17 saved")
print("=" * 80)
print(f"Location: {FIGURES}")
print("\nSaved charts:")
for c in charts_saved:
    print(f"  {c}.png")
if not combined_sigs.empty:
    print("\nCombined Signals:")
    print(combined_sigs["Combined_Signal"].value_counts())
print("\nNext: python sprint3/app.py")
print("=" * 80)