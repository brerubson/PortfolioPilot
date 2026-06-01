# ============================================================
# PORTFOLIOPILOT — SPRINT 2
# File: sprint2/monte_carlo.py
#
# Monte Carlo Portfolio Simulation
#
# What this does:
#   - Loads the best portfolio weights (Max Sharpe) from
#     portfolio_models.py outputs
#   - Simulates 1000 possible future portfolio paths over
#     30, 60 and 90 trading days
#   - Uses historical return distribution (mean, volatility,
#     correlations) as the basis for simulation
#   - Computes risk metrics from the simulation:
#       VaR 5%  — worst outcome 5% of the time
#       CVaR    — average of the worst 5% outcomes
#       Best case  (95th percentile)
#       Base case  (50th percentile / median)
#       Worst case (5th percentile)
#   - Runs simulations under 5 market conditions:
#       Full period       2021-2025
#       Bull Market       Jan 2021 - Dec 2021
#       Bear Market       Jan 2022 - Dec 2022
#       Mixed Recovery    Jan 2023 - Jun 2023
#       Bull Run          Jul 2023 - Dec 2024
#       Volatility        Jan 2025 - Sep 2025
#
# Saves to portfolio_data/sprint2_outputs/:
#   - monte_carlo_results.csv
#   - monte_carlo_paths_30d.csv
#   - monte_carlo_market_conditions.csv
#
# HOW TO RUN:
#   cd C:\Users\rubso\OneDrive\Desktop\mscproject\PortfolioPilot
#   python sprint2/monte_carlo.py
# ============================================================

import os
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

ROOT    = os.path.join(
    r"C:\Users\rubso\OneDrive\Desktop\mscproject",
    "PortfolioPilot"
)
BASE    = os.path.join(ROOT, "portfolio_data")
CLEAN   = os.path.join(BASE, "daily", "cleaned_outputs")
OUTDIR  = os.path.join(BASE, "sprint2_outputs")
FIGURES = os.path.join(BASE, "sprint2_figures")
os.makedirs(OUTDIR, exist_ok=True)
os.makedirs(FIGURES, exist_ok=True)

# ============================================================
# SIMULATION PARAMETERS
# ============================================================

N_SIMULATIONS = 1000
HORIZONS      = [30, 60, 90]   # trading days
RANDOM_SEED   = 42

# ============================================================
# MARKET CONDITIONS
# ============================================================

MARKET_CONDITIONS = {
    "Full Period (2021-2025)":     ("2021-01-01", "2025-12-31"),
    "Bull Market (2021)":          ("2021-01-01", "2021-12-31"),
    "Bear Market (2022)":          ("2022-01-01", "2022-12-31"),
    "Mixed Recovery (H1 2023)":    ("2023-01-01", "2023-06-30"),
    "Bull Run (2023-2024)":        ("2023-07-01", "2024-12-31"),
    "Volatility (2025)":           ("2025-01-01", "2025-12-31"),
}

# ============================================================
# LOAD DATA
# ============================================================

print("Loading data...")
daily_path = os.path.join(CLEAN, "daily_cleaned_preprocessed.csv")
df = pd.read_csv(daily_path)
df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
df = df.dropna(subset=["Date", "Close"]).sort_values(
    ["Ticker", "Date"]
).reset_index(drop=True)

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
print(f"Tickers: {len(tickers)} | Dates: {len(return_matrix)}")

# Load portfolio weights from Sprint 2 outputs
weights_path = os.path.join(OUTDIR, "portfolio_weights.csv")
weights_df   = pd.read_csv(weights_path, index_col=0)

# Use Max Sharpe weights — best model from portfolio_models.py
if "Max Sharpe" in weights_df.columns:
    model_col = "Max Sharpe"
elif "Max Sharpe (Moderate)" in weights_df.columns:
    model_col = "Max Sharpe (Moderate)"
else:
    model_col = weights_df.columns[0]

weights_raw = weights_df[model_col].reindex(
    return_matrix.columns
).fillna(0)
# Normalise to sum to 1
weights = weights_raw / weights_raw.sum()

print(f"Portfolio weights loaded: {model_col}")
print(f"Non-zero positions: {(weights > 0.001).sum()}")
print()

# Load profile-specific weights (saved by portfolio_models.py)
profile_weights_path = os.path.join(OUTDIR, "profile_weights.csv")
if os.path.exists(profile_weights_path):
    profile_weights_df = pd.read_csv(profile_weights_path, index_col=0)
    print(f"Profile weights loaded: {list(profile_weights_df.columns)}")
else:
    profile_weights_df = None
    print("profile_weights.csv not found — profile MC will use base weights")
print()

# ============================================================
# MONTE CARLO SIMULATION FUNCTION
# ============================================================

def run_monte_carlo(return_matrix, weights, horizon,
                    n_sims=1000, seed=42):
    """
    Simulates n_sims portfolio paths over horizon trading days.

    Uses Cholesky decomposition to preserve correlations
    between stocks when generating random returns.

    Returns:
        paths      — (n_sims, horizon) array of cumulative returns
        final_vals — (n_sims,) array of final portfolio values
        metrics    — dict of risk metrics
    """
    np.random.seed(seed)

    # Align weights with return matrix
    w   = weights.reindex(return_matrix.columns).fillna(0).values
    w   = w / w.sum()

    mu  = return_matrix.mean().values          # daily mean returns
    cov = return_matrix.cov().values           # covariance matrix

    # Cholesky decomposition to generate correlated returns
    try:
        L = np.linalg.cholesky(cov)
    except np.linalg.LinAlgError:
        # If matrix is not positive definite, add small regularisation
        cov_reg = cov + np.eye(len(cov)) * 1e-8
        L = np.linalg.cholesky(cov_reg)

    n_assets = len(mu)
    paths    = np.zeros((n_sims, horizon))

    for sim in range(n_sims):
        port_cum = 1.0
        for day in range(horizon):
            # Generate correlated random returns
            z            = np.random.standard_normal(n_assets)
            daily_ret    = mu + L @ z
            port_day_ret = np.dot(w, daily_ret)
            port_cum     = port_cum * (1 + port_day_ret)
            paths[sim, day] = port_cum

    final_vals = paths[:, -1]

    # Risk metrics
    var_5    = float(np.percentile(final_vals - 1, 5))
    cvar_5   = float(
        np.mean(final_vals[final_vals <= np.percentile(final_vals, 5)]) - 1
    )
    expected = float(np.median(final_vals) - 1)
    best     = float(np.percentile(final_vals - 1, 95))
    worst    = float(np.percentile(final_vals - 1, 5))
    mean_ret = float(np.mean(final_vals) - 1)
    vol      = float(np.std(final_vals - 1))

    metrics = {
        "Horizon_Days":      horizon,
        "N_Simulations":     n_sims,
        "Mean_Return_%":     round(mean_ret * 100, 2),
        "Median_Return_%":   round(expected * 100, 2),
        "Volatility_%":      round(vol * 100, 2),
        "VaR_5%":            round(var_5 * 100, 2),
        "CVaR_5%":           round(cvar_5 * 100, 2),
        "Best_Case_95th_%":  round(best * 100, 2),
        "Worst_Case_5th_%":  round(worst * 100, 2),
        "Prob_Positive_%":   round(
            float((final_vals > 1).mean() * 100), 2
        ),
        "Prob_Loss_10pct_%": round(
            float((final_vals < 0.90).mean() * 100), 2
        ),
    }

    return paths, final_vals, metrics

# ============================================================
# RUN SIMULATIONS — ALL HORIZONS (FULL PERIOD)
# ============================================================

print("=" * 55)
print("MONTE CARLO SIMULATION — FULL PERIOD")
print(f"Simulations: {N_SIMULATIONS} | Horizons: {HORIZONS} days")
print("=" * 55)

all_metrics = []
paths_30d   = None

for horizon in HORIZONS:
    print(f"\nRunning {N_SIMULATIONS} simulations for {horizon} days...")
    paths, finals, metrics = run_monte_carlo(
        return_matrix, weights, horizon,
        N_SIMULATIONS, RANDOM_SEED
    )
    metrics["Condition"] = "Full Period (2021-2025)"
    metrics["Model"]     = model_col
    all_metrics.append(metrics)

    if horizon == 30:
        paths_30d = paths.copy()

    print(f"  Mean Return:       {metrics['Mean_Return_%']}%")
    print(f"  Median Return:     {metrics['Median_Return_%']}%")
    print(f"  VaR 5%:            {metrics['VaR_5%']}%")
    print(f"  CVaR 5%:           {metrics['CVaR_5%']}%")
    print(f"  Best case (95th):  {metrics['Best_Case_95th_%']}%")
    print(f"  Worst case (5th):  {metrics['Worst_Case_5th_%']}%")
    print(f"  Prob of gain:      {metrics['Prob_Positive_%']}%")
    print(f"  Prob loss > 10%:   {metrics['Prob_Loss_10pct_%']}%")

# ============================================================
# RUN SIMULATIONS — MARKET CONDITIONS (30-DAY ONLY)
# ============================================================

print()
print("=" * 55)
print("MONTE CARLO — MARKET CONDITIONS ANALYSIS")
print("=" * 55)

condition_metrics = []
condition_paths   = {}

for condition, (start, end) in MARKET_CONDITIONS.items():
    try:
        # Filter return matrix to this market condition period
        mask   = (
            (return_matrix.index >= start) &
            (return_matrix.index <= end)
        )
        rm_sub = return_matrix.loc[mask]

        if len(rm_sub) < 30:
            print(f"  SKIP: {condition} — insufficient data "
                  f"({len(rm_sub)} days)")
            continue

        paths_c, finals_c, metrics_c = run_monte_carlo(
            rm_sub, weights, 30,
            N_SIMULATIONS, RANDOM_SEED
        )
        metrics_c["Condition"] = condition
        metrics_c["Model"]     = model_col
        metrics_c["Period_Days"] = len(rm_sub)
        condition_metrics.append(metrics_c)
        condition_paths[condition] = paths_c

        print(f"\n  {condition}")
        print(f"    Training days: {len(rm_sub)}")
        print(f"    Mean Return:   {metrics_c['Mean_Return_%']}%")
        print(f"    VaR 5%:        {metrics_c['VaR_5%']}%")
        print(f"    Prob of gain:  {metrics_c['Prob_Positive_%']}%")

    except Exception as e:
        print(f"  ERROR: {condition} — {e}")

# ============================================================
# SAVE RESULTS
# ============================================================

print()
print("Saving results...")

# Main metrics
metrics_df = pd.DataFrame(all_metrics)
metrics_df.to_csv(
    os.path.join(OUTDIR, "monte_carlo_results.csv"), index=False
)

# 30-day paths
if paths_30d is not None:
    paths_df = pd.DataFrame(
        paths_30d,
        columns=[f"Day_{i+1}" for i in range(30)]
    )
    paths_df.to_csv(
        os.path.join(OUTDIR, "monte_carlo_paths_30d.csv"), index=False
    )

# Market conditions
if condition_metrics:
    cond_df = pd.DataFrame(condition_metrics)
    cond_df.to_csv(
        os.path.join(OUTDIR, "monte_carlo_market_conditions.csv"),
        index=False
    )

# ============================================================
# CHARTS
# ============================================================

print("Generating Monte Carlo charts...")

# Chart 1 — 30-day fan chart
if paths_30d is not None:
    fig, ax = plt.subplots(figsize=(13, 7))
    days    = np.arange(1, 31)

    # Plot all paths lightly
    for i in range(min(200, N_SIMULATIONS)):
        ax.plot(days, (paths_30d[i] - 1) * 100,
                color="steelblue", alpha=0.05, linewidth=0.5)

    # Percentile bands
    p5  = np.percentile(paths_30d, 5,  axis=0)
    p50 = np.percentile(paths_30d, 50, axis=0)
    p95 = np.percentile(paths_30d, 95, axis=0)

    ax.fill_between(days, (p5-1)*100, (p95-1)*100,
                    alpha=0.2, color="steelblue",
                    label="5th-95th percentile band")
    ax.plot(days, (p50-1)*100, color="navy",
            linewidth=2.5, label="Median (50th percentile)")
    ax.plot(days, (p5-1)*100,  color="red",
            linewidth=1.5, linestyle="--",
            label="5th percentile (VaR)")
    ax.plot(days, (p95-1)*100, color="green",
            linewidth=1.5, linestyle="--",
            label="95th percentile (best case)")

    ax.axhline(0, color="black", linewidth=1,
               linestyle=":", label="Break-even")
    ax.set_xlabel("Trading Days", fontsize=11)
    ax.set_ylabel("Portfolio Return (%)", fontsize=11)
    ax.set_title(
        f"Monte Carlo Simulation — {model_col}\n"
        f"{N_SIMULATIONS} simulated paths over 30 trading days",
        fontsize=12, fontweight="bold"
    )
    ax.legend(fontsize=9, loc="upper left")
    ax.grid(True, alpha=0.25)

    # Annotations
    final_median = round((p50[-1]-1)*100, 2)
    final_p5     = round((p5[-1]-1)*100, 2)
    final_p95    = round((p95[-1]-1)*100, 2)
    ax.text(0.98, 0.95,
            f"Day 30:\nMedian: {final_median:+.1f}%\n"
            f"5th pct: {final_p5:+.1f}%\n"
            f"95th pct: {final_p95:+.1f}%",
            transform=ax.transAxes,
            ha="right", va="top", fontsize=9,
            bbox=dict(boxstyle="round", facecolor="lightyellow",
                      alpha=0.9))
    plt.tight_layout()
    plt.savefig(
        os.path.join(FIGURES, "mc_01_30day_fan_chart.png"),
        dpi=150, bbox_inches="tight", facecolor="white"
    )
    plt.close()
    print("  Saved: mc_01_30day_fan_chart.png")

# Chart 2 — Distribution of final returns (30-day)
if paths_30d is not None:
    final_returns = (paths_30d[:, -1] - 1) * 100
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.hist(final_returns, bins=60, color="steelblue",
            alpha=0.75, edgecolor="white", density=True)
    ax.axvline(np.percentile(final_returns, 5),
               color="red", linewidth=2, linestyle="--",
               label=f"VaR 5%: {np.percentile(final_returns,5):.2f}%")
    ax.axvline(np.median(final_returns),
               color="navy", linewidth=2,
               label=f"Median: {np.median(final_returns):.2f}%")
    ax.axvline(0, color="black", linewidth=1,
               linestyle=":", label="Break-even")
    ax.set_xlabel("30-day Portfolio Return (%)", fontsize=11)
    ax.set_ylabel("Density", fontsize=11)
    ax.set_title(
        f"Distribution of Simulated 30-day Returns — {model_col}\n"
        f"{N_SIMULATIONS} Monte Carlo simulations",
        fontsize=12, fontweight="bold"
    )
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(
        os.path.join(FIGURES, "mc_02_return_distribution.png"),
        dpi=150, bbox_inches="tight", facecolor="white"
    )
    plt.close()
    print("  Saved: mc_02_return_distribution.png")

# Chart 3 — Market conditions comparison
if condition_metrics:
    cond_df   = pd.DataFrame(condition_metrics)
    conditions = cond_df["Condition"].tolist()
    means      = cond_df["Mean_Return_%"].tolist()
    vars_5     = cond_df["VaR_5%"].tolist()
    probs      = cond_df["Prob_Positive_%"].tolist()

    fig, axes = plt.subplots(1, 3, figsize=(16, 6))
    fig.suptitle(
        "Monte Carlo — Portfolio Performance Under Different Market Conditions\n"
        "30-day horizon | 1000 simulations per condition",
        fontsize=12, fontweight="bold"
    )

    colors = [
        "#2ecc71" if v >= 0 else "#e74c3c" for v in means
    ]
    short_labels = [
        c.split("(")[0].strip() for c in conditions
    ]

    axes[0].barh(short_labels, means, color=colors, edgecolor="white")
    axes[0].axvline(0, color="black", linewidth=0.8)
    axes[0].set_xlabel("Mean Return (%)")
    axes[0].set_title("Expected Return by Condition")

    axes[1].barh(short_labels, vars_5, color="salmon", edgecolor="white")
    axes[1].axvline(0, color="black", linewidth=0.8)
    axes[1].set_xlabel("VaR 5% (%)")
    axes[1].set_title("Value at Risk (5%) by Condition")

    colors_p = [
        "#2ecc71" if v >= 50 else "#e74c3c" for v in probs
    ]
    axes[2].barh(short_labels, probs, color=colors_p, edgecolor="white")
    axes[2].axvline(50, color="black", linewidth=0.8,
                    linestyle="--", label="50% baseline")
    axes[2].set_xlabel("Probability of Gain (%)")
    axes[2].set_title("Probability of Positive Return")
    axes[2].legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(
        os.path.join(FIGURES, "mc_03_market_conditions.png"),
        dpi=150, bbox_inches="tight", facecolor="white"
    )
    plt.close()
    print("  Saved: mc_03_market_conditions.png")

# Chart 4 — Horizon comparison (30, 60, 90 days)
horizon_metrics = [m for m in all_metrics
                   if m["Condition"] == "Full Period (2021-2025)"]
if len(horizon_metrics) == 3:
    h_labels = ["30 days", "60 days", "90 days"]
    h_means  = [m["Mean_Return_%"]   for m in horizon_metrics]
    h_vars   = [m["VaR_5%"]          for m in horizon_metrics]
    h_best   = [m["Best_Case_95th_%"] for m in horizon_metrics]
    h_worst  = [m["Worst_Case_5th_%"] for m in horizon_metrics]

    fig, ax = plt.subplots(figsize=(10, 6))
    x       = np.arange(len(h_labels))
    width   = 0.2

    ax.bar(x - width*1.5, h_means,  width, label="Mean",
           color="steelblue", edgecolor="white")
    ax.bar(x - width*0.5, h_best,   width, label="95th percentile",
           color="#2ecc71", edgecolor="white")
    ax.bar(x + width*0.5, h_worst,  width, label="5th percentile",
           color="#e74c3c", edgecolor="white")
    ax.bar(x + width*1.5, h_vars,   width, label="VaR 5%",
           color="salmon", edgecolor="white")

    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(h_labels, fontsize=11)
    ax.set_ylabel("Portfolio Return (%)")
    ax.set_title(
        "Monte Carlo — Return Outcomes by Horizon\n"
        f"{model_col} | {N_SIMULATIONS} simulations",
        fontsize=12, fontweight="bold"
    )
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.25, axis="y")
    plt.tight_layout()
    plt.savefig(
        os.path.join(FIGURES, "mc_04_horizon_comparison.png"),
        dpi=150, bbox_inches="tight", facecolor="white"
    )
    plt.close()
    print("  Saved: mc_04_horizon_comparison.png")

# ============================================================
# INVESTOR PROFILE MONTE CARLO
# Run 30-day simulation for Aggressive, Moderate, Conservative
# using the Max Sharpe weights for each profile
# ============================================================

print()
print("=" * 55)
print("MONTE CARLO — INVESTOR PROFILE ANALYSIS")
print("=" * 55)

# Profile weights are stored with profile name in column header
# e.g. "Max Sharpe (Aggressive)", "Max Sharpe (Moderate)" etc.
PROFILE_LABELS = {
    "Aggressive":   "Max Sharpe (Aggressive)",
    "Moderate":     "Max Sharpe (Moderate)",
    "Conservative": "Max Sharpe (Conservative)",
}

profile_mc_metrics = []
profile_mc_paths   = {}

for profile, col_name in PROFILE_LABELS.items():
    # Try profile_weights_df first (correct source), then fall back
    if profile_weights_df is not None and col_name in profile_weights_df.columns:
        w_raw = profile_weights_df[col_name].reindex(
            return_matrix.columns
        ).fillna(0)
    elif col_name in weights_df.columns:
        w_raw = weights_df[col_name].reindex(
            return_matrix.columns
        ).fillna(0)
    else:
        # Fall back to the base Max Sharpe weights
        w_raw = weights_df[model_col].reindex(
            return_matrix.columns
        ).fillna(0)
        print(f"  Note: {col_name} not found — "
              f"using {model_col} weights for {profile}")

    w_prof = w_raw / w_raw.sum() if w_raw.sum() > 0 else w_raw

    print(f"\nRunning {profile} profile (30 days)...")
    try:
        paths_p, finals_p, metrics_p = run_monte_carlo(
            return_matrix, w_prof, 30,
            N_SIMULATIONS, RANDOM_SEED
        )
        metrics_p["Condition"] = "Full Period (2021-2025)"
        metrics_p["Profile"]   = profile
        metrics_p["Model"]     = col_name
        profile_mc_metrics.append(metrics_p)
        profile_mc_paths[profile] = paths_p

        print(f"  Mean Return:   {metrics_p['Mean_Return_%']}%")
        print(f"  VaR 5%:        {metrics_p['VaR_5%']}%")
        print(f"  Prob of gain:  {metrics_p['Prob_Positive_%']}%")
        print(f"  Best case:     {metrics_p['Best_Case_95th_%']}%")
        print(f"  Worst case:    {metrics_p['Worst_Case_5th_%']}%")

    except Exception as e:
        print(f"  ERROR: {profile} — {e}")

# Save profile MC results
if profile_mc_metrics:
    prof_mc_df = pd.DataFrame(profile_mc_metrics)
    prof_mc_df.to_csv(
        os.path.join(OUTDIR, "monte_carlo_profiles.csv"),
        index=False
    )
    print("\nProfile MC results saved.")

# Chart 5 — Investor Profile Fan Charts (side by side)
if len(profile_mc_paths) >= 2:
    n_profiles = len(profile_mc_paths)
    fig, axes  = plt.subplots(
        1, n_profiles, figsize=(6 * n_profiles, 6),
        sharey=True
    )
    if n_profiles == 1:
        axes = [axes]

    profile_colors = {
        "Aggressive":   "#e74c3c",
        "Moderate":     "#3498db",
        "Conservative": "#2ecc71"
    }
    days = np.arange(1, 31)

    for ax, (profile, paths_p) in zip(
        axes, profile_mc_paths.items()
    ):
        color = profile_colors.get(profile, "steelblue")

        # Light paths
        for i in range(min(150, N_SIMULATIONS)):
            ax.plot(
                days, (paths_p[i] - 1) * 100,
                color=color, alpha=0.04, linewidth=0.5
            )

        p5_p  = np.percentile(paths_p, 5,  axis=0)
        p50_p = np.percentile(paths_p, 50, axis=0)
        p95_p = np.percentile(paths_p, 95, axis=0)

        ax.fill_between(
            days, (p5_p-1)*100, (p95_p-1)*100,
            alpha=0.2, color=color
        )
        ax.plot(days, (p50_p-1)*100, color=color,
                linewidth=2.5, label="Median")
        ax.plot(days, (p5_p-1)*100,  color="black",
                linewidth=1, linestyle="--", label="VaR 5%")
        ax.plot(days, (p95_p-1)*100, color="grey",
                linewidth=1, linestyle="--", label="95th pct")
        ax.axhline(0, color="black", linewidth=0.8,
                   linestyle=":")

        # Find metrics for this profile
        pm = next(
            (m for m in profile_mc_metrics
             if m["Profile"] == profile), {}
        )
        ax.set_title(
            f"{profile}\nMean: {pm.get('Mean_Return_%','?')}%  "
            f"VaR: {pm.get('VaR_5%','?')}%  "
            f"P(gain): {pm.get('Prob_Positive_%','?')}%",
            fontsize=10, fontweight="bold"
        )
        ax.set_xlabel("Trading Days")
        ax.grid(True, alpha=0.2)
        ax.legend(fontsize=8)

    axes[0].set_ylabel("Portfolio Return (%)")
    fig.suptitle(
        "Monte Carlo — 30-Day Simulation by Investor Profile\n"
        f"{N_SIMULATIONS} simulations | Max Sharpe weights",
        fontsize=12, fontweight="bold"
    )
    plt.tight_layout()
    plt.savefig(
        os.path.join(FIGURES, "mc_05_investor_profiles.png"),
        dpi=150, bbox_inches="tight", facecolor="white"
    )
    plt.close()
    print("  Saved: mc_05_investor_profiles.png")

# Chart 6 — Profile comparison bar chart
if profile_mc_metrics:
    profiles_l = [m["Profile"] for m in profile_mc_metrics]
    means_l    = [m["Mean_Return_%"]    for m in profile_mc_metrics]
    vars_l     = [m["VaR_5%"]           for m in profile_mc_metrics]
    probs_l    = [m["Prob_Positive_%"]  for m in profile_mc_metrics]
    bests_l    = [m["Best_Case_95th_%"] for m in profile_mc_metrics]

    fig, axes = plt.subplots(1, 4, figsize=(16, 5))
    fig.suptitle(
        "Monte Carlo Risk Profile Comparison — 30-Day Horizon\n"
        "How risk appetite affects simulated portfolio outcomes",
        fontsize=12, fontweight="bold"
    )

    p_colors = [
        profile_colors.get(p, "steelblue")
        for p in profiles_l
    ]

    for ax, vals, title, ylabel in zip(
        axes,
        [means_l, vars_l, probs_l, bests_l],
        ["Mean Return", "VaR 5%",
         "Prob of Gain (%)", "Best Case (95th)"],
        ["Return (%)", "Return (%)",
         "Probability (%)", "Return (%)"]
    ):
        bars = ax.bar(
            profiles_l, vals,
            color=p_colors, edgecolor="white", width=0.5
        )
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_ylabel(ylabel, fontsize=9)
        ax.axhline(0, color="black", linewidth=0.6)
        for bar, val in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.1,
                f"{val}%",
                ha="center", va="bottom", fontsize=9
            )
        ax.grid(True, alpha=0.2, axis="y")

    plt.tight_layout()
    plt.savefig(
        os.path.join(FIGURES, "mc_06_profile_comparison.png"),
        dpi=150, bbox_inches="tight", facecolor="white"
    )
    plt.close()
    print("  Saved: mc_06_profile_comparison.png")

# ============================================================
# FINAL SUMMARY
# ============================================================

print()
print("=" * 55)
print("MONTE CARLO COMPLETE")
print("=" * 55)
print()

# Print full period 30-day summary
m30 = next(
    (m for m in all_metrics if m["Horizon_Days"] == 30), None
)
if m30:
    print("30-DAY SIMULATION SUMMARY (Full Period):")
    print(f"  Mean Return:        {m30['Mean_Return_%']}%")
    print(f"  Median Return:      {m30['Median_Return_%']}%")
    print(f"  VaR 5%:             {m30['VaR_5%']}%")
    print(f"  CVaR 5%:            {m30['CVaR_5%']}%")
    print(f"  Best Case (95th):   {m30['Best_Case_95th_%']}%")
    print(f"  Worst Case (5th):   {m30['Worst_Case_5th_%']}%")
    print(f"  Prob of Gain:       {m30['Prob_Positive_%']}%")
    print(f"  Prob Loss > 10%:    {m30['Prob_Loss_10pct_%']}%")

print()
print("Market Conditions Summary (30-day):")
if condition_metrics:
    for m in condition_metrics:
        print(f"  {m['Condition']:<35} "
              f"Mean: {m['Mean_Return_%']:>6}%  "
              f"VaR: {m['VaR_5%']:>6}%  "
              f"P(gain): {m['Prob_Positive_%']:>5}%")

print()
print("Investor Profile Summary (30-day):")
if profile_mc_metrics:
    for m in profile_mc_metrics:
        print(f"  {m['Profile']:<15} "
              f"Mean: {m['Mean_Return_%']:>6}%  "
              f"VaR: {m['VaR_5%']:>7}%  "
              f"P(gain): {m['Prob_Positive_%']:>5}%")

print()
files = [
    "monte_carlo_results.csv",
    "monte_carlo_paths_30d.csv",
    "monte_carlo_market_conditions.csv",
    "monte_carlo_profiles.csv",
]
for fname in files:
    path   = os.path.join(OUTDIR, fname)
    status = "OK" if os.path.exists(path) else "MISSING"
    print(f"  {status}  {fname}")

charts = [
    "mc_01_30day_fan_chart.png",
    "mc_02_return_distribution.png",
    "mc_03_market_conditions.png",
    "mc_04_horizon_comparison.png",
    "mc_05_investor_profiles.png",
    "mc_06_profile_comparison.png",
]
for fname in charts:
    path   = os.path.join(FIGURES, fname)
    status = "OK" if os.path.exists(path) else "MISSING"
    print(f"  {status}  {fname}")

print()
print("Next step: python sprint2/charts.py")
