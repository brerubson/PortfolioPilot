# ============================================================
# PORTFOLIOPILOT — SPRINT 2
# File: sprint2/portfolio_models.py
#
# Portfolio Optimisation Models:
#   1. Equal Weight (baseline)
#   2. Mean-Variance Optimisation (Markowitz, 1952)
#   3. Maximum Sharpe Ratio (PyPortfolioOpt)
#   4. Minimum Variance (PyPortfolioOpt)
#   5. Black-Litterman (PyPortfolioOpt)
#
# Also runs:
#   - Rebalancing analysis (B&H, Daily, Weekly, Monthly, Yearly)
#   - Investor profile framework (Aggressive, Moderate, Conservative)
#   - FTSE 100 benchmark download and comparison
#   - Full evaluation metrics per model
#
# Saves to portfolio_data/sprint2_outputs/:
#   - master_results.csv
#   - rebalancing_results.csv
#   - profile_results.csv
#   - portfolio_weights.csv
#   - ftse_benchmark.csv
#   - cumulative_returns.csv
#
# HOW TO RUN:
#   cd C:\Users\rubso\OneDrive\Desktop\mscproject\PortfolioPilot
#   python sprint2/portfolio_models.py
# ============================================================

import os
import json
import warnings
import numpy as np
import pandas as pd
import yfinance as yf
from scipy.optimize import minimize
from pypfopt import EfficientFrontier, black_litterman
from pypfopt.black_litterman import BlackLittermanModel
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

for d in [OUTDIR, FIGURES]:
    os.makedirs(d, exist_ok=True)

# ============================================================
# INVESTOR PROFILES
# ============================================================

PROFILES = {
    "Aggressive":   {"risk_aversion": 1,  "risk_free_rate": 0.02, "delta": 1.0},
    "Moderate":     {"risk_aversion": 3,  "risk_free_rate": 0.05, "delta": 2.5},
    "Conservative": {"risk_aversion": 8,  "risk_free_rate": 0.07, "delta": 7.0},
}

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
print(f"Tickers: {len(tickers)} | Dates: {len(return_matrix)}")
print(f"Period: {return_matrix.index[0].date()} to "
      f"{return_matrix.index[-1].date()}")
print()

# ============================================================
# DOWNLOAD FTSE 100 BENCHMARK
# ============================================================

print("Downloading FTSE 100 benchmark...")
try:
    ftse_raw = yf.download(
        "^FTSE",
        start="2021-01-01",
        end="2025-12-31",
        interval="1d",
        progress=False,
        auto_adjust=False,
        threads=False
    )
    if isinstance(ftse_raw.columns, pd.MultiIndex):
        ftse_raw.columns = ftse_raw.columns.get_level_values(0)
    ftse_raw.index = pd.to_datetime(ftse_raw.index)
    ftse_returns = np.log(
        ftse_raw["Close"] / ftse_raw["Close"].shift(1)
    ).dropna()
    ftse_cum = (1 + ftse_returns).cumprod()
    ftse_returns.to_csv(os.path.join(OUTDIR, "ftse_benchmark.csv"))
    print(f"FTSE benchmark loaded: {len(ftse_returns)} days")
    FTSE_RF = 0.05
    ftse_ann_ret = ftse_returns.mean() * 252
    ftse_ann_vol = ftse_returns.std() * np.sqrt(252)
    ftse_sharpe  = (ftse_ann_ret - FTSE_RF) / ftse_ann_vol
    print(f"FTSE Annual Return: {ftse_ann_ret*100:.2f}%")
    print(f"FTSE Annual Vol:    {ftse_ann_vol*100:.2f}%")
    print(f"FTSE Sharpe:        {ftse_sharpe:.3f}")
except Exception as e:
    print(f"FTSE download failed: {e}")
    ftse_returns = None
print()

# ============================================================
# EVALUATION FUNCTION
# ============================================================

def evaluate_portfolio(weights, return_matrix, model_name,
                       ftse_returns=None, risk_free_rate=0.05):
    p_ret    = return_matrix.dot(weights)
    ann_ret  = p_ret.mean() * 252
    ann_vol  = p_ret.std() * np.sqrt(252)
    sharpe   = (ann_ret - risk_free_rate) / ann_vol if ann_vol != 0 else 0

    # Sortino
    downside = p_ret[p_ret < 0]
    down_std = downside.std() * np.sqrt(252)
    sortino  = (ann_ret - risk_free_rate) / down_std if down_std != 0 else np.nan

    # VaR and Max Drawdown
    var_5    = float(np.percentile(p_ret, 5))
    cum      = (1 + p_ret).cumprod()
    mdd      = float(((cum - cum.cummax()) / cum.cummax()).min() * 100)

    # Beta and Alpha vs FTSE
    beta = alpha = np.nan
    if ftse_returns is not None:
        aligned = pd.concat(
            [p_ret, ftse_returns], axis=1, join="inner"
        ).dropna()
        aligned.columns = ["portfolio", "ftse"]
        if len(aligned) > 30:
            cov_mat = np.cov(aligned["portfolio"], aligned["ftse"])
            beta    = cov_mat[0, 1] / cov_mat[1, 1]
            alpha   = (ann_ret - risk_free_rate) - beta * (
                ftse_returns.mean() * 252 - risk_free_rate
            )
            alpha   = round(alpha * 100, 4)
            beta    = round(beta, 4)

    return {
        "Model":               model_name,
        "Annual_Return_%":     round(ann_ret * 100, 2),
        "Annual_Volatility_%": round(ann_vol * 100, 2),
        "Sharpe_Ratio":        round(sharpe, 3),
        "Sortino_Ratio":       round(sortino, 3) if not np.isnan(sortino) else None,
        "VaR_5%":              round(var_5, 4),
        "Max_Drawdown_%":      round(mdd, 2),
        "Beta":                beta if not np.isnan(beta) else None,
        "Alpha_%":             alpha if not np.isnan(alpha) else None,
    }, p_ret

# ============================================================
# MODEL 1 — EQUAL WEIGHT
# ============================================================

def run_equal_weight(return_matrix, ftse_returns=None, rf=0.05):
    n = len(return_matrix.columns)
    w = pd.Series(
        np.repeat(1/n, n), index=return_matrix.columns
    )
    ev, pr = evaluate_portfolio(
        w, return_matrix, "Equal Weight", ftse_returns, rf
    )
    return w, ev, pr

# ============================================================
# MODEL 2 — MEAN-VARIANCE OPTIMISATION
# ============================================================

def run_mvo(return_matrix, profile="Moderate", ftse_returns=None):
    p   = PROFILES[profile]
    ra  = p["risk_aversion"]
    rf  = p["risk_free_rate"]
    n   = len(return_matrix.columns)
    mu  = return_matrix.mean().values
    cov = return_matrix.cov().values

    def obj(w):
        return -(
            np.dot(w, mu) -
            0.5 * ra * np.dot(w.T, np.dot(cov, w))
        )

    res = minimize(
        obj, np.repeat(1/n, n),
        method="SLSQP",
        bounds=[(0, 1)] * n,
        constraints=[{
            "type": "eq",
            "fun":  lambda w: np.sum(w) - 1
        }]
    )
    w   = pd.Series(res.x, index=return_matrix.columns)
    ev, pr = evaluate_portfolio(
        w, return_matrix,
        f"Mean-Variance ({profile})",
        ftse_returns, rf
    )
    return w, ev, pr

# ============================================================
# MODEL 3 — MAX SHARPE
# ============================================================

def run_max_sharpe(return_matrix, profile="Moderate",
                   ftse_returns=None):
    p   = PROFILES[profile]
    rf  = p["risk_free_rate"]
    mu  = return_matrix.mean() * 252
    cov = return_matrix.cov() * 252
    ef  = EfficientFrontier(mu, cov, weight_bounds=(0, 1))
    w_d = ef.max_sharpe(risk_free_rate=rf)
    w   = pd.Series(w_d).reindex(
        return_matrix.columns
    ).fillna(0)
    ev, pr = evaluate_portfolio(
        w, return_matrix,
        f"Max Sharpe ({profile})",
        ftse_returns, rf
    )
    return w, ev, pr

# ============================================================
# MODEL 4 — MINIMUM VARIANCE
# ============================================================

def run_min_variance(return_matrix, profile="Moderate",
                     ftse_returns=None):
    p   = PROFILES[profile]
    rf  = p["risk_free_rate"]
    mu  = return_matrix.mean() * 252
    cov = return_matrix.cov() * 252
    ef  = EfficientFrontier(mu, cov, weight_bounds=(0, 1))
    ef.min_volatility()
    w_d = ef.clean_weights()
    w   = pd.Series(w_d).reindex(
        return_matrix.columns
    ).fillna(0)
    ev, pr = evaluate_portfolio(
        w, return_matrix,
        f"Min Variance ({profile})",
        ftse_returns, rf
    )
    return w, ev, pr

# ============================================================
# MODEL 5 — BLACK-LITTERMAN
# ============================================================

def run_black_litterman(return_matrix, profile="Moderate",
                        ftse_returns=None):
    p       = PROFILES[profile]
    rf      = p["risk_free_rate"]
    delta   = p["delta"]
    n       = len(return_matrix.columns)
    tickers = return_matrix.columns.tolist()
    mu      = return_matrix.mean() * 252
    cov     = return_matrix.cov() * 252
    mw      = pd.Series(np.repeat(1/n, n), index=tickers)
    prior   = black_litterman.market_implied_prior_returns(
        mw, delta, cov
    )
    bl = BlackLittermanModel(
        cov_matrix=cov, pi=prior,
        P=np.eye(n), Q=mu.values
    )
    try:
        ef  = EfficientFrontier(
            bl.bl_returns(), bl.bl_cov(),
            weight_bounds=(0, 1)
        )
        w_d = ef.max_sharpe(risk_free_rate=rf)
    except Exception:
        ef  = EfficientFrontier(
            bl.bl_returns(), bl.bl_cov(),
            weight_bounds=(0, 1), solver="SCS"
        )
        w_d = ef.max_sharpe(risk_free_rate=rf)
    w   = pd.Series(w_d).reindex(tickers).fillna(0)
    ev, pr = evaluate_portfolio(
        w, return_matrix,
        f"Black-Litterman ({profile})",
        ftse_returns, rf
    )
    return w, ev, pr

# ============================================================
# EFFICIENT FRONTIER
# ============================================================

def compute_frontier(return_matrix, n_points=80):
    mu  = return_matrix.mean() * 252
    cov = return_matrix.cov() * 252
    fv, fr = [], []
    for target in np.linspace(
        mu.min() * 1.01, mu.max() * 0.99, n_points
    ):
        try:
            ef = EfficientFrontier(mu, cov, weight_bounds=(0, 1))
            ef.efficient_return(target_return=target)
            r, v, _ = ef.portfolio_performance()
            fr.append(r * 100)
            fv.append(v * 100)
        except Exception:
            continue
    return fv, fr

# ============================================================
# REBALANCING ANALYSIS
# ============================================================

def run_rebalancing(return_matrix, model_fn, profile,
                    freq, ftse_returns=None):
    """
    Walk-forward rebalancing at given frequency.
    freq: 'BH' | 'D' | 'W' | 'M' | 'Y'
    """
    if freq == "BH":
        # Buy and Hold — optimise once on full history
        w, ev, pr = model_fn(
            return_matrix, profile, ftse_returns
        )
        ev["Rebalancing"] = "Buy and Hold"
        ev["Profile"]     = profile
        return ev, pr

    # Define rebalance dates
    dates = return_matrix.index
    if freq == "D":
        rebal_dates = dates
    elif freq == "W":
        rebal_dates = dates[dates.to_series().dt.dayofweek == 0]
    elif freq == "M":
        rebal_dates = dates[
            dates.to_series().dt.is_month_start |
            (dates.to_series().dt.month != dates.to_series().shift(1).dt.month)
        ]
    elif freq == "Y":
        rebal_dates = dates[dates.to_series().dt.is_year_start]
    else:
        rebal_dates = dates

    min_window = 60
    port_returns = []
    current_w    = None

    for i, date in enumerate(dates):
        if date in rebal_dates or current_w is None:
            hist = return_matrix.loc[:date]
            if len(hist) >= min_window:
                try:
                    w, _, _ = model_fn(hist, profile, None)
                    current_w = w
                except Exception:
                    if current_w is None:
                        n = len(return_matrix.columns)
                        current_w = pd.Series(
                            np.repeat(1/n, n),
                            index=return_matrix.columns
                        )

        if current_w is not None:
            day_ret = return_matrix.iloc[i].dot(current_w)
            port_returns.append(day_ret)

    pr  = pd.Series(port_returns, index=dates[:len(port_returns)])
    freq_labels = {
        "D": "Daily", "W": "Weekly",
        "M": "Monthly", "Y": "Yearly"
    }
    ev, _ = evaluate_portfolio(
        current_w, return_matrix,
        f"{model_fn.__name__} ({profile})",
        ftse_returns,
        PROFILES[profile]["risk_free_rate"]
    )
    ev["Rebalancing"] = freq_labels.get(freq, freq)
    ev["Profile"]     = profile
    return ev, pr

# ============================================================
# RUN ALL MODELS — MODERATE PROFILE (BASELINE)
# ============================================================

print("=" * 55)
print("RUNNING ALL MODELS — MODERATE PROFILE")
print("=" * 55)

results      = []
port_rets    = {}
weights_dict = {}
rf           = PROFILES["Moderate"]["risk_free_rate"]

model_fns = [
    ("Equal Weight",    run_equal_weight,    False),
    ("Mean-Variance",   run_mvo,             True),
    ("Max Sharpe",      run_max_sharpe,      True),
    ("Min Variance",    run_min_variance,    True),
    ("Black-Litterman", run_black_litterman, True),
]

for name, fn, uses_profile in model_fns:
    print(f"Running {name}...")
    try:
        if uses_profile:
            w, ev, pr = fn(
                return_matrix, "Moderate", ftse_returns
            )
        else:
            w, ev, pr = fn(return_matrix, ftse_returns, rf)
        ev["Profile"]     = "Moderate"
        ev["Rebalancing"] = "Buy and Hold"
        results.append(ev)
        port_rets[name]    = pr
        weights_dict[name] = w
        print(f"  Sharpe: {ev['Sharpe_Ratio']} | "
              f"Return: {ev['Annual_Return_%']}% | "
              f"Vol: {ev['Annual_Volatility_%']}%")
    except Exception as e:
        print(f"  ERROR: {e}")

master_df = pd.DataFrame(results)
print()
print("MASTER RESULTS TABLE:")
print(master_df[[
    "Model", "Annual_Return_%", "Annual_Volatility_%",
    "Sharpe_Ratio", "Sortino_Ratio", "Max_Drawdown_%",
    "Beta", "Alpha_%"
]].to_string(index=False))

# ============================================================
# FTSE BENCHMARK ROW
# ============================================================

if ftse_returns is not None:
    ftse_ev = {
        "Model":               "FTSE 100 Benchmark",
        "Annual_Return_%":     round(ftse_ann_ret * 100, 2),
        "Annual_Volatility_%": round(ftse_ann_vol * 100, 2),
        "Sharpe_Ratio":        round(ftse_sharpe, 3),
        "Sortino_Ratio":       None,
        "VaR_5%":              None,
        "Max_Drawdown_%":      None,
        "Beta":                1.0,
        "Alpha_%":             0.0,
        "Profile":             "Benchmark",
        "Rebalancing":         "N/A"
    }
    master_df = pd.concat(
        [master_df, pd.DataFrame([ftse_ev])],
        ignore_index=True
    )

master_df.to_csv(
    os.path.join(OUTDIR, "master_results.csv"), index=False
)
print(f"\nMaster results saved.")

# ============================================================
# SAVE CUMULATIVE RETURNS
# ============================================================

cum_df = pd.DataFrame(
    {name: (1 + pr).cumprod()
     for name, pr in port_rets.items()}
)
if ftse_returns is not None:
    ftse_aligned = ftse_returns.reindex(
        return_matrix.index, method="ffill"
    ).dropna()
    cum_df["FTSE 100"] = (1 + ftse_aligned).cumprod()

cum_df.to_csv(os.path.join(OUTDIR, "cumulative_returns.csv"))
print("Cumulative returns saved.")

# ============================================================
# SAVE PORTFOLIO WEIGHTS
# ============================================================

weights_df = pd.DataFrame(weights_dict)
weights_df.to_csv(
    os.path.join(OUTDIR, "portfolio_weights.csv")
)
print("Portfolio weights saved.")

# ============================================================
# SAVE EFFICIENT FRONTIER
# ============================================================

print("\nComputing efficient frontier (takes ~1 minute)...")
fv, fr = compute_frontier(return_matrix)
frontier_df = pd.DataFrame({"Vol_%": fv, "Return_%": fr})
frontier_df.to_csv(
    os.path.join(OUTDIR, "efficient_frontier.csv"), index=False
)
print(f"Efficient frontier saved: {len(frontier_df)} points")

# ============================================================
# INVESTOR PROFILE ANALYSIS
# ============================================================

print()
print("=" * 55)
print("INVESTOR PROFILE ANALYSIS")
print("=" * 55)

profile_results  = []
profile_cum_rets = {}

profile_model_fns = [
    ("Mean-Variance",   run_mvo),
    ("Max Sharpe",      run_max_sharpe),
    ("Min Variance",    run_min_variance),
    ("Black-Litterman", run_black_litterman),
]

for profile in ["Aggressive", "Moderate", "Conservative"]:
    for name, fn in profile_model_fns:
        print(f"  {profile} | {name}...")
        try:
            w, ev, pr = fn(
                return_matrix, profile, ftse_returns
            )
            ev["Profile"]     = profile
            ev["Rebalancing"] = "Buy and Hold"
            profile_results.append(ev)
            profile_cum_rets[f"{name}_{profile}"] = pr
        except Exception as e:
            print(f"    ERROR: {e}")

profile_df = pd.DataFrame(profile_results)
profile_df.to_csv(
    os.path.join(OUTDIR, "profile_results.csv"), index=False
)
print(f"\nProfile analysis saved: {len(profile_df)} results")

# ── Save profile-specific Max Sharpe weights so monte_carlo.py
#    can run genuinely different simulations per investor profile
profile_weights_dict = {}
for profile in ["Aggressive", "Moderate", "Conservative"]:
    try:
        w_profile, _, _ = run_max_sharpe(
            return_matrix, profile, ftse_returns
        )
        profile_weights_dict[f"Max Sharpe ({profile})"] = w_profile
    except Exception as e:
        print(f"  WARNING: Could not compute Max Sharpe weights "
              f"for {profile}: {e}")

if profile_weights_dict:
    profile_weights_df = pd.DataFrame(profile_weights_dict)
    profile_weights_df.to_csv(
        os.path.join(OUTDIR, "profile_weights.csv")
    )
    print("Profile weights saved: profile_weights.csv")

# Winner
if not profile_df.empty:
    best = profile_df.loc[profile_df["Sharpe_Ratio"].idxmax()]
    print(f"\nBest overall: {best['Model']} ({best['Profile']})")
    print(f"  Sharpe: {best['Sharpe_Ratio']} | "
          f"Return: {best['Annual_Return_%']}% | "
          f"Vol: {best['Annual_Volatility_%']}%")

# ============================================================
# REBALANCING ANALYSIS
# ============================================================

print()
print("=" * 55)
print("REBALANCING ANALYSIS")
print("=" * 55)
print("Testing Buy and Hold, Weekly, Monthly, Yearly...")
print("(Daily skipped for speed — can be added later)")

rebal_results  = []
rebal_cum_rets = {}

rebal_model_fns = [
    ("MVO",   run_mvo),
    ("MaxSharpe", run_max_sharpe),
    ("BL",    run_black_litterman),
]

for name, fn in rebal_model_fns:
    for freq in ["BH", "W", "M", "Y"]:
        label = {
            "BH": "Buy and Hold",
            "W":  "Weekly",
            "M":  "Monthly",
            "Y":  "Yearly"
        }[freq]
        print(f"  {name} | {label}...")
        try:
            ev, pr = run_rebalancing(
                return_matrix, fn,
                "Moderate", freq, ftse_returns
            )
            ev["Model_Name"]  = name
            rebal_results.append(ev)
            rebal_cum_rets[f"{name}_{label}"] = pr
        except Exception as e:
            print(f"    ERROR: {e}")

rebal_df = pd.DataFrame(rebal_results)
rebal_df.to_csv(
    os.path.join(OUTDIR, "rebalancing_results.csv"), index=False
)
print(f"\nRebalancing results saved: {len(rebal_df)} results")

if not rebal_df.empty:
    best_reb = rebal_df.loc[rebal_df["Sharpe_Ratio"].idxmax()]
    print(f"Best rebalancing strategy: "
          f"{best_reb.get('Model_Name','?')} | "
          f"{best_reb.get('Rebalancing','?')} | "
          f"Sharpe {best_reb['Sharpe_Ratio']}")

# ============================================================
# SAVE MODEL SCORES JSON
# ============================================================

scores = {
    "best_model":            str(master_df.loc[
        master_df["Sharpe_Ratio"].idxmax(), "Model"
    ]) if not master_df.empty else "",
    "best_sharpe":           float(master_df["Sharpe_Ratio"].max())
                             if not master_df.empty else 0,
    "ftse_annual_return_%":  round(float(ftse_ann_ret) * 100, 2)
                             if ftse_returns is not None else None,
    "ftse_sharpe":           round(float(ftse_sharpe), 3)
                             if ftse_returns is not None else None,
    "n_tickers":             len(tickers),
    "training_start":        str(return_matrix.index[0].date()),
    "training_end":          str(return_matrix.index[-1].date()),
}

with open(os.path.join(OUTDIR, "model_scores.json"), "w") as f:
    json.dump(scores, f, indent=2)
print("\nModel scores saved.")

# ============================================================
# FINAL SUMMARY
# ============================================================

print()
print("=" * 55)
print("SPRINT 2 PORTFOLIO MODELS COMPLETE")
print("=" * 55)
print(f"Output folder: {OUTDIR}")
print()
print("Files saved:")
files = [
    "master_results.csv",
    "cumulative_returns.csv",
    "portfolio_weights.csv",
    "profile_weights.csv",
    "efficient_frontier.csv",
    "profile_results.csv",
    "rebalancing_results.csv",
    "ftse_benchmark.csv",
    "model_scores.json",
]
for f in files:
    path = os.path.join(OUTDIR, f)
    exists = "OK" if os.path.exists(path) else "MISSING"
    print(f"  {exists}  {f}")

print()
print("Next step: python sprint2/ml_models.py")
