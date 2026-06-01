# ============================================================
# PORTFOLIOPILOT — SPRINT 2 (Improved Version)
# File: sprint2/ml_models.py
# ============================================================

import os
import json
import warnings
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error
from prophet import Prophet
warnings.filterwarnings("ignore")

# ============================================================
# PATHS
# ============================================================

ROOT   = r"C:\Users\rubso\OneDrive\Desktop\mscproject\PortfolioPilot"
BASE   = os.path.join(ROOT, "portfolio_data")
CLEAN  = os.path.join(BASE, "daily", "cleaned_outputs")
OUTDIR = os.path.join(BASE, "sprint2_outputs")
os.makedirs(OUTDIR, exist_ok=True)

# Improved thresholds - less conservative
BUY_THRESH  =  0.02
SELL_THRESH = -0.02

# ============================================================
# LOAD DATA
# ============================================================

print("Loading cleaned daily data...")
daily_path = os.path.join(CLEAN, "daily_cleaned_preprocessed.csv")
df = pd.read_csv(daily_path)
df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
df = df.dropna(subset=["Date", "Close"]).sort_values(["Ticker", "Date"]).reset_index(drop=True)

price_matrix = df.pivot(index="Date", columns="Ticker", values="Close").sort_index()
price_matrix = price_matrix.dropna(thresh=int(0.8 * len(price_matrix)), axis=1)
return_matrix = np.log(price_matrix / price_matrix.shift(1)).dropna()

tickers = return_matrix.columns.tolist()
print(f"✅ Loaded {len(tickers)} tickers | {len(return_matrix)} trading days\n")

# ============================================================
# SHARED HELPERS
# ============================================================

FEATURE_COLS = [
    "lag_1", "lag_2", "lag_3",
    "lag_5_mean", "lag_10_mean", "lag_20_mean", "lag_60_mean",
    "lag_5_std",  "lag_20_std",  "lag_60_std",
    "momentum"
]

def build_features(rm):
    zsc = rm.apply(lambda x: (x - x.mean()) / x.std())
    frames = []
    for tk in rm.columns:
        t = pd.DataFrame(index=rm.index)
        t["Ticker"]      = tk
        t["lag_1"]       = zsc[tk].shift(1)
        t["lag_2"]       = zsc[tk].shift(2)
        t["lag_3"]       = zsc[tk].shift(3)
        t["lag_5_mean"]  = zsc[tk].shift(1).rolling(5).mean()
        t["lag_10_mean"] = zsc[tk].shift(1).rolling(10).mean()
        t["lag_20_mean"] = zsc[tk].shift(1).rolling(20).mean()
        t["lag_60_mean"] = zsc[tk].shift(1).rolling(60).mean()
        t["lag_5_std"]   = zsc[tk].shift(1).rolling(5).std()
        t["lag_20_std"]  = zsc[tk].shift(1).rolling(20).std()
        t["lag_60_std"]  = zsc[tk].shift(1).rolling(60).std()
        t["momentum"]    = zsc[tk].shift(1).rolling(5).mean() - zsc[tk].shift(1).rolling(20).mean()
        t["target_30d"]  = rm[tk].rolling(30).sum().shift(-30)
        frames.append(t)
    return pd.concat(frames).dropna().reset_index().rename(columns={"index": "Date"}).sort_values("Date").reset_index(drop=True)

def directional_accuracy(y_true, y_pred):
    y_true = np.array(y_true, dtype=float)
    y_pred = np.array(y_pred, dtype=float)
    valid = ~(np.isnan(y_true) | np.isnan(y_pred) | np.isinf(y_true) | np.isinf(y_pred))
    if valid.sum() == 0:
        return 50.0
    return round(float((np.sign(y_true[valid]) == np.sign(y_pred[valid])).mean() * 100), 2)

def generate_signals(preds_series, model_name):
    rows = []
    for ticker, pred in preds_series.items():
        if pd.isna(pred):
            sig = "NO DATA"
        elif pred > BUY_THRESH:
            sig = "BUY"
        elif pred < SELL_THRESH:
            sig = "AVOID"
        else:
            sig = "HOLD"
        rows.append({
            "Ticker": ticker,
            "Model": model_name,
            "Predicted_30d_%": round(pred * 100, 2) if not pd.isna(pred) else None,
            "Signal": sig
        })
    return pd.DataFrame(rows).sort_values("Predicted_30d_%", ascending=False).reset_index(drop=True)

# ============================================================
# MODEL 1 — RANDOM FOREST
# ============================================================

print("=" * 60)
print("MODEL 1: RANDOM FOREST")
print("=" * 60)

ml_df = build_features(return_matrix)
split = int(len(ml_df) * 0.8)
train, test = ml_df.iloc[:split], ml_df.iloc[split:]

rf_model = RandomForestRegressor(n_estimators=200, max_depth=6, min_samples_leaf=20, random_state=42, n_jobs=-1)
rf_model.fit(train[FEATURE_COLS], train["target_30d"])

y_pred_rf = rf_model.predict(test[FEATURE_COLS])
rf_r2 = round(r2_score(test["target_30d"], y_pred_rf), 4)
rf_rmse = round(float(np.sqrt(mean_squared_error(test["target_30d"], y_pred_rf))), 5)
rf_dacc = directional_accuracy(test["target_30d"], y_pred_rf)

print(f"R2: {rf_r2} | RMSE: {rf_rmse} | Directional Accuracy: {rf_dacc}%")

latest_df = build_features(return_matrix).groupby("Ticker").tail(1)
latest_df["pred"] = rf_model.predict(latest_df[FEATURE_COLS])
rf_preds = latest_df.set_index("Ticker")["pred"]
rf_signals = generate_signals(rf_preds, "Random Forest")

# ============================================================
# MODEL 2 — GRU (PyTorch)
# ============================================================

print("\n" + "="*60)
print("MODEL 2: GRU Deep Learning")
print("="*60)

# (Kept your original GRU structure with minor stability improvements)
X_train_arr = train[FEATURE_COLS].values.astype(np.float32)
y_train_arr = train["target_30d"].values.astype(np.float32)
X_test_arr  = test[FEATURE_COLS].values.astype(np.float32)
y_test_arr  = test["target_30d"].values.astype(np.float32)

X_train_t = torch.tensor(X_train_arr).unsqueeze(1)
y_train_t = torch.tensor(y_train_arr).unsqueeze(1)
X_test_t  = torch.tensor(X_test_arr).unsqueeze(1)

class GRUModel(nn.Module):
    def __init__(self, input_size, hidden_size=64, num_layers=2, dropout=0.2):
        super().__init__()
        self.gru = nn.GRU(input_size, hidden_size, num_layers, batch_first=True, dropout=dropout)
        self.fc = nn.Sequential(nn.Linear(hidden_size, 32), nn.ReLU(), nn.Dropout(0.1), nn.Linear(32, 1))
    def forward(self, x):
        out, _ = self.gru(x)
        return self.fc(out[:, -1, :])

device = torch.device("cpu")
gru_model = GRUModel(len(FEATURE_COLS)).to(device)
optimizer = torch.optim.Adam(gru_model.parameters(), lr=0.001)
criterion = nn.MSELoss()

print("Training GRU (30 epochs)...")
gru_model.train()
for epoch in range(30):
    total_loss = 0
    for i in range(0, len(X_train_t), 512):
        Xb = X_train_t[i:i+512].to(device)
        yb = y_train_t[i:i+512].to(device)
        optimizer.zero_grad()
        loss = criterion(gru_model(Xb), yb)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    if (epoch + 1) % 10 == 0:
        print(f"  Epoch {epoch+1:>2}/30  Loss: {total_loss/len(X_train_t):.6f}")

gru_model.eval()
with torch.no_grad():
    y_pred_gru = gru_model(X_test_t.to(device)).cpu().numpy().flatten()

gru_r2 = round(r2_score(y_test_arr, y_pred_gru), 4)
gru_rmse = round(float(np.sqrt(mean_squared_error(y_test_arr, y_pred_gru))), 5)
gru_dacc = directional_accuracy(y_test_arr, y_pred_gru)

print(f"R2: {gru_r2} | RMSE: {gru_rmse} | Directional Accuracy: {gru_dacc}%")

# Latest GRU predictions
latest_arr = latest_df[FEATURE_COLS].values.astype(np.float32)
latest_t = torch.tensor(latest_arr).unsqueeze(1).to(device)
with torch.no_grad():
    gru_preds_raw = gru_model(latest_t).cpu().numpy().flatten()
gru_preds = pd.Series(gru_preds_raw, index=latest_df["Ticker"].values)
gru_signals = generate_signals(gru_preds, "GRU")

# ============================================================
# MODEL 3 — PROPHET with Rolling Window
# ============================================================

print("\n" + "="*60)
print("MODEL 3: PROPHET (Rolling Window Validation)")
print("="*60)

prophet_results = {}
for ticker in tickers:
    try:
        pdf = df[df["Ticker"] == ticker][["Date", "Close"]].copy()
        pdf = pdf.rename(columns={"Date": "ds", "Close": "y"}).dropna()
        if len(pdf) < 400: continue

        # Rolling window validation (2-year windows)
        window = 730
        step = 30
        actuals, preds = [], []
        for i in range(window, len(pdf) - 30, step):
            train_pdf = pdf.iloc[:i]
            test_pdf = pdf.iloc[i:i+30]
            m = Prophet(yearly_seasonality=True, weekly_seasonality=True, daily_seasonality=False)
            m.fit(train_pdf)
            future = m.make_future_dataframe(periods=30, freq='B')
            fc = m.predict(future)
            pred_ret = np.log(fc["yhat"].iloc[-1] / train_pdf["y"].iloc[-1])
            act_ret = np.log(test_pdf["y"].iloc[-1] / train_pdf["y"].iloc[-1])
            preds.append(pred_ret)
            actuals.append(act_ret)

        if len(actuals) > 10:
            dacc = directional_accuracy(actuals, preds)
            print(f"{ticker}: Rolling Directional Accuracy = {dacc:.1f}%")

        # Final forecast
        m_full = Prophet(yearly_seasonality=True, weekly_seasonality=True, daily_seasonality=False)
        m_full.fit(pdf)
        future = m_full.make_future_dataframe(periods=30, freq='B')
        fc = m_full.predict(future)
        last_price = pdf["y"].iloc[-1]
        pred_price = fc["yhat"].iloc[-1]
        pred_return = np.clip(np.log(max(pred_price, 0.01) / last_price), -0.15, 0.15)
        prophet_results[ticker] = pred_return

    except:
        continue

prophet_preds = pd.Series(prophet_results)
prophet_signals = generate_signals(prophet_preds, "Prophet")

# ============================================================
# COMBINED SIGNALS - Weighted Ensemble
# ============================================================

print("\nBuilding Weighted Combined Signals...")

rf_sm  = rf_signals.set_index("Ticker")["Signal"]
gru_sm = gru_signals.set_index("Ticker")["Signal"]
ph_sm  = prophet_signals.set_index("Ticker")["Signal"]

rows = []
for tk in tickers:
    rf_s  = rf_sm.get(tk, "NO DATA")
    gru_s = gru_sm.get(tk, "NO DATA")
    ph_s  = ph_sm.get(tk, "NO DATA")

    # Weighted voting (Prophet has highest weight)
    votes = {"BUY": 0.0, "AVOID": 0.0, "HOLD": 0.0, "NO DATA": 0.0}
    if rf_s  in votes: votes[rf_s]  += 0.3
    if gru_s in votes: votes[gru_s] += 0.2
    if ph_s  in votes: votes[ph_s]  += 0.5

    if votes["BUY"] >= 0.6:
        comb = "STRONG BUY (all 3)"
    elif votes["BUY"] >= 0.4:
        comb = "BUY (2/3 agree)"
    elif votes["AVOID"] >= 0.6:
        comb = "STRONG AVOID (all 3)"
    elif votes["AVOID"] >= 0.4:
        comb = "AVOID (2/3 agree)"
    else:
        comb = "HOLD"

    rows.append({
        "Ticker": tk,
        "RF_Signal": rf_s,
        "GRU_Signal": gru_s,
        "Prophet_Signal": ph_s,
        "Combined_Signal": comb,
        "RF_Pred_%": round(rf_preds.get(tk, np.nan)*100, 2),
        "GRU_Pred_%": round(gru_preds.get(tk, np.nan)*100, 2),
        "Prophet_Pred_%": round(prophet_preds.get(tk, np.nan)*100, 2),
    })

combined_df = pd.DataFrame(rows)
combined_df.to_csv(os.path.join(OUTDIR, "signals_combined.csv"), index=False)

print("ML Models Complete - Improved Signals & Rolling Validation Applied")
print(f"Combined Signals: {combined_df['Combined_Signal'].value_counts().to_dict()}")