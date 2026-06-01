import os
import pandas as pd
from prophet import Prophet
import matplotlib.pyplot as plt

# ====================== PATHS ======================
ROOT = r"C:\Users\rubso\OneDrive\Desktop\mscproject\PortfolioPilot"
CLEAN_FILE = os.path.join(ROOT, "portfolio_data", "daily", "cleaned_outputs", "daily_cleaned_preprocessed.csv")
OUTDIR = os.path.join(ROOT, "portfolio_data", "sprint2_outputs")
os.makedirs(OUTDIR, exist_ok=True)

# ====================== LOAD CURRENT MAX SHARPE ======================
weights_file = os.path.join(OUTDIR, "portfolio_weights.csv")
weights_df = pd.read_csv(weights_file)

max_sharpe = weights_df[['Unnamed: 0', 'Max Sharpe']].copy()
max_sharpe = max_sharpe.rename(columns={'Unnamed: 0': 'Ticker', 'Max Sharpe': 'Weight'})

# Lower threshold to include MCB.L (0.9%)
portfolio = max_sharpe[max_sharpe['Weight'] > 0.005].reset_index(drop=True)

print(f"✅ Max Sharpe Portfolio: {len(portfolio)} stocks (including small positions)")
print(portfolio)

# ====================== LOAD DATA & RUN PROPHET ======================
full_data = pd.read_csv(CLEAN_FILE)
full_data['Date'] = pd.to_datetime(full_data['Date'])

def run_prophet_on_ticker(ticker):
    try:
        df = full_data[full_data['Ticker'] == ticker].copy()
        if len(df) < 100:
            return None
        df = df[['Date', 'Close']].rename(columns={'Date': 'ds', 'Close': 'y'})
        
        model = Prophet(yearly_seasonality=True, weekly_seasonality=False, daily_seasonality=False)
        model.fit(df)
        future = model.make_future_dataframe(periods=30, freq='B')
        forecast = model.predict(future)
        
        latest = forecast.iloc[-1]
        current_price = df['y'].iloc[-1]
        predicted_return = (latest['yhat'] / current_price - 1) * 100
        
        return {'Ticker': ticker, 'Predicted_30d_%': round(predicted_return, 2)}
    except:
        return None

print("\nRunning Prophet forecast...")
results = [run_prophet_on_ticker(t) for t in portfolio['Ticker']]
prophet_df = pd.DataFrame([r for r in results if r is not None])
prophet_df = prophet_df.sort_values('Predicted_30d_%', ascending=False)

print("\n🔥 FINAL MAX SHARPE + PROPHET FORECAST")
print(prophet_df)

# ====================== CHART ======================
plt.figure(figsize=(12, 8))
colors = ['green' if x >= 0 else 'red' for x in prophet_df['Predicted_30d_%']]

bars = plt.barh(prophet_df['Ticker'], prophet_df['Predicted_30d_%'], color=colors)

for bar in bars:
    width = bar.get_width()
    plt.text(width + 0.5 if width >= 0 else width - 4, 
             bar.get_y() + bar.get_height()/2, 
             f"{width:.1f}%", va='center', fontsize=11, fontweight='bold')

plt.title('Max Sharpe Portfolio - Prophet 30-Day Forecast\n(As of Latest Data)', fontsize=14, fontweight='bold')
plt.xlabel('Predicted 30-Day Return (%)', fontsize=12)
plt.grid(axis='x', alpha=0.3)
plt.axvline(x=0, color='black', linestyle='--', alpha=0.5)
plt.tight_layout()

chart_path = os.path.join(OUTDIR, "max_sharpe_prophet_forecast.png")
plt.savefig(chart_path, dpi=300, bbox_inches='tight')
plt.show()

print(f"\n✅ Chart saved: {chart_path}")