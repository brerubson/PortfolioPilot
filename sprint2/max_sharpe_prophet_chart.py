import pandas as pd
import matplotlib.pyplot as plt
import os

# ====================== DATA ======================
data = {
    'Ticker': ['RKH.L', 'III.L', 'BA.L', 'BAB.L', 'CNA.L', 'RR.L', 'TSCO.L', 'SGE.L', 'STAN.L'],
    'Predicted_30d_%': [34.22, 22.93, 13.37, 12.39, 9.54, 7.78, 4.06, -0.96, -1.78]
}

df = pd.DataFrame(data)
df = df.sort_values('Predicted_30d_%', ascending=True)  # for nice horizontal bars

# ====================== CHART ======================
plt.figure(figsize=(10, 6))
colors = ['red' if x < 0 else 'green' for x in df['Predicted_30d_%']]

bars = plt.barh(df['Ticker'], df['Predicted_30d_%'], color=colors)

# Add labels on bars
for bar in bars:
    width = bar.get_width()
    plt.text(width + 0.5 if width > 0 else width - 2, 
             bar.get_y() + bar.get_height()/2, 
             f"{width:.1f}%", 
             va='center', fontsize=11, fontweight='bold')

plt.title('Max Sharpe Portfolio - Prophet 30-Day Forecast\n(As of 11 May 2026)', 
          fontsize=14, fontweight='bold', pad=20)
plt.xlabel('Predicted 30-Day Return (%)', fontsize=12)
plt.grid(axis='x', alpha=0.3)

# Highlight positive vs negative
plt.axvline(x=0, color='black', linestyle='--', alpha=0.5)

plt.tight_layout()
plt.savefig('max_sharpe_prophet_forecast.png', dpi=300, bbox_inches='tight')
plt.show()

print("✅ Chart saved as 'max_sharpe_prophet_forecast.png'")