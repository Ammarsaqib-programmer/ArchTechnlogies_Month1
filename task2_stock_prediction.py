# ============================================================
# Task 2: Stock Price Prediction
# Arch Technologies - Data Science Internship (Month 1)
# ============================================================

import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# ── 1. LOAD DATA ─────────────────────────────────────────────
# To use real stock data via yfinance:
#   pip install yfinance
#   import yfinance as yf
#   df = yf.download('AAPL', start='2020-01-01', end='2022-01-01')
#   df.reset_index(inplace=True)

np.random.seed(42)
n = 500
dates  = pd.date_range('2020-01-01', periods=n, freq='B')
prices = [150.0]
for _ in range(n - 1):
    prices.append(prices[-1] * (1 + np.random.normal(0.0005, 0.02)))
prices = np.array(prices)

df = pd.DataFrame({
    'Date'  : dates,
    'Open'  : prices * np.random.uniform(0.995, 1.005, n),
    'High'  : prices * np.random.uniform(1.005, 1.020, n),
    'Low'   : prices * np.random.uniform(0.980, 0.995, n),
    'Close' : prices,
    'Volume': np.random.randint(1_000_000, 5_000_000, n)
})

print("=" * 50)
print("STOCK DATASET OVERVIEW")
print("=" * 50)
print(df.head())
print(f"\nShape : {df.shape}")
print(f"Date range: {df['Date'].min().date()} → {df['Date'].max().date()}")
print(f"Price range: ${df['Close'].min():.2f} – ${df['Close'].max():.2f}")

# ── 2. FEATURE ENGINEERING ───────────────────────────────────
df['MA5']         = df['Close'].rolling(5).mean()
df['MA20']        = df['Close'].rolling(20).mean()
df['Daily_Return'] = df['Close'].pct_change()
df['Price_Range'] = df['High'] - df['Low']
df['Target']      = df['Close'].shift(-1)   # next day's close

df.dropna(inplace=True)
df.reset_index(drop=True, inplace=True)

print(f"\nAfter feature engineering — shape: {df.shape}")

# ── 3. EDA PLOTS ─────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('Stock Price EDA', fontsize=13, fontweight='bold')

axes[0].plot(df['Date'], df['Close'],  color='blue',   linewidth=1,   label='Close')
axes[0].plot(df['Date'], df['MA5'],    color='orange',  linewidth=1,   label='MA5')
axes[0].plot(df['Date'], df['MA20'],   color='red',     linewidth=1,   label='MA20')
axes[0].set_title('Price with Moving Averages')
axes[0].set_xlabel('Date')
axes[0].set_ylabel('Price ($)')
axes[0].legend()
axes[0].tick_params(axis='x', rotation=45)

axes[1].hist(df['Daily_Return'], bins=50, color='steelblue', alpha=0.7, edgecolor='white')
axes[1].axvline(0, color='red', linestyle='--')
axes[1].set_title('Daily Returns Distribution')
axes[1].set_xlabel('Daily Return')
axes[1].set_ylabel('Frequency')

plt.tight_layout()
plt.savefig('stock_eda.png', dpi=120, bbox_inches='tight')
plt.show()
print("\n[Saved] stock_eda.png")

# ── 4. TRAIN / TEST SPLIT (chronological) ────────────────────
FEATURES = ['Open','High','Low','Close','Volume','MA5','MA20','Daily_Return','Price_Range']

X = df[FEATURES].values
y = df['Target'].values

split   = int(len(X) * 0.8)
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

print(f"\nTrain samples : {len(X_train)}")
print(f"Test  samples : {len(X_test)}")

# ── 5. TRAIN MODEL ───────────────────────────────────────────
model = LinearRegression()
model.fit(X_train, y_train)
predictions = model.predict(X_test)

# ── 6. EVALUATION ────────────────────────────────────────────
rmse = np.sqrt(mean_squared_error(y_test, predictions))
mae  = mean_absolute_error(y_test, predictions)
r2   = r2_score(y_test, predictions)
mape = np.mean(np.abs((y_test - predictions) / y_test)) * 100

print("\n" + "=" * 50)
print("MODEL RESULTS — Linear Regression")
print("=" * 50)
print(f"RMSE (Root Mean Squared Error) : ${rmse:.4f}")
print(f"MAE  (Mean Absolute Error)     : ${mae:.4f}")
print(f"R²   Score                     : {r2:.4f}")
print(f"MAPE (Mean Abs % Error)        : {mape:.4f}%")

# ── 7. RESULT PLOTS ──────────────────────────────────────────
test_dates = df['Date'].iloc[split:].values

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('Stock Price Prediction — Results', fontsize=13, fontweight='bold')

# Actual vs Predicted (first 60 days of test set)
axes[0].plot(test_dates[:60], y_test[:60],    label='Actual',    color='blue',   linewidth=1.5)
axes[0].plot(test_dates[:60], predictions[:60], label='Predicted', color='orange', linewidth=1.5, linestyle='--')
axes[0].set_title('Actual vs Predicted (Test Set)')
axes[0].set_xlabel('Date')
axes[0].set_ylabel('Price ($)')
axes[0].legend()
axes[0].tick_params(axis='x', rotation=45)

# Scatter plot
mn = min(y_test.min(), predictions.min())
mx = max(y_test.max(), predictions.max())
axes[1].scatter(y_test, predictions, alpha=0.4, color='steelblue', s=15)
axes[1].plot([mn, mx], [mn, mx], 'r--', linewidth=2, label='Perfect Prediction')
axes[1].set_title('Actual vs Predicted — Scatter')
axes[1].set_xlabel('Actual Price ($)')
axes[1].set_ylabel('Predicted Price ($)')
axes[1].legend()

plt.tight_layout()
plt.savefig('stock_results.png', dpi=120, bbox_inches='tight')
plt.show()
print("[Saved] stock_results.png")
