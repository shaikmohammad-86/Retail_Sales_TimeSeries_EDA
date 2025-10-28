import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.holtwinters import SimpleExpSmoothing
from statsmodels.tsa.stattools import adfuller
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

# Load dataset
df = pd.read_csv("dataset.csv")
df.columns = [c.strip() for c in df.columns]
date_col = next((c for c in df.columns if 'date' in c.lower() or 'month' in c.lower()), df.columns[0])
sales_col = next((c for c in df.columns if 'sales' in c.lower()), df.columns[1])

df[date_col] = pd.to_datetime(df[date_col], errors='coerce')
df = df.sort_values(by=date_col)
ts = df.set_index(date_col)[sales_col].asfreq('MS').astype(float)

# STEP 1: Visualizing the Time Series
plt.figure(figsize=(10,4)); plt.plot(ts, lw=2)
plt.title("Sales vs Date"); plt.xlabel("Date"); plt.ylabel("Sales"); plt.grid(); plt.show()

df['Month'] = df[date_col].dt.month_name().str.slice(0,3)
months = ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec']
df['Month'] = pd.Categorical(df['Month'], categories=months, ordered=True)
plt.figure(figsize=(10,5)); df.boxplot(column=sales_col, by='Month', grid=False)
plt.title("Sales by Month (Boxplot)"); plt.suptitle(""); plt.xlabel("Month"); plt.ylabel("Sales"); plt.show()

# STEP 2: Spotting Patterns 
rolling_mean = ts.rolling(12).mean()
plt.figure(figsize=(10,4))
plt.plot(ts, alpha=0.6, label='Original'); plt.plot(rolling_mean, 'r', label='12-Month Mean')
plt.title("Trend Detection using Rolling Mean"); plt.legend(); plt.grid(); plt.show()

monthly_avg = df.groupby('Month')[sales_col].mean()
plt.figure(figsize=(8,4)); plt.plot(monthly_avg, marker='o', color='purple')
plt.title("Average Monthly Sales (Seasonality)"); plt.grid(); plt.show()

df['Pct_Change'] = ts.pct_change()*100
plt.figure(figsize=(10,4)); plt.plot(df[date_col], df['Pct_Change'], color='orange')
plt.title("Monthly % Change (Irregularity)"); plt.axhline(0, color='gray', ls='--'); plt.grid(); plt.show()

# STEP 3: Time Series Decomposition 
decomp = seasonal_decompose(ts.dropna(), model='additive', period=12)
decomp.plot(); plt.suptitle("Time Series Decomposition"); plt.tight_layout(); plt.show()

# STEP 4: Moving Average Smoothing
plt.figure(figsize=(10,4))
for w in [3,6,12]:
    plt.plot(ts.rolling(w).mean(), label=f'MA({w})')
plt.plot(ts, color='gray', alpha=0.4, label='Original')
plt.title("Moving Average Smoothing"); plt.legend(); plt.show()

# STEP 5: Exponential Smoothing 
plt.figure(figsize=(10,4))
for a in [0.2,0.5,0.8]:
    model = SimpleExpSmoothing(ts.dropna()).fit(smoothing_level=a, optimized=False)
    plt.plot(model.fittedvalues, label=f'Alpha={a}')
plt.plot(ts, color='gray', alpha=0.4, label='Original')
plt.title("Exponential Smoothing (Simple)"); plt.legend(); plt.show()

# STEP 6: Check Stationarity 
roll_mean, roll_std = ts.rolling(12).mean(), ts.rolling(12).std()
plt.figure(figsize=(10,4))
plt.plot(ts, label='Original'); plt.plot(roll_mean, label='Rolling Mean')
plt.plot(roll_std, label='Rolling Std'); plt.legend(); plt.title("Rolling Mean & Std"); plt.show()

adf_stat, pval, lags, obs, crit, *_ = adfuller(ts.dropna(), autolag='AIC')
print(f"ADF Statistic: {adf_stat:.4f}, p-value: {pval:.5f}")
print("→ Non-stationary" if pval > 0.05 else "→ Stationary")

# STEP 7: Differencing 
ts_diff1 = ts.diff().dropna(); ts_diff12 = ts.diff(12).dropna()
plt.figure(figsize=(10,4)); plt.plot(ts_diff1); plt.title("First Difference (t - t-1)"); plt.show()
plt.figure(figsize=(10,4)); plt.plot(ts_diff12); plt.title("Seasonal Difference (t - t-12)"); plt.show()

# STEP 8: Correlation & Lag Analysis 
plot_acf(ts.dropna(), lags=36, zero=False); plt.title("ACF (Original Series)"); plt.show()
plot_pacf(ts.dropna(), lags=36, method='ywm'); plt.title("PACF (Original Series)"); plt.show()
plot_acf(ts_diff1, lags=36, zero=False); plt.title("ACF (1st Differenced)"); plt.show()
plot_pacf(ts_diff1, lags=36, method='ywm'); plt.title("PACF (1st Differenced)"); plt.show()

print("EDA Completed Successfully")
