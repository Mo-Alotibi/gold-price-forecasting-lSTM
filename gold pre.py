import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# 1. جلب البيانات
tickers = {'GC=F': 'Gold', 'DX-Y.NYB': 'USD_Index', 'SI=F': 'Silver'}
data = yf.download(list(tickers.keys()), start='2015-01-01', end='2026-02-24')['Close']
df = data.rename(columns=tickers).dropna()

# ════════════════════════════════════════════════════════════════
# 2. مرحلة الـ EDA (التحليل الاستكشافي) - الرسم اللي كان ناقصنا
# ════════════════════════════════════════════════════════════════
print("--- Generating EDA Visuals ---")

# رسم حركة الأسعار عبر الزمن
df.plot(subplots=True, figsize=(12, 8), title="Market Trends Analysis")
plt.tight_layout()
plt.show()

# رسم الـ Heatmap (مصفوفة الارتباط)

plt.figure(figsize=(8, 5))
sns.heatmap(df.corr(), annot=True, cmap='coolwarm', fmt=".2f")
plt.title("Correlation: Gold vs USD vs Silver")
plt.show()

# 3. تنظيف البيانات (Handling Outliers)
for col in df.columns:
    Q1, Q3 = df[col].quantile(0.25), df[col].quantile(0.75)
    IQR = Q3 - Q1
    df[col] = df[col].clip(lower=Q1 - 1.5*IQR, upper=Q3 + 1.5*IQR)

# 4. هندسة الميزات (Features)
df['MA10'] = df['Gold'].rolling(10).mean()
df['Returns'] = df['Gold'].pct_change()
df['Target'] = df['Gold'].shift(-1)
df = df.dropna()

# 5. التجهيز والتقسيم
X = df.drop(columns=['Target'])
y = df['Target'].values.reshape(-1, 1)

scaler_X, scaler_y = MinMaxScaler(), MinMaxScaler()
X_scaled = scaler_X.fit_transform(X)
y_scaled = scaler_y.fit_transform(y)

split = int(len(df) * 0.8)
def create_win(dx, dy):
    xs, ys = [], []
    for i in range(60, len(dx)):
        xs.append(dx[i-60:i]); ys.append(dy[i])
    return np.array(xs), np.array(ys)

X_train, y_train = create_win(X_scaled[:split], y_scaled[:split])
X_test, y_test = create_win(X_scaled[split-60:], y_scaled[split-60:])

# 6. بناء الموديل
model = Sequential([
    LSTM(128, return_sequences=True, input_shape=(60, X.shape[1])),
    Dropout(0.2),
    LSTM(64),
    Dense(32, activation='relu'),
    Dense(1)
])
model.compile(optimizer='adam', loss='mse')
model.fit(X_train, y_train, epochs=50, batch_size=32, verbose=1)

# 7. المقاييس الشاملة (All Types of Prediction Evaluation)
preds = scaler_y.inverse_transform(model.predict(X_test))
actual = scaler_y.inverse_transform(y_test)



print(f"\n--- Final Metrics (The Musers) ---")
print(f"1. R2 Score (Accuracy): {r2_score(actual, preds):.4f}")
print(f"2. MAE (Mean Absolute Error): ${mean_absolute_error(actual, preds):.2f}")
print(f"3. RMSE (Root Mean Squared Error): ${np.sqrt(mean_squared_error(actual, preds)):.2f}")

# 8. الرسم النهائي المقارن
plt.figure(figsize=(15, 6))
plt.plot(actual, label="Actual Gold Price", color='black', alpha=0.7)
plt.plot(preds, label="LSTM Prediction", color='gold', linewidth=2)
plt.fill_between(range(len(actual)), actual.flatten(), preds.flatten(), color='gold', alpha=0.1)
plt.title("Final Prediction Performance: Reality vs AI")
plt.legend()
plt.show()