import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

# 1. Load & Preprocess Dataset
housing = fetch_california_housing()
X_train, X_test, y_train, y_test = train_test_split(housing.data, housing.target, test_size=0.2, random_state=42)

print("=== EXPERIMENT 3: INPUT & DATASET SUMMARY ===")
print(f"Input Features ({len(housing.feature_names)}): {housing.feature_names}")
print(f"Training Samples: {X_train.shape[0]} | Testing Samples: {X_test.shape[0]}")
print("Output Target: Median House Value (in $100,000s)\n")

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# 2. Build & Train Regression ANN
model = Sequential([
    Dense(64, activation='relu', input_shape=(X_train.shape[1],)),
    Dense(32, activation='relu'),
    Dense(1, activation='linear')
])

model.compile(optimizer='adam', loss='mse', metrics=['mae'])
model.fit(X_train, y_train, epochs=20, batch_size=32, verbose=1)

# 3. Performance Measures & Output Comparison
y_pred = model.predict(X_test, verbose=0).flatten()

mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print("\n=== EXPERIMENT 3: OUTPUT & PERFORMANCE MEASURES ===")
print(f"Mean Absolute Error (MAE)      : {mae:.4f} (${mae*100000:,.2f})")
print(f"Root Mean Squared Error (RMSE) : {rmse:.4f} (${rmse*100000:,.2f})")
print(f"R2 Score                       : {r2:.4f}\n")

comparison_df = pd.DataFrame({
    'Actual Price ($)': (y_test[:10] * 100000).round(2),
    'Predicted Price ($)': (y_pred[:10] * 100000).round(2),
    'Error ($)': ((y_test[:10] - y_pred[:10]) * 100000).round(2)
})
print("Actual vs Predicted House Prices (First 10 Test Samples):\n", comparison_df)

# Plot Actual vs Predicted Scatter Graph
plt.figure(figsize=(6, 5))
plt.scatter(y_test[:200], y_pred[:200], alpha=0.6, color='teal')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2, label='Ideal Fit')
plt.title("Experiment 3: Actual vs Predicted House Prices")
plt.xlabel("Actual Price ($100k)")
plt.ylabel("Predicted Price ($100k)")
plt.legend()
plt.tight_layout()
plt.savefig("exp3_actual_vs_predicted.png", dpi=300)
plt.show()