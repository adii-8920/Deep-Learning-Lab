import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.optimizers import Adam

# 1. Load & Scale Breast Cancer Dataset
data = load_breast_cancer()
X_raw = data.data
y = data.target

print("=== EXPERIMENT 5: INPUT & DATASET SUMMARY ===")
print(f"Input Features: {X_raw.shape[1]} tumor cell measurements (e.g., {list(data.feature_names[:4])}...)")
print(f"Output Classes: 0 = Malignant ({sum(y==0)} samples), 1 = Benign ({sum(y==1)} samples)\n")

scaler = StandardScaler()
X = scaler.fit_transform(X_raw)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# --- BEFORE TRAINING VISUALIZATION (Raw Input Distribution) ---
plt.figure(figsize=(6, 4))
for label, name, color in [(0, 'Malignant (0)', 'crimson'), (1, 'Benign (1)', 'royalblue')]:
    plt.scatter(X_test[y_test == label, 0], X_test[y_test == label, 1], label=name, alpha=0.7, c=color)
plt.title("Before ANN: Actual Test Data Distribution (Mean Radius vs Texture)")
plt.xlabel("Standardized Mean Radius")
plt.ylabel("Standardized Mean Texture")
plt.legend()
plt.tight_layout()
plt.savefig("exp5_cancer_before.png", dpi=300)
plt.show()

# 2. Train 3 Configurations (Underfitting, Optimal, Overfitting)
def train_config(name, layers_list, lr, batch_size, epochs):
    model = Sequential(layers_list)
    model.compile(optimizer=Adam(learning_rate=lr), loss='binary_crossentropy', metrics=['accuracy'])
    history = model.fit(X_train, y_train, validation_data=(X_test, y_test),
                        epochs=epochs, batch_size=batch_size, verbose=0)
    preds = (model.predict(X_test, verbose=0) > 0.5).astype("int32").flatten()
    acc = accuracy_score(y_test, preds)
    print(f"{name} -> Test Accuracy: {acc*100:.2f}% | Final Val Loss: {history.history['val_loss'][-1]:.4f}")
    return model, history, preds

print("=== EXPERIMENT 5: HYPERPARAMETER COMPARISON ===")
_, hist_under, _ = train_config("Config 1 (Underfitting)", [
    Dense(2, activation='relu', input_shape=(30,)),
    Dense(1, activation='sigmoid')
], lr=0.0005, batch_size=64, epochs=25)

opt_model, hist_opt, opt_preds = train_config("Config 2 (Optimal + Dropout)", [
    Dense(32, activation='relu', input_shape=(30,)),
    Dropout(0.3),
    Dense(16, activation='relu'),
    Dense(1, activation='sigmoid')
], lr=0.001, batch_size=16, epochs=40)

_, hist_over, _ = train_config("Config 3 (Overfitting)", [
    Dense(256, activation='relu', input_shape=(30,)),
    Dense(128, activation='relu'),
    Dense(64, activation='relu'),
    Dense(1, activation='sigmoid')
], lr=0.01, batch_size=8, epochs=80)

# 3. Performance Measures & Confusion Matrix for Optimal Model
print("\n=== EXPERIMENT 5: OPTIMAL MODEL PERFORMANCE MEASURES ===")
print(classification_report(y_test, opt_preds, target_names=['Malignant (0)', 'Benign (1)']))

cm = confusion_matrix(y_test, opt_preds)
print("Confusion Matrix:\n", cm)

# --- AFTER TRAINING VISUALIZATION (Predicted Separation + Confusion Matrix) ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

for label, name, color in [(0, 'Pred: Malignant (0)', 'crimson'), (1, 'Pred: Benign (1)', 'royalblue')]:
    ax1.scatter(X_test[opt_preds == label, 0], X_test[opt_preds == label, 1], label=name, alpha=0.7, c=color)
ax1.set_title("After ANN: Predicted Classification Output")
ax1.set_xlabel("Standardized Mean Radius")
ax1.set_ylabel("Standardized Mean Texture")
ax1.legend()

sns.heatmap(cm, annot=True, fmt='d', cmap='Reds', xticklabels=['Malignant', 'Benign'], yticklabels=['Malignant', 'Benign'], ax=ax2)
ax2.set_title("After ANN: Breast Cancer Confusion Matrix")
ax2.set_xlabel("Predicted Label")
ax2.set_ylabel("Actual Label")

plt.tight_layout()
plt.savefig("exp5_cancer_after_and_cm.png", dpi=300)
plt.show()

# 4. Plot Accuracy & Loss Curves (Underfitting vs Optimal vs Overfitting)
configs = [("Underfitting", hist_under), ("Optimal (Dropout)", hist_opt), ("Overfitting", hist_over)]
fig, axes = plt.subplots(2, 3, figsize=(15, 8))

for idx, (title, hist) in enumerate(configs):
    axes[0, idx].plot(hist.history['accuracy'], label='Train Acc')
    axes[0, idx].plot(hist.history['val_accuracy'], label='Val Acc')
    axes[0, idx].set_title(f"{title} - Accuracy")
    axes[0, idx].legend()

    axes[1, idx].plot(hist.history['loss'], label='Train Loss')
    axes[1, idx].plot(hist.history['val_loss'], label='Val Loss')
    axes[1, idx].set_title(f"{title} - Loss")
    axes[1, idx].legend()

plt.tight_layout()
plt.savefig("exp5_hyperparameter_curves.png", dpi=300)
plt.show()