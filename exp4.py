import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

# 1. Load & Preprocess Iris Dataset
iris = load_iris()
X = StandardScaler().fit_transform(iris.data)
y_encoded = to_categorical(iris.target, num_classes=3)

print("=== EXPERIMENT 4: INPUT & DATASET SUMMARY ===")
print(f"Input Features (4): {iris.feature_names}")
print(f"Output Classes (3): {list(iris.target_names)}")
print(f"Total Samples: {X.shape[0]}\n")

X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42)

# 2. Build & Train Multiclass ANN
model = Sequential([
    Dense(16, activation='relu', input_shape=(4,)),
    Dense(12, activation='relu'),
    Dense(3, activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
model.fit(X_train, y_train, epochs=50, batch_size=8, verbose=0)

# 3. Performance Measures & Confusion Matrix
y_pred_classes = np.argmax(model.predict(X_test, verbose=0), axis=1)
y_actual_classes = np.argmax(y_test, axis=1)

print("=== EXPERIMENT 4: OUTPUT & PERFORMANCE MEASURES ===")
print(f"Test Accuracy: {accuracy_score(y_actual_classes, y_pred_classes) * 100:.2f}%\n")
print("Classification Report:\n", classification_report(y_actual_classes, y_pred_classes, target_names=iris.target_names))

cm = confusion_matrix(y_actual_classes, y_pred_classes)
print("Confusion Matrix:\n", cm)

plt.figure(figsize=(6, 4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Greens', xticklabels=iris.target_names, yticklabels=iris.target_names)
plt.title("Experiment 4: Iris Species Confusion Matrix")
plt.xlabel("Predicted Species")
plt.ylabel("Actual Species")
plt.tight_layout()
plt.savefig("exp4_confusion_matrix.png", dpi=300)
plt.show()