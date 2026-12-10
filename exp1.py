import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Flatten
from tensorflow.keras.datasets import mnist
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns
import numpy as np
import matplotlib.pyplot as plt

# 1. Load & Preprocess MNIST Dataset
(X_train, y_train), (X_test, y_test) = mnist.load_data()
X_train_norm, X_test_norm = X_train / 255.0, X_test / 255.0

print("=== EXPERIMENT 1: INPUT & DATASET SUMMARY ===")
print(f"Input Shape (Image): {X_train.shape[1:]} -> Flattened to 784 features")
print(f"Training Samples: {X_train.shape[0]} | Testing Samples: {X_test.shape[0]}")
print(f"Output Classes: 10 (Digits 0 to 9)\n")

# Save "Before Training" Raw Input Image Sample
plt.figure(figsize=(6, 3))
for i in range(6):
    plt.subplot(2, 3, i + 1)
    plt.imshow(X_test[i], cmap='gray')
    plt.title(f"Raw Input (Label: {y_test[i]})", fontsize=9)
    plt.axis('off')
plt.suptitle("Before ANN: Raw Input Test Images")
plt.tight_layout()
plt.savefig("exp1_before_input.png", dpi=300)
plt.show()

# 2. Build & Train ANN Model
model = Sequential([
    Flatten(input_shape=(28, 28)),
    Dense(128, activation='relu'),
    Dense(64, activation='relu'),
    Dense(10, activation='softmax')
])

model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
history = model.fit(X_train_norm, y_train, epochs=5, batch_size=32, validation_split=0.1, verbose=1)

# 3. Performance Measures & Confusion Matrix
test_loss, test_acc = model.evaluate(X_test_norm, y_test, verbose=0)
y_pred = np.argmax(model.predict(X_test_norm, verbose=0), axis=1)

print("\n=== EXPERIMENT 1: OUTPUT & PERFORMANCE MEASURES ===")
print(f"Test Loss: {test_loss:.4f}")
print(f"Test Classification Accuracy: {test_acc * 100:.2f}%\n")
print("Classification Report:\n", classification_report(y_test, y_pred))

# Plot & Save Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title("Experiment 1: MNIST Confusion Matrix")
plt.xlabel("Predicted Digit")
plt.ylabel("Actual Digit")
plt.tight_layout()
plt.savefig("exp1_confusion_matrix.png", dpi=300)
plt.show()

# Save "After Training" Prediction Image
plt.figure(figsize=(6, 3))
for i in range(6):
    plt.subplot(2, 3, i + 1)
    plt.imshow(X_test[i], cmap='gray')
    color = 'green' if y_pred[i] == y_test[i] else 'red'
    plt.title(f"Pred: {y_pred[i]} | Act: {y_test[i]}", color=color, fontsize=9)
    plt.axis('off')
plt.suptitle("After ANN: Predicted Output Digits")
plt.tight_layout()
plt.savefig("exp1_after_output.png", dpi=300)
plt.show()