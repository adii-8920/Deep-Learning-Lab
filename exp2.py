import pandas as pd
import urllib.request
import zipfile
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score, precision_score, recall_score, f1_score
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

# 1. Download & Load SMS Spam Dataset
url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00228/smsspamcollection.zip"
urllib.request.urlretrieve(url, "smsspamcollection.zip")
with zipfile.ZipFile("smsspamcollection.zip", 'r') as zip_ref:
    zip_ref.extractall(".")

df = pd.read_csv("SMSSpamCollection", sep='\t', names=['label', 'message'])
df['label_num'] = df['label'].map({'ham': 0, 'spam': 1})

print("=== EXPERIMENT 2: INPUT & DATASET SUMMARY ===")
print("Sample Input Messages:\n", df[['label', 'message']].head(3), "\n")

# 2. Feature Extraction (TF-IDF)
vectorizer = TfidfVectorizer(max_features=3000, stop_words='english')
X = vectorizer.fit_transform(df['message']).toarray()
y = df['label_num'].values

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"Input Feature Matrix Shape: {X.shape} (3000 TF-IDF features per message)")
print(f"Output Classes: 0 (Non-Spam/Ham), 1 (Spam)\n")

# 3. Build & Train ANN Model
model = Sequential([
    Dense(64, activation='relu', input_shape=(X_train.shape[1],)),
    Dense(32, activation='relu'),
    Dense(1, activation='sigmoid')
])

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
model.fit(X_train, y_train, epochs=5, batch_size=32, verbose=1)

# 4. Performance Measures & Confusion Matrix
y_pred = (model.predict(X_test, verbose=0) > 0.5).astype("int32").flatten()

print("\n=== EXPERIMENT 2: OUTPUT & PERFORMANCE MEASURES ===")
print(f"Accuracy : {accuracy_score(y_test, y_pred) * 100:.2f}%")
print(f"Precision: {precision_score(y_test, y_pred) * 100:.2f}%")
print(f"Recall   : {recall_score(y_test, y_pred) * 100:.2f}%")
print(f"F1-Score : {f1_score(y_test, y_pred) * 100:.2f}%\n")
print("Detailed Classification Report:\n", classification_report(y_test, y_pred, target_names=['Non-Spam (0)', 'Spam (1)']))

cm = confusion_matrix(y_test, y_pred)
print("Confusion Matrix:\n", cm)

plt.figure(figsize=(6, 4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Purples', xticklabels=['Non-Spam', 'Spam'], yticklabels=['Non-Spam', 'Spam'])
plt.title("Experiment 2: Spam Classification Confusion Matrix")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.tight_layout()
plt.savefig("exp2_confusion_matrix.png", dpi=300)
plt.show()
