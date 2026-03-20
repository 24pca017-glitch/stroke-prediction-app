import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Input
from tensorflow.keras.callbacks import EarlyStopping

# ================= SET SEED (STABLE RESULT) =================
tf.random.set_seed(42)
np.random.seed(42)

# ================= LOAD DATA =================
df = pd.read_csv("C:/stroke/stroke_risk_dataset3.csv")

print("Columns in dataset:", df.columns)

# ================= TARGET COLUMN =================
if "stroke" in df.columns:
    target = "stroke"
elif "stroke_risk" in df.columns:
    target = "stroke_risk"
elif "At Risk (Binary)" in df.columns:
    target = "At Risk (Binary)"
else:
    target = df.columns[-1]

print("Using target column:", target)

# Features and target
X = df.drop(["At Risk (Binary)", "Stroke Risk (%)"], axis=1)
y = df["At Risk (Binary)"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ================= SCALING =================

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

import pickle
pickle.dump(scaler, open("scaler.pkl", "wb"))

# ================= IMPROVED ANN MODEL =================
model = Sequential([
    Input(shape=(X_train.shape[1],)),

    Dense(64, activation='relu'),
    Dropout(0.2),

    Dense(32, activation='relu'),
    Dropout(0.2),

    Dense(16, activation='relu'),

    Dense(1, activation='sigmoid')
])

# ================= COMPILE =================
model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# ================= EARLY STOPPING =================
early_stop = EarlyStopping(
    monitor='val_loss',
    patience=3,
    restore_best_weights=True
)

# ================= TRAIN =================
model.fit(
    X_train,
    y_train,
    epochs=20,
    batch_size=32,
    validation_split=0.2,
    callbacks=[early_stop]
)

# ================= PREDICT =================
y_pred = model.predict(X_test)
y_pred = (y_pred > 0.5).astype(int)

# ================= METRICS =================
acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred)
rec = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print("\nANN Model Performance:")
print("Accuracy:", acc)
print("Precision:", prec)
print("Recall:", rec)
print("F1 Score:", f1)

# ================= REPORT =================
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# ================= CONFUSION MATRIX =================
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt='d')

plt.title("ANN Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.savefig("ann_confusion_matrix.png")
plt.show()

# ================= PERFORMANCE GRAPH =================
metrics = ['Precision', 'Recall', 'F1 Score']
values = [prec, rec, f1]

plt.figure(figsize=(8,5))
plt.bar(metrics, values)

plt.title("ANN Model Performance Metrics")
plt.ylabel("Score")
plt.ylim(0, 1)

plt.savefig("ann_performance.png")
plt.show()

# ================= SAVE BEST MODEL =================
model.save("best_model.keras")

print("\n✅ BEST MODEL SAVED AS: best_model.keras")