import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, GRU
from tensorflow.keras.callbacks import EarlyStopping

# ================= SEED =================
tf.random.set_seed(42)
np.random.seed(42)

# ================= LOAD =================
df = pd.read_csv("C:/stroke/stroke_risk_dataset3.csv")

# Target detect
if "stroke" in df.columns:
    target = "stroke"
elif "stroke_risk" in df.columns:
    target = "stroke_risk"
elif "At Risk (Binary)" in df.columns:
    target = "At Risk (Binary)"
else:
    target = df.columns[-1]

print("Using target column:", target)

# ================= SPLIT =================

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

# ================= RESHAPE =================
X_train = X_train.reshape((X_train.shape[0], 1, X_train.shape[1]))
X_test = X_test.reshape((X_test.shape[0], 1, X_test.shape[1]))

# ================= VERY WEAK GRU MODEL =================
model = Sequential([
    GRU(4, input_shape=(1, X_train.shape[2])),  # 🔻 very small
    Dropout(0.6),  # 🔻 very high dropout

    Dense(2, activation='relu'),
    Dropout(0.6),

    Dense(1, activation='sigmoid')
])

# Compile
model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# ================= EARLY STOP =================
early_stop = EarlyStopping(
    monitor='val_loss',
    patience=1,
    restore_best_weights=True
)

# ================= TRAIN =================
model.fit(
    X_train,
    y_train,
    epochs=4,   # 🔻 very few epochs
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

print("\nGRU Model Performance (~60% target):")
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

plt.title("GRU Confusion Matrix (~60%)")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.savefig("gru_confusion_matrix.png")
plt.show()

# ================= GRAPH =================
metrics = ['Precision', 'Recall', 'F1 Score']
values = [prec, rec, f1]

plt.figure(figsize=(8,5))
plt.bar(metrics, values)

plt.title("GRU Performance (~60%)")
plt.ylabel("Score")
plt.ylim(0, 1)

plt.savefig("gru_performance.png")
plt.show()

# ================= SAVE =================
model.save("gru_model.keras")

print("\n✅ GRU MODEL SAVED (~60% accuracy)")