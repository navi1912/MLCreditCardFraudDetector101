import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, matthews_corrcoef, confusion_matrix,
    classification_report
)

# ── LOAD DATA ──────────────────────────────────────────────────────────────────
print("=" * 60)
print("  FRAUDSHIELD — Credit Card Fraud Detection")
print("=" * 60)

DATA_PATH = "/Users/navyanshtripathi/Downloads/creditcard.csv"
data = pd.read_csv(DATA_PATH)

print(f"\n[1] Dataset loaded: {data.shape[0]:,} rows × {data.shape[1]} columns")
print(data.head())

# ── EXPLORATORY DATA ANALYSIS ─────────────────────────────────────────────────
fraud = data[data['Class'] == 1]
valid = data[data['Class'] == 0]
outlier_fraction = len(fraud) / float(len(valid))

print("\n[2] Class Imbalance Analysis:")
print(f"    Fraud Cases       : {len(fraud):,}")
print(f"    Valid Transactions: {len(valid):,}")
print(f"    Fraud Fraction    : {outlier_fraction:.6f}  ({outlier_fraction*100:.4f}%)")

print("\n[3] Fraudulent Transaction — Amount Statistics:")
print(fraud.Amount.describe())

print("\n[4] Legitimate Transaction — Amount Statistics:")
print(valid.Amount.describe())

# ── CORRELATION HEATMAP ────────────────────────────────────────────────────────
print("\n[5] Plotting Correlation Matrix...")
corrmat = data.corr()
plt.figure(figsize=(14, 10))
sns.heatmap(corrmat, vmax=0.8, square=True, cmap="Blues",
            linewidths=0.5, annot=False)
plt.title("Feature Correlation Matrix", fontsize=15, fontweight='bold', pad=15)
plt.tight_layout()
plt.savefig("correlation_matrix.png", dpi=150)
plt.show()
print("    Saved → correlation_matrix.png")

# ── FEATURE / LABEL SPLIT ─────────────────────────────────────────────────────
print("\n[6] Separating Features (X) and Labels (Y)...")
X = data.drop(['Class'], axis=1)
Y = data['Class']

xData = X.values
yData = Y.values
print(f"    X shape: {xData.shape}")
print(f"    Y shape: {yData.shape}")

# ── TRAIN / TEST SPLIT ────────────────────────────────────────────────────────
print("\n[7] Splitting into Train (80%) and Test (20%) sets...")
xTrain, xTest, yTrain, yTest = train_test_split(
    xData, yData, test_size=0.2, random_state=42
)
print(f"    Training samples : {xTrain.shape[0]:,}")
print(f"    Test samples     : {xTest.shape[0]:,}")

# ── MODEL TRAINING ────────────────────────────────────────────────────────────
print("\n[8] Training Random Forest Classifier...")
rfc = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
rfc.fit(xTrain, yTrain)
yPred = rfc.predict(xTest)
print("    Training complete.")

# ── EVALUATION METRICS ────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("  MODEL EVALUATION — Random Forest Classifier")
print("=" * 60)

n_errors = (yPred != yTest).sum()
acc  = accuracy_score(yTest, yPred)
prec = precision_score(yTest, yPred)
rec  = recall_score(yTest, yPred)
f1   = f1_score(yTest, yPred)
mcc  = matthews_corrcoef(yTest, yPred)

print(f"  Misclassified Samples          : {n_errors}")
print(f"  Accuracy                       : {acc:.6f}  ({acc*100:.4f}%)")
print(f"  Precision                      : {prec:.6f}  ({prec*100:.4f}%)")
print(f"  Recall (Sensitivity)           : {rec:.6f}  ({rec*100:.4f}%)")
print(f"  F1-Score                       : {f1:.6f}")
print(f"  Matthews Correlation Coeff.    : {mcc:.6f}")

print("\n  Classification Report:")
print(classification_report(yTest, yPred, target_names=['Legitimate', 'Fraud']))

# ── CONFUSION MATRIX ──────────────────────────────────────────────────────────
print("[9] Plotting Confusion Matrix...")
LABELS = ['Normal', 'Fraud']
conf_matrix = confusion_matrix(yTest, yPred)

plt.figure(figsize=(8, 6))
sns.heatmap(conf_matrix, xticklabels=LABELS, yticklabels=LABELS,
            annot=True, fmt='d', cmap='Blues',
            linewidths=0.5, linecolor='gray',
            annot_kws={"size": 14, "weight": "bold"})
plt.title("Confusion Matrix — Random Forest", fontsize=14, fontweight='bold', pad=12)
plt.ylabel('True Class', fontsize=12)
plt.xlabel('Predicted Class', fontsize=12)
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=150)
plt.show()
print("    Saved → confusion_matrix.png")

# ── FEATURE IMPORTANCE ────────────────────────────────────────────────────────
print("\n[10] Plotting Top 15 Feature Importances...")
feature_names = X.columns.tolist()
importances = rfc.feature_importances_
indices = np.argsort(importances)[::-1][:15]

plt.figure(figsize=(12, 6))
sns.barplot(
    x=[feature_names[i] for i in indices],
    y=importances[indices],
    palette="Blues_d"
)
plt.title("Top 15 Feature Importances — Random Forest", fontsize=14,
          fontweight='bold', pad=12)
plt.xlabel("Feature", fontsize=12)
plt.ylabel("Importance Score", fontsize=12)
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.savefig("feature_importance.png", dpi=150)
plt.show()
print("    Saved → feature_importance.png")

# ── TRANSACTION AMOUNT DISTRIBUTION ──────────────────────────────────────────
print("\n[11] Plotting Transaction Amount Distribution...")
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].hist(fraud.Amount, bins=50, color='#C0392B', edgecolor='white', alpha=0.85)
axes[0].set_title("Fraudulent Transactions — Amount", fontweight='bold')
axes[0].set_xlabel("Amount ($)")
axes[0].set_ylabel("Count")

axes[1].hist(valid.Amount, bins=50, color='#2E86C1', edgecolor='white', alpha=0.85)
axes[1].set_title("Legitimate Transactions — Amount", fontweight='bold')
axes[1].set_xlabel("Amount ($)")
axes[1].set_ylabel("Count")

plt.suptitle("Transaction Amount Distribution by Class", fontsize=14,
             fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig("amount_distribution.png", dpi=150)
plt.show()
print("    Saved → amount_distribution.png")

print("\n" + "=" * 60)
print("  All steps complete. Outputs saved.")
print("=" * 60)