import os, json
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, roc_curve,
                             confusion_matrix, classification_report,
                             ConfusionMatrixDisplay)

for folder in ["data", "model", "images"]:
    os.makedirs(folder, exist_ok=True)

# ---------- 1. DATASET (synthetic) ----------
np.random.seed(42)
n = 500
df = pd.DataFrame({
    "income": np.random.randint(20000, 120000, n),
    "credit_score": np.random.randint(300, 850, n),
    "loan_amount": np.random.randint(5000, 60000, n),
    "employment_years": np.random.randint(0, 25, n),
})
score = (0.00004 * df["income"] + 0.01 * df["credit_score"]
         - 0.00005 * df["loan_amount"] + 0.05 * df["employment_years"]
         - 6 + np.random.normal(0, 0.8, n))
df["approved"] = (score > 0).astype(int)
df.to_csv("data/loan_data.csv", index=False)

print("Shape:", df.shape)
print("Missing values:", df.isnull().sum().sum())
print(df.describe().round(1))
print("Approval counts:\n", df["approved"].value_counts())

# ---------- 2. EDA PLOT ----------
features = ["income", "credit_score", "loan_amount", "employment_years"]
fig, axes = plt.subplots(2, 2, figsize=(10, 7))
for ax, col in zip(axes.ravel(), features):
    ax.hist(df[df.approved == 1][col], alpha=0.6, label="Approved", bins=20)
    ax.hist(df[df.approved == 0][col], alpha=0.6, label="Rejected", bins=20)
    ax.set_title(col)
    ax.legend()
plt.tight_layout()
plt.savefig("images/eda.png", dpi=120)
plt.close()

# ---------- 3. SPLIT + TRAIN ----------
X, y = df[features], df["approved"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

model = Pipeline([("scaler", StandardScaler()),
                  ("clf", LogisticRegression())])
model.fit(X_train, y_train)

# ---------- 4. EVALUATE ----------
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

metrics = {
    "accuracy": round(accuracy_score(y_test, y_pred), 3),
    "precision": round(precision_score(y_test, y_pred), 3),
    "recall": round(recall_score(y_test, y_pred), 3),
    "f1": round(f1_score(y_test, y_pred), 3),
    "roc_auc": round(roc_auc_score(y_test, y_prob), 3),
}
print("\nMetrics:", metrics)
print("\nConfusion matrix:\n", confusion_matrix(y_test, y_pred))
print("\n", classification_report(y_test, y_pred, target_names=["Rejected", "Approved"]))

with open("model/metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)

ConfusionMatrixDisplay(confusion_matrix(y_test, y_pred),
                       display_labels=["Rejected", "Approved"]).plot(cmap="Blues")
plt.title("Confusion Matrix")
plt.savefig("images/confusion_matrix.png", dpi=120)
plt.close()

fpr, tpr, _ = roc_curve(y_test, y_prob)
plt.figure(figsize=(5, 4))
plt.plot(fpr, tpr, label=f"AUC = {metrics['roc_auc']}")
plt.plot([0, 1], [0, 1], "k--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.savefig("images/roc_curve.png", dpi=120)
plt.close()

# ---------- 5. SAVE MODEL ----------
joblib.dump(model, "model/loan_model.joblib")
print("\nModel saved to model/loan_model.joblib")