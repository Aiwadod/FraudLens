
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

MODEL_DIR = "M3_Results/HGNN_10Epochs_Seed42"
OUTPUT_DIR = "M3_Results/HGNN_Risk_Scoring"

os.makedirs(OUTPUT_DIR, exist_ok=True)

val = np.load(
    os.path.join(MODEL_DIR, "validation_predictions.npz")
)

test = np.load(
    os.path.join(MODEL_DIR, "test_predictions.npz")
)

scores = test["scores"]
labels = test["labels"]

# Calculate thresholds using validation scores only
thresholds = np.percentile(
    val["scores"], [80, 95, 99]
)

print("Risk thresholds:", thresholds)

levels = np.digitize(scores, thresholds)

names = ["LOW", "ELEVATED", "HIGH", "CRITICAL"]

actions = [
    "Approve",
    "Approve and flag",
    "Additional authentication",
    "Decline and investigate"
]

results = []

for i, name in enumerate(names):

    mask = levels == i
    total = int(mask.sum())
    fraud = int(labels[mask].sum())
    legitimate = total - fraud

    results.append({
        "Risk_Level": name,
        "Transactions": total,
        "Fraud": fraud,
        "Legitimate": legitimate,
        "Fraud_Rate_Percent": (
            round(fraud / total * 100, 2)
            if total else 0
        ),
        "Action": actions[i]
    })

df = pd.DataFrame(results)

df.to_csv(
    os.path.join(OUTPUT_DIR, "HGNN_Risk_Scoring.csv"),
    index=False
)

pd.DataFrame({
    "Threshold": ["LOW/ELEVATED", "ELEVATED/HIGH", "HIGH/CRITICAL"],
    "Score": thresholds
}).to_csv(
    os.path.join(OUTPUT_DIR, "HGNN_Risk_Thresholds.csv"),
    index=False
)

print(df.to_string(index=False))

plt.figure(figsize=(8, 5))

bars = plt.bar(
    df["Risk_Level"],
    df["Fraud_Rate_Percent"],
    color=["green", "gold", "orange", "red"]
)

plt.bar_label(bars, fmt="%.2f%%", padding=3)
plt.ylabel("Fraud Rate (%)")
plt.xlabel("Risk Level")
plt.title("HGNN Fraud Rate by Risk Level")
plt.ylim(0, max(df["Fraud_Rate_Percent"]) * 1.2 + 1)
plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "HGNN_Risk_Levels.png"),
    dpi=300
)

plt.close()

print("HGNN risk scoring completed successfully.")
