
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

path = Path("M3_Results/ANN_40Epochs_Seed42")
out = Path("M3_Results/ANN_Risk_Scoring")
out.mkdir(parents=True, exist_ok=True)

val = np.load(path / "validation_predictions.npz")
test = np.load(path / "test_predictions.npz")

val_scores = val["scores"].ravel()
scores = test["scores"].ravel()
labels = test["labels"].ravel()

# Determine thresholds using validation scores
thresholds = np.percentile(val_scores, [80, 95, 99])

levels = ["LOW", "ELEVATED", "HIGH", "CRITICAL"]

actions = [
    "Approve",
    "Approve and flag",
    "Additional authentication",
    "Decline and investigate"
]

bands = np.digitize(scores, thresholds)
rows = []

for i, level in enumerate(levels):
    mask = bands == i
    total = int(mask.sum())
    fraud = int(labels[mask].sum())
    legitimate = total - fraud
    rate = 100 * fraud / total if total else 0

    rows.append([
        level, total, fraud, legitimate,
        round(rate, 2), actions[i]
    ])

df = pd.DataFrame(rows, columns=[
    "Risk Level", "Transactions", "Fraud Cases",
    "Legitimate Cases", "Fraud Rate (%)", "Action"
])

print("Risk Thresholds:", thresholds)
print(df.to_string(index=False))

df.to_csv(out / "risk_summary.csv", index=False)

pd.DataFrame({
    "Percentile": [80, 95, 99],
    "Threshold": thresholds
}).to_csv(out / "risk_thresholds.csv", index=False)

# Fraud rate graph
plt.figure(figsize=(9, 6))

bars = plt.bar(
    df["Risk Level"],
    df["Fraud Rate (%)"],
    color=["green", "gold", "orange", "red"]
)

plt.bar_label(bars, fmt="%.2f%%", padding=4)
plt.title("ANN Fraud Rate by Risk Level")
plt.ylabel("Fraud Rate (%)")
plt.ylim(0, max(df["Fraud Rate (%)"]) * 1.2 + 1)
plt.tight_layout()
plt.savefig(out / "ANN_Risk_Levels.png", dpi=200)
plt.close()

print("Risk scoring completed successfully.")
