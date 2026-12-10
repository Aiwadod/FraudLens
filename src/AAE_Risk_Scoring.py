import numpy as np
import pandas as pd
import json
from pathlib import Path

folder = Path("M3_Results/AAE_M3_20Epochs_Seed42")

val = np.load(folder / "validation_predictions.npz")
test = np.load(folder / "test_predictions.npz")

# Select thresholds using validation scores only
thresholds = np.quantile(val["scores"], [0.80, 0.95, 0.99])

levels = ["LOW", "ELEVATED", "HIGH", "CRITICAL"]

actions = [
    "Approve",
    "Approve and flag",
    "Additional authentication",
    "Decline and investigate"
]

scores = test["scores"].ravel()
labels = test["labels"].ravel()

bands = np.digitize(scores, thresholds)
results = []

for i, level in enumerate(levels):
    mask = bands == i
    total = int(mask.sum())
    fraud = int(labels[mask].sum())

    results.append({
        "Risk Level": level,
        "Transactions": total,
        "Fraud Cases": fraud,
        "Legitimate Cases": total - fraud,
        "Fraud Rate (%)": round(100 * fraud / total, 2) if total else 0,
        "Action": actions[i]
    })

table = pd.DataFrame(results)

print("\nRisk Thresholds:", thresholds)
print("\n", table.to_string(index=False))

table.to_csv(folder / "risk_scoring.csv", index=False)

with open(folder / "risk_thresholds.json", "w") as f:
    json.dump({
        "thresholds": thresholds.tolist(),
        "validation_percentiles": [80, 95, 99]
    }, f, indent=2)

print("\nRisk scoring completed successfully.")