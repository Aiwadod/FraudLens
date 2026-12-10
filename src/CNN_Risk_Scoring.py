import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import json
from pathlib import Path

SOURCE = Path("M3_Results/CNN_Ablation_NoDilation_BCE_Seed42")
OUT = Path("M3_Results/CNN_Risk_Scoring")
OUT.mkdir(parents=True, exist_ok=True)

BANDS = ["LOW", "ELEVATED", "HIGH", "CRITICAL"]

ACTIONS = {
    "LOW": "Approve",
    "ELEVATED": "Approve and flag",
    "HIGH": "Additional authentication",
    "CRITICAL": "Decline and investigate"
}

# Establish thresholds using validation scores only
with np.load(SOURCE / "validation_predictions.npz") as data:
    val_scores = data["scores"].ravel()

thresholds = np.quantile(val_scores, [0.80, 0.95, 0.99])

assert np.all(np.isfinite(val_scores))
assert np.all(np.diff(thresholds) > 0)

def evaluate(split):
    with np.load(SOURCE / f"{split}_predictions.npz") as data:
        scores = data["scores"].ravel()
        labels = data["labels"].ravel()
        ids = data["transaction_ids"].ravel()

    assert len(scores) == len(labels) == len(ids)
    assert np.all(np.isfinite(scores))

    df = pd.DataFrame({
        "transaction_id": ids,
        "actual_label": labels,
        "risk_score": scores
    })

    df["risk_band"] = pd.cut(
        scores,
        bins=[-np.inf, *thresholds, np.inf],
        labels=BANDS,
        right=False
    )

    df["recommended_action"] = (
        df["risk_band"].astype(str).map(ACTIONS)
    )

    summary = df.groupby(
        "risk_band", observed=False
    ).agg(
        transactions=("actual_label", "size"),
        fraud_count=("actual_label", "sum"),
        mean_score=("risk_score", "mean")
    )

    summary["legitimate_count"] = (
        summary["transactions"] - summary["fraud_count"]
    )

    summary["fraud_rate_pct"] = (
        100 * summary["fraud_count"]
        / summary["transactions"]
    )

    summary["transaction_share_pct"] = (
        100 * summary["transactions"] / len(df)
    )

    summary["fraud_capture_pct"] = (
        100 * summary["fraud_count"] / labels.sum()
    )

    summary.to_csv(OUT / f"{split}_risk_summary.csv")
    df.to_csv(OUT / f"{split}_risk_predictions.csv", index=False)

    print(f"\n{split.upper()} RISK BAND RESULTS")
    print(summary.round(4).to_string())

    return df, summary

val_df, val_summary = evaluate("validation")
test_df, test_summary = evaluate("test")

config = {
    "model": SOURCE.name,
    "threshold_source": "validation",
    "threshold_method": "score quantiles",
    "low_upper": float(thresholds[0]),
    "elevated_upper": float(thresholds[1]),
    "high_upper": float(thresholds[2]),
    "actions": ACTIONS
}

with open(OUT / "risk_thresholds.json", "w") as f:
    json.dump(config, f, indent=4)

print("\nRISK THRESHOLDS")
print(json.dumps(config, indent=4))

# Fraud rate comparison
plt.figure(figsize=(9, 5))
plt.bar(
    BANDS,
    test_summary["fraud_rate_pct"],
    color=["green", "gold", "orange", "red"]
)
plt.ylabel("Observed Fraud Rate (%)")
plt.title("CNN Fraud Rate by Risk Band")
plt.tight_layout()
plt.savefig(OUT / "CNN_Risk_Band_Fraud_Rate.png", dpi=300)
plt.close()

# Transaction distribution
plt.figure(figsize=(9, 5))
plt.bar(
    BANDS,
    test_summary["transactions"],
    color=["green", "gold", "orange", "red"]
)
plt.ylabel("Number of Transactions")
plt.title("CNN Risk Band Distribution")
plt.tight_layout()
plt.savefig(OUT / "CNN_Risk_Band_Distribution.png", dpi=300)
plt.close()

# Save example transactions from each band
samples = pd.concat([
    test_df[test_df["risk_band"] == band]
    .sort_values("risk_score", ascending=False)
    .head(5)
    for band in BANDS
])

samples.to_csv(OUT / "CNN_Risk_Samples.csv", index=False)

print("\nCNN risk scoring completed successfully.")
print("Results saved to:", OUT)