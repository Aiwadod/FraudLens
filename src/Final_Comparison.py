
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import precision_recall_curve

root = Path("M3_Results")
out = root / "Final_Comparison"
out.mkdir(exist_ok=True)

models = {
    "ANN": "ANN_40Epochs_Seed42",
    "CNN": "CNN_Ablation_NoDilation_BCE_Seed42",
    "GRU": "GRU_Ablation_MaskedAttention_BCE_Seed42",
    "AAE": "AAE_M3_20Epochs_Seed42",
    "HGNN": "HGNN_10Epochs_Seed42"
}

performance = []
cost = []
risk = []

plt.figure(figsize=(9, 6))

for name, folder in models.items():
    path = root / folder
    r = json.loads((path / "results.json").read_text())

    performance.append([
        name, r["accuracy"], r["precision"],
        r["recall"], r["f1"],
        r.get("roc_auc", r.get("auc_roc")),
        r["auprc"]
    ])

    cost.append([
        name, r["training_seconds"], r["parameters"],
        r["parameters"] * 4 / 1024,
        (path / "model.pt").stat().st_size / 1024
    ])

    test = np.load(path / "test_predictions.npz")
    val = np.load(path / "validation_predictions.npz")

    labels = test["labels"].ravel()
    scores = test["scores"].ravel()

    p, rec, _ = precision_recall_curve(labels, scores)
    plt.plot(rec, p, label=f"{name} ({r['auprc']:.4f})")

    thresholds = np.percentile(val["scores"], [80, 95, 99])
    bands = np.digitize(scores, thresholds)

    rates = [
        float(labels[bands == i].mean()) * 100
        for i in range(4)
    ]

    risk.append([name] + rates)

plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Model PR Curve Comparison")
plt.legend()
plt.tight_layout()
plt.savefig(out / "PR_Comparison.png", dpi=200)
plt.close()

performance = pd.DataFrame(performance, columns=[
    "Model", "Accuracy", "Precision", "Recall",
    "F1", "ROC_AUC", "AUPRC"
])

cost = pd.DataFrame(cost, columns=[
    "Model", "Training_Time_s", "Parameters",
    "Parameter_Memory_KiB", "Model_Size_KiB"
])

# Measured batch-size-one latency
cost["CPU_Latency_ms"] = [
    0.0988, 0.1188335, 0.2852404, 0.0787279, 0.701943
]

cost["GPU_Latency_ms"] = [
    0.327, 0.3377457, 0.4314857, 0.283889, 2.227633
]

cost["Training_Device"] = [
    "GPU", "GPU", "GPU", "CPU", "CPU"
]

risk = pd.DataFrame(risk, columns=[
    "Model", "LOW", "ELEVATED", "HIGH", "CRITICAL"
])

performance.to_csv(out / "Performance.csv", index=False)
cost.to_csv(out / "Computational_Cost.csv", index=False)
risk.to_csv(out / "Risk_Comparison.csv", index=False,
            float_format="%.2f")

performance.plot(x="Model", y="AUPRC", kind="bar", rot=0)
plt.title("AUPRC Comparison")
plt.ylabel("AUPRC")
plt.tight_layout()
plt.savefig(out / "AUPRC_Comparison.png", dpi=200)
plt.close()

risk.plot(
    x="Model", kind="bar", rot=0,
    color=["green", "gold", "orange", "red"]
)
plt.ylabel("Fraud Rate (%)")
plt.title("Risk Level Comparison")
plt.tight_layout()
plt.savefig(out / "Risk_Comparison.png", dpi=200)
plt.close()

print("\nPerformance:")
print(performance.round(4).to_string(index=False))

print("\nComputational Cost:")
print(cost.round(4).to_string(index=False))

print("\nRisk Comparison:")
print(risk.to_string(index=False, float_format="%.2f"))

print("\nComparison completed successfully.")
