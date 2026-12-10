
import os
import json
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    roc_curve
)

MODEL_DIR = "M3_Results/HGNN_10Epochs_Seed42"
OUTPUT_DIR = "M3_Results/HGNN_Graphs"

os.makedirs(OUTPUT_DIR, exist_ok=True)

with open(os.path.join(MODEL_DIR, "results.json")) as f:
    results = json.load(f)

data = np.load(
    os.path.join(MODEL_DIR, "test_predictions.npz")
)

def save(name):
    plt.tight_layout()
    plt.savefig(
        os.path.join(OUTPUT_DIR, name),
        dpi=300
    )
    plt.close()

# 1. Precision-recall curve
plt.figure(figsize=(8, 5))
plt.plot(
    data["recall"],
    data["precision"],
    label=f'AUPRC = {results["auprc"]:.4f}'
)
plt.axhline(
    data["labels"].mean(),
    linestyle="--",
    color="gray",
    label="Random baseline"
)
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("HGNN Precision-Recall Curve")
plt.legend()
plt.grid(alpha=0.3)
save("HGNN_PR_Curve.png")

# 2. ROC curve
fpr, tpr, _ = roc_curve(
    data["labels"], data["scores"]
)

plt.figure(figsize=(8, 5))
plt.plot(
    fpr, tpr,
    label=f'AUC = {results["auc_roc"]:.4f}'
)
plt.plot([0, 1], [0, 1], "--", color="gray")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("HGNN ROC Curve")
plt.legend()
plt.grid(alpha=0.3)
save("HGNN_ROC_Curve.png")

# 3. Confusion matrix
ConfusionMatrixDisplay(
    confusion_matrix=np.array(
        results["confusion_matrix"]
    ),
    display_labels=["Legitimate", "Fraud"]
).plot(cmap="Blues", values_format="d")

plt.title("HGNN Confusion Matrix")
save("HGNN_Confusion_Matrix.png")

# 4. Training loss
plt.figure(figsize=(8, 5))
plt.plot(
    range(1, len(results["losses"]) + 1),
    results["losses"],
    marker="o"
)
plt.xlabel("Epoch")
plt.ylabel("Training Loss")
plt.title("HGNN Training Loss")
plt.grid(alpha=0.3)
save("HGNN_Training_Loss.png")

# 5. Epoch comparison
epochs = [10, 20, 30, 40]
auprc = []

for e in epochs:
    path = (
        f"M3_Results/HGNN_{e}Epochs_Seed42"
        "/results.json"
    )
    with open(path) as f:
        auprc.append(json.load(f)["auprc"])

plt.figure(figsize=(8, 5))
plt.plot(epochs, auprc, marker="o")
plt.xticks(epochs)
plt.xlabel("Epochs")
plt.ylabel("Test AUPRC")
plt.title("HGNN Epoch Comparison")
plt.grid(alpha=0.3)
save("HGNN_Epoch_Comparison.png")

print("HGNN graphs generated successfully.")
print("Saved to:", OUTPUT_DIR)
