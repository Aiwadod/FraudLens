"""Paper-based Heterogeneous Temporal Graph Attention Network for card fraud.

Author: Abdulwadod Badogaish (SOA research lead, Team FraudLens, CEAI412).

This module implements the main ideas of

    Q. Sha et al., "Detecting Credit Card Fraud via Heterogeneous Graph Neural
    Networks with Graph Attention", arXiv:2504.08183, 2025.

on the IEEE-CIS Fraud Detection dataset:

* four relation types (card, email, address, product) link each transaction to
  earlier transactions that share the same key;
* relation-specific projections and GAT-style attention aggregate neighbours;
* a temporal decay term lowers the attention given to older neighbours;
* weighted binary cross-entropy handles class imbalance (no SMOTE).

It is a paper-based implementation, not an exact reproduction of the authors'
code. The graph is stored implicitly as a fixed-size array of past neighbour
indices, so no graph library is required.

Example:
    python abdulwadod_paper_based_hgnn.py --zip ieee-fraud-detection.zip \\
        --rows 590540 --epochs 10 --seed 42 --out results/HGNN_10Epochs_Seed42
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
import zipfile
from collections import defaultdict, deque
from typing import Dict, Iterator, List, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler
from torch import nn

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------

#: Relation types that connect a transaction to earlier transactions.
RELATIONS: List[str] = ["card", "email", "address", "product"]

#: Columns joined to build the key of each relation.
RELATION_KEYS: Dict[str, List[str]] = {
    "card": ["card1", "card2", "card3", "card5"],
    "email": ["P_emaildomain"],
    "address": ["addr1", "ProductCD"],
    "product": ["ProductCD", "card4"],
}

#: Numeric input features (median-imputed and standardised).
NUM: List[str] = [
    "TransactionAmt", "C1", "C2", "C3", "C4", "C5", "C6",
    "D1", "D2", "D3", "D4", "D5",
    "V1", "V2", "V3", "V4", "V5", "dist1", "dist2",
]

#: Categorical input features (frequency-encoded).
CAT: List[str] = [
    "ProductCD", "card1", "card2", "card3", "card4",
    "card5", "card6", "addr1", "P_emaildomain", "R_emaildomain",
]

TRAIN_FRACTION = 0.70        # first 70% of time-ordered rows
VALIDATION_END = 0.85        # next 15% validation, last 15% test
CLIP_VALUE = 10.0            # clip standardised features to [-10, 10]
SECONDS_PER_DAY = 86400
LATENCY_SAMPLE = 4096        # transactions used to time batched inference

# Published figures from Sha et al. (2025), kept for reference only.
PUBLISHED_REFERENCE = {"accuracy": 0.947, "auc_roc": 0.921, "parameters": 3_900_000}


# --------------------------------------------------------------------------
# Data loading and preprocessing
# --------------------------------------------------------------------------

def load(zip_path: str, rows: int) -> pd.DataFrame:
    """Read the needed columns of train_transaction.csv and sort them by time.

    Sorting by ``TransactionDT`` makes the split chronological and guarantees
    that neighbours are always taken from the past.
    """
    cols = set(NUM + CAT + ["TransactionDT", "isFraud", "TransactionID"])

    with zipfile.ZipFile(zip_path) as z:
        with z.open("train_transaction.csv") as f:
            df = pd.read_csv(
                f,
                usecols=lambda c: c in cols,
                nrows=rows,
                low_memory=False,
            )

    return df.sort_values(
        ["TransactionDT", "TransactionID"], kind="stable"
    ).reset_index(drop=True)


def prepare(df: pd.DataFrame):
    """Build model inputs with statistics computed on the training part only.

    Returns:
        x: standardised feature matrix, shape (n, d), float32.
        y: fraud labels, shape (n,), float32.
        t: transaction times in seconds, shape (n,).
        keys: relation name -> array of string keys, one per transaction.
        a: end index of the training part (exclusive).
        b: end index of the validation part (exclusive).
    """
    n = len(df)
    a = int(TRAIN_FRACTION * n)
    b = int(VALIDATION_END * n)

    # Numeric features: fill missing values with the training median.
    numeric = df[[c for c in NUM if c in df]].copy()
    for c in numeric:
        median = numeric[c].iloc[:a].median()
        numeric[c] = numeric[c].fillna(float(median) if pd.notna(median) else 0)

    # Categorical features: frequency of each value in the training part.
    for c in CAT:
        if c in df:
            s = df[c].fillna("missing").astype(str)
            freq = s.iloc[:a].value_counts(normalize=True)
            numeric[c + "_freq"] = s.map(freq).fillna(0).astype(np.float32)

    # Standardise with training statistics, then clip extreme values.
    scaler = StandardScaler()
    x = numeric.to_numpy(np.float32)
    x[:a] = scaler.fit_transform(x[:a])
    x[a:] = scaler.transform(x[a:])
    x = np.nan_to_num(np.clip(x, -CLIP_VALUE, CLIP_VALUE)).astype(np.float32)

    t = df.TransactionDT.to_numpy(np.float64)
    y = df.isFraud.to_numpy(np.float32)

    def joined(cols: List[str]) -> np.ndarray:
        return df[cols].fillna("missing").astype(str).agg("|".join, axis=1).to_numpy()

    keys = {name: joined(RELATION_KEYS[name]) for name in RELATIONS}
    return x, y, t, keys, a, b


# --------------------------------------------------------------------------
# Graph construction
# --------------------------------------------------------------------------

def build_past_neighbors(
    keys: Dict[str, np.ndarray], t: np.ndarray, a: int, b: int, k: int
) -> np.ndarray:
    """Return the indices of up to ``k`` earlier transactions per relation.

    The result has shape (n, len(RELATIONS), k). ``-1`` marks an empty slot.
    The most recent neighbour is stored last. History is reset at each split
    boundary, so validation and test rows never borrow neighbours from
    another split.
    """
    n = len(t)
    nbr = np.full((n, len(RELATIONS), k), -1, dtype=np.int32)

    for lo, hi in [(0, a), (a, b), (b, n)]:
        history = [defaultdict(lambda: deque(maxlen=k)) for _ in RELATIONS]

        for i in range(lo, hi):
            for r, name in enumerate(RELATIONS):
                q = history[r][keys[name][i]]
                if q:
                    nbr[i, r, -len(q):] = list(q)
                q.append(i)

    return nbr


# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------

class HeterogeneousTemporalAttention(nn.Module):
    """Relation-specific graph attention with temporal decay.

    For each relation r, the centre transaction attends over its past
    neighbours with score

        e = LeakyReLU(a_r . [W_r h_centre || W_r h_neighbour]) - lambda * age_days

    Scores of empty slots are masked, softmax-normalised, and the weighted
    neighbour vectors are averaged over relations. The result is concatenated
    with the centre representation and mapped to one fraud logit.
    """

    def __init__(self, d: int, hidden: int = 48, lambda_decay: float = 0.02):
        super().__init__()
        self.input = nn.Linear(d, hidden)
        self.relation = nn.ModuleList(
            [nn.Linear(hidden, hidden, bias=False) for _ in RELATIONS]
        )
        self.att = nn.Parameter(torch.empty(len(RELATIONS), 2 * hidden))
        nn.init.xavier_uniform_(self.att)
        self.output = nn.Sequential(
            nn.Linear(hidden * 2, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )
        self.lambda_decay = lambda_decay

    def forward(
        self,
        center: torch.Tensor,      # (B, d)
        neighbor: torch.Tensor,    # (B, R, K, d)
        age_days: torch.Tensor,    # (B, R, K)
        mask: torch.Tensor,        # (B, R, K) bool, True = real neighbour
    ) -> torch.Tensor:             # (B,) logits
        h = torch.relu(self.input(center))        # (B, H)
        hn = torch.relu(self.input(neighbor))     # (B, R, K, H)
        aggregate = torch.zeros_like(h)

        for r, proj in enumerate(self.relation):
            q = proj(h)                           # (B, H)
            v = proj(hn[:, r])                    # (B, K, H)

            pair = torch.cat([q[:, None, :].expand_as(v), v], dim=-1)   # (B, K, 2H)
            logit = nn.functional.leaky_relu(
                (pair * self.att[r]).sum(-1), negative_slope=0.2
            )                                     # (B, K)

            # Older neighbours receive lower attention.
            logit = logit - self.lambda_decay * age_days[:, r]

            valid = mask[:, r]
            logit = logit.masked_fill(~valid, -1e9)
            weights = torch.softmax(logit, dim=-1) * valid.float()
            # Renormalise so rows with no neighbours give a zero vector.
            weights = weights / (weights.sum(-1, keepdim=True) + 1e-8)

            aggregate += torch.sum(weights[:, :, None] * v, dim=1)

        aggregate = aggregate / len(RELATIONS)
        return self.output(torch.cat([h, torch.relu(aggregate)], dim=-1)).flatten()


# --------------------------------------------------------------------------
# Batching and inference
# --------------------------------------------------------------------------

Batch = Tuple[np.ndarray, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]


def batches(
    ids, x: np.ndarray, t: np.ndarray, nbr: np.ndarray,
    batch_size: int, shuffle: bool = False,
) -> Iterator[Batch]:
    """Yield (indices, centre features, neighbour features, ages, mask)."""
    ids = np.asarray(ids)
    if shuffle:
        ids = np.random.permutation(ids)

    for j in range(0, len(ids), batch_size):
        ii = ids[j:j + batch_size]
        nnids = nbr[ii]
        mask = nnids >= 0
        safe = np.maximum(nnids, 0)
        ages = np.maximum(
            (t[ii, None, None] - t[safe]) / SECONDS_PER_DAY, 0
        ).astype(np.float32)

        yield (
            ii,
            torch.from_numpy(x[ii]),
            torch.from_numpy(x[safe]),
            torch.from_numpy(ages),
            torch.from_numpy(mask),
        )


def infer(model: nn.Module, ids, x, t, nbr, batch_size: int) -> np.ndarray:
    """Return fraud probabilities for the given transaction indices."""
    model.eval()
    p = []
    with torch.no_grad():
        for _, c, ne, age, mask in batches(ids, x, t, nbr, batch_size):
            p.append(torch.sigmoid(model(c, ne, age, mask)).numpy())
    return np.concatenate(p)


def best_f1_threshold(labels: np.ndarray, scores: np.ndarray) -> float:
    """Threshold that maximises F1 on the given (validation) data."""
    pv, rv, thresholds = precision_recall_curve(labels, scores)
    f = 2 * pv[:-1] * rv[:-1] / (pv[:-1] + rv[:-1] + 1e-10)
    return float(thresholds[int(np.argmax(f))]) if len(thresholds) else 0.5


# --------------------------------------------------------------------------
# Training script
# --------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--zip", required=True, help="IEEE-CIS dataset ZIP")
    ap.add_argument("--rows", type=int, default=590540)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--out", default="Abdulwadod_HGNN_Results")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--neighbors", type=int, default=3)
    ap.add_argument("--hidden", type=int, default=48)
    ap.add_argument("--lambda-decay", type=float, default=0.02)
    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    os.makedirs(args.out, exist_ok=True)

    # Reproducibility.
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)

    # Data.
    df = load(args.zip, args.rows)
    x, y, t, keys, a, b = prepare(df)
    print("Dataset rows:", len(y), flush=True)
    print("Training samples:", a, flush=True)
    print("Validation samples:", b - a, flush=True)
    print("Test samples:", len(y) - b, flush=True)

    print("Constructing historical relation neighborhoods...", flush=True)
    nbr = build_past_neighbors(keys, t, a, b, args.neighbors)

    # Model, optimiser and class-weighted loss.
    model = HeterogeneousTemporalAttention(x.shape[1], args.hidden, args.lambda_decay)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    positives = max(float(y[:a].sum()), 1.0)
    negatives = float(a) - positives
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(negatives / positives))

    # Training.
    losses: List[float] = []
    start = time.perf_counter()
    for epoch in range(args.epochs):
        model.train()
        epoch_loss = []
        for ii, c, ne, age, mask in batches(
            np.arange(a), x, t, nbr, args.batch_size, True
        ):
            optimizer.zero_grad()
            loss = criterion(model(c, ne, age, mask), torch.from_numpy(y[ii]))
            loss.backward()
            optimizer.step()
            epoch_loss.append(loss.item())
        losses.append(float(np.mean(epoch_loss)))
        print(f"Epoch {epoch + 1}/{args.epochs} loss={losses[-1]:.6f}", flush=True)
    training_seconds = time.perf_counter() - start

    # Evaluation: threshold from validation, metrics on test.
    val = infer(model, np.arange(a, b), x, t, nbr, args.batch_size)
    test = infer(model, np.arange(b, len(y)), x, t, nbr, args.batch_size)
    threshold = best_f1_threshold(y[a:b], val)
    pred = test >= threshold

    # Batched inference latency.
    start_latency = time.perf_counter()
    _ = infer(model, np.arange(b, min(b + LATENCY_SAMPLE, len(y))), x, t, nbr, args.batch_size)
    elapsed = time.perf_counter() - start_latency
    measured = min(LATENCY_SAMPLE, len(y) - b)

    y_test = y[b:]
    result = {
        "model": "Sha2025_paper_based_HGNN",
        "replication_status": "paper-based, not exact author reproduction",
        "rows": len(y),
        "split": [a, b - a, len(y) - b],
        "epochs": args.epochs,
        "seed": args.seed,
        "test_fraud_count": int(y_test.sum()),
        "accuracy": float(accuracy_score(y_test, pred)),
        "auc_roc": float(roc_auc_score(y_test, test)),
        "auprc": float(average_precision_score(y_test, test)),
        "validation_auprc": float(average_precision_score(y[a:b], val)),
        "precision": float(precision_score(y_test, pred, zero_division=0)),
        "recall": float(recall_score(y_test, pred, zero_division=0)),
        "f1": float(f1_score(y_test, pred, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_test, pred).tolist(),
        "threshold": threshold,
        "parameters": sum(p.numel() for p in model.parameters()),
        "training_seconds": training_seconds,
        "inference_ms_per_transaction": elapsed / measured * 1000,
        "losses": losses,
        "relation_types": RELATIONS,
        "neighbors_per_relation": args.neighbors,
        "lambda_decay_per_day": args.lambda_decay,
        "smote_used": False,
        "published_reference": PUBLISHED_REFERENCE,
        "method_notes": (
            "Historical card, email, address and product relations. "
            "Training-only preprocessing and weighted BCE. No SMOTE."
        ),
    }

    # Save metrics, predictions and weights.
    with open(os.path.join(args.out, "results.json"), "w") as f:
        json.dump(result, f, indent=2)

    p, r, _ = precision_recall_curve(y_test, test)
    np.savez_compressed(
        os.path.join(args.out, "test_predictions.npz"),
        labels=y_test, scores=test, precision=p, recall=r,
    )
    np.savez_compressed(
        os.path.join(args.out, "validation_predictions.npz"),
        labels=y[a:b], scores=val,
    )
    torch.save(model.state_dict(), os.path.join(args.out, "model.pt"))

    print(json.dumps(result, indent=2), flush=True)
    print("HGNN training completed successfully.", flush=True)


if __name__ == "__main__":
    main()
