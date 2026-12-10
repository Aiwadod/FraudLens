
import argparse
import json
import os
import random
import time
import zipfile

import numpy as np
import pandas as pd
import torch

from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    accuracy_score,
    roc_auc_score
)


def load(path, rows):
    cols = [
        'TransactionID', 'TransactionDT', 'TransactionAmt',
        'isFraud', 'ProductCD', 'card1', 'card2', 'card3',
        'card4', 'card5', 'card6', 'addr1', 'addr2',
        'dist1', 'C1', 'C2', 'D1', 'D2', 'V1', 'V2',
        'V3', 'P_emaildomain', 'R_emaildomain'
    ]

    with zipfile.ZipFile(path) as archive:
        with archive.open('train_transaction.csv') as f:
            df = pd.read_csv(
                f,
                usecols=lambda c: c in cols,
                nrows=rows,
                low_memory=False
            )

    return df.sort_values('TransactionDT').reset_index(drop=True)


class DilatedCNN(nn.Module):
    def __init__(self, d, use_dilation=True):
        super().__init__()

        dilation = 2 if use_dilation else 1

        self.net = nn.Sequential(
            nn.Conv1d(d, 32, 3, padding=1),
            nn.ReLU(),
            nn.Conv1d(
                32, 32, 3,
                padding=dilation,
                dilation=dilation
            ),
            nn.ReLU(),
            nn.AdaptiveMaxPool1d(1)
        )

        self.fc = nn.Linear(32, 1)

    def forward(self, x):
        return self.fc(
            self.net(x.transpose(1, 2)).squeeze(-1)
        ).flatten()


def prepare(df):
    df = df.sort_values('TransactionDT').reset_index(drop=True)

    n = len(df)
    a = int(.7 * n)
    b = int(.85 * n)

    keys = df[
        ['card1', 'card2', 'card3', 'card4',
         'card5', 'card6', 'addr1']
    ].fillna('__NA__').astype(str).agg('|'.join, axis=1).to_numpy()

    raw = df.drop(
        columns=['TransactionID', 'TransactionDT', 'isFraud']
    )

    num = raw.select_dtypes(include='number').copy()

    for col in num:
        med = num[col].iloc[:a].median()
        num[col] = num[col].fillna(
            float(med) if pd.notna(med) else 0
        )

    for col in ['ProductCD', 'card4', 'card6', 'P_emaildomain']:
        if col in raw:
            vals = raw[col].fillna('__NA__').astype(str)
            known = set(vals.iloc[:a].value_counts().head(30).index)

            num[col + '_code'] = pd.Categorical(
                vals.where(vals.isin(known), '__OTHER__'),
                categories=sorted(known | {'__OTHER__'})
            ).codes

    scaler = StandardScaler()

    X = num.to_numpy(np.float32)
    X[:a] = scaler.fit_transform(X[:a])
    X[a:] = scaler.transform(X[a:])
    X = np.nan_to_num(np.clip(X, -8, 8))

    y = df.isFraud.to_numpy(np.float32)

    W = np.zeros((n, 6, X.shape[1]), np.float32)

    for lo, hi in [(0, a), (a, b), (b, n)]:
        histories = {}

        for i in range(lo, hi):
            h = histories.get(keys[i], [])
            inds = (h + [i])[-6:]
            W[i, -len(inds):] = X[inds]
            histories[keys[i]] = inds

    return X, W, y, (a, b)


def focal(logit, y):
    b = nn.functional.binary_cross_entropy_with_logits(
        logit, y, reduction='none'
    )

    p = torch.exp(-b)

    return ((1 - p) ** 2 * b).mean()


def score(model, x):
    model.eval()

    out = []
    device = next(model.parameters()).device

    with torch.no_grad():
        for s in range(0, len(x), 512):
            z = torch.from_numpy(x[s:s + 512]).to(device)
            p = torch.sigmoid(model(z))
            out.append(p.cpu().numpy())

    return np.concatenate(out)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument('--zip', required=True)
    parser.add_argument('--rows', type=int, default=12000)
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--out', default='results_cnn_ablation')
    parser.add_argument('--seed', type=int, default=42)

    parser.add_argument(
        '--device',
        choices=['cpu', 'cuda'],
        default='cuda'
    )

    parser.add_argument(
        '--loss',
        choices=['focal', 'bce'],
        default='focal'
    )

    parser.add_argument(
        '--no-dilation',
        action='store_true'
    )

    args = parser.parse_args()

    device = torch.device(args.device)

    os.makedirs(args.out, exist_ok=True)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)

    df = load(args.zip, args.rows)

    X, W, y, (a, b) = prepare(df)

    model = DilatedCNN(
        X.shape[1],
        use_dilation=not args.no_dilation
    ).to(device)

    opt = torch.optim.Adam(model.parameters(), lr=.001)

    loader = DataLoader(
        TensorDataset(
            torch.from_numpy(W[:a]),
            torch.from_numpy(y[:a])
        ),
        batch_size=256,
        shuffle=True
    )

    losses = []

    if device.type == 'cuda':
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    start = time.perf_counter()

    for epoch in range(args.epochs):
        model.train()
        batchloss = []

        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)

            opt.zero_grad()

            logits = model(xb)

            if args.loss == 'bce':
                loss = nn.functional.binary_cross_entropy_with_logits(
                    logits, yb
                )
            else:
                loss = focal(logits, yb)

            loss.backward()
            opt.step()

            batchloss.append(float(loss.detach()))

        losses.append(float(np.mean(batchloss)))

        print(
            f'Epoch {epoch + 1}/{args.epochs} '
            f'loss={losses[-1]:.6f}',
            flush=True
        )

    if device.type == 'cuda':
        torch.cuda.synchronize()

    training_seconds = time.perf_counter() - start

    peak_mb = (
        torch.cuda.max_memory_allocated() / 1024 ** 2
        if device.type == 'cuda' else None
    )

    val = score(model, W[a:b])
    test = score(model, W[b:])

    thresholds = np.unique(
        np.quantile(val, np.linspace(.5, .999, 80))
    )

    threshold = max(
        thresholds,
        key=lambda q: f1_score(
            y[a:b], val >= q, zero_division=0
        )
    )

    pred = test >= threshold

    p, r, _ = precision_recall_curve(y[b:], test)

    result = {
        'model': 'CNN_Grouped',
        'loss_function': args.loss,
        'dilation': not args.no_dilation,
        'rows': len(y),
        'split': [a, b - a, len(y) - b],
        'test_fraud_count': int(y[b:].sum()),
        'epochs': args.epochs,
        'validation_auprc': float(
            average_precision_score(y[a:b], val)
        ),
        'auprc': float(average_precision_score(y[b:], test)),
        'precision': float(precision_score(
            y[b:], pred, zero_division=0
        )),
        'recall': float(recall_score(
            y[b:], pred, zero_division=0
        )),
        'f1': float(f1_score(
            y[b:], pred, zero_division=0
        )),
        'confusion_matrix': confusion_matrix(
            y[b:], pred, labels=[0, 1]
        ).tolist(),
        'threshold': float(threshold),
        'parameters': sum(
            p.numel() for p in model.parameters()
        ),
        'training_seconds': round(training_seconds, 2),
        'losses': losses,
        'seed': args.seed,
        'device': str(device),
        'accuracy': float(accuracy_score(y[b:], pred)),
        'roc_auc': float(roc_auc_score(y[b:], test)),
        'peak_training_gpu_mib': peak_mb
    }

    np.savez_compressed(
        os.path.join(args.out, 'validation_predictions.npz'),
        labels=y[a:b],
        scores=val,
        transaction_ids=df.TransactionID.to_numpy()[a:b]
    )

    np.savez_compressed(
        os.path.join(args.out, 'test_predictions.npz'),
        labels=y[b:],
        scores=test,
        precision=p,
        recall=r,
        transaction_ids=df.TransactionID.to_numpy()[b:]
    )

    with open(os.path.join(args.out, 'results.json'), 'w') as f:
        json.dump(result, f, indent=2)

    torch.save(
        model.state_dict(),
        os.path.join(args.out, 'model.pt')
    )

    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
