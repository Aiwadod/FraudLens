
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


class AttentionGRU(nn.Module):
    def __init__(self, d, hidden=32, masked=False):
        super().__init__()
        self.masked = masked
        self.gru = nn.GRU(d, hidden, batch_first=True)
        self.att = nn.Linear(hidden, 1)
        self.fc = nn.Linear(hidden, 1)

    def forward(self, x, mask=None):
        h, _ = self.gru(x)
        attention = self.att(h)

        if self.masked and mask is not None:
            attention = attention.masked_fill(
                ~mask.unsqueeze(-1), float('-inf')
            )

        w = torch.softmax(attention, dim=1)
        return self.fc((h * w).sum(1)).flatten()


def prepare(df):
    df = df.sort_values('TransactionDT').reset_index(drop=True)

    n = len(df)
    a = int(0.70 * n)
    b = int(0.85 * n)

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
    ids = df.TransactionID.to_numpy()

    W = np.zeros((n, 6, X.shape[1]), np.float32)
    masks = np.zeros((n, 6), dtype=bool)

    for lo, hi in [(0, a), (a, b), (b, n)]:
        histories = {}

        for i in range(lo, hi):
            h = histories.get(keys[i], [])
            inds = (h + [i])[-6:]

            W[i, -len(inds):] = X[inds]
            masks[i, -len(inds):] = True
            histories[keys[i]] = inds

    return W, masks, y, ids, (a, b)


def focal(logits, y):
    b = nn.functional.binary_cross_entropy_with_logits(
        logits, y, reduction='none'
    )
    p = torch.exp(-b)
    return ((1 - p) ** 2 * b).mean()


def score(model, x, masks, device):
    model.eval()
    out = []

    with torch.no_grad():
        for s in range(0, len(x), 512):
            xb = torch.from_numpy(x[s:s + 512]).to(device)
            mb = torch.from_numpy(masks[s:s + 512]).to(device)

            logits = model(xb, mb)
            out.append(torch.sigmoid(logits).cpu().numpy())

    return np.concatenate(out)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument('--zip', required=True)
    parser.add_argument('--rows', type=int, default=590540)
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--hidden', type=int, default=32)
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--loss', choices=['focal', 'bce'], default='focal')
    parser.add_argument('--mask-attention', action='store_true')
    parser.add_argument('--out', default='M3_Results/GRU_Baseline_Seed42')

    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device(
        'cuda' if torch.cuda.is_available() else 'cpu'
    )

    print('Device:', device, flush=True)

    if device.type == 'cuda':
        print('GPU:', torch.cuda.get_device_name(0), flush=True)

    print('Loading dataset...', flush=True)
    df = load(args.zip, args.rows)

    print('Preparing transaction sequences...', flush=True)
    W, masks, y, ids, (a, b) = prepare(df)

    print('Input shape:', W.shape, flush=True)
    print('Split:', a, b - a, len(y) - b, flush=True)

    model = AttentionGRU(
        W.shape[2],
        hidden=args.hidden,
        masked=args.mask_attention
    ).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.lr
    )

    loader = DataLoader(
        TensorDataset(
            torch.from_numpy(W[:a]),
            torch.from_numpy(masks[:a]),
            torch.from_numpy(y[:a])
        ),
        batch_size=args.batch_size,
        shuffle=True,
        pin_memory=(device.type == 'cuda')
    )

    losses = []

    if device.type == 'cuda':
        torch.cuda.synchronize()

    start = time.perf_counter()

    for epoch in range(args.epochs):
        model.train()
        batch_losses = []

        for xb, mb, yb in loader:
            xb = xb.to(device)
            mb = mb.to(device)
            yb = yb.to(device)

            optimizer.zero_grad()
            logits = model(xb, mb)

            if args.loss == 'focal':
                loss = focal(logits, yb)
            else:
                loss = nn.functional.binary_cross_entropy_with_logits(
                    logits, yb
                )

            loss.backward()
            optimizer.step()

            batch_losses.append(loss.detach())

        epoch_loss = torch.stack(batch_losses).mean().item()
        losses.append(epoch_loss)

        print(
            f'Epoch {epoch + 1}/{args.epochs} '
            f'loss={epoch_loss:.6f}',
            flush=True
        )

    if device.type == 'cuda':
        torch.cuda.synchronize()

    training_seconds = time.perf_counter() - start

    print('Evaluating validation and test sets...', flush=True)

    val = score(model, W[a:b], masks[a:b], device)
    test = score(model, W[b:], masks[b:], device)

    thresholds = np.unique(
        np.quantile(val, np.linspace(0.5, 0.999, 80))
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
        'model': 'GRU_Grouped',
        'seed': args.seed,
        'device': str(device),
        'rows': len(y),
        'split': [a, b - a, len(y) - b],
        'input_features': W.shape[2],
        'sequence_length': W.shape[1],
        'test_fraud_count': int(y[b:].sum()),
        'epochs': args.epochs,
        'hidden_size': args.hidden,
        'batch_size': args.batch_size,
        'learning_rate': args.lr,
        'loss_function': args.loss,
        'masked_attention': args.mask_attention,
        'validation_auprc': float(
            average_precision_score(y[a:b], val)
        ),
        'auprc': float(
            average_precision_score(y[b:], test)
        ),
        'precision': float(
            precision_score(y[b:], pred, zero_division=0)
        ),
        'recall': float(
            recall_score(y[b:], pred, zero_division=0)
        ),
        'f1': float(
            f1_score(y[b:], pred, zero_division=0)
        ),
        'accuracy': float(accuracy_score(y[b:], pred)),
        'roc_auc': float(roc_auc_score(y[b:], test)),
        'confusion_matrix': confusion_matrix(
            y[b:], pred, labels=[0, 1]
        ).tolist(),
        'threshold': float(threshold),
        'parameters': sum(
            v.numel() for v in model.parameters()
        ),
        'training_seconds': round(training_seconds, 2),
        'losses': losses
    }

    with open(os.path.join(args.out, 'results.json'), 'w') as f:
        json.dump(result, f, indent=2)

    np.savez_compressed(
        os.path.join(args.out, 'test_predictions.npz'),
        labels=y[b:],
        scores=test,
        precision=p,
        recall=r,
        transaction_ids=ids[b:]
    )

    np.savez_compressed(
        os.path.join(args.out, 'validation_predictions.npz'),
        labels=y[a:b],
        scores=val,
        transaction_ids=ids[a:b]
    )

    torch.save(
        model.state_dict(),
        os.path.join(args.out, 'model.pt')
    )

    print(json.dumps(result, indent=2), flush=True)
    print('Results saved to:', args.out, flush=True)


if __name__ == '__main__':
    main()
