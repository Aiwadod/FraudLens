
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


class AdversarialAE(nn.Module):
    def __init__(self, d, hidden=48, latent=12):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Linear(d, hidden),
            nn.ReLU(),
            nn.Linear(hidden, latent)
        )

        self.decoder = nn.Sequential(
            nn.Linear(latent, hidden),
            nn.ReLU(),
            nn.Linear(hidden, d)
        )

        self.discriminator = nn.Sequential(
            nn.Linear(latent, 24),
            nn.ReLU(),
            nn.Linear(24, 1)
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))


def prepare(df):
    n = len(df)
    a = int(0.70 * n)
    b = int(0.85 * n)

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
            known = set(
                vals.iloc[:a].value_counts().head(30).index
            )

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

    return X, y, (a, b)


def reconstruction_error(rec, x, method):
    if method == 'mae':
        return torch.abs(rec - x).mean(dim=1)

    return ((rec - x) ** 2).mean(dim=1)


def score(model, x, device, method):
    model.eval()
    out = []

    with torch.no_grad():
        for s in range(0, len(x), 512):
            xb = torch.from_numpy(x[s:s + 512]).to(device)
            rec = model(xb)

            errors = reconstruction_error(rec, xb, method)
            out.append(errors.cpu().numpy())

    return np.concatenate(out)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument('--zip', required=True)
    parser.add_argument('--rows', type=int, default=590540)
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--hidden', type=int, default=48)
    parser.add_argument('--latent', type=int, default=12)
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--adv-weight', type=float, default=0.01)
    parser.add_argument('--reconstruction',
                        choices=['mse', 'mae'], default='mse')
    parser.add_argument('--device',
                        choices=['cpu', 'cuda', 'auto'], default='cpu')
    parser.add_argument('--out', default='M3_Results/AAE_Run')

    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    if args.device == 'auto':
        device = torch.device(
            'cuda' if torch.cuda.is_available() else 'cpu'
        )
    else:
        device = torch.device(args.device)

    print('Device:', device, flush=True)

    df = load(args.zip, args.rows)
    X, y, (a, b) = prepare(df)

    model = AdversarialAE(
        X.shape[1],
        args.hidden,
        args.latent
    ).to(device)

    optg = torch.optim.Adam(
        list(model.encoder.parameters()) +
        list(model.decoder.parameters()),
        lr=args.lr
    )

    optd = torch.optim.Adam(
        model.discriminator.parameters(),
        lr=args.lr
    )

    loader = DataLoader(
        TensorDataset(
            torch.from_numpy(X[:a]),
            torch.from_numpy(y[:a])
        ),
        batch_size=args.batch_size,
        shuffle=True
    )

    bce = nn.BCEWithLogitsLoss()
    losses = []

    if device.type == 'cuda':
        torch.cuda.synchronize()

    start = time.perf_counter()

    for epoch in range(args.epochs):
        model.train()
        batchloss = []

        for xb, yb in loader:
            xb = xb[yb == 0].to(device)

            if len(xb) == 0:
                continue

            if args.adv_weight > 0:
                z = model.encoder(xb)
                real = torch.randn_like(z)

                optd.zero_grad()

                real_logits = model.discriminator(real)
                fake_logits = model.discriminator(z.detach())

                dl = (
                    bce(real_logits, torch.ones_like(real_logits)) +
                    bce(fake_logits, torch.zeros_like(fake_logits))
                )

                dl.backward()
                optd.step()

            optg.zero_grad()

            z = model.encoder(xb)
            rec = model.decoder(z)

            loss = reconstruction_error(
                rec, xb, args.reconstruction
            ).mean()

            if args.adv_weight > 0:
                logits = model.discriminator(z)

                adv_loss = bce(
                    logits,
                    torch.ones_like(logits)
                )

                loss = loss + args.adv_weight * adv_loss

            loss.backward()
            optg.step()

            batchloss.append(loss.detach().item())

        losses.append(float(np.mean(batchloss)))

        print(
            f'Epoch {epoch + 1}/{args.epochs} '
            f'loss={losses[-1]:.6f}',
            flush=True
        )

    if device.type == 'cuda':
        torch.cuda.synchronize()

    training_seconds = time.perf_counter() - start

    val = score(
        model, X[a:b], device, args.reconstruction
    )

    test = score(
        model, X[b:], device, args.reconstruction
    )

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
        'model': 'Adversarial_AE',
        'seed': args.seed,
        'device': str(device),
        'rows': len(y),
        'split': [a, b - a, len(y) - b],
        'input_features': X.shape[1],
        'test_fraud_count': int(y[b:].sum()),
        'epochs': args.epochs,
        'hidden_size': args.hidden,
        'latent_size': args.latent,
        'batch_size': args.batch_size,
        'learning_rate': args.lr,
        'adversarial_weight': args.adv_weight,
        'reconstruction': args.reconstruction,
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
        'accuracy': float(
            accuracy_score(y[b:], pred)
        ),
        'roc_auc': float(
            roc_auc_score(y[b:], test)
        ),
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
        os.path.join(args.out, 'validation_predictions.npz'),
        labels=y[a:b],
        scores=val
    )

    np.savez_compressed(
        os.path.join(args.out, 'test_predictions.npz'),
        labels=y[b:],
        scores=test,
        precision=p,
        recall=r
    )

    torch.save(
        model.state_dict(),
        os.path.join(args.out, 'model.pt')
    )

    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
