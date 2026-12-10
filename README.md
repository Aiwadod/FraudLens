# FraudLens: Detecting and Risk-Scoring Card-Not-Present Payment Fraud with Deep Learning

FraudLens compares five deep learning approaches on the full **IEEE-CIS Fraud Detection** dataset (590,540 transactions, 3.5% fraud). It uses a strict time-ordered split and turns model scores into four risk levels that an analyst could act on.

The benchmark is a **paper-based Heterogeneous Graph Neural Network (HGNN)** that I built from Sha et al. (2025). It is compared against four team-built models: an ANN, a 1D-CNN, a GRU with attention and an adversarial autoencoder.

[![Kaggle](https://img.shields.io/badge/Kaggle-reproducible%20notebook-20BEFF?logo=kaggle)](https://www.kaggle.com/code/abdulwadodbadogaish/fraudlens-m3-all-solutions)
![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)

**Live demo:** <https://aiwadod.github.io/FraudLens/demo/>

> Course project for CEAI412 Deep Learning at the University of Jeddah (Fall 2026).

---

## Key findings

- **Complexity did not buy accuracy.** The GRU, ANN and CNN finish within **0.005 AUPRC** of each other. The CNN gets there with only **4,993 parameters**, about 17× fewer than the ANN.
- **The graph model ranks well overall but not at the top.** The HGNN has the **best ROC-AUC (0.822)**. Its AUPRC is lower, because precision drops among the highest-scored transactions.
- **Risk bands work.** For every supervised model, the observed fraud rate rises from about 1.5% in the LOW band to **54–70% in the CRITICAL band**.
- **Seed and hardware matter.** Re-running the same seed on a different GPU changed the order of the top three models. The differences between them are therefore within run-to-run variation.

## Results

All five models were re-run from scratch in one public Kaggle notebook (Version 8, NVIDIA T4). They were scored on the same held-out test period: the last 15% of transactions in time, 88,581 transactions of which 3,083 are fraud.

| Model | Author | AUPRC ↑ | ROC-AUC | F1 | Precision | Recall | Params | Train (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| ANN + entity embeddings | Abdullah Bafageeh | 0.3221 | 0.7843 | **0.3672** | 0.3862 | **0.3500** | 83,913 | 258.5 |
| 1D-CNN (grouped history) | Fahad Alharthi | 0.3187 | 0.7994 | 0.3544 | **0.4036** | 0.3159 | 4,993 | **56.9** |
| GRU + masked attention | Majed Alansari | **0.3228** | 0.7987 | 0.3530 | 0.3863 | 0.3250 | 5,154 | 153.1 |
| Adversarial autoencoder | Mohammed Bahamdien | 0.0612 | 0.6228 | 0.1008 | 0.1290 | 0.0827 | 3,440 | 158.7 |
| **Paper-based HGNN (SOA)** | **Abdulwadod Badogaish** | 0.2854 | **0.8222** | 0.3235 | 0.3266 | 0.3205 | 15,745 | 133.3 |

A random ranking scores an AUPRC of about 0.035, which equals the fraud rate. Classification thresholds were chosen on validation data only. Raw numbers are in [`results/final/v8_results.json`](results/final/v8_results.json).

<p align="center">
  <img src="results/final/figures/PR_Comparison.png" width="70%" alt="Precision-recall curves of the five models">
</p>

### Risk scoring

Thresholds come from the 80th, 95th and 99th percentiles of each model's **validation** scores. They are then applied unchanged to the test set. The table shows the observed fraud rate (%) in each band.

| Model | LOW | ELEVATED | HIGH | CRITICAL |
|---|---:|---:|---:|---:|
| ANN | 1.54 | 4.97 | 20.77 | **70.18** |
| CNN | 1.54 | 5.36 | 12.85 | 67.77 |
| GRU | 1.52 | 5.11 | 17.12 | 61.04 |
| AAE | 2.90 | 4.37 | 6.53 | 16.69 |
| HGNN | 1.37 | 6.08 | 14.42 | 54.25 |

The four bands map to these proposed actions:
- **LOW:** approve.
- **ELEVATED:** approve and flag.
- **HIGH:** request additional authentication.
- **CRITICAL:** decline and investigate.

These are offline proposals and have not been deployed. Band rates are observed frequencies, not calibrated probabilities.

---

## The SOA benchmark: paper-based HGNN

My part of the project was the state-of-the-art benchmark. I implemented the main ideas of:

> Q. Sha et al., *Detecting Credit Card Fraud via Heterogeneous Graph Neural Networks with Graph Attention*, [arXiv:2504.08183](https://arxiv.org/abs/2504.08183), 2025.

**How it works** ([`src/Abdulwadod_Paper_Based_HGNN.py`](src/Abdulwadod_Paper_Based_HGNN.py)):

1. **Heterogeneous temporal graph.** Each transaction is linked to its 3 most recent **earlier** transactions in each of four relations: same card, same e-mail domain, same address and product, same product and card network. The graph is stored implicitly as an array of shape `(n, 4, 3)` holding neighbour indices, so it needs no graph library and never looks into the future.
2. **Relation-specific attention.** Each relation has its own projection and GAT-style attention vector, so a shared card and a shared e-mail domain are weighted differently.
3. **Temporal decay.** Attention logits are reduced by `λ · age_in_days` with `λ = 0.02`, so recent behaviour counts more.
4. **Imbalance handling without SMOTE.** The loss is weighted binary cross-entropy with `pos_weight ≈ 27`, which is the ratio of genuine to fraud transactions in the training part.
5. **Leakage control.** Imputation, frequency encoding and scaling are fitted on the training part only. History is reset at each split boundary, and the decision threshold is chosen on validation data.

**Compared with the paper:**

| | Sha et al. (2025) | This implementation |
|---|---|---|
| Parameters | ~3.9 M | 15.7 K |
| Evaluation split | as described in the paper | strict chronological 70/15/15 |
| Class imbalance | SMOTE | weighted BCE |
| ROC-AUC | 0.921 (reported) | 0.822 (held-out future period) |

The published figures come from a different protocol. They are listed for context and are not reproduced results.

**What the experiments showed (development runs, seed 42):**
- More epochs hurt: test AP fell from 0.289 at 10 epochs to 0.254 at 40.
- Removing temporal decay slightly *improved* AP. We kept decay to stay close to the paper, and we report this result openly.

A walkthrough of the code, part by part, is in [`docs/HGNN_Code_Guide.pdf`](docs/HGNN_Code_Guide.pdf).

---

## Reproduce

### Option 1: Kaggle (recommended)

Open the [Kaggle notebook](https://www.kaggle.com/code/abdulwadodbadogaish/fraudlens-m3-all-solutions), attach the IEEE-CIS competition data and click **Run All**. A full run takes about 15 minutes on a T4 GPU.

### Option 2: local

```bash
git clone https://github.com/Aiwadod/FraudLens.git
cd FraudLens
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Download `train_transaction.csv` from the [competition page](https://www.kaggle.com/competitions/ieee-fraud-detection/data), then zip it:

```bash
zip ieee-fraud-detection.zip train_transaction.csv
```

Run each model from the repository root:

```bash
python src/Abdullah_ANN_M3.py   --zip ieee-fraud-detection.zip --rows 590540 --epochs 40 --seed 42 --device cuda --out M3_Results/ANN_40Epochs_Seed42
python src/Fahad_CNN_Ablation.py --zip ieee-fraud-detection.zip --rows 590540 --epochs 10 --seed 42 --device cuda --loss bce --no-dilation --out M3_Results/CNN_Ablation_NoDilation_BCE_Seed42
python src/Majed_GRU_M3.py      --zip ieee-fraud-detection.zip --rows 590540 --epochs 20 --seed 42 --loss bce --mask-attention --out M3_Results/GRU_Ablation_MaskedAttention_BCE_Seed42
python src/Mohammed_AAE_M3.py   --zip ieee-fraud-detection.zip --rows 590540 --epochs 20 --seed 42 --device cpu --out M3_Results/AAE_M3_20Epochs_Seed42
python src/Abdulwadod_Paper_Based_HGNN.py --zip ieee-fraud-detection.zip --rows 590540 --epochs 10 --seed 42 --out M3_Results/HGNN_10Epochs_Seed42
python src/Final_Comparison.py   # tables and figures in M3_Results/Final_Comparison
```

GPU training is not bit-for-bit reproducible, so expect small differences in the fourth decimal place.

## Repository structure

```
FraudLens/
├── src/                          training, evaluation and risk-scoring scripts
│   ├── Abdulwadod_Paper_Based_HGNN.py   SOA benchmark (HGNN)
│   ├── Abdullah_ANN_M3.py               ANN with entity embeddings
│   ├── Fahad_CNN_Ablation.py            grouped 1D-CNN
│   ├── Majed_GRU_M3.py                  GRU with masked attention
│   ├── Mohammed_AAE_M3.py               adversarial autoencoder
│   ├── Final_Comparison.py              cross-model tables and figures
│   └── *_Risk_Scoring.py, HGNN_*.py     risk bands, latency, plots
├── notebooks/FraudLens_M3_Final.ipynb   end-to-end notebook (same as Kaggle)
├── results/final/                       final numbers (JSON) and figures
├── docs/FraudLens_Report.pdf            full project report
└── docs/HGNN_Code_Guide.pdf             HGNN code walkthrough
```

## Limitations

- **One test period.** The results come from a single chronological test period, with no second, later period to confirm them.
- **Approximate identities.** The dataset has no verified customer ID. Histories and graph links therefore use approximate card and address keys.
- **Different inputs per model.** The models do not share identical feature sets, so the comparison is between complete approaches, not architectures alone.
- **Model-only latency.** Latency was measured for the model alone, one transaction at a time, on CPU and GPU, with separate benchmark scripts. Feature and graph preparation are not included.
- **Uneven threshold search.** The four team models search the threshold over 80 validation quantiles, while the HGNN uses the exact best-F1 point on validation.

## Team

| Member | Contribution |
|---|---|
| **Abdulwadod Badogaish** | SOA research lead: literature review, paper-based HGNN, cross-model evaluation |
| Abdullah Bafageeh | ANN with entity embeddings |
| Fahad Alharthi | Grouped 1D-CNN |
| Majed Alansari | GRU with masked attention |
| Mohammed Bahamdien | Adversarial autoencoder |

Instructor: Dr. Hammam AlGhamdi. Course: CEAI412 Deep Learning, College of Computer Science and Engineering, University of Jeddah.

## References

1. IEEE-CIS Fraud Detection, Kaggle, 2019. <https://www.kaggle.com/competitions/ieee-fraud-detection>
2. Q. Sha et al., "Detecting Credit Card Fraud via Heterogeneous Graph Neural Networks with Graph Attention," arXiv:2504.08183, 2025.
3. A. Dal Pozzolo et al., "Credit Card Fraud Detection: A Realistic Modeling and a Novel Learning Strategy," IEEE TNNLS, 2018.
4. J. Jurgovsky et al., "Sequence classification for credit-card fraud detection," Expert Systems with Applications, 2018.

The full list of 16 references is in the [report](docs/FraudLens_Report.pdf).
