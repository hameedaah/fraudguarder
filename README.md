# FraudGuarder

**Multi-class machine learning for suspicious mobile banking transaction monitoring**

FraudGuarder is a Computer Science final-year research project that evaluates machine learning approaches to financial transaction risk classification. It combines anomaly detection, supervised learning and a Streamlit dashboard to monitor transactions in a simulated real-time environment.

Instead of treating transactions as either fraudulent or legitimate, FraudGuarder assigns one of three risk levels to support more informative transaction monitoring.

## Results at a glance

| Metric | Result |
|---|---:|
| Datasets evaluated | 4 |
| Classifiers compared | 3 |
| XGBoost mean validation multi-class AUC (MAUC) | 0.9857 |
| XGBoost mean validation High Risk recall | 0.8518 |
| Random Forest mean validation Macro F1-score | 0.9003 |
| Reserved PaySim test transactions replayed | 5,000 |

XGBoost was selected for the dashboard because it achieved the highest mean validation MAUC across the four datasets. Random Forest performed better on mean High Risk precision and Macro F1, illustrating the trade-off between detection sensitivity and false alerts.

## Features

- Data preprocessing and feature engineering across four financial transaction datasets.
- Anomaly-based risk-label construction using Isolation Forest.
- Comparative evaluation of Random Forest, Linear SVM and XGBoost.
- Class weighting to address imbalanced risk classes.
- Streamlit dashboard with sequential transaction replay, risk predictions, prediction confidence, High Risk alerts and risk distributions.
- Manual transaction scoring and prediction-latency monitoring.

## Technology stack

Python · NumPy · Pandas · scikit-learn · XGBoost · Streamlit · Jupyter Notebooks

## Methodology

```mermaid
flowchart TD
    A[Financial transaction datasets] --> B[Dataset preparation and stratified split]
    B --> C[Isolation Forest fitted on non-fraudulent training data]
    C --> D[Three-class risk label construction]
    D --> E[Feature transformation and model training]
    E --> F[Random Forest]
    E --> G[Linear SVM]
    E --> H[XGBoost]
    F --> I[Validation metrics and model comparison]
    G --> I
    H --> I
    I --> J[Selected XGBoost model for PaySim]
    J --> K[Streamlit dashboard and held-out transaction replay]
```

Each dataset was divided into stratified training (70%), validation (15%) and test (15%) partitions. Learned preprocessing transformations were fitted on training data and applied to validation and test partitions.

Isolation Forest was fitted on non-fraudulent training transactions, using an anomaly threshold derived from the 95th percentile of training anomaly scores. The fitted detector and threshold were applied without refitting to validation and test transactions.

| Risk level | Label | Definition |
|---|---:|---|
| Low Risk | 0 | Originally non-fraudulent and not identified as anomalous |
| Medium Risk | 1 | Originally non-fraudulent but identified as anomalous by Isolation Forest |
| High Risk | 2 | Originally labelled fraudulent |

Medium Risk is an anomaly-based proxy label, not independently confirmed fraud.

## Datasets

| Dataset | Source |
|---|---|
| PaySim | Kaggle — Synthetic Financial Datasets for Fraud Detection |
| BankSim | Kaggle — Synthetic Data from a Financial Payment System |
| IEEE-CIS Fraud Detection | Kaggle — IEEE-CIS Fraud Detection competition |
| European Credit Card Fraud | Kaggle — Credit Card Fraud Detection |

Raw datasets are not included in the repository because of their size and distribution requirements. Download them separately and place them in `datasets/` to reproduce the training experiments. Match filenames to the notebook paths or update those paths as necessary. For IEEE-CIS, the preprocessing workflow combines the required transaction and identity data.

## Model evaluation

Mean **validation** performance across the four datasets:

| Metric | XGBoost | Random Forest | Linear SVM |
|---|---:|---:|---:|
| Multi-class AUC (MAUC) | **0.9857** | 0.9722 | 0.9518 |
| Macro F1 | 0.8531 | **0.9003** | 0.7507 |
| High Risk recall | **0.8518** | 0.7189 | 0.6285 |
| High Risk precision | 0.6341 | **0.9332** | 0.5718 |
| High Risk F1 | 0.6930 | **0.7965** | 0.5844 |
| Accuracy | 0.9664 | **0.9861** | 0.9522 |

MAUC was the primary model-selection metric. The validation results were used for model selection; they should not be interpreted as independent live-system or production test performance.

## Dashboard

The FraudGuarder dashboard uses the selected PaySim XGBoost model. It supports:

- Sequential replay of reserved historical test transactions.
- Live-updating transaction feed with risk class and prediction confidence.
- High Risk alerts and a cumulative risk distribution.
- Summary indicators and model-inference latency measurements.
- Manual transaction scoring using transaction characteristics.

An initial 99-transaction simulation reported approximately 3.29 ms average model-prediction latency per transaction under the tested conditions. This is model-inference latency, not an end-to-end production banking latency benchmark.

### Monitoring Dashboard

![FraudGuarder Dashboard](docs/images/dashboard.png)

### Transaction Monitoring and Risk Alerts

![Risk Monitoring](docs/images/risk-monitoring.png)

### Manual Transaction Scoring

![Manual Scoring](docs/images/manual-scoring.png)
## Project structure

```text
fraudguarder/
├── dashboard/                  # Streamlit application and styling
│   ├── app.py
│   └── style.css
├── datasets/                   # Local raw datasets (download separately)
├── notebooks/                  # Dataset-specific experiments
│   ├── 01_paysim.ipynb
│   ├── 02_banksim.ipynb
│   ├── 03_ieee_cis.ipynb
│   ├── 04_european_creditcard.ipynb
│   └── 05_model_comparison.ipynb
├── results/                    # Exported evaluation results
├── saved_models/paysim/        # Selected model and preprocessing artefacts
│   ├── xgb.pkl
│   ├── scaler.pkl
│   ├── feature_names.json
│   └── preprocessing_metadata.json
├── simulation_data/paysim/     # Reserved transaction replay data
│   ├── X_test_sample.npy
│   ├── y_test_sample.npy
│   ├── display_meta_sample.csv
│   └── metadata.json
├── src/                        # Reusable ML utilities
│   ├── __init__.py
│   ├── evaluation.py
│   ├── preprocessing.py
│   ├── simulation.py
│   └── training_pipeline.py
├── requirements.txt
└── README.md
```

## Getting started

### 1. Clone the repository

```bash
git clone https://github.com/hameedaah/fraudguarder.git
cd fraudguarder
```

### 2. Create and activate a virtual environment

Windows (PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

macOS/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Run the dashboard

From the project root:

```bash
streamlit run dashboard/app.py
```

The dashboard expects the PaySim model, preprocessing artefacts and replay data under `saved_models/paysim/` and `simulation_data/paysim/`. Ensure those files are available locally before launching it.

### 5. Reproduce the experiments (optional)

To retrain and compare models, download the four datasets and place them in `datasets/`. Open and run the dataset-specific notebooks in order:

1. `notebooks/01_paysim.ipynb`
2. `notebooks/02_banksim.ipynb`
3. `notebooks/03_ieee_cis.ipynb`
4. `notebooks/04_european_creditcard.ipynb`
5. `notebooks/05_model_comparison.ipynb`

Run the comparison notebook after the dataset experiments have generated their validation results.

## Limitations and future work

- The evaluation uses historical datasets and simulated transaction replay rather than live banking infrastructure.
- Medium Risk labels are inferred anomaly labels and do not represent independently verified suspicious activity.
- Performance varies across datasets and metrics; further testing is required before operational use.
- Future work may explore live-stream evaluation, scalability, adaptive anomaly thresholds, explainable predictions and analyst feedback.

## Research context

This project was developed as undergraduate final-year research. An associated research manuscript has been prepared but is not published. The repository documents the implemented system; the unpublished manuscript is not included here.

**Project maintainer:** [Hameedat Abdussalam](https://github.com/hameedaah)
