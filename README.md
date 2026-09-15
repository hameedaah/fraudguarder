# FraudGuarder

FraudGuarder is a machine-learning fraud detection project for classifying financial transactions into three risk levels:

- **Low Risk**
- **Medium Risk**
- **High Risk**

The project evaluates three classifiers across four financial transaction datasets and deploys the selected model in a Streamlit dashboard for simulated real-time monitoring and custom transaction scoring.

## Overview

FraudGuarder extends conventional binary fraud detection by representing transaction risk as a three-class problem.

The risk labels are constructed as follows:

- **Low Risk (0):** non-fraudulent transactions without anomalous behaviour.
- **Medium Risk (1):** non-fraudulent transactions identified as anomalous using Isolation Forest.
- **High Risk (2):** transactions originally labelled as fraudulent.

Three machine-learning classifiers are evaluated:

- Random Forest
- Linear Support Vector Machine
- XGBoost

Model comparison is performed across four datasets using:

- Multi-Class AUC (MAUC)
- Macro F1
- High-Risk Recall
- High-Risk Precision

XGBoost is selected for the deployed FraudGuarder application. The current frontend uses the **PaySim dataset and XGBoost model only**.

## Datasets

The datasets are **not included in this repository** because of their size and distribution requirements.

They can be downloaded from Kaggle:

| Dataset | Source |
| --- | --- |
| PaySim | [Synthetic Financial Datasets for Fraud Detection](https://www.kaggle.com/datasets/ealaxi/paysim1) |
| BankSim | [Synthetic Data from a Financial Payment System](https://www.kaggle.com/datasets/ealaxi/banksim1) |
| IEEE-CIS Fraud Detection | [IEEE-CIS Fraud Detection Competition](https://www.kaggle.com/competitions/ieee-fraud-detection) |
| European Credit Card Fraud | [Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) |

After downloading the datasets, place the required files in the `datasets/` directory. If your downloaded filenames differ from those used in the notebooks, update the dataset paths accordingly.

> **Note:** The IEEE-CIS dataset is provided by Kaggle as separate transaction and identity files. The project preprocessing workflow combines the required files before model training.

## Project Structure

```text
fraudguarder/
├── dashboard/
│   ├── app.py
│   └── style.css
├── datasets/
│   └── # Download datasets locally; not tracked by Git
├── notebooks/
│   ├── 01_paysim.ipynb
│   ├── 02_banksim.ipynb
│   ├── 03_ieee_cis.ipynb
│   ├── 04_european_creditcard.ipynb
│   └── 05_model_comparison.ipynb
├── results/
│   └── # Exported validation results
├── saved_models/
│   └── paysim/
│       ├── xgb.pkl
│       ├── scaler.pkl
│       ├── feature_names.json
│       └── preprocessing_metadata.json
├── simulation_data/
│   └── paysim/
│       ├── X_test_sample.npy
│       ├── y_test_sample.npy
│       ├── display_meta_sample.csv
│       └── metadata.json
├── src/
│   ├── __init__.py
│   ├── evaluation.py
│   ├── preprocessing.py
│   ├── simulation.py
│   └── training_pipeline.py
├── requirements.txt
├── LICENSE
└── README.md
```

## Methodology

The project follows the workflow below:

```text
Raw Transaction Data
        ↓
Dataset-Specific Cleaning and Feature Engineering
        ↓
Train / Validation / Test Split
        ↓
Isolation Forest on Non-Fraud Training Transactions
        ↓
Three-Class Risk Label Construction
        ↓
Feature Transformation and Scaling
        ↓
Random Forest / Linear SVM / XGBoost
        ↓
Validation-Based Model Comparison
        ↓
XGBoost Selection
        ↓
PaySim + XGBoost Streamlit Deployment
```

### Risk Label Construction

Isolation Forest is fitted using only non-fraudulent training transactions. Its anomaly scores are used to distinguish unusual but not confirmed fraudulent behaviour from normal transactions.

This produces:

```text
0 → Low Risk
1 → Medium Risk
2 → High Risk
```

### Model Evaluation

The main comparison metrics are:

- **MAUC:** overall discrimination across the three risk classes.
- **Macro F1:** balanced performance across all risk classes.
- **High-Risk Recall:** ability to detect actual High-Risk transactions.
- **High-Risk Precision:** reliability of High-Risk predictions.

MAUC is treated as the primary model-selection metric, while the remaining metrics provide supporting evidence about balanced and High-Risk classification performance.

## Installation

### 1. Clone the repository

```bash
git clone  https://github.com/hameedaah/fraudguarder.git
cd fraudguarder
```

### 2. Create a virtual environment

On Windows:

```bash
python -m venv .venv
.venv\Scripts\activate
```

On macOS/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Download the datasets

Download the required datasets from the Kaggle links in the [Datasets](#datasets) section and place them in the local `datasets/` directory.

The dataset files are intentionally excluded from version control.

## Running the Experiments

The notebooks are organised by dataset:

```text
01_paysim.ipynb
02_banksim.ipynb
03_ieee_cis.ipynb
04_european_creditcard.ipynb
05_model_comparison.ipynb
```

Run the dataset notebooks first to preprocess the data, construct the three risk classes, train the candidate classifiers, and export validation results.

After the four dataset experiments have completed, run:

```text
05_model_comparison.ipynb
```

to compare model performance across datasets.

## Running the FraudGuarder Dashboard

The deployed application currently uses:

```text
Dataset:    PaySim
Classifier: XGBoost
```

Start the Streamlit dashboard from the project root:

```bash
streamlit run dashboard/app.py
```

The dashboard provides:

- simulated real-time transaction scoring;
- Low-, Medium-, and High-Risk classification;
- prediction confidence;
- prediction latency monitoring;
- High-Risk alerts;
- transaction-level inspection;
- risk-distribution monitoring; and
- manual PaySim transaction scoring.

## Simulation

The dashboard replays a prepared sample of PaySim transactions from:

```text
simulation_data/paysim/
```

The sample contains model-ready transaction features, true risk labels, display metadata, and class metadata.

Transactions are replayed in the order in which they were exported. High-Risk transactions are not artificially moved forward in the stream.

## Reproducibility

To reproduce the experiments:

1. Download the four datasets from their original Kaggle sources.
2. Place them in the local `datasets/` directory.
3. Install the dependencies from `requirements.txt`.
4. Run the four dataset notebooks.
5. Run the model-comparison notebook.
6. Export the selected PaySim/XGBoost deployment artifacts.
7. Launch the Streamlit dashboard.

Random seeds are used where applicable to support reproducible splitting, anomaly detection, sampling, and model training.

## Technologies

- Python
- pandas
- NumPy
- scikit-learn
- XGBoost
- Matplotlib
- Plotly
- Streamlit
- joblib
- Jupyter Notebook

## Repository Notes

Large raw datasets are intentionally excluded from this repository.

Generated caches, virtual environments, notebook checkpoints, environment files, and other local development artefacts should also remain excluded through `.gitignore`.

Do not commit Kaggle credentials, API tokens, `.env` files, or other secrets.

## License

See the [LICENSE](LICENSE) file for the licence applicable to this repository.

The external datasets remain subject to the licences and terms specified by their original publishers and Kaggle pages.

## Acknowledgements

The project uses publicly available fraud-detection datasets made available through Kaggle, including PaySim, BankSim, IEEE-CIS Fraud Detection, and the European Credit Card Fraud Detection dataset.

Please refer to the original dataset pages for authorship, licensing, citation, and usage requirements.
