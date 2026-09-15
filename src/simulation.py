"""
FraudGuarder simulation utilities for PaySim + XGBoost.

SimulationEngine replays prepared PaySim transactions for the Streamlit dashboard.
PaySimScorer scores manually entered PaySim transactions using the saved
preprocessing artifacts and selected XGBoost model.
"""

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_NAME = "PaySim"
CLASSIFIER_NAME = "XGBoost"
CLASS_NAMES = ["Low Risk", "Medium Risk", "High Risk"]


class SimulationEngine:
    """Sequentially score prepared PaySim transactions."""

    def __init__(self):
        self.clf = None
        self.X_test = None
        self.y_test = None
        self.display_meta = None
        self.metadata = None
        self.position = 0
        self.results = []
        self.loaded = False
        self.dataset_name = DATASET_NAME
        self.clf_name = CLASSIFIER_NAME

    def load(self, dataset_display_name=DATASET_NAME,
             classifier_display_name=CLASSIFIER_NAME):
        """Load the PaySim XGBoost model and simulation sample."""

        if (dataset_display_name != DATASET_NAME
                or classifier_display_name != CLASSIFIER_NAME):
            raise FileNotFoundError(
                "FraudGuarder currently supports PaySim with XGBoost only."
            )

        model_dir = PROJECT_ROOT / "saved_models" / "paysim"
        data_dir = PROJECT_ROOT / "simulation_data" / "paysim"

        model_path = model_dir / "xgb.pkl"
        x_path = data_dir / "X_test_sample.npy"
        y_path = data_dir / "y_test_sample.npy"
        display_path = data_dir / "display_meta_sample.csv"
        metadata_path = data_dir / "metadata.json"

        required = [model_path, x_path, y_path, display_path, metadata_path]
        missing = [path for path in required if not path.exists()]

        if missing:
            raise FileNotFoundError(
                "Missing FraudGuarder artifact(s):\n"
                + "\n".join(str(path) for path in missing)
            )

        self.clf = joblib.load(model_path)
        self.X_test = np.load(x_path, allow_pickle=False)
        self.y_test = np.load(y_path, allow_pickle=False)
        self.display_meta = pd.read_csv(display_path)

        with open(metadata_path, "r", encoding="utf-8") as file:
            self.metadata = json.load(file)

        if not (len(self.X_test) == len(self.y_test) == len(self.display_meta)):
            raise ValueError(
                "Simulation files are not aligned. X_test_sample, "
                "y_test_sample, and display_meta_sample must have "
                "the same number of rows."
            )

        # Keep the exported sample order exactly as-is.
        self.position = 0
        self.results = []
        self.loaded = True

    def reset(self):
        self.position = 0
        self.results = []

    def is_done(self):
        return not self.loaded or self.position >= self.n_total()

    def n_total(self):
        return len(self.X_test) if self.X_test is not None else 0

    def score_next(self):
        """Score the next transaction in the simulation sample."""

        if self.is_done():
            return None

        idx = self.position
        x = self.X_test[idx:idx + 1]
        y_true = int(self.y_test[idx])

        start = time.perf_counter()
        pred = int(self.clf.predict(x)[0])
        probabilities = self.clf.predict_proba(x)[0].tolist()
        latency_ms = (time.perf_counter() - start) * 1000

        class_names = self.metadata.get("class_names", CLASS_NAMES)
        amount = float(self.display_meta.iloc[idx].get("amount", 0.0))

        result = {
            "txn_id": idx + 1,
            "predicted_risk": pred,
            "predicted_label": class_names[pred],
            "true_risk": y_true,
            "true_label": class_names[y_true],
            "probabilities": probabilities,
            "confidence": round(max(probabilities) * 100, 1),
            "latency_ms": round(latency_ms, 3),
            "amount": amount,
            "correct": pred == y_true,
        }

        self.results.append(result)
        self.position += 1
        return result

    def get_summary(self):
        if not self.results:
            return {
                "total": 0,
                "high_risk_detected": 0,
                "false_alarms": 0,
                "avg_latency_ms": 0.0,
                "risk_counts": {0: 0, 1: 0, 2: 0},
                "accuracy": 0.0,
            }

        total = len(self.results)
        high_risk = sum(r["predicted_risk"] == 2 for r in self.results)
        false_alarms = sum(
            r["predicted_risk"] == 2 and r["true_risk"] != 2
            for r in self.results
        )
        correct = sum(r["correct"] for r in self.results)
        avg_latency = np.mean([r["latency_ms"] for r in self.results])

        risk_counts = {0: 0, 1: 0, 2: 0}
        for result in self.results:
            risk_counts[result["predicted_risk"]] += 1

        return {
            "total": total,
            "high_risk_detected": high_risk,
            "false_alarms": false_alarms,
            "avg_latency_ms": round(float(avg_latency), 3),
            "risk_counts": risk_counts,
            "accuracy": round(correct / total * 100, 1),
        }

    def get_recent_transactions(self, n=8):
        return list(reversed(self.results[-n:]))

    def get_high_risk_alerts(self):
        return [r for r in self.results if r["predicted_risk"] == 2]

    def get_latency_series(self):
        return [r["latency_ms"] for r in self.results]


class PaySimScorer:
    """Score one manually entered PaySim transaction."""

    def __init__(self):
        self.xgb = None
        self.scaler = None
        self.feature_names = []
        self.log_columns = []
        self.scale_columns = []
        self.class_names = CLASS_NAMES
        self.loaded = False

    def load(self):
        """Load the saved PaySim deployment artifacts."""

        model_dir = PROJECT_ROOT / "saved_models" / "paysim"

        self.xgb = joblib.load(model_dir / "xgb.pkl")
        self.scaler = joblib.load(model_dir / "scaler.pkl")

        with open(model_dir / "feature_names.json", "r",
                  encoding="utf-8") as file:
            self.feature_names = json.load(file)

        with open(model_dir / "preprocessing_metadata.json", "r",
                  encoding="utf-8") as file:
            metadata = json.load(file)

        self.log_columns = metadata.get("log_columns", [])
        self.scale_columns = metadata.get("scale_columns", [])
        self.class_names = metadata.get("class_names", CLASS_NAMES)
        self.loaded = True

    def score(self, amount, txn_type, old_bal_orig, new_bal_orig,
              old_bal_dest, new_bal_dest):
        """Preprocess and score a manually entered PaySim transaction."""

        if not self.loaded:
            raise RuntimeError("Load PaySimScorer before scoring.")

        from .preprocessing import signed_log1p

        orig_error = old_bal_orig - amount - new_bal_orig
        dest_error = old_bal_dest + amount - new_bal_dest

        row = {
            "step": 1,
            "amount": amount,
            "oldbalanceOrg": old_bal_orig,
            "newbalanceOrig": new_bal_orig,
            "oldbalanceDest": old_bal_dest,
            "newbalanceDest": new_bal_dest,
            "orig_error": orig_error,
            "dest_error": dest_error,
            "is_high_risk_type": int(
                txn_type in ("TRANSFER", "CASH_OUT")
            ),
            "type_CASH_OUT": int(txn_type == "CASH_OUT"),
            "type_DEBIT": int(txn_type == "DEBIT"),
            "type_PAYMENT": int(txn_type == "PAYMENT"),
            "type_TRANSFER": int(txn_type == "TRANSFER"),
        }

        X = pd.DataFrame([row]).reindex(
            columns=self.feature_names,
            fill_value=0.0,
        ).astype("float32")

        for column in self.log_columns:
            if column in X.columns:
                X[column] = signed_log1p(X[column].to_numpy())

        scale_columns = [
            column for column in self.scale_columns if column in X.columns
        ]

        if scale_columns:
            X.loc[:, scale_columns] = self.scaler.transform(
                X[scale_columns]
            )

        X_model = X[self.feature_names].to_numpy(dtype=np.float32)

        start = time.perf_counter()
        pred = int(self.xgb.predict(X_model)[0])
        probabilities = self.xgb.predict_proba(X_model)[0].tolist()
        latency_ms = (time.perf_counter() - start) * 1000

        return {
            "predicted_risk": pred,
            "predicted_label": self.class_names[pred],
            "probabilities": probabilities,
            "confidence": round(max(probabilities) * 100, 1),
            "latency_ms": round(latency_ms, 3),
            "orig_error": orig_error,
            "dest_error": dest_error,
        }
