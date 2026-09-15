"""
Training pipeline for FraudGuarder candidate classification models.

This module trains and evaluates the three machine-learning models
considered for multi-class fraud-risk classification:

- Random Forest
- Linear Support Vector Machine
- XGBoost

Each model is evaluated on the validation partition using the shared
evaluation utilities. The resulting metrics are used to compare model
performance across the supported fraud datasets before selecting the
final model for FraudGuarder.
"""

from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from xgboost import XGBClassifier

from .evaluation import (
    evaluate_model,
    results_to_dataframe,
    svm_scores_to_proba,
)

def run_training_pipeline(
    dataset_name,
    X_train,
    X_val,
    y_train,
    y_val,
    class_weights,
    sample_weights,
    class_labels=(0, 1, 2),
    class_names=("Low Risk", "Medium Risk", "High Risk"),
    random_state=42,
):
    """
    Train and evaluate the FraudGuarder candidate models.

    Parameters
    ----------
    dataset_name : str
        Name of the dataset being evaluated.

    X_train : array-like
        Training feature matrix.

    X_val : array-like
        Validation feature matrix.

    y_train : array-like
        Training target labels.

    y_val : array-like
        Validation target labels.

    class_weights : dict
        Class weights used by models that support class weighting.

    sample_weights : array-like
        Per-observation training weights used by XGBoost.

    class_labels : tuple, optional
        Numeric class labels.

    class_names : tuple, optional
        Human-readable class names.

    random_state : int, optional
        Random seed used for reproducibility.

    Returns
    -------
    results_df : pandas.DataFrame
        Validation metrics for all trained models.

    artifacts : dict
        Trained models, validation predictions, and probability
        estimates for each model.
    """

    results = []
    models = {}
    predictions = {}
    probabilities = {}

    # ------------------------------------------------------------------
    # Random Forest
    # ------------------------------------------------------------------

    print("Training Random Forest...")

    rf_model = RandomForestClassifier(
        n_estimators=100,
        class_weight=class_weights,
        random_state=random_state,
        n_jobs=-1,
    )

    rf_model.fit(
        X_train,
        y_train,
    )

    rf_predictions = rf_model.predict(X_val)
    rf_probabilities = rf_model.predict_proba(X_val)

    results.append(
        evaluate_model(
            model_name="Random Forest",
            y_true=y_val,
            y_pred=rf_predictions,
            y_proba=rf_probabilities,
            class_labels=class_labels,
            class_names=class_names,
            dataset_name=dataset_name,
            representation="Original Features",
        )
    )

    models["rf"] = rf_model
    predictions["rf"] = rf_predictions
    probabilities["rf"] = rf_probabilities

    # ------------------------------------------------------------------
    # Linear Support Vector Machine
    # ------------------------------------------------------------------

    print("Training Linear SVM...")

    svm_model = LinearSVC(
        class_weight=class_weights,
        random_state=random_state,
        max_iter=5000,
        dual=False,
    )

    svm_model.fit(
        X_train,
        y_train,
    )

    svm_predictions = svm_model.predict(X_val)

    svm_scores = svm_model.decision_function(X_val)

    svm_probabilities = svm_scores_to_proba(
        svm_scores
    )

    results.append(
        evaluate_model(
            model_name="Linear SVM",
            y_true=y_val,
            y_pred=svm_predictions,
            y_proba=svm_probabilities,
            class_labels=class_labels,
            class_names=class_names,
            dataset_name=dataset_name,
            representation="Original Features",
        )
    )

    models["svm"] = svm_model
    predictions["svm"] = svm_predictions
    probabilities["svm"] = svm_probabilities

    # ------------------------------------------------------------------
    # XGBoost
    # ------------------------------------------------------------------

    print("Training XGBoost...")

    xgb_model = XGBClassifier(
        objective="multi:softprob",
        num_class=len(class_labels),
        eval_metric="mlogloss",
        random_state=random_state,
        n_jobs=-1,
        tree_method="hist",
    )

    xgb_model.fit(
        X_train,
        y_train,
        sample_weight=sample_weights,
    )

    xgb_predictions = xgb_model.predict(X_val)
    xgb_probabilities = xgb_model.predict_proba(X_val)

    results.append(
        evaluate_model(
            model_name="XGBoost",
            y_true=y_val,
            y_pred=xgb_predictions,
            y_proba=xgb_probabilities,
            class_labels=class_labels,
            class_names=class_names,
            dataset_name=dataset_name,
            representation="Original Features",
        )
    )

    models["xgb"] = xgb_model
    predictions["xgb"] = xgb_predictions
    probabilities["xgb"] = xgb_probabilities

    # ------------------------------------------------------------------
    # Results and Artifacts
    # ------------------------------------------------------------------

    results_df = results_to_dataframe(results)

    artifacts = {
        "models": models,
        "predictions": predictions,
        "probabilities": probabilities,
    }

    return results_df, artifacts