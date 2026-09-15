"""
Shared evaluation utilities for FraudGuarder model assessment.

The utilities in this module provide consistent evaluation of the
candidate fraud-risk classification models across all datasets.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.special import softmax

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)


def evaluate_model(
    model_name,
    y_true,
    y_pred,
    y_proba=None,
    class_labels=(0, 1, 2),
    class_names=("Low Risk", "Medium Risk", "High Risk"),
    dataset_name=None,
    representation="Original Features",
    verbose=True,
):
    """
    Evaluate a multi-class fraud-risk classification model.

    The final value in ``class_labels`` is treated as the High-Risk
    class.

    Parameters
    ----------
    model_name : str
        Name of the classification model.

    y_true : array-like
        Ground-truth class labels.

    y_pred : array-like
        Predicted class labels.

    y_proba : array-like, optional
        Predicted class probabilities. Required for MAUC.

    class_labels : tuple, optional
        Numeric class labels.

    class_names : tuple, optional
        Human-readable class names.

    dataset_name : str, optional
        Name of the dataset being evaluated.

    representation : str, optional
        Description of the feature representation.

    verbose : bool, optional
        Whether to print the classification report.

    Returns
    -------
    dict
        Dictionary containing the evaluation metrics.
    """

    class_labels = list(class_labels)
    class_names = list(class_names)

    if len(class_labels) != len(class_names):
        raise ValueError(
            "class_labels and class_names must contain "
            "the same number of entries."
        )

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    # ------------------------------------------------------------------
    # Overall Metrics
    # ------------------------------------------------------------------

    accuracy = accuracy_score(
        y_true,
        y_pred,
    )

    (
        weighted_precision,
        weighted_recall,
        weighted_f1,
        _,
    ) = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=class_labels,
        average="weighted",
        zero_division=0,
    )

    (
        macro_precision,
        macro_recall,
        macro_f1,
        _,
    ) = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=class_labels,
        average="macro",
        zero_division=0,
    )

    # ------------------------------------------------------------------
    # Per-Class Metrics
    # ------------------------------------------------------------------

    (
        class_precision,
        class_recall,
        class_f1,
        class_support,
    ) = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=class_labels,
        average=None,
        zero_division=0,
    )

    high_risk_index = len(class_labels) - 1

    high_risk_precision = class_precision[high_risk_index]
    high_risk_recall = class_recall[high_risk_index]
    high_risk_f1 = class_f1[high_risk_index]
    high_risk_support = int(class_support[high_risk_index])

    # ------------------------------------------------------------------
    # Multi-Class AUC
    # ------------------------------------------------------------------

    mauc = np.nan

    if y_proba is not None:
        y_proba = np.asarray(y_proba)

        expected_shape = (
            len(y_true),
            len(class_labels),
        )

        if y_proba.shape != expected_shape:
            raise ValueError(
                "y_proba must have shape "
                f"{expected_shape}, but received "
                f"{y_proba.shape}."
            )

        if not np.all(np.isfinite(y_proba)):
            raise ValueError(
                "y_proba contains non-finite values."
            )

        if np.any(y_proba < 0) or np.any(y_proba > 1):
            raise ValueError(
                "y_proba must contain values between 0 and 1."
            )

        probability_sums = y_proba.sum(axis=1)

        if not np.allclose(
            probability_sums,
            1.0,
            atol=1e-5,
        ):
            raise ValueError(
                "Each row of y_proba must sum to 1."
            )

        try:
            if len(class_labels) == 2:
                mauc = roc_auc_score(
                    y_true,
                    y_proba[:, 1],
                )
            else:
                mauc = roc_auc_score(
                    y_true,
                    y_proba,
                    labels=class_labels,
                    multi_class="ovo",
                    average="macro",
                )

        except ValueError as error:
            print(
                f"MAUC could not be calculated "
                f"for {model_name}: {error}"
            )

    # ------------------------------------------------------------------
    # Classification Report
    # ------------------------------------------------------------------

    if verbose:
        print(
            f"\n{'=' * 70}"
            f"\n{dataset_name or 'Dataset'} - {model_name}"
            f"\n{'=' * 70}"
        )

        print(
            classification_report(
                y_true,
                y_pred,
                labels=class_labels,
                target_names=class_names,
                zero_division=0,
            )
        )

    return {
        "Dataset": dataset_name,
        "Representation": representation,
        "Model": model_name,
        "MAUC": mauc,
        "Accuracy": accuracy,
        "Weighted Precision": weighted_precision,
        "Weighted Recall": weighted_recall,
        "Weighted F1": weighted_f1,
        "Macro Precision": macro_precision,
        "Macro Recall": macro_recall,
        "Macro F1": macro_f1,
        "High-Risk Precision": high_risk_precision,
        "High-Risk Recall": high_risk_recall,
        "High-Risk F1": high_risk_f1,
        "High-Risk Support": high_risk_support,
    }


def results_to_dataframe(
    results,
    sort_by="MAUC",
    ascending=False,
):
    """
    Convert evaluation results into a consistently ordered DataFrame.
    """

    results_df = pd.DataFrame(results)

    preferred_columns = [
        "Dataset",
        "Representation",
        "Model",
        "MAUC",
        "Macro F1",
        "High-Risk Recall",
        "High-Risk Precision",
        "High-Risk F1",
        "Accuracy",
        "Macro Precision",
        "Macro Recall",
        "Weighted Precision",
        "Weighted Recall",
        "Weighted F1",
        "High-Risk Support",
    ]

    existing_columns = [
        column
        for column in preferred_columns
        if column in results_df.columns
    ]

    remaining_columns = [
        column
        for column in results_df.columns
        if column not in existing_columns
    ]

    results_df = results_df[
        existing_columns + remaining_columns
    ]

    if sort_by in results_df.columns:
        results_df = results_df.sort_values(
            by=sort_by,
            ascending=ascending,
            na_position="last",
        )

    return results_df.reset_index(drop=True)


def plot_confusion_heatmap(
    y_true,
    y_pred,
    model_name,
    labels=(0, 1, 2),
    class_names=("Low Risk", "Medium Risk", "High Risk"),
):
    """
    Plot a confusion matrix for a classification model.
    """

    labels = list(labels)
    class_names = list(class_names)

    if len(labels) != len(class_names):
        raise ValueError(
            "labels and class_names must contain "
            "the same number of entries."
        )

    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=labels,
    )

    plt.figure(figsize=(7, 5))

    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        xticklabels=class_names,
        yticklabels=class_names,
        cbar=False,
    )

    plt.xlabel("Predicted Risk Class")
    plt.ylabel("Actual Risk Class")
    plt.title(f"{model_name} Confusion Matrix")

    plt.tight_layout()
    plt.show()


def format_results_vertical(
    results_df,
    metrics=None,
    decimals=4,
):
    """
    Format model results with metrics as rows and models as columns.
    """

    if metrics is None:
        metrics = [
            "MAUC",
            "Macro F1",
            "High-Risk Recall",
            "High-Risk Precision",
            "High-Risk F1",
            "Accuracy",
        ]

    valid_metrics = [
        metric
        for metric in metrics
        if metric in results_df.columns
    ]

    if "Model" in results_df.columns:
        formatted = (
            results_df
            .set_index("Model")[valid_metrics]
            .T
        )
    else:
        formatted = results_df[valid_metrics].T

    return formatted.round(decimals)

def svm_scores_to_proba(decision_scores):
    """
    Convert LinearSVC decision-function scores into normalized scores
    for multi-class MAUC calculation.

    The returned values are normalized confidence scores rather than
    calibrated probabilities.
    """

    decision_scores = np.asarray(decision_scores)

    if decision_scores.ndim == 1:
        decision_scores = np.column_stack(
            [-decision_scores, decision_scores]
        )

    return softmax(
        decision_scores,
        axis=1,
    )