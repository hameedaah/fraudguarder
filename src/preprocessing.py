"""
Shared preprocessing utilities for FraudGuarder.

This module provides reusable preprocessing operations for the four
fraud datasets used in model development:

- PaySim
- BankSim
- IEEE-CIS Fraud Detection
- European Credit Card Fraud

All learned preprocessing parameters are derived from the training
partition only to prevent information leakage into validation and
test data.
"""

import numpy as np
import pandas as pd

from sklearn.ensemble import IsolationForest
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight


# ---------------------------------------------------------------------
# Skew Transformation
# ---------------------------------------------------------------------


def signed_log1p(values):
    """
    Apply a signed log transformation.

    The transformation is suitable for features that may contain
    positive and negative values:

        sign(x) * log(1 + |x|)

    Parameters
    ----------
    values : array-like
        Numeric values to transform.

    Returns
    -------
    numpy.ndarray
        Transformed values.
    """

    array = np.asarray(values, dtype=np.float64)

    return np.sign(array) * np.log1p(np.abs(array))


def apply_signed_log1p(
    frame,
    columns,
):
    """
    Apply the signed log transformation to selected columns.

    Parameters
    ----------
    frame : pandas.DataFrame
        Input feature DataFrame.

    columns : iterable
        Columns to transform.

    Returns
    -------
    pandas.DataFrame
        Copy of the DataFrame containing the transformed columns.
    """

    transformed = frame.copy()

    for column in columns:
        if column in transformed.columns:
            transformed[column] = signed_log1p(
                transformed[column]
            )

    return transformed


def select_skewed_columns(
    frame,
    columns,
    train_index,
    threshold=2.0,
):
    """
    Identify highly skewed numeric columns using the training partition.

    Only the training partition is inspected so that validation and
    test observations do not influence preprocessing decisions.

    Parameters
    ----------
    frame : pandas.DataFrame
        Feature DataFrame.

    columns : iterable
        Candidate columns.

    train_index : array-like
        Positional indices belonging to the training partition.

    threshold : float, default=2.0
        Absolute skewness threshold above which a feature is selected.

    Returns
    -------
    list
        Names of selected skewed columns.
    """

    training_frame = frame.iloc[train_index]

    selected = []

    for column in columns:
        if column not in training_frame.columns:
            continue

        values = training_frame[column]

        if not pd.api.types.is_numeric_dtype(values):
            continue

        skewness = values.skew()

        if pd.notna(skewness) and abs(skewness) > threshold:
            selected.append(column)

    return selected


# ---------------------------------------------------------------------
# Memory Management
# ---------------------------------------------------------------------


def reduce_memory_usage(
    frame,
    verbose=True,
):
    """
    Reduce DataFrame memory usage by downcasting numeric columns.

    This utility is primarily intended for large datasets such as
    IEEE-CIS.

    Parameters
    ----------
    frame : pandas.DataFrame
        DataFrame to optimise.

    verbose : bool, default=True
        Whether to print memory usage before and after optimisation.

    Returns
    -------
    pandas.DataFrame
        DataFrame with reduced numeric dtypes.
    """

    frame = frame.copy()

    start_memory = (
        frame.memory_usage(deep=True).sum() / 1024**2
    )

    for column in frame.columns:
        column_type = frame[column].dtype

        if not pd.api.types.is_numeric_dtype(column_type):
            continue

        if pd.api.types.is_bool_dtype(column_type):
            continue

        if pd.api.types.is_integer_dtype(column_type):
            column_min = frame[column].min()
            column_max = frame[column].max()

            if (
                column_min >= np.iinfo(np.int32).min
                and column_max <= np.iinfo(np.int32).max
            ):
                frame[column] = frame[column].astype(
                    np.int32
                )

        elif pd.api.types.is_float_dtype(column_type):
            frame[column] = pd.to_numeric(
                frame[column],
                downcast="float",
            )

    end_memory = (
        frame.memory_usage(deep=True).sum() / 1024**2
    )

    if verbose:
        print(
            f"Memory usage: "
            f"{start_memory:.1f} MB -> "
            f"{end_memory:.1f} MB"
        )

    return frame


# ---------------------------------------------------------------------
# Missing Data
# ---------------------------------------------------------------------


def drop_high_missing_columns(
    frame,
    threshold=0.90,
    protect=(),
):
    """
    Remove features whose missing-value proportion exceeds a threshold.

    Parameters
    ----------
    frame : pandas.DataFrame
        Input DataFrame.

    threshold : float, default=0.90
        Maximum permitted missing-value proportion.

    protect : iterable, optional
        Columns that must not be removed.

    Returns
    -------
    tuple
        Cleaned DataFrame and list of removed columns.
    """

    missing_fraction = frame.isna().mean()

    protected_columns = set(protect)

    dropped_columns = [
        column
        for column in frame.columns
        if missing_fraction[column] > threshold
        and column not in protected_columns
    ]

    cleaned_frame = frame.drop(
        columns=dropped_columns
    )

    return cleaned_frame, dropped_columns


def impute_missing(
    frame,
    columns,
    train_index,
    add_indicator_threshold=0.05,
):
    """
    Impute missing numerical values using training-partition medians.

    A binary missing-value indicator is added when the proportion of
    missing observations in the training partition exceeds the
    configured threshold.

    Parameters
    ----------
    frame : pandas.DataFrame
        Input DataFrame.

    columns : iterable
        Numeric columns to impute.

    train_index : array-like
        Positional indices belonging to the training partition.

    add_indicator_threshold : float, default=0.05
        Missing-value proportion above which an indicator feature
        is created.

    Returns
    -------
    tuple
        Imputed DataFrame, training-derived median values, and names
        of generated missing-value indicator columns.
    """

    imputed = frame.copy()
    training_frame = frame.iloc[train_index]

    medians = {}
    indicators = {}
    fill_values = {}

    for column in columns:
        if column not in imputed.columns:
            continue

        if not pd.api.types.is_numeric_dtype(
            imputed[column]
        ):
            continue

        missing_fraction = (
            training_frame[column]
            .isna()
            .mean()
        )

        if missing_fraction > add_indicator_threshold:
            indicator_name = f"{column}_missing"

            indicators[indicator_name] = (
                imputed[column]
                .isna()
                .astype("int8")
            )

        median_value = (
            training_frame[column]
            .median()
        )

        if pd.isna(median_value):
            median_value = 0.0

        median_value = float(median_value)

        medians[column] = median_value
        fill_values[column] = median_value

    imputed = imputed.fillna(
        value=fill_values
    )

    if indicators:
        indicator_frame = pd.DataFrame(
            indicators,
            index=imputed.index,
        )

        imputed = pd.concat(
            [imputed, indicator_frame],
            axis=1,
        )

    indicator_columns = list(
        indicators.keys()
    )

    return (
        imputed,
        medians,
        indicator_columns,
    )


# ---------------------------------------------------------------------
# Categorical Encoding
# ---------------------------------------------------------------------


def frequency_encode(
    frame,
    columns,
    train_index,
):
    """
    Frequency-encode high-cardinality categorical features.

    Encoding frequencies are learned from the training partition only.
    Categories that occur only in validation or test data receive a
    frequency of zero.

    This encoding is useful for datasets containing categorical
    features with too many unique values for practical one-hot
    encoding.

    Parameters
    ----------
    frame : pandas.DataFrame
        Input DataFrame.

    columns : iterable
        Categorical columns to encode.

    train_index : array-like
        Positional indices belonging to the training partition.

    Returns
    -------
    tuple
        Encoded DataFrame and training-derived frequency mappings.
    """

    encoded = frame.copy()
    training_frame = frame.iloc[train_index]

    mappings = {}

    for column in columns:
        if column not in encoded.columns:
            continue

        frequencies = (
            training_frame[column]
            .astype("object")
            .value_counts(
                dropna=False,
                normalize=True,
            )
        )

        mappings[column] = frequencies

        encoded[column] = (
            encoded[column]
            .astype("object")
            .map(frequencies)
            .fillna(0.0)
            .astype("float32")
        )

    return encoded, mappings


# ---------------------------------------------------------------------
# Train / Validation / Test Partitioning
# ---------------------------------------------------------------------


def make_split_indices(
    frame,
    stratify_on,
    random_state=42,
):
    """
    Create a 70/15/15 train-validation-test split.

    The split is created before anomaly detection and risk-label
    construction. Stratification therefore uses the original binary
    fraud indicator.

    Parameters
    ----------
    frame : pandas.DataFrame
        Dataset to partition.

    stratify_on : array-like
        Labels used to preserve the fraud distribution.

    random_state : int, default=42
        Seed used for reproducibility.

    Returns
    -------
    tuple
        Training, validation, and test positional indices.
    """

    stratify_on = np.asarray(stratify_on)

    if len(frame) != len(stratify_on):
        raise ValueError(
            "frame and stratify_on must contain "
            "the same number of observations."
        )

    indices = np.arange(len(frame))

    train_index, temporary_index = (
        train_test_split(
            indices,
            test_size=0.30,
            stratify=stratify_on,
            random_state=random_state,
        )
    )

    validation_index, test_index = (
        train_test_split(
            temporary_index,
            test_size=0.50,
            stratify=stratify_on[
                temporary_index
            ],
            random_state=random_state,
        )
    )

    return (
        train_index,
        validation_index,
        test_index,
    )


# ---------------------------------------------------------------------
# Multi-Class Risk Label Construction
# ---------------------------------------------------------------------


def create_anomaly_risk_labels(
    frame,
    fraud_column,
    anomaly_feature_columns,
    train_index,
    contamination_percentile=95.0,
    n_estimators=100,
    max_samples=256,
    subsample_for_fit=200_000,
    random_state=42,
):
    """
    Construct Low-, Medium-, and High-Risk transaction labels.

    Risk classes
    ------------
    0 : Low Risk
        Non-fraudulent transaction with an anomaly score below the
        training-derived threshold.

    1 : Medium Risk
        Non-fraudulent transaction whose anomaly score exceeds the
        training-derived threshold.

    2 : High Risk
        Transaction originally labelled as fraudulent.

    Isolation Forest is fitted exclusively on non-fraudulent
    observations in the training partition. The anomaly threshold is
    also derived exclusively from non-fraudulent training observations.

    Parameters
    ----------
    frame : pandas.DataFrame
        Dataset containing the original fraud indicator and features.

    fraud_column : str
        Name of the original binary fraud column.

    anomaly_feature_columns : iterable
        Features supplied to Isolation Forest.

    train_index : array-like
        Positional indices belonging to the training partition.

    contamination_percentile : float, default=95.0
        Percentile of training anomaly scores used as the boundary
        between Low and Medium Risk.

    n_estimators : int, default=100
        Number of trees in Isolation Forest.

    max_samples : int, default=256
        Number of observations sampled per Isolation Forest tree.

    subsample_for_fit : int, default=200000
        Maximum number of non-fraudulent training observations used
        to fit Isolation Forest.

    random_state : int, default=42
        Seed used for reproducibility.

    Returns
    -------
    dict
        Generated risk labels, fitted Isolation Forest, anomaly
        threshold, and anomaly scores.
    """

    if fraud_column not in frame.columns:
        raise ValueError(
            f"Fraud column '{fraud_column}' "
            "was not found in the DataFrame."
        )

    missing_features = [
        column
        for column in anomaly_feature_columns
        if column not in frame.columns
    ]

    if missing_features:
        raise ValueError(
            "The following anomaly features are missing: "
            f"{missing_features}"
        )

    if not 0 < contamination_percentile < 100:
        raise ValueError(
            "contamination_percentile must be "
            "between 0 and 100."
        )

    fraud_flag = (
        frame[fraud_column]
        .to_numpy()
    )

    features = (
        frame[list(anomaly_feature_columns)]
        .to_numpy(dtype=np.float32)
    )

    if not np.all(np.isfinite(features)):
        raise ValueError(
            "Isolation Forest features contain "
            "missing or non-finite values. "
            "Impute or clean them before risk-label construction."
        )

    train_mask = np.zeros(
        len(frame),
        dtype=bool,
    )

    train_mask[train_index] = True

    non_fraud_training_mask = (
        train_mask
        & (fraud_flag == 0)
    )

    fit_rows = np.flatnonzero(
        non_fraud_training_mask
    )

    if len(fit_rows) == 0:
        raise ValueError(
            "No non-fraudulent training observations "
            "are available for Isolation Forest."
        )

    generator = np.random.RandomState(
        random_state
    )

    if len(fit_rows) > subsample_for_fit:
        fit_rows = generator.choice(
            fit_rows,
            size=subsample_for_fit,
            replace=False,
        )

    detector = IsolationForest(
        n_estimators=n_estimators,
        max_samples=max_samples,
        random_state=random_state,
        n_jobs=-1,
    )

    detector.fit(
        features[fit_rows]
    )

    # IsolationForest.score_samples() assigns larger values
    # to more normal observations. Negating the score makes
    # larger values represent greater anomaly.
    anomaly_scores = -detector.score_samples(
        features
    )

    training_non_fraud_scores = (
        anomaly_scores[
            non_fraud_training_mask
        ]
    )

    threshold = np.percentile(
        training_non_fraud_scores,
        contamination_percentile,
    )

    medium_risk_condition = (
        (fraud_flag == 0)
        & (anomaly_scores > threshold)
    )

    labels = np.select(
        [
            fraud_flag == 1,
            medium_risk_condition,
        ],
        [
            2,
            1,
        ],
        default=0,
    ).astype("int8")

    return {
        "labels": pd.Series(
            labels,
            index=frame.index,
            name="risk_label",
        ),
        "detector": detector,
        "threshold": float(threshold),
        "anomaly_scores": anomaly_scores,
    }


# ---------------------------------------------------------------------
# Shared Model Preparation
# ---------------------------------------------------------------------


def prepare_shared_data(
    X,
    y,
    train_index,
    validation_index,
    test_index,
    scale_columns,
    log_columns=(),
):
    """
    Prepare model-ready training, validation, and test datasets.

    Skew transformations are applied before partition extraction.
    StandardScaler is fitted exclusively on the training partition and
    subsequently applied to validation and test observations.

    Class weights are calculated from the training target only.

    Parameters
    ----------
    X : pandas.DataFrame
        Feature matrix.

    y : pandas.Series
        Multi-class target labels.

    train_index : array-like
        Training positional indices.

    validation_index : array-like
        Validation positional indices.

    test_index : array-like
        Test positional indices.

    scale_columns : iterable
        Features to standardise.

    log_columns : iterable, optional
        Features to apply the signed log transformation to before
        standardisation.

    Returns
    -------
    dict
        Prepared partitions, fitted scaler, class weights, sample
        weights, and preprocessing metadata.
    """

    if not isinstance(X, pd.DataFrame):
        raise TypeError(
            "X must be a pandas DataFrame."
        )

    if not isinstance(y, pd.Series):
        y = pd.Series(
            y,
            index=X.index,
        )

    if len(X) != len(y):
        raise ValueError(
            "X and y must contain the same "
            "number of observations."
        )

    scale_columns = [
        column
        for column in scale_columns
        if column in X.columns
    ]

    log_columns = [
        column
        for column in log_columns
        if column in X.columns
    ]

    invalid_log_columns = [
        column
        for column in log_columns
        if column not in scale_columns
    ]

    if invalid_log_columns:
        raise ValueError(
            "All log-transformed columns must also "
            "be included in scale_columns. "
            f"Invalid columns: {invalid_log_columns}"
        )

    X_transformed = apply_signed_log1p(
        X,
        log_columns,
    )

    for column in scale_columns:
        if not pd.api.types.is_numeric_dtype(
            X_transformed[column]
        ):
            raise TypeError(
                f"Column '{column}' must be numeric "
                "before scaling."
            )

        X_transformed[column] = (
            X_transformed[column]
            .astype("float32")
        )

    X_train = (
        X_transformed
        .iloc[train_index]
        .copy()
    )

    X_val = (
        X_transformed
        .iloc[validation_index]
        .copy()
    )

    X_test = (
        X_transformed
        .iloc[test_index]
        .copy()
    )

    y_train = (
        y.iloc[train_index]
        .copy()
    )

    y_val = (
        y.iloc[validation_index]
        .copy()
    )

    y_test = (
        y.iloc[test_index]
        .copy()
    )

    scaler = StandardScaler()

    if scale_columns:
        X_train.loc[:, scale_columns] = (
            scaler.fit_transform(
                X_train[scale_columns]
            )
        )

        X_val.loc[:, scale_columns] = (
            scaler.transform(
                X_val[scale_columns]
            )
        )

        X_test.loc[:, scale_columns] = (
            scaler.transform(
                X_test[scale_columns]
            )
        )

    if (
        X_train.isna().any().any()
        or X_val.isna().any().any()
        or X_test.isna().any().any()
    ):
        raise ValueError(
            "Missing values remain after preprocessing."
        )

    X_train = X_train.astype(
        "float32"
    )

    X_val = X_val.astype(
        "float32"
    )

    X_test = X_test.astype(
        "float32"
    )

    y_train = y_train.astype(
        "int8"
    )

    y_val = y_val.astype(
        "int8"
    )

    y_test = y_test.astype(
        "int8"
    )

    classes = np.sort(
        np.unique(y_train)
    )

    class_weight_values = (
        compute_class_weight(
            class_weight="balanced",
            classes=classes,
            y=y_train,
        )
    )

    class_weights = {
        int(label): float(weight)
        for label, weight in zip(
            classes,
            class_weight_values,
        )
    }

    sample_weights = (
        y_train
        .map(class_weights)
        .astype("float32")
    )

    return {
        "X_train": X_train,
        "X_val": X_val,
        "X_test": X_test,
        "y_train": y_train,
        "y_val": y_val,
        "y_test": y_test,
        "scaler": scaler,
        "class_weights": class_weights,
        "sample_weights": sample_weights,
        "feature_names": list(X_train.columns),
        "scale_columns": list(scale_columns),
        "log_columns": list(log_columns),
    }