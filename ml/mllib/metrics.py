"""Metrics written from scratch, so the `scratch.py` files never import sklearn.

Each one is deliberately a few lines of numpy -- the point is that you can read
the formula, not that it is fast. `mllib.compare` checks these against
sklearn's versions so you know they are correct.
"""

from __future__ import annotations

import numpy as np


# --------------------------------------------------------------------------
# Regression
# --------------------------------------------------------------------------


def mean_squared_error(y_true, y_pred) -> float:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    return float(np.mean((y_true - y_pred) ** 2))


def root_mean_squared_error(y_true, y_pred) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def mean_absolute_error(y_true, y_pred) -> float:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    return float(np.mean(np.abs(y_true - y_pred)))


def mean_absolute_percentage_error(y_true, y_pred) -> float:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    return float(np.mean(np.abs((y_true - y_pred) / y_true)))


def r2_score(y_true, y_pred) -> float:
    """1 - SS_res / SS_tot. 1.0 is perfect, 0.0 is 'no better than the mean'."""
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return float(1.0 - ss_res / ss_tot)


def adjusted_r2_score(y_true, y_pred, n_features: int) -> float:
    """R2 penalised for the number of predictors -- use when comparing models
    with different feature counts, since plain R2 never decreases."""
    n = len(y_true)
    r2 = r2_score(y_true, y_pred)
    return float(1.0 - (1.0 - r2) * (n - 1) / (n - n_features - 1))


# --------------------------------------------------------------------------
# Classification
# --------------------------------------------------------------------------


def accuracy_score(y_true, y_pred) -> float:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return float(np.mean(y_true == y_pred))


def confusion_matrix(y_true, y_pred, labels=None) -> np.ndarray:
    """Rows are true labels, columns are predicted labels."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    if labels is None:
        labels = np.unique(np.concatenate([y_true, y_pred]))
    index = {label: i for i, label in enumerate(labels)}
    cm = np.zeros((len(labels), len(labels)), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[index[t], index[p]] += 1
    return cm


def precision_score(y_true, y_pred, positive=1) -> float:
    """Of everything predicted positive, how much really was."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    tp = np.sum((y_pred == positive) & (y_true == positive))
    fp = np.sum((y_pred == positive) & (y_true != positive))
    return float(tp / (tp + fp)) if (tp + fp) else 0.0


def recall_score(y_true, y_pred, positive=1) -> float:
    """Of everything that really was positive, how much we caught."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    tp = np.sum((y_pred == positive) & (y_true == positive))
    fn = np.sum((y_pred != positive) & (y_true == positive))
    return float(tp / (tp + fn)) if (tp + fn) else 0.0


def f1_score(y_true, y_pred, positive=1) -> float:
    p = precision_score(y_true, y_pred, positive)
    r = recall_score(y_true, y_pred, positive)
    return float(2 * p * r / (p + r)) if (p + r) else 0.0


def log_loss(y_true, y_prob, eps: float = 1e-15) -> float:
    """Binary cross-entropy. `y_prob` is P(y = 1)."""
    y_true = np.asarray(y_true, float)
    y_prob = np.clip(np.asarray(y_prob, float), eps, 1 - eps)
    return float(-np.mean(y_true * np.log(y_prob) + (1 - y_true) * np.log(1 - y_prob)))


def regression_report(y_true, y_pred, n_features: int | None = None) -> dict:
    report = {
        "mse": mean_squared_error(y_true, y_pred),
        "rmse": root_mean_squared_error(y_true, y_pred),
        "mae": mean_absolute_error(y_true, y_pred),
        "r2": r2_score(y_true, y_pred),
    }
    if n_features is not None:
        report["adj_r2"] = adjusted_r2_score(y_true, y_pred, n_features)
    return report


def classification_report(y_true, y_pred, positive=1) -> dict:
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, positive),
        "recall": recall_score(y_true, y_pred, positive),
        "f1": f1_score(y_true, y_pred, positive),
    }
