"""Preprocessing written from scratch.

Exists so `scratch.py` files can split and scale data without importing
sklearn -- otherwise "from scratch" quietly stops being true at the top of
the file.
"""

from __future__ import annotations

import numpy as np


def train_test_split(*arrays, test_size: float = 0.2, seed: int = 42):
    """Shuffle once, slice the same way for every array passed in."""
    n = len(arrays[0])
    if any(len(a) != n for a in arrays):
        raise ValueError("all arrays must have the same length")

    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    cut = int(n * (1 - test_size))
    train_idx, test_idx = idx[:cut], idx[cut:]

    out = []
    for a in arrays:
        a = np.asarray(a)
        out.extend([a[train_idx], a[test_idx]])
    return tuple(out)


class StandardScaler:
    """z = (x - mean) / std, with the statistics learned from the training set only.

    Fitting on the full dataset before splitting leaks test-set information into
    training -- that is the single most common beginner mistake here, so this
    class keeps `fit` and `transform` separate on purpose.
    """

    def __init__(self) -> None:
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None

    def fit(self, X) -> "StandardScaler":
        X = np.asarray(X, float)
        self.mean_ = X.mean(axis=0)
        std = X.std(axis=0)
        self.scale_ = np.where(std == 0, 1.0, std)  # constant column -> leave as-is
        return self

    def transform(self, X) -> np.ndarray:
        if self.mean_ is None:
            raise RuntimeError("call fit() before transform()")
        return (np.asarray(X, float) - self.mean_) / self.scale_

    def fit_transform(self, X) -> np.ndarray:
        return self.fit(X).transform(X)

    def inverse_transform(self, X) -> np.ndarray:
        return np.asarray(X, float) * self.scale_ + self.mean_


class MinMaxScaler:
    """Squash each column into [0, 1]. Test values outside the training range
    will fall outside [0, 1] -- that is expected, not a bug."""

    def __init__(self) -> None:
        self.min_: np.ndarray | None = None
        self.range_: np.ndarray | None = None

    def fit(self, X) -> "MinMaxScaler":
        X = np.asarray(X, float)
        self.min_ = X.min(axis=0)
        rng = X.max(axis=0) - self.min_
        self.range_ = np.where(rng == 0, 1.0, rng)
        return self

    def transform(self, X) -> np.ndarray:
        if self.min_ is None:
            raise RuntimeError("call fit() before transform()")
        return (np.asarray(X, float) - self.min_) / self.range_

    def fit_transform(self, X) -> np.ndarray:
        return self.fit(X).transform(X)


def add_bias(X) -> np.ndarray:
    """Prepend a column of ones so the intercept is just another weight."""
    X = np.asarray(X, float)
    return np.hstack([np.ones((X.shape[0], 1)), X])


def one_hot(values, categories=None):
    """Returns (matrix, categories). Drops nothing -- see the encoding exercise
    for why you usually want drop-first in a linear model."""
    values = np.asarray(values)
    if categories is None:
        categories = np.unique(values)
    matrix = np.zeros((len(values), len(categories)), dtype=float)
    for i, c in enumerate(categories):
        matrix[:, i] = (values == c).astype(float)
    return matrix, list(categories)


def polynomial_features(X, degree: int, include_bias: bool = False) -> np.ndarray:
    """All products of the input columns up to `degree`.

    For a single column this is just [x, x^2, ..., x^d]; for multiple columns it
    includes interaction terms like x1*x2.
    """
    from itertools import combinations_with_replacement

    X = np.asarray(X, float)
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    n_features = X.shape[1]

    cols = [np.ones(X.shape[0])] if include_bias else []
    for d in range(1, degree + 1):
        for combo in combinations_with_replacement(range(n_features), d):
            cols.append(np.prod(X[:, combo], axis=1))
    return np.column_stack(cols)
