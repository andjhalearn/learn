"""Multiple linear regression, from scratch.

Many features, one target:  y = b0 + b1*x1 + b2*x2 + ... + bn*xn

Written in matrix form this is just  y = Xb,  where X has a leading column of
ones so the intercept is nothing special -- it is the weight on a feature that
is always 1.

Two solvers again:

  1. The normal equation:  b = (X'X)^-1 X'y
     Exact. Cost grows as O(p^3) in the number of features, and it blows up
     when X'X is singular (perfectly correlated columns).
  2. Batch gradient descent, which cares about neither of those.

The categorical `location` column is one-hot encoded first -- a linear model
cannot consume the string "city".

Run:  python scratch.py
"""

from __future__ import annotations

import numpy as np

from mllib.compare import banner
from mllib.datasets import make_house_prices
from mllib.metrics import regression_report
from mllib.prep import StandardScaler, add_bias, one_hot, train_test_split

TRUE_COEFFICIENTS = {
    "area_sqft": 165.0,
    "bedrooms": 12_000.0,
    "bathrooms": 18_000.0,
    "age_years": -900.0,
    "has_garage": 25_000.0,
}


class MultipleLinearRegressionNormalEq:
    """b = (X'X)^-1 X'y

    Uses `np.linalg.pinv` rather than `inv`. The pseudo-inverse returns the
    minimum-norm solution when X'X is singular instead of raising -- which is
    what you want the moment two of your columns are duplicates.
    """

    def __init__(self) -> None:
        self.coef_: np.ndarray | None = None
        self.intercept_: float = 0.0

    def fit(self, X, y) -> "MultipleLinearRegressionNormalEq":
        Xb = add_bias(X)
        y = np.asarray(y, float).ravel()

        beta = np.linalg.pinv(Xb.T @ Xb) @ Xb.T @ y

        self.intercept_ = float(beta[0])
        self.coef_ = beta[1:]
        return self

    def predict(self, X) -> np.ndarray:
        return add_bias(X) @ np.concatenate([[self.intercept_], self.coef_])


class MultipleLinearRegressionGD:
    """Same model by gradient descent.

    Vectorised gradient:  dJ/db = (2/n) * X' (Xb - y)

    Features must be scaled first. With raw inputs, `area_sqft` (~1500) and
    `has_garage` (0 or 1) live on wildly different scales, so a learning rate
    that suits one diverges on the other.
    """

    def __init__(self, lr: float = 0.05, n_iters: int = 5000) -> None:
        self.lr = lr
        self.n_iters = n_iters
        self.beta_: np.ndarray | None = None
        self.history_: list[float] = []

    def fit(self, X, y) -> "MultipleLinearRegressionGD":
        Xb = add_bias(X)
        y = np.asarray(y, float).ravel()
        n = Xb.shape[0]
        self.beta_ = np.zeros(Xb.shape[1])

        for _ in range(self.n_iters):
            residual = Xb @ self.beta_ - y
            gradient = (2 / n) * (Xb.T @ residual)
            self.beta_ -= self.lr * gradient
            self.history_.append(float(np.mean(residual**2)))

        return self

    @property
    def intercept_(self) -> float:
        return float(self.beta_[0])

    @property
    def coef_(self) -> np.ndarray:
        return self.beta_[1:]

    def predict(self, X) -> np.ndarray:
        return add_bias(X) @ self.beta_


def build_design_matrix(df):
    """Numeric columns as-is, `location` one-hot encoded with the first level
    dropped.

    Dropping one level matters: keep all three and the dummy columns sum to the
    intercept column, X'X becomes singular, and the coefficients stop being
    uniquely identified. That is the dummy variable trap.
    """
    numeric = ["area_sqft", "bedrooms", "bathrooms", "age_years", "has_garage"]
    X_num = df[numeric].to_numpy(float)

    dummies, categories = one_hot(df["location"].to_numpy())
    X_cat = dummies[:, 1:]  # drop first -> baseline is categories[0]
    names = numeric + [f"location={c}" for c in categories[1:]]

    return np.hstack([X_num, X_cat]), names, categories


def main() -> None:
    df = make_house_prices()
    X, names, categories = build_design_matrix(df)
    y = df["price"].to_numpy(float)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

    banner("Multiple linear regression -- from scratch")
    print(f"{X.shape[1]} features, {len(df)} rows   baseline location = '{categories[0]}'\n")

    normal = MultipleLinearRegressionNormalEq().fit(X_train, y_train)

    print(f"{'feature':<20} {'recovered':>14} {'ground truth':>14}")
    print("-" * 50)
    for name, coef in zip(names, normal.coef_):
        truth = TRUE_COEFFICIENTS.get(name)
        truth_str = f"{truth:14.2f}" if truth is not None else f"{'--':>14}"
        print(f"{name:<20} {coef:14.2f} {truth_str}")
    print(f"{'intercept':<20} {normal.intercept_:14.2f}")

    print("\ntest-set performance (normal equation):")
    for k, v in regression_report(y_test, normal.predict(X_test), X.shape[1]).items():
        print(f"  {k:8s} {v:14.4f}")

    # Gradient descent on scaled features, then map the weights back to the
    # original units so the two solvers are comparable.
    scaler = StandardScaler().fit(X_train)
    gd = MultipleLinearRegressionGD(lr=0.05, n_iters=5000)
    gd.fit(scaler.transform(X_train), y_train)

    unscaled_coef = gd.coef_ / scaler.scale_
    unscaled_intercept = gd.intercept_ - float(unscaled_coef @ scaler.mean_)

    print("\ngradient descent (weights mapped back to original units):")
    for name, coef in zip(names, unscaled_coef):
        print(f"  {name:<20} {coef:14.2f}")
    print(f"  {'intercept':<20} {unscaled_intercept:14.2f}")
    print(f"  cost {gd.history_[0]:,.0f} -> {gd.history_[-1]:,.0f}")

    print("\nUnscaled gradient descent is left as an exercise -- try it and watch")
    print("it either diverge or crawl, depending on the learning rate.")


if __name__ == "__main__":
    main()
