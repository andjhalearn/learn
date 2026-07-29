"""Polynomial regression, from scratch.

The trick: polynomial regression is not a new algorithm. It is ordinary linear
regression on transformed features.

    y = b0 + b1*x + b2*x^2 + b3*x^3

is linear in b even though it is curved in x. Build the columns [x, x^2, x^3],
hand them to the normal equation, done.

What this file is really about is the bias-variance trade-off. Sweeping the
degree from 1 to 15 shows underfitting turn into overfitting, with the sweet
spot visible in the gap between train and test error.

Run:  python scratch.py
"""

from __future__ import annotations

import numpy as np

from mllib.compare import banner
from mllib.datasets import make_nonlinear
from mllib.metrics import r2_score, root_mean_squared_error
from mllib.prep import StandardScaler, add_bias, polynomial_features, train_test_split


class PolynomialRegression:
    """Expand to polynomial features, then solve the normal equation.

    Standardising after expansion is not optional at high degree: with x up to
    4, x^15 reaches 10^9 while x itself is order 1. Left raw, X'X spans ~18
    orders of magnitude and the solve dissolves into floating-point noise.
    """

    def __init__(self, degree: int = 2) -> None:
        self.degree = degree
        self.scaler = StandardScaler()
        self.beta_: np.ndarray | None = None

    def _expand(self, X) -> np.ndarray:
        return polynomial_features(X, self.degree)

    def fit(self, X, y) -> "PolynomialRegression":
        Z = self.scaler.fit_transform(self._expand(X))
        Zb = add_bias(Z)
        self.beta_ = np.linalg.pinv(Zb.T @ Zb) @ Zb.T @ np.asarray(y, float).ravel()
        return self

    def predict(self, X) -> np.ndarray:
        Z = self.scaler.transform(self._expand(X))
        return add_bias(Z) @ self.beta_


def sweep(x_train, y_train, x_test, y_test, degrees) -> tuple[int, list[tuple]]:
    """Fit every degree, then label each one relative to the best in the sweep.

    Labels are derived from the numbers rather than asserted from the degree --
    which matters, because the same degree is fine with 140 rows and a disaster
    with 20.
    """
    measured = []
    for degree in degrees:
        model = PolynomialRegression(degree).fit(x_train, y_train)
        measured.append(
            (
                degree,
                root_mean_squared_error(y_train, model.predict(x_train)),
                root_mean_squared_error(y_test, model.predict(x_test)),
                r2_score(y_test, model.predict(x_test)),
            )
        )

    best_rmse = min(m[2] for m in measured)
    best_degree = next(m[0] for m in measured if m[2] == best_rmse)

    rows = []
    for degree, train_rmse, test_rmse, test_r2 in measured:
        gap = test_rmse / max(train_rmse, 1e-12)  # how much worse test is than train
        rel = test_rmse / best_rmse               # how far off the best this is

        if gap > 2.0:
            verdict = "overfit -- memorising noise"
        elif rel > 1.15:
            verdict = "underfit -- too rigid to bend"
        else:
            verdict = "balanced"

        rows.append((degree, train_rmse, test_rmse, test_r2, verdict))

    return best_degree, rows


def print_sweep(title: str, rows) -> None:
    print(f"\n{title}")
    print(f"{'degree':>7} {'train rmse':>12} {'test rmse':>12} {'test r2':>10}   verdict")
    print("-" * 64)
    for degree, tr, te, r2, verdict in rows:
        print(f"{degree:>7} {tr:>12.4f} {te:>12.4f} {r2:>10.4f}   {verdict}")
    print("-" * 64)


def main() -> None:
    df = make_nonlinear()
    x, y = df["x"].to_numpy(), df["y"].to_numpy()
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.3)

    banner("Polynomial regression -- from scratch")
    print("true curve:  y = 0.5x^3 - 2x^2 + 3x + 5 + noise")

    degrees = [1, 2, 3, 4, 6, 8, 10, 12, 15]

    # ----------------------------------------------------------------------
    # Plenty of data
    # ----------------------------------------------------------------------
    best_big, rows_big = sweep(x_train, y_train, x_test, y_test, degrees)
    print_sweep(f"A. {len(x_train)} training rows", rows_big)
    print(f"best test rmse at degree {best_big}")
    print("Degrees 1-2 clearly underfit. Past degree 3 the curve barely improves,")
    print("but note it barely degrades either -- with this much data, the extra")
    print("terms have nothing to latch onto, so overfitting stays invisible.")

    # ----------------------------------------------------------------------
    # Starve it, and the same degrees overfit hard
    # ----------------------------------------------------------------------
    small_n = 20
    best_small, rows_small = sweep(
        x_train[:small_n], y_train[:small_n], x_test, y_test, degrees
    )
    print_sweep(f"B. the same sweep on only {small_n} training rows", rows_small)
    print(f"best test rmse at degree {best_small}")
    print("Now the high degrees fall apart: train error keeps dropping toward")
    print("zero while test error explodes. A degree-15 polynomial has 15 knobs")
    print("and 20 points -- it can thread the noise exactly.")

    print("\nThe bias-variance trade-off, in one line each:")
    print("  high bias     -> train and test error both high, and close together")
    print("  balanced      -> both low, gap small")
    print("  high variance -> train error tiny, test error large, gap huge")
    print("\nModel capacity is only excessive relative to how much data you have.")
    print("And only the test column can tell them apart -- judged on training")
    print("error alone, the highest degree always wins.")

    model = PolynomialRegression(best_big).fit(x_train, y_train)
    print(f"\npredictions from the degree-{best_big} fit:")
    for xi in (-3.0, 0.0, 2.0, 3.5):
        print(f"  x = {xi:5.1f} -> y = {model.predict([xi])[0]:8.3f}")


if __name__ == "__main__":
    main()
