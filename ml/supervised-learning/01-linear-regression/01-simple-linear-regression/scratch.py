"""Simple linear regression WITHOUT any ML library.

Allowed: numpy, and the helpers in mllib (data loading, metrics, splitting).
Not allowed: sklearn. That is the whole point of this file.

Fill in every TODO, then run:

    python check.py

Read README.md first -- it has the formulas. Do not open solution/ until you
have made a real attempt; a wrong attempt you then fix teaches more than a
correct answer you read.
"""

from __future__ import annotations

import numpy as np

from mllib.check import NotImplementedYet
from mllib.datasets import make_study_hours
from mllib.metrics import r2_score, root_mean_squared_error
from mllib.prep import train_test_split


# ==========================================================================
# PART 1 -- the closed form (ordinary least squares)
# ==========================================================================


class SimpleLinearRegressionOLS:
    """Fit y = intercept + slope * x by the exact least-squares formula.

        slope     = sum((x - x_mean) * (y - y_mean)) / sum((x - x_mean)^2)
        intercept = y_mean - slope * x_mean
    """

    def __init__(self) -> None:
        self.intercept_ = 0.0
        self.slope_ = 0.0

    def fit(self, x, y) -> "SimpleLinearRegressionOLS":
        x = np.asarray(x, float).ravel()
        y = np.asarray(y, float).ravel()

        # TODO 1: compute self.slope_ and self.intercept_ using the formulas above.
        #
        # Hints:
        #   x.mean() gives the mean of an array.
        #   np.sum(...) sums an array.
        #   (x - x_mean) * (y - y_mean) works elementwise -- no loop needed.
        raise NotImplementedYet("SimpleLinearRegressionOLS.fit")

        return self

    def predict(self, x) -> np.ndarray:
        x = np.asarray(x, float).ravel()

        # TODO 2: return the predicted y values for x.
        raise NotImplementedYet("SimpleLinearRegressionOLS.predict")


# ==========================================================================
# PART 2 -- gradient descent
# ==========================================================================


class SimpleLinearRegressionGD:
    """Same line, found by stepping downhill on the cost surface instead.

    Cost (mean squared error):
        J = (1/n) * sum((y_pred - y)^2)

    Gradients:
        dJ/d_slope     = (2/n) * sum((y_pred - y) * x)
        dJ/d_intercept = (2/n) * sum(y_pred - y)

    Update rule, applied every iteration:
        slope     = slope     - lr * dJ/d_slope
        intercept = intercept - lr * dJ/d_intercept
    """

    def __init__(self, lr: float = 0.01, n_iters: int = 5000) -> None:
        self.lr = lr
        self.n_iters = n_iters
        self.intercept_ = 0.0
        self.slope_ = 0.0
        self.history_: list[float] = []  # cost after each iteration

    def fit(self, x, y) -> "SimpleLinearRegressionGD":
        x = np.asarray(x, float).ravel()
        y = np.asarray(y, float).ravel()
        n = len(x)

        for _ in range(self.n_iters):
            # TODO 3: one gradient descent step.
            #   a) y_pred  = current prediction for x
            #   b) error   = y_pred - y          (this order matters for the sign)
            #   c) compute both gradients
            #   d) update self.slope_ and self.intercept_
            #   e) append the current MSE to self.history_
            #
            # Careful: update BOTH parameters from the SAME y_pred. If you
            # update the slope and then recompute y_pred before the intercept,
            # you are no longer doing gradient descent.
            raise NotImplementedYet("SimpleLinearRegressionGD.fit")

        return self

    def predict(self, x) -> np.ndarray:
        x = np.asarray(x, float).ravel()

        # TODO 4: same as TODO 2.
        raise NotImplementedYet("SimpleLinearRegressionGD.predict")


# ==========================================================================
# PART 3 -- use it
# ==========================================================================


def main() -> None:
    df = make_study_hours()
    x, y = df["hours_studied"].to_numpy(), df["exam_score"].to_numpy()
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2)

    print("Simple linear regression -- your implementation")
    print(f"data was generated from:  score = 12 + 7.5 * hours + noise")
    print(f"train {len(x_train)} rows / test {len(x_test)} rows\n")

    ols = SimpleLinearRegressionOLS().fit(x_train, y_train)
    print(f"closed form       intercept={ols.intercept_:8.4f}  slope={ols.slope_:7.4f}")

    gd = SimpleLinearRegressionGD(lr=0.01, n_iters=5000).fit(x_train, y_train)
    print(f"gradient descent  intercept={gd.intercept_:8.4f}  slope={gd.slope_:7.4f}")
    if gd.history_:
        print(f"                  cost {gd.history_[0]:.2f} -> {gd.history_[-1]:.4f}")

    y_pred = ols.predict(x_test)
    print(f"\ntest rmse  {root_mean_squared_error(y_test, y_pred):8.4f}")
    print(f"test r2    {r2_score(y_test, y_pred):8.4f}")

    print("\npredictions:")
    for hours in (2.0, 5.0, 8.5):
        print(f"  {hours:4.1f} hours -> {ols.predict([hours])[0]:6.2f} marks")


if __name__ == "__main__":
    main()
