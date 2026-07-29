"""Reference solution for scratch.py.

Read this after you have attempted the exercise, not before. The comments
explain *why* each line is what it is -- that is the part worth taking.
"""

from __future__ import annotations

import numpy as np

from mllib.datasets import make_study_hours
from mllib.metrics import r2_score, root_mean_squared_error
from mllib.prep import train_test_split


class SimpleLinearRegressionOLS:
    """The closed form.

    Derivation, briefly: write the cost J = sum((b0 + b1*x - y)^2), take the
    partial derivatives with respect to b0 and b1, set both to zero. That gives
    two linear equations in two unknowns; solving them gives exactly this.

    Because the cost is quadratic and convex, that stationary point is the
    global minimum. No iteration, no learning rate, nothing to tune.
    """

    def __init__(self) -> None:
        self.intercept_ = 0.0
        self.slope_ = 0.0

    def fit(self, x, y) -> "SimpleLinearRegressionOLS":
        x = np.asarray(x, float).ravel()
        y = np.asarray(y, float).ravel()

        x_mean, y_mean = x.mean(), y.mean()

        # Covariance of x and y over the variance of x -- that is all a slope is.
        numerator = np.sum((x - x_mean) * (y - y_mean))
        denominator = np.sum((x - x_mean) ** 2)

        self.slope_ = float(numerator / denominator)

        # The fitted line always passes through (x_mean, y_mean), so once the
        # slope is known the intercept follows immediately.
        self.intercept_ = float(y_mean - self.slope_ * x_mean)
        return self

    def predict(self, x) -> np.ndarray:
        return self.intercept_ + self.slope_ * np.asarray(x, float).ravel()


class SimpleLinearRegressionGD:
    """The iterative form.

    Slower and only approximate here -- but unlike the closed form it keeps
    working when the model has a million parameters and no analytic solution,
    which is why every neural network is trained this way.
    """

    def __init__(self, lr: float = 0.01, n_iters: int = 5000) -> None:
        self.lr = lr
        self.n_iters = n_iters
        self.intercept_ = 0.0
        self.slope_ = 0.0
        self.history_: list[float] = []

    def fit(self, x, y) -> "SimpleLinearRegressionGD":
        x = np.asarray(x, float).ravel()
        y = np.asarray(y, float).ravel()
        n = len(x)

        for _ in range(self.n_iters):
            y_pred = self.intercept_ + self.slope_ * x
            error = y_pred - y  # predicted minus actual: this sets the gradient sign

            d_slope = (2 / n) * np.sum(error * x)
            d_intercept = (2 / n) * np.sum(error)

            # Both updates use the SAME y_pred, computed before either changed.
            # Recomputing in between is a different (and wrong) algorithm.
            self.slope_ -= self.lr * d_slope
            self.intercept_ -= self.lr * d_intercept

            self.history_.append(float(np.mean(error**2)))

        return self

    def predict(self, x) -> np.ndarray:
        return self.intercept_ + self.slope_ * np.asarray(x, float).ravel()


def main() -> None:
    df = make_study_hours()
    x, y = df["hours_studied"].to_numpy(), df["exam_score"].to_numpy()
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2)

    print("Simple linear regression -- reference solution")
    print("data was generated from:  score = 12 + 7.5 * hours + noise")
    print(f"train {len(x_train)} rows / test {len(x_test)} rows\n")

    ols = SimpleLinearRegressionOLS().fit(x_train, y_train)
    print(f"closed form       intercept={ols.intercept_:8.4f}  slope={ols.slope_:7.4f}")

    gd = SimpleLinearRegressionGD(lr=0.01, n_iters=5000).fit(x_train, y_train)
    print(f"gradient descent  intercept={gd.intercept_:8.4f}  slope={gd.slope_:7.4f}")
    print(f"                  cost {gd.history_[0]:.2f} -> {gd.history_[-1]:.4f}")

    print("\nThe two agree because MSE is convex -- one minimum, many roads to it.")
    print("Neither recovers 12 and 7.5 exactly, and they should not: the data has")
    print("noise, and a fit that reproduced the generating parameters exactly")
    print("would have to be fitting the noise as well.\n")

    y_pred = ols.predict(x_test)
    print(f"test rmse  {root_mean_squared_error(y_test, y_pred):8.4f}")
    print(f"test r2    {r2_score(y_test, y_pred):8.4f}")

    print("\npredictions:")
    for hours in (2.0, 5.0, 8.5):
        print(f"  {hours:4.1f} hours -> {ols.predict([hours])[0]:6.2f} marks")


if __name__ == "__main__":
    main()
