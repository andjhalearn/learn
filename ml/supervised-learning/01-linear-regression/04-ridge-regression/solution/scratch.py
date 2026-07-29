"""Ridge regression (L2 regularisation), from scratch.

Ordinary least squares minimises:      ||y - Xb||^2
Ridge adds a penalty on weight size:   ||y - Xb||^2 + alpha * ||b||^2

The closed form barely changes -- add alpha down the diagonal:

    b = (X'X + alpha*I)^-1 X'y

That single change does two things:

  * It makes the inverse always exist. X'X can be singular; X'X + alpha*I with
    alpha > 0 never is. Ridge was invented for exactly this, before anyone
    framed it as regularisation.
  * It shrinks coefficients toward zero, trading a little bias for a large
    drop in variance when features are correlated.

Note that ridge shrinks but never zeroes. Every feature keeps a non-zero
weight -- if you want actual feature selection, see lasso.

Run:  python scratch.py
"""

from __future__ import annotations

import numpy as np

from mllib.compare import banner
from mllib.datasets import make_collinear
from mllib.metrics import r2_score, root_mean_squared_error
from mllib.prep import StandardScaler, train_test_split

TRUE_COEF = np.array([8.0, -4.0, 6.0, 0.0, 2.5])


class RidgeRegression:
    """b = (X'X + alpha*I)^-1 X'y, with the intercept left unpenalised.

    Penalising the intercept would mean the model's predictions depend on where
    you happen to have put the origin of y -- shift every target up by 1000 and
    a penalised intercept could not follow. So: centre X and y, solve for the
    slopes without an intercept column, then recover the intercept from the means.

    Features must be standardised first, otherwise a single penalty value means
    something different for each column depending on its units.
    """

    def __init__(self, alpha: float = 1.0) -> None:
        self.alpha = alpha
        self.coef_: np.ndarray | None = None
        self.intercept_: float = 0.0

    def fit(self, X, y) -> "RidgeRegression":
        X = np.asarray(X, float)
        y = np.asarray(y, float).ravel()

        x_mean, y_mean = X.mean(axis=0), y.mean()
        Xc, yc = X - x_mean, y - y_mean

        n_features = Xc.shape[1]
        A = Xc.T @ Xc + self.alpha * np.eye(n_features)
        self.coef_ = np.linalg.solve(A, Xc.T @ yc)
        self.intercept_ = float(y_mean - x_mean @ self.coef_)
        return self

    def predict(self, X) -> np.ndarray:
        return np.asarray(X, float) @ self.coef_ + self.intercept_


def main() -> None:
    df = make_collinear()
    X = df.drop(columns=["y"]).to_numpy()
    y = df["y"].to_numpy()
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3)

    scaler = StandardScaler().fit(X_train)
    X_train_s, X_test_s = scaler.transform(X_train), scaler.transform(X_test)

    banner("Ridge regression -- from scratch")
    print(f"{X.shape[1]} features, {X.shape[0]} rows -- but only the first 5 drive y,")
    print("and the other 20 are noisy copies of those 5. Textbook collinearity.\n")

    print(f"{'alpha':>10} {'train rmse':>12} {'test rmse':>12} {'test r2':>10} {'sum|b|':>10} {'max|b|':>10}")
    print("-" * 68)

    results = []
    for alpha in (0.0, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0):
        model = RidgeRegression(alpha).fit(X_train_s, y_train)
        train_rmse = root_mean_squared_error(y_train, model.predict(X_train_s))
        test_rmse = root_mean_squared_error(y_test, model.predict(X_test_s))
        test_r2 = r2_score(y_test, model.predict(X_test_s))
        results.append((alpha, test_rmse))
        print(f"{alpha:>10.2f} {train_rmse:>12.4f} {test_rmse:>12.4f} {test_r2:>10.4f} "
              f"{np.abs(model.coef_).sum():>10.2f} {np.abs(model.coef_).max():>10.2f}")

    best_alpha = min(results, key=lambda t: t[1])[0]
    print("-" * 68)
    print(f"best test rmse at alpha = {best_alpha}\n")

    print("Read the two right-hand columns: as alpha rises the coefficients")
    print("shrink monotonically. Train error only ever gets worse -- ridge cannot")
    print("improve the fit on data it already saw. The win is on the test column,")
    print("and only up to a point; past the optimum, bias takes over.\n")

    unpenalised = RidgeRegression(0.0).fit(X_train_s, y_train)
    penalised = RidgeRegression(best_alpha).fit(X_train_s, y_train)

    print("what happened to the 5 real features (standardised units):")
    print(f"{'feature':<10} {'alpha=0':>12} {f'alpha={best_alpha:g}':>12}")
    print("-" * 36)
    for i in range(5):
        print(f"f{i:<9} {unpenalised.coef_[i]:>12.4f} {penalised.coef_[i]:>12.4f}")

    print("\nand the 20 irrelevant ones:")
    print(f"  alpha=0        sum|b| over f5..f24 = {np.abs(unpenalised.coef_[5:]).sum():8.2f}")
    print(f"  alpha={best_alpha:<8g} sum|b| over f5..f24 = {np.abs(penalised.coef_[5:]).sum():8.2f}")
    print(f"  coefficients that are exactly zero: {int(np.sum(penalised.coef_ == 0))} of {X.shape[1]}")
    print("\nZero of them. Ridge shrinks everything and eliminates nothing --")
    print("that is the structural difference from lasso, not a tuning issue.")


if __name__ == "__main__":
    main()
