"""Ridge regression with scikit-learn.

Adds the two things you actually want in practice:

  * `RidgeCV` -- picks alpha by cross-validation in one call, instead of the
    manual sweep in scratch.py.
  * A demonstration of why the penalty must be applied to standardised
    features, using the raw house data where the columns differ by 4 orders
    of magnitude.

Run:  python with_library.py
"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LinearRegression, Ridge, RidgeCV
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from mllib.compare import banner, compare
from mllib.datasets import make_collinear
from mllib.metrics import regression_report
from mllib.prep import StandardScaler as ScratchScaler
from mllib.prep import train_test_split as scratch_split

from scratch import RidgeRegression  # noqa: E402


def main() -> None:
    df = make_collinear()
    X = df.drop(columns=["y"]).to_numpy()
    y = df["y"].to_numpy()
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

    banner("Ridge regression -- scikit-learn")

    # ----------------------------------------------------------------------
    # OLS falls over on collinear data; ridge does not
    # ----------------------------------------------------------------------
    ols = make_pipeline(StandardScaler(), LinearRegression()).fit(X_train, y_train)
    print(f"plain OLS    test r2 {r2_score(y_test, ols.predict(X_test)):8.4f}   "
          f"max|coef| {np.abs(ols[-1].coef_).max():10.2f}")

    alphas = np.logspace(-3, 4, 60)
    ridge_cv = make_pipeline(StandardScaler(), RidgeCV(alphas=alphas)).fit(X_train, y_train)
    chosen = ridge_cv[-1].alpha_
    print(f"RidgeCV      test r2 {r2_score(y_test, ridge_cv.predict(X_test)):8.4f}   "
          f"max|coef| {np.abs(ridge_cv[-1].coef_).max():10.2f}   alpha={chosen:.4g}")

    print("\nOLS spreads enormous, mutually-cancelling weights across the")
    print("correlated copies -- it fits the training noise perfectly and")
    print("generalises worse. Ridge refuses to spend that much coefficient mass.")

    # ----------------------------------------------------------------------
    # Scaling is not optional
    # ----------------------------------------------------------------------
    print("\n" + "-" * 60)
    print("why the penalty needs standardised features")
    print("-" * 60)
    X_wild = X_train.copy()
    X_wild[:, 0] *= 10_000  # one column now dwarfs the rest
    X_wild_test = X_test.copy()
    X_wild_test[:, 0] *= 10_000

    unscaled = Ridge(alpha=10.0).fit(X_wild, y_train)
    scaled = make_pipeline(StandardScaler(), Ridge(alpha=10.0)).fit(X_wild, y_train)
    print(f"  alpha=10, no scaling   test r2 {r2_score(y_test, unscaled.predict(X_wild_test)):8.4f}")
    print(f"  alpha=10, standardised test r2 {r2_score(y_test, scaled.predict(X_wild_test)):8.4f}")
    print("  The penalty is on b^2. Rescaling a column by 10,000 divides its")
    print("  coefficient by 10,000, so that feature becomes effectively")
    print("  unpenalised while the rest are crushed. Same alpha, different model.")

    # ----------------------------------------------------------------------
    # Scratch vs library
    # ----------------------------------------------------------------------
    Xs_tr, Xs_te, ys_tr, ys_te = scratch_split(X, y, test_size=0.3)
    sc = ScratchScaler().fit(Xs_tr)
    Xs_tr_s, Xs_te_s = sc.transform(Xs_tr), sc.transform(Xs_te)

    mine = RidgeRegression(alpha=10.0).fit(Xs_tr_s, ys_tr)
    theirs = Ridge(alpha=10.0).fit(Xs_tr_s, ys_tr)

    compare(
        "alpha=10 coefficients (same split)",
        {f"f{i}": c for i, c in enumerate(mine.coef_[:6])} | {"intercept": mine.intercept_},
        {f"f{i}": c for i, c in enumerate(theirs.coef_[:6])} | {"intercept": float(theirs.intercept_)},
    )
    compare(
        "alpha=10 test metrics (same split)",
        regression_report(ys_te, mine.predict(Xs_te_s)),
        regression_report(ys_te, theirs.predict(Xs_te_s)),
    )

    print("\nsklearn's Ridge uses the same (X'X + alpha*I) solve and also leaves")
    print("the intercept unpenalised -- which is why these match exactly.")


if __name__ == "__main__":
    main()
