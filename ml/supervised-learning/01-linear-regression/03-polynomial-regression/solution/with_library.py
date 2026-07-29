"""Polynomial regression with scikit-learn.

`PolynomialFeatures` + `StandardScaler` + `LinearRegression` in a pipeline is
the whole of scratch.py. The extra mile here is picking the degree properly:
a validation curve over cross-validation folds rather than eyeballing one split.

Run:  python with_library.py
"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from mllib.compare import banner, compare
from mllib.datasets import make_nonlinear
from mllib.metrics import regression_report
from mllib.prep import train_test_split as scratch_split
from mllib.registry import save_model

from scratch import PolynomialRegression  # noqa: E402


def poly_pipeline(degree: int, alpha: float | None = None) -> Pipeline:
    model = LinearRegression() if alpha is None else Ridge(alpha=alpha)
    return make_pipeline(
        PolynomialFeatures(degree=degree, include_bias=False),
        StandardScaler(),
        model,
    )


def main() -> None:
    df = make_nonlinear()
    X = df[["x"]].to_numpy()
    y = df["y"].to_numpy()
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

    banner("Polynomial regression -- scikit-learn")

    # ----------------------------------------------------------------------
    # Validation curve: cross-validated, so the test set stays untouched
    # ----------------------------------------------------------------------
    degrees = [1, 2, 3, 4, 6, 8, 10, 12, 15]
    print(f"{'degree':>7} {'cv rmse':>12} {'cv std':>10} {'test rmse':>12}")
    print("-" * 44)

    scores = []
    for d in degrees:
        cv = -cross_val_score(
            poly_pipeline(d), X_train, y_train, cv=5, scoring="neg_root_mean_squared_error"
        )
        fitted = poly_pipeline(d).fit(X_train, y_train)
        test_rmse = np.sqrt(mean_squared_error(y_test, fitted.predict(X_test)))
        scores.append(cv.mean())
        print(f"{d:>7} {cv.mean():>12.4f} {cv.std():>10.4f} {test_rmse:>12.4f}")

    best_degree = degrees[int(np.argmin(scores))]
    print("-" * 44)
    print(f"cross-validation picks degree {best_degree}")
    print("Note it picks this without ever seeing the test set -- that is the")
    print("point. Choosing a hyperparameter by test score turns the test set")
    print("into a training set and the reported score into a fiction.\n")

    # ----------------------------------------------------------------------
    # Regularisation rescues a too-high degree
    # ----------------------------------------------------------------------
    print("degree 15, with and without a ridge penalty:")
    for alpha in (None, 0.1, 1.0, 10.0, 100.0):
        fitted = poly_pipeline(15, alpha).fit(X_train, y_train)
        rmse = np.sqrt(mean_squared_error(y_test, fitted.predict(X_test)))
        coef_size = np.abs(fitted[-1].coef_).max()
        label = "no penalty" if alpha is None else f"alpha={alpha:g}"
        print(f"  {label:<14} test rmse {rmse:8.4f}   largest |coef| {coef_size:10.2f}")
    print("\nOverfitting shows up as enormous coefficients fighting each other.")
    print("Shrink them and a degree-15 model behaves like a degree-3 one.")

    # ----------------------------------------------------------------------
    # Scratch vs library
    # ----------------------------------------------------------------------
    xs_tr, xs_te, ys_tr, ys_te = scratch_split(X.ravel(), y, test_size=0.3)
    mine = PolynomialRegression(degree=3).fit(xs_tr, ys_tr)
    theirs = poly_pipeline(3).fit(xs_tr.reshape(-1, 1), ys_tr)

    compare(
        "degree-3 test metrics (same split)",
        regression_report(ys_te, mine.predict(xs_te)),
        regression_report(ys_te, theirs.predict(xs_te.reshape(-1, 1))),
    )

    # ----------------------------------------------------------------------
    # Register for the API
    # ----------------------------------------------------------------------
    final = poly_pipeline(best_degree).fit(X, y)
    save_model(
        final,
        name="curve-fit-polynomial",
        task="regression",
        description=f"Degree-{best_degree} polynomial fitted to a cubic signal. Try x outside [-4, 4] to see extrapolation fail.",
        target="y",
        features=[{"name": "x", "type": "number", "label": "x", "default": 1.0, "min": -6, "max": 6, "step": 0.1}],
        metrics={
            "r2_test": float(r2_score(y_test, poly_pipeline(best_degree).fit(X_train, y_train).predict(X_test))),
            "degree": float(best_degree),
        },
    )

    print("\nextrapolation warning:")
    for xi in (3.5, 5.0, 8.0):
        print(f"  x = {xi:4.1f} -> {final.predict([[xi]])[0]:12.2f}"
              f"{'   (outside training range)' if abs(xi) > 4 else ''}")
    print("Polynomials do not extrapolate. Past the training range they run off")
    print("to +/- infinity, and nothing in the fit warns you.")


if __name__ == "__main__":
    main()
