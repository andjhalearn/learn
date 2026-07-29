"""Grades scratch.py and with_library.py against scikit-learn.

    python check.py

Green means your maths is right, not just that the code ran.
"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LinearRegression

from mllib.check import Checker
from mllib.datasets import make_study_hours
from mllib.prep import train_test_split

import scratch
import with_library


def main() -> int:
    c = Checker("01 - Simple Linear Regression")

    df = make_study_hours()
    x, y = df["hours_studied"].to_numpy(), df["exam_score"].to_numpy()
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2)

    # The trusted answer, from sklearn on the identical split.
    ref = LinearRegression().fit(x_train.reshape(-1, 1), y_train)
    ref_intercept, ref_slope = float(ref.intercept_), float(ref.coef_[0])
    ref_pred = ref.predict(x_test.reshape(-1, 1))

    # ----------------------------------------------------------------- OLS
    ols = c.attempt("OLS fit runs", lambda: scratch.SimpleLinearRegressionOLS().fit(x_train, y_train))
    if ols is not None:
        c.close("OLS slope", getattr(ols, "slope_", None), ref_slope)
        c.close("OLS intercept", getattr(ols, "intercept_", None), ref_intercept)

        pred = c.attempt("OLS predict runs", lambda: ols.predict(x_test))
        if pred is not None:
            c.close_array("OLS predictions", pred, ref_pred)

    # ------------------------------------------------------ gradient descent
    gd = c.attempt(
        "GD fit runs",
        lambda: scratch.SimpleLinearRegressionGD(lr=0.01, n_iters=5000).fit(x_train, y_train),
    )
    if gd is not None:
        # Looser tolerance: gradient descent approaches the closed form, it
        # does not reproduce it bit for bit.
        c.close("GD slope", getattr(gd, "slope_", None), ref_slope, tol=1e-3)
        c.close("GD intercept", getattr(gd, "intercept_", None), ref_intercept, tol=1e-3)

        history = getattr(gd, "history_", [])
        if not history:
            c.todo("GD cost history", "history_ is empty -- append the MSE each iteration")
        else:
            c.truthy(
                "GD cost decreases",
                history[-1] < history[0],
                f"{history[0]:.2f} -> {history[-1]:.4f}",
            )
            monotonic = all(b <= a + 1e-9 for a, b in zip(history, history[1:]))
            c.truthy(
                "GD cost never increases",
                monotonic,
                "smooth descent" if monotonic else "cost went back up -- learning rate too high",
            )

    # ------------------------------------------------------------- library
    built = c.attempt("build_model returns a LinearRegression", with_library.build_model)
    if built is not None:
        c.truthy("build_model type", isinstance(built, LinearRegression), type(built).__name__)

    fitted = c.attempt(
        "fit_model runs", lambda: with_library.fit_model(x_train.reshape(-1, 1), y_train)
    )
    if fitted is not None:
        c.close("fit_model slope", float(np.ravel(fitted.coef_)[0]), ref_slope)
        c.close("fit_model intercept", float(fitted.intercept_), ref_intercept)

        scores = c.attempt(
            "evaluate runs", lambda: with_library.evaluate(fitted, x_test.reshape(-1, 1), y_test)
        )
        if scores is not None:
            if not isinstance(scores, dict):
                c.fail("evaluate returns a dict", f"got {type(scores).__name__}")
            else:
                from sklearn.metrics import mean_absolute_error, r2_score

                c.close("evaluate r2", scores.get("r2"), r2_score(y_test, ref_pred))
                c.close("evaluate mae", scores.get("mae"), mean_absolute_error(y_test, ref_pred))

    # ------------------------------------------------------- the real lesson
    if ols is not None and fitted is not None:
        try:
            c.truthy(
                "scratch matches sklearn",
                abs(ols.slope_ - float(np.ravel(fitted.coef_)[0])) < 1e-6,
                "your hand-written OLS and sklearn agree to 6 decimal places",
            )
        except Exception:  # noqa: BLE001
            pass

    return c.report()


if __name__ == "__main__":
    raise SystemExit(main())
