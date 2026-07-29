"""Simple linear regression WITH scikit-learn.

The same problem in a handful of lines. Two things to notice as you write it:

  1. How much of scratch.py disappears.
  2. That the numbers come out identical -- which is how you know your
     from-scratch version was right.

The last part trains a model and registers it, which is what makes it appear
in the FastAPI service and the Next.js app. That is the payoff: something you
implemented by hand, serving real predictions over HTTP.

Fill in every TODO, then run:

    python check.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import cross_val_score, train_test_split

from mllib.check import NotImplementedYet
from mllib.datasets import make_study_hours
from mllib.registry import save_model


def build_model() -> LinearRegression:
    """Return an unfitted LinearRegression."""
    # TODO 1: return LinearRegression()
    raise NotImplementedYet("build_model")


def fit_model(X, y) -> LinearRegression:
    """Fit and return the model.

    Note the shape rule: sklearn wants X as 2-D (n_samples, n_features) even
    when there is one feature, while y stays 1-D. A 1-D X is the single most
    common sklearn error you will hit -- `reshape(-1, 1)` fixes it.
    """
    # TODO 2: build the model, call .fit(X, y), return it.
    raise NotImplementedYet("fit_model")


def evaluate(model, X_test, y_test) -> dict:
    """Return {"r2": ..., "mae": ...} on the test set."""
    # TODO 3: predict, then compute both metrics with the sklearn functions
    # already imported above.
    raise NotImplementedYet("evaluate")


def main() -> None:
    df = make_study_hours()
    X = df[["hours_studied"]].to_numpy()  # 2-D on purpose
    y = df["exam_score"].to_numpy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    print("Simple linear regression -- scikit-learn\n")

    model = fit_model(X_train, y_train)
    print(f"intercept  {model.intercept_:8.4f}")
    print(f"slope      {model.coef_[0]:8.4f}")

    scores = evaluate(model, X_test, y_test)
    print(f"\ntest r2    {scores['r2']:8.4f}")
    print(f"test mae   {scores['mae']:8.4f}")

    # Cross-validation: five different train/test splits instead of one, so the
    # score does not depend on which rows happened to land in the test set.
    cv = cross_val_score(build_model(), X, y, cv=5, scoring="r2")
    print(f"5-fold cv r2  {cv.mean():.4f} +/- {cv.std():.4f}")

    # ----------------------------------------------------------------------
    # Register it so the API can serve it
    # ----------------------------------------------------------------------
    # Refit on ALL the data first. The train/test split existed to estimate
    # performance honestly; once you trust the estimate, throwing away 20% of
    # your data for the shipped model is just waste.
    final = fit_model(X, y)

    save_model(
        final,
        name="exam-score-linear",
        task="regression",
        description="Predicts exam score from hours studied. Your first from-scratch model, served over HTTP.",
        target="exam_score",
        features=[
            {
                "name": "hours_studied",
                "type": "number",
                "label": "Hours studied",
                "default": 5.0,
                "min": 0,
                "max": 12,
                "step": 0.5,
            }
        ],
        metrics={
            "r2_test": float(scores["r2"]),
            "mae_test": float(scores["mae"]),
            "cv_r2_mean": float(cv.mean()),
        },
    )

    print("\nNow start the API and the web app -- this model is live:")
    print("  ./run api      then      ./run web")


if __name__ == "__main__":
    main()
