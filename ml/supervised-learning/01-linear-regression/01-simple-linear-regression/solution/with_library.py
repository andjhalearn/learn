"""Reference solution for with_library.py.

Forty lines of scratch.py become three. That is the trade the whole field
makes -- and the reason to write scratch.py first is so that these three lines
are shorthand for something you understand, not a black box.
"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import cross_val_score, train_test_split

from mllib.datasets import make_study_hours
from mllib.registry import save_model


def build_model() -> LinearRegression:
    return LinearRegression()


def fit_model(X, y) -> LinearRegression:
    X = np.asarray(X, float)
    if X.ndim == 1:
        # sklearn requires 2-D X. Being forgiving here means check.py and the
        # exercises can pass either shape without surprises.
        X = X.reshape(-1, 1)
    return build_model().fit(X, y)


def evaluate(model, X_test, y_test) -> dict:
    y_pred = model.predict(X_test)
    return {
        "r2": float(r2_score(y_test, y_pred)),
        "mae": float(mean_absolute_error(y_test, y_pred)),
    }


def main() -> None:
    df = make_study_hours()
    X = df[["hours_studied"]].to_numpy()
    y = df["exam_score"].to_numpy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    print("Simple linear regression -- reference solution (scikit-learn)\n")

    model = fit_model(X_train, y_train)
    print(f"intercept  {model.intercept_:8.4f}")
    print(f"slope      {model.coef_[0]:8.4f}")

    scores = evaluate(model, X_test, y_test)
    print(f"\ntest r2    {scores['r2']:8.4f}")
    print(f"test mae   {scores['mae']:8.4f}")

    cv = cross_val_score(build_model(), X, y, cv=5, scoring="r2")
    print(f"5-fold cv r2  {cv.mean():.4f} +/- {cv.std():.4f}")
    print("\nThe cv spread matters more than the single test score: it tells you")
    print("how much of that score was luck in the split.")

    # Refit on everything before shipping -- the split existed to estimate
    # performance, and once you trust the estimate, holding back 20% is waste.
    final = fit_model(X, y)

    save_model(
        final,
        name="exam-score-linear",
        task="regression",
        description="Predicts exam score from hours studied. The first model in the course, served over HTTP.",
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
