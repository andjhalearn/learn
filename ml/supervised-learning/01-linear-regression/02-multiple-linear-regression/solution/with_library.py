"""Multiple linear regression with scikit-learn -- and the model the API serves.

Beyond matching scratch.py, this script introduces the two pieces of sklearn
that matter most in production:

  * `ColumnTransformer` -- different preprocessing per column (scale the
    numbers, one-hot the categories) declared in one object.
  * `Pipeline` -- preprocessing and model bundled together, so the exact same
    transformations run at predict time. Serialise the pipeline, not the
    model; a model without its scaler is useless.

The fitted pipeline is registered as `house-price-linear`, which is what the
FastAPI service and the Next.js form use.

Run:  python with_library.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from mllib.compare import banner, compare
from mllib.datasets import make_house_prices
from mllib.metrics import regression_report
from mllib.prep import train_test_split as scratch_split
from mllib.registry import save_model

from scratch import MultipleLinearRegressionNormalEq, build_design_matrix  # noqa: E402

NUMERIC = ["area_sqft", "bedrooms", "bathrooms", "age_years", "has_garage"]
CATEGORICAL = ["location"]


def build_pipeline() -> Pipeline:
    pre = ColumnTransformer(
        [
            ("num", StandardScaler(), NUMERIC),
            ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), CATEGORICAL),
        ]
    )
    return Pipeline([("prep", pre), ("model", LinearRegression())])


def main() -> None:
    df = make_house_prices()
    X = df[NUMERIC + CATEGORICAL]
    y = df["price"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    banner("Multiple linear regression -- scikit-learn")

    pipe = build_pipeline().fit(X_train, y_train)

    feature_names = pipe.named_steps["prep"].get_feature_names_out()
    coefs = pipe.named_steps["model"].coef_

    print("coefficients (on standardised numeric features):")
    for name, c in sorted(zip(feature_names, coefs), key=lambda t: -abs(t[1])):
        print(f"  {name:<25} {c:14.2f}")
    print(f"  {'intercept':<25} {pipe.named_steps['model'].intercept_:14.2f}")
    print("\nBecause the numerics are standardised, each coefficient reads as")
    print("'rupees per one standard deviation of that feature' -- which makes")
    print("them directly comparable to each other, unlike raw-unit weights.")

    y_pred = pipe.predict(X_test)
    print(f"\ntest r2   {r2_score(y_test, y_pred):.4f}")
    print(f"test mae  {mean_absolute_error(y_test, y_pred):,.0f}")

    cv = cross_val_score(build_pipeline(), X, y, cv=5, scoring="r2")
    print(f"5-fold cv r2  {cv.mean():.4f} +/- {cv.std():.4f}")

    # ----------------------------------------------------------------------
    # Scratch vs library on an identical split
    # ----------------------------------------------------------------------
    Xs, names, _ = build_design_matrix(df)
    ys = df["price"].to_numpy(float)
    Xs_tr, Xs_te, ys_tr, ys_te = scratch_split(Xs, ys, test_size=0.2)

    mine = MultipleLinearRegressionNormalEq().fit(Xs_tr, ys_tr)
    theirs = LinearRegression().fit(Xs_tr, ys_tr)

    compare(
        "coefficients (raw units, same split)",
        {n: c for n, c in zip(names, mine.coef_)} | {"intercept": mine.intercept_},
        {n: c for n, c in zip(names, theirs.coef_)} | {"intercept": float(theirs.intercept_)},
    )
    compare(
        "test metrics (same split)",
        regression_report(ys_te, mine.predict(Xs_te)),
        regression_report(ys_te, theirs.predict(Xs_te)),
    )

    # ----------------------------------------------------------------------
    # Register for the API -- refit on all the data first
    # ----------------------------------------------------------------------
    final = build_pipeline().fit(X, y)
    save_model(
        final,
        name="house-price-linear",
        task="regression",
        description="Predicts house price from size, rooms, age, garage and location.",
        target="price",
        features=[
            {"name": "area_sqft", "type": "number", "label": "Area (sq ft)", "default": 1500, "min": 400, "max": 4000, "step": 50},
            {"name": "bedrooms", "type": "number", "label": "Bedrooms", "default": 3, "min": 1, "max": 6, "step": 1},
            {"name": "bathrooms", "type": "number", "label": "Bathrooms", "default": 2, "min": 1, "max": 4, "step": 1},
            {"name": "age_years", "type": "number", "label": "Age (years)", "default": 10, "min": 0, "max": 60, "step": 1},
            {"name": "has_garage", "type": "number", "label": "Garage (0 or 1)", "default": 1, "min": 0, "max": 1, "step": 1},
            {"name": "location", "type": "category", "label": "Location", "options": ["rural", "suburb", "city"], "default": "suburb"},
        ],
        metrics={
            "r2_test": float(r2_score(y_test, y_pred)),
            "mae_test": float(mean_absolute_error(y_test, y_pred)),
            "cv_r2_mean": float(cv.mean()),
        },
    )

    sample = pd.DataFrame([{"area_sqft": 2000, "bedrooms": 3, "bathrooms": 2,
                            "age_years": 5, "has_garage": 1, "location": "city"}])
    print(f"\nsanity check -> {final.predict(sample)[0]:,.0f}")


if __name__ == "__main__":
    main()
