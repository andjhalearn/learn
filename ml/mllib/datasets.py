"""Datasets used across the exercises.

Two kinds live here:

* `load_*`  -> real datasets bundled with scikit-learn (no network needed).
* `make_*`  -> reproducible synthetic datasets, generated from a fixed seed and
               cached as CSV under `ml/data/` so every notebook/script and the
               API see byte-identical numbers.

The synthetic ones are clearly synthetic. They exist because a house-price form
is a friendlier demo in the Next.js UI than 10 anonymised medical features --
do not read anything real into the coefficients.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn import datasets as sk_datasets

from mllib.paths import DATA_DIR

SEED = 42


# --------------------------------------------------------------------------
# Synthetic
# --------------------------------------------------------------------------


def make_study_hours(n: int = 120, seed: int = SEED) -> pd.DataFrame:
    """One feature, one target -- the canonical simple-linear-regression toy.

    exam_score = 12 + 7.5 * hours_studied + noise
    """
    path = DATA_DIR / "study-hours.csv"
    if path.exists():
        return pd.read_csv(path)

    rng = np.random.default_rng(seed)
    hours = rng.uniform(0.5, 10.0, size=n)
    noise = rng.normal(0.0, 5.0, size=n)
    score = np.clip(12.0 + 7.5 * hours + noise, 0, 100)

    df = pd.DataFrame({"hours_studied": hours.round(2), "exam_score": score.round(2)})
    df.to_csv(path, index=False)
    return df


def make_house_prices(n: int = 1500, seed: int = SEED) -> pd.DataFrame:
    """Multi-feature regression dataset shaped like a house listing.

    Price is a known linear function of the numeric features plus a categorical
    location premium, so you can check whether a fitted model recovers the
    ground-truth coefficients.
    """
    path = DATA_DIR / "house-prices.csv"
    if path.exists():
        return pd.read_csv(path)

    rng = np.random.default_rng(seed)

    area = rng.normal(1500, 450, n).clip(400, 4000)
    bedrooms = rng.integers(1, 6, n)
    bathrooms = rng.integers(1, 4, n)
    age = rng.integers(0, 60, n)
    garage = rng.integers(0, 2, n)
    location = rng.choice(["suburb", "city", "rural"], n, p=[0.45, 0.35, 0.20])

    premium = pd.Series(location).map({"city": 90_000, "suburb": 30_000, "rural": 0}).to_numpy()

    price = (
        45_000
        + 165.0 * area
        + 12_000 * bedrooms
        + 18_000 * bathrooms
        - 900.0 * age
        + 25_000 * garage
        + premium
        + rng.normal(0, 22_000, n)
    ).clip(35_000, None)

    df = pd.DataFrame(
        {
            "area_sqft": area.round(0).astype(int),
            "bedrooms": bedrooms,
            "bathrooms": bathrooms,
            "age_years": age,
            "has_garage": garage,
            "location": location,
            "price": price.round(0).astype(int),
        }
    )
    df.to_csv(path, index=False)
    return df


def make_nonlinear(n: int = 200, seed: int = SEED) -> pd.DataFrame:
    """y = 0.5x^3 - 2x^2 + 3x + 5 + noise -- for polynomial regression."""
    path = DATA_DIR / "nonlinear.csv"
    if path.exists():
        return pd.read_csv(path)

    rng = np.random.default_rng(seed)
    x = rng.uniform(-4, 4, n)
    y = 0.5 * x**3 - 2 * x**2 + 3 * x + 5 + rng.normal(0, 4.0, n)

    df = pd.DataFrame({"x": x.round(4), "y": y.round(4)})
    df.to_csv(path, index=False)
    return df


def make_collinear(n: int = 200, p: int = 25, seed: int = SEED) -> pd.DataFrame:
    """Wide, highly-correlated, mostly-irrelevant features.

    Only the first 5 columns actually drive the target. This is the dataset
    where ridge / lasso / elastic-net earn their keep and plain OLS falls over.
    """
    path = DATA_DIR / "collinear.csv"
    if path.exists():
        return pd.read_csv(path)

    rng = np.random.default_rng(seed)
    base = rng.normal(0, 1, (n, 5))
    # Remaining features are noisy copies of the first five -> near-collinear.
    extra = base[:, rng.integers(0, 5, p - 5)] + rng.normal(0, 0.15, (n, p - 5))
    X = np.hstack([base, extra])

    true_coef = np.zeros(p)
    true_coef[:5] = [8.0, -4.0, 6.0, 0.0, 2.5]
    y = X @ true_coef + rng.normal(0, 1.5, n)

    df = pd.DataFrame(X, columns=[f"f{i}" for i in range(p)])
    df["y"] = y
    df.to_csv(path, index=False)
    return df


# --------------------------------------------------------------------------
# Real (bundled with scikit-learn, no download)
# --------------------------------------------------------------------------


def load_diabetes() -> pd.DataFrame:
    """442 patients, 10 features, disease progression after one year."""
    bunch = sk_datasets.load_diabetes(as_frame=True)
    df = bunch.frame.copy()
    return df.rename(columns={"target": "progression"})


def load_iris() -> pd.DataFrame:
    """150 flowers, 4 measurements, 3 species -- multiclass classification."""
    bunch = sk_datasets.load_iris(as_frame=True)
    df = bunch.frame.copy()
    df["species"] = df["target"].map(dict(enumerate(bunch.target_names)))
    return df.drop(columns=["target"])


def load_breast_cancer() -> pd.DataFrame:
    """569 biopsies, 30 features, malignant vs benign -- binary classification."""
    bunch = sk_datasets.load_breast_cancer(as_frame=True)
    df = bunch.frame.copy()
    return df.rename(columns={"target": "is_benign"})


def load_wine() -> pd.DataFrame:
    """178 wines, 13 chemical measurements, 3 cultivars."""
    bunch = sk_datasets.load_wine(as_frame=True)
    return bunch.frame.copy()


if __name__ == "__main__":
    for fn in (make_study_hours, make_house_prices, make_nonlinear, make_collinear):
        df = fn()
        print(f"{fn.__name__:20s} {df.shape}")
    print(f"\nwritten to {DATA_DIR}")
