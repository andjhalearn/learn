# Multiple Linear Regression

Many inputs, one output.

```
y = b0 + b1*x1 + b2*x2 + ... + bp*xp
```

In matrix form — with a leading column of ones in `X` so the intercept is just
another weight — this collapses to `y = Xb`.

## The normal equation

```
b = (XᵀX)⁻¹ Xᵀ y
```

Exact, no hyperparameters. Two catches:

- **O(p³)** in the number of features. Fine at 50 features, painful at 50,000.
- **`XᵀX` must be invertible.** It is not when two columns are perfectly
  correlated, or when you have more features than rows. `scratch.py` uses
  `np.linalg.pinv` so this degrades instead of crashing — but a pseudo-inverse
  answer on collinear data is arbitrary, not correct. That is what
  [ridge](../ridge-regression/) fixes properly.

## Categorical features and the dummy variable trap

A linear model cannot consume the string `"city"`. One-hot encode it — but drop
one level:

| location | is_suburb | is_city |
|---|---|---|
| rural | 0 | 0 | ← baseline, encoded by both being 0 |
| suburb | 1 | 0 |
| city | 0 | 1 |

Keep all three columns and they sum to the intercept's column of ones. `XᵀX`
goes singular and the coefficients are no longer uniquely identified. Hence
`drop="first"` in sklearn's `OneHotEncoder`, and `dummies[:, 1:]` in scratch.

## Why scaling matters here but not in simple regression

The normal equation does not care about feature scale. Gradient descent very
much does: `area_sqft ≈ 1500` and `has_garage ∈ {0,1}` produce a cost surface
shaped like a ravine, and any learning rate that makes progress along one axis
oscillates on the other. `scratch.py` standardises before descending, then maps
the weights back to original units:

```
coef_raw = coef_scaled / scale
intercept_raw = intercept_scaled - coef_raw · mean
```

## Reading standardised coefficients

After standardisation each coefficient means "change in `y` per one standard
deviation of that feature" — so they are comparable across features. Raw-unit
coefficients are not: `165` per sq ft and `25000` per garage say nothing about
which matters more until you know how much each varies.

## Pipelines

`with_library.py` uses `ColumnTransformer` + `Pipeline`. This is not decoration:

- Preprocessing gets fitted on training folds only, so `cross_val_score` stays
  honest instead of leaking test statistics through a pre-fitted scaler.
- The saved artifact contains the scaler, the encoder and the model. A model
  serialised without its preprocessing is not deployable.

## Files

| File | What it does |
|---|---|
| `scratch.py` | Normal equation + vectorised gradient descent, manual one-hot |
| `with_library.py` | `ColumnTransformer` + `Pipeline`, compares to scratch, **registers `house-price-linear` for the API** |

## Run

```bash
python scratch.py
python with_library.py     # writes ml/artifacts/house-price-linear.joblib
```

The registered model is what the FastAPI service serves and the Next.js form
calls. Retrain and it hot-reloads on the next request.

## Things to try

- Duplicate a column (`X[:, 0]` twice) and compare `pinv` against `np.linalg.inv`.
  One returns numbers, the other raises `LinAlgError`.
- Drop `drop="first"` from the encoder and watch the coefficients scatter while
  the predictions stay identical.
- Compare `r2` on train vs test. A large gap with 7 features is unlikely — come
  back to this after [polynomial regression](../polynomial-regression/) makes it obvious.
