# 01 · Simple Linear Regression

> One input, one output, a straight line through the cloud of points.
> This is the whole course in miniature — do it properly and the rest is variations.

```
y = b0 + b1 · x
```

| symbol | meaning |
|---|---|
| `b0` | intercept — predicted `y` when `x = 0` |
| `b1` | slope — how much `y` moves per unit of `x` |

**The data.** 120 students, hours studied → exam score, generated from
`score = 12 + 7.5 × hours + noise`. You know the true answer, so you can tell
whether your model found it.

---

## What you're minimising

Mean squared error:

```
J(b0, b1) = (1/n) · Σ (ŷᵢ - yᵢ)²
```

Squared rather than absolute for two reasons: it's differentiable everywhere
(so calculus works), and it punishes big misses disproportionately.

---

## Part 1 — the closed form

Differentiate `J`, set both partial derivatives to zero, solve. You get:

```
b1 = Σ (x - x̄)(y - ȳ) / Σ (x - x̄)²
b0 = ȳ - b1 · x̄
```

Exact, one shot, nothing to tune. Only possible because the model is linear and
the cost is quadratic.

> The fitted line always passes through `(x̄, ȳ)`. Once you have the slope, the
> intercept follows from that fact alone.

## Part 2 — gradient descent

Start anywhere, repeatedly step downhill:

```
dJ/db1 = (2/n) · Σ (ŷ - y) · x
dJ/db0 = (2/n) · Σ (ŷ - y)

b1 ← b1 - lr · dJ/db1
b0 ← b0 - lr · dJ/db0
```

Slower and approximate — but it still works when there's no closed form, which
is why every neural network is trained this way.

**Both methods land on the same numbers.** MSE is convex: one minimum, many
roads to it. That agreement is your proof that both are right.

⚠️ Update both parameters from the *same* `ŷ`. If you update the slope and then
recompute `ŷ` before the intercept, it's no longer gradient descent.

---

## Your task

| File | Do this |
|---|---|
| `scratch.py` | 4 TODOs — numpy only, no sklearn |
| `with_library.py` | 3 TODOs — the same thing in scikit-learn, then register it |

Then:

```bash
cd ml/supervised-learning/01-linear-regression/01-simple-linear-regression
python check.py
```

`check.py` compares your output against scikit-learn on identical data. Green
means numerically correct, not just "it ran".

Stuck? `solution/` has both files worked out with commentary. Try first — a
wrong attempt you then fix teaches far more than a correct answer you read.

---

## Then see it live

`with_library.py` ends with `save_model(...)`, which registers the model. Start
the stack from the project root:

```bash
./run api     # http://127.0.0.1:8000/docs
./run web     # http://localhost:3100
```

Your model appears at **/playground/exam-score-linear** with a form built from
the feature list you declared. Sanity check: 9 hours should predict ≈ 79 marks.

---

## Assumptions worth knowing

Linear regression is trustworthy only when:

1. **Linearity** — the relationship really is a straight line
2. **Independence** — rows don't influence each other (time series violate this)
3. **Homoscedasticity** — error spread is constant across the range of `x`
4. **Normality of residuals** — matters for confidence intervals, not the fit itself

Plot residuals against predictions. A funnel shape breaks #3; a curve breaks #1
and means you want [polynomial regression](../03-polynomial-regression/).

---

## Experiments

Once it's green, break it on purpose — this is where the intuition comes from:

- Set `lr=0.1` in `SimpleLinearRegressionGD`. Watch the cost hit `nan`. That's
  "learning rate too high": each step overshoots and the parameters explode.
- Drop `n_iters` to 50. Gradient descent stops short of the closed-form answer.
- Add an outlier — `x=2.0, y=100.0` — to the training data. See how far one
  point drags the whole line. Squared error has no defence against outliers.
- Predict for 20 hours studied. The data only covers 0.5–10. Does the answer
  stay believable?

## Next

[02 · Multiple Linear Regression](../02-multiple-linear-regression/) — many
features at once, matrix form, and the categorical-variable trap.
