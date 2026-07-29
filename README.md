# ml-learning

Learn each ML algorithm by writing it twice — once from scratch in numpy, once
with scikit-learn — then serve it over an API and use it from a Next.js app.

The loop for every topic:

```
   write it from scratch  →  write it with the library  →  check.py grades both
                                        ↓
                          save_model() registers it
                                        ↓
                  FastAPI serves it  →  Next.js predicts with it
```

Writing it by hand teaches you what the algorithm does. Writing it with the
library teaches you what you'll actually use. Getting identical numbers from
both is how you know you understood it. Shipping it is how it stops being
homework.

---

## Setup

```bash
cd ml-learning
./run setup
```

Installs a Python virtualenv, the web dependencies, and generates the datasets.
One command, run once.

## Daily use

```bash
./run topics          # every topic and its status
./run check           # grade all your work
./run check simple    # grade just the topics matching "simple"
./run api             # FastAPI on :8000  (docs at /docs)
./run web             # Next.js on :3100
```

## Start here

```bash
./run topics
cd ml/supervised-learning/01-linear-regression/01-simple-linear-regression
open README.md
```

---

## Layout

```
ml-learning/
├── run                     one entry point for every command
├── practise.py             the topic navigator behind ./run topics
│
├── ml/                     ← where you do the learning
│   ├── mllib/              shared helpers (datasets, metrics, checker, registry)
│   ├── data/               generated CSVs
│   ├── artifacts/          trained models + registry.json
│   │
│   ├── preprocessing/
│   ├── supervised-learning/
│   │   ├── 01-linear-regression/
│   │   │   ├── 01-simple-linear-regression/
│   │   │   │   ├── README.md          theory + your task
│   │   │   │   ├── scratch.py         ← you write this (numpy only)
│   │   │   │   ├── with_library.py    ← you write this (scikit-learn)
│   │   │   │   ├── check.py           grades both against sklearn
│   │   │   │   └── solution/          reference, for after you've tried
│   │   │   ├── 02-multiple-linear-regression/
│   │   │   └── ...
│   │   ├── 02-logistic-regression/
│   │   └── ...
│   ├── unsupervised-learning/
│   ├── model-selection/
│   └── neural-networks/
│
├── api/                    FastAPI — serves every registered model
└── web/                    Next.js — playground + house price estimator
```

Every topic folder has the same four things, so once you've done one you know
how to do all of them.

---

## How a model gets from Python to the browser

There is no per-model code in the API or the frontend. The whole contract is
the `save_model(...)` call at the end of a `with_library.py`:

```python
save_model(
    pipeline,
    name="exam-score-linear",
    task="regression",
    target="exam_score",
    features=[
        {"name": "hours_studied", "type": "number", "label": "Hours studied",
         "default": 5.0, "min": 0, "max": 12, "step": 0.5},
    ],
    metrics={"r2_test": 0.94},
)
```

That writes `ml/artifacts/<name>.joblib` plus an entry in `registry.json`. The
API picks it up at `/models` and `/predict/<name>`; the playground renders a
form from the `features` list. **Train a new model and it appears in the UI
with no frontend changes.** Retrain while the API is running and it hot-reloads
on the next request.

Serialise the *pipeline*, not the bare model — a model without its scaler and
encoder isn't deployable.

---

## The two web pages

| Page | What it demonstrates |
|---|---|
| `/playground` | Auto-generated form per model, driven by the registry. Scales to any model you add. |
| `/house-price` | A hand-built product page over one model — sliders, location cards, an error bar on the estimate. |

Worth comparing the code: `PredictionForm.tsx` is generic and scales;
`HouseForm.tsx` is specific and reads like a real product. Most real systems
end up with both.

The browser never calls port 8000 directly — it posts to a Next route handler
which forwards to FastAPI. That's the production pattern: the model service
stays private, and there's one place to add auth or rate limiting later.

---

## Current state

Run `./run topics` for the live view.

- **01 Simple Linear Regression** — full exercise, ready to do
- **02 Multiple / 03 Polynomial / 04 Ridge** — worked reference examples with
  commentary; exercise stubs to be added when you get there
- Everything else — folders and structure in place, filled in as you go

Three models are trained in this working copy so the app has something to serve
immediately. Trained artifacts are gitignored rather than committed — after a
fresh clone, run the `solution/with_library.py` files (or your own, once
they're green) to populate `ml/artifacts/`.

---

## Notes

**Ports.** Web is on **3100**, not 3000 — 3000 is taken by another project on
this machine. API is on 8000.

**Python 3.9.** That's what's on this machine. Two consequences, both handled:
`X | None` annotations can't be evaluated at runtime (so the pydantic models in
`api/main.py` use `Optional[...]`), and NumPy 2.0 on Apple silicon emits
spurious `matmul` warnings that `mllib/__init__.py` filters. Moving to Python
3.11+ would let you drop both workarounds.

**Synthetic data.** `make_*` datasets are generated from known coefficients, so
you can check whether your model recovers them. `load_*` datasets are real ones
bundled with scikit-learn. The house-price model is trained on synthetic
listings — it's a working demo of the pipeline, not property advice.
