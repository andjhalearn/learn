"""FastAPI service that serves every model in the registry.

There is deliberately no per-model code here. A training script calls
`save_model(...)`, and the model shows up at `/models` and `/predict/{name}`
with its input schema attached -- so the Next.js app can render a form for a
model that did not exist when the frontend was written.

Run:  ./run api        (or: uvicorn api.main:app --reload --port 8000)
Docs: http://localhost:8000/docs
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, Optional, Union

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# Make `mllib` importable when running from the repo root without installing.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ml"))

from mllib.paths import ARTIFACTS_DIR  # noqa: E402
from mllib.registry import list_models, load_model  # noqa: E402

app = FastAPI(
    title="ml-learning API",
    description="Serves the models you train in the ml/ exercises.",
    version="1.0.0",
)

# The Next app proxies through its own route handler, so the browser never
# calls this service cross-origin. CORS is here only so you can hit the API
# directly from devtools or another tool while debugging. Port 3100 rather
# than the usual 3000, which is often already taken by another project.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3100", "http://127.0.0.1:3100"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class ModelCache:
    """Loads joblib artifacts lazily and reloads them when the file changes.

    Retraining a model while the API is running should just work -- without
    this, you would get stale predictions from the previously loaded object
    and no indication anything was wrong.
    """

    def __init__(self) -> None:
        self._cache: dict[str, tuple[float, Any]] = {}

    def get(self, name: str):
        registry = list_models()
        if name not in registry:
            raise KeyError(name)

        path = ARTIFACTS_DIR / registry[name]["artifact"]
        mtime = path.stat().st_mtime

        cached = self._cache.get(name)
        if cached is None or cached[0] != mtime:
            self._cache[name] = (mtime, load_model(name))

        return self._cache[name][1]


cache = ModelCache()


# NOTE: pydantic evaluates these annotations at runtime, so `from __future__
# import annotations` does not make `dict[str, Any]` or `X | None` safe here on
# Python 3.9 -- the typing constructs are required.
class PredictRequest(BaseModel):
    inputs: Dict[str, Any] = Field(
        ...,
        description="Feature name -> value. Must cover every feature the model expects.",
        json_schema_extra={"example": {"hours_studied": 6.5}},
    )


class PredictResponse(BaseModel):
    model: str
    task: str
    prediction: Union[float, str]
    probabilities: Optional[Dict[str, float]] = None
    inputs: Dict[str, Any]


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "models": len(list_models())}


@app.get("/models")
def get_models() -> dict:
    """Everything the frontend needs to render a form per model."""
    registry = list_models()
    if not registry:
        return {
            "models": [],
            "hint": "No models yet. Run a with_library.py exercise to train and register one.",
        }
    return {"models": list(registry.values())}


@app.get("/models/{name}")
def get_model(name: str) -> dict:
    registry = list_models()
    if name not in registry:
        raise HTTPException(404, f"No model named '{name}'. Available: {sorted(registry)}")
    return registry[name]


@app.post("/predict/{name}", response_model=PredictResponse)
def predict(name: str, request: PredictRequest) -> PredictResponse:
    registry = list_models()
    if name not in registry:
        raise HTTPException(404, f"No model named '{name}'. Available: {sorted(registry)}")

    meta = registry[name]
    expected = [f["name"] for f in meta["features"]]

    missing = [f for f in expected if f not in request.inputs]
    if missing:
        raise HTTPException(422, f"Missing feature(s): {missing}. Expected: {expected}")

    # Column order must match training. A dict is unordered as far as the
    # model is concerned, so rebuild the row explicitly from `expected`.
    row = {}
    for feature in meta["features"]:
        value = request.inputs[feature["name"]]
        if feature.get("type") == "category":
            row[feature["name"]] = str(value)
        else:
            try:
                row[feature["name"]] = float(value)
            except (TypeError, ValueError):
                raise HTTPException(
                    422, f"Feature '{feature['name']}' must be a number, got {value!r}"
                )

    X = pd.DataFrame([row], columns=expected)

    try:
        model = cache.get(name)
        raw = model.predict(X)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(500, f"Prediction failed: {type(exc).__name__}: {exc}")

    value = raw[0]

    probabilities = None
    if meta["task"] == "classification" and hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)[0]
        classes = [str(c) for c in getattr(model, "classes_", range(len(proba)))]
        probabilities = {c: float(p) for c, p in zip(classes, proba)}

    prediction: float | str
    if isinstance(value, (str, np.str_)):
        prediction = str(value)
    else:
        prediction = float(value)

    return PredictResponse(
        model=name,
        task=meta["task"],
        prediction=prediction,
        probabilities=probabilities,
        inputs=request.inputs,
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
