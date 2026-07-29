"""Tiny model registry -- the bridge between training scripts and the API.

A training script calls `save_model(...)` at the end; the FastAPI service reads
`ml/artifacts/registry.json` at startup and exposes every entry as a prediction
endpoint. No database, no MLflow -- one JSON index plus joblib files.

    save_model(
        pipeline,
        name="house-price-linear",
        task="regression",
        features=[...],
        target="price",
        metrics={"r2": 0.94},
    )
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any, Literal

import joblib

from mllib.paths import ARTIFACTS_DIR

REGISTRY_PATH = ARTIFACTS_DIR / "registry.json"

Task = Literal["regression", "classification", "clustering"]


def _read_registry() -> dict[str, Any]:
    if not REGISTRY_PATH.exists():
        return {}
    return json.loads(REGISTRY_PATH.read_text())


def _write_registry(registry: dict[str, Any]) -> None:
    REGISTRY_PATH.write_text(json.dumps(registry, indent=2, sort_keys=True) + "\n")


def save_model(
    model: Any,
    *,
    name: str,
    task: Task,
    features: list[dict[str, Any]] | list[str],
    target: str,
    metrics: dict[str, float] | None = None,
    classes: list[str] | None = None,
    description: str = "",
) -> str:
    """Persist `model` and register it for the API.

    `features` may be a plain list of names, or a list of dicts describing each
    input so the Next.js form can render itself:

        {"name": "area_sqft", "type": "number", "default": 1500, "min": 400}
        {"name": "location", "type": "category", "options": ["city", "suburb"]}
    """
    normalised = [
        {"name": f, "type": "number"} if isinstance(f, str) else dict(f) for f in features
    ]

    model_path = ARTIFACTS_DIR / f"{name}.joblib"
    joblib.dump(model, model_path)

    registry = _read_registry()
    registry[name] = {
        "name": name,
        "task": task,
        "description": description,
        "artifact": model_path.name,
        "features": normalised,
        "target": target,
        "classes": classes,
        "metrics": metrics or {},
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    _write_registry(registry)

    print(f"saved  {model_path}")
    print(f"       registered as '{name}'  ({task})")
    return name


def load_model(name: str):
    registry = _read_registry()
    if name not in registry:
        raise KeyError(f"'{name}' is not registered. Known: {sorted(registry)}")
    return joblib.load(ARTIFACTS_DIR / registry[name]["artifact"])


def list_models() -> dict[str, Any]:
    return _read_registry()


def delete_model(name: str) -> None:
    registry = _read_registry()
    entry = registry.pop(name, None)
    if entry is None:
        return
    (ARTIFACTS_DIR / entry["artifact"]).unlink(missing_ok=True)
    _write_registry(registry)
