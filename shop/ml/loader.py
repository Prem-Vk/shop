"""Thread-safe, version-keyed model loader cache with safe artifact path validation."""

from __future__ import annotations

from pathlib import Path
import threading
from typing import Any, Sequence

from django.conf import settings
import joblib
import numpy as np

from shop.ml.trainer import validate_artifact_path
from shop.models import ModelVersion


class ModelLoadError(RuntimeError):
    """Raised when a model artifact cannot be safely validated or loaded."""


_cache_lock = threading.Lock()
_cached_version: str | None = None
_cached_artifact_path: Path | None = None
_cached_model: Any | None = None


def clear_model_cache() -> None:
    """Reset the in-process model cache (primarily for tests)."""
    global _cached_version, _cached_artifact_path, _cached_model
    with _cache_lock:
        _cached_version = None
        _cached_artifact_path = None
        _cached_model = None


def load_model_for_version(
    model_version: ModelVersion,
    *,
    artifacts_dir: Path | str | None = None,
) -> Any:
    """Load and cache the sklearn artifact keyed by model_version.version.

    Verifies the artifact path resolves strictly inside MODEL_ARTIFACTS_DIR before
    calling joblib.load. When a new ModelVersion becomes active, the version key
    changes and the new artifact is loaded immediately without restarting the server.
    """
    global _cached_version, _cached_artifact_path, _cached_model

    base_dir = (
        Path(artifacts_dir).resolve()
        if artifacts_dir is not None
        else Path(settings.MODEL_ARTIFACTS_DIR).resolve()
    )
    try:
        resolved_path = validate_artifact_path(model_version.artifact_path, base_dir)
    except ValueError as exc:
        raise ModelLoadError(str(exc)) from exc

    with _cache_lock:
        if (
            _cached_model is not None
            and _cached_version == model_version.version
            and _cached_artifact_path == resolved_path
        ):
            return _cached_model

    if not resolved_path.is_file():
        raise ModelLoadError(f"Model artifact not found on disk: {resolved_path}")

    loaded = joblib.load(resolved_path)

    with _cache_lock:
        _cached_version = model_version.version
        _cached_artifact_path = resolved_path
        _cached_model = loaded
    return loaded


def predict_return_probability(model: Any, feature_vector: Sequence[int]) -> float:
    """Compute positive-class (returned == 1) probability from a loaded classifier."""
    pos_indices = np.where(model.classes_ == 1)[0]
    if len(pos_indices) != 1:
        raise ModelLoadError("Loaded model does not define positive class 1.")
    pos_col = int(pos_indices[0])

    X = np.asarray([list(feature_vector)], dtype=np.float64)
    proba = model.predict_proba(X)[0, pos_col]
    return float(proba)
