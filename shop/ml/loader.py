"""Thread-safe, version-keyed model loader cache with schema & library version validation."""

from __future__ import annotations

from dataclasses import dataclass
import logging
from pathlib import Path
import threading
from typing import Any, Sequence

from django.conf import settings
import joblib
import numpy as np
from sklearn.pipeline import Pipeline

from shop.ml.features import FEATURE_NAMES
from shop.ml.trainer import (
    ARTIFACT_FORMAT_VERSION,
    get_runtime_library_versions,
    validate_artifact_path,
)
from shop.models import ModelVersion

logger = logging.getLogger(__name__)

REQUIRED_LIBRARY_KEYS: tuple[str, ...] = ("python", "scikit_learn", "numpy", "joblib")


class ModelLoadError(RuntimeError):
    """Raised when a model artifact cannot be safely validated or loaded."""


@dataclass(frozen=True)
class LoadedModelArtifact:
    model_version: str
    pipeline: Pipeline
    feature_names: tuple[str, ...]
    library_versions: dict[str, str]


_cache_lock = threading.Lock()
_cached_version: str | None = None
_cached_artifact_path: Path | None = None
_cached_artifact: LoadedModelArtifact | None = None


def clear_model_cache() -> None:
    """Reset the in-process model cache (primarily for tests)."""
    global _cached_version, _cached_artifact_path, _cached_artifact
    with _cache_lock:
        _cached_version = None
        _cached_artifact_path = None
        _cached_artifact = None


def _major_version(version_str: str) -> str:
    return version_str.split(".", 1)[0].strip()


def _validate_loaded_bundle(raw: Any, *, expected_version: str) -> LoadedModelArtifact:
    if not isinstance(raw, dict):
        raise ModelLoadError(
            "Model artifact must be a versioned metadata bundle containing a scikit-learn Pipeline."
        )

    if raw.get("format_version") != ARTIFACT_FORMAT_VERSION:
        raise ModelLoadError(
            f"Unsupported artifact format_version={raw.get('format_version')!r}; "
            f"expected {ARTIFACT_FORMAT_VERSION}."
        )

    pipeline = raw.get("pipeline")
    if not isinstance(pipeline, Pipeline):
        raise ModelLoadError("Artifact 'pipeline' must be an sklearn.pipeline.Pipeline instance.")

    feature_names = raw.get("feature_names")
    if not isinstance(feature_names, (list, tuple)) or tuple(feature_names) != FEATURE_NAMES:
        raise ModelLoadError(
            f"Artifact feature schema mismatch: got {feature_names!r}, expected {list(FEATURE_NAMES)!r}."
        )

    library_versions = raw.get("library_versions")
    if not isinstance(library_versions, dict) or any(
        not isinstance(library_versions.get(k), str) or not library_versions[k].strip()
        for k in REQUIRED_LIBRARY_KEYS
    ):
        raise ModelLoadError(
            f"Artifact is missing required library_versions metadata ({', '.join(REQUIRED_LIBRARY_KEYS)})."
        )

    runtime_versions = get_runtime_library_versions()
    for lib in ("scikit_learn", "numpy", "joblib"):
        saved_ver = library_versions[lib]
        curr_ver = runtime_versions[lib]
        if _major_version(saved_ver) != _major_version(curr_ver):
            raise ModelLoadError(
                f"Incompatible {lib} major version: artifact trained with {saved_ver}, runtime is {curr_ver}."
            )
        if saved_ver != curr_ver:
            logger.warning(
                "Model %s trained with %s==%s, loading under %s==%s",
                expected_version,
                lib,
                saved_ver,
                lib,
                curr_ver,
            )

    pos_indices = np.where(pipeline.classes_ == 1)[0]
    if len(pos_indices) != 1:
        raise ModelLoadError("Loaded pipeline does not define positive class 1.")

    return LoadedModelArtifact(
        model_version=str(raw.get("model_version") or expected_version),
        pipeline=pipeline,
        feature_names=tuple(feature_names),
        library_versions={k: str(library_versions[k]) for k in REQUIRED_LIBRARY_KEYS},
    )


def load_model_for_version(
    model_version: ModelVersion,
    *,
    artifacts_dir: Path | str | None = None,
) -> LoadedModelArtifact:
    """Load, validate, and cache the sklearn Pipeline bundle keyed by model_version.version.

    Verifies path containment inside MODEL_ARTIFACTS_DIR before calling joblib.load,
    validates feature schema and library version compatibility, and hot-switches whenever
    active.version changes without restarting the server.
    """
    global _cached_version, _cached_artifact_path, _cached_artifact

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
            _cached_artifact is not None
            and _cached_version == model_version.version
            and _cached_artifact_path == resolved_path
        ):
            return _cached_artifact

    if not resolved_path.is_file():
        raise ModelLoadError(f"Model artifact not found on disk: {resolved_path}")

    raw_bundle = joblib.load(resolved_path)
    loaded = _validate_loaded_bundle(raw_bundle, expected_version=model_version.version)

    with _cache_lock:
        _cached_version = model_version.version
        _cached_artifact_path = resolved_path
        _cached_artifact = loaded
    return loaded


def predict_return_probability(
    model: LoadedModelArtifact | Pipeline,
    feature_vector: Sequence[int],
) -> float:
    """Compute positive-class (returned == 1) probability from a validated Pipeline artifact."""
    if isinstance(model, LoadedModelArtifact):
        if len(feature_vector) != len(model.feature_names):
            raise ModelLoadError(
                f"Expected {len(model.feature_names)} features, received {len(feature_vector)}."
            )
        pipeline = model.pipeline
    else:
        pipeline = model

    pos_indices = np.where(pipeline.classes_ == 1)[0]
    if len(pos_indices) != 1:
        raise ModelLoadError("Loaded pipeline does not define positive class 1.")
    pos_col = int(pos_indices[0])

    X = np.asarray([list(feature_vector)], dtype=np.float64)
    proba = pipeline.predict_proba(X)[0, pos_col]
    return float(proba)
