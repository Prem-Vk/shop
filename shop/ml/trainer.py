"""Versioned return-risk model training pipeline with streaming DB reads and AUC gate."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timezone as dt_timezone
import os
from pathlib import Path
import platform
import re
import tempfile
from typing import Iterator
import uuid
import zlib

from django.conf import settings
from django.db import connection, transaction
from django.db.models import Count, F, ValueRange, Window
from django.utils import timezone
import joblib
import numpy as np
import sklearn
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from shop.ml.features import FEATURE_NAMES, build_feature_vector
from shop.models import HistoricalOrder, ModelVersion

DEFAULT_MIN_AUC = 0.60
DEFAULT_STREAM_BATCH_SIZE = 5000
DEFAULT_MAX_IN_MEMORY_ROWS = 500_000
ARTIFACT_FORMAT_VERSION = 1
SAFE_VERSION_RE = re.compile(r"^[A-Za-z0-9._-]+$")
MODEL_ACTIVATION_ADVISORY_LOCK_KEY = 710421001


class TrainingError(Exception):
    """Raised when training cannot proceed due to invalid config or insufficient data."""


@dataclass(frozen=True)
class TrainingResult:
    model_version: ModelVersion
    activated: bool
    min_auc: float
    previous_active_version: str | None


def get_runtime_library_versions() -> dict[str, str]:
    """Capture exact runtime/ML library versions persisted alongside every model artifact."""
    return {
        "python": platform.python_version(),
        "scikit_learn": sklearn.__version__,
        "numpy": np.__version__,
        "joblib": joblib.__version__,
    }


def validate_artifact_path(artifact_path: Path | str, artifacts_dir: Path | str) -> Path:
    """Verify artifact_path resolves strictly inside artifacts_dir (prevents path traversal)."""
    base_dir = Path(artifacts_dir).resolve()
    resolved_target = Path(artifact_path).resolve()
    if not resolved_target.is_relative_to(base_dir) or resolved_target == base_dir:
        raise ValueError(
            f"Artifact path {resolved_target} escapes MODEL_ARTIFACTS_DIR {base_dir}."
        )
    return resolved_target


def generate_version_slug() -> str:
    """Generate a unique, filesystem-safe UTC version slug."""
    stamp = timezone.now().astimezone(dt_timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    slug = f"v{stamp}-{uuid.uuid4().hex[:8]}"
    if not SAFE_VERSION_RE.fullmatch(slug):  # pragma: no cover - defensive invariant
        raise ValueError(f"Generated unsafe version slug: {slug!r}")
    return slug


def _save_artifact_atomically(
    pipeline: Pipeline,
    version: str,
    artifacts_dir: Path,
) -> Path:
    """Persist Pipeline + feature schema + library versions atomically via temp file + os.replace."""
    if not SAFE_VERSION_RE.fullmatch(version):
        raise ValueError(f"Unsafe version slug: {version!r}")

    base_dir = artifacts_dir.resolve()
    base_dir.mkdir(parents=True, exist_ok=True)
    target_path = validate_artifact_path(base_dir / f"return_risk_{version}.joblib", base_dir)

    artifact_bundle = {
        "format_version": ARTIFACT_FORMAT_VERSION,
        "model_version": version,
        "pipeline": pipeline,
        "feature_names": list(FEATURE_NAMES),
        "library_versions": get_runtime_library_versions(),
    }

    fd, tmp_name = tempfile.mkstemp(
        dir=str(base_dir),
        prefix=f".return_risk_{version}_",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as tmp_fh:
            joblib.dump(artifact_bundle, tmp_fh)
            tmp_fh.flush()
            os.fsync(tmp_fh.fileno())
        os.replace(tmp_path, target_path)
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise

    return target_path


def _iter_training_chunks(
    *,
    batch_size: int = DEFAULT_STREAM_BATCH_SIZE,
) -> Iterator[tuple[list[str], np.ndarray, np.ndarray]]:
    """Stream (order_ids, X_chunk, y_chunk) from PostgreSQL via server-side cursor.

    Computes tie-safe strict `<` prior_orders inside PostgreSQL via window functions over
    `(email, created_at)` and yields bounded numpy chunks without loading ORM objects into RAM.
    """
    prior_orders_expr = (
        Window(
            expression=Count("id"),
            partition_by=[F("email")],
            order_by=[F("created_at").asc()],
            frame=ValueRange(start=None, end=0),
        )
        - Window(
            expression=Count("id"),
            partition_by=[F("email"), F("created_at")],
        )
    )
    queryset = (
        HistoricalOrder.objects.annotate(prior_orders=prior_orders_expr)
        .order_by("order_id")
        .values_list(
            "order_id",
            "sku",
            "extra_code",
            "channel",
            "created_at",
            "prior_orders",
            "returned",
        )
    )

    with transaction.atomic():
        with connection.cursor() as cursor:
            cursor.execute("SET LOCAL statement_timeout = 0")

        order_ids: list[str] = []
        x_buf: list[list[int]] = []
        y_buf: list[int] = []

        for (
            order_id,
            sku,
            extra_code,
            channel,
            created_at,
            prior_orders,
            returned,
        ) in queryset.iterator(chunk_size=batch_size):
            order_ids.append(order_id)
            x_buf.append(
                build_feature_vector(
                    sku=sku,
                    extra_code=extra_code,
                    channel=channel,
                    created_at=created_at,
                    prior_orders=int(prior_orders),
                )
            )
            y_buf.append(1 if returned else 0)

            if len(order_ids) >= batch_size:
                yield (
                    order_ids,
                    np.asarray(x_buf, dtype=np.float64),
                    np.asarray(y_buf, dtype=np.int64),
                )
                order_ids = []
                x_buf = []
                y_buf = []

        if order_ids:
            yield (
                order_ids,
                np.asarray(x_buf, dtype=np.float64),
                np.asarray(y_buf, dtype=np.int64),
            )


def _positive_class_column(pipeline: Pipeline) -> int:
    pos_indices = np.where(pipeline.classes_ == 1)[0]
    if len(pos_indices) != 1:  # pragma: no cover - guarded by class distribution check
        raise TrainingError("Trained pipeline is missing positive class 1.")
    return int(pos_indices[0])


def _fit_in_memory_pipeline(
    *,
    total_rows: int,
    stream_batch_size: int,
) -> tuple[Pipeline, dict[str, object]]:
    """Stream compact numpy arrays via server-side cursor and fit exact LogisticRegression Pipeline."""
    X = np.empty((total_rows, len(FEATURE_NAMES)), dtype=np.float64)
    y = np.empty(total_rows, dtype=np.int64)
    offset = 0
    for _, x_chunk, y_chunk in _iter_training_chunks(batch_size=stream_batch_size):
        end = offset + len(y_chunk)
        if end > total_rows:
            # Handle concurrent inserts during snapshot read gracefully by resizing
            extra = end - total_rows
            X = np.vstack([X, np.empty((extra, len(FEATURE_NAMES)), dtype=np.float64)])
            y = np.concatenate([y, np.empty(extra, dtype=np.int64)])
            total_rows = end
        X[offset:end] = x_chunk
        y[offset:end] = y_chunk
        offset = end

    X = X[:offset]
    y = y[:offset]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=0,
        stratify=y,
    )

    pipeline = Pipeline(
        [
            ("classifier", LogisticRegression(max_iter=1000, random_state=0)),
        ]
    )
    pipeline.fit(X_train, y_train)

    pos_col = _positive_class_column(pipeline)
    holdout_probs = pipeline.predict_proba(X_test)[:, pos_col]
    holdout_preds = pipeline.predict(X_test)

    holdout_auc = float(roc_auc_score(y_test, holdout_probs))
    holdout_accuracy = float(accuracy_score(y_test, holdout_preds))
    majority_class = 1 if int(np.sum(y_train == 1)) >= int(np.sum(y_train == 0)) else 0
    baseline_accuracy = float(np.mean(y_test == majority_class))

    metrics: dict[str, object] = {
        "rows": int(offset),
        "trainRows": int(len(X_train)),
        "holdoutAccuracy": holdout_accuracy,
        "baselineAccuracy": baseline_accuracy,
        "holdoutAuc": holdout_auc,
        "features": list(FEATURE_NAMES),
    }
    return pipeline, metrics


def _is_holdout_order_id(order_id: str) -> bool:
    return (zlib.crc32(order_id.encode("utf-8")) % 5) == 0


def _fit_streaming_pipeline(
    *,
    stream_batch_size: int,
) -> tuple[Pipeline, dict[str, object]]:
    """Out-of-core bounded-memory training via StandardScaler + SGDClassifier(loss='log_loss')."""
    scaler = StandardScaler()
    classifier = SGDClassifier(loss="log_loss", random_state=0)
    classes = np.array([0, 1], dtype=np.int64)

    total_rows = 0
    train_rows = 0
    train_pos = 0

    # Pass 1: fit StandardScaler incrementally on deterministic 80% train split
    for order_ids, x_chunk, y_chunk in _iter_training_chunks(batch_size=stream_batch_size):
        total_rows += len(order_ids)
        train_mask = np.array([not _is_holdout_order_id(oid) for oid in order_ids], dtype=bool)
        if np.any(train_mask):
            x_train = x_chunk[train_mask]
            y_train = y_chunk[train_mask]
            scaler.partial_fit(x_train)
            train_rows += int(len(y_train))
            train_pos += int(np.sum(y_train == 1))

    if train_rows < 2 or train_pos == 0 or train_pos == train_rows:
        raise TrainingError("Streaming train split lacks both classes.")

    # Pass 2: fit SGDClassifier incrementally on scaled train batches
    for order_ids, x_chunk, y_chunk in _iter_training_chunks(batch_size=stream_batch_size):
        train_mask = np.array([not _is_holdout_order_id(oid) for oid in order_ids], dtype=bool)
        if np.any(train_mask):
            x_train_scaled = scaler.transform(x_chunk[train_mask])
            classifier.partial_fit(x_train_scaled, y_chunk[train_mask], classes=classes)

    pipeline = Pipeline([("scaler", scaler), ("classifier", classifier)])
    pos_col = _positive_class_column(pipeline)
    majority_class = 1 if train_pos >= (train_rows - train_pos) else 0

    # Pass 3: evaluate holdout split incrementally (only compact 1D holdout scores kept)
    holdout_y_chunks: list[np.ndarray] = []
    holdout_prob_chunks: list[np.ndarray] = []
    holdout_correct = 0
    baseline_correct = 0
    holdout_total = 0

    for order_ids, x_chunk, y_chunk in _iter_training_chunks(batch_size=stream_batch_size):
        holdout_mask = np.array([_is_holdout_order_id(oid) for oid in order_ids], dtype=bool)
        if np.any(holdout_mask):
            x_test = x_chunk[holdout_mask]
            y_test = y_chunk[holdout_mask]
            probs = pipeline.predict_proba(x_test)[:, pos_col]
            preds = (probs >= 0.5).astype(np.int64)

            holdout_y_chunks.append(y_test.astype(np.uint8))
            holdout_prob_chunks.append(probs.astype(np.float32))
            holdout_correct += int(np.sum(preds == y_test))
            baseline_correct += int(np.sum(y_test == majority_class))
            holdout_total += int(len(y_test))

    if holdout_total < 2:
        raise TrainingError("Streaming holdout split has insufficient rows.")

    y_holdout_all = np.concatenate(holdout_y_chunks)
    prob_holdout_all = np.concatenate(holdout_prob_chunks)
    if len(np.unique(y_holdout_all)) < 2:
        raise TrainingError("Streaming holdout split lacks both classes for ROC AUC.")

    holdout_auc = float(roc_auc_score(y_holdout_all, prob_holdout_all))
    holdout_accuracy = float(holdout_correct / holdout_total)
    baseline_accuracy = float(baseline_correct / holdout_total)

    metrics: dict[str, object] = {
        "rows": int(total_rows),
        "trainRows": int(train_rows),
        "holdoutAccuracy": holdout_accuracy,
        "baselineAccuracy": baseline_accuracy,
        "holdoutAuc": holdout_auc,
        "features": list(FEATURE_NAMES),
    }
    return pipeline, metrics


def train_return_model(
    *,
    min_auc: float = DEFAULT_MIN_AUC,
    artifacts_dir: Path | str | None = None,
    stream_batch_size: int = DEFAULT_STREAM_BATCH_SIZE,
    max_in_memory_rows: int = DEFAULT_MAX_IN_MEMORY_ROWS,
) -> TrainingResult:
    """Train a versioned return-risk Pipeline, persist bundle atomically, and gate activation."""
    if isinstance(min_auc, bool) or not (0.0 <= float(min_auc) <= 1.0):
        raise TrainingError("min_auc must be a float between 0.0 and 1.0.")
    if isinstance(stream_batch_size, bool) or stream_batch_size < 1:
        raise TrainingError("stream_batch_size must be a positive integer.")
    if isinstance(max_in_memory_rows, bool) or max_in_memory_rows < 1:
        raise TrainingError("max_in_memory_rows must be a positive integer.")
    threshold = float(min_auc)

    class_counts = {
        bool(row["returned"]): int(row["count"])
        for row in HistoricalOrder.objects.values("returned").annotate(count=Count("id"))
    }
    total_rows = sum(class_counts.values())
    if total_rows < 5:
        raise TrainingError(
            f"Not enough HistoricalOrder rows to train (found {total_rows}, need at least 5)."
        )
    if class_counts.get(False, 0) < 2 or class_counts.get(True, 0) < 2:
        raise TrainingError(
            "HistoricalOrder labels must contain at least 2 examples of both returned=0 and returned=1."
        )

    if total_rows <= max_in_memory_rows:
        pipeline, metrics = _fit_in_memory_pipeline(
            total_rows=total_rows,
            stream_batch_size=stream_batch_size,
        )
    else:
        pipeline, metrics = _fit_streaming_pipeline(
            stream_batch_size=stream_batch_size,
        )

    holdout_auc = float(metrics["holdoutAuc"])
    version = generate_version_slug()
    resolved_dir = (
        Path(artifacts_dir)
        if artifacts_dir is not None
        else Path(settings.MODEL_ARTIFACTS_DIR)
    )
    artifact_path = _save_artifact_atomically(pipeline, version, resolved_dir)

    should_activate = holdout_auc >= threshold

    with transaction.atomic():
        # Serialize activation even when no active row exists yet (empty table / first-ever trainings).
        with connection.cursor() as cursor:
            cursor.execute(
                "SELECT pg_advisory_xact_lock(%s)",
                [MODEL_ACTIVATION_ADVISORY_LOCK_KEY],
            )

        previous_active = ModelVersion.objects.filter(is_active=True).first()
        previous_active_version = previous_active.version if previous_active else None

        if should_activate:
            if previous_active is not None:
                ModelVersion.objects.filter(is_active=True).update(is_active=False)
            model_version = ModelVersion.objects.create(
                version=version,
                metrics=metrics,
                artifact_path=str(artifact_path),
                is_active=True,
            )
        else:
            model_version = ModelVersion.objects.create(
                version=version,
                metrics=metrics,
                artifact_path=str(artifact_path),
                is_active=False,
            )

    return TrainingResult(
        model_version=model_version,
        activated=should_activate,
        min_auc=threshold,
        previous_active_version=previous_active_version,
    )
