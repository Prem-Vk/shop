"""Versioned return-risk model training pipeline with AUC activation gate."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from datetime import timezone as dt_timezone
import os
from pathlib import Path
import re
import tempfile
import uuid

from django.conf import settings
from django.db import connection, transaction
from django.utils import timezone
import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split

from shop.ml.features import (
    FEATURE_NAMES,
    build_feature_vector,
    compute_prior_orders_map,
)
from shop.models import HistoricalOrder, ModelVersion

DEFAULT_MIN_AUC = 0.60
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


def _save_model_atomically(model: LogisticRegression, version: str, artifacts_dir: Path) -> Path:
    """Write a joblib model artifact via temp file + fsync + os.replace in the same directory."""
    if not SAFE_VERSION_RE.fullmatch(version):
        raise ValueError(f"Unsafe version slug: {version!r}")

    base_dir = artifacts_dir.resolve()
    base_dir.mkdir(parents=True, exist_ok=True)
    target_path = validate_artifact_path(base_dir / f"return_risk_{version}.joblib", base_dir)

    fd, tmp_name = tempfile.mkstemp(
        dir=str(base_dir),
        prefix=f".return_risk_{version}_",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as tmp_fh:
            joblib.dump(model, tmp_fh)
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


def train_return_model(
    *,
    min_auc: float = DEFAULT_MIN_AUC,
    artifacts_dir: Path | str | None = None,
) -> TrainingResult:
    """Train a LogisticRegression return-risk model, persist artifact & ModelVersion, and gate activation."""
    if isinstance(min_auc, bool) or not (0.0 <= float(min_auc) <= 1.0):
        raise TrainingError("min_auc must be a float between 0.0 and 1.0.")
    threshold = float(min_auc)

    orders = list(HistoricalOrder.objects.order_by("order_id"))
    if len(orders) < 5:
        raise TrainingError(
            f"Not enough HistoricalOrder rows to train (found {len(orders)}, need at least 5)."
        )

    prior_orders_by_id = compute_prior_orders_map(orders)
    x_rows = [
        build_feature_vector(
            sku=order.sku,
            extra_code=order.extra_code,
            channel=order.channel,
            created_at=order.created_at,
            prior_orders=prior_orders_by_id[order.order_id],
        )
        for order in orders
    ]
    y_rows = [1 if order.returned else 0 for order in orders]

    class_counts = Counter(y_rows)
    if len(class_counts) < 2 or min(class_counts.values()) < 2:
        raise TrainingError(
            "HistoricalOrder labels must contain at least 2 examples of both returned=0 and returned=1."
        )

    X = np.asarray(x_rows, dtype=np.float64)
    y = np.asarray(y_rows, dtype=np.int64)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=0,
        stratify=y,
    )

    model = LogisticRegression(max_iter=1000, random_state=0)
    model.fit(X_train, y_train)

    pos_indices = np.where(model.classes_ == 1)[0]
    if len(pos_indices) != 1:  # pragma: no cover - guarded by class_counts check above
        raise TrainingError("Trained model is missing positive class 1.")
    pos_col = int(pos_indices[0])

    holdout_probs = model.predict_proba(X_test)[:, pos_col]
    holdout_preds = model.predict(X_test)

    holdout_auc = float(roc_auc_score(y_test, holdout_probs))
    holdout_accuracy = float(accuracy_score(y_test, holdout_preds))

    majority_class = 1 if int(np.sum(y_train == 1)) >= int(np.sum(y_train == 0)) else 0
    baseline_accuracy = float(np.mean(y_test == majority_class))

    metrics: dict[str, object] = {
        "rows": int(len(orders)),
        "trainRows": int(len(X_train)),
        "holdoutAccuracy": holdout_accuracy,
        "baselineAccuracy": baseline_accuracy,
        "holdoutAuc": holdout_auc,
        "features": list(FEATURE_NAMES),
    }

    version = generate_version_slug()
    resolved_dir = Path(artifacts_dir) if artifacts_dir is not None else Path(settings.MODEL_ARTIFACTS_DIR)
    artifact_path = _save_model_atomically(model, version, resolved_dir)

    should_activate = holdout_auc >= threshold

    with transaction.atomic():
        # Serialize activation even when no active row exists yet (empty table / first-ever trainings).
        with connection.cursor() as cursor:
            cursor.execute(
                "SELECT pg_advisory_xact_lock(%s)",
                [MODEL_ACTIVATION_ADVISORY_LOCK_KEY],
            )

        previous_active = (
            ModelVersion.objects.filter(is_active=True)
            .first()
        )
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
