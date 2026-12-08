"""Prediction serving and active model lookup services."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone as dt_timezone

from shop.ml.features import (
    VALID_CHANNELS,
    VALID_SKUS,
    build_feature_dict,
    count_prior_orders_for_email,
    feature_dict_to_vector,
    normalize_channel,
    normalize_email,
    normalize_extra_code,
    normalize_sku,
)
from shop.ml.loader import load_model_for_version, predict_return_probability
from shop.models import ModelVersion, PredictionLog
from shop.services.errors import (
    InvalidRequestError,
    ModelNotTrainedError,
    NoActiveModelError,
    UnknownItemError,
)


@dataclass(frozen=True)
class ReturnRiskPrediction:
    probability: float
    model_version: str
    features: dict[str, int]


def _validate_email(email: object) -> str:
    if not isinstance(email, str):
        raise InvalidRequestError("'email' must be a valid email string.")
    normalized = normalize_email(email)
    if (
        not normalized
        or len(normalized) > 254
        or any(ch.isspace() for ch in normalized)
        or normalized.count("@") != 1
    ):
        raise InvalidRequestError("'email' must be a valid email address.")
    local, domain = normalized.split("@", 1)
    if not local or not domain:
        raise InvalidRequestError("'email' must be a valid email address.")
    return normalized


def _validate_sku(sku: object) -> str:
    if not isinstance(sku, str):
        raise UnknownItemError("Unknown item SKU.")
    normalized = normalize_sku(sku)
    if normalized not in VALID_SKUS:
        raise UnknownItemError(f"Unknown item SKU: {normalized!r}.")
    return normalized


def _validate_extra_code(extra_code: object, *, sku: str) -> str | None:
    if extra_code is None:
        return None
    if not isinstance(extra_code, str):
        raise InvalidRequestError("'extraCode' must be a string or null.")
    normalized = normalize_extra_code(extra_code)
    if normalized is not None and not (sku == "stool" and normalized == "cushion"):
        raise InvalidRequestError("'extraCode' is only valid as 'cushion' for 'stool'.")
    return normalized


def _validate_channel(channel: object) -> str:
    if not isinstance(channel, str):
        raise InvalidRequestError("'channel' must be a string.")
    normalized = normalize_channel(channel)
    if normalized not in VALID_CHANNELS:
        raise InvalidRequestError("'channel' must be one of: web, app, store.")
    return normalized


def _validate_created_at(created_at: object) -> datetime:
    if isinstance(created_at, datetime):
        if created_at.tzinfo is None:
            raise InvalidRequestError("'createdAt' must include a timezone offset.")
        return created_at.astimezone(dt_timezone.utc)
    if not isinstance(created_at, str) or not created_at.strip():
        raise InvalidRequestError("'createdAt' must be a timezone-aware ISO 8601 string.")
    try:
        parsed = datetime.fromisoformat(created_at.strip())
    except ValueError as exc:
        raise InvalidRequestError("Invalid ISO 8601 datetime for 'createdAt'.") from exc
    if parsed.tzinfo is None:
        raise InvalidRequestError("'createdAt' must include a timezone offset.")
    return parsed.astimezone(dt_timezone.utc)


def get_active_model() -> ModelVersion:
    """Return the currently active ModelVersion or raise NoActiveModelError (404)."""
    active = ModelVersion.objects.filter(is_active=True).first()
    if active is None:
        raise NoActiveModelError("No active return-risk model version.")
    return active


def predict_return_risk(
    *,
    email: object,
    sku: object,
    extra_code: object,
    channel: object,
    created_at: object,
) -> ReturnRiskPrediction:
    """Validate order inputs, score with the active model (zero-restart reload), and log prediction."""
    norm_email = _validate_email(email)
    norm_sku = _validate_sku(sku)
    norm_extra = _validate_extra_code(extra_code, sku=norm_sku)
    norm_channel = _validate_channel(channel)
    created_at_utc = _validate_created_at(created_at)

    active = ModelVersion.objects.filter(is_active=True).first()
    if active is None:
        raise ModelNotTrainedError("No active return-risk model is trained.")

    model = load_model_for_version(active)
    prior_orders = count_prior_orders_for_email(norm_email, created_at_utc)
    feature_dict = build_feature_dict(
        sku=norm_sku,
        extra_code=norm_extra,
        channel=norm_channel,
        created_at=created_at_utc,
        prior_orders=prior_orders,
    )
    feature_vector = feature_dict_to_vector(feature_dict)

    raw_prob = predict_return_probability(model, feature_vector)
    probability = round(raw_prob, 3)

    PredictionLog.objects.create(
        model_version=active,
        features=feature_dict,
        probability=probability,
    )

    return ReturnRiskPrediction(
        probability=probability,
        model_version=active.version,
        features=feature_dict,
    )
