"""Shared return-risk feature extraction used identically by training and serving."""

from __future__ import annotations

from bisect import bisect_left
from collections import defaultdict
from datetime import datetime, timezone as dt_timezone
from typing import Iterable, Mapping, Protocol

FEATURE_NAMES: tuple[str, ...] = (
    "is_stool",
    "has_extra",
    "channel_app",
    "channel_web",
    "hour",
    "prior_orders",
)

VALID_SKUS: frozenset[str] = frozenset({"lamp", "stool"})
VALID_CHANNELS: frozenset[str] = frozenset({"web", "app", "store"})


class _OrderTimestampLike(Protocol):
    order_id: str
    email: str
    created_at: datetime


def normalize_email(email: str) -> str:
    return email.strip().lower()


def normalize_sku(sku: str) -> str:
    return sku.strip().lower()


def normalize_extra_code(extra_code: str | None) -> str | None:
    if extra_code is None:
        return None
    normalized = extra_code.strip().lower()
    return normalized if normalized else None


def normalize_channel(channel: str) -> str:
    return channel.strip().lower()


def to_utc_datetime(value: datetime) -> datetime:
    if not isinstance(value, datetime) or value.tzinfo is None:
        raise ValueError("created_at must be a timezone-aware datetime.")
    return value.astimezone(dt_timezone.utc)


def compute_prior_orders_map(
    orders: Iterable[_OrderTimestampLike],
) -> dict[str, int]:
    """Compute strictly earlier prior order counts per order_id, tie-safe on identical timestamps.

    Two orders from the same normalized email with identical `created_at` do not count
    each other because `bisect_left` counts strictly earlier timestamps (`< current`).
    """
    records: list[tuple[str, str, datetime]] = []
    timestamps_by_email: dict[str, list[datetime]] = defaultdict(list)

    for order in orders:
        norm_email = normalize_email(order.email)
        utc_ts = to_utc_datetime(order.created_at)
        records.append((order.order_id, norm_email, utc_ts))
        timestamps_by_email[norm_email].append(utc_ts)

    for timestamps in timestamps_by_email.values():
        timestamps.sort()

    return {
        order_id: bisect_left(timestamps_by_email[norm_email], utc_ts)
        for order_id, norm_email, utc_ts in records
    }


def count_prior_orders_for_email(email: str, created_at: datetime) -> int:
    """Count HistoricalOrder rows with the same normalized email and strictly earlier created_at."""
    from shop.models import HistoricalOrder

    norm_email = normalize_email(email)
    utc_ts = to_utc_datetime(created_at)
    return HistoricalOrder.objects.filter(
        email=norm_email,
        created_at__lt=utc_ts,
    ).count()


def build_feature_dict(
    *,
    sku: str,
    extra_code: str | None,
    channel: str,
    created_at: datetime,
    prior_orders: int,
) -> dict[str, int]:
    """Build the canonical feature dictionary matching FEATURE_NAMES."""
    norm_sku = normalize_sku(sku)
    if norm_sku not in VALID_SKUS:
        raise ValueError(f"Unsupported SKU for return-risk features: {sku!r}")

    norm_channel = normalize_channel(channel)
    if norm_channel not in VALID_CHANNELS:
        raise ValueError(f"Unsupported channel for return-risk features: {channel!r}")

    if isinstance(prior_orders, bool) or not isinstance(prior_orders, int) or prior_orders < 0:
        raise ValueError("prior_orders must be a non-negative integer.")

    norm_extra = normalize_extra_code(extra_code)
    utc_dt = to_utc_datetime(created_at)

    return {
        "is_stool": 1 if norm_sku == "stool" else 0,
        "has_extra": 1 if norm_extra is not None else 0,
        "channel_app": 1 if norm_channel == "app" else 0,
        "channel_web": 1 if norm_channel == "web" else 0,
        "hour": utc_dt.hour,
        "prior_orders": prior_orders,
    }


def feature_dict_to_vector(features: Mapping[str, int]) -> list[int]:
    """Convert a feature mapping to a numeric list in exact FEATURE_NAMES order."""
    return [int(features[name]) for name in FEATURE_NAMES]


def build_feature_vector(
    *,
    sku: str,
    extra_code: str | None,
    channel: str,
    created_at: datetime,
    prior_orders: int,
) -> list[int]:
    """Build the ordered 6-element numeric feature vector for training or serving."""
    return feature_dict_to_vector(
        build_feature_dict(
            sku=sku,
            extra_code=extra_code,
            channel=channel,
            created_at=created_at,
            prior_orders=prior_orders,
        )
    )
