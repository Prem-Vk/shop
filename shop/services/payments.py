"""Transactional payment hold, snapshot completion, and expiry services."""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timedelta, timezone as dt_timezone
import uuid

from django.db import transaction
from django.db.models import Prefetch, prefetch_related_objects
from django.utils import timezone

from shop.models import Cart, CartLine, CatalogueItem, Order, OrderLine, PaymentAttempt
from shop.services.carts import parse_uuid
from shop.services.errors import (
    CartAlreadyCompletedError,
    EmptyCartError,
    HoldExpiredError,
    InsufficientStockError,
    InvalidCartError,
    InvalidRequestError,
    NotFoundError,
)

HOLD_DURATION = timedelta(minutes=15)
DEFAULT_EXPIRE_BATCH_SIZE = 100


def _normalize_utc_datetime(value: datetime, *, field_name: str = "now") -> datetime:
    if not isinstance(value, datetime) or value.tzinfo is None:
        raise InvalidRequestError(f"'{field_name}' must be a timezone-aware datetime.")
    return value.astimezone(dt_timezone.utc)


def begin_payment(
    cart_id: uuid.UUID | str,
    now: datetime | None = None,
) -> PaymentAttempt:
    """Reserve stock for a cart and create a frozen 15-minute payment hold.

    Lock order: Cart -> PaymentAttempt -> CatalogueItem (ordered by sku).
    """
    effective_now = (
        timezone.now()
        if now is None
        else _normalize_utc_datetime(now, field_name="now")
    )
    parsed_cart_id = parse_uuid(cart_id, not_found_message="Cart not found.")

    with transaction.atomic():
        cart = (
            Cart.objects.select_for_update()
            .filter(id=parsed_cart_id)
            .first()
        )
        if cart is None:
            raise NotFoundError("Cart not found.")

        active_attempts = list(
            PaymentAttempt.objects.select_for_update()
            .filter(
                cart=cart,
                status__in=[
                    PaymentAttempt.Status.PENDING,
                    PaymentAttempt.Status.COMPLETED,
                ],
            )
            .order_by("id")
        )
        for attempt in active_attempts:
            if attempt.status == PaymentAttempt.Status.COMPLETED:
                raise CartAlreadyCompletedError("Cart has already been checked out.")
        if active_attempts:
            return active_attempts[0]
        cart_lines = list(CartLine.objects.filter(cart=cart).order_by("sku"))
        if not cart_lines:
            raise EmptyCartError("Cart is empty.")

        if any(line.qty < 1 for line in cart_lines):
            raise InvalidCartError("Cart contains a line with quantity < 1.")

        skus = [line.sku for line in cart_lines]
        locked_items = list(
            CatalogueItem.objects.select_for_update()
            .filter(sku__in=skus)
            .order_by("sku")
        )
        items_by_sku = {item.sku: item for item in locked_items}
        if len(items_by_sku) != len(skus):
            raise InvalidCartError("Cart contains an unknown SKU.")

        for line in cart_lines:
            if items_by_sku[line.sku].stock < line.qty:
                raise InsufficientStockError(
                    f"Insufficient stock for SKU '{line.sku}'."
                )

        snapshot: list[dict[str, object]] = []
        amount_cents = 0
        for line in cart_lines:
            item = items_by_sku[line.sku]
            item.stock -= line.qty
            snapshot.append(
                {
                    "sku": item.sku,
                    "name": item.name,
                    "unitPriceCents": item.unit_price_cents,
                    "qty": line.qty,
                }
            )
            amount_cents += item.unit_price_cents * line.qty

        CatalogueItem.objects.bulk_update(locked_items, ["stock"])

        return PaymentAttempt.objects.create(
            cart=cart,
            status=PaymentAttempt.Status.PENDING,
            amount_cents=amount_cents,
            snapshot=snapshot,
            hold_expires_at=effective_now + HOLD_DURATION,
        )


def complete_payment(attempt_id: uuid.UUID | str) -> Order:
    """Finalize a pending payment attempt into an Order strictly from its frozen snapshot.

    Idempotent on already-completed attempts; raises HoldExpiredError on expired attempts.
    Lock order: PaymentAttempt -> Order insert (never reads CartLine).
    """
    parsed_attempt_id = parse_uuid(
        attempt_id, not_found_message="Payment attempt not found."
    )

    with transaction.atomic():
        attempt = (
            PaymentAttempt.objects.select_for_update()
            .filter(id=parsed_attempt_id)
            .first()
        )
        if attempt is None:
            raise NotFoundError("Payment attempt not found.")

        if attempt.status == PaymentAttempt.Status.EXPIRED:
            raise HoldExpiredError("Payment hold has expired.")

        if attempt.status == PaymentAttempt.Status.COMPLETED:
            return (
                Order.objects.prefetch_related(
                    Prefetch("lines", queryset=OrderLine.objects.order_by("sku"))
                )
                .get(attempt=attempt)
            )

        order = Order.objects.create(
            attempt=attempt,
            amount_cents=attempt.amount_cents,
        )
        OrderLine.objects.bulk_create(
            [
                OrderLine(
                    order=order,
                    sku=line["sku"],
                    name=line["name"],
                    unit_price_cents=line["unitPriceCents"],
                    qty=line["qty"],
                )
                for line in attempt.snapshot
            ]
        )

        attempt.status = PaymentAttempt.Status.COMPLETED
        attempt.save(update_fields=["status"])

        prefetch_related_objects(
            [order],
            Prefetch("lines", queryset=OrderLine.objects.order_by("sku")),
        )
        return order


def expire_holds(
    now: datetime,
    *,
    batch_size: int = DEFAULT_EXPIRE_BATCH_SIZE,
) -> int:
    """Expire pending payment holds with hold_expires_at <= now in bounded batches.

    Each batch runs in its own short transaction so large expiry backlogs do not hold
    unbounded locks or hit statement_timeout.
    Lock order per batch: PaymentAttempt (ordered by id) -> CatalogueItem (ordered by sku).
    """
    effective_now = _normalize_utc_datetime(now, field_name="now")
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise InvalidRequestError("'batch_size' must be a positive integer.")

    total_expired = 0
    while True:
        with transaction.atomic():
            attempts = list(
                PaymentAttempt.objects.select_for_update(skip_locked=False)
                .filter(
                    status=PaymentAttempt.Status.PENDING,
                    hold_expires_at__lte=effective_now,
                )
                .order_by("id")[:batch_size]
            )
            if not attempts:
                break

            restock_by_sku: dict[str, int] = defaultdict(int)
            for attempt in attempts:
                for line in attempt.snapshot:
                    restock_by_sku[line["sku"]] += int(line["qty"])

            if restock_by_sku:
                locked_items = list(
                    CatalogueItem.objects.select_for_update()
                    .filter(sku__in=sorted(restock_by_sku))
                    .order_by("sku")
                )
                for item in locked_items:
                    item.stock += restock_by_sku[item.sku]
                CatalogueItem.objects.bulk_update(locked_items, ["stock"])

            PaymentAttempt.objects.filter(
                id__in=[attempt.id for attempt in attempts]
            ).update(status=PaymentAttempt.Status.EXPIRED)
            batch_count = len(attempts)
            total_expired += batch_count

        if batch_count < batch_size:
            break

    return total_expired
