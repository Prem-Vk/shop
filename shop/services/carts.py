"""Cart and catalogue domain services."""

from __future__ import annotations

import uuid

from django.db import transaction
from django.db.models import Prefetch, prefetch_related_objects

from shop.models import Cart, CartLine, CatalogueItem
from shop.services.errors import InvalidCartError, NotFoundError

MAX_SKU_LENGTH = 64
MAX_PG_INT = 2_147_483_647


def parse_uuid(raw_id: object, *, not_found_message: str = "Resource not found.") -> uuid.UUID:
    """Parse a UUID instance or string, raising NotFoundError on invalid values."""
    if isinstance(raw_id, uuid.UUID):
        return raw_id
    if isinstance(raw_id, str):
        try:
            return uuid.UUID(raw_id)
        except ValueError as exc:
            raise NotFoundError(not_found_message) from exc
    raise NotFoundError(not_found_message)


def _validate_sku(sku: object) -> str:
    if not isinstance(sku, str):
        raise InvalidCartError("SKU must be a non-empty string.")
    normalized = sku.strip()
    if not normalized or len(normalized) > MAX_SKU_LENGTH:
        raise InvalidCartError("SKU must be a non-empty string up to 64 characters.")
    return normalized


def _validate_qty(qty: object) -> int:
    # Reject booleans explicitly because isinstance(True, int) is True in Python.
    if isinstance(qty, bool) or not isinstance(qty, int):
        raise InvalidCartError("Quantity must be an integer.")
    if qty < 0 or qty > MAX_PG_INT:
        raise InvalidCartError("Quantity must be a non-negative 32-bit integer.")
    return qty


def create_cart() -> Cart:
    """Create and persist a new empty cart."""
    return Cart.objects.create()


def upsert_cart_line(cart_id: uuid.UUID | str, sku: object, qty: object) -> Cart:
    """Upsert or remove a cart line atomically and return the cart with prefetched lines.

    - Allows arbitrary valid string SKUs so `begin_payment` validates catalogue membership.
    - `qty == 0` deletes the line if present (idempotent).
    - `qty < 0`, non-int, or bool raises `InvalidCartError` (400 `invalid_cart`).
    - Missing or malformed `cart_id` raises `NotFoundError` (404 `not_found`).
    """
    normalized_sku = _validate_sku(sku)
    validated_qty = _validate_qty(qty)
    parsed_cart_id = parse_uuid(cart_id, not_found_message="Cart not found.")

    with transaction.atomic():
        cart = (
            Cart.objects.select_for_update()
            .filter(id=parsed_cart_id)
            .first()
        )
        if cart is None:
            raise NotFoundError("Cart not found.")

        if validated_qty == 0:
            CartLine.objects.filter(cart=cart, sku=normalized_sku).delete()
        else:
            CartLine.objects.update_or_create(
                cart=cart,
                sku=normalized_sku,
                defaults={"qty": validated_qty},
            )

        cart.save(update_fields=["updated_at"])
        prefetch_related_objects(
            [cart],
            Prefetch("lines", queryset=CartLine.objects.order_by("sku")),
        )
        return cart


def get_catalogue_item(sku: object) -> CatalogueItem:
    """Fetch a catalogue item by SKU or raise NotFoundError (404 `not_found`)."""
    if not isinstance(sku, str):
        raise NotFoundError("Catalogue item not found.")
    normalized = sku.strip()
    if not normalized or len(normalized) > MAX_SKU_LENGTH:
        raise NotFoundError("Catalogue item not found.")

    item = CatalogueItem.objects.filter(sku=normalized).first()
    if item is None:
        raise NotFoundError("Catalogue item not found.")
    return item
