"""Data layer models for catalog, checkout, history, and ML metadata."""

import uuid

from django.db import models
from django.db.models import Q


class CatalogueItem(models.Model):
    sku = models.CharField(max_length=64, primary_key=True)
    name = models.CharField(max_length=255)
    unit_price_cents = models.IntegerField()
    stock = models.IntegerField()

    class Meta:
        ordering = ["sku"]
        constraints = [
            models.CheckConstraint(
                condition=Q(unit_price_cents__gte=0),
                name="catalogue_item_unit_price_gte_0",
            ),
            models.CheckConstraint(
                condition=Q(stock__gte=0),
                name="catalogue_item_stock_gte_0",
            ),
        ]

    def __str__(self) -> str:
        return f"{self.sku} ({self.name})"


class Cart(models.Model):
    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    updated_at = models.DateTimeField(auto_now=True)

    def __str__(self) -> str:
        return f"Cart({self.id})"


class CartLine(models.Model):
    cart = models.ForeignKey(Cart, on_delete=models.CASCADE, related_name="lines")
    sku = models.CharField(max_length=64)
    qty = models.IntegerField()

    class Meta:
        ordering = ["sku"]
        constraints = [
            models.CheckConstraint(
                condition=Q(qty__gte=1),
                name="cart_line_qty_gte_1",
            ),
            models.UniqueConstraint(
                fields=["cart", "sku"],
                name="cart_line_unique_cart_sku",
            ),
        ]

    def __str__(self) -> str:
        return f"CartLine({self.cart_id}, {self.sku} x{self.qty})"


class PaymentAttempt(models.Model):
    class Status(models.TextChoices):
        PENDING = "pending", "Pending"
        COMPLETED = "completed", "Completed"
        EXPIRED = "expired", "Expired"

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    cart = models.ForeignKey(
        Cart,
        on_delete=models.PROTECT,
        related_name="payment_attempts",
    )
    status = models.CharField(
        max_length=16,
        choices=Status.choices,
        default=Status.PENDING,
    )
    amount_cents = models.IntegerField()
    snapshot = models.JSONField()
    hold_expires_at = models.DateTimeField()
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        constraints = [
            models.UniqueConstraint(
                fields=["cart"],
                condition=Q(status="pending"),
                name="payment_attempt_one_pending_per_cart",
            ),
            models.CheckConstraint(
                condition=Q(status__in=["pending", "completed", "expired"]),
                name="payment_attempt_valid_status",
            ),
            models.CheckConstraint(
                condition=Q(amount_cents__gte=0),
                name="payment_attempt_amount_gte_0",
            ),
        ]
        indexes = [
            models.Index(
                fields=["hold_expires_at"],
                condition=Q(status="pending"),
                name="pa_pending_expires_idx",
            ),
        ]

    def __str__(self) -> str:
        return f"PaymentAttempt({self.id}, {self.status})"


class Order(models.Model):
    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    attempt = models.OneToOneField(
        PaymentAttempt,
        on_delete=models.PROTECT,
        related_name="order",
    )
    amount_cents = models.IntegerField()
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        constraints = [
            models.CheckConstraint(
                condition=Q(amount_cents__gte=0),
                name="order_amount_gte_0",
            ),
        ]

    def __str__(self) -> str:
        return f"Order({self.id})"


class OrderLine(models.Model):
    order = models.ForeignKey(Order, on_delete=models.CASCADE, related_name="lines")
    sku = models.CharField(max_length=64)
    name = models.CharField(max_length=255)
    unit_price_cents = models.IntegerField()
    qty = models.IntegerField()

    class Meta:
        ordering = ["sku"]
        constraints = [
            models.CheckConstraint(
                condition=Q(unit_price_cents__gte=0),
                name="order_line_unit_price_gte_0",
            ),
            models.CheckConstraint(
                condition=Q(qty__gte=1),
                name="order_line_qty_gte_1",
            ),
            models.UniqueConstraint(
                fields=["order", "sku"],
                name="order_line_unique_order_sku",
            ),
        ]

    def __str__(self) -> str:
        return f"OrderLine({self.order_id}, {self.sku} x{self.qty})"
