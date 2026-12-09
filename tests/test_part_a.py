"""PostgreSQL integration & concurrency tests for Part A (Freeze-the-Cart Checkout)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone as dt_timezone
import json
import threading
import uuid

from django.db import IntegrityError, connections, transaction
from django.test import Client
import pytest

from shop.models import CatalogueItem, Order, OrderLine, PaymentAttempt
from shop.services.carts import create_cart, get_catalogue_item, upsert_cart_line
from shop.services.errors import (
    CartAlreadyCompletedError,
    EmptyCartError,
    HoldExpiredError,
    InsufficientStockError,
    InvalidCartError,
    NotFoundError,
)
from shop.services.payments import begin_payment, complete_payment, expire_holds

T0 = datetime(2026, 6, 1, 12, 0, 0, tzinfo=dt_timezone.utc)


@pytest.mark.django_db
def test_complete_uses_snapshot_not_live_cart():
    """Worked sequence steps 1-3: order reflects frozen snapshot even after live mutations."""
    cart = create_cart()
    upsert_cart_line(cart.id, "lamp", 2)
    upsert_cart_line(cart.id, "bulb", 1)

    attempt = begin_payment(cart.id, now=T0)
    assert attempt.status == PaymentAttempt.Status.PENDING
    assert attempt.amount_cents == 2 * 8000 + 1 * 1200
    assert attempt.hold_expires_at == T0 + timedelta(minutes=15)
    assert attempt.snapshot == [
        {"sku": "bulb", "name": "Spare bulb", "unitPriceCents": 1200, "qty": 1},
        {"sku": "lamp", "name": "Maple lamp", "unitPriceCents": 8000, "qty": 2},
    ]
    assert get_catalogue_item("lamp").stock == 3
    assert get_catalogue_item("bulb").stock == 4

    # Mutate live cart AND catalogue pricing after the hold is created
    upsert_cart_line(cart.id, "lamp", 5)
    upsert_cart_line(cart.id, "bulb", 0)
    upsert_cart_line(cart.id, "unknown-sku", 3)
    CatalogueItem.objects.filter(sku="lamp").update(unit_price_cents=9999)

    order = complete_payment(attempt.id)

    attempt.refresh_from_db()
    assert attempt.status == PaymentAttempt.Status.COMPLETED
    assert order.attempt_id == attempt.id
    assert order.amount_cents == 17200
    assert [
        (line.sku, line.name, line.unit_price_cents, line.qty)
        for line in order.lines.order_by("sku")
    ] == [
        ("bulb", "Spare bulb", 1200, 1),
        ("lamp", "Maple lamp", 8000, 2),
    ]
    # Stock remains decremented from the hold
    assert get_catalogue_item("lamp").stock == 3
    assert get_catalogue_item("bulb").stock == 4


@pytest.mark.django_db
def test_complete_payment_replay_returns_same_order():
    """Worked sequence step 4: replaying complete_payment is idempotent with a single Order row."""
    cart = create_cart()
    upsert_cart_line(cart.id, "lamp", 1)
    attempt = begin_payment(cart.id, now=T0)

    first_order = complete_payment(attempt.id)
    second_order = complete_payment(attempt.id)

    assert second_order.id == first_order.id
    assert Order.objects.filter(attempt=attempt).count() == 1
    assert OrderLine.objects.filter(order=first_order).count() == 1


@pytest.mark.django_db
def test_expire_holds_restores_stock_and_rejects_late_completion():
    """Worked sequence step 5: fixed-now expiry restocks items and blocks subsequent completion."""
    # Also create a completed order to verify expire_holds never touches completed attempts
    completed_cart = create_cart()
    upsert_cart_line(completed_cart.id, "bulb", 1)
    completed_attempt = begin_payment(completed_cart.id, now=T0)
    complete_payment(completed_attempt.id)
    assert get_catalogue_item("bulb").stock == 4

    cart = create_cart()
    upsert_cart_line(cart.id, "lamp", 2)
    upsert_cart_line(cart.id, "bulb", 1)
    pending_attempt = begin_payment(cart.id, now=T0)
    assert get_catalogue_item("lamp").stock == 3
    assert get_catalogue_item("bulb").stock == 3

    # Just before the 15-minute boundary -> nothing expires
    assert expire_holds(T0 + timedelta(minutes=14, seconds=59)) == 0
    assert get_catalogue_item("lamp").stock == 3
    assert get_catalogue_item("bulb").stock == 3

    # At the exact expiry timestamp -> pending attempt expires and stock restores
    assert expire_holds(T0 + timedelta(minutes=15)) == 1
    assert get_catalogue_item("lamp").stock == 5
    assert get_catalogue_item("bulb").stock == 4

    pending_attempt.refresh_from_db()
    completed_attempt.refresh_from_db()
    assert pending_attempt.status == PaymentAttempt.Status.EXPIRED
    assert completed_attempt.status == PaymentAttempt.Status.COMPLETED

    # Re-running expiry does not double-restock
    assert expire_holds(T0 + timedelta(minutes=30)) == 0
    assert get_catalogue_item("lamp").stock == 5
    assert get_catalogue_item("bulb").stock == 4

    with pytest.raises(HoldExpiredError) as exc_info:
        complete_payment(pending_attempt.id)
    assert exc_info.value.code == "hold_expired"
    assert exc_info.value.status_code == 409


@pytest.mark.django_db(transaction=True, serialized_rollback=True)
def test_concurrent_complete_payment_creates_single_order():
    """Two threads with separate DB connections completing the same attempt produce one Order."""
    cart = create_cart()
    upsert_cart_line(cart.id, "lamp", 2)
    upsert_cart_line(cart.id, "bulb", 1)
    attempt = begin_payment(cart.id, now=T0)

    barrier = threading.Barrier(2)
    results: list[uuid.UUID] = []
    errors: list[BaseException] = []
    lock = threading.Lock()

    def worker() -> None:
        try:
            # Ensure this thread opens its own independent PostgreSQL connection
            connections.close_all()
            barrier.wait(timeout=10)
            order = complete_payment(attempt.id)
            with lock:
                results.append(order.id)
        except BaseException as exc:  # pragma: no cover - surfaced by assertion below
            with lock:
                errors.append(exc)
        finally:
            connections.close_all()

    t1 = threading.Thread(target=worker)
    t2 = threading.Thread(target=worker)
    t1.start()
    t2.start()
    t1.join(timeout=15)
    t2.join(timeout=15)

    assert not t1.is_alive() and not t2.is_alive()
    assert errors == [], f"Unexpected thread errors: {errors!r}"
    assert len(results) == 2
    assert results[0] == results[1]
    assert Order.objects.filter(attempt=attempt).count() == 1
    assert OrderLine.objects.filter(order_id=results[0]).count() == 2


@pytest.mark.django_db(transaction=True, serialized_rollback=True)
def test_concurrent_begin_payment_takes_single_hold():
    """Two threads calling begin_payment simultaneously on one cart take only one stock hold."""
    cart = create_cart()
    upsert_cart_line(cart.id, "lamp", 2)

    barrier = threading.Barrier(2)
    attempt_ids: list[uuid.UUID] = []
    errors: list[BaseException] = []
    lock = threading.Lock()

    def worker() -> None:
        try:
            connections.close_all()
            barrier.wait(timeout=10)
            attempt = begin_payment(cart.id, now=T0)
            with lock:
                attempt_ids.append(attempt.id)
        except BaseException as exc:  # pragma: no cover - surfaced by assertion below
            with lock:
                errors.append(exc)
        finally:
            connections.close_all()

    t1 = threading.Thread(target=worker)
    t2 = threading.Thread(target=worker)
    t1.start()
    t2.start()
    t1.join(timeout=15)
    t2.join(timeout=15)

    assert not t1.is_alive() and not t2.is_alive()
    assert errors == [], f"Unexpected thread errors: {errors!r}"
    assert len(attempt_ids) == 2
    assert attempt_ids[0] == attempt_ids[1]
    assert PaymentAttempt.objects.filter(cart=cart, status=PaymentAttempt.Status.PENDING).count() == 1
    assert get_catalogue_item("lamp").stock == 3


@pytest.mark.django_db
def test_insufficient_stock_leaves_stock_and_attempts_unchanged():
    """Insufficient stock on any line rolls back cleanly without writing an attempt or changing stock."""
    # Verify seeded rows survived serialized_rollback after transactional tests above
    assert get_catalogue_item("lamp").stock == 5
    assert get_catalogue_item("bulb").stock == 5

    cart = create_cart()
    upsert_cart_line(cart.id, "bulb", 2)  # sufficient
    upsert_cart_line(cart.id, "lamp", 6)  # exceeds stock (5)

    with pytest.raises(InsufficientStockError) as exc_info:
        begin_payment(cart.id, now=T0)
    assert exc_info.value.code == "insufficient_stock"
    assert exc_info.value.status_code == 409

    assert PaymentAttempt.objects.count() == 0
    assert get_catalogue_item("bulb").stock == 5
    assert get_catalogue_item("lamp").stock == 5


@pytest.mark.django_db
def test_second_begin_payment_while_pending_returns_existing_attempt():
    """Calling begin_payment again while pending returns the same attempt with no second hold."""
    cart = create_cart()
    upsert_cart_line(cart.id, "lamp", 2)

    first = begin_payment(cart.id, now=T0)
    assert get_catalogue_item("lamp").stock == 3

    # Even if cart lines change before the retry, the existing pending hold is returned intact
    upsert_cart_line(cart.id, "lamp", 4)
    second = begin_payment(cart.id, now=T0 + timedelta(minutes=5))

    assert second.id == first.id
    assert second.snapshot == first.snapshot
    assert second.hold_expires_at == first.hold_expires_at
    assert PaymentAttempt.objects.filter(cart=cart).count() == 1
    assert get_catalogue_item("lamp").stock == 3


@pytest.mark.django_db
def test_part_a_http_api_contract_and_security():
    """End-to-end HTTP verification covering routes, slash variants, headers, and error codes."""
    client = Client(enforce_csrf_checks=True)

    # Catalogue lookup (no trailing slash & with trailing slash)
    resp = client.get("/api/catalog/lamp")
    assert resp.status_code == 200
    assert resp["X-Content-Type-Options"] == "nosniff"
    assert resp["X-Frame-Options"] == "DENY"
    assert resp.json() == {
        "sku": "lamp",
        "name": "Maple lamp",
        "unitPriceCents": 8000,
        "stock": 5,
    }
    assert client.get("/api/catalog/missing-sku").status_code == 404

    # Create cart & upsert lines
    cart_id = client.post("/api/carts/").json()["id"]
    empty_resp = client.post(
        "/api/payments/begin/",
        data=json.dumps({"cartId": cart_id}),
        content_type="application/json",
    )
    assert empty_resp.status_code == 400
    assert empty_resp.json() == {"error": "empty_cart"}

    # Boolean quantity trap & malformed payloads rejected with 400 invalid_cart
    for bad_payload in (
        json.dumps({"sku": "lamp", "qty": True}),
        json.dumps({"sku": "lamp", "qty": False}),
        json.dumps({"sku": "lamp", "qty": -1}),
        json.dumps({"sku": "lamp", "qty": "2"}),
        "{malformed",
    ):
        bad_resp = client.put(
            f"/api/carts/{cart_id}/lines/",
            data=bad_payload,
            content_type="application/json",
        )
        assert bad_resp.status_code == 400
        assert bad_resp.json() == {"error": "invalid_cart"}

    # Unknown SKU stored in cart is rejected at begin_payment as 400 invalid_cart
    client.put(
        f"/api/carts/{cart_id}/lines/",
        data=json.dumps({"sku": "nonexistent", "qty": 1}),
        content_type="application/json",
    )
    bad_sku_begin = client.post(
        "/api/payments/begin/",
        data=json.dumps({"cartId": cart_id}),
        content_type="application/json",
    )
    assert bad_sku_begin.status_code == 400
    assert bad_sku_begin.json() == {"error": "invalid_cart"}

    # Remove nonexistent SKU (qty: 0), add valid item, begin payment (ignoring client price)
    client.put(
        f"/api/carts/{cart_id}/lines",
        data=json.dumps({"sku": "nonexistent", "qty": 0}),
        content_type="application/json",
    )
    line_resp = client.put(
        f"/api/carts/{cart_id}/lines/",
        data=json.dumps({"sku": "lamp", "qty": 2}),
        content_type="application/json",
    )
    assert line_resp.status_code == 200
    assert line_resp.json() == {"id": cart_id, "lines": [{"sku": "lamp", "qty": 2}]}

    begin_resp = client.post(
        "/api/payments/begin",
        data=json.dumps({"cartId": cart_id, "amountCents": 1}),
        content_type="application/json",
    )
    assert begin_resp.status_code == 200
    attempt_data = begin_resp.json()
    assert attempt_data["amountCents"] == 16000
    assert attempt_data["status"] == "pending"

    # Complete explicitly ignores any body (including non-JSON garbage)
    complete_resp = client.post(
        f"/api/payments/{attempt_data['id']}/complete/",
        data=b"not-json-at-all",
        content_type="application/json",
    )
    assert complete_resp.status_code == 200
    order_data = complete_resp.json()
    assert order_data["attemptId"] == attempt_data["id"]
    assert order_data["amountCents"] == 16000

    # Expire endpoint returns expired count and rejects naive timestamps
    assert (
        client.post(
            "/api/payments/expire/",
            data=json.dumps({"now": "2099-01-01T00:00:00"}),
            content_type="application/json",
        ).status_code
        == 400
    )
    exp_resp = client.post(
        "/api/payments/expire/",
        data=json.dumps({"now": "2099-01-01T00:00:00+00:00"}),
        content_type="application/json",
    )
    assert exp_resp.status_code == 200
    assert exp_resp.json() == {"expired": 0}


@pytest.mark.django_db
def test_service_validation_errors():
    """Verify domain error types for empty cart, invalid cart SKU, and missing resources."""
    cart = create_cart()
    with pytest.raises(EmptyCartError):
        begin_payment(cart.id, now=T0)

    upsert_cart_line(cart.id, "ghost", 1)
    with pytest.raises(InvalidCartError):
        begin_payment(cart.id, now=T0)

    with pytest.raises(NotFoundError):
        begin_payment(uuid.uuid4(), now=T0)

    with pytest.raises(NotFoundError):
        complete_payment(uuid.uuid4())


@pytest.mark.django_db
def test_completed_cart_cannot_be_checked_out_again():
    """A checked-out cart cannot create another hold/order, while an expired hold can retry."""
    # 1. Expired attempt still allows creating a new pending attempt on the same cart
    retry_cart = create_cart()
    upsert_cart_line(retry_cart.id, "bulb", 1)
    expired_attempt = begin_payment(retry_cart.id, now=T0)
    assert expire_holds(T0 + timedelta(minutes=15)) == 1
    fresh_attempt = begin_payment(retry_cart.id, now=T0 + timedelta(minutes=16))
    assert fresh_attempt.id != expired_attempt.id
    assert fresh_attempt.status == PaymentAttempt.Status.PENDING
    order = complete_payment(fresh_attempt.id)
    assert get_catalogue_item("bulb").stock == 4

    # 2. Second begin_payment on the completed cart is rejected without holding stock
    with pytest.raises(CartAlreadyCompletedError) as exc_info:
        begin_payment(retry_cart.id, now=T0 + timedelta(minutes=20))
    assert exc_info.value.code == "cart_already_completed"
    assert exc_info.value.status_code == 409
    assert get_catalogue_item("bulb").stock == 4
    assert Order.objects.count() == 1

    # 3. HTTP endpoint also returns 409 cart_already_completed
    client = Client(enforce_csrf_checks=True)
    resp = client.post(
        "/api/payments/begin/",
        data=json.dumps({"cartId": str(retry_cart.id)}),
        content_type="application/json",
    )
    assert resp.status_code == 409
    assert resp.json() == {"error": "cart_already_completed"}
    assert Order.objects.count() == 1
    assert get_catalogue_item("bulb").stock == 4

    # 4. DB partial unique index enforces single completed attempt per cart
    with pytest.raises(IntegrityError):
        with transaction.atomic():
            PaymentAttempt.objects.create(
                cart=retry_cart,
                status=PaymentAttempt.Status.COMPLETED,
                amount_cents=1200,
                snapshot=fresh_attempt.snapshot,
                hold_expires_at=T0 + timedelta(minutes=30),
            )


@pytest.mark.django_db
def test_expire_holds_processes_in_bounded_batches():
    """expire_holds expires all eligible holds across multiple small transactions and restores stock."""
    CatalogueItem.objects.filter(sku="lamp").update(stock=10)
    attempts = []
    for _ in range(5):
        cart = create_cart()
        upsert_cart_line(cart.id, "lamp", 1)
        attempts.append(begin_payment(cart.id, now=T0))

    assert get_catalogue_item("lamp").stock == 5

    expired = expire_holds(T0 + timedelta(minutes=15), batch_size=2)
    assert expired == 5
    assert get_catalogue_item("lamp").stock == 10
    assert PaymentAttempt.objects.filter(status=PaymentAttempt.Status.EXPIRED).count() == 5
    assert expire_holds(T0 + timedelta(minutes=20), batch_size=2) == 0


@pytest.mark.django_db
def test_postgres_timeouts_pooling_and_500_logging_config(settings):
    """Verify Postgres lock/statement timeouts, CONN_MAX_AGE/health checks, and 500 logging."""
    import logging
    from django.db import connection

    assert settings.DATABASES["default"]["CONN_MAX_AGE"] == 60
    assert settings.DATABASES["default"]["CONN_HEALTH_CHECKS"] is True

    with connection.cursor() as cursor:
        cursor.execute("SHOW lock_timeout")
        lock_timeout = cursor.fetchone()[0]
        cursor.execute("SHOW statement_timeout")
        stmt_timeout = cursor.fetchone()[0]
    assert lock_timeout != "0"
    assert stmt_timeout != "0"

    # django.request logs ERROR to console handler without DEBUG-only filter
    req_logger_cfg = settings.LOGGING["loggers"]["django.request"]
    assert req_logger_cfg["level"] == "ERROR"
    assert "console" in req_logger_cfg["handlers"]
    console_cfg = settings.LOGGING["handlers"]["console"]
    assert "require_debug_true" not in console_cfg.get("filters", [])

    req_logger = logging.getLogger("django.request")
    assert req_logger.isEnabledFor(logging.ERROR)


@pytest.mark.django_db(transaction=True, serialized_rollback=True)
def test_lock_timeout_aborts_blocked_checkout_promptly():
    """A stuck transaction holding a Cart lock causes a competing begin_payment to fail fast."""
    from django.db import OperationalError, connection

    cart = create_cart()
    upsert_cart_line(cart.id, "lamp", 1)

    locked_event = threading.Event()
    release_event = threading.Event()

    def holder() -> None:
        try:
            connections.close_all()
            with transaction.atomic():
                from shop.models import Cart

                list(Cart.objects.select_for_update().filter(id=cart.id))
                locked_event.set()
                release_event.wait(timeout=5)
        finally:
            connections.close_all()

    t = threading.Thread(target=holder)
    t.start()
    try:
        assert locked_event.wait(timeout=5)
        with transaction.atomic():
            with connection.cursor() as cursor:
                cursor.execute("SET LOCAL lock_timeout = '100ms'")
            with pytest.raises(OperationalError):
                begin_payment(cart.id, now=T0)
    finally:
        release_event.set()
        t.join(timeout=10)
