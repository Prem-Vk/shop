"""Thin HTTP JSON views delegating all domain invariants to shop.services."""

from __future__ import annotations

from datetime import datetime, timezone as dt_timezone
from functools import wraps
import json
from typing import Callable

from django.core.exceptions import RequestDataTooBig
from django.http import FileResponse, HttpRequest, HttpResponseBase, JsonResponse
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_GET, require_POST, require_http_methods

from shop.services.carts import create_cart, get_catalogue_item, upsert_cart_line
from shop.services.errors import DomainError, InvalidCartError, InvalidRequestError
from shop.services.history_import import open_rejects_csv
from shop.services.payments import begin_payment, complete_payment, expire_holds
from shop.services.predictions import get_active_model, predict_return_risk

MAX_JSON_BODY_BYTES = 64 * 1024


def _handle_domain_errors(
    view_fn: Callable[..., HttpResponseBase],
) -> Callable[..., HttpResponseBase]:
    @wraps(view_fn)
    def wrapper(request: HttpRequest, *args, **kwargs) -> HttpResponseBase:
        try:
            return view_fn(request, *args, **kwargs)
        except DomainError as exc:
            return JsonResponse(exc.to_payload(), status=exc.status_code)

    return wrapper


def _parse_json_object(
    request: HttpRequest,
    *,
    error_cls: type[DomainError] = InvalidRequestError,
) -> dict[str, object]:
    try:
        raw_body = request.body
    except RequestDataTooBig as exc:
        raise error_cls("Request body too large.") from exc

    if len(raw_body) > MAX_JSON_BODY_BYTES:
        raise error_cls("Request body too large.")

    try:
        decoded = raw_body.decode("utf-8")
        payload = json.loads(decoded)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise error_cls("Malformed JSON payload.") from exc

    if not isinstance(payload, dict):
        raise error_cls("JSON payload must be an object.")
    return payload


def _parse_iso_datetime(value: object, *, field_name: str = "now") -> datetime:
    if not isinstance(value, str) or not value.strip():
        raise InvalidRequestError(f"'{field_name}' must be an ISO 8601 datetime string.")
    try:
        parsed = datetime.fromisoformat(value.strip())
    except ValueError as exc:
        raise InvalidRequestError(f"Invalid ISO 8601 datetime for '{field_name}'.") from exc
    if parsed.tzinfo is None:
        raise InvalidRequestError(f"'{field_name}' must include a timezone offset.")
    return parsed.astimezone(dt_timezone.utc)


@csrf_exempt
@require_POST
@_handle_domain_errors
def create_cart_view(request: HttpRequest) -> JsonResponse:
    cart = create_cart()
    return JsonResponse({"id": str(cart.id)}, status=201)


@csrf_exempt
@require_http_methods(["PUT"])
@_handle_domain_errors
def upsert_cart_line_view(request: HttpRequest, cart_id: str) -> JsonResponse:
    payload = _parse_json_object(request, error_cls=InvalidCartError)
    if "sku" not in payload or "qty" not in payload:
        raise InvalidCartError("Request must include 'sku' and 'qty'.")

    cart = upsert_cart_line(cart_id, payload["sku"], payload["qty"])
    return JsonResponse(
        {
            "id": str(cart.id),
            "lines": [{"sku": line.sku, "qty": line.qty} for line in cart.lines.all()],
        },
        status=200,
    )


@csrf_exempt
@require_GET
@_handle_domain_errors
def get_catalogue_item_view(request: HttpRequest, sku: str) -> JsonResponse:
    item = get_catalogue_item(sku)
    return JsonResponse(
        {
            "sku": item.sku,
            "name": item.name,
            "unitPriceCents": item.unit_price_cents,
            "stock": item.stock,
        },
        status=200,
    )


@csrf_exempt
@require_POST
@_handle_domain_errors
def begin_payment_view(request: HttpRequest) -> JsonResponse:
    payload = _parse_json_object(request, error_cls=InvalidCartError)
    cart_id = payload.get("cartId")
    if not isinstance(cart_id, str) or not cart_id.strip():
        raise InvalidCartError("Request must include a valid string 'cartId'.")

    attempt = begin_payment(cart_id.strip())
    return JsonResponse(
        {
            "id": str(attempt.id),
            "status": attempt.status,
            "amountCents": attempt.amount_cents,
            "holdExpiresAt": attempt.hold_expires_at.astimezone(dt_timezone.utc).isoformat(),
            "lines": attempt.snapshot,
        },
        status=200,
    )


@csrf_exempt
@require_POST
@_handle_domain_errors
def complete_payment_view(request: HttpRequest, attempt_id: str) -> JsonResponse:
    # Explicitly ignore any request body per specification.
    order = complete_payment(attempt_id)
    return JsonResponse(
        {
            "id": str(order.id),
            "attemptId": str(order.attempt_id),
            "amountCents": order.amount_cents,
            "lines": [
                {
                    "sku": line.sku,
                    "name": line.name,
                    "unitPriceCents": line.unit_price_cents,
                    "qty": line.qty,
                }
                for line in order.lines.all()
            ],
        },
        status=200,
    )


@csrf_exempt
@require_POST
@_handle_domain_errors
def expire_holds_view(request: HttpRequest) -> JsonResponse:
    payload = _parse_json_object(request, error_cls=InvalidRequestError)
    now_utc = _parse_iso_datetime(payload.get("now"), field_name="now")
    expired_count = expire_holds(now_utc)
    return JsonResponse({"expired": expired_count}, status=200)


@csrf_exempt
@require_GET
@_handle_domain_errors
def active_model_view(request: HttpRequest) -> JsonResponse:
    model_version = get_active_model()
    return JsonResponse(
        {
            "version": model_version.version,
            "createdAt": model_version.created_at.astimezone(dt_timezone.utc).isoformat(),
            "metrics": model_version.metrics,
        },
        status=200,
    )


@csrf_exempt
@require_POST
@_handle_domain_errors
def predict_return_risk_view(request: HttpRequest) -> JsonResponse:
    payload = _parse_json_object(request, error_cls=InvalidRequestError)
    result = predict_return_risk(
        email=payload.get("email"),
        sku=payload.get("sku"),
        extra_code=payload.get("extraCode"),
        channel=payload.get("channel"),
        created_at=payload.get("createdAt"),
    )
    return JsonResponse(
        {
            "probability": result.probability,
            "modelVersion": result.model_version,
        },
        status=200,
    )


@csrf_exempt
@require_GET
@_handle_domain_errors
def download_rejects_csv_view(request: HttpRequest) -> HttpResponseBase:
    fh = open_rejects_csv()
    return FileResponse(
        fh,
        as_attachment=True,
        filename="rejects.csv",
        content_type="text/csv; charset=utf-8",
    )
