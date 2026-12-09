"""Typed domain exceptions with deterministic API error codes and HTTP statuses."""

from __future__ import annotations


class DomainError(Exception):
    """Base domain exception mapped directly to a JSON error response."""

    code: str = "domain_error"
    status_code: int = 400

    def __init__(
        self,
        message: str | None = None,
        *,
        code: str | None = None,
        status_code: int | None = None,
    ) -> None:
        if code is not None:
            self.code = code
        if status_code is not None:
            self.status_code = status_code
        super().__init__(message or self.code)

    def to_payload(self) -> dict[str, str]:
        return {"error": self.code}


class InvalidRequestError(DomainError):
    code = "invalid_request"
    status_code = 400


class EmptyCartError(DomainError):
    code = "empty_cart"
    status_code = 400


class InvalidCartError(DomainError):
    code = "invalid_cart"
    status_code = 400


class UnknownItemError(DomainError):
    code = "unknown_item"
    status_code = 400


class NotFoundError(DomainError):
    code = "not_found"
    status_code = 404


class NoActiveModelError(DomainError):
    code = "no_active_model"
    status_code = 404


class InsufficientStockError(DomainError):
    code = "insufficient_stock"
    status_code = 409


class HoldExpiredError(DomainError):
    code = "hold_expired"
    status_code = 409


class CartAlreadyCompletedError(DomainError):
    code = "cart_already_completed"
    status_code = 409


class ModelNotTrainedError(DomainError):
    code = "model_not_trained"
    status_code = 503
