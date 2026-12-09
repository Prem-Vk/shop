"""URL routing with optional trailing slashes for stateless JSON APIs."""

from django.urls import re_path

from shop import views

urlpatterns = [
    re_path(r"^api/carts/?$", views.create_cart_view, name="api-carts-create"),
    re_path(
        r"^api/carts/(?P<cart_id>[^/]+)/lines/?$",
        views.upsert_cart_line_view,
        name="api-carts-upsert-line",
    ),
    re_path(
        r"^api/catalog/(?P<sku>[^/]+)/?$",
        views.get_catalogue_item_view,
        name="api-catalog-detail",
    ),
    re_path(
        r"^api/payments/begin/?$",
        views.begin_payment_view,
        name="api-payments-begin",
    ),
    re_path(
        r"^api/payments/(?P<attempt_id>[^/]+)/complete/?$",
        views.complete_payment_view,
        name="api-payments-complete",
    ),
    re_path(
        r"^api/payments/expire/?$",
        views.expire_holds_view,
        name="api-payments-expire",
    ),
    re_path(
        r"^api/models/active/?$",
        views.active_model_view,
        name="api-models-active",
    ),
    re_path(
        r"^api/predictions/return-risk/?$",
        views.predict_return_risk_view,
        name="api-predictions-return-risk",
    ),
    re_path(
        r"^api/history/rejects/?$",
        views.download_rejects_csv_view,
        name="api-history-rejects",
    ),
]
