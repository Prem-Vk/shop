"""Seed initial catalogue items (lamp and bulb) idempotently."""

from django.db import migrations

INITIAL_CATALOGUE_ITEMS = [
    {
        "sku": "lamp",
        "name": "Maple lamp",
        "unit_price_cents": 8000,
        "stock": 5,
    },
    {
        "sku": "bulb",
        "name": "Spare bulb",
        "unit_price_cents": 1200,
        "stock": 5,
    },
]


def seed_catalogue(apps, schema_editor) -> None:
    CatalogueItem = apps.get_model("shop", "CatalogueItem")
    for item in INITIAL_CATALOGUE_ITEMS:
        CatalogueItem.objects.get_or_create(
            sku=item["sku"],
            defaults={
                "name": item["name"],
                "unit_price_cents": item["unit_price_cents"],
                "stock": item["stock"],
            },
        )


def unseed_catalogue(apps, schema_editor) -> None:
    CatalogueItem = apps.get_model("shop", "CatalogueItem")
    CatalogueItem.objects.filter(
        sku__in=[item["sku"] for item in INITIAL_CATALOGUE_ITEMS]
    ).delete()


class Migration(migrations.Migration):
    dependencies = [
        ("shop", "0001_initial"),
    ]

    operations = [
        migrations.RunPython(seed_catalogue, reverse_code=unseed_catalogue),
    ]
