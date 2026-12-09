"""CLI wrapper for streaming historical order CSV imports."""

from __future__ import annotations

import json
from pathlib import Path

from django.core.management.base import BaseCommand, CommandError

from shop.services.history_import import DEFAULT_BATCH_SIZE, import_order_history


class Command(BaseCommand):
    help = "Stream-import historical orders from a CSV file into PostgreSQL."

    def add_arguments(self, parser) -> None:
        parser.add_argument("csv_path", type=str, help="Path to the order history CSV file.")
        parser.add_argument(
            "--rejects",
            type=str,
            default=None,
            help="Destination path for rejected rows CSV (default: settings.REJECTS_CSV_PATH).",
        )
        parser.add_argument(
            "--batch-size",
            type=int,
            default=DEFAULT_BATCH_SIZE,
            help=f"Postgres insert batch size (default: {DEFAULT_BATCH_SIZE}).",
        )

    def handle(self, *args, **options) -> None:
        csv_path = Path(options["csv_path"])
        rejects_opt = options["rejects"]
        rejects_path = Path(rejects_opt) if rejects_opt is not None else None
        batch_size = options["batch_size"]

        try:
            summary = import_order_history(
                csv_path,
                rejects_path=rejects_path,
                batch_size=batch_size,
            )
        except (FileNotFoundError, ValueError) as exc:
            raise CommandError(str(exc)) from exc

        self.stdout.write(json.dumps(summary.to_dict()))
