"""CLI wrapper for versioned return-risk model training with AUC activation gate."""

from __future__ import annotations

import json

from django.core.management.base import BaseCommand, CommandError

from shop.ml.trainer import (
    DEFAULT_MAX_IN_MEMORY_ROWS,
    DEFAULT_MIN_AUC,
    DEFAULT_STREAM_BATCH_SIZE,
    TrainingError,
    train_return_model,
)


class Command(BaseCommand):
    help = "Train a versioned return-risk LogisticRegression model and activate if holdout AUC >= --min-auc."

    def add_arguments(self, parser) -> None:
        parser.add_argument(
            "--min-auc",
            type=float,
            default=DEFAULT_MIN_AUC,
            help=f"Minimum holdout ROC AUC required for activation (default: {DEFAULT_MIN_AUC}).",
        )
        parser.add_argument(
            "--batch-size",
            type=int,
            default=DEFAULT_STREAM_BATCH_SIZE,
            help=f"Server-side cursor batch size (default: {DEFAULT_STREAM_BATCH_SIZE}).",
        )
        parser.add_argument(
            "--max-in-memory-rows",
            type=int,
            default=DEFAULT_MAX_IN_MEMORY_ROWS,
            help=(
                "Switch to out-of-core streaming SGD Pipeline above this row count "
                f"(default: {DEFAULT_MAX_IN_MEMORY_ROWS})."
            ),
        )

    def handle(self, *args, **options) -> None:
        min_auc = options["min_auc"]
        try:
            result = train_return_model(
                min_auc=min_auc,
                stream_batch_size=options["batch_size"],
                max_in_memory_rows=options["max_in_memory_rows"],
            )
        except TrainingError as exc:
            raise CommandError(str(exc)) from exc

        mv = result.model_version
        summary = {
            "version": mv.version,
            "activated": result.activated,
            "artifactPath": mv.artifact_path,
            "metrics": mv.metrics,
        }
        self.stdout.write(json.dumps(summary))

        if not result.activated:
            holdout_auc = mv.metrics["holdoutAuc"]
            kept = result.previous_active_version or "none"
            raise CommandError(
                f"Model {mv.version} saved as inactive: holdoutAuc={holdout_auc:.4f} "
                f"< min_auc={result.min_auc:.4f} (active version remains {kept})."
            )
