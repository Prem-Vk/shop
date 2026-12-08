"""CLI wrapper for versioned return-risk model training with AUC activation gate."""

from __future__ import annotations

import json

from django.core.management.base import BaseCommand, CommandError

from shop.ml.trainer import DEFAULT_MIN_AUC, TrainingError, train_return_model


class Command(BaseCommand):
    help = "Train a versioned return-risk LogisticRegression model and activate if holdout AUC >= --min-auc."

    def add_arguments(self, parser) -> None:
        parser.add_argument(
            "--min-auc",
            type=float,
            default=DEFAULT_MIN_AUC,
            help=f"Minimum holdout ROC AUC required for activation (default: {DEFAULT_MIN_AUC}).",
        )

    def handle(self, *args, **options) -> None:
        min_auc = options["min_auc"]
        try:
            result = train_return_model(min_auc=min_auc)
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
