"""Streaming, bounded-memory historical order importer (designed for 50M+ rows)."""

from __future__ import annotations

from collections import Counter
import csv
from dataclasses import dataclass
from datetime import datetime, timezone as dt_timezone
import os
from pathlib import Path
import re
import sqlite3
import tempfile
from typing import BinaryIO, Mapping

from django.conf import settings
from django.db import transaction

from shop.models import HistoricalOrder
from shop.services.errors import NotFoundError
ASCII_UINT_RE = re.compile(r"\A[0-9]+\Z", re.ASCII)
# Read from the model so the import check can never drift from the varchar(N) column.
MAX_ORDER_ID_LENGTH = HistoricalOrder._meta.get_field("order_id").max_length

SKU_PRICES_CENTS: dict[str, int] = {
    "lamp": 8000,
    "stool": 12000,
}
EXTRA_CUSHION_PRICE_CENTS = 2500
VALID_CHANNELS: frozenset[str] = frozenset({"web", "app", "store"})
RETURNED_VALUES: dict[str, bool] = {
    "0": False,
    "1": True,
    "false": False,
    "true": True,
    "no": False,
    "yes": True,
}
REQUIRED_COLUMNS: tuple[str, ...] = (
    "order_id",
    "email",
    "sku",
    "extra_code",
    "channel",
    "created_at",
    "total_cents",
    "returned",
)
DEFAULT_BATCH_SIZE = 5000


@dataclass(frozen=True)
class ImportSummary:
    created: int
    skipped_existing: int
    rejected: dict[str, int]

    def to_dict(self) -> dict[str, object]:
        return {
            "created": self.created,
            "skippedExisting": self.skipped_existing,
            "rejected": dict(self.rejected),
        }


class _OnDiskOrderIdTracker:
    """Bounded-memory deduplicator backed by a temporary on-disk SQLite B-tree."""

    def __init__(self, temp_dir: Path) -> None:
        self._db_path = temp_dir / "seen_order_ids.sqlite3"
        self._conn = sqlite3.connect(str(self._db_path))
        self._conn.execute("PRAGMA synchronous = OFF")
        self._conn.execute("PRAGMA journal_mode = OFF")
        self._conn.execute("PRAGMA temp_store = FILE")
        # Cap SQLite page cache (~16 MiB) so RSS stays bounded even at 50M rows.
        self._conn.execute("PRAGMA cache_size = -16384")
        self._conn.execute(
            "CREATE TABLE seen_orders (order_id TEXT PRIMARY KEY) WITHOUT ROWID"
        )
        self._cursor = self._conn.cursor()

    def mark_seen(self, order_id: str) -> bool:
        """Record order_id; return True if newly seen, False if already seen in this file."""
        self._cursor.execute(
            "INSERT OR IGNORE INTO seen_orders (order_id) VALUES (?)",
            (order_id,),
        )
        return self._cursor.rowcount == 1

    def close(self) -> None:
        self._cursor.close()
        self._conn.close()


def _is_valid_email(normalized_email: str) -> bool:
    if not normalized_email or len(normalized_email) > 254:
        return False
    # PostgreSQL text columns cannot store NUL (0x00); reject instead of crashing bulk_create.
    if "\x00" in normalized_email:
        return False
    if any(ch.isspace() for ch in normalized_email):
        return False
    if normalized_email.count("@") != 1:
        return False
    local, domain = normalized_email.split("@", 1)
    return bool(local) and bool(domain)


def _validate_and_build_order(
    row: Mapping[str, str | None],
    seen_tracker: _OnDiskOrderIdTracker,
) -> tuple[HistoricalOrder | None, str | None]:
    """Validate a CSV row: check 0 (`invalid_order_id`), then the 8 spec-defined checks in order.

    Returns `(HistoricalOrder, None)` on success or `(None, reason)` on first failed check.
    """
    order_id = (row.get("order_id") or "").strip()

    # 0. invalid_order_id: blank, longer than the column, or containing NUL (unstorable in
    #    PostgreSQL text). Runs before the duplicate tracker so invalid IDs are never marked seen.
    if not order_id or len(order_id) > MAX_ORDER_ID_LENGTH or "\x00" in order_id:
        return None, "invalid_order_id"

    # 1. duplicate_order_id (checked on trimmed order_id across earlier lines in this file)
    if not seen_tracker.mark_seen(order_id):
        return None, "duplicate_order_id"
    # 2. invalid_email
    email = (row.get("email") or "").strip().lower()
    if not _is_valid_email(email):
        return None, "invalid_email"

    # 3. unknown_sku
    sku = (row.get("sku") or "").strip().lower()
    if sku not in SKU_PRICES_CENTS:
        return None, "unknown_sku"

    # 4. extra_not_allowed
    extra_raw = (row.get("extra_code") or "").strip().lower()
    extra_code = extra_raw if extra_raw else None
    if extra_code is not None and not (sku == "stool" and extra_code == "cushion"):
        return None, "extra_not_allowed"

    # 5. bad_total
    expected_total = SKU_PRICES_CENTS[sku] + (
        EXTRA_CUSHION_PRICE_CENTS if extra_code == "cushion" else 0
    )
    total_raw = (row.get("total_cents") or "").strip()
    if not ASCII_UINT_RE.fullmatch(total_raw):
        return None, "bad_total"
    total_cents = int(total_raw)
    if total_cents != expected_total:
        return None, "bad_total"

    # 6. bad_date (ISO 8601 datetime with explicit timezone offset / Z, converted to UTC)
    date_raw = (row.get("created_at") or "").strip()
    try:
        parsed_dt = datetime.fromisoformat(date_raw)
    except ValueError:
        return None, "bad_date"
    if parsed_dt.tzinfo is None:
        return None, "bad_date"
    created_at_utc = parsed_dt.astimezone(dt_timezone.utc)

    # 7. bad_returned
    returned_raw = (row.get("returned") or "").strip().lower()
    if returned_raw not in RETURNED_VALUES:
        return None, "bad_returned"
    returned = RETURNED_VALUES[returned_raw]

    # 8. bad_channel
    channel = (row.get("channel") or "").strip().lower()
    if channel not in VALID_CHANNELS:
        return None, "bad_channel"

    return (
        HistoricalOrder(
            order_id=order_id,
            email=email,
            sku=sku,
            extra_code=extra_code,
            channel=channel,
            created_at=created_at_utc,
            total_cents=total_cents,
            returned=returned,
        ),
        None,
    )


def _flush_batch(batch: list[HistoricalOrder]) -> tuple[int, int]:
    """Insert new HistoricalOrder rows in one bounded Postgres batch.

    Returns `(created_count, skipped_existing_count)`.
    """
    if not batch:
        return 0, 0

    batch_ids = [obj.order_id for obj in batch]
    with transaction.atomic():
        existing_ids = set(
            HistoricalOrder.objects.filter(order_id__in=batch_ids).values_list(
                "order_id", flat=True
            )
        )
        to_create = [obj for obj in batch if obj.order_id not in existing_ids]
        if to_create:
            HistoricalOrder.objects.bulk_create(to_create, ignore_conflicts=True)

    created_count = len(to_create)
    skipped_count = len(batch) - created_count
    return created_count, skipped_count


def _resolve_safe_rejects_path(rejects_path: Path | str | None = None) -> Path:
    """Resolve rejects CSV path and verify it stays within MODEL_ARTIFACTS_DIR or BASE_DIR."""
    target = Path(rejects_path) if rejects_path is not None else Path(settings.REJECTS_CSV_PATH)
    resolved = target.resolve()
    allowed_roots = (
        Path(settings.MODEL_ARTIFACTS_DIR).resolve(),
        Path(settings.BASE_DIR).resolve(),
    )
    if not any(resolved.is_relative_to(root) and resolved != root for root in allowed_roots):
        raise NotFoundError("Rejects CSV not found.")
    return resolved


def open_rejects_csv(*, rejects_path: Path | str | None = None) -> BinaryIO:
    """Open the latest rejects.csv safely for streaming download, or raise NotFoundError (404)."""
    resolved = _resolve_safe_rejects_path(rejects_path)
    if not resolved.is_file():
        raise NotFoundError("Rejects CSV not found.")
    return resolved.open("rb")


def import_order_history(
    csv_path: Path | str,
    *,
    rejects_path: Path | str | None = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> ImportSummary:
    """Stream-import a historical orders CSV into PostgreSQL in bounded memory.

    Writes rejected rows to a temp file in the destination directory and atomically
    replaces rejects.csv on completion so existing files are cleanly overridden without
    exposing partial writes to concurrent readers.
    """
    source = Path(csv_path)
    if not source.is_file():
        raise FileNotFoundError(f"CSV file not found: {source}")
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1.")

    rejects_file = (
        Path(rejects_path)
        if rejects_path is not None
        else Path(settings.REJECTS_CSV_PATH)
    ).resolve()
    rejects_file.parent.mkdir(parents=True, exist_ok=True)

    created_total = 0
    skipped_total = 0
    rejected_counts: Counter[str] = Counter()
    batch: list[HistoricalOrder] = []

    tmp_fd, tmp_rejects_name = tempfile.mkstemp(
        dir=str(rejects_file.parent),
        prefix=".rejects_",
        suffix=".tmp",
    )
    tmp_rejects_path = Path(tmp_rejects_name)

    with tempfile.TemporaryDirectory(prefix="shop_history_import_") as tmp_dir:
        tracker = _OnDiskOrderIdTracker(Path(tmp_dir))
        try:
            with (
                source.open("r", encoding="utf-8-sig", newline="") as in_fh,
                os.fdopen(tmp_fd, "w", encoding="utf-8", newline="") as rej_fh,
            ):
                reader = csv.DictReader(in_fh)
                if not reader.fieldnames:
                    raise ValueError(f"CSV file has no header row: {source}")
                fieldnames = list(reader.fieldnames)
                missing_cols = [col for col in REQUIRED_COLUMNS if col not in fieldnames]
                if missing_cols:
                    raise ValueError(
                        f"CSV is missing required columns: {', '.join(missing_cols)}"
                    )

                rej_writer = csv.writer(rej_fh)
                rej_writer.writerow([*fieldnames, "reason"])

                for row in reader:
                    order_obj, reason = _validate_and_build_order(row, tracker)
                    if reason is not None:
                        rejected_counts[reason] += 1
                        rej_writer.writerow(
                            [row.get(col, "") or "" for col in fieldnames] + [reason]
                        )
                        continue

                    assert order_obj is not None
                    batch.append(order_obj)
                    if len(batch) >= batch_size:
                        c_inc, s_inc = _flush_batch(batch)
                        created_total += c_inc
                        skipped_total += s_inc
                        batch.clear()

                if batch:
                    c_inc, s_inc = _flush_batch(batch)
                    created_total += c_inc
                    skipped_total += s_inc
                    batch.clear()

                rej_fh.flush()
                os.fsync(rej_fh.fileno())

            os.replace(tmp_rejects_path, rejects_file)
        except BaseException:
            try:
                tmp_rejects_path.unlink(missing_ok=True)
            except OSError:
                pass
            raise
        finally:
            tracker.close()

    return ImportSummary(
        created=created_total,
        skipped_existing=skipped_total,
        rejected=dict(rejected_counts),
    )
