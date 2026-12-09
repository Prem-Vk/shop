# Architecture & Design Rationale

Concise engineering rationale for the Freeze-the-Cart Checkout & Versioned Return-Risk ML service.

---

## 1. Payment Provider Webhook Integration

- **Integration point:** A dedicated provider webhook endpoint (e.g., `POST /api/webhooks/payments/`) replaces client-initiated completion and calls `shop.services.payments.complete_payment(attempt_id)`.
- **Identifier passed:** `attempt_id` (`PaymentAttempt.id`, UUID), attached as `metadata.attempt_id` / `client_reference_id` when initializing the provider checkout/payment intent after `begin_payment`. Never pass `cart_id` (the live cart may mutate while payment is in flight) and never trust client-supplied prices or totals; verify the provider event's captured `amount_cents == attempt.amount_cents` and currency before fulfilling.
- **Verification & replay handling:** Verify the provider's HMAC-SHA256 signature header over raw `request.body` bytes using constant-time comparison (`hmac.compare_digest`) plus a timestamp tolerance window (e.g., 5 minutes) to reject forged or replayed payloads before JSON parsing. Because providers guarantee at-least-once webhook delivery, `complete_payment` is idempotent on `completed` attempts and returns the existing `Order` with zero duplicate rows. If a capture webhook arrives after a hold has already expired (`HoldExpiredError`), the handler must trigger an automated refund/reconciliation workflow rather than fulfilling oversold stock.

---

## 2. Concurrency & Deadlock Prevention

Checkout invariants are enforced jointly by PostgreSQL row locks, transactions, and database constraints:

- **Single pending hold per cart:** `begin_payment` wraps execution in `transaction.atomic()`, acquires `SELECT ... FOR UPDATE` on `Cart`, returns any existing `pending` `PaymentAttempt`, and relies on the partial unique index `payment_attempt_one_pending_per_cart` (`UNIQUE (cart_id) WHERE status = 'pending'`) as defense-in-depth.
- **Single order per attempt:** `complete_payment` acquires `SELECT ... FOR UPDATE` on `PaymentAttempt` inside `transaction.atomic()`. Under PostgreSQL `READ COMMITTED`, concurrent callers serialize on that row lock: the first creates `Order` + `OrderLine`s strictly from `attempt.snapshot` and marks `status = 'completed'`; waiters re-read the committed row, observe `completed`, and return the same `Order`. `Order.attempt` (`OneToOneField` → `UNIQUE (attempt_id)`) prevents duplicate orders even if application locking were bypassed.
- **Deadlock-free global lock order:** Every write path follows a strict partial order across tables and rows:
  `Cart` → `PaymentAttempt (ORDER BY id)` → `CatalogueItem (ORDER BY sku)` → `Order`.
  Both `begin_payment` and `expire_holds` lock `CatalogueItem` rows in deterministic ascending `sku` order (`order_by("sku")`), and `expire_holds` locks `PaymentAttempt` rows in ascending `id` order (`select_for_update(skip_locked=False)`). Because no transaction acquires locks in reverse order, lock-wait cycles cannot form. `CatalogueItem` `CHECK (stock >= 0)` and `CartLine` `CHECK (qty >= 1)` guard data integrity at the database boundary.

---

## 3. Production Monitoring via `PredictionLog`

`PredictionLog` stores `(model_version_id, features, probability, created_at)` indexed on `(model_version_id, created_at)`:

- **Immediate (label-free) drift detection:** Scheduled jobs aggregate daily `PredictionLog` windows per `model_version` to track feature drift (distribution shifts in `is_stool`, `has_extra`, `channel_*`, UTC `hour`, and `prior_orders` via PSI / KS tests) and score drift (mean predicted risk and decile PSI). Sharp shifts expose upstream data bugs or traffic mix changes before returns even arrive.
- **Delayed label joining:** Return outcomes arrive days to weeks after order placement. In production, attach a stable correlation key (`order_id`) to `PredictionLog` and run a maturity-windowed join job (e.g., 30 days post-order) linking logged predictions back to settled return outcomes to compute live ROC AUC, Brier score, and decile calibration curves.

---

## 4. Retraining Strategy & What the AUC Gate Misses

- **Retraining cadence:** Run `train_return_model --min-auc <threshold>` on a regular schedule (e.g., weekly on a rolling window of matured orders) plus on-demand triggers when PSI or lagged performance degrades. Passing versions atomically swap `ModelVersion.is_active` inside `transaction.atomic()` (guarded by partial unique index `model_version_single_active`), and `shop/ml/loader.py` hot-reloads the new version on the next request with zero server restart.
- **What `--min-auc` catches:** Ranking regressions—corrupted features, broken joins, or label inversions that collapse class separation.
- **What `--min-auc` misses:** ROC AUC is strictly rank-invariant and aggregate, so it misses:
  1. **Calibration drift & base-rate shift:** Scaling or shifting all predicted probabilities preserves AUC while making thresholded risk decisions systematically over- or under-confident (complement with Brier score, Expected Calibration Error, and mean-score vs observed-rate ratio).
  2. **Subgroup / slice regressions:** Overall AUC can exceed `0.60` while a specific channel (`app` vs `web` vs `store`), SKU, or cold-start cohort (`prior_orders == 0`) degrades sharply (add per-slice AUC/calibration gates and shadow/canary scoring before full promotion).

---

## 5. Scaling to 100× Order Volume

- **Payment path:** Row-level lock contention on hot `CatalogueItem` SKUs becomes the primary bottleneck. Keep all external PSP calls strictly *outside* `transaction.atomic()`, add PgBouncer transaction pooling, partition `PaymentAttempt`/`Order` by `created_at`, and for flash-sale SKUs move to bucketed stock counters or a reservation ledger rather than a single mutable row per SKU.
- **50M-row import path:** `shop/services/history_import.py` already streams CSV rows, bounds intra-file dedup memory with an on-disk SQLite `WITHOUT ROWID` table (`~16 MiB` cache cap), and flushes in 5,000-row Postgres batches. At 100× scale, replace ORM `bulk_create` batches with `COPY` into an unlogged Postgres staging table followed by a single set-based `INSERT ... ON CONFLICT (order_id) DO NOTHING`, shard/partition `HistoricalOrder` by time or `email`, and parallelize import workers partitioned by `hash(order_id)`.
- **Prediction serving path:**
  - *Artifacts:* Move `.joblib` artifacts from the local/Docker volume (`MODEL_ARTIFACTS_DIR`) to immutable versioned objects in S3/GCS with SHA-256 verification and local pod caching so horizontally scaled stateless workers load identical versions.
  - *`prior_orders` lookups:* Offload reads to PostgreSQL read replicas or serve precomputed per-email order counts from a low-latency feature store (Redis / summary table updated via outbox/CDC) instead of counting raw history rows per request.
  - *Prediction logging:* Publish prediction events asynchronously to a durable queue/stream (Kafka/SQS) and batch-insert into a time-partitioned `PredictionLog` table or analytics store so logging never adds latency or write pressure to online scoring.

---

## 6. Database Indexes & Query Patterns

| Table / Index | Definition | Query Pattern / Invariant Served |
|---|---|---|
| `shop_catalogueitem` PK | `(sku)` | Deterministic `WHERE sku IN (...) ORDER BY sku FOR UPDATE` in `begin_payment` / `expire_holds`; `GET /api/catalog/<sku>` |
| `cart_line_unique_cart_sku` | `UNIQUE (cart_id, sku)` | `CartLine` upsert (`update_or_create`) and `ORDER BY sku` reads in `begin_payment` |
| `payment_attempt_one_pending_per_cart` | `UNIQUE (cart_id) WHERE status = 'pending'` | Prevents concurrent double-holds per cart while allowing unlimited `completed`/`expired` history |
| `pa_pending_expires_idx` | `(hold_expires_at) WHERE status = 'pending'` | Partial index for `expire_holds` (`status='pending' AND hold_expires_at <= now`); size stays proportional to active holds only |
| `shop_order.attempt_id` | `UNIQUE (attempt_id)` | Enforces one `Order` per `PaymentAttempt`; fast lookup on idempotent `complete_payment` replay |
| `shop_historicalorder.order_id` | `UNIQUE (order_id)` | Idempotent import conflict detection (`order_id__in` / `ON CONFLICT`) and deterministic `ORDER BY order_id` training scan |
| `hist_order_email_created_idx` | `(email, created_at)` | Composite B-tree range scan for `HistoricalOrder.objects.filter(email=email, created_at__lt=created_at_utc).count()` |
| `model_version_single_active` | `UNIQUE (is_active) WHERE is_active` | Enforces at most one active `ModelVersion`; O(1) lookup for `GET /api/models/active` and prediction serving |
| `pred_log_ver_created_idx` | `(model_version_id, created_at)` | Time-windowed drift and monitoring aggregations per deployed model version |

---

## 7. Import Validation & `order_id` Handling

- **Normalization:** `order_id` is trimmed (`strip()`) but stays case-sensitive (`H0008` ≠ `h0008`).
- **Check 0 — `invalid_order_id` (extension beyond the spec's 8 reasons):** rejects an `order_id` that is blank after trimming, longer than the `varchar(128)` column (length read from the model field, so the two cannot drift), or contains NUL (`0x00`, which PostgreSQL text cannot store). It runs **before** the duplicate tracker, so an invalid ID is never recorded as seen. Otherwise a second blank row would be mislabelled `duplicate_order_id`. The same NUL rule is part of `invalid_email`.
- **`duplicate_order_id`:** tracked per import run in a temporary on-disk SQLite table. The first occurrence in the file claims the ID even if that row is later rejected for another reason, so any later row with the same ID is `duplicate_order_id`. IDs already in the database are counted as `skippedExisting`, not rejected.
- **Defense in depth:** `historical_order_order_id_non_empty` (`CHECK (NOT (order_id = ''))`) stops any other write path from storing a blank ID. The application check is still the primary guard, because `bulk_create(ignore_conflicts=True)` only skips unique-key conflicts. A CHECK violation would raise `IntegrityError` and roll back the whole 5,000-row batch.
