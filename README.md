# Shop — Freeze-the-Cart Checkout & Versioned Return-Risk ML Service

A Django + PostgreSQL + scikit-learn backend service implementing transactional inventory-hold checkout with immutable payment snapshots (Part A) and a streaming order-history importer with a versioned, AUC-gated return-risk model (Part B).

---

## Architecture & Scope

| Layer | Path | Responsibility |
|---|---|---|
| Project config | `config/` | Env-driven Django settings (`settings.py`), URL root, WSGI/ASGI entrypoints |
| Data layer | `shop/models.py`, `shop/migrations/` | ORM models, DB `CHECK` constraints, partial unique indexes, idempotent catalogue seed |
| Domain services | `shop/services/` | Transactions, ordered `select_for_update()` locking, cart/payment invariants, streaming import, prediction serving |
| ML pipeline | `shop/ml/` | Pure feature extraction, deterministic logistic regression training, version-keyed model loader (zero HTTP coupling) |
| HTTP layer | `shop/views.py`, `shop/urls.py` | Thin JSON request parsing/validation, single service call, domain error → HTTP status mapping |
| CLI commands | `shop/management/commands/` | Thin wrappers (`import_history`, `train_return_model`) |
| Tests & Docs | `tests/`, `DESIGN.md` | PostgreSQL integration/concurrency tests (`test_part_a.py`, `test_part_b.py`) and architecture rationale |

### Core Capabilities
- **Part A — Freeze-the-Cart Checkout:** `CatalogueItem` (seeded with `lamp` @ `8000` cents / stock `5` and `bulb` @ `1200` cents / stock `5`), `Cart`, `CartLine`, `PaymentAttempt`, `Order`, and `OrderLine`. Uses PostgreSQL row-level locking in deterministic SKU order, a partial unique index limiting each cart to one `pending` attempt, a `OneToOneField` guaranteeing one `Order` per attempt, frozen JSON snapshots, idempotent completion replay, and fixed-timestamp hold expiry.
- **Part B — Order History Import & Return-Risk ML:** Streaming, bounded-memory CSV import (`import_history`), versioned `LogisticRegression` training with an `--min-auc` activation gate (`train_return_model`), atomic `.joblib` artifact writes under `MODEL_ARTIFACTS_DIR`, zero-restart active model switching, and per-request `PredictionLog` persistence.

See [`DESIGN.md`](DESIGN.md) for concurrency, webhook integration, monitoring, retraining, 100× scaling, and index design rationale.

### HTTP API Endpoints
All `/api/*` routes accept optional trailing slashes without redirects and return `{"error": "<code>"}` on error (`400`, `404`, `409`, `503`).

- `POST /api/carts/` — Create cart (`201 {"id"}`)
- `PUT /api/carts/<id>/lines/` — Upsert/remove cart line (`{"sku", "qty"}`, `qty: 0` deletes)
- `GET /api/catalog/<sku>` — Fetch catalogue item & live stock
- `POST /api/payments/begin/` — Reserve stock & freeze 15-minute payment snapshot (`{"cartId"}`)
- `POST /api/payments/<attemptId>/complete/` — Finalize order from frozen snapshot (idempotent; ignores body)
- `POST /api/payments/expire/` — Expire pending holds at fixed ISO-8601 UTC timestamp (`{"now"}`)
- `GET /api/models/active` — Return active model version, timestamp, and holdout metrics
- `POST /api/predictions/return-risk` — Score return probability (`{"email", "sku", "extraCode", "channel", "createdAt"}`) and write `PredictionLog`
- `GET /api/history/rejects` — Download latest `rejects.csv` as an attachment (`404 {"error": "not_found"}` if none generated yet)

---

## Tech Stack

- **Python:** `3.12` (`python:3.12-slim` in Docker)
- **Framework:** Django `5.2.20` + Gunicorn `27.0.1`
- **Database:** PostgreSQL `16` (`postgres:16-alpine`, driver `psycopg[binary] 3.3.9`)
- **ML:** `scikit-learn 1.9.1`, `joblib 1.6.0`, `numpy 2.5.5`, `scipy 1.18.1`
- **Testing:** `pytest 9.2.0`, `pytest-django 4.14.0`
- **Dependency Locking:** `pip-tools` (`requirements.in` → pinned `requirements.txt`)

---

## Run with Docker (Recommended)

Docker Compose starts:
- **`db`:** `postgres:16-alpine` with a persistent `postgres_data` volume and `pg_isready` healthcheck.
- **`migrate`:** One-shot container (`restart: "no"`) that runs `python manage.py migrate --noinput` once `db` is healthy (including `shop.0002_seed_catalogue` to seed `lamp` and `bulb` idempotently).
- **`web`:** Non-root `python:3.12-slim` container (`appuser`, UID/GID `10001`) waiting on `migrate` to succeed (`service_completed_successfully`), serving Gunicorn on port `8000`, and mounting the shared `model_artifacts:/app/artifacts` volume (used for `.joblib` artifacts and `rejects.csv`).

### 1. Build, migrate start services
```bash
docker compose up -d --build
```


#### 1.1 Basic docker compose commands
```bash
docker compose down -v
docker compose up -d --build                               # port 5432 busy? POSTGRES_PORT=5433 docker compose up -d --build
docker compose ps                                          # db: healthy, web: Up
docker compose exec web python manage.py showmigrations    # applies 0001-0004, seeds lamp + bulb
docker compose exec web python manage.py check             # System check identified no issues
docker compose exec web id                                 # uid=10001(appuser): not root
docker compose logs --tail=20 web                          # Gunicorn "Booting worker" lines, no tracebacks
```

Migrations and catalogue seeding run automatically via the one-shot `migrate` service before `web` starts.

> **Port 5432 already in use?** If local PostgreSQL is already running on `5432`, override the published host port (container-to-container still uses `db:5432`):
> ```bash
> POSTGRES_PORT=5433 docker compose up -d --build
> ```

### 2. Verify Django
```bash
docker compose exec web python manage.py check
```
*(Re-running `docker compose exec web python manage.py migrate` manually is also safe and idempotent.)*

### 3. Useful Docker commands
```bash
# View container status and logs
docker compose ps
docker compose logs -f web

# Import order history & train return-risk model (Part B)
docker compose exec web python manage.py import_history order_history.csv
docker compose exec web python manage.py train_return_model --min-auc 0.60

# Run Postgres test suite
docker compose exec web pytest

# Open psql against the Docker database
docker compose exec db psql -U shop -d shop

# Stop containers (keep volumes)
docker compose down

# Full clean reset (removes postgres_data and model_artifacts volumes)
docker compose down -v
```

---

## Local Laptop Setup (Without Docker for Django)

`config/settings.py` loads `.env` automatically (without overriding exported shell variables) and defaults `POSTGRES_HOST=localhost` so local execution works against either a local PostgreSQL installation or a Dockerized `db` container (`docker compose up -d db`).

### 1. Prerequisites
- Python `3.12`
- PostgreSQL `16+` running locally (or `docker compose up -d db`)

### 2. Create virtualenv and install pinned dependencies
```bash
python3.12 -m venv venv
source venv/bin/activate        # macOS / Linux
# venv\Scripts\activate         # Windows

pip install -r requirements.txt
```

### 3. Configure environment variables
```bash
cp .env.example .env
```
Edit `.env` if needed. Never commit `.env` (it is gitignored).

| Variable | Default | Description |
|---|---|---|
| `DJANGO_SECRET_KEY` | *(required when `DEBUG=false`)* | Django signing secret; raises `ImproperlyConfigured` if missing with `DEBUG=false` |
| `DEBUG` | `false` | Enables debug mode (`true` / `false`) |
| `ALLOWED_HOSTS` | `localhost,127.0.0.1` | Comma-separated allowed hostnames |
| `POSTGRES_DB` | `shop` | PostgreSQL database name |
| `POSTGRES_USER` | `shop` | PostgreSQL user |
| `POSTGRES_PASSWORD` | `""` | PostgreSQL password |
| `POSTGRES_HOST` | `localhost` | PostgreSQL host (`db` inside Docker Compose) |
| `POSTGRES_PORT` | `5432` | PostgreSQL port |
| `MODEL_ARTIFACTS_DIR` | `./artifacts` | Directory for atomic `.joblib` model files (`/app/artifacts` in Docker) |

### 4. Provision local PostgreSQL role & database
Skip this step if you are pointing at `docker compose up -d db`. For a local PostgreSQL instance (e.g., Homebrew Postgres on macOS):

```bash
psql postgres -c "CREATE ROLE shop WITH LOGIN CREATEDB PASSWORD 'shop_dev_password';"
psql postgres -c "CREATE DATABASE shop OWNER shop;"
```
*(Granting `CREATEDB` allows `pytest-django` to create and tear down the `test_shop` database.)*

### 5. Run migrations and verify
```bash
python manage.py check
python manage.py migrate
```

### 6. Import order history & train the return-risk model
```bash
python manage.py import_history order_history.csv
python manage.py train_return_model --min-auc 0.60
```

### 7. Start the server locally
```bash
# Development server (auto-reload)
python manage.py runserver 0.0.0.0:8000

# Production WSGI server (matches Dockerfile CMD)
gunicorn config.wsgi:application --bind 0.0.0.0:8000 --workers 2 --threads 4
```

### 8. Run tests locally
```bash
pytest
```
---

## Managing Dependencies (`pip-tools`)

Direct dependencies live in `requirements.in`; exact pinned versions live in `requirements.txt`.

```bash
pip install pip-tools

# Recompile requirements.txt after editing requirements.in
pip-compile --strip-extras -o requirements.txt requirements.in

# Upgrade a single package
pip-compile --strip-extras --upgrade-package Django -o requirements.txt requirements.in

# Install updated lockfile and verify integrity
pip install -r requirements.txt
pip check
```

---

## Time Spent

- **Total:** ~6.5 hours active engineering across two sessions:
  - ~5 hours: scaffold, Docker/Postgres setup, Part A checkout & concurrency tests, Part B streaming import & ML serving, `DESIGN.md` / `README.md`.
  - ~1.5 hours: code review, edge-case bug fixes, and production hardening (DB timeouts, logging, batched expiry, streaming training, versioned `Pipeline` bundles).

## AI Tools

- **Tools used:**
  - Opencode (code generation and logic checks)
  - Antigravity (code generation and logic checks)
  - z.ai chat (suggestions and review)
- **One place I disagreed with the AI output and why:**
  - The initial `train_return_model` implementation loaded the entire `HistoricalOrder` table into Python (`list(HistoricalOrder.objects.order_by("order_id"))`), persisted a bare `LogisticRegression` object without a `Pipeline`, feature schema, or library versions, and relied on `SELECT ... FOR UPDATE WHERE is_active = TRUE` to serialize model activation. I disagreed because: (1) loading all ORM objects into RAM directly contradicts the 50M-row streaming architecture; (2) a bare pickle without schema/version checks risks silent feature-order or sklearn-upgrade skew; and (3) `SELECT ... FOR UPDATE` locks zero rows on an empty table, causing two concurrent first-ever trainings to crash on the `model_version_single_active` partial unique index. I pushed to replace this with a PostgreSQL window function (`RANGE` frame) streamed over a server-side cursor + out-of-core `Pipeline` (`StandardScaler` + `SGDClassifier`) above `max_in_memory_rows`, a versioned `Pipeline` artifact bundle validated in `loader.py`, and a PostgreSQL transaction-scoped advisory lock (`pg_advisory_xact_lock`). During the same review pass we also fixed repeated checkout of completed carts (`payment_attempt_one_completed_per_cart`), blank `order_id` and non-ASCII/`+` `total_cents` parsing, unbounded `expire_holds()` transactions, missing `lock_timeout`/`statement_timeout`, and `DEBUG=false` 500 logging.
