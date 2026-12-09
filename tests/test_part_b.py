"""PostgreSQL integration tests for Part B (history import, AUC-gated training, prediction serving)."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone as dt_timezone
from io import StringIO
import json
from pathlib import Path
import threading

from django.conf import settings
from django.core.management import CommandError, call_command
from django.db import IntegrityError, connections, transaction
from django.test import Client
import pytest

from shop.ml.features import (
    FEATURE_NAMES,
    build_feature_vector,
    compute_prior_orders_map,
    count_prior_orders_for_email,
)
from shop.ml.loader import ModelLoadError, clear_model_cache, load_model_for_version
from shop.ml.trainer import train_return_model
from shop.models import HistoricalOrder, ModelVersion, PredictionLog
from shop.services.history_import import MAX_ORDER_ID_LENGTH, import_order_history

ORDER_HISTORY_CSV = Path(settings.BASE_DIR) / "order_history.csv"

EXPECTED_REJECTED = {
    "duplicate_order_id": 2,
    "invalid_email": 2,
    "unknown_sku": 1,
    "extra_not_allowed": 1,
    "bad_total": 1,
    "bad_date": 2,
    "bad_returned": 2,
}


@pytest.fixture(autouse=True)
def _isolated_artifacts_and_cache(tmp_path: Path, settings):
    """Ensure every test uses an isolated MODEL_ARTIFACTS_DIR and clean in-process model cache."""
    artifacts_dir = tmp_path / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    settings.MODEL_ARTIFACTS_DIR = artifacts_dir
    clear_model_cache()
    yield
    clear_model_cache()


@pytest.mark.django_db
def test_import_history_counts_rejects_csv_and_idempotent_rerun(tmp_path: Path):
    """import_history on order_history.csv emits exact counts, writes rejects.csv, and is idempotent."""
    rejects_path = tmp_path / "rejects.csv"

    out1 = StringIO()
    call_command(
        "import_history",
        str(ORDER_HISTORY_CSV),
        rejects=str(rejects_path),
        stdout=out1,
    )
    lines1 = [line for line in out1.getvalue().splitlines() if line.strip()]
    assert len(lines1) == 1
    summary1 = json.loads(lines1[0])
    assert summary1 == {
        "created": 111,
        "skippedExisting": 0,
        "rejected": EXPECTED_REJECTED,
    }
    assert "bad_channel" not in summary1["rejected"]
    assert HistoricalOrder.objects.count() == 111

    # Verify normalized fields persisted cleanly
    h3 = HistoricalOrder.objects.get(order_id="H0003")
    assert h3.email == "ada@example.com"
    h6 = HistoricalOrder.objects.get(order_id="H0006")
    assert h6.sku == "lamp" and h6.returned is True
    h10 = HistoricalOrder.objects.get(order_id="H0010")
    assert h10.sku == "stool" and h10.extra_code == "cushion" and h10.returned is True
    h15 = HistoricalOrder.objects.get(order_id="H0015")
    assert h15.returned is False

    # Verify rejects.csv contents (header + 11 rejected rows with reason column)
    assert rejects_path.is_file()
    with rejects_path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 11
    reason_counts: dict[str, int] = {}
    for row in rows:
        reason_counts[row["reason"]] = reason_counts.get(row["reason"], 0) + 1
    assert reason_counts == EXPECTED_REJECTED

    # Second run creates 0 rows and marks all 111 valid rows as skippedExisting
    out2 = StringIO()
    call_command(
        "import_history",
        str(ORDER_HISTORY_CSV),
        rejects=str(rejects_path),
        stdout=out2,
    )
    summary2 = json.loads(out2.getvalue().strip())
    assert summary2 == {
        "created": 0,
        "skippedExisting": 111,
        "rejected": EXPECTED_REJECTED,
    }
    assert HistoricalOrder.objects.count() == 111


@pytest.mark.django_db
def test_import_history_validation_order_bad_channel_and_utc_conversion(tmp_path: Path):
    """First failing check wins in exact spec order; non-UTC offsets normalize to UTC."""
    csv_path = tmp_path / "custom.csv"
    rejects_path = tmp_path / "rejects.csv"
    csv_path.write_text(
        "order_id,email,sku,extra_code,channel,created_at,total_cents,returned\n"
        "C1,user@example.com,lamp,,web,2026-06-01T01:30:00+05:30,8000,yes\n"
        "C1,not-an-email,desk,bad,kiosk,bad-date,999,nope\n"  # fails #1 duplicate_order_id first
        "C2,user@example.com,lamp,cushion,kiosk,bad-date,999,nope\n"  # fails #4 extra_not_allowed before #5-#8
        "C3,user@example.com,lamp,,kiosk,2026-06-01T12:00:00Z,8000,0\n"  # fails #8 bad_channel
        "C4,user@example.com,lamp,,web,2026-06-01T12:00:00,8000,0\n",  # naive date -> #6 bad_date
        encoding="utf-8",
    )

    summary = import_order_history(csv_path, rejects_path=rejects_path, batch_size=2)
    assert summary.to_dict() == {
        "created": 1,
        "skippedExisting": 0,
        "rejected": {
            "duplicate_order_id": 1,
            "extra_not_allowed": 1,
            "bad_channel": 1,
            "bad_date": 1,
        },
    }
    stored = HistoricalOrder.objects.get(order_id="C1")
    assert stored.created_at == datetime(2026, 5, 31, 20, 0, 0, tzinfo=dt_timezone.utc)
    assert stored.returned is True


@pytest.mark.django_db
def test_feature_extraction_ordering_utc_and_timestamp_ties(tmp_path: Path):
    """Shared ML features preserve exact order, UTC hour conversion, and tie-safe prior_orders."""
    assert FEATURE_NAMES == (
        "is_stool",
        "has_extra",
        "channel_app",
        "channel_web",
        "hour",
        "prior_orders",
    )

    ist = dt_timezone(timedelta(hours=5, minutes=30))
    assert build_feature_vector(
        sku="stool",
        extra_code="cushion",
        channel="store",
        created_at=datetime(2026, 6, 1, 1, 30, 0, tzinfo=ist),
        prior_orders=2,
    ) == [1, 1, 0, 0, 20, 2]

    @dataclass
    class Row:
        order_id: str
        email: str
        created_at: datetime

    t1 = datetime(2026, 5, 1, 10, 0, 0, tzinfo=dt_timezone.utc)
    t2 = datetime(2026, 5, 2, 12, 0, 0, tzinfo=dt_timezone.utc)
    t3 = datetime(2026, 5, 3, 12, 0, 0, tzinfo=dt_timezone.utc)
    priors = compute_prior_orders_map(
        [
            Row("A", "x@y.com", t1),
            Row("B", "X@Y.COM ", t2),
            Row("C", "x@y.com", t2),
            Row("D", "x@y.com", t3),
        ]
    )
    assert priors == {"A": 0, "B": 1, "C": 1, "D": 3}

    import_order_history(ORDER_HISTORY_CSV, rejects_path=tmp_path / "rej.csv")
    db_orders = list(HistoricalOrder.objects.order_by("order_id"))
    db_priors = compute_prior_orders_map(db_orders)
    for order in db_orders:
        assert db_priors[order.order_id] == count_prior_orders_for_email(
            order.email, order.created_at
        )


@pytest.mark.django_db
def test_train_auc_gate_preserves_previous_active_version_and_predictions(tmp_path: Path):
    """train_return_model --min-auc 0.99 saves inactive version, exits non-zero, and keeps prior active model."""
    import_order_history(ORDER_HISTORY_CSV, rejects_path=tmp_path / "rej.csv")
    client = Client(enforce_csrf_checks=True)

    # First train activates with default threshold (0.60)
    out1 = StringIO()
    call_command("train_return_model", stdout=out1)
    train1 = json.loads(out1.getvalue().strip())
    assert train1["activated"] is True
    v1 = train1["version"]
    assert Path(train1["artifactPath"]).is_file()
    assert set(train1["metrics"].keys()) == {
        "rows",
        "trainRows",
        "holdoutAccuracy",
        "baselineAccuracy",
        "holdoutAuc",
        "features",
    }
    assert train1["metrics"]["features"] == list(FEATURE_NAMES)

    # Second train with unreachable --min-auc 0.99 saves inactive version and raises CommandError
    out2 = StringIO()
    with pytest.raises(CommandError):
        call_command("train_return_model", min_auc=0.99, stdout=out2)
    train2 = json.loads(out2.getvalue().strip())
    assert train2["activated"] is False
    v2 = train2["version"]
    assert v2 != v1
    assert Path(train2["artifactPath"]).is_file()

    # DB state: v1 remains active, v2 is persisted as inactive
    assert ModelVersion.objects.count() == 2
    assert ModelVersion.objects.get(version=v1).is_active is True
    assert ModelVersion.objects.get(version=v2).is_active is False

    # Serving endpoints continue using v1
    active_resp = client.get("/api/models/active")
    assert active_resp.status_code == 200
    assert active_resp.json()["version"] == v1

    pred_resp = client.post(
        "/api/predictions/return-risk",
        data=json.dumps(
            {
                "email": "jon@example.com",
                "sku": "stool",
                "extraCode": "cushion",
                "channel": "app",
                "createdAt": "2026-07-01T18:00:00Z",
            }
        ),
        content_type="application/json",
    )
    assert pred_resp.status_code == 200
    assert pred_resp.json()["modelVersion"] == v1


@pytest.mark.django_db
def test_prediction_logs_row_and_zero_restart_model_switch(tmp_path: Path):
    """Prediction endpoint writes one PredictionLog per call and switches versions without restart."""
    import_order_history(ORDER_HISTORY_CSV, rejects_path=tmp_path / "rej.csv")
    client = Client(enforce_csrf_checks=True)

    out1 = StringIO()
    call_command("train_return_model", stdout=out1)
    v1 = json.loads(out1.getvalue().strip())["version"]

    payload = {
        "email": "  Jon@Example.COM ",
        "sku": "stool",
        "extraCode": "cushion",
        "channel": "web",
        "createdAt": "2026-07-01T14:00:00+02:00",  # 12:00 UTC
    }

    resp1 = client.post(
        "/api/predictions/return-risk",
        data=json.dumps(payload),
        content_type="application/json",
    )
    assert resp1.status_code == 200
    data1 = resp1.json()
    assert data1["modelVersion"] == v1
    assert 0.0 <= data1["probability"] <= 1.0
    assert round(data1["probability"], 3) == data1["probability"]

    assert PredictionLog.objects.count() == 1
    log1 = PredictionLog.objects.get()
    assert log1.model_version.version == v1
    assert log1.probability == data1["probability"]
    assert log1.features["is_stool"] == 1
    assert log1.features["has_extra"] == 1
    assert log1.features["channel_app"] == 0
    assert log1.features["channel_web"] == 1
    assert log1.features["hour"] == 12
    assert log1.features["prior_orders"] == count_prior_orders_for_email(
        "jon@example.com", datetime(2026, 7, 1, 12, 0, 0, tzinfo=dt_timezone.utc)
    )

    # Activate a new model version WITHOUT clearing cache or restarting server
    out2 = StringIO()
    call_command("train_return_model", stdout=out2)
    v2 = json.loads(out2.getvalue().strip())["version"]
    assert v2 != v1

    resp2 = client.post(
        "/api/predictions/return-risk/",
        data=json.dumps(payload),
        content_type="application/json",
    )
    assert resp2.status_code == 200
    data2 = resp2.json()
    assert data2["modelVersion"] == v2

    assert PredictionLog.objects.count() == 2
    latest_log = PredictionLog.objects.order_by("-id").first()
    assert latest_log is not None
    assert latest_log.model_version.version == v2


@pytest.mark.django_db
def test_prediction_api_errors_and_loader_path_safety():
    """Verify 404 no_active_model, 503 model_not_trained, 400 unknown_item/invalid inputs, and path guard."""
    client = Client(enforce_csrf_checks=True)

    # No active model trained yet
    no_active_resp = client.get("/api/models/active")
    assert no_active_resp.status_code == 404
    assert no_active_resp.json() == {"error": "no_active_model"}

    valid_payload = {
        "email": "ada@example.com",
        "sku": "lamp",
        "extraCode": None,
        "channel": "web",
        "createdAt": "2026-07-01T12:00:00Z",
    }
    untrained_resp = client.post(
        "/api/predictions/return-risk",
        data=json.dumps(valid_payload),
        content_type="application/json",
    )
    assert untrained_resp.status_code == 503
    assert untrained_resp.json() == {"error": "model_not_trained"}
    assert PredictionLog.objects.count() == 0

    # Unknown SKU -> 400 unknown_item
    unknown_resp = client.post(
        "/api/predictions/return-risk",
        data=json.dumps({**valid_payload, "sku": "desk"}),
        content_type="application/json",
    )
    assert unknown_resp.status_code == 400
    assert unknown_resp.json() == {"error": "unknown_item"}

    # Invalid createdAt / channel / email / extraCode / malformed JSON -> 400
    for bad_body in (
        json.dumps({**valid_payload, "createdAt": "2026-07-01T12:00:00"}),
        json.dumps({**valid_payload, "createdAt": "not-a-date"}),
        json.dumps({**valid_payload, "channel": "kiosk"}),
        json.dumps({**valid_payload, "email": "invalid"}),
        json.dumps({**valid_payload, "sku": "lamp", "extraCode": "cushion"}),
        "{malformed-json",
    ):
        bad_resp = client.post(
            "/api/predictions/return-risk",
            data=bad_body,
            content_type="application/json",
        )
        assert bad_resp.status_code == 400

    assert PredictionLog.objects.count() == 0

    # Loader rejects artifact paths escaping MODEL_ARTIFACTS_DIR
    unsafe_mv = ModelVersion(
        version="unsafe",
        metrics={},
        artifact_path="/etc/passwd",
        is_active=False,
    )
    with pytest.raises(ModelLoadError):
        load_model_for_version(unsafe_mv)


@pytest.mark.django_db
def test_import_history_rejects_invalid_order_ids_nul_bytes_and_loose_totals(tmp_path: Path):
    """Blank, over-long, or NUL-containing order_ids and NUL emails are rejected cleanly (no crash);
    total_cents rejects Unicode digits, '+8000', and '8_000'."""
    csv_path = tmp_path / "edge_cases.csv"
    rejects_path = tmp_path / "rejects.csv"
    too_long_id = "X" * (MAX_ORDER_ID_LENGTH + 1)
    max_length_id = "Y" * MAX_ORDER_ID_LENGTH
    csv_path.write_text(
        "order_id,email,sku,extra_code,channel,created_at,total_cents,returned\n"
        ",a@example.com,lamp,,web,2026-06-01T12:00:00Z,8000,0\n"
        # Second blank must be invalid_order_id, not duplicate_order_id
        "   ,b@example.com,lamp,,web,2026-06-01T12:00:00Z,8000,0\n"
        f"{too_long_id},c@example.com,lamp,,web,2026-06-01T12:00:00Z,8000,0\n"
        "N\x00UL,d@example.com,lamp,,web,2026-06-01T12:00:00Z,8000,0\n"
        "N2,nul\x00@example.com,lamp,,web,2026-06-01T12:00:00Z,8000,0\n"
        "U1,e@example.com,lamp,,web,2026-06-01T12:00:00Z,８０００,0\n"
        "U2,f@example.com,lamp,,web,2026-06-01T12:00:00Z,+8000,0\n"
        "U3,g@example.com,lamp,,web,2026-06-01T12:00:00Z,8_000,0\n"
        f"{max_length_id},h@example.com,lamp,,web,2026-06-01T12:00:00Z,8000,0\n"
        "OK1,i@example.com,lamp,,web,2026-06-01T12:00:00Z,8000,0\n",
        encoding="utf-8",
    )
    expected_rejected = {
        "invalid_order_id": 4,
        "invalid_email": 1,
        "bad_total": 3,
    }

    summary = import_order_history(csv_path, rejects_path=rejects_path)
    assert summary.to_dict() == {
        "created": 2,
        "skippedExisting": 0,
        "rejected": expected_rejected,
    }
    assert set(HistoricalOrder.objects.values_list("order_id", flat=True)) == {
        "OK1",
        max_length_id,
    }

    with rejects_path.open("r", encoding="utf-8", newline="") as fh:
        reasons = [row["reason"] for row in csv.DictReader(fh)]
    assert {reason: reasons.count(reason) for reason in set(reasons)} == expected_rejected

    # DB check constraint also blocks empty order_id directly
    with pytest.raises(IntegrityError):
        with transaction.atomic():
            HistoricalOrder.objects.create(
                order_id="",
                email="x@example.com",
                sku="lamp",
                extra_code=None,
                channel="web",
                created_at=datetime(2026, 6, 1, 12, 0, 0, tzinfo=dt_timezone.utc),
                total_cents=8000,
                returned=False,
            )


@pytest.mark.django_db(transaction=True, serialized_rollback=True)
def test_concurrent_first_ever_trainings_serialize_without_crashing(tmp_path: Path):
    """Two concurrent first-ever trainings on an empty ModelVersion table both succeed cleanly."""
    import_order_history(ORDER_HISTORY_CSV, rejects_path=tmp_path / "rej.csv")
    assert ModelVersion.objects.count() == 0

    artifacts_dir = tmp_path / "artifacts"
    barrier = threading.Barrier(2)
    versions: list[str] = []
    errors: list[BaseException] = []
    lock = threading.Lock()

    def worker() -> None:
        try:
            connections.close_all()
            barrier.wait(timeout=10)
            result = train_return_model(min_auc=0.60, artifacts_dir=artifacts_dir)
            with lock:
                versions.append(result.model_version.version)
        except BaseException as exc:  # pragma: no cover - surfaced by assertion below
            with lock:
                errors.append(exc)
        finally:
            connections.close_all()

    t1 = threading.Thread(target=worker)
    t2 = threading.Thread(target=worker)
    t1.start()
    t2.start()
    t1.join(timeout=20)
    t2.join(timeout=20)

    assert not t1.is_alive() and not t2.is_alive()
    assert errors == [], f"Unexpected concurrent training errors: {errors!r}"
    assert len(versions) == 2
    assert versions[0] != versions[1]
    assert ModelVersion.objects.count() == 2
    assert ModelVersion.objects.filter(is_active=True).count() == 1


@pytest.mark.django_db
def test_streaming_training_and_pipeline_bundle_metadata_validation(tmp_path: Path):
    """Verify SQL-windowed streaming training, out-of-core Pipeline, and artifact schema/version validation."""
    import joblib
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline

    from shop.ml.loader import LoadedModelArtifact

    import_order_history(ORDER_HISTORY_CSV, rejects_path=tmp_path / "rej.csv")
    artifacts_dir = tmp_path / "artifacts"

    # 1. Standard path persists versioned bundle with Pipeline + feature schema + library versions
    res_mem = train_return_model(min_auc=0.60, artifacts_dir=artifacts_dir, stream_batch_size=30)
    assert res_mem.activated is True
    raw_bundle = joblib.load(res_mem.model_version.artifact_path)
    assert raw_bundle["format_version"] == 1
    assert isinstance(raw_bundle["pipeline"], Pipeline)
    assert raw_bundle["feature_names"] == list(FEATURE_NAMES)
    assert set(raw_bundle["library_versions"].keys()) == {
        "python",
        "scikit_learn",
        "numpy",
        "joblib",
    }

    loaded = load_model_for_version(res_mem.model_version, artifacts_dir=artifacts_dir)
    assert isinstance(loaded, LoadedModelArtifact)
    assert loaded.feature_names == FEATURE_NAMES

    # 2. Out-of-core streaming path (triggered when total_rows > max_in_memory_rows) fits & serves Pipeline
    res_stream = train_return_model(
        min_auc=0.0,
        artifacts_dir=artifacts_dir,
        stream_batch_size=25,
        max_in_memory_rows=50,
    )
    assert res_stream.activated is True
    stream_bundle = joblib.load(res_stream.model_version.artifact_path)
    assert isinstance(stream_bundle["pipeline"], Pipeline)
    assert list(stream_bundle["pipeline"].named_steps.keys()) == ["scaler", "classifier"]
    assert stream_bundle["feature_names"] == list(FEATURE_NAMES)

    client = Client(enforce_csrf_checks=True)
    pred_resp = client.post(
        "/api/predictions/return-risk",
        data=json.dumps(
            {
                "email": "jon@example.com",
                "sku": "stool",
                "extraCode": "cushion",
                "channel": "app",
                "createdAt": "2026-07-01T18:00:00Z",
            }
        ),
        content_type="application/json",
    )
    assert pred_resp.status_code == 200
    assert pred_resp.json()["modelVersion"] == res_stream.model_version.version

    # 3. Loader rejects bare estimators, feature schema drift, missing metadata, and incompatible major versions
    bad_artifacts = [
        ("bare", LogisticRegression()),
        ("bad_schema", {**raw_bundle, "feature_names": ["wrong_col"]}),
        ("missing_libs", {k: v for k, v in raw_bundle.items() if k != "library_versions"}),
        (
            "bad_major",
            {
                **raw_bundle,
                "library_versions": {**raw_bundle["library_versions"], "scikit_learn": "99.0.0"},
            },
        ),
    ]
    for slug, payload in bad_artifacts:
        bad_path = artifacts_dir / f"bad_{slug}.joblib"
        joblib.dump(payload, bad_path)
        mv = ModelVersion(version=f"v-{slug}", metrics={}, artifact_path=str(bad_path), is_active=False)
        with pytest.raises(ModelLoadError):
            load_model_for_version(mv, artifacts_dir=artifacts_dir)


@pytest.mark.django_db
def test_rejects_csv_download_endpoint_overwrite_and_path_safety(tmp_path: Path, settings):
    """GET /api/history/rejects streams rejects.csv, reflects atomic overwrites, and blocks traversal."""
    rejects_file = settings.MODEL_ARTIFACTS_DIR / "rejects.csv"
    settings.REJECTS_CSV_PATH = rejects_file
    client = Client(enforce_csrf_checks=True)

    # 1. Missing file -> 404 not_found
    missing_resp = client.get("/api/history/rejects")
    assert missing_resp.status_code == 404
    assert missing_resp.json() == {"error": "not_found"}

    # 2. Import writes rejects.csv to REJECTS_CSV_PATH; endpoint streams exact CSV
    call_command("import_history", str(ORDER_HISTORY_CSV), stdout=StringIO())
    assert rejects_file.is_file()

    resp1 = client.get("/api/history/rejects")
    assert resp1.status_code == 200
    assert resp1["Content-Type"] == "text/csv; charset=utf-8"
    assert 'filename="rejects.csv"' in resp1["Content-Disposition"]
    assert resp1["X-Content-Type-Options"] == "nosniff"
    body1 = b"".join(resp1.streaming_content).decode("utf-8")
    rows1 = list(csv.DictReader(StringIO(body1)))
    assert len(rows1) == 11

    # Trailing slash also works without redirect
    resp1_slash = client.get("/api/history/rejects/")
    assert resp1_slash.status_code == 200
    b"".join(resp1_slash.streaming_content)

    # 3. Re-running import with a different CSV atomically overrides existing rejects.csv
    second_csv = tmp_path / "second.csv"
    second_csv.write_text(
        "order_id,email,sku,extra_code,channel,created_at,total_cents,returned\n"
        "Z1,bad-email,lamp,,web,2026-06-01T12:00:00Z,8000,0\n",
        encoding="utf-8",
    )
    call_command("import_history", str(second_csv), stdout=StringIO())

    resp2 = client.get("/api/history/rejects")
    assert resp2.status_code == 200
    body2 = b"".join(resp2.streaming_content).decode("utf-8")
    rows2 = list(csv.DictReader(StringIO(body2)))
    assert len(rows2) == 1
    assert rows2[0]["order_id"] == "Z1"
    assert rows2[0]["reason"] == "invalid_email"

    # 4. Path outside allowed roots is rejected with 404
    settings.REJECTS_CSV_PATH = Path("/etc/passwd")
    escape_resp = client.get("/api/history/rejects")
    assert escape_resp.status_code == 404
    assert escape_resp.json() == {"error": "not_found"}
