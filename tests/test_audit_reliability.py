"""Reliability, security, DST, rollback, and validation regression tests."""

import json
import sqlite3
import pytest

import acn_ingestion
from acn_analytics import _to_local_datetime, get_acn_analytics
from acn_ingestion import import_acn_dataset, parse_acn_timestamp
from app import create_app
from classifier import train_and_save_model
from database import get_connection, init_db


@pytest.fixture
def audit_env(tmp_path):
    db_path = str(tmp_path / "audit.db")
    clf_path = str(tmp_path / "clf.joblib")
    kwh_model_path = str(tmp_path / "missing_kwh.joblib")
    kwh_metrics_path = str(tmp_path / "missing_metrics.json")
    init_db(db_path=db_path)
    train_and_save_model(model_path=clf_path)
    return {
        "db_path": db_path,
        "clf_path": clf_path,
        "kwh_model_path": kwh_model_path,
        "kwh_metrics_path": kwh_metrics_path,
        "tmp_path": tmp_path,
    }


def test_predict_kwh_rejects_out_of_range_and_missing_model(audit_env):
    app = create_app(
        {
            "TESTING": True,
            "DATABASE_PATH": audit_env["db_path"],
            "MODEL_PATH": audit_env["clf_path"],
            "KWH_MODEL_PATH": audit_env["kwh_model_path"],
            "KWH_METRICS_PATH": audit_env["kwh_metrics_path"],
        }
    )
    client = app.test_client()

    # Out-of-range hour, day_of_week, month -> 400
    for bad_payload in [
        {"connection_hour": 25, "day_of_week": 1, "month": 1, "station_id": "S1"},
        {"connection_hour": 8, "day_of_week": -1, "month": 1, "station_id": "S1"},
        {"connection_hour": 8, "day_of_week": 1, "month": 13, "station_id": "S1"},
        {"connection_hour": 8, "day_of_week": 1, "month": 1, "station_id": ""},
    ]:
        r = client.post("/acn/predict-kwh", json=bad_payload)
        assert r.status_code == 400

    # Valid params when model file is missing -> 503
    r_missing = client.post(
        "/acn/predict-kwh",
        json={"connection_hour": 8, "day_of_week": 1, "month": 1, "station_id": "S1"},
    )
    assert r_missing.status_code == 503


def test_timezone_dst_transitions():
    # Winter (Jan 15, 2024): PST is UTC-8 -> 16:00 UTC == 08:00 PST
    dt_winter = parse_acn_timestamp("2024-01-15T16:00:00Z")
    local_winter = _to_local_datetime(dt_winter, "America/Los_Angeles")
    assert local_winter.hour == 8

    # Summer (Jul 15, 2024): PDT is UTC-7 -> 16:00 UTC == 09:00 PDT
    dt_summer = parse_acn_timestamp("2024-07-15T16:00:00Z")
    local_summer = _to_local_datetime(dt_summer, "America/Los_Angeles")
    assert local_summer.hour == 9


def test_transaction_rollback_on_failed_import(audit_env, monkeypatch):
    db_path = audit_env["db_path"]
    real_get_conn = acn_ingestion.get_connection

    class FailingConnWrapper:
        def __init__(self, inner):
            self._inner = inner

        def execute(self, *args, **kwargs):
            return self._inner.execute(*args, **kwargs)

        def executemany(self, *args, **kwargs):
            raise sqlite3.OperationalError("Simulated disk/constraint failure")

        def commit(self):
            return self._inner.commit()

        def rollback(self):
            return self._inner.rollback()

        def close(self):
            return self._inner.close()

    monkeypatch.setattr(
        acn_ingestion, "get_connection", lambda p=None: FailingConnWrapper(real_get_conn(p))
    )

    with pytest.raises(sqlite3.OperationalError):
        import_acn_dataset("data/acn_sessions_sample.json", db_path=db_path)

    # Verify import metadata row was rolled back cleanly
    conn = get_connection(db_path)
    try:
        imp_cnt = conn.execute("SELECT COUNT(*) FROM acn_dataset_imports").fetchone()[0]
        ses_cnt = conn.execute("SELECT COUNT(*) FROM acn_sessions").fetchone()[0]
    finally:
        conn.close()
    assert imp_cnt == 0
    assert ses_cnt == 0


def test_analytics_cache_invalidation_on_new_import(audit_env):
    db_path = audit_env["db_path"]
    f1 = audit_env["tmp_path"] / "b1.json"
    f1.write_text(
        json.dumps(
            {
                "_items": [
                    {
                        "sessionID": "CACHE-1",
                        "stationID": "ST-1",
                        "connectionTime": "2024-01-10T16:00:00Z",
                        "kWhDelivered": 10.0,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    import_acn_dataset(str(f1), is_synthetic_sample=False, db_path=db_path)
    a1 = get_acn_analytics(db_path=db_path)
    assert a1["overview"]["total_sessions"] == 1
    assert a1["overview"]["total_kwh"] == 10.0

    # Second import must invalidate cache automatically
    f2 = audit_env["tmp_path"] / "b2.json"
    f2.write_text(
        json.dumps(
            {
                "_items": [
                    {
                        "sessionID": "CACHE-2",
                        "stationID": "ST-1",
                        "connectionTime": "2024-01-11T16:00:00Z",
                        "kWhDelivered": 15.0,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    import_acn_dataset(str(f2), is_synthetic_sample=False, db_path=db_path)
    a2 = get_acn_analytics(db_path=db_path)
    assert a2["overview"]["total_sessions"] == 2
    assert a2["overview"]["total_kwh"] == 25.0
