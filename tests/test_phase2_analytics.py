"""Automated tests for Phase 2: ML kWh prediction and deep idle-time analytics."""

import json
import os
import pytest

from acn_idle_analytics import get_deep_idle_analytics
from acn_ingestion import import_acn_dataset
from acn_ml import (
    FORBIDDEN_FUTURE_COLUMNS,
    chronological_split,
    extract_ml_dataset,
    predict_session_kwh,
    train_and_evaluate_kwh_models,
)
from app import create_app
from classifier import train_and_save_model
from database import init_db


@pytest.fixture
def phase2_env(tmp_path):
    """Isolated DB, ticket model, and kWh predictor paths."""
    db_path = str(tmp_path / "phase2.db")
    clf_path = str(tmp_path / "clf.joblib")
    kwh_model_path = str(tmp_path / "kwh_predictor.joblib")
    kwh_metrics_path = str(tmp_path / "model_metrics.json")
    init_db(db_path=db_path)
    train_and_save_model(model_path=clf_path)
    return {
        "db_path": db_path,
        "clf_path": clf_path,
        "kwh_model_path": kwh_model_path,
        "kwh_metrics_path": kwh_metrics_path,
        "tmp_path": tmp_path,
    }


def _seed_real_and_synthetic(env):
    db_path = env["db_path"]
    # Import 12 synthetic sample sessions (must be excluded from Phase 2 real-only ML/idle)
    import_acn_dataset(
        "data/acn_sessions_sample.json",
        dataset_name="SYNTHETIC SAMPLE DATA",
        is_synthetic_sample=True,
        db_path=db_path,
    )

    # Create 30 chronological real-marked sessions with varied hours, stations, users, and idle edge cases
    items = []
    for i in range(30):
        day = 1 + (i % 25)
        hour_utc = 15 + (i % 5)
        # Include some missing userIDs, some missing doneChargingTime, and one negative idle edge case
        uid = f"U-{i % 4}" if i % 5 != 0 else None
        done_time = f"2024-01-{day:02d}T{hour_utc + 1:02d}:00:00Z"
        disc_time = f"2024-01-{day:02d}T{hour_utc + 2 + (i % 3):02d}:00:00Z"
        if i == 3:
            done_time = None  # missing doneChargingTime -> excluded from idle
        if i == 7:
            # negative idle (done > disconnect) -> excluded from idle
            done_time = f"2024-01-{day:02d}T{hour_utc + 4:02d}:00:00Z"

        items.append(
            {
                "sessionID": f"P2-REAL-{i:03d}",
                "stationID": f"ST-{i % 3}",
                "spaceID": f"SP-{i % 3}",
                "userID": uid,
                "connectionTime": f"2024-01-{day:02d}T{hour_utc:02d}:00:00Z",
                "doneChargingTime": done_time,
                "disconnectTime": disc_time,
                "kWhDelivered": round(5.0 + (i % 6) * 2.5 + (i % 3), 2),
                "timezone": "America/Los_Angeles",
            }
        )

    real_file = env["tmp_path"] / "real_p2.json"
    real_file.write_text(json.dumps({"_items": items}), encoding="utf-8")
    import_acn_dataset(
        str(real_file),
        dataset_name="Caltech ACN-Data",
        is_synthetic_sample=False,
        db_path=db_path,
    )


def test_empty_database_phase2(phase2_env):
    idle = get_deep_idle_analytics(db_path=phase2_env["db_path"])
    assert idle["has_data"] is False
    assert idle["valid_idle_sessions"] == 0

    with pytest.raises(ValueError):
        train_and_evaluate_kwh_models(
            db_path=phase2_env["db_path"],
            model_path=phase2_env["kwh_model_path"],
            metrics_path=phase2_env["kwh_metrics_path"],
        )


def test_ml_chronological_split_no_leakage_and_four_models(phase2_env):
    _seed_real_and_synthetic(phase2_env)

    # Real data filtering: only 30 real records extracted (12 synthetic excluded)
    records = extract_ml_dataset(db_path=phase2_env["db_path"])
    assert len(records) == 30
    for rec in records:
        assert not (set(rec.keys()) & FORBIDDEN_FUTURE_COLUMNS)

    train_recs, test_recs = chronological_split(records, train_ratio=0.80)
    assert len(train_recs) == 24
    assert len(test_recs) == 6
    assert train_recs[-1]["connection_time"] <= test_recs[0]["connection_time"]

    summary = train_and_evaluate_kwh_models(
        db_path=phase2_env["db_path"],
        model_path=phase2_env["kwh_model_path"],
        metrics_path=phase2_env["kwh_metrics_path"],
    )
    assert os.path.exists(phase2_env["kwh_model_path"])
    assert os.path.exists(phase2_env["kwh_metrics_path"])
    assert summary["total_real_sessions"] == 30

    model_names = {m["model"] for m in summary["models_with_user_id"]}
    assert {
        "DummyRegressor",
        "LinearRegression",
        "RandomForestRegressor",
        "GradientBoostingRegressor",
    }.issubset(model_names)
    for m in summary["models_with_user_id"] + summary["models_without_user_id"]:
        assert m["mae"] >= 0.0
        assert m["rmse"] >= 0.0
        assert "r2" in m

    # Unseen station & unseen/null user prediction works safely
    pred_unseen = predict_session_kwh(
        connection_hour=9,
        day_of_week=2,
        month=1,
        station_id="UNSEEN-STATION-99",
        user_id=None,
        model_path=phase2_env["kwh_model_path"],
    )
    assert pred_unseen["predicted_kwh"] >= 0.0
    assert pred_unseen["inputs"]["user_id"] == "UNKNOWN"


def test_deep_idle_analytics_and_edge_cases(phase2_env):
    _seed_real_and_synthetic(phase2_env)
    idle = get_deep_idle_analytics(db_path=phase2_env["db_path"])

    assert idle["has_data"] is True
    assert idle["total_real_sessions"] == 30
    # 2 sessions excluded (index 3 missing doneChargingTime, index 7 negative idle)
    assert idle["valid_idle_sessions"] == 28
    assert idle["excluded_sessions"] == 2
    assert sum(idle["idle_distribution"].values()) == 28
    assert 0.0 <= idle["active_vs_idle"]["avg_idle_ratio"] <= 1.0
    assert len(idle["station_congestion"]) == 3
    assert len(idle["hourly_idle"]) == 24
    assert idle["user_comparison"]["known_users"]["valid_sessions"] > 0
    assert idle["user_comparison"]["anonymous_users"]["valid_sessions"] > 0


def test_phase2_flask_api_and_prediction_endpoint(phase2_env):
    _seed_real_and_synthetic(phase2_env)
    train_and_evaluate_kwh_models(
        db_path=phase2_env["db_path"],
        model_path=phase2_env["kwh_model_path"],
        metrics_path=phase2_env["kwh_metrics_path"],
    )

    app = create_app(
        {
            "TESTING": True,
            "DATABASE_PATH": phase2_env["db_path"],
            "MODEL_PATH": phase2_env["clf_path"],
            "KWH_MODEL_PATH": phase2_env["kwh_model_path"],
            "KWH_METRICS_PATH": phase2_env["kwh_metrics_path"],
        }
    )
    client = app.test_client()

    r_api = client.get("/api/acn-phase2")
    assert r_api.status_code == 200
    payload = r_api.get_json()
    assert payload["idle_analytics"]["valid_idle_sessions"] == 28
    assert payload["model_metrics"]["total_real_sessions"] == 30

    r_pred = client.post(
        "/acn/predict-kwh",
        json={
            "connection_hour": 8,
            "day_of_week": 1,
            "month": 1,
            "station_id": "ST-0",
            "user_id": "UNSEEN-USER",
        },
    )
    assert r_pred.status_code == 200
    assert r_pred.get_json()["predicted_kwh"] >= 0.0

    r_dash = client.get("/dashboard")
    assert r_dash.status_code == 200
    assert b"PREDICTIVE ANALYTICS &amp; DEEP IDLE-TIME ANALYSIS" in r_dash.data
