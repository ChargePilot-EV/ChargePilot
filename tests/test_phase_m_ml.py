"""Phase M tests for ML reliability, calibration, leakage-guarded userInputs, and evaluation."""

import json
import math
import os
import re
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from acn_ml import extract_user_input_ml_dataset, predict_session_kwh
from app import create_app
from auth import create_operator
from classifier import compare_classifier_models, evaluate_classifier
from config import Config
from database import init_db
from evaluate_models import run_full_evaluation


def test_classifier_calibration_and_overfitting_metrics():
    """Verify evaluate_classifier and compare_classifier_models report calibration and gap metrics."""
    ev = evaluate_classifier()
    assert ev["num_samples"] == 225
    assert set(ev["class_counts"].values()) == {25}
    assert ev["accuracy"] >= 0.88
    assert ev["train_accuracy"] >= ev["accuracy"]
    assert ev["overfitting_gap"] == round(ev["train_accuracy"] - ev["accuracy"], 4)
    assert 0.0 <= ev["oof_mean_confidence"] <= 1.0
    assert 0.0 <= ev["top1_brier_score"] <= 1.0
    assert 0.0 <= ev["expected_calibration_error"] <= 1.0

    comp = compare_classifier_models()
    assert len(comp) == 4
    for row in comp:
        assert "top1_brier_score" in row
        assert "expected_calibration_error" in row


def test_user_inputs_leakage_guard(tmp_path):
    """Verify userInputs[0] modified after doneChargingTime is excluded to prevent target leakage."""
    sample_json = tmp_path / "acn_leak_test.json"
    sample_json.write_text(
        json.dumps(
            {
                "_items": [
                    {
                        "sessionID": "S-CLEAN",
                        "stationID": "ST-1",
                        "connectionTime": "Tue, 01 Jan 2019 08:00:00 GMT",
                        "doneChargingTime": "Tue, 01 Jan 2019 10:00:00 GMT",
                        "kWhDelivered": 10.5,
                        "timezone": "America/Los_Angeles",
                        "userID": "101",
                        "userInputs": [
                            {
                                "kWhRequested": 12.0,
                                "milesRequested": 40,
                                "minutesAvailable": 180,
                                "modifiedAt": "Tue, 01 Jan 2019 08:02:00 GMT",
                            }
                        ],
                    },
                    {
                        "sessionID": "S-LEAKY",
                        "stationID": "ST-1",
                        "connectionTime": "Tue, 01 Jan 2019 08:00:00 GMT",
                        "doneChargingTime": "Tue, 01 Jan 2019 10:00:00 GMT",
                        "kWhDelivered": 15.0,
                        "timezone": "America/Los_Angeles",
                        "userID": "102",
                        "userInputs": [
                            {
                                "kWhRequested": 99.0,
                                "milesRequested": 300,
                                "minutesAvailable": 120,
                                "modifiedAt": "Tue, 01 Jan 2019 10:30:00 GMT",
                            }
                        ],
                    },
                ]
            }
        ),
        encoding="utf-8",
    )

    rows = extract_user_input_ml_dataset(json_path=str(sample_json))
    assert len(rows) == 2
    by_kwh = {r["kwh_delivered"]: r for r in rows}
    assert by_kwh[10.5]["kwh_requested"] == 12.0
    assert math.isnan(by_kwh[15.0]["kwh_requested"])


def test_request_aware_prediction_routing_and_api_validation(tmp_path):
    """Verify request_aware tier routing when kwh_requested is supplied and negative input rejection."""
    res_req = predict_session_kwh(
        connection_hour=9,
        day_of_week=1,
        month=2,
        station_id="2-39-139-28",
        user_id="UNSEEN-USER-XYZ",
        kwh_requested=14.0,
        model_path=Config.KWH_MODEL_PATH,
    )
    assert res_req["model_tier"] == "request_aware"
    assert res_req["include_user_id"] is False
    assert res_req["used_unknown_user_fallback"] is False
    assert res_req["predicted_kwh"] >= 0.0

    # API test on isolated DB
    db_path = str(tmp_path / "phase_m_api.db")
    init_db(db_path=db_path)
    create_operator("viewer_m", "ViewerPass123!", role="Viewer", db_path=db_path)
    app = create_app(
        {
            "TESTING": False,
            "DATABASE_PATH": db_path,
            "WTF_CSRF_ENABLED": True,
            "AUTH_ENABLED": True,
            "SEED_DEMO_TICKETS": False,
        }
    )
    client = app.test_client()
    login_html = client.get("/login").get_data(as_text=True)
    csrf_login = re.search(r'name="csrf_token"[^>]*value="([^"]+)"', login_html).group(1)
    client.post(
        "/login",
        data={"username": "viewer_m", "password": "ViewerPass123!", "csrf_token": csrf_login},
    )
    dash_html = client.get("/dashboard").get_data(as_text=True)
    dash_csrf = re.search(r'name="csrf-token"\s+content="([^"]+)"', dash_html).group(1)

    ok = client.post(
        "/acn/predict-kwh",
        json={"connection_hour": 9, "day_of_week": 1, "month": 2, "station_id": "2-39-139-28", "kwh_requested": 14.0},
        headers={"X-CSRFToken": dash_csrf},
    )
    assert ok.status_code == 200
    assert ok.get_json()["model_tier"] == "request_aware"

    bad = client.post(
        "/acn/predict-kwh",
        json={"connection_hour": 9, "day_of_week": 1, "month": 2, "station_id": "2-39-139-28", "kwh_requested": -3},
        headers={"X-CSRFToken": dash_csrf},
    )
    assert bad.status_code == 400


def test_reproducible_evaluation_runner():
    """Verify evaluate_models.run_full_evaluation returns structured classifier and kWh metrics."""
    report = run_full_evaluation(retrain_kwh=False)
    assert "ticket_classifier" in report
    assert "kwh_predictor" in report
    assert report["ticket_classifier"]["num_samples"] == 225
    assert "user_inputs_evaluation" in report["kwh_predictor"]
