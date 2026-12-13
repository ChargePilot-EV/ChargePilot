"""Regression tests for Phase A: ML Reliability Improvements."""

import json
import pytest

from acn_ingestion import import_acn_dataset
from acn_ml import predict_session_kwh, train_and_evaluate_kwh_models
from classifier import TicketClassifier, train_and_save_model
from config import Config
from database import init_db
from severity import assign_priority


def test_authentication_failure_category_and_priority(tmp_path):
    model_path = str(tmp_path / "clf_auth.joblib")
    summary = train_and_save_model(model_path=model_path)
    assert "Authentication Failure" in summary["classes"]
    assert "Authentication Failure" in Config.CATEGORIES
    assert summary["num_samples"] >= 135

    clf = TicketClassifier(model_path=model_path)
    pred = clf.predict("Authentication failure RFID card rejected at charger terminal")
    assert pred["category"] == "Authentication Failure"
    assert pred["confidence"] > 0.40

    prio = assign_priority(
        "Authentication failure RFID card rejected at charger terminal",
        pred["category"],
        {"evidence_sufficient": True, "ocpp_status": "Available"},
        classification_confidence=pred["confidence"],
    )
    assert prio["priority"] == "P2"


def test_low_confidence_classification_does_not_default_to_p4():
    prio = assign_priority(
        "hi",
        "General EV Support",
        {"evidence_sufficient": True, "ocpp_status": "Available"},
        classification_confidence=0.14,
    )
    assert prio["priority"] == "P3"
    assert "low ml classification confidence" in prio["reason"].lower()


def test_acn_ml_known_unseen_and_grouped_metrics(tmp_path):
    db_path = str(tmp_path / "ml_rel.db")
    kwh_model = str(tmp_path / "kwh.joblib")
    kwh_metrics = str(tmp_path / "metrics.json")
    init_db(db_path=db_path)

    items = []
    for i in range(40):
        month = 1 if i < 28 else 2
        day = (i + 1) if i < 28 else (i - 27)
        # First 32 sessions (train) use users U-0, U-1, U-2; last 5 (test) use U-NEW-35..39
        uid = f"U-{i % 3}" if i < 35 else f"U-NEW-{i}"
        items.append(
            {
                "sessionID": f"MLR-{i:03d}",
                "stationID": f"ST-{i % 3}",
                "spaceID": f"SP-{i % 3}",
                "userID": uid,
                "connectionTime": f"2024-{month:02d}-{day:02d}T16:00:00Z",
                "disconnectTime": f"2024-{month:02d}-{day:02d}T18:00:00Z",
                "kWhDelivered": 10.0 + (i % 4) * 3.0,
                "timezone": "America/Los_Angeles",
            }
        )

    f = tmp_path / "mlr.json"
    f.write_text(json.dumps({"_items": items}), encoding="utf-8")
    import_acn_dataset(str(f), is_synthetic_sample=False, db_path=db_path)

    summary = train_and_evaluate_kwh_models(
        db_path=db_path, model_path=kwh_model, metrics_path=kwh_metrics
    )
    assert "known_user_metrics" in summary
    assert "unseen_user_metrics" in summary
    assert "user_grouped_split" in summary
    assert summary["unseen_user_metrics"]["count"] == 5

    # Known user vs unseen user vs blank user prediction status
    r_known = predict_session_kwh(8, 1, 1, "ST-0", user_id="U-0", model_path=kwh_model)
    assert r_known["user_status"] == "known_user"
    assert r_known["used_unknown_user_fallback"] is False

    r_unseen = predict_session_kwh(8, 1, 1, "ST-0", user_id="BRAND-NEW-99", model_path=kwh_model)
    assert r_unseen["user_status"] == "unseen_user"
    assert r_unseen["used_unknown_user_fallback"] is True

    r_anon = predict_session_kwh(8, 1, 1, "ST-0", user_id=None, model_path=kwh_model)
    assert r_anon["user_status"] == "anonymous_unknown"
    assert r_anon["used_unknown_user_fallback"] is True
