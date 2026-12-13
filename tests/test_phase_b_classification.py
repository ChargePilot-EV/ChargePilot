"""Regression tests for Phase B: Ticket Classification Reliability & Input Validation."""

import pytest

from app import create_app
from classifier import (
    TicketClassifier,
    evaluate_classifier,
    train_and_save_model,
    validate_issue_description,
)
from database import init_db, list_tickets
from severity import assign_priority


def test_stratified_evaluation_and_zero_duplicates():
    ev = evaluate_classifier()
    assert ev["num_samples"] == 225
    assert len(ev["classes"]) == 9
    assert all(cnt == 25 for cnt in ev["class_counts"].values())
    assert ev["duplicate_check"]["exact_duplicates"] == 0
    assert ev["duplicate_check"]["near_duplicate_count"] == 0
    assert ev["accuracy"] >= 0.85
    assert ev["macro_f1"] >= 0.85
    assert ev["weighted_f1"] >= 0.85
    assert len(ev["confusion_matrix"]) == 9
    assert "top_confused_pairs" in ev


def test_input_quality_validation_and_classifier_behavior(tmp_path):
    model_path = str(tmp_path / "clf_b.joblib")
    train_and_save_model(model_path=model_path)
    clf = TicketClassifier(model_path=model_path)

    for bad in ["", "   ", "hi", "help", "help me", "test"]:
        v = validate_issue_description(bad)
        assert v["is_valid"] is False
        pred = clf.predict(bad)
        assert pred["category"] == "Insufficient Input"
        assert pred["needs_more_info"] is True
        assert pred["confidence"] == 0.0

    p_pay = clf.predict("My payment was deducted but charging never started")
    assert p_pay["needs_more_info"] is False
    assert p_pay["category"] == "Payment Failure"

    p_auth = clf.predict("RFID authentication failed")
    assert p_auth["needs_more_info"] is False
    assert p_auth["category"] == "Authentication Failure"


def test_flask_submit_rejects_meaningless_inputs_without_creating_tickets(tmp_path):
    db_path = str(tmp_path / "phase_b.db")
    clf_path = str(tmp_path / "clf_b.joblib")
    init_db(db_path=db_path)
    train_and_save_model(model_path=clf_path)

    app = create_app(
        {
            "TESTING": True,
            "DATABASE_PATH": db_path,
            "MODEL_PATH": clf_path,
        }
    )
    client = app.test_client()

    # Meaningless inputs must return 400 and create 0 tickets
    for bad_desc in ["hi", "help", "help me"]:
        resp = client.post(
            "/submit-ticket",
            data={
                "driver_name": "Test Driver",
                "email": "driver@evdriver.in",
                "charger_id": "CHG-BLR-101",
                "session_id": "SES-9001",
                "payment_tx_id": "TXN-5001",
                "issue_description": bad_desc,
            },
        )
        assert resp.status_code == 400
    assert len(list_tickets(db_path=db_path)) == 0

    # Valid input creates ticket normally
    ok_resp = client.post(
        "/submit-ticket",
        data={
            "driver_name": "Test Driver",
            "email": "driver@evdriver.in",
            "charger_id": "CHG-BLR-101",
            "session_id": "SES-9001",
            "payment_tx_id": "TXN-5001",
            "issue_description": "My payment was deducted but charging never started",
        },
        follow_redirects=False,
    )
    assert ok_resp.status_code == 302
    assert len(list_tickets(db_path=db_path)) == 1


def test_severity_verification_all_levels():
    # P1: payment-energy mismatch
    assert assign_priority(
        "Paid 500", "Payment Failure", {"payment_energy_mismatch": True}
    )["priority"] == "P1"

    # P2: Authentication Failure
    assert assign_priority(
        "RFID authentication failed", "Authentication Failure", {"evidence_sufficient": True}
    )["priority"] == "P2"

    # P3: Slow Charging & Low Confidence & Insufficient Evidence
    assert assign_priority(
        "Charging slow", "Slow Charging", {"evidence_sufficient": True}
    )["priority"] == "P3"
    assert assign_priority(
        "Unclear message", "General EV Support", {"evidence_sufficient": True}, classification_confidence=0.20
    )["priority"] == "P3"
    assert assign_priority(
        "Unclear message", "Payment Failure", {"evidence_sufficient": False}
    )["priority"] == "P3"

    # P4: General EV Support with adequate confidence and sufficient evidence
    assert assign_priority(
        "Where can I download my monthly GST invoice?",
        "General EV Support",
        {"evidence_sufficient": True},
        classification_confidence=0.80,
    )["priority"] == "P4"
