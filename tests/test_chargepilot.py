"""Comprehensive unit and integration tests for ChargePilot EV Ticket Resolution Agent."""

import os
import pytest

from action_engine import process_operator_decision
from agents import ChargePilotOrchestrator, ValidationAgent
from app import create_app
from classifier import TicketClassifier, train_and_save_model
from database import create_ticket, get_ticket_details, init_db
from diagnostics import run_multi_source_diagnostics
from retrieval import KnowledgeBaseRetriever
from severity import assign_priority


@pytest.fixture
def temp_env(tmp_path):
    """Provide isolated SQLite DB and trained ML model paths for each test."""
    db_path = str(tmp_path / "test_chargepilot.db")
    model_path = str(tmp_path / "test_classifier.joblib")
    init_db(db_path=db_path)
    train_and_save_model(model_path=model_path)
    return {"db_path": db_path, "model_path": model_path}


def test_database_init_and_ticket_creation(temp_env):
    db_path = temp_env["db_path"]
    ticket_id = create_ticket(
        driver_name="Ananya Rao",
        email="ananya@evdriver.in",
        charger_id="CHG-BLR-101",
        session_id="SES-9001",
        payment_tx_id="TXN-5001",
        issue_description="Charger faulted and did not start charging after payment.",
        db_path=db_path,
    )
    assert ticket_id.startswith("CP-")
    details = get_ticket_details(ticket_id, db_path=db_path)
    assert details is not None
    assert details["driver_name"] == "Ananya Rao"
    assert details["charger_id"] == "CHG-BLR-101"
    assert details["status"] == "Open"


def test_ml_ticket_classification(temp_env):
    clf = TicketClassifier(model_path=temp_env["model_path"])
    assert os.path.exists(temp_env["model_path"])

    res_pay = clf.predict("Paid Rs 500 via UPI but the charger never started and delivered 0 kWh")
    assert res_pay["category"] == "Payment Failure"
    assert 0.0 < res_pay["confidence"] <= 1.0

    res_slow = clf.predict("Using 60 kW DC fast charger but getting only 11 kW slow charging speed")
    assert res_slow["category"] == "Slow Charging"

    res_off = clf.predict("Station screen is black and charger shows offline in the mobile app")
    assert res_off["category"] == "Charger Offline"


def test_priority_assignment_rules():
    p1 = assign_priority(
        "Paid Rs 500 but got 0 kWh",
        "Payment Failure",
        {"payment_energy_mismatch": True, "ocpp_status": "Faulted", "session_status": "Failed"},
    )
    assert p1["priority"] == "P1"

    p2 = assign_priority("Connector gun is jammed", "Connector or Charging Failure", {})
    assert p2["priority"] == "P2"

    p3 = assign_priority("Charging speed throttled to 10 kW", "Slow Charging", {})
    assert p3["priority"] == "P3"

    p4 = assign_priority("How do I download my GST invoice?", "General EV Support", {})
    assert p4["priority"] == "P4"


def test_diagnostic_engine_mismatch_and_insufficient():
    diag_a = run_multi_source_diagnostics("CHG-BLR-101", "SES-9001", "TXN-5001")
    assert diag_a["evidence_sufficient"] is True
    assert diag_a["payment_energy_mismatch"] is True
    assert diag_a["payment_amount_inr"] == 500.0
    assert diag_a["energy_delivered_kwh"] == 0.0
    assert diag_a["ocpp_status"] == "Faulted"
    assert diag_a["session_status"] == "Failed"

    diag_b = run_multi_source_diagnostics("CHG-UNKNOWN-999", "SES-UNKNOWN", "TXN-UNKNOWN")
    assert diag_b["evidence_sufficient"] is False
    assert diag_b["sources_found"] == 0


def test_knowledge_retrieval():
    retriever = KnowledgeBaseRetriever()
    articles = retriever.retrieve("payment captured 500 0 kwh charging not started refund", top_k=3)
    assert len(articles) == 3
    assert all(0.0 <= a["similarity"] <= 1.0 for a in articles)
    titles = " ".join(a["title"] for a in articles).lower()
    assert "payment" in titles or "refund" in titles


def test_validation_confidence_formula():
    agent = ValidationAgent()
    res = agent.run(diagnosis_confidence=0.90, retrieval_similarity=0.50, resolution_completeness=0.80)
    expected = round(0.40 * 0.90 + 0.40 * 0.50 + 0.20 * 0.80, 4)
    assert res["combined_confidence"] == expected
    assert "heuristic" in res["validation_explanation"].lower()


def test_scenario_a_critical_payment_failure(temp_env):
    """
    Scenario A:
    Payment captured: INR 500, Energy delivered: 0 kWh, Session: Failed, Charger: Faulted.
    """
    db_path = temp_env["db_path"]
    clf = TicketClassifier(model_path=temp_env["model_path"])
    orchestrator = ChargePilotOrchestrator(classifier=clf, db_path=db_path)

    ticket_id = create_ticket(
        driver_name="Karthik Nair",
        email="karthik@evdriver.in",
        charger_id="CHG-BLR-101",
        session_id="SES-9001",
        payment_tx_id="TXN-5001",
        issue_description="Paid Rs 500 via UPI, charger faulted and delivered 0 kWh.",
        db_path=db_path,
    )
    details = orchestrator.process_ticket(ticket_id)

    assert details["priority"] == "P1"
    assert details["diagnostic"]["payment_energy_mismatch"] == 1
    assert len(details["resolution"]["agent_trace"]) == 5
    assert any(
        "payment" in a["title"].lower() or "refund" in a["title"].lower()
        for a in details["resolution"]["retrieved_articles"]
    )

    refund_actions = [a for a in details["actions"] if a["action_type"] == "RECOMMEND_REFUND"]
    assert len(refund_actions) == 1
    assert refund_actions[0]["is_simulated"] == 1
    assert refund_actions[0]["requires_approval"] == 1
    assert refund_actions[0]["approval_status"] == "Pending"

    # Human operator approves the simulated refund
    updated_action = process_operator_decision(
        action_id=refund_actions[0]["id"],
        decision="Approve",
        operator_name="Test Operator",
        note="Verified mismatch, simulated refund approved.",
        db_path=db_path,
    )
    assert updated_action["approval_status"] == "Approved"

    after = get_ticket_details(ticket_id, db_path=db_path)
    event_types = [log["event_type"] for log in after["audit_logs"]]
    assert "TICKET_SUBMITTED" in event_types
    assert "DIAGNOSTICS_COMPLETED" in event_types
    assert "ACTION_RECOMMENDED" in event_types
    assert "ACTION_APPROVED" in event_types


def test_scenario_b_insufficient_diagnostic_evidence(temp_env):
    """
    Scenario B:
    Charger, session, and payment records are unavailable/unverifiable.
    """
    db_path = temp_env["db_path"]
    clf = TicketClassifier(model_path=temp_env["model_path"])
    orchestrator = ChargePilotOrchestrator(classifier=clf, db_path=db_path)

    ticket_id = create_ticket(
        driver_name="Meera Iyer",
        email="meera@evdriver.in",
        charger_id="CHG-UNKNOWN-999",
        session_id="SES-UNKNOWN-000",
        payment_tx_id="TXN-UNKNOWN-000",
        issue_description="Charging failed at an unknown station and payment is unclear.",
        db_path=db_path,
    )
    details = orchestrator.process_ticket(ticket_id)

    assert details["diagnostic"]["evidence_sufficient"] == 0
    assert "insufficient" in details["resolution"]["root_cause"].lower()
    assert details["escalated"] == 1
    assert details["status"] == "Escalated"
    assert "insufficient" in details["escalation_reason"].lower()

    event_types = [log["event_type"] for log in details["audit_logs"]]
    assert "TICKET_ESCALATED" in event_types


def test_flask_end_to_end_routes(temp_env):
    app = create_app(
        {
            "TESTING": True,
            "DATABASE_PATH": temp_env["db_path"],
            "MODEL_PATH": temp_env["model_path"],
            "WTF_CSRF_ENABLED": False,
        }
    )
    client = app.test_client()

    # Intake page loads
    resp = client.get("/")
    assert resp.status_code == 200
    assert b"ChargePilot" in resp.data

    # Submit Scenario A via POST form
    post_resp = client.post(
        "/submit-ticket",
        data={
            "driver_name": "Karthik Nair",
            "email": "karthik@evdriver.in",
            "charger_id": "CHG-BLR-101",
            "session_id": "SES-9001",
            "payment_tx_id": "TXN-5001",
            "issue_description": "Paid 500 INR via UPI but charger faulted with 0 kWh.",
        },
        follow_redirects=True,
    )
    assert post_resp.status_code == 200
    assert b"Ticket Submitted" in post_resp.data
    assert b"P1" in post_resp.data

    # Dashboard & API metrics reflect the submitted ticket
    dash_resp = client.get("/dashboard")
    assert dash_resp.status_code == 200

    metrics_resp = client.get("/api/metrics")
    assert metrics_resp.status_code == 200
    metrics_json = metrics_resp.get_json()
    assert metrics_json["total_tickets"] == 1
    assert metrics_json["priority_distribution"]["P1"] == 1
