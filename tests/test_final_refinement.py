"""Regression tests for final refinement: Scenarios A/B/C, filters, 6 KPIs, idempotency, dark CSS, chart ordering."""

import pytest

from action_engine import process_operator_decision
from agents import ChargePilotOrchestrator
from app import create_app
from classifier import TicketClassifier, train_and_save_model
from database import create_ticket, get_dashboard_metrics, get_ticket_details, init_db


@pytest.fixture
def ref_env(tmp_path):
    db_path = str(tmp_path / "ref.db")
    clf_path = str(tmp_path / "clf.joblib")
    init_db(db_path=db_path)
    train_and_save_model(model_path=clf_path)
    return {"db_path": db_path, "clf_path": clf_path}


def test_scenario_c_slow_charging_and_idempotent_orchestrator(ref_env):
    db_path = ref_env["db_path"]
    clf = TicketClassifier(model_path=ref_env["clf_path"])
    orch = ChargePilotOrchestrator(classifier=clf, db_path=db_path)

    tid = create_ticket(
        driver_name="Vikram Desai",
        email="vikram@evdriver.in",
        charger_id="CHG-MUM-309",
        session_id="SES-9003",
        payment_tx_id="TXN-5003",
        issue_description="Connected to a 60 kW DC fast charger at BKC Plaza, but charging speed dropped to 10 kW slow charging.",
        db_path=db_path,
    )
    details = orch.process_ticket(tid)
    assert details["category"] == "Slow Charging"
    assert details["priority"] == "P3"
    assert details["diagnostic"]["ocpp_error_code"] == "HighTemperature"
    assert len(details["resolution"]["agent_trace"]) == 5

    audit_cnt_first = len(details["audit_logs"])
    # Calling process_ticket a second time must NOT duplicate audit events
    details2 = orch.process_ticket(tid)
    assert len(details2["audit_logs"]) == audit_cnt_first


def test_six_kpis_approval_idempotency_and_filters(ref_env):
    db_path = ref_env["db_path"]
    app = create_app(
        {
            "TESTING": True,
            "DATABASE_PATH": db_path,
            "MODEL_PATH": ref_env["clf_path"],
        }
    )
    client = app.test_client()

    # Submit Scenario A (P1, Pending Approval with refund + reset), Scenario B (P3, Escalated), Scenario C (P3, In Review)
    client.post(
        "/submit-ticket",
        data={
            "driver_name": "Karthik Nair",
            "email": "karthik@evdriver.in",
            "charger_id": "CHG-BLR-101",
            "session_id": "SES-9001",
            "payment_tx_id": "TXN-5001",
            "issue_description": "Paid Rs 500 via UPI, charger faulted and delivered 0 kWh.",
        },
    )
    client.post(
        "/submit-ticket",
        data={
            "driver_name": "Meera Iyer",
            "email": "meera@evdriver.in",
            "charger_id": "CHG-UNKNOWN-999",
            "session_id": "SES-UNKNOWN-000",
            "payment_tx_id": "TXN-UNKNOWN-000",
            "issue_description": "Charging failed at an unknown station and payment is unclear.",
        },
    )
    client.post(
        "/submit-ticket",
        data={
            "driver_name": "Vikram Desai",
            "email": "vikram@evdriver.in",
            "charger_id": "CHG-MUM-309",
            "session_id": "SES-9003",
            "payment_tx_id": "TXN-5003",
            "issue_description": "Slow charging speed throttled to 10 kW on 60 kW DC fast charger.",
        },
    )

    m = get_dashboard_metrics(db_path=db_path)
    assert m["total_tickets"] == 3
    assert m["p1_tickets"] == 1
    assert m["escalated_tickets"] == 1
    assert m["pending_approval_tickets"] == 1
    assert m["open_tickets"] == 2  # Scenario A (Pending Approval) + Scenario C (In Review)

    # Approve refund and reject reset on Scenario A, verify idempotency on double-approve
    p1_ticket = [a for a in m["pending_approvals"] if a["action_type"] == "RECOMMEND_REFUND"][0]
    tid_a = p1_ticket["ticket_id"]
    refund_id = p1_ticket["id"]
    reset_id = [a for a in m["pending_approvals"] if a["action_type"] == "RECOMMEND_CHARGER_RESET"][0]["id"]

    process_operator_decision(refund_id, "Approve", "Lead", "OK", db_path=db_path)
    before_logs = len(get_ticket_details(tid_a, db_path=db_path)["audit_logs"])
    # Repeat approve should NOT add duplicate audit event
    process_operator_decision(refund_id, "Approve", "Lead", "OK", db_path=db_path)
    after_logs = len(get_ticket_details(tid_a, db_path=db_path)["audit_logs"])
    assert after_logs == before_logs

    # Reject reset
    process_operator_decision(reset_id, "Reject", "Lead", "Not needed", db_path=db_path)
    m_after = get_dashboard_metrics(db_path=db_path)
    assert m_after["pending_approval_tickets"] == 0

    # Test Ticket History & Dashboard filters individually and combined
    assert b"Karthik Nair" in client.get("/tickets?priority=P1").data
    assert b"Meera Iyer" not in client.get("/tickets?priority=P1").data
    assert b"Meera Iyer" in client.get("/tickets?status=Escalated").data
    assert b"Vikram Desai" in client.get("/tickets?search=CHG-MUM-309").data
    assert b"Karthik Nair" in client.get(f"/tickets?search={tid_a}").data
    assert b"No tickets match" in client.get("/tickets?search=DOES_NOT_EXIST_999").data
    assert b"Karthik Nair" in client.get("/dashboard?priority=P1&search=Karthik").data


def test_dark_table_css_and_chart_order_markers():
    with open("static/css/style.css", "r", encoding="utf-8") as f:
        css = f.read()
    assert "--bs-table-bg: transparent" in css

    with open("static/js/app.js", "r", encoding="utf-8") as f:
        js = f.read()
    assert '["0-5 kWh", "5-15 kWh", "15-30 kWh", "30+ kWh"]' in js
    assert '["0-30 min", "30-60 min", "60-120 min", "120-240 min", "240+ min"]' in js
