"""Phase O end-to-end reliability, integration contract, and reproducibility tests."""

import os
import sys

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from action_engine import process_operator_decision
from agents import ChargePilotOrchestrator
from app import create_app
from audit import get_ticket_audit_trail
from database import create_ticket, get_dashboard_metrics, get_ticket_details, init_db
from diagnostics import fetch_ocpp_charger_logs
from integrations.interfaces import (
    ActionExecutor,
    OCPPConnector,
    PaymentGatewayProvider,
    SessionTelemetryProvider,
    get_provider_bundle,
)


def test_integration_contracts_and_safe_failure_modes(tmp_path):
    """Verify Protocol conformance, empty IDs, malformed JSON, and ActionExecutor safety."""
    db_path = str(tmp_path / "contracts.db")
    init_db(db_path=db_path)

    with pytest.raises(NotImplementedError):
        get_provider_bundle("live_ocpp")

    bundle = get_provider_bundle("simulated", db_path=db_path)
    assert isinstance(bundle.ocpp, OCPPConnector)
    assert isinstance(bundle.sessions, SessionTelemetryProvider)
    assert isinstance(bundle.payments, PaymentGatewayProvider)
    assert isinstance(bundle.actions, ActionExecutor)

    # Empty IDs fail safely
    assert bundle.ocpp.get_charger_status("")["found"] is False
    assert bundle.sessions.get_session_telemetry("   ")["found"] is False
    assert bundle.payments.get_payment_record("")["found"] is False

    # Malformed JSON fixture fails safely without crashing
    bad_json = tmp_path / "corrupt.json"
    bad_json.write_text("{not valid json", encoding="utf-8")
    res = fetch_ocpp_charger_logs("CHG-BLR-101", ocpp_path=str(bad_json))
    assert res["found"] is False

    # Invalid action_id rejected
    with pytest.raises(ValueError):
        bundle.actions.execute_decision(0, "Approve", "Operator")

    # Informational (requires_approval=0) action cannot be approved/rejected
    orch = ChargePilotOrchestrator(db_path=db_path)
    tid = create_ticket(
        "Rohan", "rohan@ev.in", "CHG-PUN-505", "SES-9005", "TXN-5005",
        "Where can I download my GST tax invoice for my completed session?", db_path=db_path
    )
    det = orch.process_ticket(tid)
    info_act = [a for a in det["actions"] if not a["requires_approval"]][0]
    with pytest.raises(ValueError):
        bundle.actions.execute_decision(info_act["id"], "Approve", "Operator")


def test_end_to_end_workflows_agents_idempotency_and_metrics(tmp_path):
    """Verify full E2E ticket workflows, 5-agent sequence, OptimizationAgent, and dashboard KPIs."""
    db_path = str(tmp_path / "e2e_full.db")
    init_db(db_path=db_path)
    orch = ChargePilotOrchestrator(db_path=db_path)

    scenarios = [
        # Payment Failure (P1, Pending Approval)
        ("Aarav", "a@ev.in", "CHG-BLR-101", "SES-9001", "TXN-5001",
         "My UPI payment of Rs 500 was deducted at CHG-BLR-101 but 0 kWh was delivered."),
        # Charger Offline (P2)
        ("Priya", "p@ev.in", "CHG-DEL-204", "SES-9002", "TXN-5002",
         "Charger at Connaught Place Metro is completely offline and OCPP heartbeat is down."),
        # Authentication / RFID Failure
        ("Kabir", "k@ev.in", "CHG-HYD-412", "SES-9004", "TXN-5004",
         "RFID card authentication failed with invalid IdTag error on the charger screen."),
        # Cross-source ID mismatch (evidence_sufficient=False -> Escalated)
        ("Zoya", "z@ev.in", "CHG-BLR-101", "SES-9005", "TXN-5003",
         "Session failed and payment status looks wrong."),
    ]

    tids = []
    for args in scenarios:
        tid = create_ticket(*args, db_path=db_path)
        det = orch.process_ticket(tid)
        tids.append(tid)
        trace_agents = [step["agent"] for step in det["resolution"]["agent_trace"]]
        assert trace_agents == [
            "DiagnosisAgent",
            "RetrievalAgent",
            "ResolutionAgent",
            "ValidationAgent",
            "EscalationAgent",
        ]
        trail = get_ticket_audit_trail(tid, db_path=db_path)
        assert any(e["event_type"] == "OPTIMIZATION_RECOMMENDED" for e in trail)

    # Scenario 1: Approve refund + reject reset with idempotency check
    det0 = get_ticket_details(tids[0], db_path=db_path)
    assert det0["priority"] == "P1"
    assert det0["status"] == "Pending Approval"
    ref_id = [a["id"] for a in det0["actions"] if a["action_type"] == "RECOMMEND_REFUND"][0]
    rst_id = [a["id"] for a in det0["actions"] if a["action_type"] == "RECOMMEND_CHARGER_RESET"][0]

    process_operator_decision(ref_id, "Approve", "Lead", "Verified", db_path=db_path, idempotency_key="idem-1")
    # Repeated approval must be idempotent (no duplicate ACTION_APPROVED audit log)
    process_operator_decision(ref_id, "Approve", "Lead", "Repeated", db_path=db_path, idempotency_key="idem-1")
    process_operator_decision(rst_id, "Reject", "Lead", "Not needed", db_path=db_path)

    det0_after = get_ticket_details(tids[0], db_path=db_path)
    assert det0_after["status"] == "Resolved"
    trail0 = get_ticket_audit_trail(tids[0], db_path=db_path)
    approved_events = [e for e in trail0 if e["event_type"] == "ACTION_APPROVED"]
    assert len(approved_events) == 1
    assert approved_events[0]["metadata"].get("idempotency_key") == "idem-1"

    # Cross-source mismatch must escalate
    det3 = get_ticket_details(tids[3], db_path=db_path)
    assert bool(det3["escalated"]) is True
    assert det3["status"] == "Escalated"

    # Dashboard metrics match actual DB counts
    metrics = get_dashboard_metrics(db_path=db_path)
    assert metrics["total_tickets"] == 4
    assert metrics["resolved_tickets"] >= 1
    assert metrics["escalated_tickets"] >= 1
    assert metrics["p1_tickets"] >= 1


def test_fresh_install_reproducibility_without_existing_db(tmp_path):
    """Verify a fresh app initialization works cleanly on an empty temporary SQLite DB."""
    fresh_db = str(tmp_path / "fresh_install.db")
    app = create_app(
        {
            "TESTING": False,
            "DATABASE_PATH": fresh_db,
            "SEED_DEMO_TICKETS": True,
            "AUTH_ENABLED": True,
        }
    )
    client = app.test_client()
    assert client.get("/healthz").status_code == 200
    assert client.get("/readyz").status_code == 200
    assert client.get("/").status_code == 200
    assert client.get("/login").status_code == 200
    metrics = get_dashboard_metrics(db_path=fresh_db)
    assert metrics["total_tickets"] == 3
