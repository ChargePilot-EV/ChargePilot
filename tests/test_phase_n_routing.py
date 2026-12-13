"""Phase N tests for confidence-aware classification, calibration metrics, and safe routing."""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from agents import ChargePilotOrchestrator, EscalationAgent
from audit import get_ticket_audit_trail
from classifier import TicketClassifier, classify_confidence_band, evaluate_classifier
from database import create_ticket, init_db
from severity import assign_priority


def test_confidence_band_thresholds_and_invalid_inputs():
    """Verify High / Medium / Low bands, ambiguous margins, and missing/invalid confidence handling."""
    hi = classify_confidence_band(0.72, margin=0.35)
    assert hi["confidence_band"] == "High"
    assert hi["human_review_required"] is False

    med = classify_confidence_band(0.45, margin=0.20)
    assert med["confidence_band"] == "Medium"
    assert med["human_review_required"] is False

    low_conf = classify_confidence_band(0.28, margin=0.15)
    assert low_conf["confidence_band"] == "Low"
    assert low_conf["human_review_required"] is True

    ambiguous = classify_confidence_band(0.60, margin=0.04)
    assert ambiguous["confidence_band"] == "Low"
    assert ambiguous["human_review_required"] is True
    assert "margin" in ambiguous["routing_reason"].lower()

    for bad in (None, "not-a-float", float("nan"), -0.2, 1.5):
        res = classify_confidence_band(bad, margin=0.2)
        assert res["confidence_band"] == "Low"
        assert res["human_review_required"] is True


def test_multiclass_calibration_and_uncertainty_intervals():
    """Verify multiclass Brier, log loss, reliability bins, per-class calibration, and Wilson CI."""
    ev = evaluate_classifier()
    assert 0.0 <= ev["multiclass_brier_score"] <= 2.0
    assert ev["log_loss"] > 0.0
    assert len(ev["reliability_bins"]) == 5
    assert len(ev["per_class_calibration"]) == 9
    assert len(ev["accuracy_ci_95"]) == 2
    assert ev["accuracy_ci_95"][0] < ev["accuracy"] < ev["accuracy_ci_95"][1]
    assert "n=25" in ev["uncertainty_interval_note"]


def test_ambiguous_prediction_routes_to_human_review_without_breaking_severity(tmp_path):
    """Verify low/ambiguous classification triggers EscalationAgent human review while preserving P1-P4 rules."""
    db_path = str(tmp_path / "phase_n_routing.db")
    init_db(db_path=db_path)

    # Low-confidence classification with healthy 3/3 diagnostics still triggers human review
    esc_agent = EscalationAgent()
    esc = esc_agent.run(
        diagnostic_result={"evidence_sufficient": True, "sources_found": 3, "ocpp_error_code": "NoError"},
        validation={"combined_confidence": 0.85},
        priority="P3",
        issue_description="Charger stopped working suddenly.",
        classification={
            "category": "General EV Support",
            "confidence": 0.22,
            "confidence_band": "Low",
            "human_review_required": True,
            "routing_reason": "Low classifier confidence (0.22 < 0.35); human review required.",
        },
    )
    assert esc["escalated"] is True
    assert "human review" in esc["escalation_reason"].lower()

    # Severity rules remain diagnostic-driven (P1 payment mismatch cannot be downgraded by confidence)
    sev_p1 = assign_priority(
        issue_description="Payment deducted but 0 kWh delivered",
        category="Payment Failure",
        diagnostic_result={"evidence_sufficient": True, "payment_energy_mismatch": True},
        classification_confidence=0.20,
    )
    assert sev_p1["priority"] == "P1"

    # End-to-end orchestrator records confidence_band & routing_reason in audit trail
    orchestrator = ChargePilotOrchestrator(db_path=db_path)
    tid = create_ticket(
        driver_name="Neha Kapoor",
        email="neha@evdriver.in",
        charger_id="CHG-BLR-999",
        session_id="SES-9999",
        payment_tx_id="TXN-9999",
        issue_description="The charger stopped working suddenly and I need help checking what happened.",
        db_path=db_path,
    )
    details = orchestrator.process_ticket(tid)
    assert bool(details["escalated"]) is True
    trail = get_ticket_audit_trail(tid, db_path=db_path)
    clf_events = [e for e in trail if e["event_type"] == "TICKET_CLASSIFIED"]
    assert len(clf_events) == 1
    meta = clf_events[0]["metadata"]
    assert meta["confidence_band"] == "Low"
    assert meta["human_review_required"] is True
    assert meta["confidence_is_calibrated"] is False
    assert "routing_reason" in meta

    # Classifier predict exposes confidence_is_calibrated=False and routing fields
    clf = TicketClassifier()
    pred = clf.predict("Charger screen is completely blank and OCPP heartbeat is offline")
    assert pred["confidence_is_calibrated"] is False
    assert pred["confidence_band"] in {"High", "Medium", "Low"}
    assert "routing_reason" in pred
