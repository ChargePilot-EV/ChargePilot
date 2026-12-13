"""Phase K tests for Intelligent EV Charging Optimization & Decision Intelligence."""

import os
import sys

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from acn_ingestion import import_acn_dataset
from agents import ChargePilotOrchestrator, OptimizationAgent
from app import create_app
from audit import get_ticket_audit_trail
from auth import create_operator
from charging_optimizer import clear_optimizer_cache, recommend_charging_plan
from config import Config
from database import create_ticket, init_db


def test_optimizer_scoring_ranking_determinism_and_tariff(tmp_path):
    """Verify deterministic scoring, ranking, utilization, no-tariff, and no-live-availability claims."""
    db_path = str(tmp_path / "opt_test.db")
    init_db(db_path=db_path)
    clear_optimizer_cache()

    import_acn_dataset(
        file_path=Config.ACN_SAMPLE_PATH,
        dataset_name="SYNTHETIC SAMPLE DATA (Test)",
        is_synthetic_sample=True,
        db_path=db_path,
    )
    clear_optimizer_cache()

    plan_a = recommend_charging_plan(
        connection_hour=9,
        day_of_week=1,
        month=3,
        top_k=4,
        db_path=db_path,
        model_path=Config.KWH_MODEL_PATH,
    )
    plan_b = recommend_charging_plan(
        connection_hour=9,
        day_of_week=1,
        month=3,
        top_k=4,
        db_path=db_path,
        model_path=Config.KWH_MODEL_PATH,
    )

    assert plan_a == plan_b  # Deterministic outputs
    assert plan_a["has_historical_data"] is True
    assert plan_a["data_basis"] == "synthetic_fallback"
    assert plan_a["live_availability_verified"] is False
    assert plan_a["tariff_configured"] is False
    assert plan_a["configured_tariff_per_kwh"] is None

    primary = plan_a["primary_recommendation"]
    assert primary["estimated_cost"] is None
    assert 0.0 <= primary["recommendation_confidence"] <= 1.0
    assert primary["historical_utilization_pct"] is not None
    assert primary["expected_congestion_level"] in {"Low", "Moderate", "High"}
    assert "not connected" in plan_a["live_disclaimer"].lower()
    assert len(plan_a["candidates"]) >= 2

    # Scores should be sorted descending
    scores = [c["score"] for c in plan_a["candidates"]]
    assert scores == sorted(scores, reverse=True)

    # Configured tariff should compute estimated_cost cleanly
    plan_tariff = recommend_charging_plan(
        connection_hour=9,
        day_of_week=1,
        month=3,
        tariff_per_kwh=12.5,
        weights={"congestion": 0.6, "utilization": 0.4},
        db_path=db_path,
        model_path=Config.KWH_MODEL_PATH,
    )
    assert plan_tariff["tariff_configured"] is True
    assert plan_tariff["primary_recommendation"]["estimated_cost"] == round(
        plan_tariff["primary_recommendation"]["predicted_kwh"] * 12.5, 2
    )


def test_optimizer_empty_db_missing_station_and_invalid_inputs(tmp_path):
    """Verify graceful empty-DB fallback, unseen station note, and strict input validation."""
    db_path = str(tmp_path / "empty_opt.db")
    init_db(db_path=db_path)
    clear_optimizer_cache()

    empty_plan = recommend_charging_plan(
        connection_hour=14,
        day_of_week=2,
        month=6,
        station_id="UNKNOWN-ST-999",
        db_path=db_path,
        model_path=Config.KWH_MODEL_PATH,
    )
    assert empty_plan["has_historical_data"] is False
    assert empty_plan["data_basis"] == "no_historical_data"
    assert empty_plan["live_availability_verified"] is False
    assert empty_plan["primary_recommendation"]["estimated_cost"] is None
    assert empty_plan["primary_recommendation"]["recommendation_confidence"] == 0.25

    with pytest.raises(ValueError):
        recommend_charging_plan(connection_hour=25, db_path=db_path)
    with pytest.raises(ValueError):
        recommend_charging_plan(day_of_week=9, db_path=db_path)
    with pytest.raises(ValueError):
        recommend_charging_plan(tariff_per_kwh=-5.0, db_path=db_path)
    with pytest.raises(ValueError):
        recommend_charging_plan(weights={"congestion": -1.0}, db_path=db_path)


def test_optimization_agent_and_audit_trail(tmp_path):
    """Verify OptimizationAgent integrates with ChargePilotOrchestrator and logs advisory audit event."""
    db_path = str(tmp_path / "agent_opt.db")
    init_db(db_path=db_path)
    clear_optimizer_cache()

    orchestrator = ChargePilotOrchestrator(db_path=db_path)
    tid = create_ticket(
        driver_name="Karan Mehta",
        email="karan@evdriver.in",
        charger_id="CHG-DEL-204",
        session_id="SES-9002",
        payment_tx_id="TXN-5002",
        issue_description="Charger at Connaught Place Metro is offline and will not start.",
        db_path=db_path,
    )
    details = orchestrator.process_ticket(tid)
    assert len(details["resolution"]["agent_trace"]) == 5

    trail = get_ticket_audit_trail(tid, db_path=db_path)
    opt_events = [e for e in trail if e["event_type"] == "OPTIMIZATION_RECOMMENDED"]
    assert len(opt_events) == 1
    assert opt_events[0]["actor"] == "OptimizationAgent"
    assert opt_events[0]["metadata"]["advisory_only"] is True
    assert opt_events[0]["metadata"]["auto_executed"] is False
    assert opt_events[0]["metadata"]["live_availability_verified"] is False

    # Direct agent call never auto-executes actions
    agent = OptimizationAgent(db_path=db_path)
    res = agent.run(
        ticket_data={"charger_id": "CHG-DEL-204"},
        diagnostic_result={"ocpp_status": "Unavailable"},
        classification={"category": "Charger Offline"},
    )
    assert res["advisory_only"] is True
    assert res["auto_executed"] is False
    assert res["requires_human_approval"] is True


def test_optimize_charging_api_rbac_csrf_and_validation(tmp_path):
    """Verify /api/optimize-charging enforces login, CSRF on POST, and input validation."""
    db_path = str(tmp_path / "api_opt.db")
    init_db(db_path=db_path)
    clear_optimizer_cache()
    create_operator("viewer1", "ViewerPass123!", role="Viewer", db_path=db_path)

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

    # Unauthenticated blocked
    unauth_get = client.get("/api/optimize-charging")
    assert unauth_get.status_code == 401

    # Login as Viewer
    login_page = client.get("/login").get_data(as_text=True)
    import re
    m = re.search(r'name="csrf_token"[^>]*value="([^"]+)"', login_page)
    assert m is not None
    csrf_token = m.group(1)

    login_resp = client.post(
        "/login",
        data={"username": "viewer1", "password": "ViewerPass123!", "csrf_token": csrf_token},
        follow_redirects=False,
    )
    assert login_resp.status_code in (302, 303)

    # POST without CSRF rejected
    no_csrf = client.post("/api/optimize-charging", json={"connection_hour": 10})
    assert no_csrf.status_code == 400

    # Extract fresh CSRF from dashboard
    dash_html = client.get("/dashboard").get_data(as_text=True)
    m2 = re.search(r'name="csrf-token"\s+content="([^"]+)"', dash_html)
    assert m2 is not None
    dash_csrf = m2.group(1)
    assert "Intelligent Charging Optimization" in dash_html

    # Valid POST succeeds
    ok_resp = client.post(
        "/api/optimize-charging",
        json={"connection_hour": 10, "day_of_week": 2, "month": 4, "tariff_per_kwh": 10.0},
        headers={"X-CSRFToken": dash_csrf},
    )
    assert ok_resp.status_code == 200
    body = ok_resp.get_json()
    assert body["live_availability_verified"] is False
    assert body["tariff_configured"] is True

    # Invalid POST rejected cleanly with 400
    bad_resp = client.post(
        "/api/optimize-charging",
        json={"connection_hour": 99},
        headers={"X-CSRFToken": dash_csrf},
    )
    assert bad_resp.status_code == 400
    assert "error" in bad_resp.get_json()
