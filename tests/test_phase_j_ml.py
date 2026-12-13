"""Phase J ML reliability, dual-model generalization routing, classifier comparison, and UI transparency tests."""

import re

import acn_ml
import classifier
from app import create_app
from auth import clear_rate_limit_state, create_operator
from severity import assign_priority


def _extract_csrf(html_text: str) -> str:
    m = re.search(r'name="csrf_token"\s+value="([^"]+)"', html_text)
    if not m:
        m = re.search(r'<meta\s+name="csrf-token"\s+content="([^"]+)"', html_text)
    assert m, "CSRF token not found"
    return m.group(1)


def test_dual_model_routing_and_metrics_integrity():
    acn_ml.clear_kwh_model_cache()
    metrics = acn_ml.load_kwh_metrics()
    assert metrics is not None
    assert "generalization_model" in metrics
    assert "returning_user_model" in metrics
    assert "user_grouped_models" in metrics
    assert metrics["generalization_model"]["include_user_id"] is False
    assert metrics["returning_user_model"]["include_user_id"] is True
    assert len(metrics["models_without_user_id"]) == 6
    assert len(metrics["user_grouped_models"]) == 6

    # Known user routes to returning_user model; unseen/anonymous routes to generalization model
    known_res = acn_ml.predict_session_kwh(8, 1, 1, "2-39-139-28", "000000489")
    assert known_res["user_status"] == "known_user"
    assert known_res["model_tier"] == "returning_user"
    assert known_res["include_user_id"] is True
    assert known_res["used_unknown_user_fallback"] is False
    assert "reliability_summary" in known_res

    unseen_res = acn_ml.predict_session_kwh(8, 1, 1, "2-39-139-28", "UNSEEN-USER-XYZ")
    assert unseen_res["user_status"] == "unseen_user"
    assert unseen_res["model_tier"] == "generalization"
    assert unseen_res["include_user_id"] is False
    assert unseen_res["used_unknown_user_fallback"] is True

    anon_res = acn_ml.predict_session_kwh(8, 1, 1, "UNKNOWN-STN-999", None)
    assert anon_res["user_status"] == "anonymous_unknown"
    assert anon_res["station_status"] == "unseen_station"
    assert anon_res["model_tier"] == "generalization"
    assert anon_res["include_user_id"] is False


def test_classifier_model_comparison_uncertainty_and_severity_guard():
    comp = classifier.compare_classifier_models()
    assert len(comp) == 4
    for row in comp:
        assert 0.0 <= row["accuracy"] <= 1.0
        assert 0.0 <= row["macro_f1"] <= 1.0
        assert 0.0 <= row["weighted_f1"] <= 1.0

    clf = classifier.TicketClassifier()
    pred = clf.predict("Where can I download my EV charging invoice for last week?")
    assert "confidence_margin" in pred
    assert "is_uncertain" in pred
    assert "uncertainty_note" in pred

    # Uncertain prediction must never silently default to P4
    sev = assign_priority(
        issue_description="General inquiry about charger bay availability",
        category="General EV Support",
        diagnostic_result={},
        classification_confidence=0.28,
    )
    assert sev["priority"] == "P3"


def test_predict_kwh_api_returns_model_tier_and_reliability(tmp_path):
    clear_rate_limit_state()
    db_path = str(tmp_path / "phase_j_api.db")
    app = create_app(
        {
            "TESTING": True,
            "DATABASE_PATH": db_path,
            "AUTH_ENABLED": True,
            "WTF_CSRF_ENABLED": True,
        }
    )
    create_operator("j_ops", "PhaseJOps!123", role="Operator", db_path=db_path)
    client = app.test_client()

    l_csrf = _extract_csrf(client.get("/login").get_data(as_text=True))
    assert (
        client.post(
            "/login",
            data={"csrf_token": l_csrf, "username": "j_ops", "password": "PhaseJOps!123"},
        ).status_code
        == 302
    )

    dash = client.get("/dashboard")
    dash_html = dash.get_data(as_text=True)
    assert "Returning-User Model" in dash_html
    assert "Generalization Model" in dash_html
    api_csrf = _extract_csrf(dash_html)

    r_unseen = client.post(
        "/acn/predict-kwh",
        json={
            "connection_hour": 9,
            "day_of_week": 1,
            "month": 3,
            "station_id": "2-39-139-28",
            "user_id": "",
        },
        headers={"X-CSRFToken": api_csrf},
    )
    assert r_unseen.status_code == 200
    payload = r_unseen.get_json()
    assert payload["model_tier"] == "generalization"
    assert payload["include_user_id"] is False
    assert "Generalization model without user_id memorization" in payload["reliability_summary"]
