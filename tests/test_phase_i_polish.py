"""Phase I regression tests: confirmation UX, dashboard queue parity, datalist, favicon, and model caching."""

import re
from datetime import datetime, timedelta, timezone

import joblib

import acn_ml
from acn_ingestion import import_acn_dataset
from app import create_app
from auth import clear_rate_limit_state, create_operator
from config import Config
from database import get_connection


def _extract_csrf(html_text: str) -> str:
    m = re.search(r'name="csrf_token"\s+value="([^"]+)"', html_text)
    if not m:
        m = re.search(r'<meta\s+name="csrf-token"\s+content="([^"]+)"', html_text)
    assert m, "CSRF token not found"
    return m.group(1)


def test_confirmation_hides_operator_links_for_public_drivers_and_shows_when_authenticated(tmp_path):
    clear_rate_limit_state()
    db_path = str(tmp_path / "conf_ux.db")
    app = create_app(
        {
            "TESTING": True,
            "DATABASE_PATH": db_path,
            "AUTH_ENABLED": True,
            "WTF_CSRF_ENABLED": True,
        }
    )
    create_operator("conf_ops", "ConfOps!123", role="Operator", db_path=db_path)

    pub_client = app.test_client()
    csrf = _extract_csrf(pub_client.get("/").get_data(as_text=True))
    sub = pub_client.post(
        "/submit-ticket",
        data={
            "csrf_token": csrf,
            "driver_name": "Karthik Nair",
            "email": "karthik.nair@evdriver.in",
            "charger_id": "CHG-BLR-101",
            "session_id": "SES-9001",
            "payment_tx_id": "TXN-5001",
            "issue_description": "Paid Rs 500 via UPI, charger showed EVCommunicationError and delivered 0 kWh.",
        },
        follow_redirects=False,
    )
    conf_url = sub.headers["Location"]
    pub_conf = pub_client.get(conf_url)
    assert pub_conf.status_code == 200
    pub_html = pub_conf.get_data(as_text=True)
    assert "Operator Sign In" in pub_html
    assert "Inspect Full Agent Trace" not in pub_html
    assert "Open Operator Dashboard" not in pub_html

    # Authenticated operator sees full operator links on confirmation
    op_client = app.test_client()
    l_csrf = _extract_csrf(op_client.get("/login").get_data(as_text=True))
    assert (
        op_client.post(
            "/login",
            data={"csrf_token": l_csrf, "username": "conf_ops", "password": "ConfOps!123"},
        ).status_code
        == 302
    )
    op_conf = op_client.get(conf_url)
    op_html = op_conf.get_data(as_text=True)
    assert "Inspect Full Agent Trace" in op_html
    assert "Open Operator Dashboard" in op_html


def test_dashboard_date_range_csv_export_datalist_and_favicon(tmp_path):
    clear_rate_limit_state()
    db_path = str(tmp_path / "dash_polish.db")
    app = create_app(
        {
            "TESTING": True,
            "DATABASE_PATH": db_path,
            "AUTH_ENABLED": True,
            "WTF_CSRF_ENABLED": True,
        }
    )
    create_operator("dash_ops", "DashOps!123", role="Operator", db_path=db_path)
    import_acn_dataset(Config.ACN_SAMPLE_PATH, dataset_name="Sample", is_synthetic_sample=False, db_path=db_path)

    client = app.test_client()
    # Favicon returns 200 SVG
    fav = client.get("/favicon.ico")
    assert fav.status_code == 200
    assert "image/svg+xml" in fav.content_type

    # Submit recent ticket and age a second ticket to 10 days ago
    t_csrf = _extract_csrf(client.get("/").get_data(as_text=True))
    r1 = client.post(
        "/submit-ticket",
        data={
            "csrf_token": t_csrf,
            "driver_name": "Recent Driver",
            "email": "recent@evdriver.in",
            "charger_id": "CHG-BLR-101",
            "session_id": "SES-9001",
            "payment_tx_id": "TXN-5001",
            "issue_description": "Paid Rs 500 via UPI, charger showed EVCommunicationError and delivered 0 kWh.",
        },
        follow_redirects=False,
    )
    recent_tid = r1.headers["Location"].split("/")[-1]
    r2 = client.post(
        "/submit-ticket",
        data={
            "csrf_token": t_csrf,
            "driver_name": "Old Driver",
            "email": "old@evdriver.in",
            "charger_id": "CHG-DEL-204",
            "session_id": "SES-9002",
            "payment_tx_id": "TXN-5002",
            "issue_description": "Charger at metro station is completely offline and unresponsive.",
        },
        follow_redirects=False,
    )
    old_tid = r2.headers["Location"].split("/")[-1]

    old_ts = (datetime.now(timezone.utc) - timedelta(days=10)).strftime("%Y-%m-%d %H:%M:%S UTC")
    conn = get_connection(db_path)
    conn.execute("UPDATE tickets SET created_at = ? WHERE ticket_id = ?", (old_ts, old_tid))
    conn.commit()
    conn.close()

    # Log in as Operator
    l_csrf = _extract_csrf(client.get("/login").get_data(as_text=True))
    assert (
        client.post(
            "/login",
            data={"csrf_token": l_csrf, "username": "dash_ops", "password": "DashOps!123"},
        ).status_code
        == 302
    )

    dash = client.get("/dashboard?date_range=24h")
    assert dash.status_code == 200
    dash_html = dash.get_data(as_text=True)
    queue_html = dash_html.split("Ticket Activity &amp; Resolution Queue")[1].split("Recent Audit Log")[0]
    assert recent_tid in queue_html
    assert old_tid not in queue_html
    assert "dashboardExportCsvBtn" in dash_html
    assert "date_range=24h" in dash_html
    assert '<datalist id="acnStationList">' in dash_html
    datalist_section = dash_html.split('<datalist id="acnStationList">')[1].split("</datalist>")[0]
    assert "<option value=" in datalist_section

    # Unknown station & unknown user fallback still succeeds via API
    api_csrf = _extract_csrf(dash_html)
    pred_resp = client.post(
        "/acn/predict-kwh",
        json={
            "connection_hour": 9,
            "day_of_week": 2,
            "month": 5,
            "station_id": "UNKNOWN-STATION-999",
            "user_id": "UNKNOWN-USER-999",
        },
        headers={"X-CSRFToken": api_csrf},
    )
    assert pred_resp.status_code == 200
    pred_json = pred_resp.get_json()
    assert pred_json["predicted_kwh"] >= 0.0
    assert pred_json["used_unknown_user_fallback"] is True


def test_kwh_model_caching_and_reset(monkeypatch):
    acn_ml.clear_kwh_model_cache()
    load_calls = {"count": 0}
    real_load = joblib.load

    def _counting_load(path):
        load_calls["count"] += 1
        return real_load(path)

    monkeypatch.setattr(acn_ml.joblib, "load", _counting_load)

    res1 = acn_ml.predict_session_kwh(8, 1, 1, "2-39-139-28", "000000489")
    res2 = acn_ml.predict_session_kwh(14, 3, 6, "2-39-139-28", None)
    assert res1["predicted_kwh"] >= 0.0
    assert res2["predicted_kwh"] >= 0.0
    assert load_calls["count"] == 1

    acn_ml.clear_kwh_model_cache()
    acn_ml.predict_session_kwh(10, 2, 4, "2-39-139-28", None)
    assert load_calls["count"] == 2
