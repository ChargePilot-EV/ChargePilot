"""Phase F independent security audit & penetration-style regression tests."""

import re

from app import create_app
from auth import (
    clear_rate_limit_state,
    create_operator,
    is_safe_redirect_url,
    list_operators,
    set_operator_active,
    update_operator_role,
)
from database import get_connection


def _extract_csrf(html_text: str) -> str:
    m = re.search(r'name="csrf_token"\s+value="([^"]+)"', html_text)
    if not m:
        m = re.search(r'<meta\s+name="csrf-token"\s+content="([^"]+)"', html_text)
    assert m, "CSRF token missing"
    return m.group(1)


def _setup_app(tmp_path):
    db_path = str(tmp_path / "phase_f.db")
    app = create_app(
        {
            "TESTING": True,
            "DATABASE_PATH": db_path,
            "AUTH_ENABLED": True,
            "WTF_CSRF_ENABLED": True,
            "LOGIN_RATE_LIMIT_MAX_ATTEMPTS": 5,
            "LOGIN_RATE_LIMIT_WINDOW_SECONDS": 300,
        }
    )
    return app, db_path


def _login(client, username: str, password: str, next_url: str = ""):
    url = "/login" + (f"?next={next_url}" if next_url else "")
    page = client.get(url)
    token = _extract_csrf(page.get_data(as_text=True))
    data = {"csrf_token": token, "username": username, "password": password}
    if next_url:
        data["next"] = next_url
    return client.post("/login", data=data, follow_redirects=False)


def test_open_redirect_vectors_blocked(tmp_path):
    clear_rate_limit_state()
    app, db_path = _setup_app(tmp_path)
    create_operator("ops_redir", "StrongPass!123", role="Operator", db_path=db_path)

    bad_targets = [
        "https://evil.com/phish",
        "//evil.com",
        "///evil.com",
        "\\evil.com",
        "/\tevil.com",
        "/dashboard\r\nLocation: https://evil.com",
    ]
    for target in bad_targets:
        assert is_safe_redirect_url(target) is False
        client = app.test_client()
        resp = _login(client, "ops_redir", "StrongPass!123", next_url=target)
        assert resp.status_code == 302
        assert resp.headers["Location"].endswith("/dashboard")

    assert is_safe_redirect_url("/tickets?priority=P1") is True


def test_per_ip_password_spraying_rate_limited(tmp_path):
    clear_rate_limit_state()
    app, db_path = _setup_app(tmp_path)
    create_operator("target_admin", "AdminPass!123", role="Admin", db_path=db_path)
    client = app.test_client()

    # 15 distinct usernames from same IP (max_attempts * 3 = 15)
    for i in range(15):
        r = _login(client, f"spray_user_{i}", "WrongPass123")
        assert r.status_code == 401

    # 16th attempt even on a valid username from same IP must be blocked (429)
    blocked = _login(client, "target_admin", "AdminPass!123")
    assert blocked.status_code == 429


def test_live_role_demotion_and_deactivation_invalidate_access(tmp_path):
    clear_rate_limit_state()
    app, db_path = _setup_app(tmp_path)
    op = create_operator("ops_demote", "OpsPass!123", role="Operator", db_path=db_path)

    # Create a ticket publicly
    pub = app.test_client()
    t_tok = _extract_csrf(pub.get("/").get_data(as_text=True))
    sub = pub.post(
        "/submit-ticket",
        data={
            "csrf_token": t_tok,
            "driver_name": "Karthik Nair",
            "email": "karthik.nair@evdriver.in",
            "charger_id": "CHG-BLR-101",
            "session_id": "SES-9001",
            "payment_tx_id": "TXN-5001",
            "issue_description": "Paid Rs 500 via UPI, charger showed EVCommunicationError and delivered 0 kWh.",
        },
        follow_redirects=False,
    )
    tid = sub.headers["Location"].split("/")[-1]
    conn = get_connection(db_path)
    aid = conn.execute(
        "SELECT id FROM actions WHERE ticket_id = ? AND requires_approval = 1 LIMIT 1", (tid,)
    ).fetchone()["id"]
    conn.close()

    client = app.test_client()
    assert _login(client, "ops_demote", "OpsPass!123").status_code == 302
    csrf = _extract_csrf(client.get(f"/tickets/{tid}").get_data(as_text=True))

    # Demote Operator -> Viewer while session is active
    update_operator_role(op["id"], "Viewer", db_path=db_path)
    demoted_resp = client.post(
        f"/actions/{aid}/decision",
        data={"csrf_token": csrf, "decision": "Approve"},
    )
    assert demoted_resp.status_code == 403

    # Deactivate account while session is active -> session cleared, redirected to /login
    set_operator_active(op["id"], False, db_path=db_path)
    deact_resp = client.get("/dashboard", follow_redirects=False)
    assert deact_resp.status_code == 302
    assert "/login" in deact_resp.headers["Location"]


def test_nonexistent_ticket_status_security_headers_and_sqli_xss(tmp_path):
    clear_rate_limit_state()
    app, db_path = _setup_app(tmp_path)
    create_operator("ops_sec", "OpsPass!123", role="Operator", db_path=db_path)

    # Cookie security flags
    assert app.config["SESSION_COOKIE_HTTPONLY"] is True
    assert app.config["SESSION_COOKIE_SAMESITE"] == "Lax"

    # Submit ticket with XSS payload in driver_name
    pub = app.test_client()
    t_tok = _extract_csrf(pub.get("/").get_data(as_text=True))
    sub = pub.post(
        "/submit-ticket",
        data={
            "csrf_token": t_tok,
            "driver_name": "<script>alert('xss')</script>",
            "email": "xss@evdriver.in",
            "charger_id": "CHG-BLR-101",
            "session_id": "SES-9001",
            "payment_tx_id": "TXN-5001",
            "issue_description": "Paid Rs 500 via UPI, charger showed EVCommunicationError and delivered 0 kWh.",
        },
        follow_redirects=False,
    )
    tid = sub.headers["Location"].split("/")[-1]

    client = app.test_client()
    assert _login(client, "ops_sec", "OpsPass!123").status_code == 302

    # Security headers & no-store cache-control on /dashboard
    dash = client.get("/dashboard")
    assert dash.status_code == 200
    assert dash.headers.get("X-Content-Type-Options") == "nosniff"
    assert dash.headers.get("X-Frame-Options") == "DENY"
    assert dash.headers.get("Referrer-Policy") == "strict-origin-when-cross-origin"
    assert "no-store" in (dash.headers.get("Cache-Control") or "")
    assert "escapeHtml" in dash.get_data(as_text=True)

    # XSS escaped in HTML
    det = client.get(f"/tickets/{tid}")
    det_html = det.get_data(as_text=True)
    assert "<script>alert('xss')</script>" not in det_html
    assert "&lt;script&gt;alert(&#39;xss&#39;)&lt;/script&gt;" in det_html

    # SQL injection payload in search returns 200 with 0 matching rows
    sqli = client.get("/tickets?search=' OR '1'='1")
    assert sqli.status_code == 200
    assert "No tickets match the selected filters." in sqli.get_data(as_text=True)

    # Non-existent ticket_id status update must not raise 500 IntegrityError
    csrf = _extract_csrf(det_html)
    missing_status = client.post(
        "/tickets/CP-DOES-NOT-EXIST/status",
        data={"csrf_token": csrf, "status": "Resolved"},
        follow_redirects=False,
    )
    assert missing_status.status_code == 302

    # Operator listing never exposes password_hash
    ops = list_operators(db_path=db_path)
    assert ops and "password_hash" not in ops[0]


def test_error_handlers_404_and_json_api_format(tmp_path):
    clear_rate_limit_state()
    app, _ = _setup_app(tmp_path)
    client = app.test_client()

    html_404 = client.get("/nonexistent-route-xyz")
    assert html_404.status_code == 404
    assert "404 Not Found" in html_404.get_data(as_text=True)

    api_404 = client.get("/api/nonexistent-endpoint")
    assert api_404.status_code == 404
    assert api_404.get_json() == {"error": "Resource not found."}

