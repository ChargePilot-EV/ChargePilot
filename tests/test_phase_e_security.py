"""Phase E security, authentication, RBAC, CSRF, rate-limiting, and migration tests."""

import re
import sqlite3
import time

from app import create_app
from auth import (
    clear_rate_limit_state,
    create_operator,
    list_security_events,
    set_operator_active,
)
from database import create_ticket, get_connection, init_db


def _extract_csrf(html_text: str) -> str:
    m = re.search(r'name="csrf_token"\s+value="([^"]+)"', html_text)
    if not m:
        m = re.search(r'<meta\s+name="csrf-token"\s+content="([^"]+)"', html_text)
    assert m, "CSRF token not found in HTML response"
    return m.group(1)


def _make_auth_app(tmp_path, extra_config=None):
    db_path = str(tmp_path / "phase_e.db")
    cfg = {
        "TESTING": True,
        "DATABASE_PATH": db_path,
        "AUTH_ENABLED": True,
        "WTF_CSRF_ENABLED": True,
        "LOGIN_RATE_LIMIT_MAX_ATTEMPTS": 5,
        "LOGIN_RATE_LIMIT_WINDOW_SECONDS": 300,
    }
    if extra_config:
        cfg.update(extra_config)
    app = create_app(cfg)
    return app, db_path


def _login(client, username: str, password: str):
    login_page = client.get("/login")
    token = _extract_csrf(login_page.get_data(as_text=True))
    return client.post(
        "/login",
        data={"csrf_token": token, "username": username, "password": password},
        follow_redirects=False,
    )


def test_unauthenticated_access_blocked_while_driver_intake_public(tmp_path):
    clear_rate_limit_state()
    app, _ = _make_auth_app(tmp_path)
    client = app.test_client()

    # Public intake & confirmation remain accessible
    intake_resp = client.get("/")
    assert intake_resp.status_code == 200
    csrf_token = _extract_csrf(intake_resp.get_data(as_text=True))

    submit_resp = client.post(
        "/submit-ticket",
        data={
            "csrf_token": csrf_token,
            "driver_name": "Karthik Nair",
            "email": "karthik.nair@evdriver.in",
            "charger_id": "CHG-BLR-101",
            "session_id": "SES-9001",
            "payment_tx_id": "TXN-5001",
            "issue_description": "Paid Rs 500 via UPI, charger showed EVCommunicationError and delivered 0 kWh.",
        },
        follow_redirects=False,
    )
    assert submit_resp.status_code == 302
    assert "/confirmation/CP-" in submit_resp.headers["Location"]
    conf_resp = client.get(submit_resp.headers["Location"])
    assert conf_resp.status_code == 200

    # Protected HTML routes redirect to /login
    for path in ("/tickets", "/tickets/export", "/dashboard", "/admin/users"):
        r = client.get(path, follow_redirects=False)
        assert r.status_code == 302
        assert "/login" in r.headers["Location"]

    # Protected API routes return 401 JSON
    assert client.get("/api/metrics").status_code == 401
    assert client.get("/api/acn-analytics").status_code == 401
    assert (
        client.post(
            "/acn/predict-kwh",
            json={"connection_hour": 9, "day_of_week": 1, "month": 6, "station_id": "2-39-139-28"},
            headers={"X-CSRFToken": csrf_token},
        ).status_code
        == 401
    )


def test_login_logout_session_expiration_and_rate_limiting(tmp_path):
    clear_rate_limit_state()
    app, db_path = _make_auth_app(tmp_path)
    create_operator("ops_user", "StrongPass!123", role="Operator", db_path=db_path)
    client = app.test_client()

    # Invalid login returns 401 with generic error
    bad_resp = _login(client, "ops_user", "WrongPass999")
    assert bad_resp.status_code == 401
    assert "Invalid username or password." in bad_resp.get_data(as_text=True)

    # Successful login
    ok_resp = _login(client, "ops_user", "StrongPass!123")
    assert ok_resp.status_code == 302
    assert "/dashboard" in ok_resp.headers["Location"]

    dash = client.get("/dashboard")
    assert dash.status_code == 200
    csrf_token = _extract_csrf(dash.get_data(as_text=True))

    # Session expiration clears session
    with client.session_transaction() as sess:
        sess["auth_expires_at"] = time.time() - 10
    expired_resp = client.get("/dashboard", follow_redirects=False)
    assert expired_resp.status_code == 302
    assert "/login" in expired_resp.headers["Location"]

    # Re-login then logout invalidates session
    assert _login(client, "ops_user", "StrongPass!123").status_code == 302
    dash2 = client.get("/dashboard")
    csrf_token2 = _extract_csrf(dash2.get_data(as_text=True))
    logout_resp = client.post("/logout", data={"csrf_token": csrf_token2}, follow_redirects=False)
    assert logout_resp.status_code == 302
    assert "/login" in logout_resp.headers["Location"]
    assert client.get("/dashboard", follow_redirects=False).status_code == 302

    # Rate limiting after 5 failed attempts
    clear_rate_limit_state()
    for _ in range(5):
        r = _login(client, "ops_user", "BadPassword1")
        assert r.status_code == 401
    blocked = _login(client, "ops_user", "StrongPass!123")
    assert blocked.status_code == 429

    # Verify security audit logs recorded events without plaintext passwords
    events = list_security_events(limit=30, db_path=db_path)
    event_types = {e["event_type"] for e in events}
    assert {"LOGIN_FAILED", "LOGIN_SUCCESS", "SESSION_EXPIRED", "LOGOUT", "LOGIN_RATE_LIMITED"} <= event_types
    serialized = str(events)
    assert "StrongPass!123" not in serialized
    assert "WrongPass999" not in serialized


def test_rbac_admin_operator_viewer_and_csrf_enforcement(tmp_path):
    clear_rate_limit_state()
    app, db_path = _make_auth_app(tmp_path)
    create_operator("admin_u", "AdminPass!123", role="Admin", db_path=db_path)
    create_operator("ops_u", "OpsPass!123", role="Operator", db_path=db_path)
    create_operator("view_u", "ViewPass!123", role="Viewer", db_path=db_path)

    # Submit Scenario A ticket publicly
    pub_client = app.test_client()
    intake_token = _extract_csrf(pub_client.get("/").get_data(as_text=True))
    # Missing CSRF on public submit must be rejected (400)
    assert (
        pub_client.post(
            "/submit-ticket",
            data={
                "driver_name": "Karthik Nair",
                "email": "karthik.nair@evdriver.in",
                "charger_id": "CHG-BLR-101",
                "session_id": "SES-9001",
                "payment_tx_id": "TXN-5001",
                "issue_description": "Paid Rs 500 via UPI, charger showed EVCommunicationError and delivered 0 kWh.",
            },
        ).status_code
        == 400
    )

    sub = pub_client.post(
        "/submit-ticket",
        data={
            "csrf_token": intake_token,
            "driver_name": "Karthik Nair",
            "email": "karthik.nair@evdriver.in",
            "charger_id": "CHG-BLR-101",
            "session_id": "SES-9001",
            "payment_tx_id": "TXN-5001",
            "issue_description": "Paid Rs 500 via UPI, charger showed EVCommunicationError and delivered 0 kWh.",
        },
        follow_redirects=False,
    )
    ticket_id = sub.headers["Location"].split("/")[-1]

    conn = get_connection(db_path)
    action_row = conn.execute(
        "SELECT id FROM actions WHERE ticket_id = ? AND requires_approval = 1 LIMIT 1",
        (ticket_id,),
    ).fetchone()
    conn.close()
    action_id = action_row["id"]

    # Viewer: can read dashboard/tickets/predict, CANNOT approve, update status, import ACN, or access /admin/users
    viewer_client = app.test_client()
    assert _login(viewer_client, "view_u", "ViewPass!123").status_code == 302
    v_dash = viewer_client.get("/dashboard")
    assert v_dash.status_code == 200
    v_csrf = _extract_csrf(v_dash.get_data(as_text=True))

    assert viewer_client.get("/tickets").status_code == 200
    assert viewer_client.get(f"/tickets/{ticket_id}").status_code == 200
    assert "Read-only (Viewer)" in viewer_client.get(f"/tickets/{ticket_id}").get_data(as_text=True)
    assert viewer_client.get("/admin/users").status_code == 403
    assert (
        viewer_client.post(
            f"/actions/{action_id}/decision",
            data={"csrf_token": v_csrf, "decision": "Approve"},
        ).status_code
        == 403
    )
    assert (
        viewer_client.post(
            f"/tickets/{ticket_id}/status",
            data={"csrf_token": v_csrf, "status": "Resolved"},
        ).status_code
        == 403
    )
    assert (
        viewer_client.post(
            "/acn/import",
            data={"csrf_token": v_csrf, "use_sample": "1"},
        ).status_code
        == 403
    )

    # Operator: can approve action & update status, CANNOT access /admin/users
    ops_client = app.test_client()
    assert _login(ops_client, "ops_u", "OpsPass!123").status_code == 302
    ops_csrf = _extract_csrf(ops_client.get(f"/tickets/{ticket_id}").get_data(as_text=True))
    assert ops_client.get("/admin/users").status_code == 403

    # Missing CSRF rejected even for Operator
    assert (
        ops_client.post(
            f"/actions/{action_id}/decision",
            data={"decision": "Approve"},
        ).status_code
        == 400
    )

    # Valid CSRF succeeds
    approve_resp = ops_client.post(
        f"/actions/{action_id}/decision",
        data={"csrf_token": ops_csrf, "decision": "Approve", "note": "Verified by ops"},
        follow_redirects=False,
    )
    assert approve_resp.status_code == 302

    # Admin: can access /admin/users, create account, change role, deactivate
    admin_client = app.test_client()
    assert _login(admin_client, "admin_u", "AdminPass!123").status_code == 302
    admin_page = admin_client.get("/admin/users")
    assert admin_page.status_code == 200
    a_csrf = _extract_csrf(admin_page.get_data(as_text=True))

    create_resp = admin_client.post(
        "/admin/users/create",
        data={"csrf_token": a_csrf, "username": "new_viewer", "password": "NewViewer!123", "role": "Viewer"},
        follow_redirects=True,
    )
    assert create_resp.status_code == 200
    assert "new_viewer" in create_resp.get_data(as_text=True)

    # Deactivated account cannot log in
    conn = get_connection(db_path)
    nv = conn.execute("SELECT id FROM operators WHERE username = 'new_viewer'").fetchone()
    conn.close()
    set_operator_active(nv["id"], False, db_path=db_path)
    assert _login(app.test_client(), "new_viewer", "NewViewer!123").status_code == 401


def test_cli_create_admin_and_non_destructive_migration(tmp_path):
    db_path = str(tmp_path / "migrate.db")
    init_db(db_path=db_path)
    tid = create_ticket(
        "Existing Driver",
        "existing@evdriver.in",
        "CHG-BLR-101",
        "SES-9001",
        "TXN-5001",
        "Payment deducted but charging never started.",
        db_path=db_path,
    )

    # Re-run init_db and verify existing ticket preserved
    init_db(db_path=db_path)
    conn = sqlite3.connect(db_path)
    cnt = conn.execute("SELECT COUNT(*) FROM tickets WHERE ticket_id = ?", (tid,)).fetchone()[0]
    conn.close()
    assert cnt == 1

    # Test Flask CLI create-admin command
    app, _ = _make_auth_app(tmp_path)
    runner = app.test_cli_runner()
    res = runner.invoke(args=["create-admin", "--username", "cli_admin", "--password", "CliAdmin!123"])
    assert res.exit_code == 0
    assert "Created Admin operator 'cli_admin'." in res.output
