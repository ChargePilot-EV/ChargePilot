"""Regression tests for initial Admin bootstrap, login UX, RBAC, and CSRF."""

import os
import re
import sys

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app import create_app
from auth import bootstrap_initial_admin, clear_rate_limit_state, has_active_admin
from database import init_db


def _extract_csrf(html: str) -> str:
    m = re.search(r'name="csrf_token"[^>]*value="([^"]+)"', html)
    assert m is not None, "CSRF token not found in HTML form"
    return m.group(1)


def test_fresh_db_initial_admin_bootstrap_and_duplicate_prevention(tmp_path):
    """Verify /setup-admin works once on a fresh DB, enforces CSRF, and locks down afterwards."""
    clear_rate_limit_state()
    db_path = str(tmp_path / "bootstrap.db")
    init_db(db_path=db_path)
    assert has_active_admin(db_path=db_path) is False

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

    # 1. Login page indicates initial setup is required
    login_html = client.get("/login").get_data(as_text=True)
    assert "Initial Administrator Setup Required" in login_html
    assert "/setup-admin" in login_html

    # 2. Public driver intake works without login
    intake_resp = client.get("/")
    assert intake_resp.status_code == 200
    intake_csrf = _extract_csrf(intake_resp.get_data(as_text=True))
    ticket_resp = client.post(
        "/submit-ticket",
        data={
            "csrf_token": intake_csrf,
            "driver_name": "Public Driver",
            "email": "driver@ev.in",
            "charger_id": "CHG-BLR-101",
            "session_id": "SES-9001",
            "payment_tx_id": "TXN-5001",
            "issue_description": "My UPI payment of Rs 500 was deducted but charging did not start.",
        },
        follow_redirects=False,
    )
    assert ticket_resp.status_code in (302, 303)

    # 3. CSRF protection enforced on /setup-admin
    no_csrf = client.post(
        "/setup-admin",
        data={"username": "firstadmin", "password": "AdminPass123!", "confirm_password": "AdminPass123!"},
    )
    assert no_csrf.status_code == 400

    # 4. Initial admin creation succeeds
    setup_html = client.get("/setup-admin").get_data(as_text=True)
    setup_csrf = _extract_csrf(setup_html)
    create_resp = client.post(
        "/setup-admin",
        data={
            "csrf_token": setup_csrf,
            "username": "firstadmin",
            "password": "AdminPass123!",
            "confirm_password": "AdminPass123!",
        },
        follow_redirects=False,
    )
    assert create_resp.status_code in (302, 303)
    assert has_active_admin(db_path=db_path) is True

    # 5. Duplicate bootstrap is blocked (403 on POST, redirect on GET, RuntimeError in helper)
    dup_get = client.get("/setup-admin", follow_redirects=False)
    assert dup_get.status_code in (302, 303)
    dup_post = client.post(
        "/setup-admin",
        data={
            "csrf_token": setup_csrf,
            "username": "secondadmin",
            "password": "AdminPass123!",
            "confirm_password": "AdminPass123!",
        },
    )
    assert dup_post.status_code == 403
    with pytest.raises(RuntimeError):
        bootstrap_initial_admin("thirdadmin", "AdminPass123!", db_path=db_path)

    # 6. Login page no longer shows initial setup banner
    login_after_html = client.get("/login").get_data(as_text=True)
    assert "Initial Administrator Setup Required" not in login_after_html

    # 7. Wrong password fails with 401
    login_csrf = _extract_csrf(login_after_html)
    bad_login = client.post(
        "/login",
        data={"csrf_token": login_csrf, "username": "firstadmin", "password": "WrongPassword!"},
    )
    assert bad_login.status_code == 401

    # 8. Admin logs in, creates an Operator, and handles duplicate username
    ok_login = client.post(
        "/login",
        data={"csrf_token": login_csrf, "username": "firstadmin", "password": "AdminPass123!"},
        follow_redirects=False,
    )
    assert ok_login.status_code in (302, 303)

    admin_html = client.get("/admin/users").get_data(as_text=True)
    admin_csrf = _extract_csrf(admin_html)
    op_create = client.post(
        "/admin/users/create",
        data={
            "csrf_token": admin_csrf,
            "username": "ops_user",
            "password": "OperatorPass123!",
            "role": "Operator",
        },
        follow_redirects=True,
    )
    assert op_create.status_code == 200
    assert "ops_user" in op_create.get_data(as_text=True)

    # Duplicate username handled safely
    dup_op = client.post(
        "/admin/users/create",
        data={
            "csrf_token": admin_csrf,
            "username": "ops_user",
            "password": "OperatorPass123!",
            "role": "Operator",
        },
        follow_redirects=True,
    )
    assert "already exists" in dup_op.get_data(as_text=True)

    # 9. Logout Admin, log in as Operator, verify Operator is denied /admin/users and /admin/users/create
    dash_html = client.get("/dashboard").get_data(as_text=True)
    logout_csrf = _extract_csrf(dash_html)
    client.post("/logout", data={"csrf_token": logout_csrf})

    op_login_csrf = _extract_csrf(client.get("/login").get_data(as_text=True))
    op_login = client.post(
        "/login",
        data={"csrf_token": op_login_csrf, "username": "ops_user", "password": "OperatorPass123!"},
        follow_redirects=False,
    )
    assert op_login.status_code in (302, 303)
    assert client.get("/admin/users").status_code == 403
    op_dash_csrf = _extract_csrf(client.get("/dashboard").get_data(as_text=True))
    assert (
        client.post(
            "/admin/users/create",
            data={"csrf_token": op_dash_csrf, "username": "rogue_admin", "password": "Password123!", "role": "Admin"},
        ).status_code
        == 403
    )


def test_env_initial_admin_bootstrap_only_when_empty(tmp_path, monkeypatch):
    """Verify CHARGEPILOT_INITIAL_ADMIN_* env vars provision only when no Admin exists."""
    db_path = str(tmp_path / "env_bootstrap.db")
    monkeypatch.setenv("CHARGEPILOT_INITIAL_ADMIN_USERNAME", "env_admin")
    monkeypatch.setenv("CHARGEPILOT_INITIAL_ADMIN_PASSWORD", "EnvAdminPass123!")

    app = create_app(
        {
            "TESTING": False,
            "DATABASE_PATH": db_path,
            "WTF_CSRF_ENABLED": True,
            "AUTH_ENABLED": True,
            "SEED_DEMO_TICKETS": False,
        }
    )
    assert has_active_admin(db_path=db_path) is True
    login_html = app.test_client().get("/login").get_data(as_text=True)
    assert "Initial Administrator Setup Required" not in login_html


def test_csrf_preserved_across_login_for_open_tabs_and_invalidated_on_logout(tmp_path):
    """Verify an open pre-login tab's CSRF token survives login, while logout invalidates it and bad CSRF is rejected."""
    clear_rate_limit_state()
    db_path = str(tmp_path / "csrf_tab.db")
    init_db(db_path=db_path)
    bootstrap_initial_admin("harshita_l", "AdminPass123!", db_path=db_path)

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

    # Tab 1 loads public driver intake before login
    tab1_csrf = _extract_csrf(client.get("/").get_data(as_text=True))

    # Tab 2 logs in as Admin
    login_csrf = _extract_csrf(client.get("/login").get_data(as_text=True))
    login_resp = client.post(
        "/login",
        data={"csrf_token": login_csrf, "username": "harshita_l", "password": "AdminPass123!"},
        follow_redirects=False,
    )
    assert login_resp.status_code in (302, 303)

    # Tab 1's CSRF token still works cleanly after login
    sub_resp = client.post(
        "/submit-ticket",
        data={
            "csrf_token": tab1_csrf,
            "driver_name": "Tab One Driver",
            "email": "tab1@ev.in",
            "charger_id": "CHG-BLR-101",
            "session_id": "SES-9001",
            "payment_tx_id": "TXN-5001",
            "issue_description": "My UPI payment of Rs 500 was deducted but charging did not start.",
        },
        follow_redirects=False,
    )
    assert sub_resp.status_code in (302, 303)

    # Invalid CSRF token is still strictly rejected with 400
    bad_csrf = client.post(
        "/admin/users/create",
        data={"csrf_token": "invalid-token", "username": "bad_op", "password": "Password123!", "role": "Operator"},
    )
    assert bad_csrf.status_code == 400

    # Logout invalidates session & CSRF token
    dash_csrf = _extract_csrf(client.get("/dashboard").get_data(as_text=True))
    assert client.post("/logout", data={"csrf_token": dash_csrf}, follow_redirects=False).status_code in (302, 303)
    post_logout = client.post(
        "/submit-ticket",
        data={
            "csrf_token": dash_csrf,
            "driver_name": "Stale Driver",
            "email": "stale@ev.in",
            "charger_id": "CHG-BLR-101",
            "session_id": "SES-9001",
            "payment_tx_id": "TXN-5001",
            "issue_description": "Payment deducted and charging failed.",
        },
    )
    assert post_logout.status_code == 400


def test_allow_web_admin_setup_disabled_blocks_takeover(tmp_path):
    """Verify ALLOW_WEB_ADMIN_SETUP=False disables /setup-admin even when no Admin exists."""
    db_path = str(tmp_path / "locked_setup.db")
    app = create_app(
        {
            "TESTING": False,
            "DATABASE_PATH": db_path,
            "WTF_CSRF_ENABLED": True,
            "AUTH_ENABLED": True,
            "ALLOW_WEB_ADMIN_SETUP": False,
        }
    )
    client = app.test_client()
    assert client.get("/setup-admin").status_code == 403
    login_html = client.get("/login").get_data(as_text=True)
    assert "/setup-admin" not in login_html
    csrf_tok = _extract_csrf(login_html)
    assert (
        client.post(
            "/setup-admin",
            data={"csrf_token": csrf_tok, "username": "attacker", "password": "Password123!"},
        ).status_code
        == 403
    )


def test_demo_seed_acn_sample_is_idempotent(tmp_path):
    """Verify DEMO_SEED_ACN_SAMPLE=True seeds synthetic ACN data once without duplicating."""
    from database import get_connection

    db_path = str(tmp_path / "demo_acn.db")
    create_app(
        {
            "TESTING": False,
            "DATABASE_PATH": db_path,
            "DEMO_SEED_ACN_SAMPLE": True,
        }
    )
    conn = get_connection(db_path)
    try:
        first_count = conn.execute("SELECT COUNT(*) FROM acn_sessions").fetchone()[0]
    finally:
        conn.close()
    assert first_count == 12

    create_app(
        {
            "TESTING": False,
            "DATABASE_PATH": db_path,
            "DEMO_SEED_ACN_SAMPLE": True,
        }
    )
    conn = get_connection(db_path)
    try:
        second_count = conn.execute("SELECT COUNT(*) FROM acn_sessions").fetchone()[0]
    finally:
        conn.close()
    assert second_count == 12


