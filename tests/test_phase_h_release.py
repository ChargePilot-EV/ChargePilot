"""Phase H production deployment readiness, SQLite WAL/backup, and Waitress concurrency tests."""

import concurrent.futures
import http.cookiejar
import re
import sqlite3
import threading
import time
import urllib.parse
import urllib.request

import pytest
from waitress.server import create_server

from app import create_app
from auth import clear_rate_limit_state, create_operator
from database import create_ticket, get_connection, init_db, list_tickets


def test_production_strict_rejects_default_secret_key(tmp_path):
    db_path = str(tmp_path / "strict_secret.db")
    with pytest.raises(RuntimeError, match="SECRET_KEY"):
        create_app(
            {
                "TESTING": False,
                "PRODUCTION_STRICT": True,
                "SECRET_KEY": "chargepilot-dev-secret-change-in-production",
                "DATABASE_PATH": db_path,
            }
        )

    app_ok = create_app(
        {
            "TESTING": False,
            "PRODUCTION_STRICT": True,
            "SECRET_KEY": "a-very-strong-random-production-secret-key-2026",
            "DATABASE_PATH": db_path,
        }
    )
    assert app_ok is not None


def test_sqlite_wal_foreign_keys_concurrent_writes_and_backup_restore(tmp_path):
    db_path = str(tmp_path / "wal_test.db")
    backup_path = str(tmp_path / "wal_backup.db")
    init_db(db_path=db_path)

    conn = get_connection(db_path)
    try:
        assert conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1
        assert conn.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal"
        assert conn.execute("PRAGMA busy_timeout").fetchone()[0] == 30000
    finally:
        conn.close()

    def _insert_worker(idx: int) -> str:
        return create_ticket(
            driver_name=f"Driver {idx}",
            email=f"driver{idx}@evtest.in",
            charger_id="CHG-BLR-101",
            session_id="SES-9001",
            payment_tx_id="TXN-5001",
            issue_description="Payment deducted but charging session failed to start.",
            db_path=db_path,
        )

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        created_ids = list(pool.map(_insert_worker, range(12)))
    assert len(set(created_ids)) == 12

    # Online SQLite backup & restore verification
    src = sqlite3.connect(db_path)
    dst = sqlite3.connect(backup_path)
    try:
        src.backup(dst)
    finally:
        dst.close()
        src.close()

    restored = list_tickets(db_path=backup_path)
    assert len(restored) == 12


def test_waitress_concurrent_requests_and_authenticated_workflow(tmp_path):
    clear_rate_limit_state()
    db_path = str(tmp_path / "waitress_e2e.db")
    app = create_app(
        {
            "TESTING": False,
            "PRODUCTION_STRICT": True,
            "SECRET_KEY": "waitress-e2e-strong-secret-key-for-testing-only",
            "DATABASE_PATH": db_path,
        }
    )
    create_operator("waitress_ops", "WaitressPass!123", role="Operator", db_path=db_path)

    srv = create_server(app, host="127.0.0.1", port=0, threads=4)
    port = srv.effective_port
    thread = threading.Thread(target=srv.run, daemon=True)
    thread.start()
    time.sleep(0.3)

    try:
        base = f"http://127.0.0.1:{port}"

        def _probe(path: str) -> int:
            with urllib.request.urlopen(base + path, timeout=5) as resp:
                return resp.status

        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
            statuses = list(pool.map(_probe, ["/healthz", "/readyz", "/", "/login"] * 3))
        assert all(s == 200 for s in statuses)

        # Cookie-aware client for public intake + authenticated dashboard
        jar = http.cookiejar.CookieJar()
        opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(jar))

        intake_html = opener.open(base + "/", timeout=5).read().decode("utf-8")
        csrf_intake = re.search(r'name="csrf_token"\s+value="([^"]+)"', intake_html).group(1)
        form_data = urllib.parse.urlencode(
            {
                "csrf_token": csrf_intake,
                "driver_name": "Karthik Nair",
                "email": "karthik.nair@evdriver.in",
                "charger_id": "CHG-BLR-101",
                "session_id": "SES-9001",
                "payment_tx_id": "TXN-5001",
                "issue_description": "Paid Rs 500 via UPI, charger showed EVCommunicationError and delivered 0 kWh.",
            }
        ).encode("utf-8")
        conf_resp = opener.open(base + "/submit-ticket", data=form_data, timeout=5)
        assert conf_resp.status == 200
        assert "/confirmation/CP-" in conf_resp.geturl()

        login_html = opener.open(base + "/login", timeout=5).read().decode("utf-8")
        csrf_login = re.search(r'name="csrf_token"\s+value="([^"]+)"', login_html).group(1)
        login_data = urllib.parse.urlencode(
            {
                "csrf_token": csrf_login,
                "username": "waitress_ops",
                "password": "WaitressPass!123",
            }
        ).encode("utf-8")
        dash_resp = opener.open(base + "/login", data=login_data, timeout=5)
        assert dash_resp.status == 200
        assert "/dashboard" in dash_resp.geturl()
    finally:
        srv.close()
