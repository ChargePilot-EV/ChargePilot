"""Regression tests for Ticket History 24h/48h/7d date-range filtering and safe CSV export."""

import csv
import io
from datetime import datetime, timedelta, timezone

from app import create_app
from database import create_ticket, get_connection, init_db, list_tickets, update_ticket_analysis


def _seed_timed_ticket(db_path: str, hours_ago: int, driver_name: str, priority: str, category: str) -> str:
    ticket_id = create_ticket(
        driver_name=driver_name,
        email="driver@evtest.in",
        charger_id="CHG-BLR-101",
        session_id="SES-9001",
        payment_tx_id="TXN-5001",
        issue_description="Payment deducted but charging did not start at station.",
        db_path=db_path,
    )
    update_ticket_analysis(
        ticket_id=ticket_id,
        category=category,
        classification_confidence=0.85,
        priority=priority,
        priority_reason="Test priority",
        status="Open",
        combined_confidence=0.80,
        diagnosis_confidence=0.80,
        retrieval_similarity=0.80,
        resolution_completeness=0.80,
        escalated=False,
        escalation_reason="",
        db_path=db_path,
    )
    ts = (datetime.now(timezone.utc) - timedelta(hours=hours_ago)).strftime("%Y-%m-%d %H:%M:%S UTC")
    conn = get_connection(db_path)
    try:
        conn.execute("UPDATE tickets SET created_at = ? WHERE ticket_id = ?", (ts, ticket_id))
        conn.commit()
    finally:
        conn.close()
    return ticket_id


def test_date_range_filters_24h_48h_7d(tmp_path):
    db_path = str(tmp_path / "date_filter.db")
    init_db(db_path=db_path)

    t_2h = _seed_timed_ticket(db_path, 2, "Recent Driver", "P1", "Payment Failure")
    t_30h = _seed_timed_ticket(db_path, 30, "Yesterday Driver", "P2", "Slow Charging")
    t_100h = _seed_timed_ticket(db_path, 100, "Week Driver", "P3", "Charger Offline")
    t_300h = _seed_timed_ticket(db_path, 300, "Old Driver", "P4", "General EV Support")

    assert [t["ticket_id"] for t in list_tickets(date_range="24h", db_path=db_path)] == [t_2h]
    ids_48h = {t["ticket_id"] for t in list_tickets(date_range="48h", db_path=db_path)}
    assert ids_48h == {t_2h, t_30h}
    ids_7d = {t["ticket_id"] for t in list_tickets(date_range="7d", db_path=db_path)}
    assert ids_7d == {t_2h, t_30h, t_100h}
    ids_all = {t["ticket_id"] for t in list_tickets(date_range="All", db_path=db_path)}
    assert ids_all == {t_2h, t_30h, t_100h, t_300h}

    # Combined filter: 7d + P2
    combined = list_tickets(date_range="7d", priority="P2", db_path=db_path)
    assert [t["ticket_id"] for t in combined] == [t_30h]


def test_csv_export_respects_filters_escapes_formulas_and_handles_empty(tmp_path):
    db_path = str(tmp_path / "csv_export.db")
    init_db(db_path=db_path)

    t_formula = _seed_timed_ticket(db_path, 3, "=CMD('calc')", "P1", "Payment Failure")
    _seed_timed_ticket(db_path, 120, "Older Driver", "P2", "Slow Charging")

    app = create_app({"TESTING": True, "DATABASE_PATH": db_path})
    client = app.test_client()

    # Filtered export (24h + P1)
    resp = client.get("/tickets/export?date_range=24h&priority=P1")
    assert resp.status_code == 200
    assert "text/csv" in resp.content_type
    assert "chargepilot_tickets.csv" in resp.headers.get("Content-Disposition", "")

    rows = list(csv.reader(io.StringIO(resp.get_data(as_text=True))))
    assert len(rows) == 2
    headers = rows[0]
    assert "ticket_id" in headers
    assert "email" not in headers
    assert "diagnostic_json" not in headers
    assert rows[1][0] == t_formula
    # Formula injection neutralized with leading apostrophe
    assert rows[1][1] == "'=CMD('calc')"

    # Empty result set export returns valid header-only CSV
    empty_resp = client.get("/tickets/export?search=NO_SUCH_TICKET_XYZ")
    assert empty_resp.status_code == 200
    empty_rows = list(csv.reader(io.StringIO(empty_resp.get_data(as_text=True))))
    assert len(empty_rows) == 1
    assert empty_rows[0] == headers
