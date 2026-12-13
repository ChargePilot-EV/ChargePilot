"""Audit trail logging service for ChargePilot."""

import json
from typing import Any, Dict, List, Optional

from database import get_connection, utc_now_iso


def log_audit_event(
    ticket_id: str,
    event_type: str,
    actor: str,
    details: str,
    metadata: Optional[Dict[str, Any]] = None,
    db_path: Optional[str] = None,
) -> None:
    """Record an immutable audit event for a ticket in SQLite."""
    conn = get_connection(db_path)
    try:
        conn.execute(
            """
            INSERT INTO audit_logs (
                ticket_id, event_type, actor, details, metadata_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                ticket_id,
                event_type,
                actor,
                details,
                json.dumps(metadata or {}, ensure_ascii=False),
                utc_now_iso(),
            ),
        )
        conn.commit()
    finally:
        conn.close()


def get_ticket_audit_trail(
    ticket_id: str, db_path: Optional[str] = None
) -> List[Dict[str, Any]]:
    """Fetch chronological audit events for a given ticket."""
    conn = get_connection(db_path)
    try:
        rows = conn.execute(
            "SELECT * FROM audit_logs WHERE ticket_id = ? ORDER BY id ASC",
            (ticket_id,),
        ).fetchall()
        events: List[Dict[str, Any]] = []
        for r in rows:
            item = dict(r)
            item["metadata"] = json.loads(item["metadata_json"] or "{}")
            events.append(item)
        return events
    finally:
        conn.close()
