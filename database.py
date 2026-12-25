"""SQLite database initialization and data access helpers for ChargePilot."""

import json
import os
import sqlite3
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

from config import Config


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def get_connection(db_path: Optional[str] = None) -> sqlite3.Connection:
    """Create a SQLite connection with row_factory, foreign keys, and busy timeout."""
    path = db_path or Config.DATABASE_PATH
    os.makedirs(os.path.dirname(path), exist_ok=True)
    conn = sqlite3.connect(path, timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute("PRAGMA busy_timeout = 30000;")
    return conn


def init_db(db_path: Optional[str] = None) -> None:
    """Initialize all ChargePilot database tables if they do not exist."""
    conn = get_connection(db_path)
    try:
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS tickets (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ticket_id TEXT UNIQUE NOT NULL,
                driver_name TEXT NOT NULL,
                email TEXT NOT NULL,
                charger_id TEXT NOT NULL,
                session_id TEXT NOT NULL,
                payment_tx_id TEXT NOT NULL,
                issue_description TEXT NOT NULL,
                category TEXT,
                classification_confidence REAL,
                priority TEXT,
                priority_reason TEXT,
                status TEXT NOT NULL DEFAULT 'Open',
                combined_confidence REAL,
                diagnosis_confidence REAL,
                retrieval_similarity REAL,
                resolution_completeness REAL,
                escalated INTEGER NOT NULL DEFAULT 0,
                escalation_reason TEXT,
                jira_issue_id TEXT,
                jira_issue_key TEXT,
                jira_sync_status TEXT,
                jira_sync_started_at TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS support_outcomes (
                ticket_id TEXT PRIMARY KEY REFERENCES tickets(ticket_id) ON DELETE CASCADE,
                owner_hash TEXT, requested INTEGER DEFAULT 0, attempts INTEGER DEFAULT 0,
                rating INTEGER CHECK(rating BETWEEN 1 AND 5), feedback TEXT,
                ai_resolved INTEGER DEFAULT 0, response_ms REAL, resolved_at TEXT
            );
            CREATE TABLE IF NOT EXISTS service_checks (
                checked_at TEXT PRIMARY KEY, ok INTEGER CHECK(ok IN (0,1))
            );
            CREATE TRIGGER IF NOT EXISTS track_support_close AFTER UPDATE OF status ON tickets
            WHEN NEW.status != OLD.status
            BEGIN
              INSERT OR IGNORE INTO support_outcomes(ticket_id) VALUES(NEW.ticket_id);
              UPDATE support_outcomes SET resolved_at=CASE
                WHEN NEW.status NOT IN ('Resolved','Closed') THEN NULL
                WHEN OLD.status NOT IN ('Resolved','Closed') THEN NEW.updated_at
                ELSE resolved_at END,
                ai_resolved=CASE WHEN NEW.status IN ('Resolved','Closed') THEN ai_resolved ELSE 0 END
              WHERE ticket_id=NEW.ticket_id;
            END;

            CREATE TRIGGER IF NOT EXISTS reset_driver_confirmation AFTER UPDATE OF status ON tickets
            WHEN OLD.status IN ('Resolved','Closed') AND NEW.status NOT IN ('Resolved','Closed')
            BEGIN
              UPDATE support_outcomes SET feedback='waiting' WHERE ticket_id=NEW.ticket_id AND feedback='yes';
            END;

            CREATE TABLE IF NOT EXISTS diagnostics (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ticket_id TEXT NOT NULL,
                ocpp_status TEXT,
                ocpp_error_code TEXT,
                session_status TEXT,
                energy_delivered_kwh REAL,
                payment_status TEXT,
                payment_amount_inr REAL,
                payment_energy_mismatch INTEGER NOT NULL DEFAULT 0,
                evidence_sufficient INTEGER NOT NULL DEFAULT 1,
                findings_summary TEXT,
                raw_payload_json TEXT,
                created_at TEXT NOT NULL,
                FOREIGN KEY (ticket_id) REFERENCES tickets(ticket_id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS resolutions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ticket_id TEXT NOT NULL,
                root_cause TEXT,
                diagnosis_explanation TEXT,
                retrieved_articles_json TEXT,
                recommended_steps_json TEXT,
                driver_instructions TEXT,
                validation_explanation TEXT,
                agent_trace_json TEXT,
                created_at TEXT NOT NULL,
                FOREIGN KEY (ticket_id) REFERENCES tickets(ticket_id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS actions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ticket_id TEXT NOT NULL,
                action_type TEXT NOT NULL,
                action_label TEXT NOT NULL,
                is_simulated INTEGER NOT NULL DEFAULT 1,
                requires_approval INTEGER NOT NULL DEFAULT 0,
                approval_status TEXT NOT NULL DEFAULT 'Pending',
                operator_note TEXT,
                approved_by TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                FOREIGN KEY (ticket_id) REFERENCES tickets(ticket_id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS audit_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ticket_id TEXT NOT NULL,
                event_type TEXT NOT NULL,
                actor TEXT NOT NULL,
                details TEXT NOT NULL,
                metadata_json TEXT,
                created_at TEXT NOT NULL,
                FOREIGN KEY (ticket_id) REFERENCES tickets(ticket_id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS acn_dataset_imports (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                dataset_name TEXT NOT NULL,
                source_url TEXT NOT NULL,
                source_file TEXT NOT NULL,
                is_synthetic_sample INTEGER NOT NULL DEFAULT 0,
                total_rows_read INTEGER NOT NULL DEFAULT 0,
                records_imported INTEGER NOT NULL DEFAULT 0,
                duplicates_skipped INTEGER NOT NULL DEFAULT 0,
                invalid_skipped INTEGER NOT NULL DEFAULT 0,
                error_summary_json TEXT,
                imported_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS acn_sessions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                import_id INTEGER NOT NULL,
                session_id TEXT UNIQUE NOT NULL,
                station_id TEXT NOT NULL,
                space_id TEXT,
                site_id TEXT,
                connection_time TEXT NOT NULL,
                disconnect_time TEXT,
                done_charging_time TEXT,
                duration_minutes REAL,
                kwh_delivered REAL NOT NULL,
                timezone TEXT,
                user_id TEXT,
                created_at TEXT NOT NULL,
                FOREIGN KEY (import_id) REFERENCES acn_dataset_imports(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS operators (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                role TEXT NOT NULL CHECK(role IN ('Admin', 'Operator', 'Viewer')),
                is_active INTEGER NOT NULL DEFAULT 1,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                last_login_at TEXT
            );

            CREATE TABLE IF NOT EXISTS jwt_refresh_tokens (
                jti TEXT PRIMARY KEY,
                operator_id INTEGER NOT NULL REFERENCES operators(id) ON DELETE CASCADE,
                expires_at INTEGER NOT NULL,
                revoked INTEGER NOT NULL DEFAULT 0
            );

            CREATE TABLE IF NOT EXISTS security_audit_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                event_type TEXT NOT NULL,
                actor TEXT NOT NULL,
                target_username TEXT,
                ip_address TEXT,
                details TEXT NOT NULL,
                metadata_json TEXT,
                created_at TEXT NOT NULL
            );
            """
        )
        cols = {
            r[1] for r in conn.execute("PRAGMA table_info(acn_sessions)").fetchall()
        }
        if "user_id" not in cols:
            conn.execute("ALTER TABLE acn_sessions ADD COLUMN user_id TEXT")
        ticket_cols = {
            r[1] for r in conn.execute("PRAGMA table_info(tickets)").fetchall()
        }
        for column, column_type in (
            ("jira_issue_id", "TEXT"),
            ("jira_issue_key", "TEXT"),
            ("jira_sync_status", "TEXT"),
            ("jira_sync_started_at", "TEXT"),
        ):
            if column not in ticket_cols:
                conn.execute(f"ALTER TABLE tickets ADD COLUMN {column} {column_type}")
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_acn_sessions_import_id ON acn_sessions(import_id)"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_acn_sessions_station_id ON acn_sessions(station_id)"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_tickets_status ON tickets(status)"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_tickets_priority ON tickets(priority)"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_tickets_created_at ON tickets(created_at)"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_actions_ticket_approval ON actions(ticket_id, requires_approval, approval_status)"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_audit_logs_ticket_id ON audit_logs(ticket_id)"
        )
        conn.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_operators_username ON operators(username)"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_operators_role_active ON operators(role, is_active)"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_security_audit_created ON security_audit_logs(created_at)"
        )
        conn.commit()
    finally:
        conn.close()


def generate_ticket_id() -> str:
    """Generate a unique human-readable ticket identifier."""
    date_part = datetime.now(timezone.utc).strftime("%Y%m%d")
    short_hex = uuid.uuid4().hex[:6].upper()
    return f"CP-{date_part}-{short_hex}"


def create_ticket(
    driver_name: str,
    email: str,
    charger_id: str,
    session_id: str,
    payment_tx_id: str,
    issue_description: str,
    db_path: Optional[str] = None,
) -> str:
    """Insert a newly submitted driver ticket into SQLite and return its ticket_id."""
    ticket_id = generate_ticket_id()
    now = utc_now_iso()
    conn = get_connection(db_path)
    try:
        conn.execute(
            """
            INSERT INTO tickets (
                ticket_id, driver_name, email, charger_id, session_id,
                payment_tx_id, issue_description, status, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, 'Open', ?, ?)
            """,
            (
                ticket_id,
                driver_name.strip(),
                email.strip(),
                charger_id.strip().upper(),
                session_id.strip().upper(),
                payment_tx_id.strip().upper(),
                issue_description.strip(),
                now,
                now,
            ),
        )
        conn.commit()
        return ticket_id
    finally:
        conn.close()


def update_ticket_analysis(
    ticket_id: str,
    category: str,
    classification_confidence: float,
    priority: str,
    priority_reason: str,
    status: str,
    combined_confidence: float,
    diagnosis_confidence: float,
    retrieval_similarity: float,
    resolution_completeness: float,
    escalated: bool,
    escalation_reason: str,
    db_path: Optional[str] = None,
) -> None:
    """Update ticket with ML classification, priority, confidence scores, and escalation status."""
    now = utc_now_iso()
    conn = get_connection(db_path)
    try:
        conn.execute(
            """
            UPDATE tickets SET
                category = ?,
                classification_confidence = ?,
                priority = ?,
                priority_reason = ?,
                status = ?,
                combined_confidence = ?,
                diagnosis_confidence = ?,
                retrieval_similarity = ?,
                resolution_completeness = ?,
                escalated = ?,
                escalation_reason = ?,
                updated_at = ?
            WHERE ticket_id = ?
            """,
            (
                category,
                round(classification_confidence, 4),
                priority,
                priority_reason,
                status,
                round(combined_confidence, 4),
                round(diagnosis_confidence, 4),
                round(retrieval_similarity, 4),
                round(resolution_completeness, 4),
                1 if escalated else 0,
                escalation_reason,
                now,
                ticket_id,
            ),
        )
        conn.commit()
    finally:
        conn.close()


def claim_jira_issue_sync(
    ticket_id: str,
    db_path: Optional[str] = None,
    stale_after_seconds: int = 60,
) -> bool:
    """Claim a Jira sync attempt, allowing recovery of claims left by a crashed process."""
    now = datetime.now(timezone.utc)
    started_at = now.strftime("%Y-%m-%d %H:%M:%S UTC")
    stale_before = (now - timedelta(seconds=stale_after_seconds)).strftime(
        "%Y-%m-%d %H:%M:%S UTC"
    )
    conn = get_connection(db_path)
    try:
        cur = conn.execute(
            """
            UPDATE tickets
            SET jira_sync_status = 'creating', jira_sync_started_at = ?
            WHERE ticket_id = ?
              AND jira_issue_id IS NULL
              AND jira_issue_key IS NULL
              AND (
                    jira_sync_status IS NULL
                    OR jira_sync_status = 'failed'
                    OR (
                        jira_sync_status = 'creating'
                        AND jira_sync_started_at < ?
                    )
              )
            """,
            (started_at, ticket_id, stale_before),
        )
        conn.commit()
        return cur.rowcount == 1
    finally:
        conn.close()


def save_jira_issue(
    ticket_id: str,
    issue_id: str,
    issue_key: str,
    db_path: Optional[str] = None,
) -> Dict[str, str]:
    """Persist a Jira reference once and return the canonical stored reference."""
    conn = get_connection(db_path)
    try:
        conn.execute(
            """
            UPDATE tickets
            SET jira_issue_id = ?, jira_issue_key = ?,
                jira_sync_status = 'created', jira_sync_started_at = NULL
            WHERE ticket_id = ?
              AND jira_issue_id IS NULL
              AND jira_issue_key IS NULL
            """,
            (str(issue_id), str(issue_key), ticket_id),
        )
        row = conn.execute(
            "SELECT jira_issue_id, jira_issue_key FROM tickets WHERE ticket_id = ?",
            (ticket_id,),
        ).fetchone()
        if not row:
            raise ValueError(f"Ticket '{ticket_id}' not found in database.")
        conn.commit()
        return {
            "id": str(row["jira_issue_id"]),
            "key": str(row["jira_issue_key"]),
        }
    finally:
        conn.close()


def mark_jira_issue_sync_failed(
    ticket_id: str, db_path: Optional[str] = None
) -> None:
    """Release a failed Jira sync claim so a later ticket-processing call can retry."""
    conn = get_connection(db_path)
    try:
        conn.execute(
            """
            UPDATE tickets
            SET jira_sync_status = 'failed', jira_sync_started_at = NULL
            WHERE ticket_id = ?
              AND jira_sync_status = 'creating'
              AND jira_issue_id IS NULL
              AND jira_issue_key IS NULL
            """,
            (ticket_id,),
        )
        conn.commit()
    finally:
        conn.close()


def update_ticket_status(
    ticket_id: str, status: str, db_path: Optional[str] = None
) -> None:
    """Update ticket status and timestamp."""
    conn = get_connection(db_path)
    try:
        conn.execute(
            "UPDATE tickets SET status = ?, updated_at = ? WHERE ticket_id = ?",
            (status, utc_now_iso(), ticket_id),
        )
        conn.commit()
    finally:
        conn.close()


def save_diagnostics(
    ticket_id: str,
    diagnostic_result: Dict[str, Any],
    db_path: Optional[str] = None,
) -> None:
    """Persist multi-source diagnostic findings for a ticket."""
    conn = get_connection(db_path)
    try:
        conn.execute(
            """
            INSERT INTO diagnostics (
                ticket_id, ocpp_status, ocpp_error_code, session_status,
                energy_delivered_kwh, payment_status, payment_amount_inr,
                payment_energy_mismatch, evidence_sufficient, findings_summary,
                raw_payload_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                ticket_id,
                diagnostic_result.get("ocpp_status"),
                diagnostic_result.get("ocpp_error_code"),
                diagnostic_result.get("session_status"),
                diagnostic_result.get("energy_delivered_kwh"),
                diagnostic_result.get("payment_status"),
                diagnostic_result.get("payment_amount_inr"),
                1 if diagnostic_result.get("payment_energy_mismatch") else 0,
                1 if diagnostic_result.get("evidence_sufficient") else 0,
                diagnostic_result.get("findings_summary"),
                json.dumps(diagnostic_result, ensure_ascii=False),
                utc_now_iso(),
            ),
        )
        conn.commit()
    finally:
        conn.close()


def save_resolution(
    ticket_id: str,
    root_cause: str,
    diagnosis_explanation: str,
    retrieved_articles: List[Dict[str, Any]],
    recommended_steps: List[str],
    driver_instructions: str,
    validation_explanation: str,
    agent_trace: List[Dict[str, Any]],
    db_path: Optional[str] = None,
) -> None:
    """Persist resolution recommendation, retrieved articles, and agent execution trace."""
    conn = get_connection(db_path)
    try:
        conn.execute(
            """
            INSERT INTO resolutions (
                ticket_id, root_cause, diagnosis_explanation,
                retrieved_articles_json, recommended_steps_json,
                driver_instructions, validation_explanation,
                agent_trace_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                ticket_id,
                root_cause,
                diagnosis_explanation,
                json.dumps(retrieved_articles, ensure_ascii=False),
                json.dumps(recommended_steps, ensure_ascii=False),
                driver_instructions,
                validation_explanation,
                json.dumps(agent_trace, ensure_ascii=False),
                utc_now_iso(),
            ),
        )
        conn.commit()
    finally:
        conn.close()


def save_action(
    ticket_id: str,
    action_type: str,
    action_label: str,
    is_simulated: bool,
    requires_approval: bool,
    approval_status: str,
    operator_note: str = "",
    db_path: Optional[str] = None,
) -> int:
    """Insert a recommended or executed action record and return its row id."""
    now = utc_now_iso()
    conn = get_connection(db_path)
    try:
        cur = conn.execute(
            """
            INSERT INTO actions (
                ticket_id, action_type, action_label, is_simulated,
                requires_approval, approval_status, operator_note,
                created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                ticket_id,
                action_type,
                action_label,
                1 if is_simulated else 0,
                1 if requires_approval else 0,
                approval_status,
                operator_note,
                now,
                now,
            ),
        )
        conn.commit()
        return cur.lastrowid
    finally:
        conn.close()


def update_action_approval(
    action_id: int,
    approval_status: str,
    approved_by: str,
    operator_note: str = "",
    db_path: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Update approval status of an action and return the updated action row."""
    conn = get_connection(db_path)
    try:
        conn.execute(
            """
            UPDATE actions SET
                approval_status = ?,
                approved_by = ?,
                operator_note = ?,
                updated_at = ?
            WHERE id = ?
            """,
            (approval_status, approved_by, operator_note, utc_now_iso(), action_id),
        )
        conn.commit()
        row = conn.execute("SELECT * FROM actions WHERE id = ?", (action_id,)).fetchone()
        return dict(row) if row else None
    finally:
        conn.close()


def get_ticket_details(
    ticket_id: str, db_path: Optional[str] = None
) -> Optional[Dict[str, Any]]:
    """Fetch complete ticket record along with diagnostics, resolution, actions, and audit logs."""
    conn = get_connection(db_path)
    try:
        ticket_row = conn.execute(
            "SELECT * FROM tickets WHERE ticket_id = ?", (ticket_id,)
        ).fetchone()
        if not ticket_row:
            return None

        ticket = dict(ticket_row)

        diag_row = conn.execute(
            "SELECT * FROM diagnostics WHERE ticket_id = ? ORDER BY id DESC LIMIT 1",
            (ticket_id,),
        ).fetchone()
        if diag_row:
            diag = dict(diag_row)
            diag["raw_payload"] = json.loads(diag["raw_payload_json"] or "{}")
            ticket["diagnostic"] = diag
        else:
            ticket["diagnostic"] = None

        res_row = conn.execute(
            "SELECT * FROM resolutions WHERE ticket_id = ? ORDER BY id DESC LIMIT 1",
            (ticket_id,),
        ).fetchone()
        if res_row:
            res = dict(res_row)
            res["retrieved_articles"] = json.loads(res["retrieved_articles_json"] or "[]")
            res["recommended_steps"] = json.loads(res["recommended_steps_json"] or "[]")
            res["agent_trace"] = json.loads(res["agent_trace_json"] or "[]")
            ticket["resolution"] = res
        else:
            ticket["resolution"] = None

        action_rows = conn.execute(
            "SELECT * FROM actions WHERE ticket_id = ? ORDER BY id ASC",
            (ticket_id,),
        ).fetchall()
        ticket["actions"] = [dict(r) for r in action_rows]

        audit_rows = conn.execute(
            "SELECT * FROM audit_logs WHERE ticket_id = ? ORDER BY id ASC",
            (ticket_id,),
        ).fetchall()
        audit_list = []
        for r in audit_rows:
            item = dict(r)
            item["metadata"] = json.loads(item["metadata_json"] or "{}")
            audit_list.append(item)
        ticket["audit_logs"] = audit_list

        return ticket
    finally:
        conn.close()


DATE_RANGE_HOURS = {
    "24h": 24,
    "48h": 48,
    "7d": 168,
}


def list_tickets(
    status: Optional[str] = None,
    category: Optional[str] = None,
    priority: Optional[str] = None,
    search: Optional[str] = None,
    date_range: Optional[str] = None,
    db_path: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """List tickets with optional status, category, priority, date range, and text search filters."""
    conn = get_connection(db_path)
    try:
        query = "SELECT * FROM tickets WHERE 1=1"
        params: List[Any] = []
        if status and status != "All":
            query += " AND status = ?"
            params.append(status)
        if category and category != "All":
            query += " AND category = ?"
            params.append(category)
        if priority and priority != "All":
            query += " AND priority = ?"
            params.append(priority)
        if date_range and date_range in DATE_RANGE_HOURS:
            cutoff = datetime.now(timezone.utc) - timedelta(hours=DATE_RANGE_HOURS[date_range])
            query += " AND created_at >= ?"
            params.append(cutoff.strftime("%Y-%m-%d %H:%M:%S UTC"))
        if search:
            escaped = (
                search.strip()
                .replace("\\", "\\\\")
                .replace("%", "\\%")
                .replace("_", "\\_")
            )
            like_term = f"%{escaped}%"
            query += (
                " AND (ticket_id LIKE ? ESCAPE '\\' OR driver_name LIKE ? ESCAPE '\\'"
                " OR email LIKE ? ESCAPE '\\' OR charger_id LIKE ? ESCAPE '\\'"
                " OR issue_description LIKE ? ESCAPE '\\')"
            )
            params.extend([like_term, like_term, like_term, like_term, like_term])

        query += " ORDER BY id DESC"
        rows = conn.execute(query, params).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def get_dashboard_metrics(db_path: Optional[str] = None) -> Dict[str, Any]:
    """Compute aggregate counts and distributions from SQLite for the operator dashboard."""
    conn = get_connection(db_path)
    try:
        total = conn.execute("SELECT COUNT(*) FROM tickets").fetchone()[0]
        open_count = conn.execute(
            "SELECT COUNT(*) FROM tickets WHERE status IN ('Open', 'In Review', 'Pending Approval')"
        ).fetchone()[0]
        resolved_count = conn.execute(
            "SELECT COUNT(*) FROM tickets WHERE status IN ('Resolved', 'Closed')"
        ).fetchone()[0]
        escalated_count = conn.execute(
            "SELECT COUNT(*) FROM tickets WHERE status = 'Escalated'"
        ).fetchone()[0]
        pending_approval_tickets = conn.execute(
            "SELECT COUNT(DISTINCT ticket_id) FROM actions WHERE requires_approval = 1 AND approval_status = 'Pending'"
        ).fetchone()[0]
        p1_tickets = conn.execute(
            "SELECT COUNT(*) FROM tickets WHERE priority = 'P1'"
        ).fetchone()[0]

        priority_rows = conn.execute(
            "SELECT COALESCE(priority, 'Unassigned') AS priority, COUNT(*) AS cnt FROM tickets GROUP BY priority"
        ).fetchall()
        priority_dist = {"P1": 0, "P2": 0, "P3": 0, "P4": 0}
        for r in priority_rows:
            if r["priority"] in priority_dist:
                priority_dist[r["priority"]] = r["cnt"]

        category_rows = conn.execute(
            "SELECT COALESCE(category, 'Uncategorized') AS category, COUNT(*) AS cnt FROM tickets GROUP BY category ORDER BY cnt DESC"
        ).fetchall()
        category_dist = {r["category"]: r["cnt"] for r in category_rows}

        recent_audit_rows = conn.execute(
            "SELECT * FROM audit_logs ORDER BY id DESC LIMIT 15"
        ).fetchall()
        recent_audits = [dict(r) for r in recent_audit_rows]

        pending_approvals = conn.execute(
            """
            SELECT a.*, t.driver_name, t.priority, t.category
            FROM actions a
            JOIN tickets t ON a.ticket_id = t.ticket_id
            WHERE a.requires_approval = 1 AND a.approval_status = 'Pending'
            ORDER BY a.id DESC
            """
        ).fetchall()

        return {
            "total_tickets": total,
            "open_tickets": open_count,
            "resolved_tickets": resolved_count,
            "escalated_tickets": escalated_count,
            "pending_approval_tickets": pending_approval_tickets,
            "p1_tickets": p1_tickets,
            "priority_distribution": priority_dist,
            "category_distribution": category_dist,
            "recent_audits": recent_audits,
            "pending_approvals": [dict(r) for r in pending_approvals],
        }
    finally:
        conn.close()
