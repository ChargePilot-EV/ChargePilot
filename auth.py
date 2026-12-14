"""Authentication, RBAC, login rate-limiting, and security audit helpers for ChargePilot."""

import json
import os
import re
import sqlite3
import threading
import time
from functools import wraps
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

from flask import abort, current_app, g, has_app_context, jsonify, redirect, request, session, url_for
from werkzeug.security import check_password_hash, generate_password_hash

from cache_backend import (
    redis_rate_limit_check,
    redis_rate_limit_record,
    redis_rate_limit_reset,
)
from database import get_connection, utc_now_iso

VALID_ROLES = ("Admin", "Operator", "Viewer")
USERNAME_REGEX = re.compile(r"^[a-zA-Z0-9_.-]{3,50}$")
MIN_PASSWORD_LENGTH = 8

_RATE_LOCK = threading.Lock()
_BOOTSTRAP_LOCK = threading.Lock()
_FAILED_ATTEMPTS: Dict[Tuple[str, str], List[float]] = {}
_IP_ATTEMPTS: Dict[str, List[float]] = {}


def clear_rate_limit_state() -> None:
    """Reset in-memory login rate-limit state (used in tests or after successful login)."""
    with _RATE_LOCK:
        _FAILED_ATTEMPTS.clear()
        _IP_ATTEMPTS.clear()


def _auth_redis_cfg() -> Tuple[str, float]:
    if not has_app_context():
        return "", 1.5
    return (
        (current_app.config.get("REDIS_URL") or "").strip(),
        float(current_app.config.get("REDIS_TIMEOUT_SECONDS", 1.5)),
    )


def is_rate_limited(
    ip_address: str,
    username: str,
    max_attempts: int = 5,
    window_seconds: int = 300,
) -> bool:
    """Return True if (ip, username) or overall IP exceeded failed attempt thresholds."""
    redis_url, redis_timeout = _auth_redis_cfg()
    if redis_url:
        r_res = redis_rate_limit_check(
            ip_address,
            username,
            max_attempts=max_attempts,
            window_seconds=window_seconds,
            redis_url=redis_url,
            timeout_seconds=redis_timeout,
        )
        if r_res is not None:
            return r_res

    ip_key = ip_address or "unknown"
    key = (ip_key, (username or "").strip().lower())
    now = time.monotonic()
    cutoff = now - window_seconds
    max_ip_attempts = max(max_attempts * 3, max_attempts)
    with _RATE_LOCK:
        recent = [ts for ts in _FAILED_ATTEMPTS.get(key, []) if ts >= cutoff]
        _FAILED_ATTEMPTS[key] = recent
        ip_recent = [ts for ts in _IP_ATTEMPTS.get(ip_key, []) if ts >= cutoff]
        _IP_ATTEMPTS[ip_key] = ip_recent
        return len(recent) >= max_attempts or len(ip_recent) >= max_ip_attempts


def record_failed_attempt(
    ip_address: str,
    username: str,
    window_seconds: int = 300,
) -> int:
    """Record a failed login timestamp and return current failure count in window."""
    redis_url, redis_timeout = _auth_redis_cfg()
    if redis_url:
        redis_rate_limit_record(
            ip_address,
            username,
            window_seconds=window_seconds,
            redis_url=redis_url,
            timeout_seconds=redis_timeout,
        )

    ip_key = ip_address or "unknown"
    key = (ip_key, (username or "").strip().lower())
    now = time.monotonic()
    cutoff = now - window_seconds
    with _RATE_LOCK:
        recent = [ts for ts in _FAILED_ATTEMPTS.get(key, []) if ts >= cutoff]
        recent.append(now)
        _FAILED_ATTEMPTS[key] = recent
        ip_recent = [ts for ts in _IP_ATTEMPTS.get(ip_key, []) if ts >= cutoff]
        ip_recent.append(now)
        _IP_ATTEMPTS[ip_key] = ip_recent
        return len(recent)


def reset_failed_attempts(ip_address: str, username: str) -> None:
    """Clear failed login counters for (ip, username) after a valid login."""
    redis_url, redis_timeout = _auth_redis_cfg()
    if redis_url:
        redis_rate_limit_reset(
            ip_address,
            username,
            redis_url=redis_url,
            timeout_seconds=redis_timeout,
        )
    key = (ip_address or "unknown", (username or "").strip().lower())
    with _RATE_LOCK:
        _FAILED_ATTEMPTS.pop(key, None)


def is_safe_redirect_url(target: Optional[str]) -> bool:
    """Allow only relative internal paths to prevent open-redirect attacks."""
    if not target or not isinstance(target, str):
        return False
    cleaned = target.strip()
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in cleaned):
        return False
    if not cleaned.startswith("/") or cleaned.startswith("//") or "\\" in cleaned:
        return False
    parsed = urlparse(cleaned)
    return not parsed.scheme and not parsed.netloc


def log_security_event(
    event_type: str,
    actor: str,
    details: str,
    target_username: Optional[str] = None,
    ip_address: Optional[str] = None,
    metadata: Optional[Dict[str, Any]] = None,
    db_path: Optional[str] = None,
) -> None:
    """Write an immutable security/authentication audit event without sensitive secrets."""
    conn = get_connection(db_path)
    try:
        conn.execute(
            """
            INSERT INTO security_audit_logs (
                event_type, actor, target_username, ip_address, details, metadata_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                event_type,
                actor,
                target_username,
                ip_address,
                details,
                json.dumps(metadata or {}, ensure_ascii=False),
                utc_now_iso(),
            ),
        )
        conn.commit()
    finally:
        conn.close()


def list_security_events(limit: int = 50, db_path: Optional[str] = None) -> List[Dict[str, Any]]:
    """Return recent security audit log events ordered newest-first."""
    conn = get_connection(db_path)
    try:
        rows = conn.execute(
            "SELECT * FROM security_audit_logs ORDER BY id DESC LIMIT ?",
            (int(limit),),
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def validate_username_password(username: str, password: str) -> Optional[str]:
    """Validate username format and minimum password strength."""
    u = (username or "").strip()
    if not USERNAME_REGEX.match(u):
        return "Username must be 3-50 characters using letters, numbers, '.', '_', or '-'."
    if not password or len(password) < MIN_PASSWORD_LENGTH:
        return f"Password must be at least {MIN_PASSWORD_LENGTH} characters long."
    return None


def create_operator(
    username: str,
    password: str,
    role: str = "Operator",
    db_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Create a new operator account with a Werkzeug password hash."""
    cleaned_username = (username or "").strip()
    err = validate_username_password(cleaned_username, password)
    if err:
        raise ValueError(err)
    if role not in VALID_ROLES:
        raise ValueError(f"Role must be one of {', '.join(VALID_ROLES)}.")

    now = utc_now_iso()
    pw_hash = generate_password_hash(password)
    conn = get_connection(db_path)
    try:
        conn.execute(
            """
            INSERT INTO operators (username, password_hash, role, is_active, created_at, updated_at)
            VALUES (?, ?, ?, 1, ?, ?)
            """,
            (cleaned_username, pw_hash, role, now, now),
        )
        conn.commit()
        row = conn.execute(
            "SELECT id, username, role, is_active, created_at, updated_at, last_login_at FROM operators WHERE username = ?",
            (cleaned_username,),
        ).fetchone()
        return dict(row)
    finally:
        conn.close()


def has_active_admin(db_path: Optional[str] = None) -> bool:
    """Return True if at least one active Admin account exists in SQLite."""
    conn = get_connection(db_path)
    try:
        cnt = conn.execute(
            "SELECT COUNT(*) FROM operators WHERE role = 'Admin' AND is_active = 1"
        ).fetchone()[0]
        return int(cnt) > 0
    finally:
        conn.close()


def bootstrap_initial_admin(
    username: str,
    password: str,
    db_path: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Create the initial Admin account ONLY when no Admin account exists.
    Uses both a process lock and SQLite BEGIN IMMEDIATE to prevent concurrent race conditions.
    """
    cleaned_username = (username or "").strip()
    err = validate_username_password(cleaned_username, password)
    if err:
        raise ValueError(err)

    now = utc_now_iso()
    pw_hash = generate_password_hash(password)
    with _BOOTSTRAP_LOCK:
        conn = get_connection(db_path)
        try:
            conn.execute("BEGIN IMMEDIATE")
            existing_admins = conn.execute(
                "SELECT COUNT(*) FROM operators WHERE role = 'Admin'"
            ).fetchone()[0]
            if int(existing_admins) > 0:
                conn.rollback()
                raise RuntimeError("An administrator account already exists. Initial bootstrap is disabled.")

            conn.execute(
                """
                INSERT INTO operators (username, password_hash, role, is_active, created_at, updated_at)
                VALUES (?, ?, 'Admin', 1, ?, ?)
                """,
                (cleaned_username, pw_hash, now, now),
            )
            conn.commit()
            row = conn.execute(
                "SELECT id, username, role, is_active, created_at, updated_at, last_login_at FROM operators WHERE username = ?",
                (cleaned_username,),
            ).fetchone()
            return dict(row)
        except Exception:
            try:
                conn.rollback()
            except sqlite3.Error:
                pass
            raise
        finally:
            conn.close()


def bootstrap_admin_from_env(db_path: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """
    Optionally provision the initial Admin from CHARGEPILOT_INITIAL_ADMIN_USERNAME and
    CHARGEPILOT_INITIAL_ADMIN_PASSWORD environment variables when no Admin exists.
    """
    env_user = (os.getenv("CHARGEPILOT_INITIAL_ADMIN_USERNAME") or "").strip()
    env_pass = os.getenv("CHARGEPILOT_INITIAL_ADMIN_PASSWORD") or ""
    if not env_user or not env_pass:
        return None
    if has_active_admin(db_path=db_path):
        return None
    try:
        created = bootstrap_initial_admin(env_user, env_pass, db_path=db_path)
    except (RuntimeError, ValueError, sqlite3.IntegrityError):
        return None

    log_security_event(
        "ACCOUNT_CREATED",
        "ENV:bootstrap",
        f"Bootstrapped initial Admin account '{created['username']}' from environment configuration.",
        target_username=created["username"],
        db_path=db_path,
    )
    return created


def authenticate_operator(
    username: str,
    password: str,
    db_path: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Verify credentials and return active operator dict (without password_hash) or None."""
    cleaned = (username or "").strip()
    if not cleaned or not password:
        return None
    conn = get_connection(db_path)
    try:
        row = conn.execute(
            "SELECT * FROM operators WHERE username = ?",
            (cleaned,),
        ).fetchone()
        if not row or not row["is_active"]:
            return None
        if not check_password_hash(row["password_hash"], password):
            return None
        now = utc_now_iso()
        conn.execute(
            "UPDATE operators SET last_login_at = ?, updated_at = ? WHERE id = ?",
            (now, now, row["id"]),
        )
        conn.commit()
        return {
            "id": row["id"],
            "username": row["username"],
            "role": row["role"],
            "is_active": bool(row["is_active"]),
            "last_login_at": now,
        }
    finally:
        conn.close()


def get_operator_by_id(operator_id: int, db_path: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """Fetch operator summary by ID (excluding password_hash)."""
    conn = get_connection(db_path)
    try:
        row = conn.execute(
            "SELECT id, username, role, is_active, created_at, updated_at, last_login_at FROM operators WHERE id = ?",
            (int(operator_id),),
        ).fetchone()
        return dict(row) if row else None
    finally:
        conn.close()


def list_operators(db_path: Optional[str] = None) -> List[Dict[str, Any]]:
    """List all operator accounts without exposing password hashes."""
    conn = get_connection(db_path)
    try:
        rows = conn.execute(
            "SELECT id, username, role, is_active, created_at, updated_at, last_login_at FROM operators ORDER BY id ASC"
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def update_operator_role(
    operator_id: int, new_role: str, db_path: Optional[str] = None
) -> Optional[Dict[str, Any]]:
    """Update an operator's RBAC role."""
    if new_role not in VALID_ROLES:
        raise ValueError(f"Role must be one of {', '.join(VALID_ROLES)}.")
    now = utc_now_iso()
    conn = get_connection(db_path)
    try:
        conn.execute(
            "UPDATE operators SET role = ?, updated_at = ? WHERE id = ?",
            (new_role, now, int(operator_id)),
        )
        conn.commit()
    finally:
        conn.close()
    return get_operator_by_id(operator_id, db_path=db_path)


def set_operator_active(
    operator_id: int, is_active: bool, db_path: Optional[str] = None
) -> Optional[Dict[str, Any]]:
    """Activate or deactivate an operator account."""
    now = utc_now_iso()
    conn = get_connection(db_path)
    try:
        conn.execute(
            "UPDATE operators SET is_active = ?, updated_at = ? WHERE id = ?",
            (1 if is_active else 0, now, int(operator_id)),
        )
        conn.commit()
    finally:
        conn.close()
    return get_operator_by_id(operator_id, db_path=db_path)


def _is_api_request() -> bool:
    return (
        request.path.startswith("/api/")
        or request.path == "/acn/predict-kwh"
        or request.is_json
    )


def load_authenticated_user(db_path: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """Load current operator from session, enforcing expiration and active status."""
    g.current_user = None
    if not current_app.config.get("AUTH_ENABLED", True):
        return None

    operator_id = session.get("operator_id")
    if not operator_id:
        return None

    expires_at = session.get("auth_expires_at")
    if not expires_at or time.time() > float(expires_at):
        expired_user = session.get("operator_username", "unknown")
        session.clear()
        log_security_event(
            "SESSION_EXPIRED",
            expired_user,
            "Operator session expired and was cleared.",
            target_username=expired_user,
            ip_address=request.remote_addr,
            db_path=db_path,
        )
        return None

    op = get_operator_by_id(operator_id, db_path=db_path)
    if not op or not op["is_active"]:
        deactivated_user = session.get("operator_username", "unknown")
        session.clear()
        log_security_event(
            "SESSION_INVALIDATED",
            deactivated_user,
            "Session invalidated because account is missing or deactivated.",
            target_username=deactivated_user,
            ip_address=request.remote_addr,
            db_path=db_path,
        )
        return None

    g.current_user = op
    return op


def get_actor_label(default: str = "Operator") -> str:
    """Return 'username (Role)' when authenticated, or default fallback."""
    user = getattr(g, "current_user", None)
    if user:
        return f"{user['username']} ({user['role']})"
    return default


def login_required(view_func):
    """Require an authenticated active operator when AUTH_ENABLED is True."""
    @wraps(view_func)
    def wrapped(*args, **kwargs):
        if not current_app.config.get("AUTH_ENABLED", True):
            return view_func(*args, **kwargs)
        if not getattr(g, "current_user", None):
            if _is_api_request():
                return jsonify({"error": "Authentication required."}), 401
            next_target = request.full_path.rstrip("?") if request.query_string else request.path
            return redirect(url_for("login", next=next_target))
        return view_func(*args, **kwargs)
    return wrapped


def roles_required(*allowed_roles: str):
    """Require authenticated operator to hold one of allowed_roles when AUTH_ENABLED is True."""
    def decorator(view_func):
        @wraps(view_func)
        def wrapped(*args, **kwargs):
            if not current_app.config.get("AUTH_ENABLED", True):
                return view_func(*args, **kwargs)
            user = getattr(g, "current_user", None)
            if not user:
                if _is_api_request():
                    return jsonify({"error": "Authentication required."}), 401
                next_target = request.full_path.rstrip("?") if request.query_string else request.path
                return redirect(url_for("login", next=next_target))
            if user["role"] not in allowed_roles:
                log_security_event(
                    "ACCESS_DENIED",
                    get_actor_label(),
                    f"Role '{user['role']}' denied access to {request.method} {request.path}.",
                    ip_address=request.remote_addr,
                    db_path=current_app.config.get("DATABASE_PATH"),
                )
                if _is_api_request():
                    return jsonify({"error": "Insufficient permissions for this action."}), 403
                abort(403)
            return view_func(*args, **kwargs)
        return wrapped
    return decorator
