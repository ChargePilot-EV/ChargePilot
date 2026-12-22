"""JWT access and rotating refresh tokens for the ChargePilot REST API."""

import time
import uuid
from functools import wraps

import jwt
from flask import current_app, g, jsonify, request

from auth import get_operator_by_id, log_security_event
from database import get_connection

ALGORITHM = "HS256"
ISSUER = "chargepilot"
MIN_SECRET_LENGTH = 32


def is_configured() -> bool:
    return len(current_app.config.get("JWT_SECRET_KEY") or "") >= MIN_SECRET_LENGTH


def _encode(operator_id: int, token_type: str, lifetime: int, jti: str) -> str:
    now = int(time.time())
    claims = {
        "iss": ISSUER,
        "sub": str(operator_id),
        "type": token_type,
        "jti": jti,
        "iat": now,
        "exp": now + lifetime,
    }
    return jwt.encode(claims, current_app.config["JWT_SECRET_KEY"], algorithm=ALGORITHM)


def decode_token(token: str, token_type: str) -> dict:
    """Return verified claims, or raise jwt.InvalidTokenError."""
    claims = jwt.decode(
        token,
        current_app.config["JWT_SECRET_KEY"],
        algorithms=[ALGORITHM],
        issuer=ISSUER,
        options={"require": ["exp", "iat", "sub", "jti", "iss"]},
    )
    if claims.get("type") != token_type:
        raise jwt.InvalidTokenError("Wrong token type.")
    return claims


def issue_token_pair(operator_id: int, db_path: str) -> dict:
    access_ttl = int(current_app.config["JWT_ACCESS_SECONDS"])
    refresh_ttl = int(current_app.config["JWT_REFRESH_SECONDS"])
    refresh_jti = uuid.uuid4().hex
    conn = get_connection(db_path)
    try:
        conn.execute("DELETE FROM jwt_refresh_tokens WHERE expires_at < ?", (int(time.time()),))
        conn.execute(
            "INSERT INTO jwt_refresh_tokens (jti, operator_id, expires_at) VALUES (?, ?, ?)",
            (refresh_jti, operator_id, int(time.time()) + refresh_ttl),
        )
        conn.commit()
    finally:
        conn.close()
    return {
        "access_token": _encode(operator_id, "access", access_ttl, uuid.uuid4().hex),
        "refresh_token": _encode(operator_id, "refresh", refresh_ttl, refresh_jti),
        "token_type": "Bearer",
        "expires_in": access_ttl,
    }


def consume_refresh_token(jti: str, db_path: str) -> bool:
    """Atomically revoke a refresh token. False if it was already used or unknown."""
    conn = get_connection(db_path)
    try:
        cur = conn.execute(
            "UPDATE jwt_refresh_tokens SET revoked = 1 WHERE jti = ? AND revoked = 0", (jti,)
        )
        conn.commit()
        return cur.rowcount == 1
    finally:
        conn.close()


def revoke_all(operator_id: int, db_path: str) -> None:
    conn = get_connection(db_path)
    try:
        conn.execute(
            "UPDATE jwt_refresh_tokens SET revoked = 1 WHERE operator_id = ?", (operator_id,)
        )
        conn.commit()
    finally:
        conn.close()


def jwt_required(*allowed_roles: str):
    """Require a valid Bearer access token. Role and active state are read live from the DB."""
    def decorator(view):
        @wraps(view)
        def wrapped(*args, **kwargs):
            scheme, _, token = request.headers.get("Authorization", "").partition(" ")
            if scheme.lower() != "bearer" or not token:
                return jsonify({"error": "Bearer token required."}), 401
            db_path = current_app.config["DATABASE_PATH"]
            try:
                claims = decode_token(token.strip(), "access")
                operator = get_operator_by_id(int(claims["sub"]), db_path=db_path)
            except (jwt.InvalidTokenError, ValueError):
                return jsonify({"error": "Invalid or expired token."}), 401
            if not operator or not operator["is_active"]:
                return jsonify({"error": "Account is inactive."}), 401
            if allowed_roles and operator["role"] not in allowed_roles:
                log_security_event(
                    "ACCESS_DENIED",
                    f"{operator['username']} ({operator['role']})",
                    f"API access denied to {request.method} {request.path}.",
                    ip_address=request.remote_addr,
                    db_path=db_path,
                )
                return jsonify({"error": "Insufficient permissions for this action."}), 403
            g.api_user = operator
            return view(*args, **kwargs)
        return wrapped
    return decorator
