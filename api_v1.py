"""Token-authenticated REST API (/api/v1). Never reads the session cookie."""

import jwt
from flask import Blueprint, current_app, g, jsonify, request

import jwt_auth
from auth import (
    authenticate_operator,
    get_operator_by_id,
    is_rate_limited,
    log_security_event,
    record_failed_attempt,
    reset_failed_attempts,
)
from database import get_ticket_details, list_tickets

api_v1 = Blueprint("api_v1", __name__, url_prefix="/api/v1")


def _db() -> str:
    return current_app.config["DATABASE_PATH"]


def _body() -> dict:
    data = request.get_json(silent=True)
    return data if isinstance(data, dict) else {}


@api_v1.before_request
def _check_configured():
    if not jwt_auth.is_configured():
        return jsonify({"error": "API disabled: set JWT_SECRET_KEY (32+ characters)."}), 503


@api_v1.post("/auth/token")
def token():
    data = _body()
    username, password = data.get("username"), data.get("password")
    if not isinstance(username, str) or not isinstance(password, str):
        return jsonify({"error": "username and password are required."}), 400
    username = username.strip()
    ip = request.remote_addr or "unknown"
    limit = int(current_app.config["LOGIN_RATE_LIMIT_MAX_ATTEMPTS"])
    window = int(current_app.config["LOGIN_RATE_LIMIT_WINDOW_SECONDS"])
    if is_rate_limited(ip, username, max_attempts=limit, window_seconds=window):
        return jsonify({"error": "Too many failed attempts. Try again later."}), 429
    operator = authenticate_operator(username, password, db_path=_db())
    if not operator:
        record_failed_attempt(ip, username, window_seconds=window)
        log_security_event("LOGIN_FAILED", username or "anonymous", "Failed API login.",
                           ip_address=ip, db_path=_db())
        return jsonify({"error": "Invalid username or password."}), 401
    reset_failed_attempts(ip, username)
    log_security_event("API_TOKEN_ISSUED", operator["username"], "API tokens issued.",
                       ip_address=ip, db_path=_db())
    return jsonify(jwt_auth.issue_token_pair(operator["id"], _db()))


def _refresh_claims():
    token_value = _body().get("refresh_token")
    if not isinstance(token_value, str):
        return None
    try:
        return jwt_auth.decode_token(token_value, "refresh")
    except jwt.InvalidTokenError:
        return None


@api_v1.post("/auth/refresh")
def refresh():
    claims = _refresh_claims()
    if not claims:
        return jsonify({"error": "Invalid or expired refresh token."}), 401
    operator_id = int(claims["sub"])
    if not jwt_auth.consume_refresh_token(claims["jti"], _db()):
        # A used token came back: assume it leaked and end every session.
        jwt_auth.revoke_all(operator_id, _db())
        return jsonify({"error": "Refresh token was already used or revoked."}), 401
    operator = get_operator_by_id(operator_id, db_path=_db())
    if not operator or not operator["is_active"]:
        return jsonify({"error": "Account is inactive."}), 401
    return jsonify(jwt_auth.issue_token_pair(operator_id, _db()))


@api_v1.post("/auth/logout")
def logout():
    claims = _refresh_claims()
    if claims:
        jwt_auth.consume_refresh_token(claims["jti"], _db())
    return jsonify({"status": "logged_out"})


@api_v1.get("/me")
@jwt_auth.jwt_required()
def me():
    return jsonify({k: g.api_user[k] for k in ("id", "username", "role")})


@api_v1.get("/tickets")
@jwt_auth.jwt_required()
def tickets():
    return jsonify({"tickets": list_tickets(
        status=request.args.get("status", "All"),
        priority=request.args.get("priority", "All"),
        search=request.args.get("search", ""),
        db_path=_db(),
    )})


@api_v1.get("/tickets/<ticket_id>")
@jwt_auth.jwt_required()
def ticket(ticket_id):
    found = get_ticket_details(ticket_id, db_path=_db())
    if not found:
        return jsonify({"error": "Ticket not found"}), 404
    return jsonify(found)
