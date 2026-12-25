"""Flask application entry point for ChargePilot – AI-Powered EV Ticket Resolution Agent."""

import csv
import io
import os
import re
import secrets
import sqlite3
import tempfile
import driver_tracking as tracking
import jwt_auth
import milestone4
import time
from typing import Optional

import click
from flask import (
    Flask,
    Response,
    abort,
    flash,
    g,
    jsonify,
    redirect,
    render_template,
    request,
    session,
    url_for,
)
from flask_wtf.csrf import CSRFError, CSRFProtect
from werkzeug.middleware.proxy_fix import ProxyFix

from acn_analytics import get_acn_analytics
from acn_idle_analytics import get_deep_idle_analytics
from acn_ingestion import import_acn_dataset
from acn_ml import load_kwh_metrics, predict_session_kwh
from action_engine import process_operator_decision
from agents import ChargePilotOrchestrator
from api_v1 import api_v1
from audit import log_audit_event
from charging_optimizer import clear_optimizer_cache, recommend_charging_plan
from classifier import classify_confidence_band
from cache_backend import ping_redis
from auth import (
    VALID_ROLES,
    authenticate_operator,
    bootstrap_admin_from_env,
    bootstrap_initial_admin,
    create_operator,
    get_actor_label,
    get_operator_by_id,
    has_active_admin,
    is_rate_limited,
    is_safe_redirect_url,
    list_operators,
    list_security_events,
    load_authenticated_user,
    log_security_event,
    login_required,
    record_failed_attempt,
    reset_failed_attempts,
    roles_required,
    set_operator_active,
    update_operator_role,
)
from classifier import TicketClassifier, train_and_save_model, validate_issue_description
from config import Config
from integrations.jira_services import JiraClient
from database import (
    create_ticket,
    get_connection,
    get_dashboard_metrics,
    get_ticket_details,
    init_db,
    list_tickets,
    update_ticket_status,
)

EMAIL_REGEX = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def _sanitize_csv_cell(value: object) -> str:
    """Escape CSV cells that could trigger spreadsheet formula execution."""
    text = "" if value is None else str(value)
    if text and text[0] in ("=", "+", "-", "@", "\t", "\r"):
        return "'" + text
    return text


def create_app(test_config: Optional[dict] = None) -> Flask:
    """Application factory for ChargePilot."""
    app = Flask(__name__)
    app.config.from_object(Config)
    if test_config:
        app.config.update(test_config)
        if app.config.get("TESTING", False):
            if "AUTH_ENABLED" not in test_config:
                app.config["AUTH_ENABLED"] = False
            if "WTF_CSRF_ENABLED" not in test_config:
                app.config["WTF_CSRF_ENABLED"] = False

    csrf = CSRFProtect(app)
    proxy_hops = int(app.config.get("TRUST_PROXY_COUNT", 0))
    if proxy_hops > 0:
        app.wsgi_app = ProxyFix(
            app.wsgi_app,
            x_for=proxy_hops,
            x_proto=proxy_hops,
            x_host=proxy_hops,
            x_port=proxy_hops,
        )

    db_path = app.config["DATABASE_PATH"]
    model_path = app.config["MODEL_PATH"]

    init_db(db_path=db_path)
    if app.config.get("AUTH_ENABLED", True):
        bootstrap_admin_from_env(db_path=db_path)

    if not os.path.exists(model_path):
        train_and_save_model(model_path=model_path)

    classifier = TicketClassifier(model_path=model_path)
    orchestrator = ChargePilotOrchestrator(
        classifier=classifier,
        db_path=db_path,
        ocpp_path=app.config.get("OCPP_LOGS_PATH", Config.OCPP_LOGS_PATH),
        sessions_path=app.config.get("SESSIONS_PATH", Config.SESSIONS_PATH),
        payments_path=app.config.get("PAYMENTS_PATH", Config.PAYMENTS_PATH),
        jira_client=JiraClient(
            site_url=app.config.get("JIRA_SITE_URL", Config.JIRA_SITE_URL),
            project_key=app.config.get("JIRA_PROJECT_KEY", Config.JIRA_PROJECT_KEY),
            email=app.config.get("JIRA_EMAIL", Config.JIRA_EMAIL),
            api_token=app.config.get("JIRA_API_TOKEN", Config.JIRA_API_TOKEN),
            cloud_id=app.config.get("JIRA_CLOUD_ID", Config.JIRA_CLOUD_ID),
            issue_type=app.config.get("JIRA_ISSUE_TYPE", Config.JIRA_ISSUE_TYPE),
            timeout=app.config.get(
                "JIRA_TIMEOUT_SECONDS", Config.JIRA_TIMEOUT_SECONDS
            ),
        ),
        jira_enabled=app.config.get("JIRA_ENABLED", Config.JIRA_ENABLED),
    )

    if not app.config.get("TESTING", False):
        secret_val = str(app.config.get("SECRET_KEY") or "")
        is_default_secret = (
            secret_val == "chargepilot-dev-secret-change-in-production"
            or len(secret_val) < 16
        )
        if is_default_secret:
            if app.config.get("PRODUCTION_STRICT", False):
                raise RuntimeError(
                    "Production startup blocked: set a strong SECRET_KEY (>= 16 chars) in environment/.env."
                )
            app.logger.warning(
                "ChargePilot is using the default development SECRET_KEY. Set SECRET_KEY in .env before production use."
            )
        _seed_initial_tickets_if_empty(db_path, orchestrator)
        if app.config.get("DEMO_SEED_ACN_SAMPLE", False):
            _seed_acn_sample_if_empty(
                db_path,
                app.config.get("ACN_SAMPLE_PATH", Config.ACN_SAMPLE_PATH),
            )

    # Bearer-token API: no cookies are used, so CSRF does not apply.
    csrf.exempt(api_v1)
    app.register_blueprint(api_v1)

    @app.before_request
    def _load_user():
        g.csp_nonce = secrets.token_urlsafe(16)
        load_authenticated_user(db_path=db_path)

    @app.after_request
    def _apply_security_headers(response):
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
        if app.config.get("CSP_ENABLED", True):
            nonce = getattr(g, "csp_nonce", "")
            csp = (
                "default-src 'self'; "
                f"script-src 'self' 'nonce-{nonce}' https://cdn.jsdelivr.net; "
                "style-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net; "
                "img-src 'self' data:; "
                "font-src 'self' https://cdn.jsdelivr.net; "
                "connect-src 'self' https://cdn.jsdelivr.net; "
                "object-src 'none'; "
                "frame-ancestors 'none'; "
                "base-uri 'self'; "
                "form-action 'self'"
            )
            response.headers.setdefault("Content-Security-Policy", csp)
        if app.config.get("HSTS_ENABLED", False) and app.config.get(
            "SESSION_COOKIE_SECURE", False
        ):
            response.headers.setdefault(
                "Strict-Transport-Security", "max-age=31536000; includeSubDomains"
            )
        if (
            getattr(g, "current_user", None)
            or request.path in ("/", "/setup-admin")
            or request.path.startswith(
                ("/track", "/feedback", "/confirmation", "/login", "/logout", "/admin", "/tickets", "/dashboard", "/actions", "/acn", "/api")
            )
        ):
            response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, private"
            response.headers["Pragma"] = "no-cache"
        return response

    @app.context_processor
    def _inject_auth_context():
        user = getattr(g, "current_user", None)
        auth_enabled = bool(app.config.get("AUTH_ENABLED", True))
        can_operate = (not auth_enabled) or bool(
            user and user.get("role") in ("Admin", "Operator")
        )
        return {
            "current_user": user,
            "auth_enabled": auth_enabled,
            "can_operate": can_operate,
            "csp_nonce": getattr(g, "csp_nonce", ""),
            "selected_ticket_id": session.get("selected_ticket_id") if (user or not auth_enabled) else None,
        }

    @app.errorhandler(CSRFError)
    def _handle_csrf_error(exc):
        app.logger.warning("CSRF validation failed on %s: %s", request.path, exc.description)
        if (
            request.path.startswith("/api/")
            or request.path == "/acn/predict-kwh"
            or request.is_json
        ):
            return jsonify({"error": "Invalid or missing CSRF token."}), 400
        return render_template(
            "403.html",
            error_title="400 Bad Request",
            error_message="Invalid or missing CSRF security token. Please reload the page and try again.",
        ), 400

    @app.errorhandler(403)
    def _handle_forbidden(_exc):
        if (
            request.path.startswith("/api/")
            or request.path == "/acn/predict-kwh"
            or request.is_json
        ):
            return jsonify({"error": "Insufficient permissions for this action."}), 403
        return render_template(
            "403.html",
            error_title="403 Forbidden",
            error_message="Your role does not permit this operation.",
        ), 403

    @app.errorhandler(404)
    def _handle_not_found(_exc):
        if (
            request.path.startswith("/api/")
            or request.path == "/acn/predict-kwh"
            or request.is_json
        ):
            return jsonify({"error": "Resource not found."}), 404
        return render_template(
            "403.html",
            error_title="404 Not Found",
            error_message="The requested page or resource could not be found.",
        ), 404

    @app.errorhandler(500)
    def _handle_internal_error(_exc):
        if (
            request.path.startswith("/api/")
            or request.path == "/acn/predict-kwh"
            or request.is_json
        ):
            return jsonify({"error": "An internal server error occurred."}), 500
        return render_template(
            "403.html",
            error_title="500 Internal Server Error",
            error_message="An unexpected error occurred. Please contact an administrator.",
        ), 500

    @app.route("/login", methods=["GET", "POST"])
    def login():
        """Operator, Admin, and Viewer login with rate limiting and secure session setup."""
        if getattr(g, "current_user", None):
            return redirect(url_for("dashboard"))

        next_url = request.args.get("next") or request.form.get("next") or ""
        if request.method == "POST":
            username = (request.form.get("username") or "").strip()
            password = request.form.get("password") or ""
            ip_addr = request.remote_addr or "unknown"
            max_attempts = int(app.config.get("LOGIN_RATE_LIMIT_MAX_ATTEMPTS", 5))
            window_sec = int(app.config.get("LOGIN_RATE_LIMIT_WINDOW_SECONDS", 300))

            if is_rate_limited(ip_addr, username, max_attempts=max_attempts, window_seconds=window_sec):
                log_security_event(
                    "LOGIN_RATE_LIMITED",
                    username or "anonymous",
                    "Login blocked due to excessive failed attempts.",
                    target_username=username or None,
                    ip_address=ip_addr,
                    db_path=db_path,
                )
                return (
                    render_template(
                        "login.html",
                        error="Too many failed login attempts. Please wait a few minutes and try again.",
                        next_url=next_url,
                        needs_initial_setup=(
                            bool(app.config.get("ALLOW_WEB_ADMIN_SETUP", True))
                            and not has_active_admin(db_path=db_path)
                        ),
                    ),
                    429,
                )

            operator = authenticate_operator(username, password, db_path=db_path)
            if not operator:
                record_failed_attempt(ip_addr, username, window_seconds=window_sec)
                log_security_event(
                    "LOGIN_FAILED",
                    username or "anonymous",
                    "Failed login attempt with invalid credentials or inactive account.",
                    target_username=username or None,
                    ip_address=ip_addr,
                    db_path=db_path,
                )
                return (
                    render_template(
                        "login.html",
                        error="Invalid username or password.",
                        next_url=next_url,
                        needs_initial_setup=not has_active_admin(db_path=db_path),
                    ),
                    401,
                )

            reset_failed_attempts(ip_addr, username)
            preserved_csrf = session.get("csrf_token")
            session.clear()
            if preserved_csrf:
                session["csrf_token"] = preserved_csrf
            session.permanent = True
            lifetime_sec = int(app.config["PERMANENT_SESSION_LIFETIME"].total_seconds())
            session["operator_id"] = operator["id"]
            session["operator_username"] = operator["username"]
            session["operator_role"] = operator["role"]
            session["auth_expires_at"] = time.time() + lifetime_sec

            log_security_event(
                "LOGIN_SUCCESS",
                f"{operator['username']} ({operator['role']})",
                "Operator signed in successfully.",
                target_username=operator["username"],
                ip_address=ip_addr,
                db_path=db_path,
            )
            flash(f"Signed in as {operator['username']} ({operator['role']}).", "success")
            if is_safe_redirect_url(next_url):
                return redirect(next_url)
            return redirect(url_for("dashboard"))

        return render_template(
            "login.html",
            error=None,
            next_url=next_url,
            needs_initial_setup=(
                bool(app.config.get("ALLOW_WEB_ADMIN_SETUP", True))
                and not has_active_admin(db_path=db_path)
            ),
        )

    @app.route("/setup-admin", methods=["GET", "POST"])
    def setup_admin():
        """
        One-time initial Administrator bootstrap route.
        Strictly disabled (403 on POST, redirect on GET) once any Admin exists,
        or when ALLOW_WEB_ADMIN_SETUP=0 in production.
        """
        if not app.config.get("ALLOW_WEB_ADMIN_SETUP", True):
            abort(403)
        if has_active_admin(db_path=db_path):
            if request.method == "POST":
                abort(403)
            flash("Initial administrator setup is already complete. Please sign in.", "info")
            return redirect(url_for("login"))

        if request.method == "POST":
            username = (request.form.get("username") or "").strip()
            password = request.form.get("password") or ""
            confirm_password = request.form.get("confirm_password") or ""

            if password != confirm_password:
                return (
                    render_template(
                        "setup_admin.html",
                        error="Password and confirmation do not match.",
                        username_value=username,
                    ),
                    400,
                )

            try:
                created = bootstrap_initial_admin(username, password, db_path=db_path)
            except RuntimeError:
                abort(403)
            except (ValueError, sqlite3.IntegrityError) as exc:
                return (
                    render_template(
                        "setup_admin.html",
                        error=str(exc),
                        username_value=username,
                    ),
                    400,
                )

            log_security_event(
                "ACCOUNT_CREATED",
                "Setup:first-admin",
                f"Provisioned initial Admin account '{created['username']}' via one-time setup.",
                target_username=created["username"],
                ip_address=request.remote_addr,
                db_path=db_path,
            )
            flash(
                f"Initial Admin account '{created['username']}' created. Please sign in.",
                "success",
            )
            return redirect(url_for("login"))

        return render_template("setup_admin.html", error=None, username_value="")

    @app.route("/logout", methods=["POST"])
    @login_required
    def logout():
        """Invalidate the current operator session and record logout audit event."""
        actor = get_actor_label("Operator")
        target = getattr(g, "current_user", None)
        target_name = target["username"] if target else None
        log_security_event(
            "LOGOUT",
            actor,
            "Operator signed out and session was invalidated.",
            target_username=target_name,
            ip_address=request.remote_addr,
            db_path=db_path,
        )
        session.clear()
        flash("You have been signed out.", "info")
        return redirect(url_for("login"))

    @app.route("/admin/users", methods=["GET"])
    @roles_required("Admin")
    def admin_users():
        """Admin-only user management and security audit trail view."""
        operators = list_operators(db_path=db_path)
        security_events = list_security_events(limit=50, db_path=db_path)
        return render_template(
            "admin_users.html",
            operators=operators,
            roles=VALID_ROLES,
            security_events=security_events,
        )

    @app.route("/admin/users/create", methods=["POST"])
    @roles_required("Admin")
    def admin_create_user():
        """Create a new Admin, Operator, or Viewer account."""
        username = (request.form.get("username") or "").strip()
        password = request.form.get("password") or ""
        role = (request.form.get("role") or "Operator").strip()
        try:
            created = create_operator(username, password, role=role, db_path=db_path)
        except sqlite3.IntegrityError:
            flash(f"Username '{username}' already exists.", "danger")
            return redirect(url_for("admin_users"))
        except ValueError as exc:
            flash(str(exc), "danger")
            return redirect(url_for("admin_users"))

        log_security_event(
            "ACCOUNT_CREATED",
            get_actor_label("Admin"),
            f"Created account '{created['username']}' with role '{created['role']}'.",
            target_username=created["username"],
            ip_address=request.remote_addr,
            db_path=db_path,
        )
        flash(f"Account '{created['username']}' ({created['role']}) created.", "success")
        return redirect(url_for("admin_users"))

    @app.route("/admin/users/<int:operator_id>/role", methods=["POST"])
    @roles_required("Admin")
    def admin_change_role(operator_id: int):
        """Change an operator's RBAC role."""
        new_role = (request.form.get("role") or "").strip()
        target = get_operator_by_id(operator_id, db_path=db_path)
        if not target:
            flash("Operator account not found.", "warning")
            return redirect(url_for("admin_users"))
        current_user = getattr(g, "current_user", None)
        if current_user and current_user["id"] == operator_id and new_role != "Admin":
            flash("You cannot demote your own active Admin session.", "danger")
            return redirect(url_for("admin_users"))

        try:
            updated = update_operator_role(operator_id, new_role, db_path=db_path)
        except ValueError as exc:
            flash(str(exc), "danger")
            return redirect(url_for("admin_users"))

        log_security_event(
            "ROLE_CHANGED",
            get_actor_label("Admin"),
            f"Changed role for '{updated['username']}' from '{target['role']}' to '{updated['role']}'.",
            target_username=updated["username"],
            ip_address=request.remote_addr,
            db_path=db_path,
        )
        flash(f"Updated '{updated['username']}' role to {updated['role']}.", "success")
        return redirect(url_for("admin_users"))

    @app.route("/admin/users/<int:operator_id>/toggle-active", methods=["POST"])
    @roles_required("Admin")
    def admin_toggle_active(operator_id: int):
        """Activate or deactivate an operator account."""
        target = get_operator_by_id(operator_id, db_path=db_path)
        if not target:
            flash("Operator account not found.", "warning")
            return redirect(url_for("admin_users"))
        current_user = getattr(g, "current_user", None)
        if current_user and current_user["id"] == operator_id:
            flash("You cannot deactivate your own active Admin account.", "danger")
            return redirect(url_for("admin_users"))

        new_state = not bool(target["is_active"])
        updated = set_operator_active(operator_id, new_state, db_path=db_path)
        if not new_state:
            jwt_auth.revoke_all(operator_id, db_path)
        event_type = "ACCOUNT_ACTIVATED" if new_state else "ACCOUNT_DEACTIVATED"
        log_security_event(
            event_type,
            get_actor_label("Admin"),
            f"{'Activated' if new_state else 'Deactivated'} account '{updated['username']}'.",
            target_username=updated["username"],
            ip_address=request.remote_addr,
            db_path=db_path,
        )
        flash(
            f"Account '{updated['username']}' {'activated' if new_state else 'deactivated'}.",
            "success" if new_state else "warning",
        )
        return redirect(url_for("admin_users"))

    @app.route("/favicon.ico", methods=["GET"])
    def favicon():
        """Serve the shared ChargePilot mark."""
        return app.send_static_file("mark.svg")

    @app.route("/healthz", methods=["GET"])
    def healthz():
        """Lightweight liveness probe."""
        return jsonify({"status": "ok"}), 200

    @app.route("/readyz", methods=["GET"])
    def readyz():
        """Readiness probe verifying mandatory DB/models and optional Redis."""
        db_status = "ok"
        try:
            conn = get_connection(db_path)
            try:
                conn.execute("SELECT 1").fetchone()
                tables = {
                    r[0]
                    for r in conn.execute(
                        "SELECT name FROM sqlite_master WHERE type='table'"
                    ).fetchall()
                }
                if not {"tickets", "operators"}.issubset(tables):
                    db_status = "unavailable"
            finally:
                conn.close()
        except Exception:
            db_status = "unavailable"

        kwh_model_path = app.config.get("KWH_MODEL_PATH", Config.KWH_MODEL_PATH)
        models_ok = os.path.exists(model_path) and os.path.exists(kwh_model_path)
        models_status = "ok" if models_ok else "unavailable"

        redis_status = ping_redis(
            app.config.get("REDIS_URL", Config.REDIS_URL),
            timeout_seconds=float(app.config.get("REDIS_TIMEOUT_SECONDS", 1.5)),
        )

        ready = db_status == "ok" and models_status == "ok"
        payload = {
            "status": "ready" if ready else "not_ready",
            "checks": {
                "database": db_status,
                "models": models_status,
                "redis": redis_status,
            },
        }
        return jsonify(payload), (200 if ready else 503)

    @app.route("/", methods=["GET"])
    def index():
        """Driver-facing ticket intake form."""
        return render_template("index.html")

    @app.route("/submit-ticket", methods=["POST"])
    def submit_ticket():
        """Validate driver ticket submission, persist to SQLite, and run multi-agent pipeline."""
        driver_name = (request.form.get("driver_name") or "").strip()
        email = (request.form.get("email") or "").strip()
        charger_id = (request.form.get("charger_id") or "").strip()
        session_id = (request.form.get("session_id") or "").strip()
        payment_tx_id = (request.form.get("payment_tx_id") or "").strip()
        issue_description = (request.form.get("issue_description") or "").strip()

        errors = []
        if len(driver_name) < 2:
            errors.append("Driver name must be at least 2 characters.")
        elif len(driver_name) > 120:
            errors.append("Driver name must not exceed 120 characters.")
        if not EMAIL_REGEX.match(email):
            errors.append("Please enter a valid email address.")
        elif len(email) > 254:
            errors.append("Email address must not exceed 254 characters.")
        if not charger_id:
            errors.append("Charger ID is required.")
        elif len(charger_id) > 100:
            errors.append("Charger ID must not exceed 100 characters.")
        if not session_id:
            errors.append("Charging Session ID is required.")
        elif len(session_id) > 100:
            errors.append("Charging Session ID must not exceed 100 characters.")
        if not payment_tx_id:
            errors.append("Payment Transaction ID is required.")
        elif len(payment_tx_id) > 100:
            errors.append("Payment Transaction ID must not exceed 100 characters.")
        if len(issue_description) > 2000:
            errors.append("Issue description must not exceed 2,000 characters.")
        else:
            issue_check = validate_issue_description(issue_description)
            if not issue_check["is_valid"]:
                errors.append(issue_check["reason"])

        if errors:
            for err in errors:
                flash(err, "danger")
            return render_template("index.html", form_data=request.form), 400

        ticket_id = create_ticket(
            driver_name=driver_name,
            email=email,
            charger_id=charger_id,
            session_id=session_id,
            payment_tx_id=payment_tx_id,
            issue_description=issue_description,
            db_path=db_path,
        )
        token = tracking.new_code()
        attempts = request.form.get('attempts', 0, type=int)
        milestone4.start_tracking(db_path, ticket_id, token, request.form.get('human') == 'yes',
                                  min(3, max(0, attempts)))
        orchestrator.process_ticket(ticket_id)
        tracking.remember(session,ticket_id,token)
        flash("Ticket Submitted. Save your tracking details before leaving this page.", "success")
        return redirect(url_for("confirmation", ticket_id=ticket_id))

    @app.route('/track', methods=['GET','POST'])
    def track_ticket():
        if request.method == 'POST':
            tid = request.form.get('ticket_id','').strip().upper()
            email = request.form.get('email','').strip()
            code = request.form.get('code','').strip().upper()
            if tracking.lookup(db_path,tid,email,code):
                tracking.remember(session,tid,code)
                return redirect(url_for('confirmation',ticket_id=tid))
            flash('Could not verify this ticket. Check the ID, email and private code.', 'warning')
        return render_template('track.html', recent=tracking.history(db_path,session))

    @app.post('/track/forget')
    def forget_tickets():
        for key in ('driver_tickets','recent_support','feedback_key'):
            session.pop(key,None)
        flash('Ticket access cleared from this browser. Your tickets remain on file.', 'success')
        return redirect(url_for('track_ticket'))

    @app.get('/track/<ticket_id>/receipt')
    def ticket_receipt(ticket_id):
        owner = tracking.access(db_path,ticket_id,session)
        if not owner:
            abort(404)
        return Response(
            f"ChargePilot | Private tracking details\nTicket ID: {ticket_id}\n"
            f"Private tracking code: {owner['code']}\n"
            "Open Track my ticket and enter your ID, original email and code.\n"
            "Keep this file private. A replacement code invalidates this one.\n",
            mimetype="text/plain",
            headers={"Content-Disposition": f'attachment; filename="{ticket_id}-private.txt"'})

    @app.post('/feedback/<ticket_id>')
    def driver_feedback(ticket_id):
        owner = tracking.access(db_path,ticket_id,session)
        if not owner or not milestone4.feedback(db_path,ticket_id,owner['code'],
                request.form.get('rating', type=int),request.form.get('outcome')):
            return render_template('track.html',recent=tracking.history(db_path,session),
                error='Feedback unavailable or already recorded. Reopen the latest ticket view.'),400
        flash('Thank you. Your feedback was recorded.', 'success')
        return redirect(url_for('confirmation', ticket_id=ticket_id))

    @app.route('/confirmation/<ticket_id>')
    def confirmation(ticket_id):
        owner = tracking.access(db_path,ticket_id,session)
        if not owner and not getattr(g,'current_user',None):
            flash('Enter your ticket details to continue.', 'info')
            return redirect(url_for('track_ticket'))
        ticket = get_ticket_details(ticket_id,db_path=db_path)
        if not ticket:
            abort(404)
        pending = any(a['requires_approval'] and a['approval_status']=='Pending' for a in ticket['actions'])
        complete = ticket['status'] in ('Resolved','Closed')
        unaided = (ticket['status']=='In Review' and not ticket['escalated']
                   and not any(a['requires_approval'] for a in ticket['actions'])
                   and not any(e['event_type'] in ('STATUS_UPDATED','ACTION_APPROVED','ACTION_REJECTED','DRIVER_REPLY')
                               for e in ticket['audit_logs']))
        return render_template('confirmation.html', ticket=ticket, owner=owner,
            events=tracking.timeline(ticket), complete=complete, pending=pending,
            confirmable=(complete or unaided) and not pending)

    @app.post('/tickets/<ticket_id>/reply')
    @roles_required('Admin','Operator')
    def reply_driver(ticket_id):
        message = request.form.get('message','').strip()
        if not 1 <= len(message) <= 1500:
            flash('Enter a driver response of up to 1,500 characters.','warning')
        elif tracking.post_reply(db_path,ticket_id,get_actor_label('Operator'),message):
            flash('Response posted on the driver’s tracking page.','success')
        else:
            abort(404)
        return redirect(url_for('ticket_detail',ticket_id=ticket_id))

    @app.post('/tickets/<ticket_id>/tracking-code')
    @roles_required('Admin','Operator')
    def replace_tracking_code(ticket_id):
        if request.form.get('verified') != 'yes':
            abort(400)
        code = tracking.issue(db_path,ticket_id,get_actor_label('Operator'))
        if not code:
            abort(404)
        return render_template('tracking_code.html',ticket_id=ticket_id,code=code)

    @app.route("/tickets", methods=["GET"])
    @login_required
    def ticket_history():
        """List all tickets with status, category, priority, date range, and text filters."""
        status = request.args.get("status", "All")
        category = request.args.get("category", "All")
        priority = request.args.get("priority", "All")
        date_range = request.args.get("date_range", "All")
        search = request.args.get("search", "")

        tickets = list_tickets(
            status=status,
            category=category,
            priority=priority,
            search=search,
            date_range=date_range,
            db_path=db_path,
        )
        return render_template(
            "tickets.html",
            tickets=tickets,
            categories=Config.CATEGORIES,
            selected_status=status,
            selected_category=category,
            selected_priority=priority,
            selected_date_range=date_range,
            search_query=search,
        )

    @app.route("/tickets/export", methods=["GET"])
    @login_required
    def export_tickets():
        """Export filtered ticket history as a safe CSV download."""
        status = request.args.get("status", "All")
        category = request.args.get("category", "All")
        priority = request.args.get("priority", "All")
        date_range = request.args.get("date_range", "All")
        search = request.args.get("search", "")

        tickets = list_tickets(
            status=status,
            category=category,
            priority=priority,
            search=search,
            date_range=date_range,
            db_path=db_path,
        )

        output = io.StringIO()
        writer = csv.writer(output)
        writer.writerow(
            [
                "ticket_id",
                "driver_name",
                "charger_id",
                "session_id",
                "payment_tx_id",
                "category",
                "priority",
                "status",
                "classification_confidence",
                "combined_confidence",
                "escalated",
                "created_at",
            ]
        )
        for t in tickets:
            writer.writerow(
                [
                    _sanitize_csv_cell(t.get("ticket_id")),
                    _sanitize_csv_cell(t.get("driver_name")),
                    _sanitize_csv_cell(t.get("charger_id")),
                    _sanitize_csv_cell(t.get("session_id")),
                    _sanitize_csv_cell(t.get("payment_tx_id")),
                    _sanitize_csv_cell(t.get("category") or "Unclassified"),
                    _sanitize_csv_cell(t.get("priority") or ""),
                    _sanitize_csv_cell(t.get("status") or ""),
                    f"{float(t.get('classification_confidence') or 0.0):.2f}",
                    f"{float(t.get('combined_confidence') or 0.0):.2f}",
                    "Yes" if t.get("escalated") else "No",
                    _sanitize_csv_cell(t.get("created_at")),
                ]
            )

        return Response(
            output.getvalue(),
            mimetype="text/csv; charset=utf-8",
            headers={
                "Content-Disposition": 'attachment; filename="chargepilot_tickets.csv"'
            },
        )

    @app.route("/tickets/<ticket_id>", methods=["GET"])
    @login_required
    def ticket_detail(ticket_id: str):
        """Show complete diagnostic, multi-agent, KB retrieval, action, and audit details."""
        ticket = get_ticket_details(ticket_id, db_path=db_path)
        if not ticket:
            flash(f"Ticket {ticket_id} not found.", "warning")
            return redirect(url_for("ticket_history"))

        session["selected_ticket_id"] = ticket_id

        routing_info = None
        for ev in ticket.get("audit_logs") or []:
            if ev.get("event_type") == "TICKET_CLASSIFIED":
                meta = ev.get("metadata") or {}
                if "confidence_band" in meta and "routing_reason" in meta:
                    routing_info = {
                        "confidence_band": meta["confidence_band"],
                        "human_review_required": bool(meta.get("human_review_required")),
                        "routing_reason": meta["routing_reason"],
                        "confidence_margin": meta.get("confidence_margin"),
                    }
                    break
        if routing_info is None:
            routing_info = classify_confidence_band(ticket.get("classification_confidence"))

        return render_template(
            "ticket_detail.html",
            ticket=ticket,
            classification_routing=routing_info,
        )

    @app.post("/tickets/<ticket_id>/jira-sync")
    @roles_required("Admin", "Operator")
    def retry_jira_sync(ticket_id: str):
        """Retry Jira creation for an escalated ticket after its integration is fixed."""
        ticket = get_ticket_details(ticket_id, db_path=db_path)
        if not ticket:
            flash(f"Ticket {ticket_id} not found.", "warning")
        elif not ticket.get("escalated"):
            flash("Jira sync is only available for escalated tickets.", "warning")
        elif ticket.get("jira_issue_key"):
            flash(f"Jira issue {ticket['jira_issue_key']} is already linked.", "info")
        elif not app.config.get("JIRA_ENABLED", False):
            flash("Jira integration is disabled. Enable it in .env and restart the app.", "warning")
        else:
            updated = orchestrator.process_ticket(ticket_id)
            if updated.get("jira_issue_key"):
                flash(f"Jira issue {updated['jira_issue_key']} linked successfully.", "success")
            elif updated.get("jira_sync_status") == "failed":
                jira_failure = next(
                    (
                        event["details"]
                        for event in reversed(updated.get("audit_logs") or [])
                        if event.get("event_type") == "JIRA_ISSUE_FAILED"
                    ),
                    "See the ticket audit trail for details.",
                )
                flash(f"Jira sync failed: {jira_failure}", "danger")
            else:
                flash("Jira sync is already in progress.", "info")
        return redirect(url_for("ticket_detail", ticket_id=ticket_id))

    @app.route("/actions/<int:action_id>/decision", methods=["POST"])
    @roles_required("Admin", "Operator")
    def decide_action(action_id: int):
        """Operator approval or rejection of a sensitive simulated action."""
        decision = request.form.get("decision", "")
        operator_name = get_actor_label(
            request.form.get("operator_name", "EV Operations Lead")
        )
        note = (request.form.get("note") or "").strip()[:500]

        try:
            updated = process_operator_decision(
                action_id=action_id,
                decision=decision,
                operator_name=operator_name,
                note=note,
                db_path=db_path,
            )
        except ValueError as exc:
            flash(str(exc), "danger")
            return redirect(url_for("dashboard"))

        if not updated:
            flash("Action record not found.", "warning")
            return redirect(url_for("dashboard"))

        flash(
            f"Action #{action_id} marked as {updated['approval_status']}.",
            "success" if updated["approval_status"] == "Approved" else "warning",
        )
        next_url = (request.form.get("next") or "").strip()
        if next_url and is_safe_redirect_url(next_url):
            return redirect(next_url)
        return redirect(url_for("ticket_detail", ticket_id=updated["ticket_id"]))

    @app.route("/tickets/<ticket_id>/status", methods=["POST"])
    @roles_required("Admin", "Operator")
    def change_ticket_status(ticket_id: str):
        """Operator manual status update with audit trail entry."""
        current_ticket = get_ticket_details(ticket_id, db_path=db_path)
        if not current_ticket:
            flash(f"Ticket {ticket_id} not found.", "warning")
            return redirect(url_for("ticket_history"))

        new_status = (request.form.get("status") or "").strip()
        operator_name = get_actor_label(
            (request.form.get("operator_name") or "EV Operations Lead").strip()
        )
        allowed = {"Open", "In Review", "Pending Approval", "Escalated", "Resolved", "Closed"}
        if new_status not in allowed:
            flash("Invalid ticket status.", "danger")
            return redirect(url_for("ticket_detail", ticket_id=ticket_id))

        if new_status in ('Resolved','Closed') and any(
                a['requires_approval'] and a['approval_status']=='Pending' for a in current_ticket['actions']):
            flash('Review outstanding approvals before resolving this case.', 'warning')
            return redirect(url_for('ticket_detail',ticket_id=ticket_id))
        update_ticket_status(ticket_id, new_status, db_path=db_path)
        log_audit_event(
            ticket_id=ticket_id,
            event_type="STATUS_UPDATED",
            actor=operator_name,
            details=f"Operator updated ticket status to '{new_status}'.",
            db_path=db_path,
        )
        flash(f"Ticket {ticket_id} status updated to {new_status}.", "success")
        next_url = (request.form.get("next") or "").strip()
        if next_url and is_safe_redirect_url(next_url):
            return redirect(next_url)
        return redirect(url_for("ticket_detail", ticket_id=ticket_id))

    def _resolve_shared_ticket():
        """Load the persisted ticket selected via query string or session without rerunning AI pipelines."""
        available_tickets = list_tickets(db_path=db_path)
        selected_ticket = None
        if "ticket_id" in request.args:
            req_tid = (request.args.get("ticket_id") or "").strip()
            if req_tid:
                selected_ticket = get_ticket_details(req_tid, db_path=db_path)
                if selected_ticket:
                    session["selected_ticket_id"] = req_tid
                else:
                    flash(f"Ticket {req_tid} was not found.", "warning")
                    session.pop("selected_ticket_id", None)
            else:
                session.pop("selected_ticket_id", None)
        else:
            sess_tid = session.get("selected_ticket_id")
            if sess_tid:
                selected_ticket = get_ticket_details(sess_tid, db_path=db_path)
                if not selected_ticket:
                    session.pop("selected_ticket_id", None)
        return selected_ticket, available_tickets

    @app.route("/modules/classification", methods=["GET"])
    @login_required
    def module_classification():
        """Module 02: Persisted NLP classification, confidence band, and severity triage view."""
        selected_ticket, available_tickets = _resolve_shared_ticket()
        band_info = None
        triage_events = []
        if selected_ticket:
            band_info = classify_confidence_band(selected_ticket.get("classification_confidence"))
            for ev in selected_ticket.get("audit_logs") or []:
                if ev.get("event_type") in ("TICKET_CLASSIFIED", "PRIORITY_ASSIGNED"):
                    triage_events.append(ev)
                    if ev.get("event_type") == "TICKET_CLASSIFIED":
                        meta = ev.get("metadata") or {}
                        if "confidence_band" in meta and "routing_reason" in meta:
                            band_info = {
                                "confidence_band": meta["confidence_band"],
                                "human_review_required": bool(meta.get("human_review_required")),
                                "routing_reason": meta["routing_reason"],
                            }
        return render_template(
            "module_classification.html",
            selected_ticket=selected_ticket,
            available_tickets=available_tickets,
            band_info=band_info,
            triage_events=triage_events,
        )

    @app.route("/modules/diagnostics", methods=["GET"])
    @login_required
    def module_diagnostics():
        """Module 03: Persisted multi-source OCPP, session telemetry, and payment diagnostics."""
        selected_ticket, available_tickets = _resolve_shared_ticket()
        return render_template(
            "module_diagnostics.html",
            selected_ticket=selected_ticket,
            available_tickets=available_tickets,
        )

    @app.route("/modules/retrieval", methods=["GET"])
    @login_required
    def module_retrieval():
        """Module 04: Persisted KB cosine-similarity matches and EV SOP corpus browser."""
        selected_ticket, available_tickets = _resolve_shared_ticket()
        kb_query = (request.args.get("kb_query") or "").strip()
        all_articles = orchestrator.retriever.articles
        if kb_query:
            q_lower = kb_query.lower()
            kb_articles = [
                a for a in all_articles
                if q_lower in (a.get("title", "") + " " + a.get("category", "") + " " + a.get("summary", "") + " " + a.get("id", "")).lower()
            ]
        else:
            kb_articles = all_articles
        return render_template(
            "module_retrieval.html",
            selected_ticket=selected_ticket,
            available_tickets=available_tickets,
            kb_articles=kb_articles,
            kb_query=kb_query,
        )

    @app.route("/modules/actions", methods=["GET"])
    @login_required
    def module_actions():
        """Module 05: Five-agent execution trace, human-in-the-loop actions, and escalation."""
        selected_ticket, available_tickets = _resolve_shared_ticket()
        return render_template(
            "module_actions.html",
            selected_ticket=selected_ticket,
            available_tickets=available_tickets,
        )

    @app.get("/support")
    @login_required
    def support():
        return render_template("support.html", m=milestone4.dashboard(db_path, request.args.get('period', 'all')))

    @app.route("/dashboard", methods=["GET"])
    @login_required
    def dashboard():
        """Operator dashboard with KPIs, Chart.js visualizations, filters, and approval queue."""
        status = request.args.get("status", "All")
        category = request.args.get("category", "All")
        priority = request.args.get("priority", "All")
        date_range = request.args.get("date_range", "All")
        search = request.args.get("search", "")

        metrics = get_dashboard_metrics(db_path=db_path)
        acn_analytics = get_acn_analytics(db_path=db_path)
        idle_analytics = get_deep_idle_analytics(db_path=db_path)
        kwh_metrics = load_kwh_metrics(app.config.get("KWH_METRICS_PATH", Config.KWH_METRICS_PATH))
        initial_optimization = recommend_charging_plan(
            db_path=db_path,
            model_path=app.config.get("KWH_MODEL_PATH", Config.KWH_MODEL_PATH),
        )
        acn_feedback = session.pop("acn_import_feedback", None)
        tickets = list_tickets(
            status=status,
            category=category,
            priority=priority,
            search=search,
            date_range=date_range,
            db_path=db_path,
        )
        return render_template(
            "dashboard.html",
            metrics=metrics,
            acn_analytics=acn_analytics,
            idle_analytics=idle_analytics,
            kwh_metrics=kwh_metrics,
            initial_optimization=initial_optimization,
            acn_feedback=acn_feedback,
            tickets=tickets,
            categories=Config.CATEGORIES,
            selected_status=status,
            selected_category=category,
            selected_priority=priority,
            selected_date_range=date_range,
            search_query=search,
        )

    @app.route("/acn/import", methods=["POST"])
    @roles_required("Admin", "Operator")
    def import_acn():
        """Import a downloaded Caltech ACN-Data JSON/CSV file or synthetic sample fixture."""
        use_sample = request.form.get("use_sample") == "1"
        if use_sample:
            sample_path = app.config.get("ACN_SAMPLE_PATH", Config.ACN_SAMPLE_PATH)
            summary = import_acn_dataset(
                file_path=sample_path,
                dataset_name="SYNTHETIC SAMPLE DATA (ACN-Data Schema Compatible)",
                is_synthetic_sample=True,
                db_path=db_path,
            )
            clear_optimizer_cache()
            msg = (
                f"Imported {summary['records_imported']} synthetic sample sessions "
                f"(Duplicates skipped: {summary['duplicates_skipped']}, Invalid: {summary['invalid_skipped']})."
            )
            session["acn_import_feedback"] = {"category": "info", "message": msg}
            return redirect(url_for("dashboard") + "#acn-analytics")

        uploaded = request.files.get("acn_file")
        if not uploaded or not uploaded.filename:
            session["acn_import_feedback"] = {
                "category": "warning",
                "message": "Please choose an ACN-Data .json or .csv file to import.",
            }
            return redirect(url_for("dashboard") + "#acn-analytics")

        ext = os.path.splitext(uploaded.filename)[1].lower()
        if ext not in (".json", ".csv"):
            session["acn_import_feedback"] = {
                "category": "danger",
                "message": "Unsupported file format. Please upload a .json or .csv ACN-Data export.",
            }
            return redirect(url_for("dashboard") + "#acn-analytics")

        dataset_name = (request.form.get("dataset_name") or "Caltech ACN-Data (User Export)").strip()
        tmp_fd, tmp_path = tempfile.mkstemp(suffix=ext)
        os.close(tmp_fd)
        try:
            uploaded.save(tmp_path)
            summary = import_acn_dataset(
                file_path=tmp_path,
                dataset_name=dataset_name,
                is_synthetic_sample=False,
                source_file_name=uploaded.filename,
                db_path=db_path,
            )
            clear_optimizer_cache()
            msg = (
                f"ACN-Data import complete ({summary['source_file']}): {summary['records_imported']} imported, "
                f"{summary['duplicates_skipped']} duplicates skipped, {summary['invalid_skipped']} invalid rejected."
            )
            session["acn_import_feedback"] = {
                "category": "success" if summary["records_imported"] > 0 else "warning",
                "message": msg,
            }
        except Exception as exc:
            session["acn_import_feedback"] = {
                "category": "danger",
                "message": f"ACN-Data import failed: {exc}",
            }
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

        return redirect(url_for("dashboard") + "#acn-analytics")

    @app.route("/api/acn-analytics", methods=["GET"])
    @login_required
    def api_acn_analytics():
        """Return real-world ACN-Data analytics from SQLite as JSON."""
        return jsonify(get_acn_analytics(db_path=db_path))

    @app.route("/api/acn-phase2", methods=["GET"])
    @login_required
    def api_acn_phase2():
        """Return Phase 2 ML model metrics and deep idle-time analytics as JSON."""
        return jsonify(
            {
                "idle_analytics": get_deep_idle_analytics(db_path=db_path),
                "model_metrics": load_kwh_metrics(
                    app.config.get("KWH_METRICS_PATH", Config.KWH_METRICS_PATH)
                ),
            }
        )

    @app.route("/acn/predict-kwh", methods=["POST"])
    @login_required
    def api_predict_kwh():
        """Predict expected kWhDelivered at session start using the saved best ML pipeline."""
        payload = request.get_json(silent=True) or request.form
        try:
            hour = int(payload.get("connection_hour", 9))
            dow = int(payload.get("day_of_week", 1))
            month = int(payload.get("month", 1))
        except (TypeError, ValueError):
            return jsonify({"error": "Invalid numeric time feature(s)."}), 400

        if not (0 <= hour <= 23) or not (0 <= dow <= 6) or not (1 <= month <= 12):
            return jsonify(
                {
                    "error": (
                        "Out-of-range time parameter(s): connection_hour must be 0-23, "
                        "day_of_week 0-6, and month 1-12."
                    )
                }
            ), 400

        station_id = (payload.get("station_id") or "").strip()
        if not station_id:
            return jsonify({"error": "station_id is required."}), 400
        user_id = (payload.get("user_id") or "").strip() or None

        def _parse_opt_float(key: str):
            raw_v = payload.get(key)
            if raw_v is None or str(raw_v).strip() == "":
                return None
            val = float(raw_v)
            if val < 0:
                raise ValueError(f"{key} cannot be negative.")
            return val

        try:
            kwh_req = _parse_opt_float("kwh_requested")
            miles_req = _parse_opt_float("miles_requested")
            min_avail = _parse_opt_float("minutes_available")
        except (TypeError, ValueError) as exc:
            return jsonify({"error": f"Invalid optional session-request input: {exc}"}), 400

        try:
            result = predict_session_kwh(
                connection_hour=hour,
                day_of_week=dow,
                month=month,
                station_id=station_id,
                user_id=user_id,
                model_path=app.config.get("KWH_MODEL_PATH", Config.KWH_MODEL_PATH),
                kwh_requested=kwh_req,
                miles_requested=miles_req,
                minutes_available=min_avail,
            )
            return jsonify(result)
        except FileNotFoundError as exc:
            return jsonify({"error": str(exc)}), 503

    @app.route("/api/optimize-charging", methods=["GET", "POST"])
    @login_required
    def api_optimize_charging():
        """Return explainable EV charging station & time-window recommendations."""
        if request.method == "POST":
            payload = request.get_json(silent=True) or request.form
        else:
            payload = request.args

        weights = payload.get("weights") if isinstance(payload, dict) else None
        try:
            result = recommend_charging_plan(
                connection_hour=payload.get("connection_hour", 9),
                day_of_week=payload.get("day_of_week", 1),
                month=payload.get("month", 1),
                station_id=payload.get("station_id"),
                user_id=payload.get("user_id"),
                tariff_per_kwh=payload.get("tariff_per_kwh"),
                assumed_power_kw=payload.get("assumed_power_kw", 7.2),
                weights=weights,
                top_k=payload.get("top_k", 5),
                db_path=db_path,
                model_path=app.config.get("KWH_MODEL_PATH", Config.KWH_MODEL_PATH),
            )
            return jsonify(result)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400

    @app.route("/api/metrics", methods=["GET"])
    @login_required
    def api_metrics():
        """Return live SQLite dashboard metrics as JSON."""
        return jsonify(**get_dashboard_metrics(db_path=db_path), support=milestone4.dashboard(db_path, request.args.get('period', 'all')))

    @app.route("/api/tickets/<ticket_id>", methods=["GET"])
    @login_required
    def api_ticket_detail(ticket_id: str):
        """Return full ticket JSON including diagnostics, resolution, and audit logs."""
        ticket = get_ticket_details(ticket_id, db_path=db_path)
        if not ticket:
            return jsonify({"error": "Ticket not found"}), 404
        return jsonify(ticket)

    @app.cli.command("create-admin")
    @click.option("--username", prompt=True, help="Initial Admin username (3-50 chars)")
    @click.option(
        "--password",
        prompt=True,
        hide_input=True,
        confirmation_prompt=True,
        help="Initial Admin password (min 8 chars)",
    )
    def create_admin_cli(username: str, password: str) -> None:
        """Securely bootstrap an initial Admin operator account via CLI."""
        try:
            created = create_operator(username, password, role="Admin", db_path=db_path)
        except sqlite3.IntegrityError as exc:
            raise click.ClickException(f"Username '{username}' already exists.") from exc
        except ValueError as exc:
            raise click.ClickException(str(exc)) from exc

        log_security_event(
            "ACCOUNT_CREATED",
            "CLI:create-admin",
            f"Bootstrapped Admin account '{created['username']}' via Flask CLI.",
            target_username=created["username"],
            db_path=db_path,
        )
        click.echo(f"Created Admin operator '{created['username']}'.")

    return app


def _seed_initial_tickets_if_empty(
    db_path: str, orchestrator: ChargePilotOrchestrator
) -> None:
    """Populate realistic sample EV tickets on first run so the dashboard is immediately useful."""
    if list_tickets(db_path=db_path):
        return

    samples = [
        (
            "Aarav Sharma",
            "aarav.sharma@evdriver.in",
            "CHG-MUM-309",
            "SES-9003",
            "TXN-5003",
            "Using the 60 kW DC fast charger at BKC Plaza but charging speed dropped to 10 kW due to slow charging.",
        ),
        (
            "Priya Nair",
            "priya.nair@evdriver.in",
            "CHG-DEL-204",
            "SES-9002",
            "TXN-5002",
            "Charger at Connaught Place Metro is completely offline and OCPP heartbeat is disconnected.",
        ),
        (
            "Rohan Verma",
            "rohan.verma@evdriver.in",
            "CHG-PUN-505",
            "SES-9005",
            "TXN-5005",
            "Where can I download the GST tax invoice for my completed charging session?",
        ),
    ]
    for driver_name, email, charger_id, session_id, tx_id, desc in samples:
        tid = create_ticket(driver_name, email, charger_id, session_id, tx_id, desc, db_path=db_path)
        orchestrator.process_ticket(tid)


def _seed_acn_sample_if_empty(db_path: str, sample_path: str) -> None:
    """Populate synthetic ACN sample sessions on a fresh DB when DEMO_SEED_ACN_SAMPLE=1."""
    if not sample_path or not os.path.exists(sample_path):
        return
    conn = get_connection(db_path)
    try:
        cnt = conn.execute("SELECT COUNT(*) FROM acn_sessions").fetchone()[0]
    finally:
        conn.close()
    if int(cnt) > 0:
        return
    import_acn_dataset(
        file_path=sample_path,
        dataset_name="SYNTHETIC SAMPLE DATA (ACN-Data Schema Compatible)",
        is_synthetic_sample=True,
        db_path=db_path,
    )


if __name__ == "__main__":
    application = create_app()
    application.run(host="127.0.0.1", port=Config.PORT, debug=Config.DEBUG)
