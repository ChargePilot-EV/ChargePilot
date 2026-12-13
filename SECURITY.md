# Security Policy

## Supported Scope
ChargePilot is an academic and portfolio EV charging support & analytics platform. Its security controls include:
- **Authentication & RBAC (`auth.py`):** Werkzeug salted password hashing, login rate limiting (`5` failed attempts per `300s` per IP+username), `HttpOnly` + `SameSite=Lax` session cookies, server-side role enforcement (`Admin`, `Operator`, `Viewer`), and `security_audit_logs`.
- **CSRF Protection (`app.py`):** `Flask-WTF` `CSRFProtect` enabled on all `POST` forms and AJAX requests (`X-CSRFToken`).
- **Content Security Policy & Headers (`app.py`, `config.py`):** Per-request CSP nonces (`csp_nonce`), `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: strict-origin-when-cross-origin`, and optional HSTS (`HSTS_ENABLED=1` over HTTPS).
- **SQL & Export Safety (`database.py`, `app.py`):** Parameterized SQLite queries with `LIKE` wildcard escaping and formula-injection sanitization on CSV exports.

## Deployment Security Checklist
Before deploying ChargePilot outside local development:
1. Set `FLASK_ENV=production` and a strong random `SECRET_KEY` (>= 16 characters) in `.env` (never commit `.env` or `instance/*.db`).
2. Enable HTTPS at your reverse proxy and set `SESSION_COOKIE_SECURE=1`, `HSTS_ENABLED=1`, `FLASK_DEBUG=0`, and `TRUST_PROXY_COUNT` to your exact proxy hop count.
3. Bootstrap the initial Admin via `flask --app app create-admin` (never hardcode credentials).
4. Configure `REDIS_URL` if running multiple WSGI worker processes so rate limiting and caches are shared.

## Reporting a Vulnerability
If you discover a security issue in this repository:
1. **Do not** open a public GitHub issue with exploit details or credentials.
2. Contact the repository maintainer privately with steps to reproduce, affected files/routes, and impact assessment.
3. Allow reasonable time for triage and a fix before public disclosure.
