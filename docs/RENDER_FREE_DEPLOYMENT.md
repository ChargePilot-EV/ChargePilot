# Deploying ChargePilot on Render (100% Free Tier)

This guide configures ChargePilot on a **Render Free Web Service** with **zero paid add-ons** (no paid persistent disks, no paid managed databases, and no extra dependencies).

---

## 1. Render Service Configuration

| Setting | Value |
|---|---|
| **Service Type** | Web Service (Python 3) |
| **Plan** | **Free** |
| **Build Command** | `pip install -r requirements.txt` |
| **Start Command** | `waitress-serve --host=0.0.0.0 --port=$PORT --threads=4 wsgi:application` |
| **Health Check Path** | `/healthz` |
| **WSGI Entry Point** | `wsgi:application` |

> [!NOTE]
> If your GitHub repository contains a nested folder (e.g., `ChargePilot-main/ChargePilot-main/`), set Render's **Root Directory** to the inner folder containing `app.py`, `wsgi.py`, `Procfile`, and `requirements.txt`.

A [render.yaml](../render.yaml) Blueprint is included at the project root with these exact Free-tier settings.

---

## 2. Ephemeral Storage & Demo-Data Strategy

Render's Free Web Service uses an **ephemeral filesystem**:
- On every **redeploy**, **manual restart**, or **spin-down/spin-up**, the container filesystem is reset to a clean state.
- **What is lost on restart/redeploy:**
  - Any newly submitted driver tickets, triage results, and operator decisions.
  - Any additional operator/viewer accounts created after startup via `/admin/users`.
  - All `audit_logs`, `security_audit_logs`, and `jwt_refresh_tokens`.
  - Any ACN-Data `.json` or `.csv` files uploaded through the dashboard after startup.
- **What is preserved automatically on every fresh boot:**
  1. `init_db()` initializes the full SQLite schema (`tickets`, `diagnostics`, `resolutions`, `actions`, `audit_logs`, `acn_dataset_imports`, `acn_sessions`, `operators`, `jwt_refresh_tokens`, `security_audit_logs`, `support_outcomes`, `service_checks`) on a fresh instance (e.g., `/tmp/chargepilot.db`).
  2. `bootstrap_admin_from_env()` provisions your initial `Admin` account from `CHARGEPILOT_INITIAL_ADMIN_USERNAME` and `CHARGEPILOT_INITIAL_ADMIN_PASSWORD`.
  3. `_seed_initial_tickets_if_empty()` populates **3 safe sample EV tickets** when `tickets` is empty.
  4. Setting `DEMO_SEED_ACN_SAMPLE=1` populates **12 synthetic ACN-compatible charging sessions** from `data/acn_sessions_sample.json` when `acn_sessions` is empty (never overwriting existing rows).
  5. Operators can still upload real Caltech ACN-Data `.json` or `.csv` exports at any time via the dashboard (`/acn/import`).

> [!IMPORTANT]
> Never commit your local `instance/chargepilot.db` or `.env` file to GitHub. Both are excluded in `.gitignore`.

---

## 3. Cold Starts & Free Tier Limitations

- **Idle Spin-Down:** Render Free Web Services spin down after **15 minutes of inactivity**.
- **Cold Start Latency:** The first request after spin-down typically takes **30–60+ seconds** while the container boots, initializes SQLite, loads the scikit-learn models (`models/ticket_classifier.joblib`, `models/kwh_predictor.joblib`), and seeds demo data.
- **Single-Instance Concurrency:** Waitress runs as a single process with 4 threads (`--threads=4`), which avoids SQLite multi-process lock contention and keeps in-memory login rate limiting consistent without needing Redis.

---

## 4. Environment Variables Reference

### Mandatory Variables (Set in Render Dashboard)

| Variable | Value | Purpose |
|---|---|---|
| `FLASK_ENV` | `production` | Enables `PRODUCTION_STRICT` startup checks |
| `FLASK_DEBUG` | `0` | Ensures debug mode is off |
| `SECRET_KEY` | Random 32+ char string | Signs Flask sessions and CSRF tokens (`PRODUCTION_STRICT` blocks startup if default/short) |
| `DATABASE_PATH` | `/tmp/chargepilot.db` | Writable ephemeral path for SQLite on Render Free |
| `TRUST_PROXY_COUNT` | `1` | Trusts Render's reverse proxy `X-Forwarded-*` headers for HTTPS & client IP rate limiting |
| `SESSION_COOKIE_SECURE` | `1` | Marks session cookies `Secure` (HTTPS-only) |
| `HSTS_ENABLED` | `1` | Enables `Strict-Transport-Security` header over HTTPS |
| `AUTH_ENABLED` | `1` | Enforces login and RBAC |
| `WTF_CSRF_ENABLED` | `1` | Enforces CSRF protection on all forms and AJAX POSTs |
| `ALLOW_WEB_ADMIN_SETUP` | `0` | Disables public `/setup-admin` route to prevent first-visitor admin takeover |
| `CHARGEPILOT_INITIAL_ADMIN_USERNAME` | `<your-admin-user>` | Bootstraps the initial Admin username at startup |
| `CHARGEPILOT_INITIAL_ADMIN_PASSWORD` | `<strong-password>` | Bootstraps the initial Admin password at startup (min 8 chars) |
| `JIRA_ENABLED` | `0` | Disables Jira sync unless credentials are supplied |

### Optional Variables

| Variable | Default / Example | When Needed |
|---|---|---|
| `DEMO_SEED_ACN_SAMPLE` | `1` (recommended for demo) | Seeds 12 synthetic ACN sessions on fresh DB startup |
| `JWT_SECRET_KEY` | Empty (API disabled) | Set to a 32+ char random string **only** if using `/api/v1/*` JWT endpoints |
| `JIRA_SITE_URL`, `JIRA_PROJECT_KEY`, `JIRA_EMAIL`, `JIRA_API_TOKEN` | Empty | Required **only** if setting `JIRA_ENABLED=1` |
| `REDIS_URL` | Empty (in-memory fallback) | Not needed for single-process Waitress on Render Free |

---

## 5. Pre-Deployment & Post-Deployment Checklist

1. **Verify clean Git status:** Confirm `.env` and `instance/*.db` are not tracked (`git status`).
2. **Create Render Web Service:** Connect your GitHub fork/repo, select the **Free** plan, and set the environment variables above.
3. **Verify Health Probes:**
   - `GET https://<your-app>.onrender.com/healthz` → `200 {"status": "ok"}`
   - `GET https://<your-app>.onrender.com/readyz` → `200 {"checks": {"database": "ok", "models": "ok", "redis": "disabled"}, "status": "ready"}`
4. **Verify Admin Lockdown & Login:**
   - Confirm `GET /setup-admin` returns `403`.
   - Sign in at `/login` with `CHARGEPILOT_INITIAL_ADMIN_USERNAME` and `CHARGEPILOT_INITIAL_ADMIN_PASSWORD`.
5. **Verify Dashboard & Ticket Flow:**
   - Open `/dashboard` and confirm the 3 sample tickets and 12 synthetic ACN sessions load.
   - Submit a test ticket at `/` and verify it appears in `/tickets`.
