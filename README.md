# ChargePilot – AI-Powered EV Ticket Resolution & Charging Analytics Platform

> **Release `v1.0.0` (Phases A–K Verified)** · Python / Flask · Scikit-learn · SQLite (`WAL`) · Chart.js · Caltech ACN-Data  
> Quick Links: [Architecture](docs/ARCHITECTURE.md) · [5-Minute Demo Guide](docs/DEMO_GUIDE.md) · [Limitations & Simulation Boundaries](docs/LIMITATIONS.md) · [Changelog](CHANGELOG.md) · [Security Policy](SECURITY.md)

## 1. Project Overview

**ChargePilot** is an end-to-end EV charging support automation and real-world charging analytics platform built with Python, Flask, Scikit-learn, SQLite, and Chart.js. It combines two tightly scoped pillars:
1. **AI-Powered EV Ticket Resolution:** Classifies driver-reported charging complaints, cross-checks simulated station/session/payment telemetry, retrieves EV Standard Operating Procedures (SOPs), executes a 5-agent triage workflow, and enforces human-in-the-loop approval for sensitive actions.
2. **Real-World EV Charging Analytics (Caltech ACN-Data):** Ingests, validates, and analyzes `12,699` real Caltech Adaptive Charging Network (ACN-Data) sessions, including deep idle-time analysis, timezone-aware peak-hour profiling, IQR statistical anomaly detection, and start-of-session energy (`kWhDelivered`) prediction.

> **Academic & Simulation Notice:** OCPP 1.6 charger logs, session telemetry, payment gateway lookups, refunds, and remote charger resets are **simulated** using local JSON fixtures and SQLite records. Real Caltech ACN-Data records (`is_synthetic_sample = 0`) are stored in separate SQLite tables and are never mixed with simulated ticket fixtures.

---

## 2. Problem Statement

EV charging networks face two operational bottlenecks:
1. **High-friction driver support:** Drivers experience failed sessions, connector jams, or captured payments with zero energy delivered (`0.0 kWh`). Manual triage across charger logs, session telemetry, and payment gateways is slow and error-prone.
2. **Station utilization & idle congestion:** Operators need empirical visibility into real-world charging durations, post-charge idle hogging, peak demand hours, and expected session energy demand at plug-in time.

---

## 3. Key Features

- **Driver Intake & Validation (`/`, `/submit-ticket`):** Generates unique `CP-YYYYMMDD-XXXXXX` ticket IDs and persists submissions in SQLite.
- **Authentication, RBAC & CSRF (`auth.py`, `Flask-WTF`):** Operator login/logout, Werkzeug password hashing, login rate limiting, 3 roles (`Admin`, `Operator`, `Viewer`), `HttpOnly`/`SameSite` session cookies, `flask create-admin` CLI bootstrap, and `security_audit_logs`, while keeping Driver Intake (`/`, `/submit-ticket`, `/confirmation/<id>`) public.
- **ML Ticket Classification (`classifier.py`):** TF-IDF (`ngram_range=(1, 2)`) + Logistic Regression across 9 EV support categories (including `Authentication Failure`), persisted via `joblib`.
- **Ticket History & Safe CSV Export (`/tickets`, `/tickets/export`):** Search across ticket ID, driver, email, charger, and description; filter by status, category, priority, and time range (`All Time`, `Last 24 Hours`, `Last 48 Hours`, `Last 7 Days`); export filtered results as formula-safe CSV.
- **Deterministic Priority Triage (`severity.py`):** Assigns `P1`–`P4` with safety/mismatch triggers and an insufficient-evidence guard.
- **Simulated Multi-Source Diagnostics (`diagnostics.py`):** Cross-checks simulated OCPP 1.6 logs, session telemetry, and payment records.
- **SOP Retrieval (`retrieval.py`):** TF-IDF + cosine similarity search across 11 EV charging SOPs.
- **5-Agent Orchestration & Advisory Optimizer (`agents.py`, `charging_optimizer.py`):** Sequential `DiagnosisAgent` → `RetrievalAgent` → `ResolutionAgent` → `ValidationAgent` → `EscalationAgent` pipeline with heuristic confidence gating, plus an advisory `OptimizationAgent` that logs charging recommendations without executing physical/financial actions.
- **Human-in-the-Loop Action Engine (`action_engine.py`, `audit.py`):** Requires explicit operator approval for simulated refunds and remote OCPP resets; logs every event in `audit_logs`.
- **Caltech ACN-Data Ingestion & Analytics (`acn_ingestion.py`, `acn_analytics.py`, `acn_idle_analytics.py`):** Bulk JSON/CSV import, strict validation, timezone-aware peak hours, deep idle-time ratios, station rankings, and 1.5× IQR anomaly detection.
- **Start-of-Session Energy Predictor (`acn_ml.py`):** Chronological 80/20 + user-grouped ML regression pipeline comparing 6 algorithms (`DummyRegressor`, `LinearRegression`, `RandomForestRegressor`, `ExtraTreesRegressor`, `GradientBoostingRegressor`, `HistGradientBoostingRegressor`), routing known returning users vs. unseen users to separate model paths via `/acn/predict-kwh`.

---

## 4. Technology Stack

- **Backend:** Python 3.10+, Flask 3.1.0, Flask-WTF 1.3.0, Waitress 3.0.2, Redis 8.1.0 (optional client), python-dotenv 1.0.1
- **Machine Learning & NLP:** Scikit-learn 1.6.1, Joblib 1.4.2
- **Database:** SQLite (`sqlite3`, parameterized queries, `PRAGMA foreign_keys = ON`)
- **Frontend:** HTML5, CSS3, JavaScript, Bootstrap 5.3, Chart.js 4.4
- **Testing:** Pytest 8.3.5

---

## 5. System Architecture

```text
Driver Intake (/) ──► Ticket Classifier (TF-IDF + LogReg) ──► Simulated Diagnostics (OCPP / Session / Payment)
                                                                      │
Operator Dashboard (/dashboard) ◄── Action Engine & Audit Logs ◄── 5-Agent Orchestrator + OptimizationAgent (agents.py)
        │
        ├──► Phase 1: Real-World ACN-Data Analytics (acn_ingestion.py -> acn_analytics.py)
        ├──► Phase 2: Idle-Time Analytics (acn_idle_analytics.py) & Dual-Model kWh Predictor (acn_ml.py)
        └──► Phase K: Intelligent Charging Optimization (charging_optimizer.py)
```

---

## 6. Application Workflow

1. **Ticket Resolution Workflow:** `Ticket Submission` → `ML Classification` → `Multi-Source Diagnostics` → `Priority Triage (P1–P4)` → `DiagnosisAgent` → `RetrievalAgent` → `ResolutionAgent` → `ValidationAgent` (`0.40 × Diag + 0.40 × Ret + 0.20 × Comp`) → `EscalationAgent` → `Action Engine` → `Audit Logging`.
2. **Real-World ACN-Data Workflow:** `JSON/CSV Upload (/acn/import)` → `Schema & Timestamp Validation` → `Deduplication & Bulk Insert (acn_sessions)` → `Real-Only Filtering (is_synthetic_sample = 0)` → `Phase 1 & Phase 2 Analytics` → `Chart.js Dashboard & /acn/predict-kwh`.

---

## 7. ACN-Data Dataset Provenance

- **Official Source:** Caltech Adaptive Charging Network Dataset — <https://ev.caltech.edu/dataset.html>
- **Citation:** Zachary J. Lee, Tongxin Li, and Steven H. Low, *"ACN-Data: Analysis and Applications of an Open EV Charging Dataset"*, Proceedings of the Tenth ACM International Conference on Future Energy Systems (e-Energy '19), June 2019.
- **Redistribution & Licensing Note:** Large raw ACN-Data exports (such as `data/acndata_sessions.json`, ~10.5 MB) are excluded from Git via `.gitignore`. Download your own export directly from <https://ev.caltech.edu/dataset.html> and import it via the Operator Dashboard. A 12-row schema-compatible fixture (`data/acn_sessions_sample.json`) is included and explicitly labelled **SYNTHETIC SAMPLE DATA** for offline testing.

---

## 8. Data Ingestion and Validation

`acn_ingestion.py` parses official ACN-Data JSON (`_items`, `_meta`, `_links`, paginated/raw lists) and CSV exports:
- Validates required fields (`sessionID`, `stationID`, `connectionTime`, `kWhDelivered`).
- Normalizes RFC-2822 GMT and ISO-8601 timestamps to UTC (`%Y-%m-%d %H:%M:%S UTC`).
- Rejects negative/non-numeric `kWhDelivered` and sessions where `disconnectTime < connectionTime`, logging rejected-row reasons in `acn_dataset_imports.error_summary_json`.
- Deduplicates by `session_id` within the file and against existing SQLite rows; uses `executemany()` bulk insertion and explicit `conn.rollback()` on failure.

---

## 9. Real-World Charging Analytics (Measured on 12,699 Real Sessions)

When real ACN-Data (`is_synthetic_sample = 0`) is present, `acn_analytics.py` excludes synthetic sample rows (`12` fallback rows) and computes:
- **Overview:** `12,699` sessions, `110,863.52 kWh` total energy, `8.73 kWh` mean, `6.04 kWh` median, `54` stations, `54` spaces, `348` unique users, `1,959` missing `user_id`s.
- **Durations:** Connection avg `360.91 min` (median `348.6 min`); Active charging avg `171.34 min` (median `117.62 min`, `11,956` valid).
- **Top Station (Volume & Energy):** `2-39-139-28` (`775` sessions, `7,391.79 kWh`).
- **Peak Hours (Local `America/Los_Angeles` Timezone):** `09:00` by session count (`2,581` sessions), `08:00` by energy (`22,561.05 kWh`).

---

## 10. ML Prediction Methodology (`acn_ml.py`)

- **Target:** `kwh_delivered`
- **Start-of-Session Features Only:** `connection_hour`, `day_of_week`, `is_weekend`, `month`, `station_id`, `user_id` (`NULL` mapped to `"UNKNOWN"`). Future timestamps (`disconnect_time`, `done_charging_time`, `duration_minutes`, `idle_minutes`) are strictly excluded.
- **Split & Preprocessing:** Chronological 80/20 split (`10,159` train / `2,540` test), `StandardScaler` for numeric features, and `OneHotEncoder(handle_unknown="ignore")` for categorical features.
- **Artifacts:** Saved best pipeline to `models/kwh_predictor.joblib` and comparison JSON to `models/model_metrics.json`. Regenerate anytime with:
  ```powershell
  python -c "from acn_ml import train_and_evaluate_kwh_models; print(train_and_evaluate_kwh_models())"
  ```

---

## 11. Model Evaluation Results (Chronological 80/20 & User-Grouped Holdout)

ChargePilot separates **returning-user prediction** from **generalization prediction** (without `user_id` memorization):

| Model Tier / Split | Algorithm | `user_id` Included | MAE (kWh) | RMSE (kWh) | R² |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **Request-Aware (Chronological, 2,540)** | **HistGradientBoostingRegressor** | **No (`userInputs`)** | **3.1237** | **5.1052** | **0.6600** |
| Request-Aware (User-Grouped, 2,328) | LinearRegression / HistGB | No (`userInputs`) | 4.6635 / 4.8938 | 6.3998 / 6.6835 | 0.5413 / 0.4997 |
| **Returning-User (Chronological, 2,540)** | **LinearRegression** | **Yes** | **3.3033** | **5.5854** | **0.5930** |
| Returning-User (Known Users, 2,363) | LinearRegression | Yes | 3.0776 | 5.4256 | 0.6331 |
| **Generalization (Chronological, 2,540)** | **ExtraTreesRegressor** | **No** | **6.2160** | **8.6528** | **0.0233** |
| Generalization (Unseen Users, 177) | ExtraTreesRegressor | No | 4.5720 | 6.2604 | -0.3700 |
| Generalization (User-Grouped, 2,328) | GradientBoostingRegressor | No | 6.2118 | 9.8472 | -0.0861 |
| Baseline (Chronological, 2,540) | DummyRegressor | No | 6.4354 | 8.8068 | -0.0117 |

Including `user_id` reduced chronological holdout MAE by `2.9127 kWh` (`3.3033` vs `6.2160`), but unseen-user generalization without request inputs remains limited (`R² = -0.3700` on 177 unseen chronological users; `R² = -0.0861` on user-grouped split). When leakage-guarded plug-in `userInputs[0]` (`kWhRequested`, `milesRequested`, `minutesAvailable`, `modifiedAt <= doneChargingTime`) are supplied without `user_id`, generalization improves to `R² = 0.6600` chronological (`HistGradientBoostingRegressor`) and `R² = 0.5413` (`LinearRegression`) / `0.4997` (`HistGradientBoostingRegressor`) on user-grouped splits. Run `python evaluate_models.py` to reproduce all classifier and kWh metrics.

---

## 12. Idle-Time Analytics (`acn_idle_analytics.py`)

Evaluated over `11,584` valid real sessions (`1,115` excluded for missing timestamps or negative durations):
- **Overall Idle Share:** **`54.1%`** of total plug-in time (`196.61 min` avg idle vs. `166.76 min` avg active charging).
- **Distribution:** `0-30 min`: `3,775` | `30-60 min`: `827` | `60-120 min`: `1,168` | `120-240 min`: `1,596` | `240+ min`: `4,218`.
- **Known vs. Anonymous Users:** Known users (`9,924` sessions) average `212.02 min` idle (`53.9%` ≥ 120 min) vs. anonymous users (`1,660` sessions) averaging `104.45 min` (`28.0%` ≥ 120 min).

---

## 13. Statistical Anomaly Detection

`acn_analytics.py` applies the **1.5× IQR** rule across three metrics on real ACN sessions:
- **Energy (`kWh`):** `668` outliers
- **Connection Duration (`min`):** `180` outliers
- **Idle Time (`min`):** `129` outliers

All flagged sessions are explicitly labelled **statistical anomalies only — not confirmed OCPP hardware faults**.

---

## 14. Installation Instructions (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

---

## 15. Environment Configuration

Copy `.env.example` to `.env` if you want custom settings (never commit `.env`):

```ini
FLASK_ENV=development
FLASK_DEBUG=0
SECRET_KEY=chargepilot-dev-secret-change-in-production
DATABASE_PATH=instance/chargepilot.db
MODEL_PATH=models/ticket_classifier.joblib
ESCALATION_CONFIDENCE_THRESHOLD=0.55
PORT=5000
```

---

## 16. Running the Application

```powershell
.\.venv\Scripts\Activate.ps1
.\.venv\Scripts\flask.exe --app app create-admin
python app.py
```

Open `http://127.0.0.1:5000` in your browser (`/` for public Driver Intake, `/login` for Operator Sign-In, `/tickets` for Ticket History, `/dashboard` for Operator Dashboard, ACN Analytics & Charging Optimization). For production-style Windows serving, use Waitress (`.\.venv\Scripts\waitress-serve.exe --host=127.0.0.1 --port=5000 --threads=4 wsgi:application`).

---

## 17. Running Automated Tests

```powershell
.\.venv\Scripts\python.exe -c "import sys; sys.path.insert(0, r'.venv\Lib\site-packages'); import pytest; raise SystemExit(pytest.main(['-v']))"
```

*(Standard `pytest -v` also works in clean virtual environments where no global `py.py` file shadows pytest's `py` shim.)*

---

## 18. Demo Scenarios & API Endpoints

### Demo Scenarios (Quick-Fill on `/`)
- **Scenario A (Critical Payment Failure):** `CHG-BLR-101` / `SES-9001` / `TXN-5001` — `P1`, `3/3` simulated diagnostic evidence, payment-vs-energy mismatch (`INR 500.00` captured, `0.0 kWh`), pending human approvals for simulated refund and OCPP soft reset.
- **Scenario B (Insufficient Evidence):** Unknown charger/session/payment IDs — `P3`, `0/3` diagnostic evidence, escalated to human operator with zero unsafe automated actions.
- **Scenario C (Slow Charging / Thermal):** `CHG-MUM-309` / `SES-9003` / `TXN-5003` — `Slow Charging`, `P3`, thermal derating (`HighTemperature`).

### Key Routes & API Endpoints
- `GET /healthz`, `GET /readyz` — Public liveness and dependency readiness probes (SQLite, ML models, optional Redis)
- `GET /`, `POST /submit-ticket`, `GET /confirmation/<ticket_id>` — Public Driver Ticket Intake & Confirmation (CSRF protected, no login required)
- `GET /login`, `POST /login`, `POST /logout` — Rate-limited Operator Login & Session-Invalidating Logout
- `GET /tickets`, `GET /tickets/export` — Protected Ticket History & Safe CSV Export (`24h`/`48h`/`7d` + search/status/category/priority)
- `GET /tickets/<ticket_id>`, `POST /actions/<action_id>/decision`, `POST /tickets/<ticket_id>/status` — Ticket Detail & Human Approval Controls (`Admin`/`Operator` only for mutations)
- `GET /dashboard`, `POST /acn/import` — Operator Dashboard & ACN-Data Import (`Admin`/`Operator` only for imports)
- `GET /admin/users`, `POST /admin/users/create`, `POST /admin/users/<id>/role`, `POST /admin/users/<id>/toggle-active` — Admin Account & RBAC Management
- `GET /api/metrics`, `GET /api/tickets/<ticket_id>`, `GET /api/acn-analytics`, `GET /api/acn-phase2`, `POST /acn/predict-kwh`, `GET/POST /api/optimize-charging` — Authenticated JSON APIs

---

## 19. Authentication, RBAC & Security Configuration (Phase E)

- **Roles & Permissions:**
  - **Admin:** Full access — manage operator accounts/roles (`/admin/users`), view security audit logs, manage tickets/ACN imports, approve/reject actions.
  - **Operator:** View tickets/dashboard/analytics, update ticket statuses, approve/reject sensitive actions, import ACN datasets.
  - **Viewer:** Read-only access to tickets, dashboard, analytics, and kWh predictions (mutation endpoints return `403`).
- **Bootstrap Initial Admin (Flask CLI):**
  ```powershell
  .\.venv\Scripts\flask.exe --app app create-admin
  ```
  Prompts securely for `--username` and masked `--password` (min 8 chars). No default admin credentials are hardcoded or auto-created.
- **CSRF & Session Security:**
  - `Flask-WTF` `CSRFProtect` is enabled on all `POST` forms and AJAX `fetch()` requests (`X-CSRFToken`).
  - `SESSION_COOKIE_HTTPONLY = True`, `SESSION_COOKIE_SAMESITE = Lax`, configurable `SESSION_LIFETIME_MINUTES=60`, and login rate limiting (`5` failed attempts per `300s` per IP+username).
  - For HTTPS production deployment, set `FLASK_ENV=production`, `SESSION_COOKIE_SECURE=1`, `HSTS_ENABLED=1`, `FLASK_DEBUG=0`, `TRUST_PROXY_COUNT=1` (if behind a reverse proxy), and a strong random `SECRET_KEY` (>= 16 chars) in `.env` (never commit `.env`). Startup is blocked in `production` mode if the default `SECRET_KEY` is still set.

---

## 20. Production WSGI, Optional Redis, CSP & Provider Interfaces (Phase G & H)

- **Running via Production WSGI (Windows PowerShell — Waitress):**
  ```powershell
  .\.venv\Scripts\waitress-serve.exe --host=127.0.0.1 --port=5000 --threads=4 wsgi:application
  ```
  *(Or `.\.venv\Scripts\python.exe wsgi.py`; on Linux containers, use `gunicorn -w 2 --threads 4 -b 0.0.0.0:5000 wsgi:application` per `Procfile`.)*
- **Optional Redis (`REDIS_URL`, Redis 6.x & 7+ compatible):** Leave `REDIS_URL` empty for zero-dependency local development (in-memory rate limiting & bounded LRU caches). Set `REDIS_URL=redis://localhost:6379/0` in multi-worker production to share login rate limits and ACN analytics caches; on Redis timeout/failure, ChargePilot logs a warning and falls back safely to in-memory state.
- **SQLite Reliability (`WAL` + `busy_timeout=30000`):** `database.py` enables Write-Ahead Logging (`WAL`) and foreign keys on every connection, and supports online backups:
  ```powershell
  sqlite3 instance/chargepilot.db ".backup instance/chargepilot_backup.db"
  ```
- **Content Security Policy (CSP) & Reverse Proxy:** `CSP_ENABLED=1` emits per-request nonces (`csp_nonce`) for inline dashboard scripts and restricts external assets to `https://cdn.jsdelivr.net`. `ProxyFix` is disabled by default (`TRUST_PROXY_COUNT=0`) and only trusts the exact configured proxy hop count.
- **Future Provider Interfaces (`integrations/interfaces.py`):** `OCPPConnector`, `SessionTelemetryProvider`, `PaymentGatewayProvider`, and `ActionExecutor` `Protocol`s wrap the default `Simulated*` JSON/SQLite adapters so real CSMS/payment providers can be plugged in later without altering `agents.py` or bypassing human approval. Live OCPP/payment/SMS providers are **not** connected in this release.

---

## 21. Intelligent EV Charging Optimization (Phase K)

- **Optimization Engine (`charging_optimizer.py`):** Evaluates candidate `(station_id, local_hour)` combinations using real Caltech ACN-Data (`is_synthetic_sample = 0` when imported, synthetic/empty fallback otherwise) and `predict_session_kwh()`.
- **Configurable Scoring Weights:** Normalizes `utilization` (`0.25`), `congestion` (`0.30`), `demand` (`0.15`), `efficiency` (`0.15`), `tariff` (`0.05`), and `data_confidence` (`0.10`) into a deterministic `[0, 100]` score with `(station_id, hour)` tie-breaking.
- **Documented Assumptions & Honest Boundaries:**
  - Estimated charging duration assumes `7.2 kW` effective Level-2 AC delivery (`predicted_kwh / 7.2 kW * 60`).
  - Estimated cost is computed **only** when a positive `tariff_per_kwh` is explicitly configured; otherwise `estimated_cost` is `null`.
  - `live_availability_verified` is always `False` — congestion and utilization reflect historical ACN-Data arrival density and idle ratios, **not** live OCPP connector occupancy or utility tariffs.
- **Agent Integration (`OptimizationAgent` in `agents.py`):** Consumes ticket diagnostics and historical ACN analytics during ticket processing to log an advisory `OPTIMIZATION_RECOMMENDED` event in `audit_logs`. It never executes charger resets, refunds, or physical/financial actions automatically.
- **Phase K ML Generalization Check:** Evaluating additional session-start features (`hour_sin`/`hour_cos`, `space_id`, `site_id`, and non-leaky lagged `prior_station_avg_kwh`) yielded `R² = 0.0380` (`ExtraTreesRegressor`) chronologically vs. `0.0233`, but degraded user-grouped unseen-user generalization (`R² = -0.1055` for `ExtraTreesRegressor` and `-0.0923` for `GradientBoostingRegressor` vs. `DummyRegressor` `-0.0819`). Accordingly, the Phase J dual-model (`ExtraTreesRegressor` generalization + `LinearRegression` returning-user) is preserved without fabricating accuracy.

---

## 22. Known Limitations & Future Improvements

### Known Limitations
- **Simulated Support Integrations:** OCPP 1.6 logs, session telemetry, payment records, refunds, remote resets, and live charger availability are simulated locally or omitted (`live_availability_verified = False`).
- **In-Memory Rate Limiter & Analytics Cache:** Both the login rate limiter and Phase 1/2/K caches are process-local by default (configure `REDIS_URL` for multi-worker shared state).
- **ML Scope:** `kWhDelivered` predictions are statistical estimates from plug-in metadata (no vehicle SoC, battery capacity, or requested energy) and have weak generalization for unseen users (`R² = -0.3700` on unseen chronological users; `-0.0861` on user-grouped split vs. `0.6331` on known returning users).

### Project Documentation & Status
- **Project Status:** Feature-complete through **Phase O** (`81/81` pytest tests passing; `31/31` Playwright headless Edge browser QA checks passing across desktop, tablet, and mobile viewports). Ready for academic milestone evaluation and local/portfolio demonstration; see [docs/LIMITATIONS.md](docs/LIMITATIONS.md) for production-readiness prerequisites.
- **Release History (Phases G–O):** [CHANGELOG.md](CHANGELOG.md) — Waitress/Gunicorn WSGI & health probes (`fb1a634`), SQLite WAL & production `SECRET_KEY` guard (`517bb30`), UI polish & model caching (`77ca661`), Dual-Model ML (`74079a6`), Charging Optimization (`93086de`), Calibration & `userInputs` (`a3f0261`), Confidence Routing (`0adeed8`), and Phase O E2E Validation.
- **Architecture Deep Dive:** [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
- **5–7 Minute Demo Script:** [docs/DEMO_GUIDE.md](docs/DEMO_GUIDE.md)
- **Calibration & Confidence Routing Report:** [docs/CALIBRATION_REPORT.md](docs/CALIBRATION_REPORT.md)
- **Simulation Boundaries & Limitations:** [docs/LIMITATIONS.md](docs/LIMITATIONS.md)
- **Security Policy:** [SECURITY.md](SECURITY.md)

### Team & Mentorship Acknowledgement
ChargePilot was developed as a B.Tech Computer Science & Engineering academic project by a **five-member student team** under the guidance of **one faculty/project mentor**. This public repository preserves the complete codebase and documentation for academic evaluation and portfolio presentation.

### Future Improvements
- Integrate live OCPP 1.6/2.0.1 CSMS WebSocket backends and payment gateway webhooks behind the existing diagnostic interface.
- Upgrade SOP retrieval from TF-IDF to sentence-embedding vector search.
- Back login rate limiting and analytics caching with Redis for multi-worker horizontal scaling.

## JWT API
See [docs/JWT_AUTH.md](docs/JWT_AUTH.md).
