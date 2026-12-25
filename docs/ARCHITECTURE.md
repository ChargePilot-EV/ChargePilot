# ChargePilot System Architecture

## 1. High-Level Overview
ChargePilot consists of two decoupled pillars backed by a shared SQLite database (`WAL` mode + `PRAGMA foreign_keys = ON`):

```text
Public Driver Intake (/, /submit-ticket)
   │
   ▼
TicketClassifier (TF-IDF + LogReg, 9 categories)
   │
   ▼
Simulated Multi-Source Diagnostics (OCPP 1.6 / Session / Payment JSON)
   │
   ▼
SeverityEngine (P1–P4 deterministic rules + uncertainty guard)
   │
   ▼
5-Agent Sequential Orchestrator (agents.py)
   ├── 1. DiagnosisAgent
   ├── 2. RetrievalAgent (TF-IDF cosine similarity across 11 EV SOPs)
   ├── 3. ResolutionAgent
   ├── 4. ValidationAgent (0.40*Diag + 0.40*Ret + 0.20*Comp)
   └── 5. EscalationAgent (threshold 0.55 + safety/evidence guards)
   │
   ├──► ActionEngine (Pending human approval for refund / OCPP soft reset)
   ├──► Jira REST integration (opt-in; escalated tickets only, issue reference persisted locally)
   └──► OptimizationAgent (Advisory charging plan logged to audit_logs)

Operator Dashboard (/dashboard, /tickets, /admin/users)
   ├── Ticket KPIs, Filters, CSV Export & Human Approval Controls
   ├── Phase 1 ACN Analytics (acn_analytics.py)
   ├── Phase 2 Idle Analytics & Dual-Model kWh Predictor (acn_idle_analytics.py, acn_ml.py)
   └── Phase K Intelligent Charging Optimization (charging_optimizer.py)
```

## 2. Core Modules
- `app.py`: Flask application factory (`create_app`), routes, CSRF, CSP nonces, security headers, `/healthz`, `/readyz`.
- `auth.py`: Operator authentication, Werkzeug hashing, rate limiting (in-memory or Redis), RBAC decorators (`@login_required`, `@roles_required`), and `security_audit_logs`.
- `database.py`: SQLite schema (`tickets`, `diagnostics`, `resolutions`, `actions`, `audit_logs`, `acn_dataset_imports`, `acn_sessions`, `operators`, `security_audit_logs`) and parameterized queries. Ticket rows include the linked Jira issue ID/key and sync state.
- `classifier.py` & `severity.py`: 9-class TF-IDF + LogisticRegression classifier (`225` training rows, `25` per class) with uncertainty flags (`confidence_margin`, `is_uncertain`) and deterministic P1–P4 triage.
- `diagnostics.py`, `retrieval.py`, `resolution.py`, `action_engine.py`, `audit.py`: Simulated 3-source diagnostics with cross-source ID validation, TF-IDF SOP retrieval, structured resolution generation, order-independent human approvals, and immutable audit trail.
- `acn_ingestion.py`, `acn_analytics.py`, `acn_idle_analytics.py`, `acn_ml.py`: Real Caltech ACN-Data (`is_synthetic_sample = 0`) ingestion, timezone-aware analytics, IQR outlier detection, idle-time breakdown, and dual-model `kWhDelivered` prediction (`ExtraTreesRegressor` generalization + `LinearRegression` returning-user).
- `charging_optimizer.py`: Deterministic, weighted multi-criteria station & time-window scoring engine (`live_availability_verified = False`).
- `integrations/interfaces.py`: `Protocol` interfaces for future CSMS/OCPP and payment providers.
- `integrations/jira_services.py`: Scoped-token Jira Cloud REST client for idempotent issue creation from escalated ticket, diagnostic, resolution, and escalation data.
