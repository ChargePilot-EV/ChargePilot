# ChargePilot — Project Defense & Viva Q&A (32 Questions)

## A. Problem Statement & Motivation
1. **What real-world problem does ChargePilot solve?**
   It automates EV charging driver support triage (correlating complaints with charger logs, session telemetry, and payment records) while giving operators empirical visibility into station utilization, post-charge idle congestion, and expected energy demand using real Caltech ACN-Data.
2. **Why is ChargePilot specific to EV charging rather than a generic IT helpdesk?**
   All 9 ticket categories (`Payment Failure`, `Authentication Failure`, `Charger Offline`, `Slow Charging`, `Energy Mismatch`, etc.), 11 EV SOPs, OCPP 1.6 fault codes (`EVCommunicationError`, `HighTemperature`, `GroundFailure`), and the 12,699-session Caltech ACN-Data analytics are domain-specific to EVSE operations.

## B. System Architecture & Database
3. **Why did you choose Flask and SQLite instead of microservices or PostgreSQL?**
   Flask + SQLite (`WAL` mode + `PRAGMA foreign_keys = ON` + `busy_timeout = 30000`) runs locally on Windows with zero external database setup while supporting concurrent reads/writes and clean relational integrity across 9 tables.
4. **How do you keep real ACN-Data separate from simulated ticket fixtures?**
   Real ACN-Data lives in `acn_dataset_imports` and `acn_sessions` (filtered by `is_synthetic_sample = 0`), completely separate from `tickets`, `diagnostics`, `resolutions`, `actions`, and `audit_logs`.
5. **How does `integrations/interfaces.py` support future production hardware?**
   It defines runtime-checkable Python `Protocol`s (`OCPPConnector`, `SessionTelemetryProvider`, `PaymentGatewayProvider`, `ActionExecutor`) currently backed by `Simulated*` JSON/SQLite adapters so live CSMS/payment providers can be swapped in without changing `agents.py`.

## C. Five-Agent Orchestration & Advisory Optimization
6. **Name the 5 core agents and their execution order.**
   `DiagnosisAgent` -> `RetrievalAgent` -> `ResolutionAgent` -> `ValidationAgent` -> `EscalationAgent`, followed by `ActionEngine` and the advisory `OptimizationAgent`.
7. **How does `ValidationAgent` compute `combined_confidence`?**
   `0.40 * diagnosis_confidence + 0.40 * retrieval_similarity + 0.20 * resolution_completeness`, clamped to `[0.0, 1.0]`.
8. **Does `OptimizationAgent` ever execute charger commands or reroute live chargers?**
   No. It is strictly advisory (`advisory_only = True`, `auto_executed = False`), logging `OPTIMIZATION_RECOMMENDED` to `audit_logs` for human visibility.

## D. Knowledge Retrieval (SOP Search)
9. **How does `RetrievalAgent` retrieve EV SOPs, and why TF-IDF instead of an LLM?**
   `retrieval.py` uses `TfidfVectorizer` + `cosine_similarity` over 11 curated SOPs in `data/ev_knowledge_base.json`, filtering out zero-similarity (`<= 0.0`) articles. TF-IDF is deterministic, offline, fast, and avoids paid APIs or hallucinated procedures.
10. **What happens if no SOP matches a query?**
    Zero-similarity articles are filtered out (`top_sim = 0.0`), which lowers `combined_confidence` and helps trigger human escalation rather than attaching irrelevant SOPs.

## E. Ticket Classification, Calibration & Confidence Routing
11. **What algorithm does `TicketClassifier` use and what is its CV performance?**
    `TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, max_features=4000)` + `LogisticRegression(C=2.5, class_weight="balanced")` over 225 balanced samples (25 per class across 9 classes, 0 duplicates). Under 5-fold `StratifiedKFold`, it achieves `90.67%` accuracy (`95% Wilson CI [0.8615, 0.9381]`), `0.9069` Macro F1, and `0.9069` Weighted F1.
12. **Why did you keep `LogisticRegression` over `CalibratedClassifierCV`?**
    In 5-fold stratified CV, `CalibratedClassifierCV(LogisticRegression)` lowered accuracy (`0.8978` vs `0.9067`) and Macro F1 (`0.8982` vs `0.9069`), even though it improved ECE (`0.2267` vs `0.5671`). Per our reliability rule, we preserved the higher-accuracy model and explicitly marked its scores `confidence_is_calibrated = False`.
13. **Why is raw `LogisticRegression` confidence underconfident (`0.3396` mean vs `90.67%` accuracy)?**
    With 9 classes (`1/9 = 0.111` baseline) and L2 regularization on a small 225-sample TF-IDF vocabulary, predicted probabilities are compressed toward the uniform prior (`multiclass Brier = 0.5181`, `log_loss = 1.1636`, `ECE = 0.5671`).
14. **How do confidence bands and human-review routing work?**
    `classify_confidence_band()` maps predictions to `High` (`>= 0.55` & `margin >= 0.08`), `Medium` (`0.35–0.55` & `margin >= 0.08`), or `Low` (`< 0.35`, `margin < 0.08`, or missing/invalid). `Low` triggers `human_review_required = True` in `EscalationAgent`.
15. **Can low ML confidence downgrade a `P1` ticket?**
    No. `severity.py` uses deterministic diagnostic rules (`payment_energy_mismatch`, `GroundFailure`, safety keywords); ML confidence `< 0.35` only prevents silent `P4` assignment by promoting to `P3`.

## F. Three-Tier kWh Prediction & Target Leakage Prevention
16. **Why are there three tiers in `acn_ml.py` (`Request-Aware`, `Returning-User`, `Generalization`)?**
    Because plug-in metadata without `user_id` or `userInputs` has near-zero predictive power (`ExtraTreesRegressor` `R² = 0.0233` chronological; `-0.0861` user-grouped). Separating tiers prevents `user_id` memorization from masquerading as unseen-user generalization.
17. **How did you prevent target leakage in `acn_ml.py`?**
    (a) Future timestamps (`disconnect_time`, `done_charging_time`, `duration_minutes`, `idle_minutes`) are strictly excluded; (b) `userInputs[0]` (`kWhRequested`, `milesRequested`, `minutesAvailable`) is only used when `modifiedAt <= doneChargingTime` (excluding 8 post-charge updates); (c) splits are chronological 80/20 and `GroupShuffleSplit` by `user_id`.
18. **What metrics does the `Request-Aware` tier achieve without `user_id`?**
    `HistGradientBoostingRegressor` achieves `MAE = 3.1237 kWh`, `R² = 0.6600` on chronological holdout, and `LinearRegression` / `HistGradientBoostingRegressor` achieve `R² = 0.5413` / `0.4997` on user-grouped unseen-user holdout (vs. `DummyRegressor` `R² = -0.0819`).

## G. ACN Dataset & Analytics
19. **What real dataset is integrated and how is data quality enforced?**
    `12,699` real Caltech ACN-Data sessions (`110,863.52 kWh`, `54` stations, `348` unique users, `1,959` null `user_id`s). `acn_ingestion.py` validates required fields, normalizes RFC-2822/ISO-8601 timestamps, rejects negative kWh or `disconnect < connection`, and deduplicates by `session_id`.
20. **How are idle time and statistical anomalies computed?**
    `acn_idle_analytics.py` computes `disconnect_time - done_charging_time` over `11,584` valid sessions (`54.1%` idle share), excluding missing/negative durations. `acn_analytics.py` flags `1.5× IQR` outliers (`668` kWh, `180` duration, `129` idle) explicitly labelled as statistical anomalies, not hardware faults.

## H. Charging Optimization (`charging_optimizer.py`)
21. **How does `charging_optimizer.py` rank stations and time windows?**
    It evaluates candidate `(station_id, local_hour)` pairs using configurable normalized weights across `utilization (0.25)`, `congestion (0.30)`, `demand (0.15)`, `efficiency (0.15)`, `tariff (0.05)`, and `data_confidence (0.10)` with deterministic `(-score, station_id, hour)` tie-breaking.
22. **How do you prevent false claims about live availability or electricity prices?**
    `live_availability_verified` is always `False`, duration uses a documented `7.2 kW` Level-2 AC assumption, and `estimated_cost` is `None` unless a positive `tariff_per_kwh` is explicitly configured.

## I. Human-in-the-Loop Approvals & Security
23. **How do you prevent double-execution or order-dependent bugs on approvals?**
    `action_engine.py` checks `approval_status in ("Approved", "Rejected")` (idempotency guard), rejects non-approval informational actions (`requires_approval = 0`), supports `idempotency_key` in audit metadata, and recalculates ticket status from all approval-required actions in SQLite so approval order never matters.
24. **How are authentication, RBAC, CSRF, and XSS enforced?**
    `auth.py` uses Werkzeug password hashing, login rate limiting (5 attempts / 300s per IP+username), and server-side `@login_required` / `@roles_required` (`Admin`, `Operator`, `Viewer`). `Flask-WTF` enforces CSRF on all POSTs/AJAX, `app.py` emits per-request CSP nonces (`csp_nonce`), and JS escapes dynamic DOM output.
25. **How is SQL injection and CSV formula injection prevented?**
    All SQLite queries in `database.py` use `?` placeholders with `LIKE` wildcard escaping (`\`), and `/tickets/export` prefixes `=`, `+`, `-`, `@`, `\t`, `\r` cells with `'`.

## J. Testing, Performance & Reproducibility
26. **How thoroughly is ChargePilot tested?**
    `81/81` pytest tests (unit, integration, security/penetration, Waitress concurrency, ML/calibration, E2E) and `31/31` Playwright headless Edge browser checks across `1920x1080`, `1366x768`, `768x1024`, and `390x844` viewports.
27. **What are the measured response/compute benchmarks?**
    `create_app`: `51.0 ms`; warm ACN analytics: `19.9 ms`; warm idle analytics: `16.0 ms`; warm kWh predict: `6.1 ms`; classifier inference: `2.93 ms`; warm charging optimizer: `471.6 ms`.
28. **Can a fresh machine run ChargePilot without your existing database?**
    Yes. `create_app` initializes all 9 SQLite tables via `init_db()`, seeds 3 sample tickets if empty, and `flask --app app create-admin` bootstraps the initial Admin cleanly.

## K. Limitations & Future Work
29. **What are the honest limitations of the current system?**
    (1) OCPP/session/payment/action integrations are local JSON/SQLite simulators; (2) `live_availability_verified` is `False`; (3) classifier training data has `225` curated samples with uncalibrated heuristic probabilities; (4) unseen-user kWh prediction without `userInputs` has near-zero `R²`.
30. **What if a session has neither `user_id` nor `kWhRequested`?**
    `predict_session_kwh()` safely falls back to the `generalization` tier (`ExtraTreesRegressor` without `user_id`) and displays the `Limited Generalization Notice`.
31. **How would you deploy ChargePilot in multi-worker production?**
    Run via `waitress-serve` (Windows) or `gunicorn` (`Procfile`), set `FLASK_ENV=production`, a strong `SECRET_KEY`, `SESSION_COOKIE_SECURE=1`, `HSTS_ENABLED=1`, `TRUST_PROXY_COUNT`, and `REDIS_URL` for shared rate limiting and analytics caching.
32. **What are the highest-value next steps after v1.0?**
    Connect real OCPP 1.6/2.0.1 CSMS WebSocket feeds and payment webhooks behind `integrations/interfaces.py`, expand labeled support tickets for classifier calibration, and capture vehicle SoC / requested energy at plug-in.
