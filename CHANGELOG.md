# Changelog

All notable releases of **ChargePilot – AI-Powered EV Ticket Resolution & Charging Analytics Platform** are documented below.

## [Phase O] – Pending Commit
### Added / Fixed
- `diagnostics.py`: Hardened `_load_json_fixture()` to fail safely on `json.JSONDecodeError` and `OSError` in addition to `FileNotFoundError`.
- `action_engine.py`: Added guard rejecting approvals/rejections on informational actions (`requires_approval = 0`) and persisted optional `idempotency_key` in audit metadata.
- `integrations/interfaces.py`: Added empty-ID validation across `SimulatedOCPPConnector`, `SimulatedSessionProvider`, and `SimulatedPaymentProvider`, plus positive integer validation and `idempotency_key` forwarding in `SimulatedActionExecutor`.
- `tests/test_phase_o_e2e.py`: Added 3 end-to-end tests covering all major ticket workflows, integration contracts/safe failure modes, idempotency, and fresh-DB reproducibility.

## [Phase N] – `0adeed8`
### Added / Updated
- `classifier.py`, `config.py`: Added configurable `High` (`>= 0.55`), `Medium` (`0.35–0.55`), and `Low` (`< 0.35` or margin `< 0.08`) confidence bands (`classify_confidence_band`), explicit `confidence_is_calibrated = False`, and leakage-free multiclass calibration diagnostics (`multiclass_brier_score = 0.5181`, `log_loss = 1.1636`, `expected_calibration_error = 0.5671`, 5-bin reliability diagram, per-class calibration, and 95% Wilson CI `[0.8615, 0.9381]`).
- `agents.py`: Updated `EscalationAgent` and `ChargePilotOrchestrator` to route `Low`/ambiguous ML predictions to human review while preserving deterministic P1–P4 severity rules.
- `app.py`, `templates/ticket_detail.html`: Displayed ML confidence band, routing reason, and heuristic-vs-severity distinction on ticket investigation pages.
- `docs/CALIBRATION_REPORT.md`: Added reliability diagram, per-class diagnostics, and confidence-routing documentation.
- `tests/test_phase_n_routing.py`: Added 3 regression tests for confidence thresholds, invalid inputs, multiclass calibration, and human-review routing.

## [Phase M] – `a3f0261`
### Added / Updated
- `evaluate_models.py`: Reproducible evaluation runner reporting stratified CV accuracy, train-vs-CV overfitting gap, top-1 Brier score, Expected Calibration Error (ECE), and kWh model metrics.
- `classifier.py`: Added `train_accuracy`, `overfitting_gap`, `oof_mean_confidence`, `top1_brier_score`, and `expected_calibration_error` to `evaluate_classifier()` and `compare_classifier_models()`, preserving `LogisticRegression(C=2.5)` (`0.9067` CV accuracy, `0.9069` Macro F1).
- `acn_ml.py`, `app.py`, `templates/dashboard.html`: Added leakage-guarded `userInputs[0]` (`kWhRequested`, `milesRequested`, `minutesAvailable`, `modifiedAt <= doneChargingTime`) extraction and `request_aware_pipeline` (`HistGradientBoostingRegressor`, `R² = 0.6600` chronological, `R² = 0.4997`–`0.5413` user-grouped without `user_id`), plus optional `kwh_requested` support in `/acn/predict-kwh` and the dashboard Energy Predictor.
- `tests/test_phase_m_ml.py`: Added 4 regression tests for calibration/overfitting metrics, `userInputs` target-leakage guard, 3-tier prediction routing, and reproducible evaluation.

## [Phase K] – `93086de`
### Added
- `charging_optimizer.py`: Explainable, deterministic EV charging station & time-window optimization engine using historical Caltech ACN-Data (`is_synthetic_sample = 0`), idle-congestion ratios, active efficiency, and `predict_session_kwh()`.
- Configurable scoring weights (`utilization`, `congestion`, `demand`, `efficiency`, `tariff`, `data_confidence`) with explicit `7.2 kW` Level-2 AC duration assumptions, optional user-configured tariff (`estimated_cost = None` when unconfigured), and `live_availability_verified = False`.
- `OptimizationAgent` in `agents.py`: Advisory-only service integrated into `ChargePilotOrchestrator.process_ticket()` logging `OPTIMIZATION_RECOMMENDED` in `audit_logs` without auto-executing physical or financial actions.
- `/api/optimize-charging` (`GET`/`POST`, `@login_required`, CSRF-protected) in `app.py` and the **Intelligent Charging Optimization** section in `templates/dashboard.html`.
- `tests/test_phase_k_optimizer.py`: 4 regression tests for scoring, determinism, fallbacks, validation, agent audit logging, RBAC, and CSRF.

### Evaluated (Preserved)
- Evaluated expanded session-start ML features (`hour_sin`, `hour_cos`, `space_id`, `site_id`, lagged `prior_station_avg_kwh`). Because user-grouped unseen-user R² degraded (`-0.1055` ExtraTrees / `-0.0923` GradientBoosting vs. `-0.0819` DummyRegressor), the Phase J dual-model was preserved.

## [Phase J] – `74079a6`
### Changed
- `acn_ml.py`: Separated the leakage-free `generalization_pipeline` (`ExtraTreesRegressor`, `include_user_id=False`, chronological `R² = 0.0233`, unseen-user `MAE = 4.5720`, `R² = -0.3700`) from `returning_user_pipeline` (`LinearRegression`, `include_user_id=True`, `MAE = 3.3033`, `R² = 0.5930`) and added `ExtraTreesRegressor` + `HistGradientBoostingRegressor` + user-grouped split evaluation.
- `classifier.py` & `severity.py`: Added `compare_classifier_models()`, `confidence_margin`, `is_uncertain`, and `uncertainty_note`, and raised the low-confidence `P3` severity guard to `< 0.35`.
- `templates/dashboard.html`: Updated Energy Predictor UI to display `Returning-User Model` vs. `Generalization Model` badges and limited-generalization notices.
- `tests/test_phase_j_ml.py`: Added 3 regression tests for dual-model routing and classifier uncertainty.

## [Phase I] – `77ca661`
### Changed
- `templates/confirmation.html`: Hid operator-only links from unauthenticated drivers while preserving authenticated operator navigation.
- `app.py` & `templates/dashboard.html`: Added `24h`/`48h`/`7d` date filters and CSV export parity to the dashboard ticket queue, added known ACN station ID `<datalist>` autocomplete, added process-local kWh model caching, and added an inline SVG favicon.
- `tests/test_phase_i_polish.py`: Added 3 regression tests.

## [Phase H] – `517bb30`
### Changed
- `app.py` & `config.py`: Enforced strict `SECRET_KEY` validation when `FLASK_ENV=production` or `PRODUCTION_STRICT=1`.
- `database.py`: Enabled SQLite `WAL` journal mode and `busy_timeout = 30000` for concurrent reliability.
- `cache_backend.py`: Verified Redis 6.x/7+ compatibility with safe in-memory fallback.
- `tests/test_phase_h_release.py`: Added Waitress concurrency and SQLite WAL backup/restore tests.

## [Phase G] – `fb1a634`
### Added
- `wsgi.py` & `Procfile`: Production Waitress (`windows`) and Gunicorn (`linux`) WSGI packaging.
- `/healthz` and `/readyz` liveness/readiness probes.
- Per-request CSP nonces (`csp_nonce`), optional HSTS (`HSTS_ENABLED`), and configurable `ProxyFix` (`TRUST_PROXY_COUNT`).
- `cache_backend.py`: Optional Redis-backed login rate limiting and analytics caching with automatic in-memory fallback.
- `integrations/interfaces.py`: `OCPPConnector`, `SessionTelemetryProvider`, `PaymentGatewayProvider`, and `ActionExecutor` `Protocol`s wrapping simulated adapters.
- `tests/test_phase_g_production.py`: Added 4 production-readiness tests.
