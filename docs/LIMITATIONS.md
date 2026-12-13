# ChargePilot Limitations & Simulation Boundaries

This document clearly separates **real historical data**, **statistical/ML estimates**, and **simulated integrations** in ChargePilot.

## 1. Real Data vs. Simulated Data
| Component | Status | Details |
| :--- | :--- | :--- |
| **Caltech ACN-Data Analytics** (`acn_analytics.py`, `acn_idle_analytics.py`) | **Real Historical Dataset** | Uses `12,699` real sessions (`is_synthetic_sample = 0`) imported from official Caltech ACN-Data exports. Never mixed with simulated ticket fixtures. |
| **OCPP 1.6 Charger Logs** (`diagnostics.py`) | **Simulated** | Backed by `data/mock_ocpp_logs.json` via `integrations/interfaces.py` (`SimulatedOCPPConnector`). No live WebSocket CSMS connection. |
| **Session Telemetry & Payment Records** (`diagnostics.py`) | **Simulated** | Backed by `data/mock_sessions.json` and `data/mock_payments.json`. |
| **Refunds & OCPP Soft Resets** (`action_engine.py`) | **Simulated + Human-Gated** | Marked `is_simulated = 1` and require explicit `Admin`/`Operator` approval before recording execution. |

## 2. Machine Learning Limitations
- **Start-of-Session Energy Predictor (`acn_ml.py`):**
  - Uses only plug-in metadata (`connection_hour`, `day_of_week`, `is_weekend`, `month`, `station_id`, and `user_id` for known users), plus optional driver-submitted `userInputs[0]` (`kWhRequested`, `milesRequested`, `minutesAvailable` with `modifiedAt <= doneChargingTime`). Vehicle battery capacity and SoC are not available in ACN-Data.
  - **Request-Aware Generalization (with `userInputs[0]`, no `user_id`):** `HistGradientBoostingRegressor` achieves `MAE = 3.1237 kWh`, `R² = 0.6600` chronologically (`R² = 0.4997` user-grouped; `LinearRegression` `R² = 0.5413` user-grouped).
  - **Known Returning Users (without `userInputs`):** `LinearRegression` achieves `MAE = 3.0776 kWh`, `R² = 0.6331` on `2,363` known-user holdout sessions (`R² = 0.5930` overall chronological holdout).
  - **Unseen Users (without `userInputs` or `user_id`):** `ExtraTreesRegressor` achieves `MAE = 6.2160 kWh`, `R² = 0.0233` chronologically (`MAE = 4.5720`, `R² = -0.3700` on `177` unseen chronological users; `R² = -0.0861` on `2,328` user-grouped sessions). Predictions for unseen/anonymous users without request inputs are coarse priors and are flagged in the UI.
- **Ticket Classifier (`classifier.py`):**
  - Trained on `225` synthetic/curated EV support examples (`25` per category across `9` categories; `90.67%` 5-fold stratified CV accuracy with 95% Wilson CI `[0.8615, 0.9381]`, `100.0%` training accuracy / `0.0933` overfitting gap, `0.3396` mean OOF top-1 confidence, `multiclass Brier = 0.5181`, `log loss = 1.1636`, `ECE = 0.5671`). Raw softmax probabilities are underconfident and are explicitly labelled as heuristic scores (`confidence_is_calibrated = False`), routed via `High`/`Medium`/`Low` bands in [CALIBRATION_REPORT.md](CALIBRATION_REPORT.md). Real production deployment would require labeling real support tickets and periodic retraining.

## 3. Charging Optimization Assumptions (`charging_optimizer.py`)
- **No Live Availability or Utility Pricing:** `live_availability_verified` is always `False`. Congestion and utilization reflect historical ACN-Data patterns, not live charger occupancy.
- **Power Assumption:** Estimated duration assumes `7.2 kW` effective Level-2 AC charging (`predicted_kwh / 7.2 * 60`).
- **Tariff Handling:** Estimated cost is returned **only** when a positive `tariff_per_kwh` is configured by the user; otherwise `estimated_cost` is `null`.
