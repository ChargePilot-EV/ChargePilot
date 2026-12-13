# ChargePilot — Final 8–10 Minute Live Demonstration Script

**Code Freeze Baseline:** `db04e8b` (`main`, `81/81` pytest tests passing, `31/31` Playwright Edge QA checks passing).

---

## Segment 1 — Problem & Architecture Introduction (0:00 – 1:15)
- **Talking Points:**
  - ChargePilot solves two EV charging operations problems: (1) high-friction driver support triage across OCPP logs, session telemetry, and payment records, and (2) station utilization, idle-time congestion, and energy demand estimation using **12,699 real Caltech ACN-Data sessions**.
  - Explicitly state the boundary upfront: **OCPP 1.6 logs, session telemetry, payment lookups, refunds, and remote resets are simulated local JSON/SQLite adapters (`integrations/interfaces.py`), whereas Caltech ACN-Data analytics and ML models run on real historical session data.**
- **Screen:** Open `http://127.0.0.1:5000/` (Public Driver Intake). Note that drivers submit tickets without logging in, while operator routes (`/dashboard`, `/tickets`, `/admin/users`) are protected by RBAC + CSRF.

---

## Segment 2 — Scenario A: Critical Payment Failure & Human Approval Workflow (1:15 – 3:30)
- **Page:** `/` (Driver Intake)
- **Inputs (Quick-Fill Scenario A):**
  - Charger ID: `CHG-BLR-101` | Session ID: `SES-9001` | Payment TX: `TXN-5001`
  - Description: *"My UPI payment of Rs 500 was deducted for charging at CHG-BLR-101, but the charging session never started and 0 kWh was delivered."*
- **Expected Output on `/confirmation/<ticket_id>`:**
  - Unique `CP-YYYYMMDD-XXXXXX` ticket ID generated.
  - Public confirmation hides operator-only navigation links for unauthenticated drivers.
- **Operator Sign-In & Investigation (`/login` -> `/tickets/<ticket_id>`):**
  - Sign in as an **Operator** or **Admin** on `/login`.
  - Open the Scenario A ticket detail page and point out:
    - **ML Triage:** `Payment Failure` (`~49%` heuristic confidence, `Medium Confidence` band, explicitly labelled *not a calibrated probability*).
    - **Severity:** `P1` (assigned deterministically by `severity.py` due to payment-vs-energy mismatch, independent of ML confidence).
    - **3/3 Simulated Diagnostics:** OCPP `Faulted` (`EVCommunicationError`), Session `Failed` (`0.0 kWh`), Payment `Captured` (`INR 500.00`).
    - **5-Agent Trace:** `DiagnosisAgent` -> `RetrievalAgent` -> `ResolutionAgent` -> `ValidationAgent` (`0.40*Diag + 0.40*Ret + 0.20*Comp`) -> `EscalationAgent`.
    - **Human-in-the-Loop Action Engine:** Two sensitive simulated actions (`RECOMMEND_REFUND`, `RECOMMEND_CHARGER_RESET`) are `Awaiting Approval`.
  - **Demonstrate Approve + Reject:**
    1. Click **Approve** on `[SIMULATED] Recommend Payment Refund (INR 500.00)` -> status stays `Pending Approval` because the second approval is still pending (order-independent!).
    2. Click **Reject** on `[SIMULATED] Recommend Remote OCPP 1.6 Soft Reset` -> ticket transitions to `Resolved`, and `audit_logs` records `ACTION_APPROVED`, `ACTION_REJECTED`, `OPTIMIZATION_RECOMMENDED`, and `TICKET_RESOLVED`.

---

## Segment 3 — Scenario B: Low-Confidence & Insufficient Evidence Routing (3:30 – 5:00)
- **Page:** `/` -> Submit Scenario B (or unknown IDs)
- **Inputs:**
  - Charger ID: `CHG-UNKNOWN-999` | Session ID: `SES-UNKNOWN-000` | Payment TX: `TXN-UNKNOWN-000`
  - Description: *"The charger stopped working suddenly and I need help checking what happened."*
- **Expected Output on `/tickets/<ticket_id>`:**
  - **ML Triage:** `General EV Support` (`~19%` heuristic confidence, `margin ~0.05` -> **`Low Confidence`** band, `human_review_required = True`).
  - **Diagnostics:** `0/3` simulated sources found (`evidence_sufficient = False`).
  - **Routing & Safety:** Escalated to human operator (`status = Escalated`, `P3` priority — never `P4` when confidence/evidence is low). **Zero refund or reset actions are generated.**

---

## Segment 4 — Scenario C: Successful Non-Approval Triage (5:00 – 5:45)
- **Inputs (Quick-Fill Scenario C):**
  - Charger ID: `CHG-MUM-309` | Session ID: `SES-9003` | Payment TX: `TXN-5003`
  - Description: *"Using the 60 kW DC fast charger at BKC Plaza but charging speed dropped to 10 kW due to slow charging."*
- **Expected Output:**
  - `Slow Charging` (`~80%` heuristic confidence, **`High Confidence`** band), `P3`, simulated OCPP `HighTemperature` thermal derating diagnosed, SOPs retrieved, `In Review` with informational guidance only.

---

## Segment 5 — Operator Dashboard, Caltech ACN-Data Analytics & 3-Tier ML (5:45 – 7:45)
- **Page:** `/dashboard`
- **Ticket Queue & KPIs:**
  - Point out the **6 live SQLite KPI cards** (Total, Open/Pending, Resolved/Closed, Escalated, Pending Human Approvals, Critical P1) and **24h/48h/7d** filters + formula-safe CSV export.
- **Real-World ACN-Data Analytics (12,699 Sessions):**
  - Show `12,699` real sessions, `110,863.52 kWh`, `54` stations, `348` unique users, peak hours (`09:00` count / `08:00` energy in `America/Los_Angeles`).
  - Show **Idle-Time Analytics** (`54.1%` idle share across `11,584` valid sessions) and **1.5× IQR Statistical Anomalies** (explicitly labelled *statistical anomalies, not confirmed hardware faults*).
- **3-Tier Energy (`kWhDelivered`) Predictor (`#kwhPredictForm`):**
  1. Enter `Station = 2-39-139-28`, `User ID = 000000489`, leave `kWh Req.` blank -> **`Returning-User Model`** (`LinearRegression`, chronological `R² = 0.5930`, known users `0.6331`).
  2. Clear `User ID` -> **`Generalization Model`** (`ExtraTreesRegressor` without `user_id`, `R² = 0.0233`) with the **Limited Generalization Notice**.
  3. Enter `kWh Req. = 12` (even with blank/unseen `User ID`) -> **`Request-Aware Model`** (`HistGradientBoostingRegressor` trained on leakage-guarded `userInputs[0]`, `R² = 0.6600` chronological / `0.4997` user-grouped).

---

## Segment 6 — Explainable Charging Optimization & Security Close (7:45 – 9:00)
- **Section:** `#charging-optimization` on `/dashboard`
- **Inputs:** `Arrival Hour = 11`, `Day = Tue`, `Configured Tariff = 12.50` -> Click **Generate Optimization Plan**.
- **Expected Output:**
  - Top recommended station, 2-hour window, estimated kWh & duration (`7.2 kW` Level-2 AC assumption), congestion level, confidence score, alternative stations table, and **Historical Estimate Disclaimer (`Live Availability: Not Connected`)**.
- **Wrap-Up (Honest Boundaries):**
  - Reiterate that all OCPP/payment/reset actions are simulated behind `Protocol` interfaces, `TicketClassifier` uses heuristic confidence scores (`confidence_is_calibrated = False`), and automated verification stands at **81/81 pytest** + **31/31 Playwright Edge QA** checks.
