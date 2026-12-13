# ChargePilot Demonstration Guide (5–7 Minutes)

This guide outlines a clean, repeatable 5–7 minute live demonstration sequence.

## Pre-Demo Setup (1 Minute Before)
1. Activate `.venv` and ensure an Admin account exists (`flask --app app create-admin`).
2. Start the server with Waitress:
   ```powershell
   .\.venv\Scripts\waitress-serve.exe --host=127.0.0.1 --port=5000 --threads=4 wsgi:application
   ```
3. Open `http://127.0.0.1:5000` in Microsoft Edge / Chrome.

---

## 1. Public Driver Intake & Scenario A (1.5 min)
1. Show `/` (Driver Intake) — note that drivers do **not** need to log in.
2. Click **Load Scenario A (Payment Failure)** (`CHG-BLR-101` / `SES-9001` / `TXN-5001`).
3. Submit the ticket and show the public confirmation page (`/confirmation/<ticket_id>`), noting that operator-only links are hidden from public drivers.

## 2. Login & RBAC Security Boundaries (1 min)
1. Navigate to `/login` and sign in as an **Admin** or **Operator**.
2. Briefly note server-side RBAC (`Admin`, `Operator`, `Viewer`), rate limiting, and CSRF protection.

## 3. Ticket Diagnosis, 5-Agent Trace & Human Approval (1.5 min)
1. Open the newly created Scenario A ticket in `/tickets/<ticket_id>`.
2. Walk through:
   - `Payment Failure` classification + `P1` severity.
   - `3/3` simulated diagnostic sources showing `INR 500.00` captured vs. `0.0 kWh` delivered (`EVCommunicationError`).
   - All **5 agents** in the trace (`DiagnosisAgent` → `RetrievalAgent` → `ResolutionAgent` → `ValidationAgent` → `EscalationAgent`).
   - Pending human approvals for **Simulated Refund** and **Simulated OCPP Soft Reset** — approve one action to show order-independent approval and the `audit_logs` trail (including `OPTIMIZATION_RECOMMENDED`).
3. Contrast with **Scenario B** (unknown IDs → `0/3` sources → `Escalated` with no unsafe automated actions).

## 4. Operator Dashboard & Real Caltech ACN-Data Analytics (1 min)
1. Open `/dashboard` and highlight the **6 live SQLite KPI cards**, ticket queue filters (`24h`/`48h`/`7d`, search, CSV export), and **12,699 real Caltech ACN sessions** (`110,863.52 kWh`, `54` stations).
2. Point out the **54.1% idle share** chart, **1.5× IQR statistical anomaly table** (explicitly labelled not hardware faults), and the **Dual-Model Energy Predictor** (`Returning-User Model` vs. `Generalization Model`).

## 5. Intelligent Charging Optimization & Limitations (1 min)
1. Scroll to **Intelligent Charging Optimization** (`#charging-optimization`).
2. Enter `Hour = 11`, `Day = Tue`, optional `Tariff = 12.50`, and click **Generate Optimization Plan**.
3. Highlight the top station, suggested 2-hour window, estimated kWh/duration (`7.2 kW` assumption), congestion level, confidence score, alternative stations table, and the **Historical Estimate Disclaimer** (`Live Availability: Not Connected`).
