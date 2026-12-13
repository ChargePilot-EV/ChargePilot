# ChargePilot — Pre-Demo Verification & Recovery Checklist

**Code Freeze Baseline:** Commit `db04e8b` (`main`)

---

## 1. Pre-Demo Environment & Integrity Check (5 Minutes Before)
- [ ] Open PowerShell in `C:\Users\Harshita\OneDrive\Desktop\ChargePilot EV`.
- [ ] Activate virtual environment: `.\.venv\Scripts\Activate.ps1`
- [ ] Confirm Git freeze state (optional check): `git log -n 1 --oneline` shows `db04e8b`.
- [ ] Confirm SQLite DB exists and is intact (`12,699` ACN sessions, `8` tickets):
  ```powershell
  .\.venv\Scripts\python.exe -c "import sqlite3; c=sqlite3.connect('instance/chargepilot.db'); print(c.execute('SELECT COUNT(*) FROM acn_sessions').fetchone(), c.execute('SELECT COUNT(*) FROM tickets').fetchone())"
  ```
- [ ] Confirm model artifacts exist: `models\ticket_classifier.joblib`, `models\kwh_predictor.joblib`, `models\model_metrics.json`.

## 2. Operator Account Verification
- [ ] Ensure an Admin/Operator account exists. If running on a fresh DB, create one securely:
  ```powershell
  .\.venv\Scripts\flask.exe --app app create-admin
  ```
- [ ] Keep demo credentials ready in a private note (never commit credentials to Git).

## 3. Start Application Server (Waitress)
```powershell
.\.venv\Scripts\waitress-serve.exe --host=127.0.0.1 --port=5000 --threads=4 wsgi:application
```
- [ ] Verify `/healthz` returns `{"status": "ok"}` and `/readyz` returns `{"status": "ready"}`.

## 4. Browser Preparation
- [ ] Open Microsoft Edge or Chrome at `http://127.0.0.1:5000/`.
- [ ] Confirm dark navy/cyan theme renders cleanly and browser zoom is `100%`.
- [ ] Keep DevTools closed unless demonstrating zero console errors or network JSON payloads.

## 5. Sample Data Ready for Live Input
- **Scenario A (Payment Failure, P1, Pending Approval):** `CHG-BLR-101` / `SES-9001` / `TXN-5001`
- **Scenario B (Low Confidence + 0/3 Evidence, Escalated):** `CHG-UNKNOWN-999` / `SES-UNKNOWN-000` / `TXN-UNKNOWN-000`
- **Scenario C (Slow Charging / Thermal, P3, High Confidence):** `CHG-MUM-309` / `SES-9003` / `TXN-5003`
- **kWh Predictor Known User:** Station `2-39-139-28`, User `000000489` (and blank User + `kWh Req. = 12` for Request-Aware tier).
- **Charging Optimizer:** Hour `11`, Day `Tue`, Tariff `12.50`.

## 6. Backup & Recovery Steps
- **Before the demo, take a non-destructive online SQLite backup:**
  ```powershell
  sqlite3 instance/chargepilot.db ".backup instance/chargepilot_demo_backup.db"
  ```
- **If demo ticket state needs to be restored after rehearsal:** Stop Waitress (`Ctrl+C`), copy `instance/chargepilot_demo_backup.db` back over `instance/chargepilot.db` (removing any `-wal`/`-shm` sidecars first), and restart Waitress.
- **Backup Recording:** Have pre-captured QA screenshots (`intake_desktop.png`, `ticket_detail_scenario_a.png`, `dashboard_desktop.png`, `dashboard_acn_charts.png`, `dashboard_mobile.png`) available in case of projector/network issues.
