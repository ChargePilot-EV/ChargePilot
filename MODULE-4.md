# ChargePilot • Milestone 4

## Local setup on Windows

1. Extract the whole ZIP into a new folder. Keep your existing checkout separate.
2. Install Python 3.12 if needed. Double-click Start-Module-4.cmd. The first run installs the pinned packages into a local virtual environment and requires internet access.
3. Create your own admin account in the browser and sign in. Open [Support analytics](http://127.0.0.1:5000/support) from the top menu or the EV operations dashboard. The app listens on localhost only. Stop it with Ctrl+C.
4. If the browser does not open, visit [first-time setup](http://127.0.0.1:5000/setup-admin). Existing installations use [sign in](http://127.0.0.1:5000/login?next=/support).

For manual setup in PowerShell, open the extracted ChargePilot folder and run

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run_support.py
```

The launcher creates a private .env when absent. If you reuse an existing .env, set a unique SECRET_KEY and keep authentication and CSRF enabled. Back up existing databases before applying changes. The app adds two tracking tables and two outcome triggers on initialization. This package ships without local accounts, environment secrets or a database.

## Demo

- Open /support. The first three tickets use simulated fixtures. The desktop and mobile previews show an additional test submission, a rating and one successful local readiness sample. These results vary by run.
- Select New ticket. Try the slow-charging sample with no previous attempts. Submit and give feedback from the same browser. A driver confirmation can close eligible guidance cases only. A failed solution or a request for a person sends the ticket to human review. Save the tracking details. Open Track my ticket in this session or use the ticket ID, email and private code from another browser. Waiting is provisional. See DRIVER-TRACKING.md.
- Try three previous attempts, an explicit human request, or the failed-payment scenario. Check the review list and open the ticket to inspect its audit history. P1 and combined confidence below 0.70 trigger review alongside existing diagnostic and safety rules. Pending approvals retain their workflow status and stay visible for operator decisions.
- Use EV operations for the previous dashboard, filters, charging analytics and approval controls. The support page has a separate layout and no external CSS or JS dependencies. Bootstrap and Chart.js are bundled locally. Dashboard navigation now uses a shared top menu.

## Measurement limits

All ticket percentages use tickets created in the selected UTC period. See ANALYTICS-UPDATE.md for filters and optional independent monitoring. Confirmed success requires positive driver feedback and a resolved or closed state. AI resolution also requires an unassisted fix. The KB metric uses a top similarity score of at least 0.20 as a relevance proxy. The chart uses UTC, counts newly received tickets and counts current resolutions by their recorded completion date. A reopened case loses its previous completion time. The response timer covers the whole triage pipeline.

The classifier panel shows five-fold cross-validation on 225 curated samples. Run python milestone4.py to refresh it after changing training data. The separate readiness process samples /readyz every minute while the launcher runs. The dashboard reports successful samples over the last 24 hours. It cannot measure downtime when the monitor itself is stopped. Dashes mean no observations. Ratings, timing and availability are not backfilled.

## Verification

Run python -m pytest -q tests/test_milestone4.py tests/test_support_metrics.py tests/test_driver_tracking.py for the Module 4 checks. The existing project documentation describes the earlier baseline. The local update is based on ChargePilot-EV/ChargePilot commit 8d6aa72. No live charger, payment, refund or external deployment is included.
