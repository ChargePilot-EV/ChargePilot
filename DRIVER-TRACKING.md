# ChargePilot Module 4 | Driver ticket tracking

## Update your local installation

1. Stop the server and any independent monitor with Ctrl+C. Back up the whole existing ChargePilot directory, including instance/chargepilot.db and .env.
2. For the previous Module 4 Analytics build, copy the contents of the update's ChargePilot folder into your existing ChargePilot folder. Replace the matching files. Do not nest another ChargePilot folder inside it. Keep the existing instance folder, .env and .venv. The archive does not contain a database, a secret key or installed dependencies.
3. Run Start-Module-4.cmd. Startup adds a SQLite trigger to clear an outdated resolution confirmation when a completed ticket becomes active again. No existing ticket is deleted. Use Ctrl+F5 if the browser cached an older stylesheet.
4. If installing from scratch, extract the full archive instead. Complete first-time setup as described in MODULE-4.md. Keep authentication enabled. The local server is normally at http://127.0.0.1:5000.

## Driver

Submit a ticket. Choose Save tracking details on the confirmation page to download a private text file containing the ticket ID and code. Keep it private. No email is sent.

Choose Track my ticket in the menu, or visit /track. The 20 most recently submitted or verified tickets are available in this browser session. No other tickets are revealed by email alone. If you closed your browser, signed in or out, or cleared access, enter your ticket ID, the original email and the private tracking code. Save your codes before using Clear browser access on a shared device.

Refresh the ticket to see its current status, the timeline, driver guidance, responses and simulated approval decisions. Still waiting for a decision records an interim rating. Return to confirm an eligible fix or report failure. After a completed fix you can also choose Reopen ticket. Each ticket contributes at most one current rating. Earlier feedback events remain in the audit history.

## Operator

Open Tickets and select the ticket. Under Driver communication, use Post response for a driver-visible message. Keep internal notes in the action review controls. Review any outstanding sensitive actions before marking a ticket resolved. A customer can then confirm success. An operator-assisted case does not count as an AI-only fix.

For an older ticket or lost code, verify the driver's identity independently first. Open Issue a replacement tracking code, confirm the check, then issue and share the new code privately with that driver. Code replacement invalidates previous driver access for this ticket. The app cannot recover an old code or verify an email inbox. Avoid resubmitting the replacement form.

## Analytics

Refresh Analytics after the driver responds. Confirmed success requires positive feedback and a resolved or closed ticket. Reopening removes the previous success and AI credit, clears the completion time and returns the case to review. The bottom metric definitions dropdown has been removed. Service monitoring, date filters and the export link remain available.
