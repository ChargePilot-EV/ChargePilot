# ChargePilot Module 4 analytics update

## Update an existing installation

Stop the server and monitor with Ctrl+C. Back up your existing project folder, including instance/chargepilot.db and .env. Extract the update into your existing ChargePilot folder so app.py is alongside the existing Start-Module-4.cmd. Keep your instance folder, .env and .venv. This update does not include a database, passwords or any synthetic results. It requires no database migration from the previous Module 4 build.

Run Start-Module-4.cmd and open Analytics. Refresh the browser with Ctrl+F5 if an old stylesheet is cached. A new installation has its own demo tickets and administrator setup. See MODULE-4.md.

## Ticket dates and denominators

Today, 7 days and 30 days include the current UTC calendar date. All time is the default. The filter uses ticket creation dates, including for feedback, review queues and resolved counts. The activity chart counts arrivals and current completions by day for the selected tickets. All time keeps a seven-day chart. Scroll the chart horizontally on narrower screens. Export all tickets remains unfiltered.

The /support page and the support object in /api/metrics accept ?period=today, ?period=7d, ?period=30d and ?period=all. The offline classifier panel is independent of the ticket dates.

AI resolution and confirmed success show counts against all selected tickets. Average similarity excludes missing scores. KB coverage uses the full selected ticket count with a minimum top similarity of 0.20. The satisfaction average uses only submitted ratings. Empty percentages show a dash when there is no denominator.

## Independent monitoring (optional)

Normal startup runs one monitor that stops with the app. To continue monitoring through app stops, run the normal launcher once for setup, stop it, then open Start-Monitor.cmd in its own window. In PowerShell, start and restart the server using:

    .\Start-Module-4.cmd --independent-monitor

Keep exactly one monitor window running. Stop it separately with Ctrl+C. A failed readiness request counts as a failed sample. When the monitor or PC is off, missing minutes remain unobserved. This local monitor cannot measure availability from another network.

Monitoring always uses 1,440 UTC minute slots ending with the current minute. For example, 78 successes and no failures show 100% sampled uptime and 5.4% monitoring coverage. When no checks exist, uptime is unknown and coverage is 0%.
