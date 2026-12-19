# ChargePilot • Unified interface

## Update your tested Module 4 copy

1. Stop the server with Ctrl+C. Make a backup of the existing ChargePilot folder.
2. Extract ChargePilot-UI-Update.zip to a separate folder. Copy the static and templates folders into your current ChargePilot folder beside Start-Module-4.cmd. Allow Windows to merge the folders and replace the matching UI files. If you edited templates or styles yourself, compare those files before replacing them.
3. Leave instance, .env, models and .venv in place. Start the server with .\Start-Module-4.cmd and refresh with Ctrl+F5.

This update targets the previous ChargePilot-Module-4.zip. It does not add the Module 4 backend to an older GitHub checkout.

## New installation

Extract ChargePilot-Module-4-Updated.zip and run Start-Module-4.cmd inside ChargePilot. A fresh installation has a separate database and needs a new administrator account. See MODULE-4.md for details.

## Navigation

- Analytics opens the service overview. Select the review count to see cases awaiting human attention.
- Tickets opens the searchable list and CSV export.
- Investigation groups classification, diagnostics, knowledge base and actions. Select a ticket once and use the tabs to follow it.
- EV operations links to approvals, queue, charging data and optimization.
- Select your username to sign out or manage users as an administrator.
- On smaller screens, open Menu to see the same links.

Bootstrap 5.3.3 and Chart.js 4.4.4 are bundled under static/vendor with license files. The first Python installation still needs internet access.
