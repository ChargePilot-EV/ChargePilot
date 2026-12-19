@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Run Start-Module-4.cmd once to install the project first.
  pause
  exit /b 1
)
echo Keep this window open to monitor local readiness. Stop with Ctrl+C.
".venv\Scripts\python.exe" -u monitor_support.py
if errorlevel 1 pause
