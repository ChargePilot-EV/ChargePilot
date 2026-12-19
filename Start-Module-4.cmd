@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  py -3.12 -m venv .venv || python -m venv .venv || goto fail
)
set "PY=.venv\Scripts\python.exe"
"%PY%" -m pip install -r requirements.txt || goto fail
if /I "%~1"=="--independent-monitor" (
  "%PY%" run_support.py --independent-monitor
) else (
  "%PY%" run_support.py
)
if errorlevel 1 goto fail
exit /b 0
:fail
echo Startup failed. See MODULE-4.md for setup steps. Python 3.12 is recommended.
pause
exit /b 1
