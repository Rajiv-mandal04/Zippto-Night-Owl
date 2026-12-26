@echo off
cd /d "%~dp0.."
if exist "venv\Scripts\python.exe" (
  "venv\Scripts\python.exe" "dashboard\night_owl.py"
) else (
  python "dashboard\night_owl.py"
)
pause
