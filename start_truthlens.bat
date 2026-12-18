@echo off
cd /d "%~dp0"
start "TruthLens Backend" /D "%~dp0backend" "%~dp0backend\.venv\Scripts\python.exe" -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
timeout /t 3 /nobreak >nul
start "TruthLens Frontend" /D "%~dp0frontend" cmd /k npm run dev
