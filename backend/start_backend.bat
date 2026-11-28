@echo off
cd /d "%~dp0"
set PYTHONDONTWRITEBYTECODE=1
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" -B -m uvicorn app:app --host 127.0.0.1 --port 8000 --no-proxy-headers
) else (
  python -B -m uvicorn app:app --host 127.0.0.1 --port 8000 --no-proxy-headers
)
