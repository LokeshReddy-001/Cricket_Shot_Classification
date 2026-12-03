@echo off
setlocal
title CreaseX backend
cd /d "%~dp0backend" || exit /b 1
if not exist ".venv\Scripts\python.exe" (
    echo CreaseX needs its Python environment. See Fresh installation in README.md.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -m uvicorn app.main:app --host 127.0.0.1 --port 8001
if errorlevel 1 (
    echo CreaseX could not start. See the error above.
    pause
    exit /b 1
)
