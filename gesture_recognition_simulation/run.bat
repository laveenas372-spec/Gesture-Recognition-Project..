
@echo off
title Hand Gesture Recognition
cd /d "%~dp0"

echo =====================================
echo   HAND GESTURE RECOGNITION SYSTEM
echo =====================================
echo.

if not exist ".venv\Scripts\python.exe" (
    echo Setting up Python environment...
    python -m venv .venv
)

echo Installing required libraries...
".venv\Scripts\python.exe" -m pip install -r requirements.txt

echo.
echo Starting Hand Gesture Recognition...
".venv\Scripts\python.exe" main.py

echo.
echo Application closed.
pause
