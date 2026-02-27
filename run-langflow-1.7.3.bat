@echo off
chcp 65001 >nul

where uv >nul 2>&1 || (
    echo Installing uv...
    powershell -NoProfile -ExecutionPolicy Bypass -Command "irm https://astral.sh/uv/install.ps1 | iex"
    echo.
    echo Close this window and double-click again!
    pause & exit
)

if not exist .venv (uv venv --python 3.13.4)

uv pip show langflow >nul 2>&1 || (
    echo Installing Langflow and dependencies...
    uv pip install langflow==1.7.3 apscheduler fastapi-sso python-multipart
)

echo.
echo Starting Langflow 1.7.3 → http://localhost:7860
set DO_NOT_TRACK=true
uv run langflow run
pause