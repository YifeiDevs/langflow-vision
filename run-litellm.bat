@echo off

echo Required env: pip install "litellm[proxy]"
echo API URL: http://localhost:4000/v1/chat/completions
echo Use any API Key and Model Name

REM Activate venv
call "%~dp0\.venv\Scripts\activate.bat"
if errorlevel 1 (
  echo Failed to activate .venv
  pause
  exit /b 1
)

echo Starting LiteLLMProxy...
litellm --config config.yaml

pause

REM  --detailed_debug for detailed logs