@echo off
rem ChatEMT on the LoRA fine-tuned model at http://127.0.0.1:8001 (Start ChatEMT.cmd keeps the baseline on 8000).
setlocal
cd /d "%~dp0"
set "CHATEMT_MODEL_PATH=%~dp0models\Qwen3.5-2B-ChatEMT-LoRA-20261204-185711"
if not exist ".runtime\tmp" mkdir ".runtime\tmp"
set "TEMP=%~dp0.runtime\tmp"
set "TMP=%TEMP%"
set HF_HUB_OFFLINE=1
set TRANSFORMERS_OFFLINE=1
set HF_HUB_DISABLE_TELEMETRY=1
set DO_NOT_TRACK=1
set PYTHONUNBUFFERED=1
if /i not "%~1"=="-NoBrowser" start "" cmd /c "timeout /t 8 /nobreak >nul & start http://127.0.0.1:8001"
echo ChatEMT (fine-tuned): http://127.0.0.1:8001 (Ctrl+C stops the server)
".venv\Scripts\python.exe" -m uvicorn app.main:app --host 127.0.0.1 --port 8001 --workers 1 --no-access-log
if errorlevel 1 pause
