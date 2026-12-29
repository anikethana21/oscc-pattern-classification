@echo off
setlocal
cd /d D:\Project

set KMP_DUPLICATE_LIB_OK=TRUE
set HF_HUB_OFFLINE=1
set TRANSFORMERS_OFFLINE=1
set MPLBACKEND=Agg
set PYTHONUNBUFFERED=1
set PORT=8510

for /f "tokens=5" %%a in ('netstat -ano ^| findstr ":8510 " ^| findstr "LISTENING"') do taskkill /PID %%a /F >nul 2>&1

echo ============================================================================
echo   Launching OSCC Animated Glass Web UI (Model 127.2 · Full Hybrid UI)
echo   Browser URL: http://127.0.0.1:8510
echo ============================================================================

start "" http://127.0.0.1:8510
"D:\Project\venv\Scripts\python.exe" "D:\Project\glass_oscc_web\server.py"
pause
