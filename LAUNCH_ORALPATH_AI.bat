@echo off
setlocal
cd /d D:\Project

if not exist D:\Project\_tmp mkdir D:\Project\_tmp
del /f /q D:\Project\_tmp\*.* >nul 2>&1
set TMP=D:\Project\_tmp
set TEMP=D:\Project\_tmp
set TMPDIR=D:\Project\_tmp

set KMP_DUPLICATE_LIB_OK=TRUE
set HF_HUB_OFFLINE=1
set TRANSFORMERS_OFFLINE=1
set MPLBACKEND=Agg
set PYTHONUNBUFFERED=1

REM Stop any stale Streamlit or Backend instances on ports 8501 / 8787
for /f "tokens=5" %%a in ('netstat -ano ^| findstr ":8501 " ^| findstr "LISTENING"') do taskkill /PID %%a /F >nul 2>&1
for /f "tokens=5" %%a in ('netstat -ano ^| findstr ":8787 " ^| findstr "LISTENING"') do taskkill /PID %%a /F >nul 2>&1

echo ============================================================================
echo   Launching OralPath AI (Frosted Glass UI · Model 127.2 Offline Engine)
echo   Browser URL: http://localhost:8501
echo ============================================================================

"D:\Project\venv\Scripts\python.exe" -m streamlit run "D:\Project\frontend\app.py" --server.port 8501 --server.address 127.0.0.1
pause
