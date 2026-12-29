@echo off
setlocal
cd /d D:\Project

if exist D:\Project\PAUSE_127_2.txt del /f /q D:\Project\PAUSE_127_2.txt
if exist D:\Project\PAUSE_127_2 del /f /q D:\Project\PAUSE_127_2

set KMP_DUPLICATE_LIB_OK=TRUE
set HF_HUB_OFFLINE=1
set TRANSFORMERS_OFFLINE=1
set MPLBACKEND=Agg
set PYTHONUNBUFFERED=1

echo ============================================================================
echo   LAUNCHING / RESUMING OFFLINE MODEL 127.2 TRAINING (40X + 20X)
echo   Epochs=10 | Patience=3 | MinEpochs=6 | Offline + AutoResume Enabled
echo   To pause cleanly at end of current epoch, run: D:\Project\PAUSE_127_2.bat
echo ============================================================================

D:\Project\venv\Scripts\python.exe D:\Project\training\run_overnight_127_2.py --skip_done --auto_resume
set RC=%ERRORLEVEL%

if %RC%==42 (
    echo.
    echo [PAUSED] Model 127.2 paused cleanly with checkpoint saved. Run this script again to resume.
) else (
    echo.
    echo [DONE] Runner exited with code %RC%. See D:\Project\overnight_127_2.log
)
pause
