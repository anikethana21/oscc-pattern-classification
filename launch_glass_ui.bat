@echo off
title OSCC MAPS-Flagship Glass UI Server
cd /d D:\Project
set KMP_DUPLICATE_LIB_OK=TRUE
set HF_HUB_OFFLINE=1
set TRANSFORMERS_OFFLINE=1
set PORT=8510

echo Launching OSCC MAPS-Flagship Glass UI on http://127.0.0.1:%PORT% ...
start "" http://127.0.0.1:%PORT%
"D:\Project\venv\Scripts\python.exe" "D:\Project\apps\glass_oscc_web\server.py"
pause
