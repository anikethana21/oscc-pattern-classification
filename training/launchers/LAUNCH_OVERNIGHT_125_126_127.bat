@echo off
title OSCC Overnight Training Suite - Models 125, 126, 127 (OFFLINE)
cd /d D:\Project
set KMP_DUPLICATE_LIB_OK=TRUE
set HF_HUB_OFFLINE=1
set TRANSFORMERS_OFFLINE=1
set MPLBACKEND=Agg
set PYTHONUNBUFFERED=1

echo ============================================================================
echo   OSCC MODELS 125, 126, 127 - OFFLINE OVERNIGHT RUNNER (40X + 20X + DOCX)
echo   Log file: D:\Project\overnight_125_126_127.log
echo ============================================================================
D:\Project\venv\Scripts\python.exe -u D:\Project\pipelines\run_overnight_125_126_127.py --skip_done
echo.
echo ============================================================================
echo   OVERNIGHT SUITE FINISHED! Check Desktop for Comparative Report DOCX.
echo ============================================================================
pause
