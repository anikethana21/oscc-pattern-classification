@echo off
cd /d D:\Project
set KMP_DUPLICATE_LIB_OK=TRUE
set HF_HUB_OFFLINE=1
set TRANSFORMERS_OFFLINE=1
set MPLBACKEND=Agg
set PYTHONUNBUFFERED=1
echo ============================================================================
echo OSCC MODEL 127.1 OFFLINE OVERNIGHT PIPELINE (Model 127 with patience=2)
echo Logs: D:\Project\overnight_127_1.log
echo ============================================================================
"D:\Project\venv\Scripts\python.exe" "D:\Project\pipelines\run_overnight_127_1.py" --skip_done
pause
