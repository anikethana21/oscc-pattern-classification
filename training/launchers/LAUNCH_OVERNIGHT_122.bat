@echo off
title OSCC Model 122 (3-Split Locked Test) - Offline Overnight Runner
cd /d D:\Project

set KMP_DUPLICATE_LIB_OK=TRUE
set HF_HUB_OFFLINE=1
set TRANSFORMERS_OFFLINE=1
set MPLBACKEND=Agg
set PYTHONUNBUFFERED=1

echo ============================================================================
echo   MODEL 122 (MAPS-FLAGSHIP 80/10/10 TRAIN-VAL-TEST) OVERNIGHT RUNNER
echo   Mode: 100%% OFFLINE (No Internet Required) | Hardware: NVIDIA RTX 4070
echo   Log : D:\Project\overnight_122.log
echo   Doc : Desktop\OSCC_Model_122_MAPS_Flagship_Test_Validated_Report.docx
echo ============================================================================
echo.

"D:\Project\venv\Scripts\python.exe" -u "D:\Project\pipelines\run_overnight_122.py" --epochs 12 --batch_size 8 --num_workers 4

echo.
echo ============================================================================
echo   OVERNIGHT EXECUTION COMPLETE! Check D:\Project\overnight_122_summary.json
echo ============================================================================
pause
