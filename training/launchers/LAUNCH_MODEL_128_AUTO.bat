@echo off
title OSCC Model 128 Dual-Scale Auto-Runner (Offline)
cd /d D:\Project
set KMP_DUPLICATE_LIB_OK=TRUE
set HF_HUB_OFFLINE=1
set TRANSFORMERS_OFFLINE=1
set MPLBACKEND=Agg
set PYTHONUNBUFFERED=1

D:\Project\venv\Scripts\python.exe -u D:\Project\pipelines\run_after_127_train_128_and_report.py
pause
