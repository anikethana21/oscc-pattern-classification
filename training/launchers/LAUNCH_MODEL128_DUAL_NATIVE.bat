@echo off
title OSCC Model 128 Dual-Native (Offline | Separate 20X & 40X)
cd /d D:\Project
set KMP_DUPLICATE_LIB_OK=TRUE
set HF_HUB_OFFLINE=1
set TRANSFORMERS_OFFLINE=1
set MPLBACKEND=Agg
set PYTHONUNBUFFERED=1

D:\Project\venv\Scripts\python.exe -u D:\Project\pipelines\run_overnight_128_dual_native.py
pause

