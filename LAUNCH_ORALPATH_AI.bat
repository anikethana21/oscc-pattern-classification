@echo off
cd /d D:\Project
set KMP_DUPLICATE_LIB_OK=TRUE
set HF_HUB_OFFLINE=1
set TRANSFORMERS_OFFLINE=1
set ORALPATH_API_URL=http://127.0.0.1:8787

echo ============================================================================
echo Starting OralPath AI Backend API (127.0.0.1:8787) + Streamlit Frontend (8501)
echo ============================================================================
start "OralPath AI Backend" /min "D:\Project\venv\Scripts\python.exe" "D:\Project\backend\api.py"
timeout /t 4 /nobreak >nul
"D:\Project\venv\Scripts\python.exe" -m streamlit run "D:\Project\frontend\app.py" --server.port 8501
