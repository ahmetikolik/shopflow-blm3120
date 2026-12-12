@echo off
setlocal
set "PYTHONUTF8=1"
cd /d "%~dp0"
python -m streamlit run app.py --server.address 127.0.0.1
pause
endlocal
