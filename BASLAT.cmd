@echo off
REM Uygulamanin normal giris dosyasi. Once kendi klasorune gecer.
REM Streamlit app.py dosyasini yerel web arayuzu olarak calistirir.
setlocal
set "PYTHONUTF8=1"
cd /d "%~dp0"
python -m streamlit run app.py --server.address 127.0.0.1
pause
endlocal
