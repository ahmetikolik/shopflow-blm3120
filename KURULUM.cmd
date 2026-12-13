@echo off
REM Ilk kurulum: gerekli paketler, UCI veri dosyasi ve Ollama modeli hazirlanir.
setlocal
set "PYTHONUTF8=1"
cd /d "%~dp0"
python scripts\setup.py
pause
endlocal
