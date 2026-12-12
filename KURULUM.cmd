@echo off
setlocal
set "PYTHONUTF8=1"
cd /d "%~dp0"
python scripts\setup.py
pause
endlocal
