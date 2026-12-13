@echo off
REM Gercek ajanlari uc veri boyutunda kontrol eden teknik dogrulama dosyasi.
REM Bu komutta plan onayli baslar ve aykiri kayitlar korunur.
setlocal
set "PYTHONUTF8=1"
cd /d "%~dp0"
echo Bu komut 3 farkli veri boyutunda gercek yerel ajanlari calistirir.
echo Planlar onayli olarak baslar; aykiri kayitlar korunur. Ham veri degismez.
python scripts\verify_live.py --all-sizes --approve-plan --outliers keep
pause
endlocal
