@echo off
setlocal
chcp 65001 >nul
set "PYTHONUTF8=1"
"%~dp0.venv\Scripts\python.exe" -u "%~dp0warm.py" --mic %*
set "rc=%errorlevel%"
pause
exit /b %rc%
