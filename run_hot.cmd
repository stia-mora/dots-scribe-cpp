@echo off
setlocal
chcp 65001 >nul
set "PYTHONUTF8=1"
"%~dp0.venv\Scripts\python.exe" -u "%~dp0warm.py" %*
set "rc=%errorlevel%"
if not "%rc%"=="0" pause
exit /b %rc%
