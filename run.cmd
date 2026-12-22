@echo off
setlocal
chcp 65001 >nul
set "PYTHONUTF8=1"
"%~dp0.venv\Scripts\python.exe" -u "%~dp0transcribe.py" %*
set "rc=%errorlevel%"
if "%~1"=="" pause
if not "%rc%"=="0" if not "%~1"=="" pause
exit /b %rc%
