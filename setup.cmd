@echo off
setlocal
pushd "%~dp0" || exit /b 1
set "PYTHONUTF8=1"
set "UV_LINK_MODE=copy"
where uv >nul 2>&1 || (echo Install uv first. See README.md. & goto fail)
if not exist ".venv\Scripts\python.exe" (
    uv venv --python 3.12 .venv || goto fail
)
set "PY=.venv\Scripts\python.exe"
uv pip install --python "%PY%" --no-deps --index-url https://download.pytorch.org/whl/cu128 torch==2.11.0+cu128 torchvision==0.26.0+cu128 || goto fail
uv pip install --python "%PY%" -r requirements.txt || goto fail
uv pip check --python "%PY%" || goto fail
"%PY%" -u prepare.py %* || goto fail
popd
exit /b 0
:fail
echo Setup failed. See messages above.
popd
exit /b 1
