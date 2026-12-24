@echo off
setlocal
cd /d "%~dp0"

if not exist ".env" (
    copy ".env.example" ".env" >nul
)

where uv >nul 2>&1
if %errorlevel%==0 (
    uv sync --locked
    if errorlevel 1 goto :error
    uv run python setup_check.py
    if errorlevel 1 (
        start /wait notepad.exe ".env"
        uv run python setup_check.py
        if errorlevel 1 goto :error
    )
    uv run python main.py
    if errorlevel 1 goto :error
    goto :end
)

if not exist ".venv\Scripts\python.exe" (
    where py >nul 2>&1
    if %errorlevel%==0 (
        py -3 -m venv .venv
    ) else (
        python -m venv .venv
    )
    if errorlevel 1 goto :error
)

".venv\Scripts\python.exe" -m pip --version >nul 2>&1
if errorlevel 1 ".venv\Scripts\python.exe" -m ensurepip --upgrade
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto :error
".venv\Scripts\python.exe" setup_check.py
if errorlevel 1 (
    start /wait notepad.exe ".env"
    ".venv\Scripts\python.exe" setup_check.py
    if errorlevel 1 goto :error
)
".venv\Scripts\python.exe" main.py
if errorlevel 1 goto :error
goto :end

:error
echo.
echo Bot stopped because startup failed. Check .env, internet and installed Python dependencies.
pause

:end
endlocal
