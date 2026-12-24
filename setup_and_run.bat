@echo off
setlocal
cd /d "%~dp0"

echo ============================================================
echo   Beyond the Canopy - Setup, Verify and Launch
echo ============================================================

set "PY_CMD="

py -3.11 --version >nul 2>&1
if not errorlevel 1 set "PY_CMD=py -3.11"

if not defined PY_CMD (
    py -3.12 --version >nul 2>&1
    if not errorlevel 1 set "PY_CMD=py -3.12"
)

if not defined PY_CMD (
    py -3.10 --version >nul 2>&1
    if not errorlevel 1 set "PY_CMD=py -3.10"
)

if not defined PY_CMD if exist "%LOCALAPPDATA%\Programs\Python\Python311\python.exe" set "PY_CMD=%LOCALAPPDATA%\Programs\Python\Python311\python.exe"
if not defined PY_CMD if exist "%LOCALAPPDATA%\Programs\Python\Python312\python.exe" set "PY_CMD=%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
if not defined PY_CMD if exist "C:\Python311\python.exe" set "PY_CMD=C:\Python311\python.exe"
if not defined PY_CMD if exist "C:\Python312\python.exe" set "PY_CMD=C:\Python312\python.exe"

if not defined PY_CMD goto :install_python

echo Using Python: %PY_CMD%
%PY_CMD% --version

if not exist ".venv\Scripts\python.exe" goto :create_venv
".venv\Scripts\python.exe" bootstrap_ghost.py --check-version
if not errorlevel 1 goto :venv_ready
echo [INFO] Recreating .venv with Python 3.11/3.12...
rmdir /s /q .venv

:create_venv
echo [1/5] Creating Python virtual environment...
%PY_CMD% -m venv .venv
if errorlevel 1 goto :fail

:venv_ready
set "VENV_PY=.venv\Scripts\python.exe"

echo [2/5] Installing required Python packages...
"%VENV_PY%" -m pip install --upgrade pip
"%VENV_PY%" -m pip install -r requirements.txt
if errorlevel 1 goto :fail

echo [3/5] Bootstrapping Ghost Population dataset...
"%VENV_PY%" bootstrap_ghost.py
if errorlevel 1 echo [WARN] Ghost Population bootstrap skipped or failed; continuing...

echo [4/5] Running automated test suite...
"%VENV_PY%" -m pytest -v
if errorlevel 1 (
    echo [WARN] Some tests failed. Review output above.
    pause
)

echo [5/5] Launching Beyond the Canopy at http://127.0.0.1:8000 ...
"%VENV_PY%" run.py
pause
exit /b 0

:install_python
echo.
echo [INFO] Python 3.11/3.12 is required for PyTorch, FAISS, and Pandas prebuilt wheels.
echo Installing Python 3.11 via winget...
winget --version >nul 2>&1
if errorlevel 1 (
    echo Please install Python 3.11 64-bit from https://www.python.org/downloads/release/python-3119/
    pause
    exit /b 1
)
winget install -e --id Python.Python.3.11 --scope user --accept-package-agreements --accept-source-agreements
echo.
echo Python 3.11 installed. Close this window and double-click setup_and_run.bat again.
pause
exit /b 1

:fail
echo.
echo [ERROR] Setup failed. See the error message above.
pause
exit /b 1
