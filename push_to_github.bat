@echo off
setlocal
cd /d "%~dp0"

echo ============================================================
echo   Beyond the Canopy - Safe Push to GitHub
echo ============================================================

git --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Git is not installed or not on PATH.
    pause
    exit /b 1
)

REM Ensure git author identity is configured locally if not set on this PC
git config user.name >nul 2>&1
if errorlevel 1 git config user.name "sanjaypuratchi-tech"
git config user.email >nul 2>&1
if errorlevel 1 git config user.email "sanjaypuratchi-tech@users.noreply.github.com"

echo.
echo [1/4] Checking repository status...
git status --short

echo.
echo [2/4] Staging project files (excluding .env, .venv, data, storage, models_cache)...
git add -A
git reset -- .env >nul 2>&1

git diff --cached --name-only | findstr /i /x ".env" >nul 2>&1
if not errorlevel 1 (
    echo [ERROR] Refusing to commit .env! Remove .env from staging first.
    pause
    exit /b 1
)

echo.
echo [3/4] Committing changes...
git commit -m "Final OOTY HACKS 2026 submission: multimodal AI (BioCLIP + LAION-CLAP + PANNs), Adaption AI, Ghost Population HMM/MILP, security hardening, and Field Monograph UI"
if errorlevel 1 (
    echo [ERROR] Commit failed or nothing to commit. See message above.
    pause
    exit /b 1
)

echo.
echo [4/4] Pushing to origin main...
git push origin main
if errorlevel 1 (
    echo.
    echo [WARN] Push failed. Check GitHub login/credentials above.
    pause
    exit /b 1
)

echo.
echo [SUCCESS] Commit created and pushed cleanly to GitHub!
pause
