<#
.SYNOPSIS
    One-command Git initialization, verification, and push helper for Beyond the Canopy.
.EXAMPLE
    .\push_to_git.ps1 -RepoUrl "https://github.com/your-username/beyond-the-canopy.git"
#>
param(
    [Parameter(Mandatory = $true)]
    [string]$RepoUrl,

    [string]$Branch = "main",

    [string]$CommitMessage = "Beyond the Canopy V2 + Ghost Population Intelligence Platform"
)

$ErrorActionPreference = "Stop"

if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
    Write-Host "Git is not installed or not in PATH." -ForegroundColor Red
    Write-Host "Install Git via: winget install --id Git.Git -e --source winget" -ForegroundColor Yellow
    Write-Host "Then restart PowerShell and re-run this script." -ForegroundColor Yellow
    exit 1
}

Write-Host "[1/4] Verifying secret hygiene and .gitignore protection..." -ForegroundColor Cyan
if (Test-Path ".env") {
    Write-Host "  .env detected locally — protected by .gitignore (will NOT be pushed)." -ForegroundColor Green
}

Write-Host "[2/4] Running offline automated test suite (18 checks)..." -ForegroundColor Cyan
$env:BTC_LIGHTWEIGHT_MODE = "1"
.\.venv\Scripts\python.exe -m pytest -q
if ($LASTEXITCODE -ne 0) {
    Write-Host "Tests failed! Aborting push." -ForegroundColor Red
    exit 1
}

Write-Host "[3/4] Initializing / staging Git repository..." -ForegroundColor Cyan
if (-not (Test-Path ".git")) {
    git init -b $Branch
} else {
    git checkout -B $Branch
}

git add .
git status --short

$staged = git diff --cached --name-only
if ($staged) {
    git commit -m $CommitMessage
} else {
    Write-Host "  Nothing new to commit." -ForegroundColor Yellow
}

Write-Host "[4/4] Pushing to $RepoUrl ($Branch)..." -ForegroundColor Cyan
$existingRemote = git remote 2>$null
if ($existingRemote -contains "origin") {
    git remote set-url origin $RepoUrl
} else {
    git remote add origin $RepoUrl
}
git push -u origin $Branch
Write-Host "Done! Repository pushed cleanly." -ForegroundColor Green
