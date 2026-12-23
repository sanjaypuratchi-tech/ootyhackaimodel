# Launch Beyond the Canopy — V2 (Windows PowerShell)
$ErrorActionPreference = "Stop"
if (Test-Path ".venv\Scripts\python.exe") {
    .\.venv\Scripts\python.exe run.py
} else {
    python run.py
}
