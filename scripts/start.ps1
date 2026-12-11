$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$Backend = Join-Path $Root "backend"
$PythonExe = Join-Path $Backend ".venv\Scripts\python.exe"

if (-not (Test-Path $PythonExe)) {
    Write-Error "Virtual environment not found at $PythonExe. Run setup first."
}

Write-Host "Starting JARVIS AI on http://127.0.0.1:8000 ..." -ForegroundColor Cyan
Set-Location $Backend
& $PythonExe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
