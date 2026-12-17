# Runs the whole project in order: train -> register -> export -> report -> docker build -> docker run.
# Usage (PowerShell, from the project folder):  .\scripts\run_pipeline.ps1
# Add -SkipDocker to stop after the report. Docker Desktop must be open for the Docker steps.
param([switch]$SkipDocker)

$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)

function Step($name, [scriptblock]$cmd) {
    Write-Host "`n=== $name ===" -ForegroundColor Cyan
    & $cmd
    if ($LASTEXITCODE -ne 0) { throw "Step failed: $name" }
}

if (-not (Test-Path "data/Telco-Customer-Churn.csv")) {
    throw "Missing data/Telco-Customer-Churn.csv. See data/README.md."
}

Step "Install dependencies" { uv sync --locked }
Step "Run tests"            { uv run pytest -q }
Step "Train 3 models"       { uv run train }
Step "Register champion"    { uv run register }
Step "Export champion"      { uv run export }
Step "Write report"         { uv run report }

if (-not $SkipDocker) {
    Step "Build image"      { docker build -t churn-api . }
    try { docker rm -f churn | Out-Null } catch { }
    Step "Run container"    { docker run -d --name churn -p 8000:8000 churn-api }
    Write-Host "`nAPI: http://localhost:8000  (docs: /docs, demo page: /)" -ForegroundColor Green
}
