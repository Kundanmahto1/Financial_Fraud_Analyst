param(
    [string]$Python = "",
    [int]$Port = 8000,
    [string]$Bind = "0.0.0.0"
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$venvPy = Join-Path $root ".venv\Scripts\python.exe"

if (-not $Python) {
    if (Test-Path $venvPy) {
        $Python = $venvPy
    } else {
        $Python = "python"
    }
}

$env:PROJECT_ROOT = $root
Set-Location (Join-Path $root "backend")

Write-Host "PROJECT_ROOT=$root" -ForegroundColor DarkGray
Write-Host "Python=$Python" -ForegroundColor DarkGray
Write-Host "cwd=$(Get-Location)" -ForegroundColor DarkGray

& $Python -m uvicorn app.main:app --reload --host $Bind --port $Port
