param(
    [string]$Python = "",
    [int]$Port = 8000,
    [string]$Bind = "0.0.0.0"
)
& "$PSScriptRoot\scripts\run_backend.ps1" -Python $Python -Port $Port -Bind $Bind
