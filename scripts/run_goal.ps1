param(
    [Parameter(Mandatory = $true)]
    [string]$Goal,
    [string]$BudgetUsd = "",
    [string]$TokenBudget = "",
    [switch]$NoCloudWorkers,
    [string]$LogDir = "",
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"
$projectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $projectRoot
$python = Join-Path $projectRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $python)) {
    throw ".venv was not found. Run start.bat once first to set up the environment."
}
if ([string]::IsNullOrWhiteSpace($Goal)) {
    throw "Goal cannot be empty."
}

$runArgs = @("-m", "ant_nest", "run", $Goal)
if (-not [string]::IsNullOrWhiteSpace($BudgetUsd)) {
    $runArgs += @("--budget-usd", $BudgetUsd)
}
if (-not [string]::IsNullOrWhiteSpace($TokenBudget)) {
    $runArgs += @("--token-budget", $TokenBudget)
}
if ($NoCloudWorkers) {
    $runArgs += "--no-cloud-workers"
}
if ([string]::IsNullOrWhiteSpace($LogDir)) {
    $LogDir = Join-Path $projectRoot "data\logs\tasks"
}

if ($DryRun) {
    Write-Host "Python: $python"
    Write-Host ("Arguments: " + ($runArgs -join " "))
    Write-Host "Log directory: $LogDir"
    exit 0
}

New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
$stamp = Get-Date -Format "yyyyMMdd-HHmmssfff"
$logPath = Join-Path $LogDir ("goal-" + $stamp + ".log")
$errorPath = $logPath + ".stderr"

$previousErrorActionPreference = $ErrorActionPreference
$previousPythonUtf8 = $env:PYTHONUTF8
$ErrorActionPreference = "Continue"
$env:PYTHONUTF8 = "1"
try {
    & $python @runArgs > $logPath 2> $errorPath
    $code = $LASTEXITCODE
    if ($null -eq $code) {
        $code = 1
    }
} finally {
    $ErrorActionPreference = $previousErrorActionPreference
    if ($null -eq $previousPythonUtf8) {
        Remove-Item Env:PYTHONUTF8 -ErrorAction SilentlyContinue
    } else {
        $env:PYTHONUTF8 = $previousPythonUtf8
    }
}

if (Test-Path $errorPath) {
    $errorText = Get-Content -Path $errorPath -Raw -ErrorAction SilentlyContinue
    if (-not [string]::IsNullOrEmpty($errorText)) {
        Add-Content -Path $logPath -Value $errorText
    }
    Remove-Item -Path $errorPath -Force -ErrorAction SilentlyContinue
}
Add-Content -Path $logPath -Value ("[exit code] " + $code)
Write-Host ("ANT NEST task finished with exit code " + $code + ". Log: " + $logPath)
exit $code
