param(
    [string]$Goal = ""
)

$ErrorActionPreference = "Stop"
$projectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $projectRoot
$python = Join-Path $projectRoot ".venv\Scripts\python.exe"

if (-not (Test-Path $python)) {
    Write-Host "[ANT NEST] Creating .venv with Python 3.11..."
    $launcher = Get-Command py -ErrorAction SilentlyContinue
    if ($null -ne $launcher) {
        & py -3.11 -m venv .venv
    } else {
        & python -m venv .venv
    }
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path $python)) {
        throw "Failed to create .venv. Please install Python 3.11 and retry."
    }
    Write-Host "[ANT NEST] Installing dependencies..."
    & $python -m pip install -e ".[dev]"
    if ($LASTEXITCODE -ne 0) {
        throw "Dependency installation failed. Check your network/pip and retry."
    }
} else {
    & $python -c "import ant_nest" 2>$null
    if ($LASTEXITCODE -ne 0) {
        Write-Host "[ANT NEST] Installing package dependencies..."
        & $python -m pip install -e ".[dev]"
        if ($LASTEXITCODE -ne 0) {
            throw "Dependency installation failed. Check your network/pip and retry."
        }
    }
}

if (-not (Test-Path ".env")) {
    Copy-Item ".env.example" ".env"
    Write-Host "[ANT NEST] Created .env. Fill in DEEPSEEK_API_KEY in Notepad, save and close it."
    Start-Process notepad.exe -ArgumentList (Join-Path $projectRoot ".env") -Wait
}

& $python -m ant_nest doctor
if ($LASTEXITCODE -ne 0) {
    throw "doctor reported FAIL items. Fix them and retry."
}

$hasKey = (-not [string]::IsNullOrWhiteSpace($env:DEEPSEEK_API_KEY))
if (-not $hasKey -and (Test-Path ".env")) {
    $hasKey = (Select-String -Path ".env" -Pattern "^DEEPSEEK_API_KEY=.+" -Quiet)
}
if (-not $hasKey) {
    Write-Host "[ANT NEST] WARNING: DEEPSEEK_API_KEY is not configured yet. run will fail until you set it."
}

if ([string]::IsNullOrWhiteSpace($Goal)) {
    $Goal = Read-Host "Enter your goal (empty to exit)"
}
if ([string]::IsNullOrWhiteSpace($Goal)) {
    Write-Host "[ANT NEST] No goal entered. Exiting."
    exit 0
}

& $python -m ant_nest run $Goal
$code = $LASTEXITCODE
if ($code -eq 0) {
    Write-Host "[ANT NEST] Goal completed."
} elseif ($code -eq 2) {
    Write-Host "[ANT NEST] Goal paused (budget). Resume with:"
    Write-Host "  .\.venv\Scripts\python.exe -m ant_nest resume <goal_id> --add-budget-usd 1.00"
} else {
    Write-Host "[ANT NEST] Goal failed or did not start (exit code $code). See output above."
}
exit $code
