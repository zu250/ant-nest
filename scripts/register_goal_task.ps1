param(
    [Parameter(Mandatory = $true)]
    [string]$Goal,
    [string]$TaskName = "ANT NEST Goal",
    [string]$At = "09:00",
    [string]$BudgetUsd = "",
    [string]$TokenBudget = "",
    [switch]$NoCloudWorkers,
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"
$projectRoot = Split-Path -Parent $PSScriptRoot
$runner = Join-Path $PSScriptRoot "run_goal.ps1"
if (-not (Test-Path $runner)) {
    throw "Runner script was not found: $runner"
}
if ([string]::IsNullOrWhiteSpace($Goal)) {
    throw "Goal cannot be empty."
}
if ([string]::IsNullOrWhiteSpace($TaskName)) {
    throw "TaskName cannot be empty."
}
if ($At -notmatch '^([01]\d|2[0-3]):[0-5]\d$') {
    throw "At must use HH:mm format, for example 09:00."
}
$timeOfDay = [datetime]::ParseExact(
    $At,
    "HH:mm",
    [System.Globalization.CultureInfo]::InvariantCulture
)
$now = Get-Date
$firstRun = $now.Date.Add($timeOfDay.TimeOfDay)
if ($firstRun -le $now) {
    $firstRun = $firstRun.AddDays(1)
}

$powershell = Join-Path $env:SystemRoot "System32\WindowsPowerShell\v1.0\powershell.exe"
if (-not (Test-Path $powershell)) {
    $command = Get-Command powershell.exe -ErrorAction SilentlyContinue
    if ($null -eq $command) {
        throw "powershell.exe was not found."
    }
    $powershell = $command.Source
}

function Quote-Argument {
    param([string]$Value)
    if ($Value -match '[\s"]') {
        return '"' + ($Value -replace '"', '\"') + '"'
    }
    return $Value
}

$taskArgs = @(
    "-NoProfile",
    "-ExecutionPolicy", "Bypass",
    "-File", (Quote-Argument $runner),
    "-Goal", (Quote-Argument $Goal)
)
if (-not [string]::IsNullOrWhiteSpace($BudgetUsd)) {
    $taskArgs += @("-BudgetUsd", (Quote-Argument $BudgetUsd))
}
if (-not [string]::IsNullOrWhiteSpace($TokenBudget)) {
    $taskArgs += @("-TokenBudget", (Quote-Argument $TokenBudget))
}
if ($NoCloudWorkers) {
    $taskArgs += "-NoCloudWorkers"
}
$argumentString = $taskArgs -join " "

if ($DryRun) {
    Write-Host "Task name: $TaskName"
    Write-Host "Schedule: daily at $At"
    Write-Host "First run: $($firstRun.ToString('yyyy-MM-dd HH:mm'))"
    Write-Host "Executable: $powershell"
    Write-Host "Arguments: $argumentString"
    Write-Host "Working directory: $projectRoot"
    Write-Host "Logs: $(Join-Path $projectRoot 'data\logs\tasks')"
    exit 0
}

try {
    $action = New-ScheduledTaskAction `
        -Execute $powershell `
        -Argument $argumentString `
        -WorkingDirectory $projectRoot
    $trigger = New-ScheduledTaskTrigger -Daily -At $firstRun
    $settings = New-ScheduledTaskSettingsSet `
        -StartWhenAvailable `
        -AllowStartIfOnBatteries `
        -DontStopIfGoingOnBatteries
    $description = "ANT NEST goal: " + $Goal
    if ($description.Length -gt 200) {
        $description = $description.Substring(0, 200)
    }
    Register-ScheduledTask `
        -TaskName $TaskName `
        -Action $action `
        -Trigger $trigger `
        -Settings $settings `
        -Description $description `
        -Force | Out-Null
} catch {
    throw "Failed to register the scheduled task. Run PowerShell with permission to create tasks. Detail: $($_.Exception.Message)"
}
Write-Host "Scheduled task registered: $TaskName (daily at $At)"
Write-Host "First run: $($firstRun.ToString('yyyy-MM-dd HH:mm'))"
Write-Host "Logs: $(Join-Path $projectRoot 'data\logs\tasks')"
