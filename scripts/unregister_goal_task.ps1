param(
    [string]$TaskName = "ANT NEST Goal",
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"
if ([string]::IsNullOrWhiteSpace($TaskName)) {
    throw "TaskName cannot be empty."
}

if ($DryRun) {
    Write-Host "Would remove scheduled task: $TaskName"
    exit 0
}

$existing = Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
if ($null -eq $existing) {
    Write-Host "Scheduled task not found: $TaskName"
    exit 0
}
try {
    Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false
} catch {
    throw "Failed to remove the scheduled task. Detail: $($_.Exception.Message)"
}
Write-Host "Scheduled task removed: $TaskName"
