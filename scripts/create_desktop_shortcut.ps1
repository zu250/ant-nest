param(
    [string]$Name = "ANT NEST",
    [string]$Destination = ""
)

$ErrorActionPreference = "Stop"
$projectRoot = Split-Path -Parent $PSScriptRoot
$startBat = Join-Path $projectRoot "start.bat"
if (-not (Test-Path $startBat)) {
    throw "start.bat was not found: $startBat"
}

$shortcutName = $Name.Trim()
if ([string]::IsNullOrWhiteSpace($shortcutName)) {
    throw "Shortcut name cannot be empty."
}
if ($shortcutName.IndexOfAny([System.IO.Path]::GetInvalidFileNameChars()) -ge 0) {
    throw "Shortcut name contains invalid file name characters."
}

if ([string]::IsNullOrWhiteSpace($Destination)) {
    $Destination = [Environment]::GetFolderPath("Desktop")
}
if ([string]::IsNullOrWhiteSpace($Destination)) {
    throw "Cannot determine the Desktop directory. Pass -Destination explicitly."
}
$Destination = [System.IO.Path]::GetFullPath($Destination)
New-Item -ItemType Directory -Force -Path $Destination | Out-Null

$shortcutPath = Join-Path $Destination ($shortcutName + ".lnk")
$shell = New-Object -ComObject WScript.Shell
$shortcut = $shell.CreateShortcut($shortcutPath)
$shortcut.TargetPath = $startBat
$shortcut.WorkingDirectory = $projectRoot
$shortcut.Description = "ANT NEST - async AI orchestration engine"
$shortcut.IconLocation = "$env:SystemRoot\System32\shell32.dll,220"
$shortcut.Save()
Write-Host "Desktop shortcut created: $shortcutPath"
