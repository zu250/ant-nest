param(
    [string]$OutputDir = ""
)

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"
$projectRoot = Split-Path -Parent $PSScriptRoot
if ([string]::IsNullOrWhiteSpace($OutputDir)) {
    $OutputDir = Join-Path $projectRoot "dist"
} else {
    $OutputDir = [System.IO.Path]::GetFullPath($OutputDir)
}

$pyprojectPath = Join-Path $projectRoot "pyproject.toml"
if (-not (Test-Path $pyprojectPath -PathType Leaf)) {
    throw "pyproject.toml was not found: $pyprojectPath"
}
$versionMatch = Select-String -Path $pyprojectPath -Pattern '^version\s*=\s*"([^"]+)"' |
    Select-Object -First 1
if ($null -eq $versionMatch) {
    throw "Could not read the project version from pyproject.toml"
}
$version = $versionMatch.Matches[0].Groups[1].Value
if ($version -notmatch '^\d+\.\d+\.\d+([-.][A-Za-z0-9.]+)?$') {
    throw "Invalid project version in pyproject.toml: $version"
}

$packageName = "ant-nest-$version"
$staging = Join-Path $OutputDir $packageName
$zipPath = Join-Path $OutputDir ($packageName + ".zip")

New-Item -ItemType Directory -Force -Path $OutputDir | Out-Null
if (Test-Path $staging) {
    Remove-Item -Path $staging -Recurse -Force
}
if (Test-Path $zipPath) {
    Remove-Item -Path $zipPath -Force
}
New-Item -ItemType Directory -Path $staging | Out-Null

$topFiles = @("README.md", "LICENSE", "pyproject.toml", ".env.example", "start.bat", "package.json")
foreach ($file in $topFiles) {
    $source = Join-Path $projectRoot $file
    if (-not (Test-Path $source -PathType Leaf)) {
        throw "Required file is missing: $file"
    }
    Copy-Item -Path $source -Destination (Join-Path $staging $file) -Force
}

$skipDirectoryNames = @(
    "__pycache__", ".pytest_cache", ".git", ".mypy_cache", ".ruff_cache",
    ".venv", "data", "dist"
)
$dirs = @("config", "plugins", "scripts", "src", "tests", "dsh-plugin")
foreach ($dir in $dirs) {
    $sourceDir = Join-Path $projectRoot $dir
    if (-not (Test-Path $sourceDir -PathType Container)) {
        throw "Required directory is missing: $dir"
    }
    Get-ChildItem -Path $sourceDir -Recurse -Force -File | ForEach-Object {
        $relative = $_.FullName.Substring($projectRoot.Length).TrimStart('\')
        $parts = $relative -split '\\'
        $skip = $false
        foreach ($part in $parts) {
            if ($skipDirectoryNames -contains $part) {
                $skip = $true
            }
            if ($part -like "*.egg-info") {
                $skip = $true
            }
        }
        if ($_.Extension -eq ".pyc") {
            $skip = $true
        }
        if ($_.Name -eq ".env" -or ($_.Name -like ".env.*" -and $_.Name -ne ".env.example")) {
            $skip = $true
        }
        if (-not $skip) {
            $destination = Join-Path $staging $relative
            $parent = Split-Path -Parent $destination
            if (-not (Test-Path $parent)) {
                New-Item -ItemType Directory -Force -Path $parent | Out-Null
            }
            Copy-Item -Path $_.FullName -Destination $destination -Force
        }
    }
}

if (Test-Path (Join-Path $staging ".env")) {
    throw "Refusing to package: .env was copied into the staging directory."
}

Compress-Archive -Path $staging -DestinationPath $zipPath -CompressionLevel Optimal
Remove-Item -Path $staging -Recurse -Force

$size = (Get-Item $zipPath).Length
Write-Host "Release package created: $zipPath"
Write-Host "Version: $version"
Write-Host "Size: $size bytes"
Write-Host "Contents: README.md, LICENSE, pyproject.toml, .env.example, start.bat, package.json, config/, plugins/, scripts/, src/, tests/, dsh-plugin/"
Write-Host "Excluded: .env, .venv/, data/, dist/, caches, __pycache__, pytest temp directories"
