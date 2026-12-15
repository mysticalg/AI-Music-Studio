param(
    [string]$RepoRoot = "",
    [string]$ReleaseVersion = "dev",
    [string]$SourceDir = "",
    [string]$OutputDir = ""
)

$ErrorActionPreference = "Stop"

if (-not $RepoRoot) {
    $RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
} else {
    $RepoRoot = (Resolve-Path $RepoRoot).Path
}

if (-not $SourceDir) {
    $SourceDir = Join-Path $RepoRoot "dist\\Mutagen"
}
$SourceDir = (Resolve-Path $SourceDir).Path

if (-not $OutputDir) {
    $OutputDir = Join-Path $RepoRoot "dist"
}
$OutputDir = (Resolve-Path $OutputDir).Path

$sanitizedReleaseVersion = [regex]::Replace($ReleaseVersion, '[^A-Za-z0-9._-]', '-')
if (-not $sanitizedReleaseVersion) {
    $sanitizedReleaseVersion = "dev"
}

$candidateIsccPaths = @(
    "C:\\Program Files (x86)\\Inno Setup 6\\ISCC.exe",
    "C:\\Program Files\\Inno Setup 6\\ISCC.exe",
    (Join-Path $env:LOCALAPPDATA "Programs\\Inno Setup 6\\ISCC.exe")
) | Where-Object { $_ }

$isccPath = $candidateIsccPaths | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $isccPath) {
    throw "Inno Setup compiler not found in standard install locations."
}

& (Join-Path $PSScriptRoot "check_windows_version.ps1") -Executable (Join-Path $SourceDir "Mutagen.exe") -ReleaseVersion $ReleaseVersion
$scriptPath = Join-Path $PSScriptRoot "Mutagen-Demos.iss"
if (-not (Test-Path $scriptPath)) {
    throw "Installer script not found: $scriptPath"
}

& $isccPath `
    "/DMyAppVersion=$sanitizedReleaseVersion" `
    "/DSourceRoot=$SourceDir" `
    "/DOutputRoot=$OutputDir" `
    $scriptPath

if ($LASTEXITCODE -ne 0) {
    throw "Inno Setup build failed."
}

$installerPath = Join-Path $OutputDir ("Mutagen-{0}-setup.exe" -f $sanitizedReleaseVersion)
if (-not (Test-Path $installerPath)) {
    throw "Expected installer not found: $installerPath"
}

Write-Output $installerPath
