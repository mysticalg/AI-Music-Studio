param(
    [string]$RepoRoot = "",
    [string]$JuceDir = "",
    [string]$BuildDir = "",
    [string]$OutputDir = ""
)

$ErrorActionPreference = "Stop"

if (-not $RepoRoot) {
    $RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
} else {
    $RepoRoot = (Resolve-Path $RepoRoot).Path
}

if (-not $JuceDir) {
    $JuceDir = Join-Path $RepoRoot ".cache\\JUCE"
}
if (-not $BuildDir) {
    $BuildDir = Join-Path $RepoRoot "plugins\\AdvancedVSTi\\build-windows"
}
if (-not $OutputDir) {
    $OutputDir = Join-Path $RepoRoot "vsti"
}

& python (Join-Path $PSScriptRoot "build_bundled_vsti.py") --repo-root $RepoRoot --juce-dir $JuceDir --build-dir $BuildDir --output-dir $OutputDir
if ($LASTEXITCODE -ne 0) { throw "Studio plug-in build failed." }
Write-Output $OutputDir
