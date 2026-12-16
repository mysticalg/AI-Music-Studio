param(
    [string]$Configuration = "Release",
    [switch]$WithCli
)

$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
$SourceDir = Join-Path $RepoRoot "native\app"
$BuildDir = Join-Path $RepoRoot "build\native-app"
$JuceDir = Join-Path $RepoRoot ".cache\JUCE"

if (-not (Test-Path $JuceDir)) {
    throw "JUCE not found at $JuceDir"
}

$cliFlag = if ($WithCli) { "ON" } else { "OFF" }
cmake -S $SourceDir -B $BuildDir -DJUCE_DIR="$JuceDir" "-DMUTAGEN_BUILD_CLI=$cliFlag"
if ($LASTEXITCODE -ne 0) {
    throw "CMake configure failed with exit code $LASTEXITCODE"
}

$targets = @("AIMusicStudioNative")
if ($WithCli) { $targets += "MutagenCLI" }
cmake --build $BuildDir --config $Configuration --target @targets
if ($LASTEXITCODE -ne 0) {
    throw "CMake build failed with exit code $LASTEXITCODE"
}

Write-Host ""
Write-Host "Built native app in $BuildDir" -ForegroundColor Green
