# The native app, Explorer details and package label must identify the same build.
param(
    [Parameter(Mandatory)][string]$Executable,
    [string]$ReleaseVersion = "dev"
)
$ErrorActionPreference = "Stop"
$projectFile = Join-Path $PSScriptRoot "../native/app/CMakeLists.txt"
$source = Get-Content -LiteralPath $projectFile -Raw
if ($source -notmatch 'project\(AIMusicStudioNative VERSION (\d+\.\d+\.\d+)\)') {
    throw "Cannot read Mutagen's project version"
}
$expected = $Matches[1]
$version = (Get-Item -LiteralPath $Executable).VersionInfo
if ($version.FileVersion -ne $expected -or $version.ProductVersion -ne $expected) {
    throw "Expected Mutagen $expected in $Executable. Found $($version.FileVersion) / $($version.ProductVersion). Rebuild the app before packaging."
}
if ($ReleaseVersion -match '^v?(\d+\.\d+\.\d+)(?:$|[-+])' -and $Matches[1] -ne $expected) {
    throw "Release label $ReleaseVersion does not match Mutagen $expected"
}
