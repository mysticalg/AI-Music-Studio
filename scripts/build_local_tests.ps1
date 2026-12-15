# Compile the two standalone validation tools against the local x64 Release host.
# No audio device is opened by building them.
param([string]$JuceDir = ".cache\JUCE")
$ErrorActionPreference = 'Stop'
Push-Location (Join-Path $PSScriptRoot '..')
try {
    $finder = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
    $vs = & $finder -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    if (!$vs) { throw 'MSVC x64 build tools required' }
    $envBat = Join-Path $vs 'VC\Auxiliary\Build\vcvars64.bat'
    $lib = 'build\app\Release\AIMusicStudioNativeHostLib.lib'
    if (!(Test-Path $lib)) { throw 'Build native/app in build/app (x64 Release) first' }
    $modules = (Resolve-Path "$JuceDir\modules").Path
    # Expose internal host methods only to this single test translation unit.
    $source = Get-Content native/vst3host/Source/Main.cpp -Raw
    Set-Content build/engine_source.inc ($source.Replace('private:', 'public:')) -Encoding utf8
    New-Item -Path build/views -ItemType Directory -Force | Out-Null
    foreach ($test in 'probe', 'engine') {
        $flags = '/std:c++20 /O2 /MD /EHsc /DNDEBUG /DJUCE_GLOBAL_MODULE_SETTINGS_INCLUDED=1 /DJUCE_PLUGINHOST_VST3=1 /DJUCE_WEB_BROWSER=0 /DJUCE_USE_CURL=0 /DJUCE_ASIO=1 /DJUCE_ASIO_USE_EXTERNAL_SDK=0'
        $cpp = 'scripts\local_probe.cpp'
        if ($test -eq 'engine') {
            $cpp = 'scripts\local_engine_test.cpp'
            $flags += ' /Ibuild /Inative/vst3host/Source /DAIMS_VST_HOST_BUILD_LIBRARY=1 /DJUCE_VST3_HOST_CROSS_PLATFORM_UID=1 /DJUCE_USE_MP3AUDIOFORMAT=1'
        }
        $cmd = @(
            "@call `"$envBat`""
            "cl $flags /I`"$modules`" $cpp $lib /Fo:build\$test.obj /Fe:build\$test.exe /link /LTCG kernel32.lib user32.lib gdi32.lib winspool.lib shell32.lib ole32.lib oleaut32.lib uuid.lib comdlg32.lib advapi32.lib"
        )
        Set-Content "build\$test.cmd" $cmd -Encoding ascii
        & ".\build\$test.cmd"
        if ($LASTEXITCODE) { throw "Build failed for $test" }
    }
} finally {
    Pop-Location
}
