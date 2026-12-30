# AI Legacy FX and AI Legacy Instrument

This small x64 VST3 effect runs a normally installed x86 VST2 effect in its own hidden helper process. It exchanges stereo floating-point audio through local shared memory and request/response events. The original installed effect supplies the DSP and loads the original FXB state through its normal host API. No substitute compressor model is involved.

The companion **AI Legacy Instrument** uses the same helper with the version 2 instrument protocol. It carries sample-offset MIDI events, up to 256 original automation parameters and gains for up to 16 stereo output pairs. An unconfigured effect passes dry audio; an unconfigured instrument is silent. Each configured instance still needs the user's installed original 32-bit DLL and sound library. This code does not redistribute or bypass third-party software, licensing or host restrictions.

These proxies are Windows x64 products. macOS/Linux retain the existing 40-plugin Studio set; the Windows set contains 42 plugins. The x86 helper uses its static MSVC runtime so it does not try to load the app's x64 VC runtime DLLs.

The proxy accepts current block lengths up to 4096 frames, splitting larger host blocks. It adds no FIFO padding. It reports the original effect's latency to the VST3 host. For the recovered PSP VintageWarmer2 state, this is 2175 samples at 48 kHz. The containing host must compensate that reported latency when aligning audio.

Each proxy instance owns its helper and saved state. Original FXB bytes are embedded in the VST3 state and materialized in the user's private Legacy FX States cache for the helper to load. The installed DLL and helper executable remain runtime dependencies. The editor displays running/bypassed status, selected paths and restart controls.

Audio processing waits at most 25 milliseconds per request in realtime mode and 15 seconds offline. A helper failure or invalid output switches that instance to dry bypass and reports the failure in its editor/state. Reinitialization is explicit. A full helper process restart on reset avoids original processors retaining DSP buffers across suspend/resume. This restart can briefly block preparation or a transport reset; it does not touch Cubase or other application processes.

## Build

Install Visual Studio 2022 C++ build tools with both x64 and x86 tools, CMake 3.22+, Python 3.12+ and the project's JUCE 8.0.15 checkout. From the repository root, the normal bundle builder builds both architectures and stages the two proxies automatically on Windows:

```
python scripts/build_bundled_vsti.py --juce-dir C:/src/JUCE --output-dir build/release-plugins
```

Use `--windows-generator "Visual Studio 17 2022"` to override a different generator selected in the environment. The helper and proxy build directories must stay separate because one targets Win32 and the other x64. To build only the bridge components:

```
cmake -S plugins/LegacyBridge/host -B build/legacy-helper-x86 -G "Visual Studio 17 2022" -A Win32
cmake --build build/legacy-helper-x86 --config Release --target legacy_bridge_x86
cmake -S plugins/LegacyBridge -B build/legacy-proxies-x64 -G "Visual Studio 17 2022" -A x64 -DJUCE_DIR=C:/src/JUCE -DMUTAGEN_LEGACY_HELPER=C:/src/Mutagen/build/legacy-helper-x86/Release/legacy_bridge_x86.exe
cmake --build build/legacy-proxies-x64 --config Release --target LegacyBridgeBundles LegacyFXStateWriter --parallel 3
```

Replace the absolute example paths with the actual checkouts. Each VST3 post-build step copies `legacy_bridge_x86.exe`, `COPYING` and this README into `Contents/Resources`. The aggregate `LegacyBridgeBundles` target also refreshes these resources when the x64 modules do not need relinking. Keep the helper and proxy protocol headers from the same source revision. The release validator rejects missing helper/notices, unexpected third-party binaries, external patches and samples, and redirected staging trees.

The helper source and its ABI compatibility header are under `host/`. The LMMS/VeSTige ABI header retains its GPL-2.0-or-later notice and the corresponding `COPYING` file; both are retained in this source tree, and COPYING is staged with each helper.

Create a full JUCE VST3 state snapshot for a Mutagen FX slot:

```
LegacyFXStateWriter --bundle "AI Legacy FX.vst3" --plugin "PSP VintageWarmer2.dll" --bank "original.fxb" --helper "legacy_bridge_x86.exe" --out "new.state"
```

The writer opens the plugin, applies the per-instance state, verifies a ready helper, and writes `getStateInformation()` output. The processor's inner XML tag is `LegacyFXState`; attributes are `plugin_path`, `bank_path`, `helper_path`, and `bank_b64`. Captured diagnostics include `ready`, `status`, and `latency_samples`.

## Verification

Run the platform staging fixtures without any original plugin or sound library:

```
python scripts/test_legacy_bridge_packaging.py
```

These check the 40-plugin native and 42-plugin Windows rosters, required helper files, and rejection of private assets or unexpected binaries. Running `legacy_bridge_x86.exe` without arguments prints its usage and exits with code 2, providing a simple Win32 loader smoke check. For a complete Windows installation, also run `mutagen-cli --json doctor` and `Mutagen.exe --verify-content`. Those checks validate unconfigured bridge metadata/state and dry/silent behavior; configured original DSP requires a separately supplied, normally installed original plugin.

The standalone writer also accepts `--input input.wav --compare direct-reference.wav --block N --mode offline|realtime` to process a controlled reference and verify a clean reset. Both audio files must have the same frame count and 48 kHz sample rate.

The recovered PSP master state passed 240,000-frame stereo comparisons at block sizes 512 offline, 257 offline, and 128 realtime. Each compared to the original DLL's direct offline output with RMS error 3.97e-9 and maximum sample difference 1.01e-6. Resetting the proxy and repeating the input produced bit-identical PCM. These are DSP/process-path checks; they do not verify a hardware device's live latency or automatic host delay compensation.
