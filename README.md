# Mutagen AI Music Studio

Make a beat, draw a bass line and open the mixer while the song keeps playing. Mutagen is a native C++ music workstation built with JUCE for Windows, macOS and Linux. It brings MIDI sequencing, VST3 hosting, automation and AI-assisted composition into one desktop app.

[![Mutagen and the four demo records](docs/assets/film/mutagen-sessions.jpg)](https://mysticalg.github.io/AI-Music-Studio/#listen)

[Hear the four songs](https://mysticalg.github.io/AI-Music-Studio/#listen) · [Audition 111 presets](https://mysticalg.github.io/AI-Music-Studio/#instruments) · [User guide](GUIDE.md) · [Release notes and checksums](https://github.com/mysticalg/AI-Music-Studio/releases/tag/v0.4.0)

| Mutagen 0.4.0 | Installer | Portable |
|---|---|---|
| Windows x64 | [Windows EXE](https://github.com/mysticalg/AI-Music-Studio/releases/download/v0.4.0/Mutagen-v0.4.0-setup.exe) | [Windows ZIP](https://github.com/mysticalg/AI-Music-Studio/releases/download/v0.4.0/Mutagen-v0.4.0-windows-x64.zip) |
| macOS on Apple silicon | [macOS PKG](https://github.com/mysticalg/AI-Music-Studio/releases/download/v0.4.0/Mutagen-v0.4.0-macos-arm64.pkg) | [Mac app ZIP](https://github.com/mysticalg/AI-Music-Studio/releases/download/v0.4.0/Mutagen-v0.4.0-macos-arm64.zip) |
| Linux x64 on Ubuntu 24.04 | [Linux DEB](https://github.com/mysticalg/AI-Music-Studio/releases/download/v0.4.0/Mutagen-v0.4.0-linux-amd64.deb) | [Linux TAR.GZ](https://github.com/mysticalg/AI-Music-Studio/releases/download/v0.4.0/Mutagen-v0.4.0-linux-x64.tar.gz) |

The installers are unsigned. The Mac app has an ad hoc signature and has not been notarized. Each package includes the instruments and songs. [Installation instructions](GUIDE.md#install-mutagen)

## Mutagen 0.4.0 is here!

Keep the beat running while you write. Mutagen 0.4.0 gives all **18 instruments** new hardware-style controls, brings the mixer forward with F3 and keeps the piano roll ruler visible as you scroll. Keep held chords ringing as you edit the next phrase, drag the triangular playhead and hear your changes in the arrangement.

![Mutagen 0.4.0 with Afterimage](docs/assets/screenshots/studio7/arrangement.png)

- **Make it move.** Switch off instrument automation temporarily, shape Pad Synth with Drift, Air and Body, then bring the lane back in.
- **Follow the mix.** Expand the mixer to reveal more insert slots. Watch track and stereo output levels on a 60 dB scale.
- **Edit in time.** Note gestures update only the affected tracks. In a local nine-track test, 48 pencil gestures averaged 4.2 ms during continuous 48 kHz rendering at 128 samples per block. This measures handler time, excluding display and device latency.
- **Remix the demos.** Open Slipstream, Night Bus, Tidal Glass or the six-minute Afterimage from File → Demo Songs.

[See the new studio](https://mysticalg.github.io/AI-Music-Studio/#studio-040) · [Hear Pad Synth play Slow Sweep](https://mysticalg.github.io/AI-Music-Studio/?instrument=pad-synth&preset=3#instruments)

## Current scope

- Native JUCE desktop app in `native/app`
- Shared live playback engine and VST host in `native/vst3host`
- Bundled VST3 instrument suite in the `plugins/AdvancedVSTi` submodule
- Pattern sequencer, piano roll, controller lane, mixer, automation, samples, transport, themes, and floating panels
- Shared live plugin instances for playback and editor windows, so parameter moves apply directly during playback
- Native AI compose/settings flow and on-disk activity or HTTP debug logs
- Audio import to stem-split MIDI tracks through the native File menu when Demucs and the transcription backend are installed
- Static GitHub Pages site in `docs/`

## Why Mutagen

- AI music studio workflow for sketching, arranging, and refining MIDI ideas on desktop
- Native desktop DAW-style editor built with JUCE instead of a browser shell
- Live VST3 host with shared playback and editor state for immediate sound design feedback
- Built-in instrument collection including Virus Synth and additional bundled VST3 instruments
- Native installers, portable builds and a listening page with sounds recorded in the workstation

## Screenshots

![Mutagen mixer](docs/assets/screenshots/studio7/mixer.png)
_Press F3 for the mixer. Stretch it vertically to reveal more inserts._

![Virus Synth bundled VST3 instrument](docs/assets/screenshots/studio7/virus.png)
_Virus Synth, the flagship bundled VST3 instrument included with Mutagen AI Music Studio._

## Repository layout

- [native/app](native/app): main Mutagen desktop application
- [native/vst3host](native/vst3host): JUCE host and shared live engine layer
- [plugins/AdvancedVSTi](plugins/AdvancedVSTi): bundled synths and instruments submodule
- [docs](docs): GitHub Pages site and product docs
- [scripts](scripts): build, packaging, smoke, and profiling utilities for the native app

## Build locally

1. Initialize submodules:

```powershell
git submodule update --init --recursive
```

2. Build bundled VST3 instruments into `vsti/`:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\build_bundled_vsti_windows.ps1
```

3. Build the native app:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\build_native_app.ps1 -Configuration Release
```

4. Run Mutagen:

```powershell
.\build\native-app\AIMusicStudioNative_artefacts\Release\Mutagen.exe
```

## Package a Windows release

Portable ZIP:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\build_windows_release.ps1 -ReleaseVersion v0.4.0
```

Installer:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\build_windows_installer.ps1 -ReleaseVersion v0.4.0
```

The tested Windows build ships with 18 instruments, four editable songs and 23 synthesized samples. The packaging output is a `Mutagen.exe` portable bundle plus a Windows installer.

## GitHub release automation

Pushing a version tag matching the app version triggers [Build Release](.github/workflows/release.yml). The Windows job builds an EXE and a portable ZIP. [Native desktop installers](.github/workflows/native-installers.yml) builds the Mac and Linux packages on their target systems. The [instrument jobs](.github/workflows/native-instruments.yml) compile three groups of six VST3s per platform and cache each group by source revision.

On disposable Mac and Linux runners, the workflow installs the package, compares it with the portable files, runs `--verify-content` on the installed executable and opens Night Bus through the desktop interface. The offline check triggers all 18 instruments and all 23 kit pads, counts the available programs and renders each complete demo. It does not need an audio device. A manual run produces artifacts without publishing them.

## GitHub Pages

The project site is served from [docs](docs) via [.github/workflows/deploy-pages.yml](.github/workflows/deploy-pages.yml). Pushes that change `docs/`, `README.md`, or `GUIDE.md` republish the site.

## Bundled instruments

The bundled VST3 instruments live in the `plugins/AdvancedVSTi` submodule. That shared source currently builds:

- `Virus Synth`
- `AI Drum Machine`
- `AI 808 Machine`
- `AI Bass Synth`
- `AI TB303`
- `AI String Synth`
- `AI Lead Synth`
- `AI Pad Synth`
- `AI Pluck Synth`
- `AI Sampler`
- `AI VEC1 Drum Pads`
- `AI Piano`
- `AI Strings`
- `AI Violin`
- `AI Flute`
- `AI Saxophone`
- `AI Bass Guitar`
- `AI Organ`

Some acoustic instruments can use open SFZ-based sample libraries cached under the submodule. Populate those with:

```powershell
python .\plugins\AdvancedVSTi\scripts\fetch_open_instrument_samples.py
```

## Project data and logs

| Platform | Main window preferences | Activity and AI diagnostics |
|---|---|---|
| Windows | `%APPDATA%\Mutagen\Mutagen.settings` | `%APPDATA%\Mutagen\logs` |
| macOS | `~/Library/Application Support/Mutagen.settings` | `~/Library/Mutagen/logs` |
| Linux | `~/.Mutagen/Mutagen.settings` | `$XDG_CONFIG_HOME/Mutagen/logs` or `~/.config/Mutagen/logs` |

Review activity logs and `ai-http-debug.log` for private project or request data before sharing them.

## Development notes

- The native runtime path now prefers direct shared-engine exports over the older JSON command path.
- Remaining generic host-command usage is limited to offline helper surfaces, not normal playback or editor interaction.
- `File -> Import Audio As MIDI...` depends on external Python packages. Install them with `py -3.10 -m pip install demucs basic-pitch librosa pretty_midi soundfile numpy scipy`.
- Temporary debug screenshots and scratch directories are ignored through [.gitignore](.gitignore).

For day-to-day workflow details, use the repo guide: [GUIDE.md](GUIDE.md).

[Buy me a coffee](https://buymeacoffee.com/dhooksterm)

Donate with crypto — Solana (SOL): `G7UcLGoFL8fMuJk1D2eHBCtX8sLYedLZygg4kmK9Kwuw`
