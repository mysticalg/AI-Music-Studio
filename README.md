# Mutagen AI Music Studio

Make a beat, draw a bass line and open the mixer while the song keeps playing. Mutagen is a native C++ music workstation built with JUCE for Windows, macOS and Linux. It brings MIDI sequencing, VST3 hosting, automation and AI-assisted composition into one desktop app.

[![Mutagen covers featuring Firestarter](docs/assets/film/firestarter.jpg)](https://mysticalg.github.io/AI-Music-Studio/?cover=firestarter#covers)

[Play the nine covers](https://mysticalg.github.io/AI-Music-Studio/#covers) · [Watch Spectrum](https://mysticalg.github.io/AI-Music-Studio/features.html#spectrum) · [Compare the effects](https://mysticalg.github.io/AI-Music-Studio/features.html#effects) · [Play the instruments](https://mysticalg.github.io/AI-Music-Studio/features.html#instruments) · [User guide](GUIDE.md) · [Release notes and checksums](https://github.com/mysticalg/AI-Music-Studio/releases/tag/v0.4.17)

| Mutagen 0.4.17 | Installer | Portable |
|---|---|---|
| Windows x64 | [Windows EXE](https://github.com/mysticalg/AI-Music-Studio/releases/download/v0.4.17/Mutagen-v0.4.17-setup.exe) | [Windows ZIP](https://github.com/mysticalg/AI-Music-Studio/releases/download/v0.4.17/Mutagen-v0.4.17-windows-x64.zip) |
| macOS on Apple silicon | [macOS PKG](https://github.com/mysticalg/AI-Music-Studio/releases/download/v0.4.17/Mutagen-v0.4.17-macos-arm64.pkg) | [Mac app ZIP](https://github.com/mysticalg/AI-Music-Studio/releases/download/v0.4.17/Mutagen-v0.4.17-macos-arm64.zip) |
| Linux x64 on Ubuntu 24.04 | [Linux DEB](https://github.com/mysticalg/AI-Music-Studio/releases/download/v0.4.17/Mutagen-v0.4.17-linux-amd64.deb) | [Linux TAR.GZ](https://github.com/mysticalg/AI-Music-Studio/releases/download/v0.4.17/Mutagen-v0.4.17-linux-x64.tar.gz) |

Download an **.aims** file beside any song on the [demo player](https://mysticalg.github.io/AI-Music-Studio/#covers) to explore its notes and mix. The updated Windows installer registers Mutagen for these projects. Double-click to open one, or use **File → Open Project** on any platform. Choose **Save As** to keep your version.

The installers are unsigned. The Mac app has an ad hoc signature and has not been notarized. Each package includes the instruments, effects and songs. [Installation instructions](GUIDE.md#install-mutagen)

## Audio To VST/Midi

The 0.4.18 source build can render independent tracks and their inserts in parallel during offline mix checks. The import window shows each check and its position in the song. The downloads above are for 0.4.17.

In 0.4.17, **Auto** checks whether a bright overtone belongs to a held note before creating an extra melody. It can recover a bass line under a kick, separate a resonant filter sweep from a chord stab and refine snare and hi-hat attacks against the rendered mix. When a kick has a measurable pitch drop, Auto balances the factory pads before comparing kits. The resulting notes, envelopes and effects stay editable.

**Auto** can split a busy electronic accompaniment into editable lead lines and a filtered noise layer. The importer compares both arrangements through the actual instruments. Open **Texture** in AI Lead Synth to follow the sound through a sweep. **Resonance** on AI VEC1 Drum Pads shapes the ring of a hit. Import also handles MP3s with zero padding after the ID3 tag. See [editing an electronic mix](native/app/AudioRebuild.md#edits-for-an-electronic-mix).

The **Adagio** page of AI Strings can play long stereo takes from real violin, viola and cello sections. Adjust **Concert mics** and **Bow release** to hear the players and the end of each stroke. The importer follows changes in bow pressure and can separate a plucked keyboard accompaniment from sustained strings.

For a single player, choose **AI Violin → Match → Recorded Solo Violin**. The **Solo bow** page uses 22 stereo performances. Raise **Pitch follow** when the part has its own pitch automation. Leave it down to hear the recorded vibrato.

You can add, bypass or remove mixer inserts during playback. Transport changes such as looping, metronome and tempo update without rebuilding every track. The mixer keeps the other instruments and their playback position intact.

Have a recording but lost the sequence? Choose **File → Audio To VST/Midi...**, pick a WAV, FLAC, MP3 or AIFF file, then choose **Open in sequencer**. Solo a part, correct the notes and change its instrument. Choose **Save** to keep the result. You can also run [`mutagen-cli rebuild`](native/app/CLI.md#audio-to-vstmidi) offline.

Auto can separate a mix and compare the instruments on each part. It tries presets, filters, dynamics and effects against the recording. A library of 359 tone fingerprints includes multiple grands, upright pianos and church organs. Learn a new fingerprint from a solo performance or pick a specific voicing. The result is an estimate. Overlaps can produce missing or extra notes. See the [import guide and credits](native/app/AudioRebuild.md).

Auto can compare a sustained string melody, a moving keyboard chord and ringing mallet strikes within the same stem. It also auditions choir sections and held orchestral parts. For eligible automatic imports it renders the assembled project through the offline sequencer and checks the timing of attacks, tails, EQ and stereo width before keeping mix changes.

On steady drum parts the importer checks repeated hits to catch missing hats and distinguish kicks from toms. It compares lead guitar tones, chord overtones and note releases through the instruments. Short loops use the measured length and rhythm to check the bar count. You can still set the tempo yourself.

Imports line up across tracks in four-bar clips. To tidy an earlier import, choose **Edit → Align Imported Clips to Bars**. The notes keep their timing, including pickups and releases that cross a bar line.

### Chase the locator

Press **Chase** above the arrangement and hit Play. The beat stays in the middle as the song moves underneath it, even when the loop starts over. Open a clip to watch its notes and velocities pass the same line. Grab a note or paint a velocity change and scrolling pauses in that editor until you let go.

### Play the guitar part

Try **Bridge lead** in **AI Clean Guitar**. Choose **Arena stack** and drag along one string. Now switch to **Tight rhythm** and bring up **Palm mute**. Pick lightly for a soft chug, then dig into the next chord. The fretboard shows the notes you’re holding and how you struck the last one.

The five new tone profiles work with all ten guitar presets. Switch between alternate picking, hammer-ons, pull-offs, slides, harmonics and dead notes. You can automate **Technique**, set the slide time and dial back **Variation** for a tighter take. [See the guitar guide](GUIDE.md#play-the-guitar-part). Old projects keep the **Original** string model.

### Groove and playback

Put an eighth-note delay on a short note. Turn on **Sync** and push up **Swing** with an eighth-note grid. The first repeat moves later and the second comes back on the beat. Try **Swinging eighths** on Gated Room for a snare tail that follows the same groove.

The playhead, Spectrum, animated effects and instrument displays now target 60 updates per second. Opening an editor keeps the same target. **Settings → Graphics** shows the playback update rate. Windows uses Direct2D when available and offers a software renderer for compatibility.

Press **F5** during playback to compare the spectrum of a track, a folder and the master output. Try **3D history** to see where one note is still ringing as the next begins. [Watch it on Firestarter](https://mysticalg.github.io/AI-Music-Studio/features.html#spectrum).

Group your drums, bass and synths with **New folder**. Mute or solo a whole folder, fold its lanes away, or press **Unsolo all** above the tracks to hear the full mix again. Choose **Follow** for page-by-page scrolling or **Chase** to keep the locator centred.

- **VEC Drum Pads** lets you browse your own WAV one-shots on each pad. Try the four Orbit kicks with the [pad importer](https://github.com/mysticalg/AI-Music-Studio-VST/blob/studio-v0.4.6/docs/PersonalPads.md).
- **Studio effects** have animated controls and 127 factory presets across 14 inserts. Drag a point, fine-tune it with the knobs and use **Save…** to add your own preset. Try **Staggered** delay and independent EQ cuts.
- **Virus Synth** has [77 factory sounds](https://mysticalg.github.io/AI-Music-Studio/features.html?instrument=virus-synth&preset=20#instruments). The 40 revised Astral presets include 12 sounds from Flying Into a Star and 28 from Dancing Galaxy. Shape a held note with **Full note**, draw an envelope, or drag four resonances across the [Vocal display](https://mysticalg.github.io/AI-Music-Studio/virus-synth.html#vocal).
- **[Mutagen CLI](https://github.com/mysticalg/AI-Music-Studio/blob/studio-v0.4.17/native/app/CLI.md)** ships with every download. Create and inspect projects, edit groups, or render a mix and stems offline.

Mutagen opens older projects. Use **Save As** if you still need the original in a previous version. New saves use project format 13.

## Play the cover sessions

[Play Firestarter](https://mysticalg.github.io/AI-Music-Studio/?cover=firestarter#covers) by The Prodigy and [open the 23-track project](https://mysticalg.github.io/AI-Music-Studio/projects/firestarter.aims?v=0f8d28e6620c). Solo the **Breakbeat** folder with **Prodigy Bass** and press **F5** to see how they fit together. Open the last two tracks to edit the [synthesised vocal parts](https://mysticalg.github.io/AI-Music-Studio/virus-synth.html#vocal).

[Listen to Axel F](https://mysticalg.github.io/AI-Music-Studio/?cover=axel-f#covers) and [open the editable project](https://mysticalg.github.io/AI-Music-Studio/projects/axel-f.aims). Explore the theme across 31 tracks, from the opening synth line to the layered percussion and bass.

[Listen to Out of Space](https://mysticalg.github.io/AI-Music-Studio/?cover=out-of-space#covers) and [open the 54-track session](https://mysticalg.github.io/AI-Music-Studio/projects/out-of-space.aims). Solo the glass mallets, switch between the two breakbeats or follow the dub bass into the rave stabs. All nine downloadable cover projects use the instruments and effects that come with Mutagen.

[Play Dancing Galaxy](https://mysticalg.github.io/AI-Music-Studio/?cover=dancing-galaxy#covers) by Astral Projection and [open the 19-track project](https://mysticalg.github.io/AI-Music-Studio/projects/dancing-galaxy.aims). Solo the rolling bass against the kick, then bring in the gated synths and the stereo echoes.

[Play Tell It to My Heart](https://mysticalg.github.io/AI-Music-Studio/?cover=tell-it-to-my-heart#covers) by Taylor Dayne and [open the 12-track project](https://mysticalg.github.io/AI-Music-Studio/projects/tell-it-to-my-heart.aims?v=1f29c9e6ee78). The backing track leaves the vocal melody and harmony open for you to sing or play. The arrangement used a [MIDI sequence from BitMidi](https://bitmidi.com/taylor-dayne-tell-it-to-my-heart-mid) as a guide.

Dancing Galaxy and Tell It to My Heart use custom drum sounds in the player. The downloadable projects use the studio’s factory kits and effects, so some percussion and echoes sound different.

**Start with a single sound.** [Audition 94 parts from Knight Rider, Thriller, Good Life and Discovery](https://mysticalg.github.io/AI-Music-Studio/sound-pack/). Pick a track with its complete effects chain or download just the dry VST3 preset. In the studio, choose **File → Add Track From Sound**. You can also [download the whole pack](https://mysticalg.github.io/AI-Music-Studio/projects/mutagen-cover-sounds.zip) and browse it offline.

**Keep your automation.** Push a channel fader while its volume lane is playing. The fader adjusts the level across the curve and the moves you wrote stay in place. Live changes to master processing go straight to the engine without rebuilding the song.

**One pad, two beaters.** Open VEC and choose **Linn Mix**. Hit C1 for a tight attack with a second, lower kick just behind it. Try D1 for the crack of the shell and the rush of wires. Switch to **LinnDrum / Studio** and use the pad arrows to pick the direct sounds. Now you can build the backbeat yourself with the new **Gated Room** insert.

VEC now has **11 kits and 541 named articulations** across 23 pads. Try the clipped attack of LM-1 / Studio, the softer Cassette version, the electronic toms in Pulse or the rain, footsteps and doors in Soundstage. Ten kits use original synthesis. The eleventh, **Live Room**, adds 112 acoustic hits.

**New in AI Sampler.** Pull up Finger DI, switch to Pick DI for more attack or play a chord with Bow Ensemble. All nine Session voices work offline. [Session library credits and playing tips](https://github.com/mysticalg/AI-Music-Studio-VST/blob/88342b6cb96a1fd1bf726e6ec006d50edccb6c45/tools/Session.md)

The generated Strings, Violin, Flute, Saxophone and Bass Guitar voices now play at concert pitch. If you transposed an older project to compensate, check those parts before saving.

**Play the strings.** Pluck the new Clean Guitar fretboard, move the pickup towards the bridge and turn up Touch to hear the wah open on harder strokes. All ten guitar sounds respond to performance controls. The synths add glide, pitch modulation, vibrato and a choice of envelope shapes. Existing sessions keep their saved contours.

The instrument bank is decoded once and shared between VEC instances. Pitch, attack and the chosen strike are captured at note-on so a kit change leaves existing tails alone. Tuning a bright hit uses band-limited interpolation. These changes keep sample file reads out of the strike path.

**Press play, then pull the arrangements apart.** Ten original sessions give you 39 minutes of music to explore. Try the 180 BPM break in *Slipstream*, swing the garage drums in *Borrowed Light* or trace the tempo changes in *Salt Lanterns*. Open **File → Demo Songs** and use **Save As** to keep your mix.

Want to hear the new effects first? [Flip between dry keys and stereo echoes](https://mysticalg.github.io/AI-Music-Studio/features.html?fx=delay#effects) or [hear what the compressor does to a breakbeat](https://mysticalg.github.io/AI-Music-Studio/features.html?fx=compressor#effects). The two versions play in sync at matched loudness.

![Mutagen arrangement view with Afterimage](docs/assets/screenshots/studio7/arrangement.png)

- **Open the rack.** All 14 Studio effects now ship with Mutagen. Follow the left and right echoes in *Salt Lanterns*, try the acid drive on *Magnetic North*, or bypass the rhythm gate on *Sunward*. Press F3 and choose **Edit** on an insert.
- **See what you hear.** Both EQs show the spectrum before and after filtering. Drag a parametric band to change its frequency and gain. Scroll over it to change its width.
- **Follow the dynamics.** The sessions include 277 editable inserts. Open the output gain lanes on *Relay Theory* to see how the mix drops away before the beat returns.
- **Draw the groove.** Use Swing beside the tempo control, then open Timing to draw ramps, curves and triangles for either lane.
- **Give the kick room.** Pick a sidechain source, set the duck amount and release, and bring the stereo compressor in from the master FX menu.
- **Try the new stereo controls.** Open *Sunward*, press F3 and change **Master FX → Stereo width** from Mono to 200%. Hear the harmonies spread out around the kick. The extra width rolls off below 120 Hz to keep the low end focused.
- **Mix while the song plays.** Adjust the master controls and undo a change without losing your place. The mixer and inspector faders now reach +6 dB. Double-click a fader to return to unity.
- **Keep the headroom.** All ten new mixes use a 7.5 Hz DC cut to remove bias from the synths, followed by a linked −1.5 dBFS sample peak ceiling. Both work on playback and WAV export. Older sessions keep their original settings.
- **Layer a new sound.** Shape three oscillators in Virus Synth and audition 36 extra one-shots in the 59-sample Studio Kit.
- **Edit during playback.** Right-click to remove duplicate notes after quantizing. The engine shares timing calculations across automated tracks and reuses the note boundary for each block.
- **Keep playing while you mix.** Bundled insert windows now open and close independently of audio processing. Synth voices reuse steady envelope values, skip inaudible modulation calculations and keep their oscillators in phase.

[See the new studio](https://mysticalg.github.io/AI-Music-Studio/features.html#sequencer) · [Hear Pad Synth play Slow Sweep](https://mysticalg.github.io/AI-Music-Studio/features.html?instrument=pad-synth&preset=3#instruments) · [Inspect the EQ on Afterimage](https://mysticalg.github.io/AI-Music-Studio/features.html?fx=parametric-eq#effects)

## Current scope

- Native JUCE desktop app in `native/app`
- Shared live playback engine and VST host in `native/vst3host`
- Bundled VST3 instrument suite in the `plugins/AdvancedVSTi` submodule
- Pattern sequencer, piano roll, controller lane, mixer, automation, samples, transport, themes, and floating panels
- Shared live plugin instances for playback and editor windows, so parameter moves apply directly during playback
- Native AI compose/settings flow and on-disk activity or HTTP debug logs
- **Extract Audio Stems** splits a recording into audio files when the optional Demucs backend is installed.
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
powershell -ExecutionPolicy Bypass -File .\scripts\build_windows_release.ps1 -ReleaseVersion v0.4.18
```

Installer:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\build_windows_installer.ps1 -ReleaseVersion v0.4.18
```

The Windows build includes 26 instruments, 213 programs, 46 recorded voices, 14 effects, ten editable songs, 12 embedded kit configurations and the 59-sample Studio Kit. The packaging output is a `Mutagen.exe` portable bundle plus a Windows installer.

## GitHub release automation

Pushing a version tag matching the app version triggers [Build Release](.github/workflows/release.yml). The Windows job builds an EXE and a portable ZIP. [Native desktop installers](.github/workflows/native-installers.yml) builds the Mac and Linux packages on their target systems. The [instrument jobs](.github/workflows/native-instruments.yml) compile three groups of instruments and two groups for the effects and clean guitar. Each group is cached by source revision.

On disposable Mac and Linux runners, the workflow installs the package, compares it with the portable files, runs `--verify-content` on the installed executable and opens Night Bus through the desktop interface. The offline check triggers all 26 instruments, 46 recorded voices and 276 embedded pad assignments plus the 23 Studio Kit pads, counts the available programs and renders each complete demo. It needs no audio device. A manual run produces artifacts without publishing them.

## GitHub Pages

The project site is served from [docs](docs) via [.github/workflows/deploy-pages.yml](.github/workflows/deploy-pages.yml). Pushes that change `docs/`, `README.md`, or `GUIDE.md` republish the site.

## Bundled instruments

`AI Clean Guitar` is built from `native/fx`. The other 18 VST3 instruments live in the `plugins/AdvancedVSTi` submodule.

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
- Temporary debug screenshots and scratch directories are ignored through [.gitignore](.gitignore).

For day-to-day workflow details, use the repo guide: [GUIDE.md](GUIDE.md).

[Buy me a coffee](https://buymeacoffee.com/dhooksterm)

Donate with crypto — Solana (SOL): `G7UcLGoFL8fMuJk1D2eHBCtX8sLYedLZygg4kmK9Kwuw`
