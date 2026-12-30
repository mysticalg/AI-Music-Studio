# Mutagen CLI

`mutagen-cli` works offline on trusted local Mutagen projects. It uses the desktop project model, the bundled VST3 instruments and effects, and a private instance of the native sequencer. It never requests a hardware audio device, opens an editor, starts the desktop app or needs an account. Rendering writes files without playing them.

## First run

Every download includes the CLI. Add its folder to the path for your current shell, then run the examples from a writable directory. For a portable download, use the extracted folder containing the executable instead.

**Windows · PowerShell**

```powershell
$env:Path = "$env:LOCALAPPDATA\Programs\Mutagen Music Studio;$env:Path"
```

**Apple silicon · Terminal**

```sh
export PATH="/Applications/Mutagen.app/Contents/MacOS:$PATH"
```

**Ubuntu · Terminal**

```sh
export PATH="/opt/mutagen:$PATH"
```

Use PowerShell 7 or another UTF-8 shell. Choose fresh names on each run. In PowerShell, check `$LASTEXITCODE` after each command. A failing native command does not automatically stop a PowerShell script.

```powershell
mutagen-cli --help
mutagen-cli --json doctor
mutagen-cli --version
mutagen-cli --json plugins --search guitar
mutagen-cli --json presets "AI Clean Guitar"
mutagen-cli --json presets "Virus Synth" --limit 100
mutagen-cli --json presets "AI Delay"
mutagen-cli --json params "AI Delay" --search "FX Mix"
```

The executable contains a complete, runnable two-bar example. This creates a linked guitar phrase with a factory sound, delay, pan automation, swing, a tempo ramp and a master ceiling.

```powershell
$ops = (mutagen-cli --json operations | ConvertFrom-Json).data.example
$ops | ConvertTo-Json -Depth 12 | mutagen-cli --json create --ops - --out riff.aims
mutagen-cli --json validate riff.aims
mutagen-cli --json inspect riff.aims --track 0
mutagen-cli --json inspect riff.aims --pattern A
mutagen-cli --json render riff.aims --end 1920 --check-signal --out first-bar.wav
```

For a quick change, send one JSON array via stdin. For longer batches put the same array in a UTF-8 file and pass `--ops edits.json`. Relative paths, including `from`, use the process working directory.

```powershell
$edit = '[{"op":"mix","track":0,"volume":0.6},{"op":"preset","track":0,"preset":4}]'
$edit | mutagen-cli --json edit riff.aims --ops - --dry-run
$edit | mutagen-cli --json edit riff.aims --ops - --out glass.aims
mutagen-cli --json render glass.aims --out glass.wav
mutagen-cli --json stems glass.aims --out glass-stems
```

## Import a Cubase project

Choose **File → Import Cubase Project...** and select a `.cpr` file. Mutagen opens the supported tracks as a new, unsaved arrangement. If your current project has unsaved edits, choose **Save current**, **Discard and replace**, or **Cancel**. Review the track-by-track import notes in the Activity Log, then use **Save As** to create a `.aims` copy.

The offline CLI can inspect the conversion before writing a new project:

```powershell
mutagen-cli --json import-cpr "song.cpr" --dry-run
mutagen-cli --json import-cpr "song.cpr" --out "song-imported.aims"
mutagen-cli --json validate "song-imported.aims"
```

The CPR and its linked media remain untouched. The `.aims` project references imported audio at its current paths and preserves supported part/clip mutes, MIDI channels, shared instrument instances and plug-in automation. Exact locally recovered states take priority over sampled presets and factory sound-category matches. Original legacy engines still require their installed DLLs and sound libraries; a saved VST2 state cannot become an exact preset in a different synthesizer. The import report identifies unavailable engines and uncertain matches.

Supported stereo DoubleDelay inserts are translated to AI Delay before channel EQ. Conversion retains both note divisions, independent feedback and the original dry/wet gain law. Unsupported pan, timing or insert-order configurations are reported instead of silently substituted. Other effects and Cubase channel EQ still need an available recovered state or manual review. AI Delay interpolates fractional sample times; the original DoubleDelay used integer sample delays, so their renders need not cancel sample for sample.

## Audio To VST/Midi

Choose **File → Audio To VST/Midi...** and select a local recording. Pick the parts, leave the tempo blank for automatic detection or enter a BPM, and choose the effect settings. **Open in sequencer** replaces the current arrangement with a new, unsaved project. If the current project has unsaved edits, choose **Save current**, **Discard and replace** or **Cancel**. Analysis and validation finish before the session changes. Use **Save** when you want a new .aims file. The desktop importer works in memory using the same built-in instruments and effects as the CLI.

The analysis reads the file continuously to preserve timing across sections. For tagged MP3s, Mutagen checks the reported frame count and removes recognised encoder delay and end padding. An MP3 without valid gapless metadata keeps its original leading silence. Use PCM or FLAC when the exact start matters.

The same analysis is available offline from the command line.

```sh
mutagen-cli --json rebuild "recording.mp3" --dry-run
mutagen-cli rebuild "recording.mp3" --out "Rebuilt.aims"
mutagen-cli --json rebuild "mix.wav" --skip-vocals --progress --out "Instruments.aims"
mutagen-cli rebuild "drums.wav" --source drums --out "Beat.aims"
mutagen-cli --json fingerprints --source "AI Organ"
mutagen-cli rebuild "organ.wav" --fingerprint "AI Organ / Church Organ" --out "Organ.aims"
mutagen-cli learn-tone "solo.wav" --source "AI Piano" --name "Studio" --out "Studio.json"
mutagen-cli rebuild "keys.wav" --fingerprint "Studio.json" --out "Keys.aims"
mutagen-cli rebuild "song.wav" --delay korg --chorus juno-i --flanger off --phaser phase-90 --reverb lex-224 --dynamics ssl-g --out "My mix.aims"
mutagen-cli rebuild "piano.aiff" --bpm 112.5 --no-drums --no-harmony --out "Notes.aims"
mutagen-cli validate "Rebuilt.aims"
```

Choose mono or stereo MP3, WAV, FLAC or AIFF, from 0.5 seconds to 30 minutes at 8–192 kHz. The command estimates one tempo across the recording. Set `--bpm` from 40 to 240 to override it. The response includes `estimated_bpm` and `beat_confidence`, a 0–1 measure of rhythmic periodicity. Check for half or double tempo before editing.

### Notes and instruments

Auto checks for exposed instruments and separates layered arrangements before analysing the parts individually. Use `--source solo` or `--source drums` for a single part. Pass an exact instrument ID to fix the instrument family. A tone selected by `--fingerprint` fixes the voicing. Supply `--tone-library DIR` to add up to 256 JSON tones as candidates. Use `fingerprint-pads` after changing a personal pad collection to regenerate its local response index.

The `--separation` options are `auto`, `native`, `demucs-4`, `demucs-6` and `off`. A separate source requires Auto in Parts. Use `--stem-folder DIR` to supply aligned WAV or FLAC stems called drums, bass, piano, guitar, other or vocals. The desktop and CLI include the vocals stem by default, including voice samples and any instruments the separator placed there. To leave it out, select **Skip isolated vocal stem** or pass `--skip-vocals`. `--quick` skips automatic separation and the more expensive auditions. `--progress` reports elapsed time and stage to stderr.

For a sustained melody, `source_parts` can report `melody_pitch_fit`, `sustained_pitch_fit` and `sustained_selected`. For a direct import, look for `render_feedback.sustained_melody`. Higher pitch scores mean closer agreement in the audition. The optional `render_feedback.snare_hats` pass measures individual attacks in the rendered mix. Lower error in dB is better. In both playback checks, `accepted` tells you whether Mutagen kept the change.

If an entry in `source_parts` has `texture_selected: true`, that stem was rebuilt with AI Lead Synth. Solo its pitched parts and swept noise separately. The lead entries in `instrument_matches` share the same `spectral_search` result. Its before and after losses measure the two arrangements on the same audition windows. Lower is closer. Use `scripts/compare_rebuild.py` on the rendered WAV for that check.

Read `genre_hint`, `separation`, `separation_detail`, `source_parts` and `instrument_matches` in the JSON result to inspect choices, competing presets, measured partials, adjustments, audition results and automation. See the [import guide](AudioRebuild.md) for setup, interpretation and credits.

For automatic arrangements with the playback check enabled, `render_feedback` reports the measured `before` mix and, when tested, the `trial` mix. The `accepted` flag tells you which mix is in the project. The errors are in dB. Smaller values indicate closer agreement on 10 ms dynamics, longer phrases, spectral balance, width and overall level. These are measurements of the rendered project. `audition_fit` is the earlier estimate from individual instrument previews. Use `--quick` to skip auditioning.

When a new snare layer is tested in the full mix, `render_feedback.snare_balance` reports the number of velocity edits tried in `velocities`. The `before_db` and `trial_db` fields measure the mean absolute difference in attack level relative to nearby audio. Lower is closer. Check the nested `accepted` flag to see if the importer kept those edits. This trial can be rejected even when the main mix adjustment was accepted.

A rhythmic pass follows repeated kicks and sixteenth-note gates, where present. It checks pitches against harmonics and compares earlier and later repetitions. A continuous transcription pass handles shorter or less regular material. Virus Synth profiles and note-level estimates guide the choice of oscillators, envelopes and filters. Automation can move the filters and effects. Quieter echoes may be omitted from the MIDI when a delayed repeat fits the recording.

The importer can use additional breakbeat or synth-funk models when the mix supports them. It estimates overlapping drums, bass, chords, accents and lead phrases. The parts include editable patches, patterns and automation.

The imported project stores no source audio or stems. It uses bundled instruments and may reference matching sounds in the local VEC pad library. Missing pad matches fall back to the bundled kit. Review the sound after moving a project to another computer. The imported mix may have an adjusted stereo width. In a master operation, `stereo_width` accepts 0 to 2, with 0 for mono and 1 for the original width.

### FX fingerprints

Each control accepts `auto`, `off`, a short key from this table or a quoted preset name. A selection applies to eligible inserts. Individual parts can retain internal synth processing and their own low-end treatment. Open a track's insert preset menu to choose a different sound after import.

| Family | Keys |
|---|---|
| `--delay` | `astral`, `galaxy`, `thriller`, `firestarter`, `roland`, `korg` |
| `--chorus` | `astral`, `galaxy`, `thriller`, `firestarter`, `juno-i`, `juno-ii`, `ce-2`, `symphonic` |
| `--flanger` | `bf-2`, `spx-a`, `spx-b` |
| `--phaser` | `phase-45`, `phase-90`, `ph-2` |
| `--reverb` | `astral`, `galaxy`, `thriller`, `firestarter`, `emt-140`, `lex-224`, `spx-room`, `spx-vocal` |
| `--dynamics` | `1176`, `la-2a`, `670`, `160a`, `ssl-g`, `ds1`, `pro-c`, `l2`, `api-2500`, `2254`, `el8`, `finalizer` |

Auto measures stereo reflections. A strong pair can set the actual times while the nearest delay preset supplies tone and feedback. The modulation and reverb matchers compare changing stereo spectra and early reflections with measured Mutagen responses. If the evidence is weak the importer can retain a patch's insert, choose a simpler effect or skip the effect. Mono recordings contain less information about stereo movement.

Dynamics appears inside AI Compressor. Auto compares the musical role, note spacing, attack and decay with measured Mutagen response curves. It adjusts recovery to fit repeated notes. A named selection uses factory timing. Some parts stay dry. The estimates include whatever else was sounding at those moments. The named models are Mutagen interpretations. They cannot establish what equipment produced a recording. The adaptive peak model has zero lookahead. Keep a ceiling on the final output and check the rendered peak separately.

Use `--json` to inspect `arrangement_style`, `kit_fallbacks`, `fx_fingerprints`, `dynamics_fingerprints`, `motion_match` and `room_match`. The last two are matching scores, not probabilities of a specific piece of hardware.

| Delay override | Left / right (ms) | Character |
|---|---|---|
| Astral Delay | 320 / 640 | Staggered, with ghost taps on compatible builds |
| Dancing Galaxy Delay | 332 / 657 | Brighter staggered repeats |
| Thriller Delay | 53 / 140 | Soft stereo reflection |
| Firestarter Delay | 49 / 55 | Short double |
| Roland RE-201 inspired | 167 / 241 | Dark repeats within the [second and third head ranges](https://help.uaudio.com/hc/en-us/articles/33538271334164-Roland-RE-201-Space-Echo-Manual) |
| Korg SDD-3000 inspired | 375 / 500 | Stereo taps using 8 and 4 kHz filter choices from the [pedal manual](https://www.korg.com/us/support/download/product/0/365/) |

The fixed times above apply to import overrides. The factory Astral Delay program follows tempo. The two gear-inspired recipes use the Mutagen stereo delay engine. They approximate selected traits of those units. The four mix profiles were tuned on two excerpts each from Flying Into a Star, Dancing Galaxy, Thriller and Firestarter. The first two have much clearer repeat evidence. The other two use approximate settings. The same excerpts were used for development and comparisons.

To add more repeats to a selected part, open AI Delay and choose the Astral Delay preset. Alternatively, change Taps from Classic to Astral to preserve your own timing. With the preset's dotted eighth on the left and dotted quarter on the right, the main echoes fall on sixteenth notes 3 and 6 after the attack. Softer taps land on 1 and 4 on the left and 2 and 5 on the right. A soft saturation stage rounds off the feedback peaks. Older sessions and Auto use Classic by default.

### Checking the result

All inference runs locally. The compact models were developed against four reference mixes and editable Mutagen reconstructions. Breakbeat and synth-funk note labels and parameter examples came from the Firestarter and Thriller projects. Similar passages may recur between development and evaluation sections. Results on other productions will vary.

Solo the tracks, check octave choices and listen for missed or doubled drum hits. Copy the instrument settings and the automation and insert chain together when reusing a moving sound. A stereo mix does not reveal an exact preset, isolated stems or a changing tempo map.

## Working efficiently with agents

* Read the summary first with `inspect FILE.aims`. Use `--track N` to get mix, controls, lanes, inserts and section IDs without duplicating all notes or encoded state. Read the notes once with `--pattern ID`. For debugging, `inspect FILE.aims --raw` returns the parsed source document before migration. It can contain large blobs, paths and private UI data. Keep it local.
* Run `validate FILE.aims` for structural checks, missing samples, rack references, VST3 state wrappers and parameter names. Validation checks the native model and plugin metadata. A render is the functional check. Older insert settings unknown to the current plugin are preserved with warnings. New edits use exact, case-sensitive names.
* Use `plugins` for instrument and effect IDs, `presets ID` for zero-based factory programs and `params ID` for normalized defaults, display text and step counts. These lists support case-insensitive `--search TEXT`, `--offset N` and `--limit N` (default 100). Follow `data.next_offset` until null. An empty list is a successful query. The parameter list omits synthetic MIDI CC entries.
* Make one ordered batch for a complete revision. `--dry-run` validates in memory. On success a real write stages and reloads the file before moving it into place. Existing files and stem directories are refused. A failed batch leaves the source unchanged. The desktop serializer normalizes projects and can discard unknown extension fields. Older supported inputs are updated to the current project version in the new copy.
* Render a short section before a full mix. Check `data.warnings` and each `data.files[].warnings`. Keep a separate source revision for each take. Samples and paths referenced inside instrument state must remain available. Only use trusted projects and plugin bundles.

## Batch reference

`create --out NEW.aims [--bpm 120]` starts with one empty AI Piano track. With `--ops`, creation starts with zero tracks. Add at least one. `edit SOURCE.aims --ops FILE|- --out NEW.aims` starts with the loaded session. Replace `--out` with `--dry-run` to preview either command. Use `mutagen-cli operations` for examples.

All track indexes are zero based. Ticks are integers at 480 per quarter note. A 4/4 bar is 1920 ticks. Automation and section starts are absolute. Notes are relative to their pattern. Give pattern IDs unique strings.

| `op` | Fields and behavior |
|---|---|
| `track` | Append a track using `instrument` and optional `name`, `preset`. Use its index in later steps. |
| `instrument` | Change `track` to a bundled `instrument` with optional `preset`. Keeps inserts and mix. Changing instrument clears plugin-specific lanes and bus mappings. |
| `preset` | Set `track` and `preset` by integer index or exact name. Captures the processed factory state, replacing the old snapshot and overrides. Apply `params` afterwards. |
| `params` | Merge a `values` object into `track` by exact parameter name. Use normalized 0–100 values, including for frequency and time controls. |
| `recall` | Copy embedded state and overrides from `from` (.aims path) and `source_track` onto `track` using the same instrument. |
| `sound` | Load a one-instrument `from` project onto `track` including inserts. Retains destination notes, mix and routing. |
| `pattern` | Create `id` and place on `track` at `start` (default 0). Optional `name`, `length` (default one bar, minimum 30 ticks), and `notes` array. Set `allow_note_tails` to `true` to let releases ring past the boundary. |
| `align_imports` | Group earlier audio imports into shared four-bar clips, preserving note times and the export range. Only affects tracks made entirely of single-use, automatically named import clips with notes and no controller lanes. No arguments. |
| `place` | Reuse an existing `id` on `track` at `start`. |
| `notes` | Set `id`, `notes`, and optional `mode` of `replace` (default) or `append`. Rows are `[offset,duration,pitch,velocity]`. Duration ≥1, pitch 0–127, velocity 1–127. Notes must start inside the clip and fit unless `allow_note_tails` is true. All placements update. |
| `folder` | Create with a unique string `id` and `name`. Use the same ID to update `name`, `mute`, `solo` or `collapsed`. `remove: true` keeps every track and ungroups the members. |
| `all_switches` | Set `mute` or `solo` on every track and reset the corresponding folder switches. Set `solo` to false to clear all solos in one edit. |
| `mix` | Assign a `folder` by ID or pass `""` to ungroup. Set any of `name`, `volume` (0–2), `pan` (−1 to 1), `gain_db` (−48 to 24), `mute` and `solo` on `track`. |
| `automation` | Replace a lane on `track`. Use `target` of `volume` (0–1.5), `pan`, `vsti_output_gain_db` or `vsti_parameter:NAME` (0–100). Supply ascending `points` pairs `[tick,value]` and optional `enabled`. Empty points remove the lane. |
| `tempo` | Set constant `bpm` (20–300) to clear a ramp. Optional `points` replace the native linear tempo map with ascending `[tick,bpm]` pairs. Optional `swing` sets amount 0–100. Swing uses the project quantize grid. |
| `fx` | Replace the chain for a numbered `track` or `"master"`. Each slot takes an effect `id` and optional `preset`, `values` and `bypass`. You can repeat IDs. An empty `chain` clears the inserts. Set `bypass` on the operation to bypass the whole chain. |
| `master` | Set `volume` (0–2) or `ceiling_db` (−12 to 0, zero disables limiting). |
| `range` | Set locators `start` and exclusive `end`. Extend these when arranging beyond the initial bar. |

## Guitar articulation

New `AI Clean Guitar` tracks start on Studio electric. Earlier sessions without a profile keep Original. Guitar preset changes keep the seven explicit playing-style overrides. You can set or automate these parameters on a track using the usual 0–100 scale.

| Parameter | Value |
| --- | --- |
| Tone profile | 0 Original, 20 Studio electric, 40 Nylon strings, 60 Arena stack, 80 Tight rhythm, 100 Singing lead |
| Technique | Use the index times 100/7. In order from 0 to 7 these are Auto, Downstroke, Upstroke, Hammer-on, Pull-off, Slide, Harmonic, Dead note. |
| Variation, Legato, Cabinet | Percentages |
| Slide time | 0–100 maps linearly to 6–230 ms. Use 31.25 for 76 ms. |
| Strum | 0–100 maps to 0–18 ms between notes struck on the same tick. A value of 0 leaves their attacks simultaneous. |

For example, play two connected notes, then a harmonic. The short ramps select the new stroke just before each note.

```json
[
  {"op":"track","instrument":"AI Clean Guitar","preset":"Bridge lead"},
  {"op":"params","track":0,"values":{"Tone profile":100,"Variation":68,"Slide time":31.25}},
  {"op":"pattern","track":0,"id":"A","length":1920,"notes":[[0,488,47,111],[480,560,52,93],[1200,540,52,98]]},
  {"op":"automation","track":0,"target":"vsti_parameter:Technique","points":[[0,0],[452,0],[456,71.42857],[1172,71.42857],[1176,85.71429]]},
  {"op":"range","start":0,"end":1920}
]
```

## Tempo and swing

Set `swing` on a `tempo` operation. The project grid sets the subdivision. In the editor select **Sync** or send `"Timing Mode":100` in the insert values. Delay, Rhythm Gate, Chorus, Flanger, Phaser, Reverb and Gated Room follow the song clock in both playback and offline renders. Use `"Timing Mode":0` for free timing. For example, this batch adds the new gated snare preset on track 0.

```json
[
  {"op":"tempo","bpm":120,"swing":50},
  {"op":"fx","track":0,"chain":[{"id":"AI Gated Room","preset":"Swinging eighths"}]}
]
```

## Effect presets

Use `presets ID` to list the factory programs for a bundled effect. Select one by name or zero-based index. A slot applies the preset first and then any overrides in `values`, using the same normalized 0–100 scale as instrument parameters. Each occurrence has independent settings. The project saves the settings directly.

Save this array as `inserts.json`. It adds a short echo to the guitar, leaves a second delay ready to switch on and compresses the master.

```json
[
  {"op":"fx","track":0,"chain":[
    {"id":"AI Delay","preset":"Tape slap","values":{"FX Mix":18}},
    {"id":"AI Delay","preset":"Dub throw","bypass":true}
  ]},
  {"op":"fx","track":"master","chain":[{"id":"AI Compressor","preset":"Bus glue"}]}
]
```

```powershell
mutagen-cli --json edit riff.aims --ops inserts.json --out riff-fx.aims
mutagen-cli --json validate riff-fx.aims
mutagen-cli --json render riff-fx.aims --check-signal --out riff-fx.wav
```

Virus Synth includes 77 factory programs. Use names such as `Astral Bass`, `Firestarter Voice` and `Firestarter Shout` to select the new sounds without depending on their list positions. A saved instrument state can also include its own edits and automation.

## Render behavior

On AI Delay, set `Delay Pattern` to 0 for Dual or 100 for Staggered. In Staggered, each channel plays its first echo at its own time, then both repeat at the right-hand interval. For free timing set `Timing Mode` to 0 and use `100 * (seconds - 0.05) / 1.15` for `Delay Time` and `Delay Right Time`. Sync uses the two divisions. The default Dual pattern preserves the timing of older sessions.

The seconds controls use 10 ms steps. Use `Delay Left Fine` and `Delay Right Fine` for offsets from -5 to +5 ms in either clock mode. The normalized value is `50 + 10 * offset_ms`. For 332.1 ms use 0.33 s and set the corresponding fine parameter to 71. Both fine parameters default to 50 (zero offset).

For long Virus Synth notes, set `Osc Full Note` to 100 and choose a nonzero `Amp Sustain`. This bypasses the timed oscillator gate and lets the amplitude envelope follow MIDI note-off. Zero restores the usual `Osc Note Length Gate` and is the default.

For AI Parametric EQ, `EQ Low Cut` and `EQ High Cut` use normalized values. Low cut is off at 0. High cut is off at 100. For a frequency in Hz, use `100 * ((hz - 10) / 1990) ** 0.38` for low cut (10–2000 Hz) or `100 * ((hz - 500) / 21500) ** 0.70` for high cut (500–22000 Hz). Run `params "AI Parametric EQ"` to confirm the controls in a bundle.

On AI VEC1 Drum Pads, each pad has an additional `Library` parameter. Slot zero uses the kit. A private sample in slot N is selected with `100 * N / 4095`. The library is local to the user. Copy both `index.tsv` and `Audio` to keep slot assignments intact on another machine. The optional `MUTAGEN_PAD_LIBRARY` environment variable points the host to an alternative directory. Validation checks parameter names. An unavailable private slot can fall back to the kit, so verify the library on the rendering machine.

```powershell
mutagen-cli --json render riff.aims --track 0 --start 480 --end 1440 --rate 44100 --out solo.wav
mutagen-cli --json stems riff.aims --start 0 --end 1920 --out stems
```

Outputs are stereo 24-bit WAV at 44100, 48000 (default) or 96000 Hz. Both commands default to the project locators. The sequencer runs from tick zero and discards pre-roll so a range includes held notes and tails. Extend the end to include later releases. Processing time includes pre-roll. The native exporter buffers the selected range in memory, limited here to 96 million frames and an end time of two hours.

The full mix honors track and folder switches. A mute at either level takes priority. A solo admits that track or every member of the soloed folder, alongside any other solos. Empty folders do not silence the mix. Collapsing a folder affects the display only. Folder order never changes track indexes or routing.

`--track N` and `stems` explicitly isolate each requested track, including muted tracks. The sequencer keeps routing, inserts and master processing. Stems are rendered sequentially to numbered files with track names in JSON. Shared effects, sidechains and nonlinear master processing can make their sum differ from the mix.

Peak, peak dBFS, RMS dBFS and over-full-scale sample counts come from float audio before PCM conversion. Digital zero gives null dBFS. Peaks below 0.000001 or above 1 produce warnings. `--check-signal` fails the whole output on those warnings. Non-finite samples always fail. A silent stem can be intentional in a short range.

## Automation contract

`--json` emits one UTF-8 JSON document on stdout. Check the process result, `schema` and `ok`. Allow additional fields within schema 1. Without the flag help is plain text, results are indented JSON and errors go to stderr.

```json
{"schema":1,"ok":true,"data":{"version":"0.4.18","project_version":13}}
```

```json
{"schema":1,"ok":false,"error":{"code":4,"message":"ops[1]: pan must be a number in [-1, 1]"}}
```

| Exit | Meaning |
|---|---|
| 0 | Success, possibly with warnings |
| 1 | Unexpected internal error |
| 2 | Command usage or option error |
| 3 | File access, destination collision or output verification failure |
| 4 | Invalid project or operation, including an out-of-range value |
| 5 | Missing, unsupported or unloadable plugin |
| 6 | Native export failure or failed signal check |

## Desktop mixer regression check

Run the desktop executable beside its matching VST3 folder. Supply a trusted local project with at least one MIDI instrument, AI Delay in the rack and a new log path.

```powershell
Mutagen.exe --verify-live-edits song.aims timings.log
```

The check uses an independent, device-free host and the desktop controls. It exercises track and master inserts, slot and chain bypass, duplicate effects, undo and redo, loop, click, tempo, meter, seek, record arming, stop, restart and track audition. It writes handler durations in milliseconds and exits with code zero and a final `Passed` line on success. It leaves the input project and desktop session unchanged. Timings exclude hardware buffer latency and display refresh. For a signal-level test, build `MutagenHostChecks` alongside the CLI and pass the directory containing the plug-ins as its argument.

## Local build and tests on Windows

Use the repository's pinned AdvancedVSTi submodule, JUCE 8.0.15, Visual Studio 2022 C++ and CMake. The CLI target is opt-in. From the repository root, set `JUCE_DIR` and `MUTAGEN_STUDIO` to your JUCE checkout and trusted matching Studio distribution. Use a fresh build directory.

```powershell
git submodule update --init plugins/AdvancedVSTi
cmake -S native/app -B build/cli -G "Visual Studio 17 2022" -A x64 "-DJUCE_DIR=$env:JUCE_DIR" -DMUTAGEN_BUILD_CLI=ON
cmake --build build/cli --config Release --target MutagenCLI -j 2
$bin = (Resolve-Path build/cli/MutagenCLI_artefacts/Release).Path
Copy-Item -LiteralPath "$env:MUTAGEN_STUDIO\vsti" -Destination $bin -Recurse
$env:Path = "$bin;$env:Path"
mutagen-cli --json doctor
python scripts/test_mutagen_cli.py "$bin\mutagen-cli.exe"
```

On Windows and Linux keep the executable next to its matching `vsti` directory. On macOS keep the complete app bundle together. Add that directory's parent to PATH for persistent command access. The tests use Python's standard library, temporary files and the repository demos. The optional [Codex skill](skills/mutagen-cli/SKILL.md) can be copied into a Codex skills directory.

Discovery follows the release roster in the pinned CMake sources. The CLI resolves named Studio bundles locally, including matching desktop paths under a `vsti` folder. It writes portable `@bundled/` rack references. External plugins, external-only plugin state, playback and live editing are outside this interface.

## Offline rendering

During a full automatic import, `rebuild --progress` shows the position in the song for each mix check. Each new check starts at the beginning of the song.

Independent tracks with bundled instruments and inserts can render concurrently. The host keeps MIDI, insert order, sends and the master mix in playback order. Offline rendering defaults to half the logical processors, up to eight threads including the calling thread. Set `MUTAGEN_RENDER_THREADS=1` in the calling environment to compare a serial render. It also limits simultaneous instrument auditions, which use up to six threads for short comparisons and four for full passes with effects. Live playback keeps its regular audio thread.
