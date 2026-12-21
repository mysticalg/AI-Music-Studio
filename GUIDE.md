# Mutagen Help Guide

## Install Mutagen

Choose your [Mutagen 0.4.5 installer](https://mysticalg.github.io/AI-Music-Studio/#downloads) or expand **Portable builds & requirements** for an archive. The [release page](https://github.com/mysticalg/AI-Music-Studio/releases/tag/v0.4.5) lists the matching SHA-256 checksums. The installers are unsigned, so your system may show a warning or block installation. The Mac app has an ad hoc signature and is not notarized.

- **Windows x64** — Run the EXE and launch Mutagen from the Start menu. To use the ZIP, extract the entire folder before running `Mutagen.exe`.
- **macOS on Apple silicon** — Open the PKG to install `Mutagen.app` in Applications. The ZIP contains the same complete app. This build requires an Apple silicon Mac.
- **Ubuntu 24.04 x64** — Open the DEB with your package installer, or run the following command from the download directory. Launch Mutagen from the applications menu. The portable TAR.GZ uses the same system libraries. Extract the whole folder and run the `Mutagen` executable inside it.

```sh
sudo apt install ./Mutagen-v0.4.5-linux-amd64.deb
```

Open **File → Demo Songs** and choose *Night Bus* for a slower groove or *Slipstream* for 180 BPM drum and bass. Use **Save As** to make your own copy. All ten songs use the included instruments. The Windows and Linux builds keep `Demos` and `vsti` beside the executable. On Mac, both are inside the app.

## Run the offline tools

Every installer and portable download includes the [Mutagen command-line tool](https://github.com/mysticalg/AI-Music-Studio/blob/v0.4.5/native/app/CLI.md). It uses the same bundled instruments as the desktop studio. Look for `Mutagen-CLI.md` next to the program on Windows and Linux. On Mac, the documentation, example sounds and importer are in `Mutagen.app/Contents/Resources`. You can create and edit arrangements, inspect folders and render stems without opening the studio.

## Play the new instruments

Open **AI VEC1 Drum Pads**. The first menu includes **Linn Mix**, a layered drum sound with short room tails. Play notes 36–58 by MIDI or click the pads with the transport stopped. Use the arrows to switch articulations. Try the separate wires on D1 or the single beater on C1. Each pad lets you set level, tune, attack, hold and release.

For independent mixer processing, choose **LinnDrum / Studio** and step through to the **Direct** sounds. Use the wire mic and dry shell on different tracks. Add **AI Gated Room** after EQ. Set Threshold so that the loud hits open the gate, set Hold for the room length and listen to Release against the next beat. Some local installations have extra user kits. The downloadable projects use included sounds.

**Live Room** adds 112 recorded strikes to VEC. Choose Auto for alternating takes that follow your playing dynamics. Use a pad’s arrows to lock one take. In **AI Sampler**, use the Session menu for four electric bass sounds, Muted Wire, Analog Horn, Bow Ensemble, Prism Lead and Low Rev. Choose Original to return to the six Source programs. See the [playing guide and recording credits](https://github.com/mysticalg/AI-Music-Studio-VST/blob/studio-v0.4.5/tools/Session.md) for more detail.

On the synths, try the Pitch page for glide, vibrato and pitch bend. Choose a log envelope on the Envelopes page and watch the attack and release graph as you edit. Earlier sessions retain their original settings.

## Play the guitar part

Add an **AI Clean Guitar** track and open the instrument. A new rack track starts with **Studio electric**. Existing sessions without a profile use **Original**. Select another profile to play those notes through the new strings. The ten presets set the pickup, hand, amplifier and wah knobs. A profile sets the string and cabinet response.

| Tone profile | Playing suggestion |
| --- | --- |
| Studio electric | Try *Single coil funk* with short strokes. Move Pickup towards the bridge for more bite. |
| Nylon strings | Start with *Velvet neck*. Soften Hardness and spread the chord by a few milliseconds per string. |
| Arena stack | Try *Bridge lead* with sustained fifths. Push Drive, then back off Cabinet to hear more of the amp. |
| Tight rhythm | Play repeated low notes. Increase Palm mute on the short strokes and lift it for the accents. |
| Singing lead | Use a pitch bend into a long note. Bring in vibrato with the mod wheel and release the finger slowly. |
| Original | Use the earlier plucked-string engine. The new performance controls are inactive. |

With **Technique** on **Auto**, drag along one string on the fretboard. Short strokes alternate direction. With MIDI, play a note, release it and play a softer note on a nearby fret almost immediately. You should hear a hammer-on going up or a pull-off coming down. Leave the first key held to build a chord instead. Turn **Legato** down to zero for individual attacks.

With **Strum**, chords played at exactly the same instant spread out like a pick crossing the strings. Downstroke starts at the lowest pitch and Upstroke starts at the highest. The knob sets the time between strings. Zero keeps the attacks together. A chord already staggered by hand retains your timing.

For a deliberate slide, choose **Slide**, hold a note and play a second note on the same string. **Slide time** sets the travel time in milliseconds. Hammer-on, Pull-off and Slide need a recent note on a playable string. A fresh phrase begins with a pick. **Harmonic** brings out the octave. **Dead note** makes a short percussive stroke. You can automate **Technique** just before the note starts. Keep the lane level between changes.

**Variation** changes pick contact, direction and finger pressure across repeated notes. For even strokes, set it to zero and select Downstroke. Turn up Fret noise to bring out string contact. The pitch wheel bends by up to two semitones in either direction. The mod wheel adds vibrato. **Pedal** sets the wah centre and **Touch** opens it on harder attacks. Double-click a knob to restore its default.

The profiles use measurements of attack, sustain and frequency balance to guide the string, pickup, amplifier and speaker models. The instrument generates each note as you play. No reference recordings are embedded or needed for playback.

## Work with timing and dynamics

1. In **Borrowed Light**, move **Swing** beside the tempo control. Open **Timing** to see how the groove changes between sections. In **Salt Lanterns**, watch the tempo travel from 68 up to 76 BPM and back down to 66.
2. Set the locators around a passage, choose **Ramp**, **Curve** or **Triangle**, and drag in either timing lane. Use **Clear tempo** or **Clear swing** to remove that lane's automation. Undo restores the previous edit.
3. Select clips or piano roll notes and quantize. If two events land on the same pitch and tick, right-click and choose **Remove Duplicate Notes**.
4. Press **F3** and open the master FX menu. Under **Mix dynamics**, select a kick track as **Sidechain source**. Try a **Duck amount** of 3 dB and **Duck release** of 120 ms. Use **Stereo compressor 2:1** to set the threshold or turn it off. Compare at similar listening levels.

   Under **Master output**, enable **Remove DC** if a synth or sample pushes the waveform away from zero. Each channel gets a gentle 7.5 Hz high-pass filter. Try **Stereo width → Mono** to check the balance on one speaker, then return to **100% Original** or the song’s saved width. Values below 100% narrow the stereo signal. Higher settings add left-right difference above a gradual 120 Hz roll-off. Width cannot turn a mono source into stereo. Changes fade across 15 ms while playing.

   Add, bypass and remove inserts during playback to hear the effect in context. Bypass the slot to compare at the same playhead position. Check the output level before switching. Undo or redo an insert change to restore the chain.

   You can change the master controls while a song plays and use **Undo** without moving the playhead. Channel and master faders now reach **+6 dB**. Double-click a volume fader to reset it to **0 dB**. Watch the peak meters when boosting a channel.

   Choose **Output ceiling (sample peak)** to catch transient peaks after the master fader, DC cut and width. The ten songs use −1.5 dBFS. Both channels share one gain envelope with instant attack and a 40 ms release. The ceiling adds no lookahead delay. Leave extra headroom for intersample peaks and lossy encoding. All three controls are saved with the project, apply to WAV export and follow Master bypass. Earlier sessions open at 100% width with DC removal off and retain any saved ceiling.

The [Covers player](https://mysticalg.github.io/AI-Music-Studio/#covers) starts with **Firestarter**. Press **Play all** to hear the nine covers, or click a waveform to skip ahead. Download the **.aims** beside any track and open it in Mutagen. The projects use factory sounds, so some drum kits and effects differ from the online mixes.

## Compare the effects

Open the [effect player](https://mysticalg.github.io/AI-Music-Studio/features.html#effects), select an insert and press **Play**. Switch between **Dry** and **FX on** in the middle of a phrase. Both clips start on the same sample and use matched listening levels. The player isolates a part and turns up the effect to make it easier to hear. Select the screenshot to see the settings.

Try the [rhythm gate on Sunward](https://mysticalg.github.io/AI-Music-Studio/features.html?fx=rhythm-gate#effects). In Mutagen, open **File → Demo Songs → Sunward**. Press **F3** and choose **Edit** on the rhythm gate in the string channel. Turn up the mix, adjust the gate depth, then press **Bypass** to bring the sustained notes back. Use **Save As** to keep your version.

For a stereo example, open *Salt Lanterns* and compare the left and right divisions on the delay. With **Sync** selected, the echoes follow both the tempo and swing lanes. The parametric and graphic equalizers both show the input and output spectrum while their editors are open.

### Swing the echoes

Set the grid to eighth notes, the tempo to 120 and both sides of Delay to **1/8** in **Sync**. Feed it one short note on the beat with some feedback. At 0% swing, the repeats are 250 ms apart. At 50%, the first echo arrives after about 292 ms and the next after about 208 ms. Both pairs take half a second. Fine adjustments on each side still add or subtract milliseconds.

- **Rhythm Gate** opens on the swung grid. **Chorus**, **Flanger** and **Phaser** follow that clock as you change tempo, move the locator or loop.
- **Gated Room** still triggers from the signal. Use **Swinging eighths** or set **Clock** to **Sync** to measure the hold in musical time. Drag the Hold point to change the division. Pre-delay and release remain in milliseconds. **Reverb** uses the current division to set its room size.
- **Free** keeps the original time or rate. EQ, drive, amp tone, compression envelopes and bit depth retain their own units. Existing projects keep their saved clock settings. The shared swing map applies inside Mutagen. External hosts supply their own timing.

### Graphics and audio processing

**Settings → Graphics** shows the recent playback update rate. The transport, instrument editors, Spectrum and FX plots target 60 frames per second where the display allows it. On Windows, choose **Direct2D (GPU)** or **Software renderer**. The number reflects updates to the playback display. An overloaded machine can present fewer frames.

## Audio To VST/Midi

For a repeated synth riff, use automatic instrument selection and separation with drums and harmony enabled. Include a little audio before the riff so the separator can hear its first attack. When a sharp resonance drops through the harmonics, Mutagen can split it into **Resonant riff**, **Water drop** (fast accents) and **Slow sweep**. It can also pick out an alternating **Octave pulse**. Solo the parts to check the timing. On the Virus tracks, edit note velocity to change how far the filter opens, or change **Filter Decay** to adjust how quickly it closes. These parts are detected on a new import. Existing projects keep their original notes and patches.

For sustained strings, select an **Adagio** fingerprint on **AI Strings**. In its Adagio editor, bring up **Concert mics** for the stereo players. Turn up **Bow release** to hear the natural end of the stroke. Use **Amp Release** to give that ending room. If a line loses body in mono, check **Spread** and **Width** with added vibrato turned down.

For an exposed melody, choose **Recorded Solo Violin** on the Match page of **AI Violin**. On **Solo bow**, start with **Vibrato** down. **Pitch follow** lets an imported pitch curve take over from the vibrato on the recording. Try **Pressure** to choose a lighter or stronger attack, then **Legato** to ease the next note into a phrase.

Mutagen 0.4.16 compares individual parts of a recording to the bundled VST instruments. Leave effects on Auto for the final playback comparison. For an orchestral sound, try **AI Choir / Full Ahs** or **Symphonic Oohs**, then adjust Choir Depth and Vowel in the instrument editor. Auto can separate full mixes locally. Pick **Solo instrument / Auto** or **Drums only** for an exposed part. Use **Tone fingerprint** for a particular sound, or choose a pitched instrument and fill in **Save solo tone as** to learn one. See the [import guide](native/app/AudioRebuild.md) for tips, optional Demucs setup and credits.

Choose **File → Audio To VST/Midi...** and pick a WAV, MP3, FLAC or AIFF file. Select the parts and effects to estimate. Leave the tempo blank for automatic detection or enter a known BPM. Choose **Open in sequencer**. Mutagen prompts you about unsaved edits before replacing your arrangement. The result opens as a new, unsaved project. Choose **Save** to keep it as an `.aims` file.

The clips line up at bars 1, 5, 9 and so on. Notes keep their original timing inside the clips. To tidy a project from an earlier version, choose **Edit → Align Imported Clips to Bars**. You can undo the change in one step. A track with renamed, linked or custom clips is left alone.

Solo the tracks, correct the notes and try a different VST instrument. This is an estimate of the performance. The original session settings cannot be recovered from the mix, and overlapping sounds can lead to missing or extra notes. The project contains no source recording. See [the CLI guide](native/app/CLI.md#audio-to-vstmidi) for the offline `rebuild` command.

To try editing a complete arrangement in the released studio, open a [cover project](https://mysticalg.github.io/AI-Music-Studio/#covers). Solo the bass, move a note and listen to the phrase on a different instrument.

## Extract Audio Stems

For **Extract Audio Stems**, install Demucs separately. Mutagen asks that Python environment whether PyTorch can use a compatible GPU. On failure it retries the separation on the CPU in a fresh output directory. The Activity Log records the processor used. Synths and live effects continue running on the audio engine.

## What Mutagen includes

- Native JUCE desktop music workstation workflow
- Pattern-based MIDI sequencer and piano roll editing
- Live VST3 hosting with bundled instruments
- AI-assisted composition and activity logging
- Mutagen 0.4.16 includes ten editable songs, 26 instruments with 213 programs, 46 recorded voices, 14 effects, 12 embedded kit configurations and the Studio Kit with 59 original samples

## Build from source on Windows

1. Initialize submodules:

```powershell
git submodule update --init --recursive
```

2. Build the bundled instruments:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\build_bundled_vsti_windows.ps1
```

3. Build the app:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\build_native_app.ps1 -Configuration Release
```

4. Launch:

```powershell
.\build\native-app\AIMusicStudioNative_artefacts\Release\Mutagen.exe
```

## Main workflow

1. Create or select a track.
2. Draw pattern blocks in the desktop sequencer.
3. Double-click a pattern to edit it in the piano roll.
4. Use the lower controller pane for velocity, MIDI CC, or automation drawing.
5. Assign a bundled or third-party VST3 to the track and open `Edit VST`.
6. Play, loop, mix, export, and review logs directly from the native app.

## Sequencer

Choose how the view moves using the buttons above the arrangement. Mutagen remembers your choice between sessions.

- **Chase** keeps the playback locator in the centre as the arrangement moves past it. The timeline leaves room at the start and end, even on a loop. Open a clip to see the piano roll and velocity lane scroll together. Before playback reaches that clip, the piano roll waits at its first beat.
- **Follow** moves the arrangement in steps when the locator reaches an edge or loops back.
- Click the active button again to scroll freely. You can switch modes during playback. Dragging a clip, note or velocity pauses scrolling in that editor until you release it.

- New pattern size defaults to `1 bar`.
- Sequencer snap is independent from piano-roll quantize.
- Pattern clips can be drawn, moved, resized, duplicated, pasted, glued, or erased.
- Resizing a clip trims notes and controller data that fall outside the new bounds.
- Double-click opens the clip in the piano roll editor.
- Select several clips and right-click **Quantize** to move the notes in those clips to the current grid. Unselected instances of shared patterns keep their timing. Undo restores the edit.
- Click or drag the triangular locator on either ruler to seek. Shift sets the left loop boundary and Alt sets the right one.

## Piano roll

- Tools are available from the right-click menu.
- Supported tools include `Pencil`, `Select`, `Glue`, and `Eraser`.
- The pencil supports note shapes, chord drops, and rapid brush-style entry.
- Box selection is available in `Select` mode.
- The lower pane is always visible for velocity and controller editing.
- Piano-roll zoom and row height are local to the piano-roll window.

## Controller lane

- The lower pane can target velocity, MIDI CC lanes, and track automation targets.
- Shape drawing is available for controller editing, including line and waveform styles.
- Set the lane to **Velocity**, select the pencil and drag across the bars. **Brush** follows your stroke. **Line** draws a ramp in either direction. Drag straight up or down to change one grid cell, including all the notes in a chord. Notes with a small timing offset stay where you played them.
- Try this with a clip looping. As you drag, the next attack plays at the new velocity. A note already sounding carries on. Releasing the mouse saves one edit for the entire stroke. **Undo** restores the original velocities across every linked copy.
- You can also draw MIDI CC or track automation. Controller points in a pattern repeat with the clip. Track automation stays at its position in the song.

## Tracks and mixer

Use **New folder** above the tracks to create a group. Right-click a track, choose **Move to Folder** and select the group, or create one from that menu. The triangle on a folder header folds the tracks and their automation lanes without changing playback. Right-click the header to rename or remove the folder. Removing it keeps its tracks.

Folder **M** mutes every member. Folder **S** adds its members to the solo selection. Individual mutes still apply. The buttons above the tracks change from **Mute all** and **Solo all** to **Unmute all** and **Unsolo all** when any corresponding switch is active. Each clears both track and folder switches of that kind in one undoable edit.

Projects in format 13 store the folder assignments and their switches. Older projects open with all tracks ungrouped. Choose **Save As** to keep a copy for earlier releases.

- Mute and solo live in the first track columns.
- The `V` column shows or hides the live VST editor window.
- The `Vol` strip beside the track name shows level and opens the mixer on click.
- Mixer meters and transport meters come from the native shared engine.
- An **A** beside a fader level means volume automation is active. The fader scales the whole curve. Pull it down to silence the channel, or double-click to restore the programmed level. Hover over the fader to read the trim in dB. The pan knob offsets a pan curve in the same way. Both changes can be undone, saved and exported.
- F2 brings up transport, F3 brings up the mixer, F4 fits the song and F5 toggles Spectrum. Make the mixer taller to show more effect slots.

## Compare a track, folder and master

1. Choose **File → Demo Songs → Sunward**. Group the first four percussion tracks in a folder named **Drums**. Start playback around bar 33 and select **Foundation / bass**.
2. Press **F5** or choose **Windows → Spectrum**. Select **Drums** in the folder menu. The track is blue, the folder purple and the master green. Toggle any of the three labels to hide a curve. Use the spectrum buttons on the mixer strips for individual tracks or the master. You can also right-click a track or folder and choose **Show track spectrum** or **Show folder spectrum**.
3. Hover over the bass peak to read its frequency and note. Scroll to zoom, drag to pan and double-click to return to the full frequency range. Use **Peak hold** for short hits or **Freeze** to compare a single moment while the music continues. **Reset** clears the held peaks, restores the view and resumes the live display.
4. Switch to **3D history**. Choose the track, folder or master as the source and drag to rotate and tilt the view. Follow the peaks to see how long each bass note overlaps the next kick.

The track tap follows inserts, fader, pan and mute/solo. A folder shows the sum of its audible members before shared returns. The master includes the returns and final output processing. Stereo measures power in both channels. Choose Left or Right to isolate one side, Mid for the centre or Side for the difference. The 60, 84 and 108 dB ranges change the display only.

[Watch both views on Firestarter](https://mysticalg.github.io/AI-Music-Studio/features.html#spectrum)

## VST workflow

**File → Add Track From Sound** adds an empty track with an instrument and its inserts. Right-click an existing instrument track and choose **Load Sound and FX** to keep its notes, volume, pan and mixer routing. Any earlier synth parameter automation stays in the project, switched off so it cannot change the new sound. Use Undo to restore the previous setup.

Choose **Open Sounds Folder** from either menu. Put single-track `.aims` projects using bundled plug-ins here, grouped in one level of subfolders if you like. Open one normally to play its example phrase. Loading it as a sound leaves the example notes in the preset file.

- Mutagen uses one live plugin instance per track for playback and editor access.
- Editor parameter moves apply directly to the running playback instance.
- Multiple VST editor windows can stay open at once.
- VST folders are managed from `Settings > VST Folder Manager...`.
- Bundled VST3 instruments and effects live in `vsti/` or `Mutagen.app/Contents/PlugIns/`. They do not require installation into a shared system folder.
- Use **Bypass automation** to adjust an instrument by hand. Turn it off to follow the recorded automation again.

## Audio and playback

- Audio device settings live in the separate audio window.
- The transport shows CPU plus master left and right levels.
- The playback locator is refresh-rate aware on the UI side.
- Stress profiling is available via:

```powershell
python .\scripts\profile_native_stress.py
```

## AI and logging

- `AI Compose` and provider settings are native C++ desktop features.
- `Windows > Show Activity Log Window` shows request, response, and app events.
- AI HTTP diagnostics are written to `ai-http-debug.log` in the Mutagen app-data logs folder.

## Package a build

Build a portable Windows ZIP with this command.

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\build_windows_release.ps1 -ReleaseVersion v0.4.5
```

Then build the Windows installer.

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\build_windows_installer.ps1 -ReleaseVersion v0.4.5
```

For Mac and Linux, run the [Native desktop installers workflow](.github/workflows/native-installers.yml) with the full build selected. It produces both installers and portable archives, tests them on their native systems and saves verification reports. A manual run leaves the downloads as build artifacts.

## Studio effects

Press **F3**, then use **+** to insert an effect and **Edit** to see it. Start playback so the graph receives audio. Turn on **Bypass** to compare with the original.

- Drag a labelled point. Its horizontal and vertical controls are shown beside the graph. The matching knobs move with it. Hold **Shift** for fine adjustments, or scroll over a point to change the wheel control shown there. Double-click a point to reset its axes.
- For any other control, choose the parameter below the graph and drag the slider. Try moving both delay taps, dragging the compressor threshold and ratio, or shortening the hold on Gated Room.
- Choose a preset at the top or step with the arrows. Each of the 14 effects has **Studio** and five more starting points. Try **Tape slap** and **Dub throw** in Delay, or **Drum punch** and **Bus glue** in Compressor. Preset changes keep the existing bypass state.
- Choose **Save…**, enter a name and recall it under **My presets**. Use **Refresh presets** in another open instance or **Show preset folder** to find the files. A project stores the actual settings, so it opens on another machine without your personal preset files. Repeated instances of one effect keep independent settings.

### Shape the sound

The parametric EQ has independent **Low cut** and **High cut** filters. Both start off. The low cut reduces rumble below its frequency with a fourth-order filter. The high cut rolls off the top end with an eighth-order filter. Both are Butterworth filters, about 3 dB down at the cutoff. Double-click either knob to return to Off.

- **Parametric EQ** provides 3, 5 or 7 bands. **Graphic EQ** provides 3, 6, 12, 24 or 48 bands. The lower display shows pre-EQ and post-EQ spectra.
- **Delay** has independent left and right divisions, filters and feedback. Choose **Sync** to follow the tempo, including tempo ramps, or **Free** to set seconds. In **Sync**, D means dotted and T means triplet.
  **Pattern** defaults to **Dual**, where each side repeats at its own time. Choose **Staggered** for alternating echoes. Left time sets the first left echo and Right time sets the first right echo and the interval between repeats on each side. For example, with 0.33 s on the left and 0.66 s on the right, the next left echo lands at 0.99 s. The two channels retain their own feedback and filter settings.
  **Fine L** and **Fine R** offset each time by up to 5 ms in either direction, in 0.01 ms steps. These adjustments work in both clock modes. Double-click to return to zero.
- **Chorus**, **Flanger**, **Phaser**, **Reverb** and **Rhythm Gate** also follow the song clock. Try the gate on *Tidal Glass*.
- Use the stereo-linked **Compressor** on a single channel, or use the independent master dynamics controls for the whole song.
- **Overdrive**, **Distortion**, **Amp Emulator** and **Bit Crusher** each have a wet/dry mix. Try a small amount on the bass in *Slipstream* or the rhythm guitar in *Arcade Romance*.

The songs use instrument output gain lanes for section changes. The track faders remain available for your mix. Use **Save As** to keep edits outside the installation folder.

## VEC pads and Virus Synth

On the AI VEC1 Drum Pads instrument, **Browse** loads an individual one-shot from a personal pad library. **Use kit sound** restores just that pad. Keep the personal index and audio together when moving a project. To try the four original Orbit kicks, follow the [import instructions](https://github.com/mysticalg/AI-Music-Studio-VST/blob/studio-v0.4.5/docs/PersonalPads.md) with the included `examples` folder. Restart the studio and choose **Orbit** in the browser on a kick pad.

For long pads or drones in **Virus Synth**, open **Envelopes** and enable **Full note** in the Contour row. The timed Note gate and its modulation are bypassed. Set Amp Sustain above zero for a sustained sound. Note-off still starts the release. Turn Full note off to use the timed gate again. Older patches open with it off.

The 40 revised Astral presets keep their existing program numbers. Start with [Astral Bass](https://mysticalg.github.io/AI-Music-Studio/features.html?instrument=virus-synth&preset=35#instruments) for the 12 Flying Into a Star sounds, or [Dancing Galaxy Bass](https://mysticalg.github.io/AI-Music-Studio/features.html?instrument=virus-synth&preset=47#instruments) for the 28 Dancing Galaxy sounds.

The [Virus Synth guide](https://mysticalg.github.io/AI-Music-Studio/virus-synth.html) covers all nine pages. Drag the amplitude and filter envelopes to edit them. On **Effects**, choose **EQ** to adjust the three bands over the live spectrum, or **FX** to shape the insert, delay and reverb. On **Vocal**, start with **Firestarter Voice**. Hold a note and drag F1–F4 to change the vowel. Move vertically for level and scroll for focus. Try **Firestarter Shout** for a more forceful attack.
