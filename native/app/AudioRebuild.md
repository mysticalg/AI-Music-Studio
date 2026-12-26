# Audio To VST/Midi

Open **File → Audio To VST/Midi…**. Choose a mono or stereo recording, leave **Parts** on **Auto / Full arrangement** and press **Open in sequencer**. Save the new project to keep it. Mutagen asks before replacing any unsaved edits. The source file stays untouched.

The result contains MIDI, instruments, automation, mixer settings and effects. Listen to individual tracks before changing the sound. Open **Show Activity Log Window** for the estimated style, tempo, separation method and per-track presets.

## Checking the performance

- If a picked guitar shares notes with a piano, solo both tracks. In a stereo mix, Auto can check repeated pick attacks against the original recording and compare a separate guitar part with the whole band. Check the note ends as well as the attacks. Quiet notes can still be masked by the chords.

- For a single instrument off centre, check its pan before increasing stereo width. With automatic mix checks enabled, Mutagen compares the position of the direct sound and the spread of the room sound separately.

- When a held note gets brighter, listen for a jump to a much higher pitch. Auto can try the same passage with one sustained note and changing harmonics. It checks the pitch and sound through the instruments before keeping that reading. If the original has a separate high part, solo both lines to check the result.

- For an exposed wind or bowed string instrument, listen to how the player approaches each pitch. When the harmonics agree, Mutagen writes small changes in tuning and vibrato to **Pitch Offset** and turns down the preset's own pitch modulation. Edit that lane to adjust the performance. Chords and wide slides use the existing pitch analysis.

- For a short loop, compare the end of the last bar with the start of the next repeat. When the length and attacks agree, Mutagen can infer an exact bar count and fractional BPM. A manual BPM takes priority. Free playing and clipped excerpts can give ambiguous results.
- On a steady separated drum track Mutagen checks for repeated attacks in different frequency bands. It can recover quiet hats under a snare and reject a tom mistaken for a kick. The check needs many matching hits. It leaves unconfirmed rhythms alone.
- In a busy accompaniment Mutagen can compare a fast guitar line with the chord reading, try shorter releases on sounds with long echoes and test a separate bass voice under sustained chords. It compares the rendered dynamics and overtones with the recording. Solo each part to check the result. Doubled notes, unusual tunings and dense arrangements can still confuse the analysis.

## Matching the sound

The importer uses decoded audio and the bundled instruments. You do not need a Cubase project, MIDI file or the original plug-ins. With the default settings it can test separate readings of the same accompaniment. A bowed melody has several harmonics that move together. A keyboard chord can dip in level under every kick without restarting. A struck bar has a short bright resonance above the longer ring. The importer measures both channels so wide sounds can survive cancellation in mono.

For an exposed synth, the importer looks for a change in the rate of decay across several notes. It tests earlier or later key releases and shorter or longer **Amp Release** settings by playing the patch. A quiet gap can also prompt a test with less built-in delay or reverb. The comparison checks for lost tails as well as notes ringing too long. Where layers overlap, individual pitches guide the comparison. Echoes, legato playing and heavy modulation can still obscure the key-up time.

For dense sustained harmony, it also tries combinations of strings, choir, organ and short accents. **Choir Depth** blends in four additional singers. Set it to zero to keep the original choir sound. **Chime Bars** uses an adjustable non-integer resonance on AI Mallets.

For a stereo recording of slow, sustained strings, **Auto / Full arrangement** can follow overlapping parts directly. It estimates the ensemble tuning and measures the pitches, harmonics, vibrato, stereo spread and swells across the performance. The resulting violin, viola, cello and low bowed parts remain separate MIDI tracks. **AI Strings** with harmony enabled can help if the automatic decision is uncertain. An explicit stem folder, a fixed fingerprint or quick mode bypasses this analysis.

On a slow chord change, the attack and the decay may come from different instruments. Auto checks for a regular pattern of short plucked attacks alongside held notes. When it finds that pattern, it can assign the struck notes to a separate harpsichord track. Check the high voices at octave crossings. A strong harmonic can obscure a separate player. Repeated bright hammer attacks also help Auto distinguish a roomy piano from a string section.

For a small ensemble, Auto can follow two crossing violin lines, a viola, the lower strings and the plucked keys separately. In these parts it compares the tuning and relative levels of the first six harmonics with a render of the selected instrument. It auditions a revised pitch curve and harmonic balance and keeps a change only if that comparison improves. A short release can continue after key-up if the recording supports it. An exact unison can still appear as only one part.

For a single player, select **Recorded Solo Violin** on the AI Violin **Match** page and open **Solo bow**. The 22 stereo takes include natural motion. Start with **Vibrato** down. Raise **Pitch follow** for a part with measured pitch movement. **Pressure** and key velocity select the attack. Adjust **Rise** and **Legato** to shape the join between notes. In an imported solo part, listen for changes in pitch, volume and tone independently. The pitch, volume and Match Partial lanes remain editable.

**Concert mics** in AI Strings plays 70 long stereo takes from VSCO 2 Community Edition. At full level, the bows come entirely from the recordings. **Bow release** blends the recorded ending into key-up. If the end sounds cut short, lengthen Amp Release. Keep additional vibrato low when the players already have enough motion. Set Concert mics to zero to hear the earlier section sound.

Use **Adagio** in the Strings editor to adjust the bow rise, legato, swell, spread, width, vibrato and warmth. **Bow Spectrum** uses the changing Match partials to filter the recorded section. The centre and side signals follow the tone separately. Compare the stereo and mono sound as you edit. **Bow Air** brings out the texture of the recordings. Check the automation lanes before changing a moving control. The instruments use their own recorded notes. An imported excerpt and its room noise are never embedded in a reconstructed string part.

When you leave the instrument and effects on Auto, eligible arrangements get a final playback check through the sequencer used for export. Mutagen tests changes to volume automation, corrective EQ and stereo width. It keeps the original mix if the trial does not improve the measured result. That extra playback takes time. Manual settings, fixed tones and quick imports bypass this step.

Mastering, sidechain compression, doubled parts and room reflections make the original patch and note lengths ambiguous. A good level or spectrum match can still have a wrong note or instrument. Listen to the transitions with the drums enabled and solo any unclear part before editing it.

### Edits for an electronic mix

Use **Auto** with drums, harmony and instrument auditions enabled. For a separated mix, Mutagen tests a second arrangement for the accompaniment when there is a clear beat. It follows up to three pitched lines, then checks how much of the sound remains as moving noise. It compares real plug-in renders on the same passages and keeps the new arrangement only when the spectrum improves. A different instrument can win for a different section of the same song. Quick import, a locked instrument or a specific fingerprint skips this comparison.

Listen for a **Chord stab** track when a short chord repeats over a moving synth. Mutagen looks for three pitches that rise together with their own harmonics on at least three attacks. It compares the recurring voicings at each attack, plays the best match on a polyphonic Virus Synth and lowers the texture layers during the strike. The notes must have distinct fundamentals and agree on the tuning. Mutagen measures the level of each pitch in a synth preview, then adjusts the individual velocities to keep a bright top note from dominating. The level near the end of the strike guides amp and filter sustain. Solo this track to check the intervals. Edit the individual note velocities to change the balance within the chord. Use **Pitch Offset** to tune all three notes together.

If you see multiple **AI Lead Synth** tracks, solo them one at a time. Edit the phrase in the note editor. Use **Pitch Offset** for a slide, **Lead Expression** for the shape of the note and **Lead Pan** for stereo movement. **Match Partial** lanes change the harmonic balance during the note. In the noise part, the **Texture** page controls the movement, focus and width of sixteen filtered bands. Lower **Texture Blend** or mute this part to check which sound it supplies.

**AI VEC1 Drum Pads** can follow the pitch drop at the front of a kick. On a recurring kick it can measure the early sweep and the pitch of the tail separately, then audition blends of the kit sample and a descending oscillator. Select a pad and open **Resonance** to shape a struck note. Pick Bank A, B or C and raise Blend. Each bank holds twelve adjustable frequencies with independent levels and decay times. Its settings apply to every pad assigned to that bank.

For a layered snare, solo the kit and listen to the D♯ pad against the existing snare. When this pad is free, Mutagen can use it to reinforce a recurring backbeat. It tries different blends of the original pad and a synthesised body and noise burst. The playback check compares the first 80 ms of each strike with the mix and can adjust the new notes’ velocities. On a separate synth bass, Mutagen also tries a shorter filter attack and a release based on the note lengths.

When a mix has a single VEC1 kit, Auto can also check the kick, snare, clap and closed hat in their own frequency ranges. It listens to the start of each hit against the sound already ringing underneath. It adjusts MIDI velocity without moving notes. A consistently soft attack on the recovered snare can bring up the shell and sample and shorten the noise tail. Mutagen plays the mix again and keeps the changes only if both accent levels and the pattern of attacks improve within the mix tolerances. The CLI reports this comparison under `render_feedback.kit_transients`.

For a busy kit that passes this check, Mutagen can make a finer comparison at 5 ms intervals. It measures the snare and clap separately from the higher frequencies of the open and closed hats. It adjusts individual velocities and checks repeated hits before changing a shared pad attack or shortening the closed hat noise tail. The CLI reports the extra playback check under `render_feedback.snare_hats`. Hits on different pads stay layered. Coincident hits assigned to the same snare, clap or hat pad are combined at the same tick.

For strings try **Friction** under **Adagio** or **Solo bow**. This brings out the texture of the recorded stroke. The importer can test this separately from vibrato and can follow higher overtones of a solo string or wind instrument. Listen to the release before increasing reverb.

## Editing imported clips

All instruments share four-bar boundaries. **Bars 1–4** starts at bar 1 even if the first note comes in on the offbeat. A held note stays in the clip where it began and can ring into the next clip. Open the earlier clip to edit that note. A whole phrase with no new notes stays empty. The last clip may be shorter if the recording ends partway through a phrase.

For older projects, choose **Edit → Align Imported Clips to Bars**. This keeps the tempo, export range, note timing and velocities. Use **Undo** to restore the previous layout. The command only regroups tracks made entirely of single-use clips with the automatic `import-…` names and IDs. It skips tracks with renamed clips, linked placements, empty clips or pattern controller lanes. Save a copy if you still need the previous layout in an older version of Mutagen.

## Choose what to analyse

| Input | Starting point | Next check |
| --- | --- | --- |
| Song or layered loop | Auto / Full arrangement | Inspect drums, bass and other parts separately. The vocals stem is included by default so you can recover vocal samples and instrumental details. |
| Solo piano, organ or guitar | Solo instrument / Auto | Check the register, chords and note lengths. Pick the instrument if you know the family. |
| A beat | Drums only | Check ghost notes and open hats. Choose a specific kit in **Tone fingerprint** if needed. |
| A synth line | Solo instrument / Auto | Inspect filter and pitch automation as well as the initial patch. |
| A specific keyboard or bass sound | Choose a named fingerprint | This locks the part to one voicing. Other instruments in the recording can confuse the estimate. |

Auto measures exposed parts directly. It can isolate distinct stereo positions, use local Demucs or use the built-in spectral separator for layered material. **Off** analyses the whole signal directly. To require a particular Demucs model, choose it explicitly. The six-source model can supply separate piano and guitar stems. An unavailable explicit model produces a diagnostic.

The desktop and CLI analyse the vocals stem by default. A separator can place a choir, a voice sample or a moving synth on that stem even on an instrumental recording. Mutagen rebuilds these parts with notes and instruments. It does not copy the original vocal recording or reconstruct the words. Select **Skip isolated vocal stem** or pass `--skip-vocals` to omit that stem when available. Direct and built-in analysis can still hear voices, as can any other stem that contains them.

Leave the tempo blank to measure the performance or supply a known value from 40 to 240 BPM. The analysis estimates a single tempo. It preserves note times relative to the start of the performance, including rests and timing variations. Check half-time interpretations and music with changing tempo. Quantizing can remove intentional swing.

## Find a closer sound

The **359 selectable fingerprints** include 281 measured instrument and kit responses, 69 modelled tones and nine profiles measured directly from the embedded recordings. Some entries select a recorded voice or specific controls within a program. This gives the fingerprint library more choices than the program menus.

Compare the recorded Studio Grand and Close Grand with the upright on the same piano part. On organ, compare Church Diapason with Quiet Chapel, then adjust the registration. The recorded voices guide lists all 46 voices, recording credits and instrument controls.

To keep your own reference, use a recording with several solo notes across the range and changes of touch. Choose its instrument in **Parts**, keep **Tone fingerprint** on Auto and enter a name in **Save solo tone as**. After import, find the measurement under **My tones**. The JSON stores numerical response settings and the selected Mutagen program. It contains no audio or MIDI sequence. Look in the **Mutagen/Tone Fingerprints** folder in your application data directory.

In an instrument editor, **Match → Load fingerprint** applies a tone layer to a loaded sound. **Response** adjusts dynamics and additional resonances. **Harmonics** changes frequency bands that follow each played note. Save automation and inserts together with the instrument to preserve the complete sound.

## What happens during import

1. The first pass measures onset timing, likely notes, transients, stereo positions and effects. It compares pitch, harmonics, other resonances, attack, decay and register. A genre hint helps with ambiguous choices.
2. Each separated stem gets a fresh analysis on the same clock. The importer checks simultaneous notes, quiet layers, repetitions and the difference between a new attack and an echo or release. Drum hits can be distributed across different editable tracks.
3. Mutagen plays the proposed notes through candidate VST3s. It can audition recorded voices, adjusted envelopes, partial levels, pitch bends, filter movement, inserts and room sound. Another comparison checks how the parts work together. Long files use selected passages for expensive comparisons.
4. Temporary analysis audio is discarded. Personal percussion may reference a sound in your local pad library. On another machine the same library is needed to reproduce those particular hits.

Many combinations of notes, patches, equipment and effects can produce similar spectra. Expect approximations, particularly when parts overlap, when a phrase is sampled or when there is heavy distortion or reverb. Automatic genre, preset and fit estimates cannot establish which instrument was used in the original session.

## Command line

```sh
mutagen-cli --json fingerprints --source "AI Organ"
mutagen-cli --json fingerprints --search grand
mutagen-cli learn-tone "upright.wav" --source "AI Piano" --name "Front room" --out "Front room.json"
mutagen-cli rebuild "solo.wav" --fingerprint "Front room.json" --out "Piano.aims"
mutagen-cli rebuild "organ.wav" --fingerprint "AI Organ / Church Organ" --out "Organ.aims"
mutagen-cli --json rebuild "mix.flac" --progress --skip-vocals --out "Instrumental.aims"
mutagen-cli rebuild "song.wav" --stem-folder "parts" --skip-vocals --out "From parts.aims"
mutagen-cli validate "Instrumental.aims"
mutagen-cli render "Instrumental.aims" --out "Playback.wav" --check-signal
```

Use new output paths. A folder of existing stems may contain **drums**, **bass**, **piano**, **guitar**, **other** and **vocals** in WAV or FLAC format. Use the same start and duration as the input, including silence. Use `--tone-library DIR` for additional candidate files or `--fingerprint` for a fixed sound. The regular mode includes more comparisons than `--quick`.

The JSON report includes source parts, tempo and style estimates, instrument matches, preset alternatives, applied adjustments, automation sizes and estimated effects. Fit scores measure agreement with the analysis. They do not give the percentage of a sound recovered.

## Optional local separation

The built-in separator and instrument matching work offline without Python. Enhanced separation can use a local environment with Demucs, PyTorch, torchaudio, NumPy and SoundFile. Set `MUTAGEN_PYTHON` to the absolute path of the interpreter or place a compatible environment in the application's `separation` directory. The worker starts the interpreter in isolated mode. It can use a compatible CUDA device or run on the CPU.

The worker reads the htdemucs or htdemucs_6s checkpoints from the Torch hub checkpoints directory. It verifies the full SHA-256 hashes in `scripts/rebuild/separate.py` before loading. It does not download models on import. The portable studio excludes the Python environment, checkpoints and private pads.

## Analysis credits

The offline analysis uses new performances rendered through Mutagen, generated note and rhythm studies and measurements from the following sources. Source recordings from these research datasets are excluded from the application.

* [NSynth](https://magenta.tensorflow.org/datasets/nsynth), Google Inc., Jesse Engel and collaborators, 2017, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Selected notes were trimmed and resampled for spectral measurements, instrument classification and augmented mixtures.
* [TinySOL 3.0](https://zenodo.org/records/3633012), Carmine-Emanuele Cella, Daniele Ghisi, Vincent Lostanlen, Fabien Lévy, Joshua Fineberg and Yan Maresz, IRCAM Studio On Line, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Selected isolated note measurements were used for timbre analysis and model fitting.
* [University of Iowa Musical Instrument Samples](https://theremin.music.uiowa.edu/MIS.html), Lawrence Fritts and performers, provided independent test recordings for evaluation.

For embedded performance credits see `tools/Recitals.md` in the instrument source or `docs/Recitals.md` in the release. Optional separation uses [Demucs](https://github.com/facebookresearch/demucs) by Meta and contributors. Personal music and pad recordings are kept outside the distributed analysis assets.
