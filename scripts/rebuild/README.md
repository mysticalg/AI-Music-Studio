# Instrument import resources

Build the application using the checked-in native weights, measurements and instrument submodule. The offline matching and synthesis code needs no Python installation. The only Python payload embedded in the application is `separate.py`, an optional local Demucs worker.

See [Audio To VST/Midi](../../native/app/AudioRebuild.md) for operation, supported input and data credits. The plug-in source contains the [bank generators and recording credits](../../plugins/AdvancedVSTi/tools/Recitals.md). No user library, calibration audio, checkpoint files or separated recordings belong in this repository.

## Regenerate measurements

These developer scripts use a working installation of the CLI, NumPy, SciPy and SoundFile. Set `MUTAGEN_CLI` to the absolute path of the matching CLI, with the instruments and Studio Kit installed alongside it. Use the repo root as your working directory. The default cache under `.cache/instrument-calibration` needs several GB. Set `MUTAGEN_CALIBRATION_CACHE` to choose a separate disposable development folder. Use a fresh cache for each change to the instruments. The renderers reuse completed probes and keep a personal pad library out of calibration.

```sh
python scripts/rebuild/calibration.py
python scripts/rebuild/drum_probes.py
python scripts/rebuild/profiles.py native/app/Source/InstrumentResponses.h
python scripts/rebuild/patch_bank.py
python scripts/rebuild/responses.py native/app/Assets/Keyboard.mtg
python scripts/rebuild/patchbook.py probe
python scripts/rebuild/cards.py
python scripts/rebuild/impact.py native/app/Assets/Responses.mtg
python scripts/rebuild/kitbook.py measure
python scripts/rebuild/drum_export.py native/app/Assets/DrumResponses.mtg
```

* `factory.json` defines the stable 281 response slots and their generated key, gate and velocity probes. The initial 276 slots are also used by the ensemble classifier. The last five are the recorded guitars and basses. Preserve the order of the instrument families and the program indices.
* `parameters.json` defines the controls used for collecting the 222 processed presets and 79 drum settings. The readers take numerical control and insert settings from the project's distributed arrangements. They generate their own notes for measurement. `shorts.py` optionally records three additional durations for development.
* `responses.py` writes both keyboard and articulation measurements. `impact.py` stores phase and spectral information for individual pitched attacks. `drum_export.py` handles kit responses. Compare output against the versioned files before accepting a recalibration.
* `export.py checkpoint.pt output.h` packs a trusted PyTorch state dictionary into the native integer arrays. `export_attack.py weights.npz output.h` packs the attack scoring layers. Use `--discovery` for the second attack classifier. The app uses the exported weights. These conversion tools do not train the models, and the research checkpoints are not distributed.

## Regression checks

```sh
python scripts/test_mutagen_cli.py path/to/mutagen-cli --installed
```

With a staged desktop build, run `Mutagen --verify-content` for the offline instrument, pad and song checks. Run `Mutagen --verify-rebuild input.wav new-directory` to exercise desktop defaults with the UI dispatch loop active. It writes the import dialog screenshot, project and report to a new directory and checks that the project reloads with MIDI tracks and no audio clips.
