"""Regenerate spectral measurements for the Virus Synth patch table.

Run with a built mutagen-cli beside its plug-ins. Requires NumPy and SciPy for
this developer utility only. Supply a new output filename and review the diff
before replacing the checked-in header. No recording is required.
"""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from scipy.io import wavfile


def render(exe, folder, patches):
    ops = []
    for i, (name, values) in enumerate(patches):
        notes = [[32 + 560 * k, 330, key, 104] for k, key in enumerate((34, 50, 66, 82))]
        ops.extend([
            dict(op="track", name=name, instrument="Virus Synth"),
            dict(op="params", track=i, values=values),
            dict(op="mix", track=i, volume=.55),
            dict(op="pattern", track=i, id=f"part{i}", start=i * 2400, length=2400, notes=notes),
        ])
    ops.append(dict(op="range", start=0, end=len(patches) * 2400))
    score = folder / "score.aims"
    output = folder / "notes.wav"
    flags = getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0)
    subprocess.run([exe, "create", "--ops", "-", "--out", score], check=True,
                   input=json.dumps(ops).encode(), creationflags=flags)
    subprocess.run([exe, "render", score, "--rate", "44100", "--out", output],
                   check=True, creationflags=flags)
    rate, data = wavfile.read(output)
    if rate != 44100 or data.dtype != np.int32:
        raise ValueError("Expected 24-bit 44100 Hz render")
    return data.astype(float) / 2**31


def measure(data, key):
    x = data.mean(axis=1)
    fundamental = 440 * 2**((key - 69) / 12)
    spectra = []
    for center in (.057, .126, .213):
        frame = x[round(44100 * (center - .055)):round(44100 * (center + .055))]
        spectrum = abs(np.fft.rfft(frame * np.hanning(len(frame)), 16384)) * 4 / len(frame)
        hz = np.arange(len(spectrum)) * 44100 / 16384
        spectra.append([spectrum[abs(hz - fundamental * k) < max(8, min(.04 * fundamental * k,
                                                                        .36 * fundamental))].max()
                        for k in range(1, 11)])
    partials = np.mean(spectra, axis=0)
    partials /= max(np.linalg.norm(partials), 1e-6)
    envelope = np.sqrt(np.mean(x[:441 * 53].reshape(-1, 441)**2, axis=1)) + 1e-8
    level = np.sqrt(np.mean(x[:14000]**2))
    attack = np.argmax(envelope > envelope.max() * .75) * 10 + 3
    sustain = np.mean(envelope[20:30]) / np.max(envelope[:30])
    tail = np.mean(envelope[36:42]) / np.max(envelope[:30])
    width = np.std(data[:, 0] - data[:, 1]) / (np.std(x) * 2 + 1e-7)
    return [partials.tolist(), level, attack, sustain, tail, width]


def initializer(value):
    if isinstance(value, list):
        return "{" + ",".join(initializer(entry) for entry in value) + "}"
    if isinstance(value, str):
        return json.dumps(value)
    return format(float(value), ".6g")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cli", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    exe = args.cli.resolve(strict=True)
    source = Path(__file__).resolve().parents[1] / "native/app/Source/VirusProfiles.h"
    header, table = source.read_text().split("inline constexpr Patch patches[] = {")
    fields = json.loads("[" + header.split("controls[] = {")[1].split("};")[0] + "]")
    bank = [json.loads(row.rstrip(",").replace("{", "[").replace("}", "]"))
            for row in table.splitlines() if row.startswith('{"')]
    if not bank or args.output.exists():
        raise ValueError("Expected a nonempty patch bank and a new output path")
    rows = []
    for i in range(0, len(bank), 8):
        batch = bank[i:i+8]
        settings = [(name, {k: v for k, v in zip(fields, values, strict=True) if v >= 0})
                    for name, values, _ in batch]
        with tempfile.TemporaryDirectory() as folder:
            audio = render(exe, Path(folder), settings)
        for j, (name, values, _) in enumerate(batch):
            profiles = []
            for k, key in enumerate((34, 50, 66, 82)):
                start = round((2400 * j + 32 + 560 * k) * 44100 / 960)
                profiles.append(measure(audio[start:start + int(44100 * .54)], key))
            rows.append(initializer([name, values, profiles]) + ",")
    with args.output.open("x", encoding="utf-8", newline="\n") as out:
        out.write(header + "inline constexpr Patch patches[] = {\n")
        out.write("\n".join(rows) + "\n};\n} // namespace aims::rebuild::atlas\n")


if __name__ == "__main__":
    main()
