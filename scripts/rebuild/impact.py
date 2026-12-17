"""Build the phase-sensitive attack index for the bundled instruments.

The source is isolated calibration notes played by the instruments themselves.
The output keeps the largest complex FFT bins, panel settings and effects.
Run after producing the bank and rack probes.
"""

import json, struct, sys, zlib
from pathlib import Path
import numpy as np
from scipy import fft, ndimage
from workspace import cache as root

factory = json.loads((root / "bank" / "fretted.json").read_text())
books = json.loads((root / "patches" / "book.json").read_text())
n = 4096
lead = int(n * 0.213)
m = 96
from scipy import signal

win = signal.windows.tukey(n, 0.39).astype("f")


def corpus():
    source = root / "responses"
    waves = []
    notes = []
    for i in range(len(factory) + len(books)):
        if i < len(factory) and factory[i]["id"] in (
            "AI Drum Machine",
            "AI 808 Machine",
            "AI VEC1 Drum Pads",
        ):
            continue
        path = source / f"{i:03d}.npz" if i < 276 else None
        if i >= len(factory):
            path = source / f"{276 + i - len(factory):03d}.npz"
        if path:
            with np.load(path) as data:
                active = data["p"].ravel() > 0.00013
                x = data["x"][active]
                label = data["y"][active]
                label[:, 2] = i
        else:
            import soundfile as sf

            w, sr = sf.read(
                root / "bank" / f"{i:03d}.wav", dtype="float32", always_2d=True
            )
            y = signal.resample_poly(w.mean(1), 16000, sr)
            at = np.array(
                [round(t * 16000 / 960) for t, _, _, _ in factory[i]["notes"]]
            )
            x = y[at[:, None] + np.arange(5600)]
            label = np.array([[k, v, i] for _, _, k, v in factory[i]["notes"]])
            peak = np.max(abs(x), axis=-1)
            x = np.rint(x * 32766.0 / np.maximum(1e-4, peak[:, None])).astype("i2")
            x = x[peak > 0.00013]
            label = label[peak > 0.00013]
        waves.append(x)
        notes.append(label)
    return np.vstack(waves), np.vstack(notes)


def project_wave(x):
    q = fft.rfft(x.astype("f") * win, n=n)
    q[:, 0] = 0
    q[:, int(n * 0.456) :] = 0
    energy = q.real * q.real + q.imag * q.imag
    a = ndimage.uniform_filter1d(energy, int(n // 104), axis=1)
    floor = energy.max(1, keepdims=True) * 4.0e-6
    q = q * np.maximum(1.0e-18, floor + abs(a)) ** (-0.399)
    return q / np.sqrt((abs(q) ** 2).sum(1, keepdims=True) + 1.0e-9)


def profiles(w, labs):
    pts = []
    cells = []
    for i in range(0, len(w), 512):
        a = w[i : i + 512]
        x = np.pad(a[:, : n - lead].astype("f"), ((0, 0), (lead, 0)))
        z = project_wave(x)
        v = abs(z)
        # Include neighbouring bins for phase alignment.
        indices = np.argpartition(v, -m, axis=1)[:, -m:]
        indices.sort(axis=1)
        pts.append(indices.astype("i"))
        cells.append(np.take_along_axis(z, indices, axis=1))
    return np.vstack(pts), np.vstack(cells), labs


def save_profile(path):
    waves, notes = corpus()
    bins, weights, meta = profiles(waves, notes)
    print(waves.shape, notes.shape, m, n, flush=True)
    assert len(books) == 222 and m == 96 and n == 4096
    with open(path, "wb") as f:

        def pack(fmt, *a):
            f.write(struct.pack("<" + fmt, *a))

        pack("IIII", 0x31475250, len(factory), m, len(books))
        for p in books:
            fields = {k: p[k] for k in ("name", "base", "settings", "fx", "id")}
            z = json.dumps(fields, ensure_ascii=False, separators=(",", ":")).encode()
            pack("I", len(z))
            f.write(z)
        for pitch in range(21, 109):
            slots = np.flatnonzero(meta[:, 0] == pitch)
            length = (4 + 4 * m) * len(slots)
            s = bytearray(length)
            z = 0
            for j in slots:
                k, v, ix = meta[j]
                struct.pack_into("<HBB", s, z, int(ix), int(v), 0)
                z += 4
                values = weights[j].copy()
                a = np.stack((values.real, values.imag), 1)
                gain = 125.0 / max(0.001, abs(a).max())
                b = np.rint(a * gain).astype(np.int8)
                rec = np.empty((m, 4), np.uint8)
                rec[:, :2] = bins[j].astype("<u2").view(np.uint8).reshape(-1, 2)
                rec[:, 2:] = b
                s[z : z + 4 * m] = rec.tobytes()
                z += 4 * m
            assert z == length
            a = zlib.compress(s, 9)
            pack("II", len(slots), len(a))
            f.write(a)
    print(path.stat().st_size, flush=True)


if __name__ == "__main__":
    save_profile(Path(sys.argv[1]))
