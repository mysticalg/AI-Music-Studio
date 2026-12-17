"""Efficient piano-roll dictionaries for the pitch and preset verification pass."""

import numpy as np, sys, json, os, time
from pathlib import Path
from scipy.fft import rfft
from workspace import analysis as root

times = np.array([20, 40, 60, 80, 120, 160, 210, 260, 320, 380, 460, 580, 760, 880])


def analyse(pcm, n, width, fine):
    win = (np.hanning(width) * 4 / width).astype("f")
    offsets = np.arange(-width // 2, width // 2)[None, :] + 16 * times[:, None] + 1792
    bins = (
        440
        * 2
        ** (
            (
                np.arange(12, 120)[:, None]
                - 69
                + (
                    np.linspace(-0.15, 0.15, 5)
                    if fine
                    else np.repeat(np.arange(-1, 2) / 3.0, 5)
                    + np.tile(np.linspace(-0.15, 0.15, 5), 3)
                )
            )
            / 12
        )
        * n
        / 16000.0
    )
    bins = np.minimum(bins, n / 2 - 0.001)
    k = bins.astype(np.int32)
    frac = (bins - k).astype("f")
    y = np.pad(pcm.astype("f") / 32768, ((0, 0), (1792, 1792)))[:, offsets] * win
    spec = abs(rfft(y, n, axis=-1, workers=2))
    return (spec[:, :, k] * (1.0 - frac) + spec[:, :, k + 1] * frac).max(-1)


def make():
    src = np.load(root / "patch-wave.npy", mmap_mode="r")
    target = np.lib.format.open_memmap(
        root / "keyboard.npy",
        mode="w+",
        dtype=np.float16,
        shape=(len(src), len(times), 2, 108),
    )
    t = time.time()
    for pos in range(0, len(src), 96):
        pcm = src[pos : pos + 96]
        target[pos : pos + len(pcm)] = np.stack(
            [analyse(pcm, 4096, 3584, True), analyse(pcm, 2048, 1536, False)], axis=2
        )
        if pos % 1920 == 0:
            print(pos, round(time.time() - t, 1), flush=True)
    target.flush()


if __name__ == "__main__" and not os.getenv("PACK"):
    make()


def pack(dest):
    import zlib, struct

    pcm = np.load(root / "keyboard.npy", mmap_mode="r")
    meta = np.load(root / "patch-meta.npy")
    programs = json.loads((root.parent / "bank" / "fretted.json").read_text())

    def unit(x):
        return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1.0e-8)

    data = bytearray(b"KBD1" + struct.pack("<I", len(programs)))
    weights = np.clip(2 ** ((np.arange(108) + 12 - 45) / 25), 0.47, 1.0)
    for i, row in enumerate(programs):
        indices = np.where(meta[:, 1] == i)[0]
        data += struct.pack("<I", len(indices) * 2)
        if not len(indices):
            continue
        probes = unit(pcm[indices].astype("f")[:, :, 0, :])
        front = np.mean(probes[:, 1:5, :], axis=1)
        body = np.mean(probes[:, 6:10, :], axis=1)
        for x in (front, body):
            d = unit(x**1.08 * weights)
            q = np.rint(np.clip(d, 0, 1) * 255).astype(np.uint8)
            for m, h in zip(meta[indices], q):
                data += bytes([int(m[2])]) + h.tobytes()
    packed = zlib.compress(data, 9)
    dest.write_bytes(packed)
    print(len(data), "=>", len(packed), "bytes")


if __name__ == "__main__":
    pack(Path(sys.argv[1]) if len(sys.argv) > 1 else root / "Keyboard.mtg")


def temporal(dest):
    # The waves are discarded. The comparison uses normalised energy
    # spectra at 14 reference instants across the attack and steady state.
    import zlib, struct

    pcm = np.load(root / "keyboard.npy", mmap_mode="r")
    meta = np.load(root / "patch-meta.npy")
    programs = json.loads((root.parent / "bank" / "fretted.json").read_text())
    output = bytearray(b"ART1" + struct.pack("<II", len(programs), len(times)))
    output += bytes(np.rint(times / 20).astype("B"))
    for j, row in enumerate(programs):
        ind = np.flatnonzero(meta[:, 1] == j)
        if not len(ind):
            output += struct.pack("<I", 0)
            continue
        data = pcm[ind].astype("f")[:, :, 0]
        scale = data.max((1, 2), keepdims=True).clip(min=1.0e-7)
        spectra = np.rint(255 * data / scale).astype("B")
        pairs = bytearray()
        for m, x in zip(meta[ind], spectra):
            pairs += bytes((int(m[2]), int(m[4]))) + x.tobytes()
        encoding = zlib.compress(pairs, 7)
        output += struct.pack("<I", len(encoding)) + encoding
    dest.write_bytes(output)
    print("Articulations:", len(output), "bytes")


if __name__ == "__main__":
    temporal(
        Path(sys.argv[1]).with_name("Articulation.mtg")
        if len(sys.argv) > 1
        else root / "Articulation.mtg"
    )
