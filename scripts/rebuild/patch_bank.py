"""Reproducible factory calibration data for instrument / program recognition."""

from pathlib import Path
import json, sys, numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly
from workspace import analysis as root

bank = root.parent / "bank"


def prepare():
    programs = json.loads((bank / "fretted.json").read_text())
    names = list(dict.fromkeys(a["id"] for a in programs))
    names = names[:16] + names[19:] + names[16:19]
    pcm = []
    meta = []
    for i, row in enumerate(programs):
        part = names.index(row["id"])
        if part >= len(names) - 3:
            continue
        sr, y = wavfile.read(bank / f"{i:03d}.wav")
        w = resample_poly(y.astype("f").mean(1) / 2147483648, 16000, sr)
        for start, gate, key, v in row["notes"]:
            k = round(start / 960 * 16000)
            a = w[k : k + 16000]
            if len(a) != 16000:
                continue
            peak = np.max(abs(a))
            if peak < 0.0001:
                continue
            pcm.append(np.rint(a * 32766.0 / peak).astype(np.int16))
            meta.append((part, i, key, gate / 19.2, v))
    train = np.stack(pcm)
    np.save(root / "patch-wave.npy", train)
    np.save(root / "patch-meta.npy", np.asarray(meta, dtype="f"))
    print(
        "Keys", len(train), "patches", len(programs), "instruments", names, flush=True
    )


if __name__ == "__main__":
    prepare()
