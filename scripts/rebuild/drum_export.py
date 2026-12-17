"""Fourier fingerprints of individual configured factory strokes.
Do not include samples from a local library. Use only kitbook.library().
"""

from kitbook import *
import struct
from scipy import fft


def export(target):
    rows, tags, wave = library()
    assert all(
        178 <= r["program"] <= 203 and r["program"] not in [180, 187] for r in rows
    )
    assert not any(k.endswith(" Library") for r in rows for k in r["values"])
    n = 2048
    bins = 922
    s = wave[:, :1152].mean(2)
    s[:, :56] = 0
    s[:, -128:] *= np.linspace(1, 0, 128)
    x = fft.rfft(s, n)[:, :bins]
    x[:, 0] = 0
    take = tags[:, 2] == 104
    register = {}
    for j, (i, k, v) in enumerate(tags):
        if (i, k) not in register:
            register[(i, k)] = j
            take[j] = True
        else:
            b = s[register[i, k]]
            cover = np.dot(b, s[j]) / max(
                1e-12, np.linalg.norm(b) * np.linalg.norm(s[j])
            )
            take[j] = cover < 0.83
    with Path(target).open("wb") as f:
        f.write(struct.pack("<4s3i", b"PAD1", len(rows), take.sum(), bins))
        for row in rows:
            meta = json.dumps(
                {k: row[k] for k in ("program", "name", "values", "fx")},
                separators=(",", ":"),
            ).encode()
            f.write(struct.pack("<i", len(meta)))
            f.write(meta)
        for j in np.flatnonzero(take):
            u = abs(x[j])
            peak = u.max()
            z = x[j] / np.maximum(peak * 0.013 + u, 1.0e-12) ** 0.35
            scale = np.max(abs(z))
            code = np.rint(np.column_stack([z.real, z.imag]) * 125 / scale).astype(
                "int8"
            )
            # Energy of the measured linear response at the probe velocity.
            f.write(struct.pack("<HBBf", *tags[j], float(peak)))
            f.write(code.tobytes())
        print(
            "Kits",
            len(rows),
            "strokes",
            len(set(map(tuple, tags[:, :2]))),
            "signatures",
            take.sum(),
            "bytes",
            f.tell(),
        )


if __name__ == "__main__":
    export(sys.argv[1])
