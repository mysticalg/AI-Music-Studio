from patchbook import *
from functools import lru_cache

books = json.load(open(patches / "book.json"))


def unit(x):
    return x / np.sqrt((x * x).sum(-1, keepdims=True) + 1.0e-9)


def soundcard(i):
    with np.load(patches / f"{i:03}.npz") as b:
        w = b["wave"].astype("f")
    return w[np.arange(68)[:, None] * 7600 + 400 + np.arange(6300)] / 32768


@lru_cache(maxsize=4)
def listen(file):
    y, sr = sf.read(file, always_2d=True, dtype="float32")
    return signal.resample_poly(y, 16000, sr, axis=0).T


def capture(x, at, n=6300):
    if x.ndim == 1:
        x = x[None, :]
    z = np.pad(x, ((0, 0), (0, n + 1)))
    x = z[:, np.array(at).astype(int)[:, None] + np.arange(n)[None, :]]
    return x.mean(0)


from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict

directory = root / "responses"
directory.mkdir(exist_ok=True)


def handle(i):
    note = []
    path = directory / f"{i:03d}.npz"
    if path.exists():
        return
    if i < 276:
        row = factory[i]
        if row["id"] in ["AI Drum Machine", "AI 808 Machine", "AI VEC1 Drum Pads"]:
            return
        p = root / "bank" / f"{i:03d}.wav"
        s, sr = sf.read(p, dtype="float32", always_2d=True)
        y = signal.resample_poly(s.mean(1), 16000, sr)
        j = np.array([int(round(n[0] * 16000.0 / 960)) for n in row["notes"]])
        note = np.array([[n[2], n[3], i] for n in row["notes"]])
        wave = capture(y, j, n=5600)
    else:
        r = books[i - 276]
        wave = soundcard(i - 276)[:, :5600]
        note = np.array([[24 + j, 101, i] for j in range(68)])
    power = np.max(abs(wave), axis=-1, keepdims=True)
    z = np.rint(wave * 32766.0 / np.maximum(1e-4, power)).astype(np.int16)
    with path.with_suffix(".tmp").open("wb") as f:
        np.savez(f, x=z, y=note, p=power)
    path.with_suffix(".tmp").replace(path)


def corpus(ids=None):
    ids = ids if ids is not None else list(range(276 + len(books)))
    w = []
    labels = []
    for i in ids:
        f = directory / f"{i:03d}.npz"
        if not f.exists():
            continue
        with np.load(f) as d:
            use = d["p"].ravel() > 0.00013
            w.append(d["x"][use])
            labels.append(d["y"][use])
    return np.vstack(w), np.vstack(labels)


def title(i):
    return factory[i]["name"] if i < 276 else books[i - 276]["name"]


if __name__ == "__main__":
    order = (
        list(range(239, 276)) + list(range(276, 276 + len(books))) + list(range(239))
    )
    t = time.time()
    with ThreadPoolExecutor(int(os.getenv("JOBS", "2"))) as pool:
        for i, z in enumerate(pool.map(handle, order)):
            if i % 30 == 29 or i == 0:
                print(i + 1, len(order), round(time.time() - t, 2), flush=True)
