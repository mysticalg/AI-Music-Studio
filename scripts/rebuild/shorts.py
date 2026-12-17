"""Measure short and medium playing responses through the bundled instruments."""

from patchbook import *

folder = root / "shots"
folder.mkdir(exist_ok=True)
book = json.load(open(patches / "book.json"))


def run(i):
    source = book[i]
    path = folder / f"{i:03d}.npz"
    if path.exists():
        return
    g = path.with_suffix(".aims")
    w = path.with_suffix(".wav")
    notes = []
    t = 48
    for duration, velocity in [(59, 109), (117, 79), (184, 119)]:
        for k in range(24, 92):
            notes.append([t, duration, k, velocity])
            t += 420
    ops = sound(source)[1]
    for act in ops:
        if act["op"] == "pattern":
            act.update(notes=notes, length=t)
        if act["op"] == "range":
            act["end"] = t
    if not g.exists():
        cli(exe, "create", "--ops", "-", "--out", g, "--bpm", 120, ops=ops)
    if not w.exists():
        cli(exe, "render", g, "--out", w, "--rate", 48000)
    audio, sr = sf.read(w, dtype="float32", always_2d=True)
    y = signal.resample_poly(audio.mean(1), 1, 3)
    where = 800 + np.arange(204) * 7000
    snip = y[where[:, None] + np.arange(5248)]
    gain = np.max(abs(snip), axis=-1)
    m = np.maximum(0.0001, gain[:, None])
    data = np.rint(snip * 32766.0 / m).astype("int16")
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez(f, x=data, p=gain, y=np.array(notes))
    tmp.replace(path)


if __name__ == "__main__":
    start = time.time()
    task = range(len(book))
    with ThreadPoolExecutor(int(os.getenv("JOBS", "2"))) as pool:
        for j, x in enumerate(pool.map(run, task)):
            if j in (0, 2, 7) or j % 10 == 9 or j + 1 == len(book):
                print(j + 1, len(task), round(time.time() - start, 1), flush=True)
