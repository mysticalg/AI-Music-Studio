"""Measure configured factory drum sounds through their own editable racks.
Only panel settings and FX are extracted, never MIDI or recorded music.
"""

from patchbook import (
    cli,
    ThreadPoolExecutor,
    root,
    Path,
    factory,
    catalog,
    repo,
    project,
    json,
    os,
    np,
    sf,
    signal,
)
import sys, hashlib

folder = root / "kitbook"
folder.mkdir(exist_ok=True)
host = os.environ.get("MUTAGEN_CLI")
inst = "AI VEC1 Drum Pads"
titles = [
    "Bassdrum C",
    "Bassdrum C#",
    "Snare D",
    "Snare D#",
    "Clap E",
    "Clap F",
    "Closed HH",
    "Open HH",
    "Ride",
    "Crash",
    "Rev Crash",
    "Perc",
    "FX",
    "Fills",
    "Breaks",
    "303 Acid",
    "Long Bass",
    "Offbeat",
    "Loops",
    "Multis",
    "Sounds",
    "Special",
    "Vinyl FX",
]


def settings(values, name):
    keys = {
        e["name"] for e in catalog[name]["params"] if not e["name"].endswith(" Library")
    }
    skip = {"Preset", "Program", "Automation Bypass", "Bypass", "Studio Bypass"}
    return {
        k: round(v, 6)
        for k, v in values.items()
        if k in keys - skip
        and type(v) in (int, float)
        and 0 <= v <= 100
        and not k.startswith("MIDI CC")
    }


# A configured drum rack often inherits the panel settings of another
# player. Restrict specialised presets to the pieces they describe or a
# single kick will also win the claps and cymbals on the same kit.
def pieces(name, keys):
    words = name.lower().replace("/", " ").replace("&", " ").replace("-", " ").split()
    family = {
        "kick": [36, 37],
        "kicks": [36, 37],
        "beater": [36, 37, 47],
        "snare": [38, 39],
        "snares": [38, 39, 40],
        "air": [40],
        "backbeat": [38, 39, 40],
        "wires": [38, 39],
        "clap": [40, 41],
        "claps": [40, 41],
        "handclap": [40, 41],
        "hat": [42, 43, 46, 47],
        "hats": [42, 43, 46, 47],
        "cymbals": [42, 43, 44, 45, 46, 47],
        "shaker": [42, 43, 44, 46, 47],
        "ride": [42, 43, 44, 45, 46],
        "bell": [48],
        "tom": [49, 50, 51, 52],
        "toms": [49, 50, 51, 52],
        "quinto": [55, 56, 57, 58],
        "conga": [55, 56, 57, 58],
        "triangle": [58],
        "rim": [38, 39, 40, 41],
        "splash": [42, 43, 44, 45, 46],
        "skates": [42, 43, 44, 46, 47],
        "crash": [45, 46],
        "choke": [42, 43, 45, 46],
        "smack": [38, 39, 40],
        "drag": [38, 39, 40],
        "tambourine": [42, 43, 45, 46, 47],
        "cabasa": [42, 45, 46, 47],
        "open": [42, 43, 45, 46, 47],
    }
    selected = {note for token in words for note in family.get(token, [])}
    if "clap" in words and "backbeat" in words:
        selected = {40, 41}
    return sorted(selected.intersection(keys)) or keys


def configure():
    rows = []
    seen = set()
    for source in sorted((repo / "docs" / "projects").glob("*.aims")):
        for track in project(source)["tracks"]:
            if track["instrument"] != inst:
                continue
            d = track.get("vsti_parameters") or {}
            bank = round(d.get("Drum Kit", 0) * 0.1)
            if bank in [0, 3, 10]:
                continue
            if any(k.endswith(" Library") and v > 0 for k, v in d.items()):
                continue
            prog = (
                202
                if d.get("Live Room", 0) > 50
                else 203
                if d.get("Linn Mix", 0) > 50 and bank == 8
                else 177 + bank
            )
            pars = settings(d, inst)
            chain = []
            if not track.get("vst_fx_bypassed", False):
                bypass = track.get("vst_fx_slot_bypassed") or []
                for j, name in enumerate(track.get("vst_fx_chain") or []):
                    if name not in catalog or (j < len(bypass) and bypass[j]):
                        continue
                    levels = settings(
                        (track.get("vst_fx_parameters") or {}).get(name, {}), name
                    )
                    chain.append(dict(id=name, values=levels))
            digest = hashlib.sha256(
                json.dumps([pars, chain], sort_keys=True).encode()
            ).hexdigest()
            if digest in seen:
                continue
            seen.add(digest)
            keys = [
                i
                for i, t in enumerate(titles, 36)
                if abs(d.get(t + " Tune", 50) - 50) > 0.005
                or d.get(t + " Sustain", 100) < 98
                or d.get(f"Linn {i} Variant", 0) > 1
            ]
            if not keys:
                keys = list(range(36, 49))
            title = " ".join(
                track["name"]
                .replace("|", " / ")
                .replace(" · ", " / ")
                .replace("•", " / ")
                .replace("—", "/")
                .split()
            )[:64]
            rows.append(
                dict(
                    program=prog,
                    keys=keys,
                    name=title,
                    values=pars,
                    fx=chain,
                    code=digest[:14],
                    index=len(rows),
                )
            )
    (folder / "settings.json").write_text(json.dumps(rows, indent=2))
    return rows


def record(row):
    path = folder / (row["code"] + ".npz")
    if path.exists():
        return
    gap = 872
    proj = path.with_suffix(".aims")
    wav = path.with_suffix(".wav")
    strokes = [
        [gap * j + 72, 196, k, v]
        for j, (k, v) in enumerate((k, v) for v in [104, 75] for k in row["keys"])
    ]
    end = gap * len(strokes)
    ops = [
        dict(op="track", instrument=inst, name="Calibration"),
        dict(op="params", track=0, values=row["values"]),
        dict(op="mix", track=0, volume=0.41),
        dict(op="pattern", id="measure", track=0, start=0, length=end, notes=strokes),
        dict(op="range", start=0, end=end),
        dict(op="master", volume=0.85, ceiling_db=-0.5),
    ]
    if row["fx"]:
        ops.append(dict(op="fx", track=0, chain=row["fx"]))
    try:
        if not proj.exists():
            cli(host, "create", "--ops", "-", "--bpm", 120, "--out", proj, ops=ops)
        if not wav.exists():
            cli(host, "render", proj, "--out", wav, "--rate", 48000)
        s, sr = sf.read(wav, dtype="f", always_2d=True)
        assert sr == 48000
        x = signal.resample_poly(s, 1, 3, axis=0)
        q = np.stack(
            [
                x[round(t * (16000 / 960.0)) - 64 : round(t * (16000 / 960.0)) + 5376]
                for t, *_ in strokes
            ]
        )
        np.savez(
            path, wave=q, key=[s[2] for s in strokes], velocity=[s[3] for s in strokes]
        )
        print(
            row["index"],
            row["name"],
            row["program"],
            len(strokes),
            round(float(abs(q).max()), 3),
            flush=True,
        )
    except Exception as e:
        raise RuntimeError(f"Cannot measure drum patch {row['index']}") from e


def library():
    rows = json.loads((folder / "settings.json").read_text())
    labels = []
    wave = []
    for row in rows:
        with np.load(folder / (row["code"] + ".npz")) as m:
            for k, v, x in zip(m["key"], m["velocity"], m["wave"]):
                if (
                    k not in pieces(row["name"], row["keys"])
                    or np.abs(x).max() < 0.0004
                ):
                    continue
                labels.append((row["index"], k, v))
                wave.append(x)
    return rows, np.array(labels), np.array(wave)


if __name__ == "__main__":
    rows = configure()
    print(len(rows), sum(len(r["keys"]) for r in rows), flush=True)
    if "measure" in sys.argv:
        with ThreadPoolExecutor(3) as pool:
            list(pool.map(record, rows))
