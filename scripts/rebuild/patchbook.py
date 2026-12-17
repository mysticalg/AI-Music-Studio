"""Build editable tone patches from published bundled Mutagen project settings.
Use only numeric controls and insert recipes. Never use notes or automation,
opaque plugin state, private pad slots, sampled audio or song measurements.
"""

from calibration import root, cli, here, ThreadPoolExecutor
from workspace import repo, host
from pathlib import Path
import json, os, sys, time
import numpy as np
import soundfile as sf
from scipy import signal

catalog = {
    k: dict(presets=range(count), params=[dict(name=x) for x in names])
    for k, (count, names) in json.loads((here / "parameters.json").read_text()).items()
}


def project(file):
    return json.loads(file.read_text(encoding="utf-8-sig"))["project"]


import re, hashlib

patches = root / "patches"
patches.mkdir(exist_ok=True)
exe = host() if "MUTAGEN_CLI" in os.environ else None
factory = json.loads((root / "bank" / "complete.json").read_text())


def keyify(s):
    return re.sub(r"[^a-z0-9]", "", s.lower())


def collect():
    answers = []
    seen = set()
    for path in sorted((repo / "docs" / "projects").glob("*.aims")):
        for v in project(path)["tracks"]:
            inst = v["instrument"]
            if (
                inst not in catalog
                or not v.get("vsti_parameters")
                or any(t in inst for t in ["Drum", "808 Machine"])
            ):
                continue

            def values(data, kind):
                names = set(e["name"] for e in catalog[kind]["params"]) - {
                    "Preset",
                    "Bypass",
                    "Program",
                    "Studio Bypass",
                    "Automation Bypass",
                }
                return {
                    k: round(float(a), 5)
                    for k, a in data.items()
                    if k in names
                    and not k.startswith("MIDI CC ")
                    and not k.endswith(" Library")
                    and (isinstance(a, (float, int)) and 0 <= a <= 100)
                }

            data = v["vsti_parameters"]
            settings = values(data, inst)
            if len(settings) < 2:
                continue
            title = (
                v["name"]
                .replace("|", " / ")
                .replace(" · ", " / ")
                .replace("•", " / ")
                .replace("—", "/")
                .strip()
            )
            title = " ".join(title.split()).replace("  ", " ")
            if len(title) > 64:
                title = title[:64]
            bank = [p for p in factory if p["id"] == inst and p["number"] < 188]
            count = len(catalog[inst]["presets"])
            pick = min(
                count - 1, max(0, round(data.get("Preset", 0.0) * 0.01 * (count - 1)))
            )
            # If a parameter is already represented by a stock program, use
            # its starting state. Stored panel values may refine the patch.
            preset = next((p for p in bank if keyify(p["name"]) == keyify(title)), None)
            if preset and "Preset" not in data:
                pick = preset["program"]
            base = next(
                (p["number"] for p in bank if p["program"] == pick), bank[0]["number"]
            )
            chain = []
            if not v.get("vst_fx_bypassed", False):
                bypass = v.get("vst_fx_slot_bypassed") or []
                for j, name in enumerate(v.get("vst_fx_chain") or []):
                    if name not in catalog or (j < len(bypass) and bypass[j]):
                        continue
                    pars = (v.get("vst_fx_parameters") or {}).get(name, {})
                    chain.append(dict(id=name, values=values(pars, name)))
            key = json.dumps([base, settings, chain], sort_keys=True)
            if key in seen:
                continue
            seen.add(key)
            answers.append(
                dict(
                    id=inst,
                    name=title,
                    base=base,
                    program=pick,
                    settings=settings,
                    fx=chain,
                    index=len(answers),
                )
            )
    (patches / "book.json").write_text(json.dumps(answers, indent=2))
    return answers


def sound(code, keys=None, fx=True, stretch=456, velocity=101):
    if keys is None:
        keys = list(range(24, 92))
    notes = [
        [24 + stretch * i, int(round(stretch * 0.64)), k, velocity]
        for i, k in enumerate(keys)
    ]
    n = len(notes) * stretch
    ops = [
        dict(op="track", name="Probe", instrument=code["id"], preset=code["program"]),
        dict(op="params", track=0, values=code["settings"]),
        dict(op="mix", track=0, volume=0.45),
        dict(op="pattern", track=0, id="source", start=0, length=n, notes=notes),
        dict(op="range", start=0, end=n),
        dict(op="master", volume=0.96, ceiling_db=-0.7),
    ]
    if fx and code["fx"]:
        ops.append(dict(op="fx", track=0, chain=code["fx"]))
    return n, ops


def render(code):
    name = f"{code['index']:03d}"
    f = patches / (name + ".npz")
    if f.exists():
        return
    g = f.with_suffix(".aims")
    w = f.with_suffix(".wav")
    try:
        n, ops = sound(code)
        if not g.exists():
            cli(exe, "create", "--ops", "-", "--out", g, "--bpm", 120, ops=ops)
        if not w.exists():
            cli(exe, "render", g, "--out", w, "--rate", 48000)
        audio, sr = sf.read(w, dtype="float32", always_2d=True)
        y = signal.resample_poly(audio.mean(1), 1, 3)
        peak = float(abs(y).max())
        if peak < 0.0003:
            print("quiet", name, code["name"], peak, flush=True)
        z = np.rint(y * (32762.0 / max(0.0001, peak))).astype("int16")
        with f.with_suffix(".tmp").open("wb") as h:
            np.savez(h, wave=z, peak=peak)
        f.with_suffix(".tmp").replace(f)
    except Exception as e:
        raise RuntimeError(f"Cannot measure patch {name}") from e


if __name__ == "__main__":
    a = collect()
    print(
        len(a),
        {k: sum(p["id"] == k for p in a) for k in set(x["id"] for x in a)},
        flush=True,
    )
    if "probe" in sys.argv:
        t = time.time()
        with ThreadPoolExecutor(int(os.getenv("JOBS", "2"))) as pool:
            for j, v in enumerate(pool.map(render, a)):
                if j % 10 == 0:
                    print(j, len(a), round(time.time() - t, 1), flush=True)
