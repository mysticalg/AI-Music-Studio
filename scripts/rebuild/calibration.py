"""Render repeatable key, velocity and gate probes with the offline CLI."""

from workspace import cache as root, here, host
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json, os, subprocess, time

bank = root / "bank"


def roster():
    rows = json.loads((here / "factory.json").read_text())
    for i, row in enumerate(rows):
        assert row["number"] == i
        notes = []
        for gate, v, keys in row.pop("probes"):
            for k in keys:
                notes.append([24 + len(notes) * row["stride"], gate, k, v])
        row["notes"] = notes
    return rows


def cli(exe, *args, ops=None):
    env = os.environ.copy()
    env["MUTAGEN_PAD_LIBRARY"] = str(root / "empty-pads")
    if Path(env["MUTAGEN_PAD_LIBRARY"]).exists():
        raise ValueError("Use a cache without an empty-pads folder")
    cmd = [str(exe), "--json", *map(str, args)]
    r = subprocess.run(
        cmd,
        env=env,
        input=json.dumps(ops).encode() if ops else None,
        capture_output=True,
        timeout=900,
    )
    if r.returncode:
        raise RuntimeError((args, r.returncode, r.stdout[:300], r.stderr[:200]))
    return json.loads(r.stdout)["data"]


def render(row):
    i = row["number"]
    inst = row["id"]
    program = row["program"]
    name = row["name"]
    path = bank / f"{i:03d}.aims"
    wav = path.with_suffix(".wav")
    if wav.exists():
        return
    total = row["stride"] * len(row["notes"])
    tr = dict(op="track", name="profile", instrument=inst, preset=program)
    ops = [tr]
    if inst == "AI VEC1 Drum Pads":
        del tr["preset"]
        ops.append(
            dict(
                op="params",
                track=0,
                values=row.get("settings", {"Drum Kit": program * 10}),
            )
        )
    elif row.get("settings"):
        ops.append(dict(op="params", track=0, values=row["settings"]))
    ops.extend(
        [
            dict(op="mix", track=0, volume=0.60),
            dict(
                op="pattern",
                id="probe",
                track=0,
                start=0,
                length=total,
                notes=row["notes"],
            ),
            dict(op="range", start=0, end=total),
            dict(op="master", volume=1.0, ceiling_db=-0.2),
        ]
    )

    if not path.exists():
        cli(host(), "create", "--out", path, "--ops", "-", "--bpm", 120, ops=ops)
    cli(host(), "render", path, "--out", wav, "--rate", 48000)
    print(i, inst, name, flush=True)


if __name__ == "__main__":
    bank.mkdir(exist_ok=True)
    rows = roster()
    for title, limit in [("index", 188), ("complete", 276), ("fretted", 281)]:
        (bank / (title + ".json")).write_text(json.dumps(rows[:limit]))
    with ThreadPoolExecutor(int(os.getenv("JOBS", "2"))) as pool:
        list(pool.map(render, rows))
