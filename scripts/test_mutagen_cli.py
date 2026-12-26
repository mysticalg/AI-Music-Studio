"""End-to-end CLI contract and native audio checks. Only uses the bundled studio."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import wave


class Studio(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="Mutagen CLI ")
        self.addCleanup(temp.cleanup)
        self.cwd = Path(temp.name)

    def cli(self, *args, ops=None, code=0):
        stdin = ops if isinstance(ops, str) else json.dumps(ops)
        p = subprocess.run([EXE, "--json", *map(str, args)], cwd=self.cwd,
                           input=stdin.encode(), capture_output=True, timeout=120)
        self.assertEqual(p.returncode, code, (args, p.stdout[:600], p.stderr[:600]))
        self.stderr = p.stderr.decode("utf8", errors="replace")
        result = json.loads(p.stdout)
        self.assertEqual(result["schema"], 1)
        self.assertEqual(result["ok"], code == 0)
        if code:
            self.assertEqual(result["error"]["code"], code)
            self.assertTrue(result["error"]["message"])
            return result["error"]["message"]
        return result["data"]

    def create(self, name="test.aims", preset=2):
        return self.cli("create", "--out", name, "--ops", "-", ops=[
            dict(op="track", name="Guitare été", instrument="AI Clean Guitar", preset=preset),
            dict(op="pattern", track=0, id="A", notes=[[0, 1480, 55, 100]])])

    def pcm(self, name):
        with wave.open(str(self.cwd / name)) as audio:
            self.assertEqual(audio.getnchannels(), 2)
            self.assertEqual(audio.getsampwidth(), 3)
            return audio.readframes(audio.getnframes())

    def test_import_blocks_keep_note_tails_and_silence(self):
        # 3/4, a late entrance, a downbeat pickup held into the next
        # phrase, a completely empty phrase and a partial last bar.
        span = 4 * 3 * 480
        end = 3 * span + 620
        self.cli("create", "--ops", "-", "--out", "legacy.aims", ops=[
            dict(op="tempo", bpm=120, numerator=3),
            dict(op="track", instrument="AI Piano"),
            dict(op="pattern", track=0, id="import-0-1", start=230, length=span + 140,
                 notes=[[0, 180, 65, 110], [span - 245, 385, 60, 88]]),
            dict(op="pattern", track=0, id="import-0-2", start=span + 410, length=760,
                 notes=[[0, 740, 64, 76]]),
            dict(op="pattern", track=0, id="import-0-3", start=end - 75, length=75,
                 notes=[[0, 75, 62, 68]]),
            dict(op="automation", track=0, target="volume", points=[[0, .65], [span + 49, .82]]),
            dict(op="track", instrument="AI Bass Synth"),
            dict(op="pattern", track=1, id="import-1-1", name="Keep this take", start=143,
                 length=1080, notes=[[0, 900, 43, 82]]),
            dict(op="track", instrument="AI Piano"),
            dict(op="pattern", track=2, id="import-2-1", start=87, length=1080, notes=[[0, 120, 74, 104]]),
            dict(op="place", track=2, id="import-2-1", start=span + 87),
            dict(op="range", start=0, end=end)])

        for a, b in (("legacy", "aligned"), ("aligned", "again")):
            result = self.cli("edit", a+".aims", "--ops", "-", "--out", b+".aims",
                              ops=[dict(op="align_imports")])
            self.assertEqual(result["warnings"], [])
        def read(name):
            return json.loads((self.cwd / (name + ".aims")).read_text(encoding="utf-8-sig"))["project"]
        before, after, again = map(read, ("legacy", "aligned", "again"))
        for key in ("midi_patterns", "midi_sections"):
            self.assertEqual(after[key], again[key])
        for old, new in zip(before["tracks"], after["tracks"]):
            self.assertEqual(old["notes"], new["notes"])
            self.assertEqual(old["automation_lanes"], new["automation_lanes"])
        sections = after["midi_sections"]
        self.assertEqual(after["right_locator_tick"], end)
        self.assertEqual([(s["start_tick"], s["length_ticks"]) for s in sections if s["track_index"] == 0],
                         [(0, span), (span, span), (3 * span, 620)])
        self.assertEqual([s for s in sections if s["track_index"] != 0],
                         [s for s in before["midi_sections"] if s["track_index"] != 0])
        first = next(p for p in after["midi_patterns"] if p["id"] == "import-0-1")
        self.assertEqual(first["name"], "Bars 1–4")
        self.assertTrue(first["allow_note_tails"])
        self.assertEqual(first["notes"][1]["duration_tick"], 385)
        for name in ("legacy", "aligned"):
            self.cli("render", name+".aims", "--out", name+".wav", "--check-signal")
        self.assertEqual(self.pcm("legacy.wav"), self.pcm("aligned.wav"))

    def test_import_clip_boundaries(self):
        span = 4 * 1920
        # The default editing contract still rejects an accidental overhang.
        track = dict(op="track", instrument="AI Piano")
        block = dict(op="pattern", track=0, id="A", length=span, notes=[[span - 5, 90, 62, 80]])
        def create(b, code):
            self.cli("create", "--ops", "-", "--dry-run", ops=[track, b], code=code)
        create(block, 4)
        create(dict(block, allow_note_tails=True), 0)
        create(dict(block, allow_note_tails=True, notes=[[span, 90, 62, 80]]), 4)
        self.cli("create", "--ops", "-", "--out", "pickup.aims", ops=[
            track, dict(block, id="import-0-1", length=span + 12, notes=[[span + 1, 11, 62, 80]]),
            dict(op="range", start=0, end=span + 12), dict(op="align_imports")])
        p = self.cli("inspect", "pickup.aims", "--raw")["project"]
        self.assertEqual(len(p["midi_sections"]), 1)
        self.assertEqual(p["midi_sections"][0]["start_tick"], 0)
        self.assertEqual(p["midi_sections"][0]["length_ticks"], span + 12)
        self.assertEqual(p["tracks"][0]["notes"][0]["start_tick"], span + 1)

    def test_import_meter_and_phrase_end(self):
        # Six waltz bars at a fractional BPM. Keep the rolled downbeats,
        # group four bars plus two, and honour an explicit alternate tempo.
        bpm, bar = 117.5, 3 * 480
        end = 6 * bar
        notes = []
        for i, bass in enumerate((38, 43, 36, 41, 34, 37)):
            start = i * bar
            key = bass + 24
            notes.extend([[start + 17, 382, bass, 94], [start + 19, 318, key, 80],
                          [start + 28, 361, key + 7, 90], [start + 498, 171, key + 2, 93],
                          [start + 734, 164, key + 7, 71], [start + 978, 171, key + 4, 93],
                          [start + 1214, 164, key + 5, 71]])
        self.cli("create", "--ops", "-", "--out", "waltz.aims", ops=[
            dict(op="tempo", numerator=3, bpm=118, points=[[0, bpm], [end, bpm]]),
            dict(op="track", instrument="AI Piano", preset=0),
            dict(op="pattern", track=0, id="A", notes=notes, length=end),
            dict(op="range", start=0, end=end)])
        self.cli("render", "waltz.aims", "--out", "input.wav", "--check-signal")
        opts = ["rebuild", "input.wav", "--source", "solo", "--separation", "off", "--quick"]
        meta = self.cli(*opts, "--out", "rebuilt.aims")
        self.assertEqual(meta["time_signature"], "3/4")
        self.assertAlmostEqual(meta["estimated_bpm"], bpm, places=2)
        doc = self.cli("inspect", "rebuilt.aims", "--raw")["project"]
        self.assertEqual(doc["right_locator_tick"], end)
        self.assertEqual([(s["start_tick"], s["length_ticks"]) for s in doc["midi_sections"]],
                         [(0, 4 * bar), (4 * bar, 2 * bar)])
        self.assertGreater(doc["tracks"][0]["notes"][0]["start_tick"], 0)
        forced = self.cli(*opts, "--bpm", "113.25", "--dry-run")
        self.assertEqual(forced["estimated_bpm"], 113.25)

    def test_moving_lead_and_noise(self):
        # A repeating break, two independent pitched parts, stereo motion
        # and bursts of noise. Neither the source nor the stems are MIDI.
        import math
        import random
        import struct
        rng = random.Random(605)
        rate = 24000
        tracks = {name: bytearray() for name in ("drums", "other", "mix")}
        phase = 0.
        for i in range(6 * rate):
            time = i / rate
            beat = int(time * 8)
            t = time - beat / 8
            n = 2 * rng.random() - 1
            kit = .055 * n * math.exp(-55*t)
            if beat % 8 in (0, 3, 6):
                kit += .34 * math.sin(math.tau * (55*t + 2.1*(1-math.exp(-70*t)))) * math.exp(-20*t)
            if beat % 8 in (2, 5):
                kit += .19 * n * math.exp(-28*t)
            freq = (330, 392, 523, 294, 330, 659, 622, 392)[beat // 2 % 8]
            phase += math.tau * freq * (1 + .041 * math.sin(33*time)) / rate
            u = time % .25
            env = min(1, 190*u) * math.exp(-6*u)
            tone = env * (.18 * math.sin(phase) + .12 * math.sin(phase*2) +
                          .11 * math.sin(phase*3) * math.cos(24*time))
            tone += .092 * math.sin(2*math.pi*233*time) * (1 + math.cos(13*time)) * .5
            pan = .54 * math.sin(8*time)
            air = .055 * math.exp(-9*(time % .5)) * (2*rng.random()-1)
            l, r = tone * (1-pan) + air, tone * (1+pan) + air
            for name, left, right in (("drums", kit, kit), ("other", l, r), ("mix", l+kit, r+kit)):
                tracks[name].extend(struct.pack("<hh", round(31500*left), round(31500*right)))
        parts = self.cwd / "parts"
        parts.mkdir()
        for name, pcm in tracks.items():
            path = (self.cwd if name == "mix" else parts) / (name + ".wav")
            with wave.open(str(path), "wb") as f:
                f.setparams((2, 2, rate, 0, "NONE", ""))
                f.writeframes(pcm)
        result = self.cli("rebuild", "mix.wav", "--stem-folder", parts, "--bpm", 120,
                          "--skip-vocals", "--out", "lead.aims")
        self.assertTrue(any(p.get("texture_selected") for p in result["source_parts"]),
                        result["source_parts"])
        for item in result["instrument_matches"]:
            if item["stem"] == "other":
                self.assertEqual(item["instrument"], "AI Lead Synth")
                search = item["spectral_search"]
                self.assertLess(search["after_loss"], search["before_loss"])
        doc = self.cli("inspect", "lead.aims", "--raw")["project"]
        self.assertFalse(doc.get("sample_assets") or doc.get("sample_clips"))
        leads = [tr for tr in doc["tracks"] if tr["instrument"] == "AI Lead Synth"]
        self.assertIn("AI VEC1 Drum Pads", [tr["instrument"] for tr in doc["tracks"]])
        self.assertTrue(all(tr["notes"] and not tr.get("rendered_audio_path") for tr in leads))
        self.assertGreaterEqual(len(leads), 2)
        targets = {lane["target"] for tr in leads for lane in tr["automation_lanes"] if len(lane["points"]) > 2}
        for name in ("Pitch Offset", "Lead Expression", "Lead Pan", "Match Partial 1"):
            self.assertIn("vsti_parameter:" + name, targets)
        self.assertTrue(any(k.startswith("vsti_parameter:Texture ") for k in targets))
        self.cli("validate", "lead.aims")
        for out in ("lead.wav", "again.wav"):
            self.cli("render", "lead.aims", "--out", out, "--check-signal")
        self.assertEqual(self.pcm("lead.wav"), self.pcm("again.wav"))

    def test_quiet_bass_and_kick_leakage(self):
        # The bass stem contains a quiet copy of the kick in both cases.
        # Sparse notes should survive on their own editable channel.
        import array
        import math
        parts = self.cwd / "parts"
        parts.mkdir()
        rate = 16000
        starts = (1.15, 2.65, 4.65, 6.65)
        pitches = (26, 28, 29, 26)
        for pitched in (True, False):
            signals = [array.array("h") for _ in range(4)]
            for i in range(8 * rate):
                t = i / rate
                u = t % .5
                drum = .5 * math.sin(math.tau * (53*u + 1.75*(1-math.exp(-103*u)))) * math.exp(-19*u)
                keys = sum(.13 * math.sin(math.tau*f*t) * math.exp(-3*((t+dt) % 2))
                           for f, dt in ((311, .8), (770, 0), (233, 0)))
                bass = .071 * drum
                if pitched:
                    for start, key in zip(starts, pitches):
                        d = t - start
                        if 0 <= d < .105:
                            hz = 440 * 2**((key-69)/12)
                            bass += .056 * math.sin(math.tau*hz*d) * min(1, 60*d, 60*(.105-d))
                for samples, v in zip(signals, (drum, keys, bass, bass+drum+keys)):
                    samples.append(round(32767*v))
            for samples, path in zip(signals, (parts / "drums.wav", parts / "other.wav",
                                               parts / "bass.wav", self.cwd / "mix.wav")):
                if sys.byteorder == "big":
                    samples.byteswap()
                with wave.open(str(path), "wb") as writer:
                    writer.setparams((1, 2, rate, 0, "NONE", ""))
                    writer.writeframes(samples.tobytes())
            project = "sparse.aims" if pitched else "leak.aims"
            result = self.cli("rebuild", "mix.wav", "--quick", "--stem-folder", parts,
                              "--bpm", 120, "--out", project)
            lines = [m for m in result["instrument_matches"] if m["stem"] == "bass"]
            if not pitched:
                self.assertFalse(lines)
                continue
            self.assertEqual(len(lines), 1)
            self.assertTrue(any(s.get("recovered_bass") for s in result["source_parts"]))
            self.assertEqual(lines[0]["instrument"], "AI Bass Synth")
            doc = self.cli("inspect", project, "--raw")["project"]
            notes = doc["tracks"][lines[0]["track"]]["notes"]
            self.assertEqual([n["pitch"] for n in notes], list(pitches))
            for note, start in zip(notes, starts):
                self.assertLess(abs(note["start_tick"]/960 - start), .025)
                self.assertTrue(60 < note["duration_tick"] < 150)
            self.cli("render", project, "--track", lines[0]["track"], "--check-signal", "--out", "bass.wav")

    def test_rebuild_kick_tail_with_layered_attack(self):
        # The pitched tail should survive a click and a second, faster
        # pitch drop which disturb the first few zero crossings.
        import array
        import math
        import os
        import random
        import statistics
        from unittest.mock import patch
        rate = 16000
        rng = random.Random(824)
        samples = array.array("h")
        for n in range(6 * rate):
            t = n / rate
            u = t % .5
            envelope = min(1, u * 700, max(0, (.241 - u) * 22))
            phase = 63 * u + 5.3 * (1 - math.exp(-u / .031))
            aux = 104 * u + 2.4 * (1 - math.exp(-76 * u))
            x = math.sin(math.tau * phase) + .28 * math.sin(math.tau * aux) * math.exp(-18 * u)
            drum = .54 * x * envelope * math.exp(-2 * u) + .27 * math.sin(19000 * u) * math.exp(-174 * u)
            hat = .18 * rng.uniform(-1, 1) * math.exp(-44 * (t % .25))
            snare = .28 * rng.uniform(-1, 1) * math.exp(-23 * ((t + .5) % 1))
            samples.append(int(30000 * max(-1, min(1, drum + hat + snare))))
        if sys.byteorder == "big":
            samples.byteswap()
        with wave.open(str(self.cwd / "beats.wav"), "wb") as writer:
            writer.setparams((1, 2, rate, 0, "NONE", ""))
            writer.writeframes(samples.tobytes())
        # A private sample can win the audition and hide a factory-kit regression.
        library = patch.dict(os.environ, MUTAGEN_PAD_LIBRARY=str(self.cwd / "empty"), MUTAGEN_VEC1_DIR="")
        library.start()
        self.addCleanup(library.stop)
        self.cli("rebuild", "beats.wav", "--separation", "off", "--out", "kit.aims")
        project = self.cli("inspect", "kit.aims", "--raw")["project"]
        self.assertFalse(project["sample_clips"])
        self.assertTrue(any(len(t["notes"]) >= 12 for t in project["tracks"]))
        self.cli("render", "kit.aims", "--rate", 48000, "--check-signal", "--out", "out.wav")
        pcm = self.pcm("out.wav")

        # Measure the fundamental in the actual render from 112 to
        # 208 ms after the onset. Keep a full cycle away from the hats.
        size = 384
        window = [math.sin(math.pi * i / size)**2 for i in range(size)]
        def peak(start, weights, high):
            a = round(48000 * start) * 6
            y = [w * int.from_bytes(pcm[j:j+3], "little", signed=True)
                 for w, j in zip(weights, range(a, a + len(weights) * 72, 72))]
            def power(hz):
                c = 2 * math.cos(math.tau * hz / 4000)
                u = v = 0.
                for x in y:
                    u, v = x + c*u - v, u
                return u*u + v*v - c*u*v
            return max(range(30, high), key=power)
        # A 36 ms window reveals the early sweep, which a longer
        # measurement can miss even with a correctly tuned tail.
        attack = [math.sin(math.pi * i / 144)**2 for i in range(144)]
        onset = [peak(i * .5 + .010, attack, 240) for i in range(12)]
        self.assertLessEqual(abs(statistics.median(onset) - 133), 10, onset)
        measured = [peak(i * .5 + .112, window, 115) for i in range(12)]
        self.assertLessEqual(abs(statistics.median(measured) - 63), 4, measured)

    def test_mix_checks_drum_accents(self):
        # A repeating kick over hats. Strong and soft snare hits alternate
        # on the same beats as both. The snare also has a pitched shell.
        import array
        import math
        import os
        import random
        from unittest.mock import patch
        rate = 16000
        rng = random.Random(873)
        samples = array.array("h")
        lo = hi = prev = 0.
        for n in range(rate * 9):
            t = n / rate
            u, v, s = t % .375, t % .1875, (t - .375) % .75
            kick = .56 * math.sin(math.tau * (62*u + 4.8*(1-math.exp(-34*u)))) * math.exp(-10*u)
            noise = rng.uniform(-1, 1)
            hat = .19 * (noise - hi) * math.exp(-59*v)
            hi = noise
            lo = .6*lo + .4*noise
            wire = lo - prev
            prev = .36*prev + .64*lo
            snare = 1.6 * wire * math.exp(-15*s) * (.72 if int(t/.75) % 2 else 1)
            shell = .17 * math.sin(math.tau * 204*s) * math.exp(-32*s)
            samples.append(int(30500 * max(-1, min(1, kick + hat + snare + shell))))
        if sys.byteorder == "big":
            samples.byteswap()
        with wave.open(str(self.cwd / "accent.wav"), "wb") as fp:
            fp.setparams((1, 2, rate, 0, "NONE", ""))
            fp.writeframes(samples.tobytes())
        with patch.dict(os.environ, MUTAGEN_PAD_LIBRARY=str(self.cwd / "empty")):
            result = self.cli("rebuild", "accent.wav", "--separation", "off", "--out", "accent.aims", "--progress")
            import re
            stages = self.stderr
            portions = [float(x) for x in re.findall(r"\d+\.\d+s ([\d.]+)% ", stages)]
            self.assertEqual(portions, sorted(portions))
            self.assertIn("70.0% Checking the initial balance  0:00 / 0:09", stages)
            self.assertIn("Checking snare and hi-hats", stages)
            self.assertIn("94.0% Finishing mix checks", stages)
            project = self.cli("inspect", "accent.aims", "--raw")["project"]
        check = result["render_feedback"]["kit_transients"]
        self.assertTrue(check["accepted"], check)
        self.assertLess(check["trial_db"], check["before_db"] - .2)
        self.assertGreater(check["rise_trial"], check["rise_before"])
        detail = result["render_feedback"]["snare_hats"]
        self.assertTrue(detail["accepted"], detail)
        self.assertLess(detail["trial_db"], detail["before_db"] - .1)
        self.assertGreater(detail["velocities"], 8)
        self.assertFalse(project["sample_clips"])
        self.assertEqual(len(project["tracks"]), 1)
        hats = [n for n in project["tracks"][0]["notes"] if n["pitch"] == 42]
        self.assertGreater(len(hats), 24)
        self.assertTrue(all(1 <= n["velocity"] <= 127 for n in hats))
        # Shared beats retain both pads and the original strong/soft order.
        strikes = project["tracks"][0]["notes"]
        by_key = {(n["start_tick"], n["pitch"]): n["velocity"] for n in strikes}
        self.assertEqual(len(by_key), len(strikes))
        strokes = [by_key[(480 + i*960, 38)] for i in range(8)]
        self.assertGreater(min(strokes[::2]), max(strokes[1::2]))
        for i in range(8):
            self.assertIn((480 + i*960, 42), by_key)

    def test_snare_accents_under_kicks(self):
        # Short hats on every sixteenth, with alternating snare accents
        # landing on a louder four-on-the-floor kick. Use the bundled kit.
        import array
        import math
        import os
        import random
        from unittest.mock import patch
        rate = 16000
        samples = array.array("h")
        rng = random.Random(136)
        for _ in range(4):
            for k in range(16):
                a = b = 0.
                for n in range(1600):
                    t = ((k % 4) * 1600 + n) / rate
                    hat = n / rate
                    snare = (k - 4) % 8 * .1 + hat
                    kick = .46 * math.sin(math.tau * (63*t + 4.8*(1-math.exp(-34*t)))) * math.exp(-8*t)
                    z = rng.uniform(-1, 1)
                    a = .54*a + .46*z
                    band = a - b
                    b = .65*b + .35*a
                    shell = math.sin(math.tau * 236*snare) * math.exp(-32*snare)
                    stroke = (.8*band*1.85*math.exp(-14*snare) + .14*shell) * (.72 if 4 <= k < 12 else 1)
                    top = (.19 if k % 2 else .12) * (z - a) * math.exp(-50*hat)
                    samples.append(int(max(-.99, min(.99, .7*kick + stroke + top)) * 32767))
        if sys.byteorder == "big":
            samples.byteswap()
        with wave.open(str(self.cwd / "break.wav"), "wb") as fp:
            fp.setparams((1, 2, rate, 0, "NONE", ""))
            fp.writeframes(samples.tobytes())

        with patch.dict(os.environ, MUTAGEN_PAD_LIBRARY=str(self.cwd / "empty")):
            self.cli("rebuild", "break.wav", "--source", "drums", "--separation", "off",
                     "--bpm", 150, "--out", "break.aims")
            doc = self.cli("inspect", "break.aims", "--raw")["project"]
            self.cli("render", "break.aims", "--rate", 48000, "--check-signal", "--out", "break-out.wav")
        self.assertFalse(doc["sample_clips"])
        notes = [n for n in doc["tracks"][0]["notes"] if n["pitch"] == 39]
        self.assertEqual(len(notes), 8)
        for i, note in enumerate(notes):
            self.assertLessEqual(abs(note["start_tick"] - (480 + i*960)), 18)
        self.assertLess(max(n["velocity"] for n in notes[::2]), min(n["velocity"] for n in notes[1::2]))

        # Check the audible accent in the first 80 ms of each rendered hit.
        # A difference of two low-pass filters discounts the sub and hats.
        pcm = self.pcm("break-out.wav")
        def power(t):
            a = b = total = 0.
            first = round(t * 48000) * 6
            for j in range(first, first + 3840*6, 6):
                x = int.from_bytes(pcm[j:j+3], "little", signed=True)
                a += .4*(x - a)
                b += .10*(x - b)
                total += (a - b)**2
            return total
        levels = [power(.4 + .8*i) for i in range(8)]
        self.assertGreater(sum(levels[1::2]), 1.25 * sum(levels[::2]), levels)

    def test_resonant_filter_attacks(self):
        # A stationary pitch with a closing low filter. The separator assigns
        # the independent, faster resonance to the kit, along with real hats.
        import array
        import math
        import random
        rate = 16000
        length = 4 * rate
        parts = self.cwd / "parts"
        parts.mkdir()
        for high in (True, False):
            rng = random.Random(315)
            signals = [array.array("h") for _ in range(3)]
            for i in range(length):
                t = (i % (rate // 2)) / rate
                kick = .38 * math.sin(math.tau * (47*t + 1.45*(1-math.exp(-105*t)))) * math.exp(-17*t)
                hat = .08 * rng.uniform(-1, 1) * math.exp(-75*(t % .125))
                # Off the beat intentionally. Neither the pitch nor the MIDI
                # onset should follow a drum or the moving resonance.
                j = i - 1130
                d = (j % 4000) / rate
                level = 0 if j < 0 else min(1., d/.015) * math.exp(-13*max(0., d-.065))
                level *= max(0., min(1., (.205-d)/.03))
                hz = 104.
                centre = max(2.85, 8.7-53*d)
                body = .14*level*sum((.64/k + .82*math.exp(-.85*(k-centre)**2)) * math.sin(math.tau*hz*d*k)
                                     for k in range(1, 10))
                pulse = d - round(d*hz)/hz
                sweep = 0.
                if high and d < .067:
                    sweep = .10 * level * math.exp(-(pulse/.0014)**2) * math.sin(math.tau*(5600-72000*d)*pulse)
                for dst, value in zip(signals, (body, kick+hat+sweep, body+kick+hat+sweep)):
                    dst.append(int(32767*value))
            for samples, path in zip(signals, (parts / "other.wav", parts / "drums.wav", self.cwd / "mix.wav")):
                if sys.byteorder == "big":
                    samples.byteswap()
                with wave.open(str(path), "wb") as out:
                    out.setparams((1, 2, rate, 0, "NONE", ""))
                    out.writeframes(samples.tobytes())
            name = "sweep.aims" if high else "plain.aims"
            report = self.cli("rebuild", "mix.wav", "--stem-folder", parts, "--bpm", 120, "--out", name)
            self.assertEqual(any(s.get("resonant_phrases") for s in report["source_parts"]), high)
            matches = [m for m in report["instrument_matches"] if m.get("fingerprint", {}).get("name") == "Water drop"]
            if not high:
                self.assertFalse(matches)
                continue
            self.assertEqual(len(matches), 1)
            patch = matches[0]
            self.assertEqual(patch["instrument"], "Virus Synth")
            self.assertEqual(patch["adjustments"]["Noise Level"], 0)
            self.assertGreater(patch["adjustments"]["Matrix 1 Target 1 Amount"], 50)
            doc = self.cli("inspect", name, "--raw")["project"]
            notes = doc["tracks"][patch["track"]]["notes"]
            self.assertEqual(len(notes), 16)
            for i, n in enumerate(notes):
                self.assertEqual(n["pitch"], 44)
                self.assertLess(abs(n["start_tick"] - (68 + 240*i)), 20)
                self.assertLess(n["duration_tick"], 75)
            self.cli("render", name, "--check-signal", "--out", "proof.wav")

    def test_separated_drum_intro(self):
        # Alternate drum racks can hear new hits independently. Four
        # seconds of very quiet leakage must stay empty in the final MIDI.
        import array
        import math
        import random
        rng = random.Random(83)
        rate = 24000
        step = rate // 8
        kit = []
        for i in range(2 * step):
            t = i / rate
            kick = 0.58 * math.sin(math.tau * (51 * t + 4 * (1 - math.exp(-57 * t)))) * math.exp(-15 * t)
            kick += 0.1 * math.sin(19100 * t) * math.exp(-185 * t)
            snare = (0.15 * math.sin(1140 * t) + 0.2 * (2 * rng.random() - 1)) * math.exp(-24 * t)
            hat = (2 * rng.random() - 1) * math.exp(-68 * t)
            kit.append((kick, snare, hat))
        out = [0] * (160 * step)
        for tick in range(159):
            strength = (0.002 if tick < 32 else 1.0) * (1 - rng.random() * 0.13)
            for i, (kick, snare, hat) in enumerate(kit):
                sample = kick if tick % 8 in (0, 3, 6) else snare if tick % 8 == 4 else 0
                if tick % 2 == 0 or tick % 8 == 3:
                    sample += 0.105 * hat
                out[tick * step + i] += int(32767 * sample * strength)
        pcm = array.array("h", out)
        if sys.byteorder == "big":
            pcm.byteswap()
        parts = self.cwd / "parts"
        parts.mkdir()
        src = parts / "drums.wav"
        with wave.open(str(src), "wb") as stream:
            stream.setparams((1, 2, rate, 0, "NONE", ""))
            stream.writeframes(pcm.tobytes())
        before = src.read_bytes()
        result = self.cli("rebuild", src, "--stem-folder", parts, "--skip-vocals",
                          "--bpm", "120", "--out", "beat.aims")
        # A shared mix cannot assign a single accent to multiple racks.
        if len(result["instrument_matches"]) > 1:
            self.assertNotIn("kit_transients", result.get("render_feedback", {}))
        doc = self.cli("inspect", "beat.aims", "--raw")["project"]
        notes = [(n["start_tick"], n["pitch"]) for t in doc["tracks"] for n in t["notes"]]
        self.assertTrue(notes)
        self.assertGreaterEqual(min(t for t, _ in notes), 3840 - 48)
        for keys, steps in [({36}, {0, 3, 6}), ({38, 40}, {4})]:
            expected = [120 * i for i in range(32, 159) if i % 8 in steps]
            heard = [t for t, pitch in notes if pitch in keys]
            hits = sum(any(abs(t - onset) <= 42 for t in heard) for onset in expected)
            self.assertGreaterEqual(hits, len(expected) - 1)
            self.assertLessEqual(len(heard) - hits, 2)
        self.assertEqual(src.read_bytes(), before)

    def test_audio_rebuild(self):
        import math
        import struct

        source = self.cwd / "Café source.wav"
        keys = [60, 64, 67, 72, 69, 67, 64, 62]
        with wave.open(str(source), "wb") as audio:
            audio.setparams((1, 2, 44100, 0, "NONE", ""))
            for key in keys:
                freq = 440 * 2 ** ((key - 69) / 12)
                samples = (int(14000 * math.sin(2 * math.pi * freq * i / 44100)
                               * max(0, min(1, i / 350, (18800 - i) / 350)))
                           for i in range(22050))
                audio.writeframes(struct.pack("<22050h", *samples))

        opts = ["rebuild", source, "--bpm", "120", "--no-drums", "--no-harmony"]
        trial = self.cli(*opts, "--dry-run")
        self.assertEqual(trial["estimated_bpm"], 120)
        self.assertEqual(trial["fx_fingerprints"][0]["delay"], "Off")
        self.cli(*opts, "--chorus", "korg", "--dry-run", code=2)
        fx = self.cli(*opts, "--delay", "roland", "--chorus", "astral", "--reverb", "off", "--dry-run")
        info = fx["fx_fingerprints"][0]
        self.assertEqual((info["left_ms"], info["right_ms"]), (167, 241))
        self.assertEqual((info["chorus"], info["reverb"]), ("Astral Chorus", "Off"))
        self.assertFalse(list(self.cwd.glob("*.aims")))
        dest = self.cwd / "Café – éditable.aims"
        self.cli(*opts, "--out", dest)
        original = dest.read_bytes()
        self.cli(*opts, "--out", dest, code=3)
        self.assertEqual(dest.read_bytes(), original)
        self.cli("rebuild", source, "--bpm", "999", "--dry-run", code=2)
        source.unlink()
        self.cli("validate", dest)
        project = self.cli("inspect", dest, "--raw")["project"]
        self.assertFalse(project["sample_clips"] or project["sample_assets"])
        self.assertEqual(len(project["tracks"]), 1)
        track = project["tracks"][0]
        self.assertEqual(track["instrument"], "Virus Synth")
        self.assertEqual(project["midi_sections"][0]["start_tick"], 0)
        self.assertTrue(project["midi_patterns"][0]["allow_note_tails"])
        self.assertEqual(project["midi_sections"][0]["length_ticks"], project["right_locator_tick"])
        self.assertFalse(track["rendered_audio_path"])
        self.assertEqual([note["pitch"] for note in track["notes"]], keys)
        self.assertIn("AI Parametric EQ", track["vst_fx_chain"])
        self.assertIn("AI Compressor", track["vst_fx_chain"])
        self.assertTrue(track["automation_lanes"])
        self.cli("render", dest, "--out", "check.wav", "--check-signal")
        with wave.open(str(source), "wb") as audio:
            audio.setparams((1, 2, 44100, 0, "NONE", ""))
            audio.writeframes(bytes(88200))
        self.cli("rebuild", source, "--out", "silent.aims", code=3)
        self.assertFalse((self.cwd / "silent.aims").exists())

    def test_fx_timing(self):
        import math
        import random
        import struct

        # Unlabelled stereo sequence with independent, off-grid repeats.
        source = self.cwd / "example.wav"
        rng = random.Random(552)
        dry = []
        for note in [60, 64, 67, 69, 74, 71, 67, 64, 72, 67, 64, 60]:
            w = 2 * math.pi * 440 * 2 ** ((note - 69) / 12) / 22050
            for i in range(11025):
                dry.append((9500 * math.sin(i * w) + rng.uniform(-2500, 2500)) * max(0, 1 - i / 9600))
        data = bytearray()
        for i, sample in enumerate(dry):
            def tap(ms):
                n = i - round(ms * 22.05)
                return int(sample + (0.42 * dry[n] if n >= 0 else 0))
            data.extend(struct.pack("<hh", tap(309), tap(627)))
        with wave.open(str(source), "wb") as audio:
            audio.setparams((2, 2, 22050, 0, "NONE", ""))
            audio.writeframes(data)
        result = self.cli("rebuild", source, "--no-drums", "--bpm", 120, "--dry-run")
        match = result["fx_fingerprints"][0]
        self.assertEqual(match["timing"], "measured")
        self.assertAlmostEqual(match["left_ms"], 309, delta=.2)
        self.assertAlmostEqual(match["right_ms"], 627, delta=.2)

    def test_rebuild_measures_synth_key_up_and_release(self):
        """The same notes can leave a gap or keep ringing well after key-up."""
        import statistics

        # At 125 BPM a tick is one millisecond. Compare the final audible
        # decay on the native export as well as the editable envelope.
        notes = []
        start = 129
        keys = [67, 67, 60, 62, 70, 72, 65, 67, 70, 67, 63, 62]
        for i, key in enumerate(keys):
            gate = [95, 230, 166, 334, 123, 312, 92, 238][i % 8]
            notes.append([start, gate, key, [103, 84, 96, 110, 95, 100, 87, 99][i % 8]])
            start += 990 if i % 4 == 3 else 660

        def falls(path):
            raw = self.pcm(path)
            times = []
            for start, gate, _, _ in notes:
                power = []
                for ms in range(start, start + 625, 5):
                    chunk = raw[ms * 288:(ms + 5) * 288]
                    power.append(sum(int.from_bytes(chunk[i:i+3], "little", signed=True)**2
                                     for i in range(0, len(chunk), 3)))
                threshold = .01 * max(power[:gate // 5])
                times.append(5 * max(i for i, x in enumerate(power) if x >= threshold) - gate)
            return times

        for label, attack, decay, sustain, release in [
                ("staccato", 10, 92, 56, 18), ("lingering", 12, 360, 80, 520)]:
            with self.subTest(phrase=label):
                values = {"Amp Attack": (attack-1)/99.99, "Amp Decay": (decay-1)/99.99,
                          "Amp Sustain": sustain, "Amp Release": (release-1)/99.99,
                          "Delay Send": 0, "Reverb Mix": 0, "Delay Feedback": 0, "FX Mix": 0}
                ref, result = label + ".aims", label + "-import.aims"
                self.cli("create", "--bpm", 125, "--out", ref, "--ops", "-", ops=[
                    dict(op="track", name="Synth", instrument="Virus Synth", preset=0),
                    dict(op="mix", track=0, volume=.54),
                    dict(op="pattern", track=0, start=0, length=start+980, id="test", notes=notes),
                    dict(op="params", track=0, values=values),
                    dict(op="master", volume=.78, ceiling_db=-1),
                    dict(op="range", start=0, end=start+980)])
                audio = ref + ".wav"
                self.cli("render", ref, "--out", audio, "--rate", 48000, "--check-signal")
                self.cli("rebuild", audio, "--bpm", 125, "--source", "Virus Synth",
                         "--separation", "off", "--out", result)
                project = json.loads((self.cwd / result).read_text(encoding="utf-8-sig"))["project"]
                self.assertFalse(project["sample_clips"])
                self.assertFalse(project["sample_assets"])
                track = project["tracks"][0]
                self.assertEqual(track["instrument"], "Virus Synth")
                self.assertFalse(track["rendered_audio_path"])
                self.assertTrue(track["notes"])
                ms = 1 + track["vsti_parameters"]["Amp Release"] * 99.99
                self.assertAlmostEqual(ms, release, delta=max(17, .28 * release))
                self.cli("validate", result)
                self.cli("render", result, "--out", result+".wav", "--rate", 48000, "--check-signal")
                error = [abs(x-y) for x, y in zip(falls(audio), falls(result+".wav"))]
                self.assertLessEqual(statistics.median(error), 20, error)

    def test_mp3_timing(self):
        """Compare real MP3 imports with an equivalent PCM phrase, when FFmpeg is available."""
        import array
        import math
        import shutil
        import statistics

        encoder = shutil.which("ffmpeg")
        if not encoder:
            self.skipTest("The optional MP3 timing fixture uses FFmpeg")
        rate = 48000
        source = self.cwd / "Notes at block boundaries.wav"
        data = array.array("h", [0]) * (rate * 18)
        pitches = (67, 71, 74, 76, 74, 71, 67, 64)
        for j in range(35):
            hz = 440 * 2 ** ((pitches[j % len(pitches)] - 69) / 12)
            start = rate // 5 + j * (rate // 2)
            for k in range(rate // 3):
                env = min(1., k / 120.) * (1 - k / (rate // 3))
                data[start + k] = int(12800 * env * math.sin(k * 2 * math.pi * hz / rate))
        if sys.byteorder == "big":
            data.byteswap()
        with wave.open(str(source), "wb") as f:
            f.setparams((1, 2, rate, 0, "NONE", ""))
            f.writeframes(data.tobytes())

        def starts(audio):
            dest = self.cwd / (audio.name + ".aims")
            result = self.cli("rebuild", audio, "--bpm", 120, "--no-drums", "--no-harmony", "--out", dest)
            notes = json.loads(dest.read_text(encoding="utf-8-sig"))["project"]["tracks"]
            return result["seconds"], [(n["pitch"], n["start_tick"]) for t in notes for n in t["notes"]]

        duration, ref = starts(source)
        self.assertGreater(len(ref), 14)
        for desc, args, gapless in [
                ("mono", ["-ar", "48000", "-b:a", "128k"], True),
                ("stereo", ["-ar", "44100", "-ac", "2", "-q:a", "3"], True),
                ("low-rate", ["-ar", "22050", "-b:a", "96k"], True),
                ("untagged", ["-ar", "44100", "-q:a", "4", "-write_xing", "0"], False),
                ("padded-cbr", ["-ar", "44100", "-ac", "2", "-b:a", "320k", "-write_xing", "0"], False),
                ("padded-vbr", ["-ar", "44100", "-ac", "2", "-q:a", "4", "-write_xing", "0"], False)]:
            with self.subTest(format=desc):
                path = self.cwd / (desc + ".mp3")
                process = subprocess.run([encoder, "-v", "error", "-nostdin", "-i", source, "-c:a",
                                          "libmp3lame", "-threads", "1", *args, path], capture_output=True,
                                         creationflags=getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0), timeout=120)
                if b"Unknown encoder" in process.stderr:
                    self.skipTest("The optional MP3 timing fixture requires an MP3 encoder")
                self.assertEqual(process.returncode, 0, process.stderr[:500])
                if desc.startswith("padded-"):
                    # Leave zero padding *after* the ID3 size, as some
                    # encoders/taggers do when stripping a seek header.
                    data = path.read_bytes()
                    offset = 0
                    if data.startswith(b"ID3"):
                        offset = 10 + sum((byte & 127) << (7 * i) for i, byte in enumerate(data[6:10][::-1]))
                    padded = path.with_name(desc + "-padding.mp3")
                    padded.write_bytes(data[:offset] + bytes(1044) + data[offset:])
                    unpadded, events = starts(path)
                    seconds, found = starts(padded)
                    self.assertAlmostEqual(seconds, unpadded, delta=1 / 44100)
                    self.assertEqual(found, events)
                else:
                    seconds, found = starts(path)
                self.assertAlmostEqual(seconds, duration, delta=.003 if gapless else .09)
                if gapless:
                    for lo, hi in [(0, 8), (8, 16), (16, 18)]:
                        offsets = [min((abs(tick - t) for p, t in found if p == pitch), default=960)
                                   for pitch, tick in ref if lo * 960 <= tick < hi * 960]
                        self.assertTrue(offsets)
                        self.assertLessEqual(statistics.median(offsets), 12)

    def test_hardware_choices(self):
        import math
        import struct

        source = self.cwd / "Reference mix.wav"
        with wave.open(str(source), "wb") as audio:
            audio.setparams((2, 2, 22050, 0, "NONE", ""))
            for hz in [330, 392, 440, 392, 330, 494, 440, 392]:
                tone = bytearray()
                for i in range(11025):
                    x = 2 * math.pi * i / 22050
                    sample = int(12000 * math.sin(hz * x) * (1 - i / 11025))
                    tone.extend(struct.pack("<hh", sample, int(sample * .7)))
                audio.writeframes(tone)
        basic = ["rebuild", source, "--bpm", 121.75, "--no-drums"]
        self.cli(*basic, "--dynamics", "unknown", "--dry-run", code=2)
        dest = self.cwd / "Profile choices.aims"
        self.cli(*basic, "--delay", "off", "--chorus", "Roland JUNO-60 II",
                 "--phaser", "phase-45", "--flanger", "spx-a", "--reverb", "lex-224",
                 "--dynamics", "la-2a", "--out", dest)
        doc = json.loads(dest.read_text(encoding="utf-8-sig"))["project"]
        self.assertEqual(doc["performance_map"]["tempo"][:2], [0, 121.75])
        track = next(t for t in doc["tracks"] if "AI Chorus" in t["vst_fx_chain"])
        params = track["vst_fx_parameters"]
        self.assertNotIn("AI Delay", track["vst_fx_chain"])
        for effect, circuit in [("AI Chorus", 100/3), ("AI Phaser", 100/3),
                                ("AI Flanger", 100), ("AI Reverb", 50)]:
            self.assertAlmostEqual(params[effect]["FX Circuit"], circuit, places=3)
        self.assertAlmostEqual(params["AI Compressor"]["Dynamics Model"], 100 / 6, places=3)
        self.cli("render", dest, "--out", "hardware.wav", "--check-signal")
        self.cli(*basic, "--dynamics", "off", "--out", "dry.aims")
        dry = json.loads((self.cwd / "dry.aims").read_text(encoding="utf-8-sig"))
        self.assertTrue(all("AI Compressor" not in t["vst_fx_chain"] for t in dry["project"]["tracks"]))


    def test_sparse_melody_over_repeating_kick(self):
        import math
        import struct

        # A narrow lead over a descending electronic kick. The kick itself
        # repeats at a fixed phase, and can mask an alternating melody.
        source = self.cwd / "Pulses.wav"
        motif = [67, 71, 74, 76, 74, 71, 67, 64]
        with wave.open(str(source), "wb") as audio:
            audio.setparams((2, 2, 22050, 0, "NONE", ""))
            for beat in range(52):
                data = bytearray()
                for i in range(11025):
                    t = i / 22050
                    kick = 0.69 * math.sin(2 * math.pi * (45 * t + 11 * (1 - math.exp(-16 * t))))
                    kick *= max(0, min(1, (0.215 - t) * 23))
                    kick += 0.05 * math.sin(t * 34000) * math.exp(-140 * t)
                    age = t % 0.125
                    key = motif[(beat * 4 + int(t * 8)) % len(motif)]
                    phase = 2 * math.pi * 440 * 2 ** ((key - 69) / 12) * age
                    high = (math.sin(phase) + 0.38 * math.sin(2 * phase)) * 0.14
                    high *= max(0, min(1, age * 200, (0.094 - age) * 65))
                    data.extend(struct.pack("<hh", int(30000 * (kick + high)), int(30000 * (kick + 0.54 * high))))
                audio.writeframes(data)
        dest = self.cwd / "Recovered.aims"
        self.cli("rebuild", source, "--bpm", 120, "--out", dest)
        self.cli("validate", dest)
        tracks = self.cli("inspect", dest, "--raw")["project"]["tracks"]
        notes = [n for t in tracks if t["instrument"] == "Virus Synth" for n in t["notes"]]
        expected = {(i, motif[i % len(motif)]) for i in range(208)}
        observed = {(round(n["start_tick"] / 120), n["pitch"]) for n in notes}
        self.assertGreaterEqual(len(observed & expected), 120)
        self.assertLessEqual(len(notes), 230)
        self.assertTrue(any(t["instrument"] == "AI VEC1 Drum Pads" for t in tracks))

    def test_closed_hats_across_frames(self):
        import math
        import random
        import struct

        # A seeded noise burst with a moving snare underneath. The 2 ms
        # high-band grid and 20 ms pitch frames meet on some of the hats.
        rate = 48000
        rng = random.Random(701)
        source = self.cwd / "Brush and tick.wav"
        hop = rate // 5
        data = bytearray()
        starts = []
        for slot in range(48):
            delay = (slot % 5) * 87 + 36
            starts.append((slot * hop + delay) / rate)
            previous = 0
            for j in range(hop):
                t = (j-delay) / rate
                r = rng.uniform(-1, 1)
                metal = (r-previous) * (.047 if slot % 2 else .033)
                previous = r
                kick = skin = 0
                if t < 0:
                    metal = 0
                else:
                    metal *= min(1, 920*t) * math.exp(-81*t)
                    if slot % 4 == 0:
                        kick = .19 * math.sin(math.tau * (50*t + 2.2*(1-math.exp(-41*t))))
                        kick *= min(1, 820*t)*math.exp(-23*t)
                    if slot % 4 == 2 and t > .007:
                        skin = .064 * (.65*rng.uniform(-1, 1) + math.sin(math.tau*203*t))
                        skin *= math.exp(-34*(t-.007))
                data.extend(struct.pack("<hh", int(30000*(kick + skin + metal*.6)),
                                        int(30000*(kick + skin*.9 + metal))))
        with wave.open(str(source), "wb") as output:
            output.setparams((2, 2, rate, 0, "NONE", ""))
            output.writeframes(data)
        dest = self.cwd / "Beat.aims"
        self.cli("rebuild", source, "--source", "drums", "--bpm", 150, "--out", dest)
        self.cli("validate", dest)
        doc = self.cli("inspect", dest, "--raw")["project"]
        hats = sorted(n["start_tick"]/1200 for t in doc["tracks"] for n in t["notes"] if n["pitch"] == 42)
        self.assertEqual(len(hats), len(starts))
        self.assertLess(max(abs(x-y) for x, y in zip(hats, starts)), .012)
        self.assertFalse(doc["sample_clips"] or doc["sample_assets"])
        self.cli("render", dest, "--out", "beat.wav", "--check-signal")

    @staticmethod
    def phrase_notes():
        return [[88, 406, 62, 97], [564, 192, 65, 76], [803, 221, 69, 91], [1040, 718, 72, 107],
                [1850, 383, 69, 83], [2302, 203, 67, 98], [2547, 640, 65, 71], [3351, 398, 64, 109],
                [3884, 327, 60, 89], [4352, 225, 64, 73], [4593, 699, 67, 102], [5325, 204, 67, 74],
                [5594, 187, 65, 96], [5832, 389, 64, 88], [6357, 920, 62, 108]]

    def test_solo_guitar_position(self):
        # The direct signal is left of centre. Raising master width alone
        # increases the diffuse sound without restoring that placement.
        self.cli("create", "--ops", "-", "--bpm", 118, "--out", "guitar.aims", ops=[
            dict(op="track", instrument="AI Clean Guitar", preset=2),
            dict(op="mix", track=0, volume=.65, pan=-.1),
            dict(op="pattern", id="solo", track=0, length=7680, notes=self.phrase_notes()),
            dict(op="range", start=0, end=7680), dict(op="master", volume=.86, ceiling_db=-1)])
        self.cli("render", "guitar.aims", "--out", "solo.wav", "--check-signal")
        result = self.cli("rebuild", "solo.wav", "--separation", "off", "--out", "import.aims")
        project = self.cli("inspect", "import.aims", "--raw")["project"]
        self.assertEqual(len(project["tracks"]), 1)
        self.assertAlmostEqual(project["tracks"][0]["pan"], -.1, delta=.03)
        self.assertLess(project["stereo_width"], 1.5)
        feedback = result["render_feedback"]
        self.assertTrue(feedback["accepted"])
        self.assertLess(feedback["trial"]["width_error_db"], 1.0)

    def test_picked_guitar_under_piano_and_strings(self):
        # These players share many pitches. Import only their summed WAV.
        chords = [(50, 57, 62, 65), (46, 53, 62, 65), (48, 55, 60, 64), (45, 52, 61, 64)]
        held = [[1920*i+70, 1630, k, 90-4*j] for i, chord in enumerate(chords)
                for j, k in enumerate(chord)]
        keys = [[1920*i+j*480+48+(j%2)*17, 172 if j == 1 else 359, k+(12 if j == 2 else 0),
                 [94, 71, 105, 84][j]] for i, chord in enumerate(chords) for j in range(4) for k in chord[1:]]
        bass = [[j*480+32, 320+(j%3)*40, k, 98-13*(j%2)] for j, k in enumerate(
            [38, 38, 45, 41, 34, 34, 41, 38, 36, 36, 43, 40, 33, 33, 40, 37])]
        picked = [[2+1920*i+j*240, 137, k+12, 78+(j%3)*11] for i, chord in enumerate(chords)
                  for j, k in enumerate(chord+chord[::-1])]
        lead = self.phrase_notes()
        beat = [[t, 94, 36, 110 if i%2 == 0 else 96] for i, t in enumerate(
            [0, 732, 1440, 1920, 2640, 2890, 3840, 4572, 5280, 5760, 6480, 6720, 7090])]
        beat += [[480*j+7, 100, 38, 105-j%4*4] for j in range(1, 16, 2)]
        beat += [[240*j+16*(j%2), 68, 41 if j%8 == 7 else 40, 73 if j%2 == 0 else 95] for j in range(32)]
        parts = [("AI Saxophone", 3, lead, .65, .14), ("AI Piano", 1, keys, .52, -.16),
                 ("AI Bass Guitar", 0, bass, .78, 0), ("AI Strings", 1, held, .42, .22),
                 ("AI Drum Machine", 0, beat, .65, 0), ("AI Clean Guitar", 1, picked, .36, -.29)]
        ops = []
        for i, (name, preset, notes, volume, pan) in enumerate(parts):
            ops.extend([dict(op="track", instrument=name, preset=preset),
                        dict(op="mix", track=i, volume=volume, pan=pan),
                        dict(op="pattern", id=f"a{i}", track=i, start=0, length=7680, notes=sorted(notes))])
        ops.extend([dict(op="range", start=0, end=7680), dict(op="master", volume=.86, ceiling_db=-1)])
        self.cli("create", "--ops", "-", "--bpm", 104, "--out", "band.aims", ops=ops)
        self.cli("render", "band.aims", "--out", "mix.wav", "--check-signal")
        self.cli("rebuild", "mix.wav", "--separation", "off", "--out", "result.aims")
        self.cli("validate", "result.aims")
        project = self.cli("inspect", "result.aims", "--raw")["project"]
        self.assertFalse(project["sample_assets"] or project["sample_clips"])
        tracks = project["tracks"]
        self.assertTrue(any(t["instrument"] == "AI Piano" for t in tracks))
        guitars = [t for t in tracks if t["instrument"] == "AI Clean Guitar"]
        self.assertEqual(len(guitars), 1)
        self.assertLess(guitars[0]["pan"], -.08)
        actual = guitars[0]["notes"]
        matches = sum(any(n["pitch"] == key and abs(n["start_tick"]*104/project["bpm"]-start) < 40
                          for n in actual) for start, _, key, _ in picked)
        self.assertGreaterEqual(matches, 28)
        self.assertLessEqual(len(actual)-matches, 3)
        self.cli("render", "result.aims", "--track", tracks.index(guitars[0]), "--out", "picked.wav",
                 "--check-signal")

    def test_panned_keys(self):
        import math
        import struct

        # Two pitches struck together at distinct angles. Let the last
        # harmonic decay away more rapidly than the two fundamentals.
        rate = 44100
        output = bytearray()
        chord = [(52, 71), (57, 67), (55, 74), (53, 72), (59, 76), (55, 69)]
        pairs = chord * 3
        for index, (left, right) in enumerate(pairs):
            seconds = (.25, .5, .25, .5, .5, .25)[index % 6]
            for j in range(round(seconds * rate)):
                t = j/rate
                def tone(key):
                    phase = t * math.tau * 440 * 2 ** ((key-69)/12)
                    decay = 2.0 * math.exp(-15*t)
                    wave = math.sin(phase + decay*math.sin(phase*2))
                    return wave + .12*decay*math.sin(phase*7.03)
                level = 4700 * min(1, t*340, max(0, (seconds-t)*16)) * (.32+.68*math.exp(-7*t))
                a, b = level*tone(left), level*tone(right)
                output.extend(struct.pack("<hh", int(a+.7*b), int(.62*a+b)))
        with wave.open(str(self.cwd / "Keys.wav"), "wb") as stream:
            stream.setparams((2, 2, rate, 0, "NONE", ""))
            stream.writeframes(output)
        dest = self.cwd / "Keys.aims"
        result = self.cli("rebuild", "Keys.wav", "--bpm", 120, "--separation", "native",
                          "--no-drums", "--out", dest)
        self.cli("validate", dest)
        tracks = self.cli("inspect", dest, "--raw")["project"]["tracks"]
        self.assertEqual(len(tracks), 2)
        self.assertTrue(all(t["instrument"] == "AI Electric Piano" for t in tracks))
        self.assertTrue(all(m["adjustments"].get("FM Blend", 0) > 0 for m in result["instrument_matches"]))
        for lane, t in enumerate(sorted(tracks, key=lambda t: t["pan"])):
            self.assertEqual([n["pitch"] for n in t["notes"]], [p[lane] for p in pairs])
        self.cli("render", dest, "--out", "keys-render.wav", "--check-signal")

    def test_repeated_chord_over_swept_synth(self):
        # Independently pitched attacks over a continuous changing oscillator.
        # Tune the three notes sharp by 17 cents, away from concert pitch.
        import array
        import math
        import random
        rate = 16000
        rng = random.Random(728)
        keys = (72, 76, 79)
        frequencies = [440 * 2 ** ((key + .17 - 69) / 12) for key in keys]
        drums, other, mix = (array.array("h") for _ in range(3))
        phase = 0.
        for j in range(rate * 15):
            t = j / rate
            beat = t % .5
            dt = t % 1.5 - .4
            z = rng.uniform(-1., 1.)
            kick = .52 * math.sin(math.tau * (59*beat + 3.5*(1-math.exp(-38*beat)))) * math.exp(-9*beat)
            kit = kick + .23 * z * math.exp(-42*(beat % .125))
            phase += math.tau * (187 + 280 * math.exp(-16*(beat % .25))) / rate
            synth = .14 * math.sin(phase) + .08 * math.sin(2*phase) + .04*math.sin(4*phase)
            if 0 <= dt < .24:
                gate = min(1., dt/.012, (.24-dt)/.052)
                for i, f in enumerate(frequencies):
                    # The fifth hit has a conflicting tuning. The sixth
                    # hit has a bright partial with a weak fundamental.
                    # The final four chords move up a whole tone.
                    if t >= 9:
                        f *= 2 ** (2 / 12)
                    if 6 <= t < 7.5 and i == 1:
                        f *= 2 ** (-.48 / 12)
                    x = math.tau * f * dt
                    level = .009 if 7.5 <= t < 9 and i == 1 else .069
                    synth += gate * (level*math.sin(x) + .054*math.sin(2*x)
                                     + .043*math.sin(3*x) + .039*math.sin(4*x))
            for samples, value in [(drums, kit), (other, synth), (mix, kit+synth)]:
                samples.append(round(value * 22000))
        stems = self.cwd / "parts"
        stems.mkdir()
        for path, data in [(stems / "drums.wav", drums), (stems / "other.wav", other),
                           (self.cwd / "mix.wav", mix)]:
            if sys.byteorder == "big":
                data.byteswap()
            with wave.open(str(path), "wb") as fp:
                fp.setparams((1, 2, rate, 0, "NONE", ""))
                fp.writeframes(data.tobytes())

        self.cli("rebuild", "mix.wav", "--stem-folder", stems, "--bpm", 120, "--out", "stabs.aims")
        project = self.cli("inspect", "stabs.aims", "--raw")["project"]
        tracks = [t for t in project["tracks"] if t["name"].startswith("Chord stab /")]
        self.assertEqual(len(tracks), 1)
        part = tracks[0]
        self.assertFalse(part["rendered_audio_path"])
        self.assertEqual(len(part["notes"]), 3 * 8)
        self.assertEqual(part["vsti_parameters"]["Portamento"], 0)
        # The last third of this strike includes a short fade.
        self.assertTrue(78 < part["vsti_parameters"]["Amp Sustain"] < 92)
        self.assertTrue(49 < part["vsti_parameters"]["Filter Sustain"] < 68)
        self.assertAlmostEqual((part["vsti_parameters"]["Pitch Offset"] - 50) * 24, 17, delta=5)
        for i, strike in enumerate([0, 1, 2, 3, 6, 7, 8, 9]):
            group = part["notes"][i*3:i*3+3]
            shift = 0 if i < 4 else 2
            self.assertEqual(sorted(n["pitch"] for n in group), [k + shift for k in keys])
            self.assertEqual(len({(n["start_tick"], n["duration_tick"]) for n in group}), 1)
            self.assertLessEqual(abs(group[0]["start_tick"] - (384 + strike*1440)), 24)
            self.assertTrue(155 <= group[0]["duration_tick"] <= 250)

    def test_separate_synth_lines(self):
        import math
        import struct

        song = self.cwd / "Two voices.wav"
        upper = [69, 72, 74, 76, 74, 72, 71, 69]
        bass = [36, 40, 38, 41, 40, 43, 41, 36]
        with wave.open(str(song), "wb") as output:
            output.setparams((2, 2, 44100, 0, "NONE", ""))
            for left, right in zip(upper, bass):
                high = 2 * math.pi * 440 * 2 ** ((left - 69) / 12) / 44100
                low = 2 * math.pi * 440 * 2 ** ((right - 69) / 12) / 44100
                data = bytearray()
                for i in range(22050):
                    env = 10000 * max(0, min(1, i / 280, (17400 - i) / 600))
                    a = env * (math.sin(high * i) + 0.42 * math.sin(2 * high * i))
                    b = env * math.sin(low * i)
                    data.extend(struct.pack("<hh", int(a + 0.48 * b), int(0.48 * a + b)))
                output.writeframes(data)
        dest = self.cwd / "Voices.aims"
        self.cli("rebuild", song, "--no-drums", "--bpm", 120, "--out", dest)
        self.cli("validate", dest)
        project = self.cli("inspect", dest, "--raw")["project"]
        tracks = project["tracks"]
        self.assertEqual(len(tracks), 2)
        self.assertEqual([n["pitch"] for n in tracks[0]["notes"]], bass)
        self.assertEqual([n["pitch"] for n in tracks[1]["notes"]], upper)
        self.assertGreater(tracks[0]["pan"], 0.1)
        self.assertLess(tracks[1]["pan"], -0.1)
        self.assertNotEqual(tracks[0]["vsti_parameters"], tracks[1]["vsti_parameters"])
        self.assertTrue(all(t["instrument"] == "Virus Synth" and not t["rendered_audio_path"] for t in tracks))
        self.cli("render", dest, "--out", "Voices.wav", "--check-signal")

    def test_fingerprint_bank(self):
        self.assertEqual(self.cli("fingerprints")["total"], 359)
        for source, expected in (
            ("AI Choir", {"Full Ahs", "Symphonic Oohs", "Recorded Short Ah",
                          "Recorded Sustained Ah", "Recorded Choral Ah"}),
            ("AI Strings", {"Recorded Spiccato Section", "Recorded Tremolo Section"}),
            ("AI Mallets", {"Chime Bars", "Vibraphone", "Glockenspiel"}),
            ("AI Organ", {"Church Organ", "Recorded Church Diapason", "Recorded Quiet Chapel"}),
            ("AI Piano", {"Grand Piano", "Recorded Studio Grand", "Recorded Close Grand", "Recorded Upright"}),
            ("AI Clean Guitar", {"Recorded Nylon strings", "Recorded Steel strings"}),
            ("AI Bass Guitar", {"Recorded Fingered electric", "Recorded Picked electric"}),
        ):
            rows = self.cli("fingerprints", "--source", source)["items"]
            self.assertTrue(expected.issubset({x["name"] for x in rows}))
            for item in rows:
                self.assertEqual(item["instrument"], source)
                if item["origin"] == "measured":
                    self.assertEqual([x["requested_key"] for x in item["registers"]], [36, 60, 84])
                    self.assertGreater(item["notes"], 0)
        self.cli("fingerprints", "--source", "Unknown instrument", code=2)

    def test_recorded_articulation_recall(self):
        self.cli("create", "--bpm", 120, "--ops", "-", "--out", "notes.aims", ops=[
            dict(op="track", name="Phrase", instrument="AI Strings", preset=0),
            dict(op="pattern", track=0, id="A", length=3840,
                 notes=[[10+i*960, 798, key, 96] for i, key in enumerate([60, 62, 69, 65])]),
            dict(op="range", start=0, end=3840)])
        self.cli("render", "notes.aims", "--check-signal", "--out", "phrase.wav")
        cases = (("AI Choir", "recorded_voice", "Recorded Voice", (
                     ("Sustained Ah", 21, 1/3), ("Short Ah", 21, 2/3), ("Choral Ah", 16, 1))),
                 ("AI Strings", "section_bowing", "Section Bowing", (
                     ("Spiccato Section", 22, .5), ("Tremolo Section", 21, 1))),
                 ("AI Violin", "solo_voice", "Recorded Voice", (("Solo Violin", 22, .5),)),
                 ("AI Strings", "adagio_voice", "Recorded Voice", (
                     ("Adagio Violins", 20, .25), ("Adagio Violas", 24, .5), ("Adagio Cellos", 26, .75))))
        for instrument, field, control, tests in cases:
            rows = self.cli("fingerprints", "--source", instrument)["items"]
            bank = {x["name"]: x for x in rows if x["origin"] == "recorded"}
            for label, count, selector in tests:
                record = bank[label if field == "adagio_voice" else "Recorded " + label]
                self.assertEqual(record["notes"], count)
                self.assertNotIn("registers", record)
                self.assertAlmostEqual(record["tone"][field], selector, places=5)
                path = "recording-" + label.replace(" ", "-")
                (self.cwd / (path+".json")).write_text(json.dumps(record["tone"]), encoding="utf-8")
                source = record["selector"] if selector == 1 else path+".json"
                result = self.cli("rebuild", "phrase.wav", "--fingerprint", source, "--out", path+".aims")
                self.assertEqual(result["tracks"][0]["instrument"], instrument)
                values = result["instrument_matches"][0]["adjustments"]
                self.assertAlmostEqual(values[control], 100*selector, places=3)
                if instrument == "AI Violin":
                    self.assertAlmostEqual(values["Solo Bow Blend"], 100)
                elif field == "adagio_voice":
                    self.assertAlmostEqual(values["Adagio Blend"], 100)
                    self.assertAlmostEqual(values["Concert Mics"], 100)
                    self.assertAlmostEqual(values["Section Bowing"], 0)
                self.assertAlmostEqual(values["Recorded Mix"], 100)
                self.assertAlmostEqual(values["Match Blend"], 0)
                self.cli("validate", path+".aims")
                self.cli("render", path+".aims", "--check-signal", "--out", path+".wav")
                self.assertFalse(self.pcm(path+".wav") == self.pcm("phrase.wav"))

    def test_solo_inflections(self):
        # One continuous reed-like tone per note. The fourth partial
        # dominates and the player's excursions are small enough to
        # disappear under a threshold intended for pitch-wheel gestures.
        import math
        import struct
        rate = 24000
        keys = (62, 65, 69, 72, 69, 67, 65, 62)
        pcm = bytearray()
        for index, key in enumerate(keys):
            phase = 0
            hz = 440 * 2 ** ((key - 69)/12)
            for i in range(rate//2):
                t = i/rate - .042
                env = max(0, min(1, t/.034, (.412-t)/.042))
                cents = (2.9 if index % 2 else -3.2) - 8*math.exp(-max(0, t)/.056)
                cents += 1.45*math.sin(math.tau*5.4*t)
                phase += math.tau * hz * 2 ** (cents/1200) / rate
                reed = sum(level*math.sin(h*phase+.37*h) for h, level in
                           enumerate((.29, .37, .50, 1, .55, .15, .083, .029), 1))
                pcm.extend(struct.pack("<h", int(6000*env*reed)))
        with wave.open(str(self.cwd / "wind.wav"), "wb") as wav:
            wav.setparams((1, 2, rate, 0, "NONE", ""))
            wav.writeframes(pcm)
        self.cli("rebuild", "wind.wav", "--bpm", 120, "--separation", "off", "--out", "wind.aims")
        self.cli("validate", "wind.aims")
        project = self.cli("inspect", "wind.aims", "--raw")["project"]
        self.assertFalse(project["sample_assets"] or project["sample_clips"])
        self.assertEqual(len(project["tracks"]), 1)
        track = project["tracks"][0]
        self.assertEqual(track["instrument"], "AI Reeds")
        self.assertEqual(tuple(note["pitch"] for note in track["notes"]), keys)
        lane = next(l for l in track["automation_lanes"] if l["target"] == "vsti_parameter:Pitch Offset")
        self.assertTrue(lane["enabled"])
        self.assertGreater(len(lane["points"]), len(keys))
        self.assertEqual(track["vsti_parameters"].get("Vibrato Depth", 0), 0)
        self.cli("render", "wind.aims", "--out", "follow.wav", "--check-signal")
        # Measure the played fourth harmonic at two positions. Its phase
        # drift in the rendered WAV must follow the player's tuning.
        import cmath
        with wave.open(str(self.cwd / "follow.wav")) as wav:
            sr = wav.getframerate()
            self.assertEqual(wav.getsampwidth(), 3)
            self.assertEqual(wav.getnchannels(), 2)
            width = int(sr*.055)
            for index, key in enumerate(keys):
                hz = 4*440 * 2 ** ((key-69)/12)
                def phasor(at):
                    start = round((index*.5 + at)*sr)
                    wav.setpos(start)
                    x = wav.readframes(width)
                    return sum(int.from_bytes(x[j*6:j*6+3], "little", signed=True)
                               * math.sin(math.pi*j/width)**2 * cmath.exp(-1j*math.tau*hz*(start+j)/sr)
                               for j in range(width))
                first, second = phasor(.16), phasor(.215)
                drift = cmath.phase(second*first.conjugate()) / (math.tau*.055*hz)
                measured = 1200*math.log2(1+drift)
                self.assertAlmostEqual(measured, 2.9 if index % 2 else -3.2, delta=1.4)

    def test_bowed_ensemble(self):
        import math
        import struct
        # Independent stereo oscillator group. Two legato lines move at
        # different speeds, sit off concert tuning and end above room rumble.
        rate = 16000
        voices = ((48, 50, 53, 52), (69, 71, 72, 74))
        output = bytearray()
        for i in range(rate * 8):
            t = i / rate
            sides = [340 * math.sin(math.tau * 12 * t)] * 2
            for j, keys in enumerate(voices):
                s = t - j * .21
                index = int(s / 1.65)
                f = 444 * 2 ** ((keys[min(3, index)] - 69) / 12)
                level = 2400 * max(0, min(1, 5*s, 3*(6.6-s))) * (1 + .53*math.sin(t*2.7 + j*2))
                for mic in (0, 1):
                    a = 1 + mic + 2*j
                    phase = math.tau*f*s*(.995+.003*a) + .42*math.sin((28+a*1.8)*s)
                    bow = sum(math.sin(h * phase + a) / h for h in range(1, 8))
                    sides[mic] += level * bow
                    sides[1-mic] += .28 * level * bow
            output.extend(struct.pack("<hh", *map(int, sides)))
        with wave.open(str(self.cwd / "duet.wav"), "wb") as audio:
            audio.setparams((2, 2, rate, 0, "NONE", ""))
            audio.writeframes(output)
        self.cli("rebuild", "duet.wav", "--bpm", 90, "--separation", "off", "--out", "duet.aims")
        self.cli("validate", "duet.aims")
        project = self.cli("inspect", "duet.aims", "--raw")["project"]
        tracks = project["tracks"]
        self.assertFalse(project["sample_clips"] or project["sample_assets"])
        self.assertEqual({t["instrument"] for t in tracks}, {"AI Strings"})
        self.assertEqual(len(tracks), 2)
        tracks.sort(key=lambda t: t["notes"][0]["pitch"])
        for j, track in enumerate(tracks):
            self.assertEqual(track["vsti_parameters"].get("Adagio Blend"), 100)
            self.assertEqual(track["vsti_parameters"].get("Concert Mics"), 100)
            self.assertGreater(track["vsti_parameters"].get("Bow Release", 0), 0)
            self.assertEqual(tuple(note["pitch"] for note in track["notes"]), voices[j])
            for i, note in enumerate(track["notes"]):
                self.assertAlmostEqual(note["start_tick"] / 720, 1.65*i + .21*j, delta=.08)
                self.assertAlmostEqual(note["duration_tick"] / 720, 1.65, delta=.13)
        self.cli("render", "duet.aims", "--check-signal", "--out", "duet-out.wav")
        self.cli("render", "duet.aims", "--check-signal", "--out", "second.wav")
        self.assertTrue(self.pcm("duet-out.wav") == self.pcm("second.wav"))

    def test_fm_strike_recall(self):
        controls = {"FM Blend": 87, "FM Ratio": 26, "FM Index": 46, "FM Velocity": 52,
                    "FM Decay": 9, "FM Sustain": 6, "FM Bell Ratio": 40, "FM Bell Level": 21}
        for i, name in enumerate(("AI Mallets", "AI Electric Piano")):
            path = "hit" + str(i)
            items = self.cli("params", name, "--limit", 500)["items"]
            defaults = {p["name"]: p["default"] for p in items}
            self.assertTrue(controls.keys() <= defaults.keys())
            self.assertEqual(defaults["FM Blend"], 0)
            self.cli("create", "--bpm", 120, "--ops", "-", "--out", path+".aims", ops=[
                dict(op="track", name="Keys", instrument=name, preset=0),
                dict(op="pattern", track=0, id="A", length=1920,
                     notes=[[10+480*j, 379, key, 65+19*j] for j, key in enumerate([60, 65, 69, 77])]),
                dict(op="range", start=0, end=1920)])
            for label, values in (("dry", {}), ("fm", controls), ("off", {**controls, "FM Blend": 0})):
                out = path+label
                if values:
                    self.cli("edit", path+".aims", "--out", out+".aims", "--ops", "-", ops=[
                        dict(op="params", track=0, values=values)])
                src = (out if values else path)+".aims"
                self.cli("validate", src)
                self.cli("render", src, "--check-signal", "--out", out+".wav")
            self.cli("render", path+"fm.aims", "--check-signal", "--out", path+"again.wav")
            self.assertTrue(self.pcm(path+"dry.wav") == self.pcm(path+"off.wav"))
            self.assertTrue(self.pcm(path+"fm.wav") == self.pcm(path+"again.wav"))
            self.assertFalse(self.pcm(path+"fm.wav") == self.pcm(path+"dry.wav"))

    def test_choir_section_recall(self):
        rows = self.cli("fingerprints", "--source", "AI Choir")["items"]
        tones = {x["name"]: x["tone"] for x in rows if "tone" in x}
        for name, depth, vowel in (("Full Ahs", .92, .06), ("Symphonic Oohs", .78, .47)):
            self.assertAlmostEqual(tones[name]["choir_depth"], depth, places=5)
            self.assertAlmostEqual(tones[name]["vowel"], vowel, places=5)
        self.cli("create", "--bpm", 120, "--ops", "-", "--out", "original.aims", ops=[
            dict(op="track", name="Section", instrument="AI Choir", preset=3),
            dict(op="pattern", track=0, id="A", length=3840,
                 notes=[[4 + i * 960, 830, key, 94] for i, key in enumerate([60, 67, 64, 62])]),
            dict(op="range", start=0, end=3840)])
        self.cli("render", "original.aims", "--check-signal", "--out", "original.wav")
        for name, depth in (("dry", 0), ("section", 92)):
            self.cli("edit", "original.aims", "--out", name + ".aims", "--ops", "-", ops=[
                dict(op="params", track=0, values={"Choir Depth": depth})])
            self.cli("validate", name + ".aims")
            self.cli("render", name + ".aims", "--check-signal", "--out", name + ".wav")
        self.assertTrue(self.pcm("original.wav") == self.pcm("dry.wav"))
        self.assertTrue(self.pcm("original.wav") != self.pcm("section.wav"))
        self.cli("render", "section.aims", "--out", "again.wav")
        self.assertTrue(self.pcm("section.wav") == self.pcm("again.wav"))
        (self.cwd / "choir.json").write_text(json.dumps(tones["Full Ahs"]), encoding="utf-8")
        result = self.cli("rebuild", "section.wav", "--fingerprint", "choir.json", "--out", "recall.aims")
        settings = result["instrument_matches"][0]["adjustments"]
        self.assertAlmostEqual(settings["Choir Depth"], 92, places=3)
        self.assertAlmostEqual(settings["Vowel"], 6, places=3)
        self.assertNotIn("render_feedback", result)

    def test_learn_and_replay_piano_tone(self):
        keys = [60, 64, 67, 72, 69, 65, 62, 60]
        self.cli("create", "--bpm", 120, "--ops", "-", "--out", "source.aims", ops=[
            dict(op="track", name="A", instrument="AI Piano", preset=0),
            dict(op="pattern", track=0, id="A", length=3840,
                 notes=[[24 + i * 480, 330, key, 74 + i * 5] for i, key in enumerate(keys)]),
            dict(op="range", start=0, end=3840)])
        self.cli("render", "source.aims", "--check-signal", "--out", "source.wav")
        self.cli("learn-tone", "source.wav", "--source", "AI Piano", "--name", "Study", "--out", "p.json")
        tone = json.loads((self.cwd / "p.json").read_text(encoding="utf-8-sig"))
        self.assertEqual((tone["format"], tone["name"], tone["instrument"]), ("Mutagen tone 1", "Study", "AI Piano"))
        self.assertEqual(len(tone["partials"]), 15)
        self.assertNotIn("source.wav", json.dumps(tone))
        self.assertNotIn("operations", tone)
        self.cli("rebuild", "source.wav", "--fingerprint", "p.json", "--out", "keys.aims")
        self.cli("validate", "keys.aims")
        project = json.loads((self.cwd / "keys.aims").read_text(encoding="utf-8-sig"))["project"]
        self.assertFalse(project["sample_assets"] or project["sample_clips"])
        self.assertEqual([t["instrument"] for t in project["tracks"]], ["AI Piano"])
        self.assertEqual([n["pitch"] for n in project["tracks"][0]["notes"]], keys)
        self.cli("render", "keys.aims", "--check-signal", "--out", "rebuilt.wav")
        tone["partials"][0] = -20
        (self.cwd / "bad.json").write_text(json.dumps(tone))
        self.cli("rebuild", "source.wav", "--fingerprint", "bad.json", "--out", "bad.aims", code=2)
        self.assertFalse((self.cwd / "bad.aims").exists())

    def test_sustained_melody(self):
        # The sixth harmonic overtakes the fundamental during a note.
        # All partials share a small pitch LFO and the same five attacks.
        import math
        import struct
        keys = [57, 62, 64, 59, 57]
        parts = self.cwd / "parts"
        parts.mkdir()
        for label, sweep in (("bright", True), ("steady", False)):
            samples = bytearray()
            for key in keys:
                hz = 440 * 2 ** ((key - 69) / 12)
                for i in range(38400):
                    t = i / 48000
                    p = math.tau * hz * t + .25 * math.sin(math.tau * 5 * t)
                    env = min(1, t / .045, (.8 - t) / .055)
                    b = min(1, max(0, (t - .08) / .105), (.8 - t) / .145) if sweep else 0
                    x = (1 - .985 * b) * math.sin(p) + b * math.sin(6*p)
                    x += .15 * math.sin(2*p) + .18 * math.sin(3*p) + .0675 * math.sin(4*p)
                    v = round(13200 * env * x)
                    samples.extend(struct.pack("<hh", v, v))
            for f in (self.cwd / "source.wav", parts / "vocals.wav"):
                with wave.open(str(f), "wb") as out:
                    out.setparams((2, 2, 48000, 0, "NONE", "not compressed"))
                    out.writeframes(samples)
            project = label + ".aims"
            result = self.cli("rebuild", "source.wav", "--stem-folder", "parts", "--out", project)
            info = result["source_parts"][0]
            self.assertEqual(info.get("sustained_selected", False), sweep)
            if sweep:
                self.assertGreater(info["sustained_pitch_fit"], info["melody_pitch_fit"])
                direct = self.cli("rebuild", "source.wav", "--separation", "off", "--out", "direct.aims")
                self.assertTrue(direct["render_feedback"]["sustained_melody"]["accepted"])
                dry = json.loads((self.cwd / "direct.aims").read_text(encoding="utf-8-sig"))["project"]
                self.assertEqual(len(dry["tracks"]), 1)
                self.assertEqual([n["pitch"] for n in dry["tracks"][0]["notes"]], keys)
            self.cli("validate", project)
            data = json.loads((self.cwd / project).read_text(encoding="utf-8-sig"))["project"]
            self.assertFalse(data["sample_clips"] or data["sample_assets"])
            self.assertEqual(len(data["tracks"]), 1)
            part = data["tracks"][0]
            self.assertFalse(part["rendered_audio_path"])
            self.assertEqual([n["pitch"] for n in part["notes"]], keys)
            ticks = 8 * data["bpm"]
            for i, note in enumerate(part["notes"]):
                self.assertAlmostEqual(note["start_tick"] / ticks, .8*i, delta=.05)
                self.assertAlmostEqual(note["duration_tick"] / ticks, .8, delta=.09)
            self.cli("render", project, "--check-signal", "--out", label + ".wav")

    def test_instrumental_stems(self):
        import shutil
        self.cli("create", "--bpm", 120, "--ops", "-", "--out", "input.aims", ops=[
            dict(op="track", name="X", instrument="AI Bass Guitar", preset=0),
            dict(op="pattern", track=0, id="X", length=3840,
                 notes=[[10 + i * 480, 320, key, 92] for i, key in enumerate([38, 38, 45, 41, 34, 34, 41, 38])]),
            dict(op="range", start=0, end=3840)])
        self.cli("render", "input.aims", "--check-signal", "--out", "mix.wav")
        parts = self.cwd / "parts"
        parts.mkdir()
        for filename in ("bass.wav", "vocals.wav"):
            shutil.copyfile(self.cwd / "mix.wav", parts / filename)
        data = self.cli("rebuild", "mix.wav", "--stem-folder", "parts", "--skip-vocals", "--out", "bass.aims")
        self.assertEqual(data["separation"], "provided")
        measured = data["render_feedback"]
        self.assertGreaterEqual(measured["before"]["envelope_rmse_db"], 0)
        if measured["accepted"]:
            self.assertLessEqual(measured["trial"]["envelope_rmse_db"],
                                 measured["before"]["envelope_rmse_db"] + .025)
        self.cli("validate", "bass.aims")
        self.cli("render", "bass.aims", "--out", "bass.wav", "--check-signal")
        self.assertEqual({x["stem"]: x["status"] for x in data["source_parts"]},
                         {"bass": "analysed", "vocals": "disabled"})
        self.assertTrue(data["instrument_matches"])
        self.assertEqual({x["stem"] for x in data["instrument_matches"]}, {"bass"})
        self.assertEqual((parts / "bass.wav").read_bytes(), (self.cwd / "mix.wav").read_bytes())

        # A loud unrelated vocal on the second half must not be used
        # as the mix target for an instrument-only import.
        import math
        import struct
        raw = self.pcm("mix.wav")
        added = bytearray()
        merged = bytearray()
        for i in range(len(raw) // 6):
            v = int(23000 * math.sin(i * math.tau * 430 / 48000)) if i >= 96000 else 0
            added.extend(struct.pack("<hh", v, v))
            for j in (6*i, 6*i + 3):
                sample = int.from_bytes(raw[j:j+3], "little", signed=True) // 256
                merged.extend(struct.pack("<h", max(-32768, min(32767, sample + v))))
        for path, pcm in ((parts / "vocals.wav", added), (self.cwd / "sung.wav", merged)):
            with wave.open(str(path), "wb") as writer:
                writer.setparams((2, 2, 48000, 0, "NONE", "not compressed"))
                writer.writeframes(pcm)
        muted = self.cli("rebuild", "sung.wav", "--stem-folder", "parts", "--bpm", 120,
                         "--skip-vocals", "--out", "muted.aims")
        self.assertIn("Balanced against the enabled stems", muted["separation_detail"])
        self.assertEqual({x["stem"] for x in muted["instrument_matches"]}, {"bass"})
        check = muted["render_feedback"]
        final = check["trial" if check["accepted"] else "before"]
        self.assertLess(final["level_error_db"], 1.5)
        self.assertLess(final["band_time_error"], .6)
        self.assertLess(final["pitch_time_error"], .7)

    def test_discovery(self):
        help_text = self.cli("--help")["help"]
        self.assertIn("stems", help_text)
        self.assertIn("Audio To VST/Midi", help_text)
        self.assertEqual(self.cli("--version")["project_version"], 13)
        self.assertTrue(self.cli("doctor")["offline"])
        items = self.cli("plugins")["items"]
        instruments = [i["id"] for i in items if i["kind"] == "instrument"]
        self.assertEqual((len(items), len(instruments)), (40, 26))
        self.assertEqual(sum(max(1, self.cli("presets", name)["total"]) for name in instruments), 213)
        for part in ("Brass", "Choir", "Electric Piano", "Harp", "Mallets", "Reeds", "Upright Bass"):
            self.assertIn("AI " + part, instruments)
        voices = self.cli("presets", "Virus Synth")
        self.assertEqual(voices["total"], 77)
        self.assertEqual(voices["items"][20]["name"], "Prodigy Sub Kick")
        self.assertEqual(voices["items"][35]["name"], "Astral Bass")
        self.assertEqual(voices["items"][75]["name"], "Firestarter Voice")
        self.assertEqual(voices["items"][76]["name"], "Firestarter Shout")
        additional = {"AI Delay": 6, "AI Chorus": 8, "AI Reverb": 8,
                      "AI Flanger": 3, "AI Phaser": 3, "AI Compressor": 12, "AI Parametric EQ": 2}
        for item in items:
            if item["kind"] == "effect":
                expected = 7 if item["id"] == "AI Gated Room" else 6
                self.assertEqual(self.cli("presets", item["id"])["total"], expected + additional.get(item["id"], 0))
        self.assertEqual(self.cli("presets", "AI Clean Guitar", "--offset", 2, "--limit", 1)["next_offset"], 3)
        self.assertEqual(self.cli("params", "AI Delay", "--search", "fx mix")["items"][0]["name"], "FX Mix")
        self.cli("params", "unbundled", code=5)
        self.cli("inspect", code=2)
        self.cli("validate", "missing.aims", code=3)
        self.cli("plugins", "--limit", 0, code=2)

    def test_guitar_player(self):
        guitar = "AI Clean Guitar"
        self.create()
        track = self.cli("inspect", "test.aims", "--track", 0)
        self.assertEqual(track["vsti_parameters"]["Tone profile"], 20)
        controls = {"Tone profile": 60, "Technique": 100/7, "Variation": 79, "Legato": 75,
                    "Slide time": 31.25, "Cabinet": 100, "Strum": 65}
        ops = [dict(op="track", instrument=guitar),
               dict(op="params", track=0, values={**controls, "Pickup": 43}),
               dict(op="preset", track=0, preset="Bridge lead"),
               dict(op="pattern", track=0, id="chord", notes=[[0, 480, n, 110] for n in (42, 49, 54)]),
               dict(op="range", start=0, end=720)]
        for name, extra in (("spread", []), ("straight", [dict(op="params", track=0, values={"Strum": 0})])):
            self.cli("create", "--ops", "-", "--out", name + ".aims", ops=ops + extra)
            self.cli("render", name + ".aims", "--out", name + ".wav", "--check-signal")
        track = self.cli("inspect", "spread.aims", "--track", 0)
        values = track["vsti_parameters"]
        self.assertNotIn("Pickup", values)
        for key, val in controls.items():
            self.assertAlmostEqual(values[key], val, places=4)
        self.assertNotEqual(self.pcm("spread.wav"), self.pcm("straight.wav"))

    def test_insert_groove(self):
        """Measure an actual VST3 delay against the same short, dry guitar note."""
        def first_peak(where, amount):
            name = f"repeat-{where}-{amount}"
            ops = [dict(op="track", instrument="AI Clean Guitar"),
                   dict(op="tempo", bpm=120, swing=amount),
                   dict(op="pattern", track=0, id="test", notes=[[480, 30, 62, 120]]),
                   dict(op="range", start=0, end=1440)]
            if where is not None:
                knobs = {"Timing Mode": 100, "FX Mix": 100, "Timing Division": 1100 / 18,
                         "Delay Right Division": 1100 / 18, "Delay Left Filter": 0, "Delay Right Filter": 0,
                         "Delay Feedback": 0, "Delay Right Feedback": 0}
                ops.append(dict(op="fx", track=where, chain=[dict(id="AI Delay", values=knobs)]))
            self.cli("create", "--out", name + ".aims", "--ops", "-", ops=ops)
            self.cli("render", name + ".aims", "--out", name + ".wav", "--rate", 48000, "--check-signal")
            pcm = self.pcm(name + ".wav")
            return max(range(0, len(pcm), 6), key=lambda n:
                       abs(int.from_bytes(pcm[n:n+3], "little", signed=True))) // 6

        dry = first_peak(None, 0)
        for where, percent in [(0, 0), (0, 50), ("master", 100)]:
            self.assertAlmostEqual(first_peak(where, percent) - dry, 12000 + 40 * percent, delta=1)

    def test_independent_inserts(self):
        self.create()
        chain = [dict(id="AI Delay", preset="Tape slap"), dict(id="AI Delay", preset="Dub throw"),
                 dict(id="AI Delay")]
        self.cli("edit", "test.aims", "--ops", "-", "--out", "doubles.aims", ops=[
            dict(op="fx", track=0, chain=chain), dict(op="fx", track="master", chain=chain)])
        raw = self.cli("inspect", "doubles.aims", "--raw")["project"]
        for p in [raw["tracks"][0]["vst_fx_parameters"], raw["master_fx_parameters"]]:
            self.assertNotEqual(p["AI Delay"]["Delay Feedback"], p["AI Delay #2"]["Delay Feedback"])
            self.assertEqual(p["AI Delay #3"], {})
        self.cli("render", "doubles.aims", "--out", "doubles.wav", "--check-signal")

    def test_stereo_width(self):
        self.create()
        for width in (0, 1.38, 2):
            target = f"width-{width}.aims"
            self.cli("edit", "test.aims", "--ops", "-", "--out", target,
                     ops=[dict(op="master", stereo_width=width)])
            raw = self.cli("inspect", target, "--raw")["project"]
            self.assertAlmostEqual(raw["stereo_width"], width, places=5)
        for width in (-0.1, 2.01):
            self.cli("edit", "test.aims", "--ops", "-", "--out", "bad-width.aims",
                     ops=[dict(op="master", stereo_width=width)], code=4)

    def test_effect_presets(self):
        self.create()
        self.cli("edit", "test.aims", "--ops", "-", "--out", "bus.aims", ops=[
            dict(op="fx", track=0, chain=[dict(id="AI Delay", preset="Tape slap", values={"FX Mix": 18})]),
            dict(op="fx", track="master", chain=[dict(id="AI Compressor", preset="Bus glue")])])
        raw = self.cli("inspect", "bus.aims", "--raw")["project"]
        delay = raw["tracks"][0]["vst_fx_parameters"]["AI Delay"]
        self.assertAlmostEqual(delay["FX Mix"], 18)
        self.assertAlmostEqual(delay["Delay Time"], 100 * (.09-.05) / 1.15, places=3)
        self.assertAlmostEqual(raw["master_fx_parameters"]["AI Compressor"]["Ratio"], 100 / 19, places=3)
        self.cli("render", "bus.aims", "--out", "bus.wav", "--check-signal")
        self.cli("edit", "bus.aims", "--ops", "-", "--dry-run", code=4, ops=[
            dict(op="fx", track="master", chain=[dict(id="AI Delay", preset="Missing sound")])])

    def test_attack_eq_recall(self):
        self.create()
        for label, settings in (("neutral", {}), ("explicit", {"Param EQ Attack 3": 50}),
                                ("accent", {"Param EQ Attack 3": 83, "Param EQ Attack 4": 75})):
            settings["Parametric EQ Mode"] = 100
            self.cli("edit", "test.aims", "--ops", "-", "--out", label+".aims", ops=[
                dict(op="fx", track=0, chain=[dict(id="AI Parametric EQ", values=settings)])])
            self.cli("render", label+".aims", "--out", label+".wav", "--check-signal")
        self.assertTrue(self.pcm("neutral.wav") == self.pcm("explicit.wav"))
        self.assertFalse(self.pcm("neutral.wav") == self.pcm("accent.wav"))
        self.cli("render", "accent.aims", "--out", "repeat.wav", "--check-signal")
        self.assertTrue(self.pcm("accent.wav") == self.pcm("repeat.wav"))

    def test_virus_full_note(self):
        # A nine-second note is longer than the maximum timed oscillator gate.
        # The new switch must preserve both the note-off and the release tail.
        setup = {"Osc Note Length Gate": 100, "Amp Attack": 0, "Amp Sustain": 100,
                 "Amp Release": 3, "FX Mix": 0, "Reverb Mix": 0, "Delay Send": 0,
                 "LFO1 Enabled": 0, "LFO2 Enabled": 0, "LFO3 Enabled": 0}
        self.cli("create", "--bpm", 120, "--ops", "-", "--out", "timed.aims", ops=[
            dict(op="track", name="Sustained", instrument="Virus Synth", preset=0),
            dict(op="params", track=0, values=setup),
            dict(op="pattern", track=0, id="A", length=9600, notes=[[0, 8640, 48, 100]]),
            dict(op="range", start=0, end=9600)])
        self.cli("edit", "timed.aims", "--ops", "-", "--out", "full.aims", ops=[
            dict(op="params", track=0, values={"Osc Full Note": 100})])
        for name in ("timed", "full"):
            self.cli("render", name + ".aims", "--rate", 44100, "--check-signal",
                     "--out", name + ".wav")
            pcm = self.pcm(name + ".wav")

            def peak(t):
                start = round(t * 44100) * 6
                return max(abs(int.from_bytes(pcm[i:i+3], "little", signed=True))
                           for i in range(start, start + 6 * 1100, 6))

            self.assertGreater(peak(1), 10000)
            if name == "full":
                self.assertGreater(peak(8.75), 10000)
                self.assertGreater(peak(9.01), 1000)
            else:
                self.assertLess(peak(8.75), 100)
            self.assertLess(peak(9.85), 100)

    def test_example(self):
        ops = self.cli("operations")["example"]
        (self.cwd / "input.json").write_text(json.dumps(ops), encoding="utf-8-sig")
        dest = "Démo 01.aims"
        data = self.cli("create", "--ops", "input.json", "--out", dest)
        self.assertEqual((data["notes"], data["sections"]), (6, 2))
        doc = self.cli("inspect", dest, "--raw")["project"]
        self.assertTrue(all(e["path"].startswith("@bundled/") for e in doc["vsti_rack"]))
        track = self.cli("inspect", dest, "--track", 0)
        self.assertEqual(track["vst_fx_parameters"]["AI Delay"]["FX Mix"], 18)
        self.assertEqual(track["vsti_parameters"]["Pickup"], 65)
        self.assertEqual(len(self.cli("inspect", dest, "--pattern", "A")["notes"]), 3)
        self.assertLess(self.cli("validate", dest)["seconds"], 4)
        audio = self.cli("render", dest, "--out", "demo.wav", "--check-signal")["files"][0]
        self.assertGreater(audio["peak"], 0.001)
        self.assertEqual(audio["frames"], round(data["seconds"] * 48000))

    def test_invalid_and_atomic(self):
        self.create()
        old = (self.cwd / "test.aims").read_bytes()
        change = dict(op="mix", track=0, volume=0.4)
        self.cli("edit", "test.aims", "--ops", "-", "--out", "test.aims", ops=[change], code=3)
        preview = self.cli("edit", "test.aims", "--ops", "-", "--dry-run", ops=[change])
        self.assertEqual(preview["tracks"][0]["volume"], 0.4)
        for op in [dict(change, vol=1), dict(change, track=1), dict(change, mute="true"),
                   dict(op="notes", id="A", notes=[[0, 60, 128, 100]]),
                   dict(op="params", track=0, values={"Nonexistent": 22}),
                   dict(op="automation", track=0, target="pan", points=[[0, 0], [0, 1]]),
                   dict(op="fx", track=0, chain=[{"id": "AI Piano"}])]:
            msg = self.cli("edit", "test.aims", "--ops", "-", "--out", "bad.aims", ops=[change, op], code=4)
            self.assertIn("ops[1]", msg)
        for point, reason in [([0.5, 0], "tick must be an integer"), ([0, "1"], "value must be a number"),
                              ([0, 1.01], "value must be a number"), ([0], "Expected [tick,value]")]:
            op = dict(op="automation", track=0, target="pan", points=[point])
            msg = self.cli("edit", "test.aims", "--ops", "-", "--out", "bad.aims", ops=[op], code=4)
            self.assertIn(reason, msg)
        self.cli("create", "--ops", "-", "--out", "bad.aims", ops="[{", code=4)
        self.assertFalse((self.cwd / "bad.aims").exists())
        self.assertEqual((self.cwd / "test.aims").read_bytes(), old)
        for key, value in [("bpm", 301), ("tracks", []), ("midi_sections", [{"track_index": 0, "pattern_id": "B"}])]:
            doc = json.loads(old)
            doc["project"][key] = value
            (self.cwd / "malformed.aims").write_text(json.dumps(doc))
            self.cli("validate", "malformed.aims", code=4)

    def test_state_and_preroll(self):
        self.create(preset="Velvet neck")
        self.assertEqual(self.cli("inspect", "test.aims")["tracks"][0]["name"], "Guitare été")
        self.cli("edit", "test.aims", "--ops", "-", "--out", "changed.aims",
                 ops=[dict(op="preset", track=0, preset=9)])
        self.cli("edit", "changed.aims", "--ops", "-", "--out", "recalled.aims",
                 ops=[{"op": "recall", "track": 0, "from": "test.aims", "source_track": 0}])
        for name in ["test", "changed", "recalled"]:
            self.cli("render", name + ".aims", "--out", name + ".wav", "--check-signal")
        original = self.pcm("test.wav")
        self.assertNotEqual(original, self.pcm("changed.wav"))
        self.assertEqual(original, self.pcm("recalled.wav"))
        self.cli("render", "test.aims", "--start", 480, "--end", 1440, "--out", "slice.wav")
        self.assertEqual(original[24000 * 6:72000 * 6], self.pcm("slice.wav"))
        self.cli("render", "test.aims", "--out", "test.wav", code=3)
        self.cli("render", "test.aims", "--start", 2000, "--out", "bad.wav", code=4)

    def test_offline_drum_render_is_repeatable(self):
        # The 909 snare and hats use noise. Each export must initialise the
        # instrument in offline mode, including when pre-rolling a range.
        self.cli("create", "--bpm", 120, "--out", "kit.aims", "--ops", "-", ops=[
            dict(op="track", instrument="AI Drum Machine", preset="Classic 909"),
            dict(op="pattern", track=0, id="kit", length=1920,
                 notes=[[0, 100, 36, 108], [240, 75, 41, 98], [480, 92, 38, 113],
                        [720, 80, 41, 88], [960, 90, 36, 113], [1440, 90, 38, 101]])])
        for name in ("first.wav", "second.wav"):
            self.cli("render", "kit.aims", "--out", name, "--end", 1920, "--check-signal")
        pcm = self.pcm("first.wav")
        self.assertTrue(pcm == self.pcm("second.wav"), "Repeated drum exports differ")
        self.cli("render", "kit.aims", "--out", "bar.wav", "--start", 480, "--end", 1440)
        self.assertTrue(pcm[24000 * 6:72000 * 6] == self.pcm("bar.wav"), "Pre-roll changed the kit")

    def test_generated_instrument_banks_are_repeatable(self):
        # Use separate host processes so each one builds its own sample banks.
        self.cli("create", "--out", "acoustic.aims", "--ops", "-", ops=[
            dict(op="track", instrument="AI Piano", preset="Felt Upright"),
            dict(op="pattern", track=0, id="keys", length=960,
                 notes=[[0, 400, 60, 90], [480, 400, 64, 101]]),
            dict(op="track", instrument="AI Bass Guitar", preset="Round Bass"),
            dict(op="pattern", track=1, id="bass", length=960, notes=[[240, 680, 36, 99]])])
        for name in ("first.wav", "second.wav"):
            self.cli("render", "acoustic.aims", "--out", name, "--end", 960, "--check-signal")
        self.assertTrue(self.pcm("first.wav") == self.pcm("second.wav"), "Generated banks changed on load")

    def test_stems_sound_and_signal(self):
        self.create("patch.aims")
        self.cli("create", "--out", "empty.aims")
        self.cli("render", "empty.aims", "--out", "silent.wav", "--check-signal", code=6)
        self.assertFalse((self.cwd / "silent.wav").exists())
        ops = [{"op": "sound", "from": "patch.aims", "track": 0},
               dict(op="pattern", id="B", track=0, notes=[[0, 420, 60, 98]]),
               dict(op="track", instrument="AI Piano"),
               dict(op="place", track=1, id="B"),
               dict(op="automation", track=1, target="vsti_parameter:Cutoff", points=[[0, 40], [480, 95]]),
               dict(op="fx", track="master", chain=[dict(id="AI Chorus", bypass=True)])]
        data = self.cli("edit", "empty.aims", "--ops", "-", "--out", "duo.aims", ops=ops)
        self.assertEqual(data["tracks"][0]["instrument"], "AI Clean Guitar")
        self.assertEqual(data["notes"], 2)
        rendered = self.cli("stems", "duo.aims", "--out", "stems", "--rate", 44100, "--end", 480, "--check-signal")
        self.assertEqual([f["frames"] for f in rendered["files"]], [22050, 22050])
        self.assertNotEqual(self.pcm("stems/000.wav"), self.pcm("stems/001.wav"))
        self.cli("render", "duo.aims", "--track", 0, "--out", "solo.wav", "--rate", 44100, "--end", 480)
        self.assertEqual(self.pcm("solo.wav"), self.pcm("stems/000.wav"))
        self.cli("stems", "duo.aims", "--out", "stems", code=3)
        self.assertFalse(list(self.cwd.glob(".mutagen-*")))

    def test_parallel_offline_mix(self):
        import os
        from unittest.mock import patch
        # Several instances of the same synth with independent MIDI, insert
        # tails, faders and a shared nonlinear master. End off a block boundary.
        ops = []
        for i in range(5):
            ops.extend([
                dict(op="track", instrument="AI Piano", preset=i % 2),
                dict(op="pattern", id=str(i), track=i,
                     notes=[[i*31, 311, 50+i, 88], [482+i, 133, 62+i, 106]]),
                dict(op="automation", track=i, target="volume", points=[[0, .2], [600+i, .57]]),
                dict(op="automation", track=i, target="vsti_parameter:Cutoff", points=[[0, 34+i], [490, 94-i]]),
                dict(op="fx", track=i, chain=[dict(id="AI Delay", values={"FX Mix": 20+i})])])
        ops.append(dict(op="fx", track="master", chain=[dict(id="AI Compressor", preset="Bus glue")]))
        self.cli("create", "--ops", "-", "--out", "multi.aims", ops=ops)
        for workers in (1, 2, 8):
            with patch.dict(os.environ, MUTAGEN_RENDER_THREADS=str(workers)):
                self.cli("render", "multi.aims", "--rate", 44100, "--end", 1201, "--out", f"{workers}.wav",
                         "--check-signal")
            self.assertEqual(self.pcm("1.wav"), self.pcm(f"{workers}.wav"))

    def test_insert_and_overload(self):
        self.create()
        self.cli("edit", "test.aims", "--ops", "-", "--out", "wet.aims",
                 ops=[dict(op="fx", track=0, chain=[dict(id="AI Delay", values={"FX Mix": 75})])])
        self.cli("render", "test.aims", "--out", "dry.wav")
        self.cli("render", "wet.aims", "--out", "wet.wav")
        self.cli("render", "wet.aims", "--start", 480, "--end", 1440, "--out", "middle.wav")
        self.assertNotEqual(self.pcm("wet.wav"), self.pcm("dry.wav"))
        self.assertEqual(self.pcm("middle.wav"), self.pcm("wet.wav")[24000 * 6:72000 * 6])
        self.cli("edit", "test.aims", "--ops", "-", "--out", "hot.aims",
                 ops=[dict(op="mix", track=0, gain_db=24, volume=2), dict(op="master", volume=2)])
        output = self.cli("render", "hot.aims", "--out", "hot.wav")["files"][0]
        self.assertGreater(output["over_samples"], 0)
        self.assertGreater(output["peak_dbfs"], 0)
        self.cli("render", "hot.aims", "--out", "clip.wav", "--check-signal", code=6)
        self.assertFalse((self.cwd / "clip.wav").exists())

    def test_change_instrument(self):
        self.create()
        self.cli("edit", "test.aims", "--ops", "-", "--out", "piano.aims", ops=[
            dict(op="automation", track=0, target="vsti_parameter:Pickup", points=[[0, 53]]),
            dict(op="mix", track=0, pan=-0.3),
            dict(op="instrument", track=0, instrument="AI Piano", preset="Felt Upright")])
        data = self.cli("validate", "piano.aims")["tracks"][0]
        self.assertEqual((data["instrument"], data["notes"], data["lanes"], data["pan"]),
                         ("AI Piano", 1, 0, -0.3))
        self.cli("render", "piano.aims", "--out", "solo.wav", "--rate", 96000, "--check-signal")

    def test_track_folders(self):
        self.cli("create", "--out", "folders.aims", "--ops", "-", ops=[
            dict(op="track", instrument="AI Piano", name="Inside"),
            dict(op="track", instrument="AI Piano", name="Outside"),
            dict(op="pattern", track=0, id="in", length=1920, notes=[[0,480,60,95]]),
            dict(op="pattern", track=1, id="out", length=1920, notes=[[480,480,67,95]]),
            dict(op="folder", id="keys", name="Keys", collapsed=True, solo=True),
            dict(op="mix", track=0, folder="keys"), dict(op="range", start=0, end=1920)])
        info = self.cli("validate", "folders.aims")
        self.assertEqual([t["audible"] for t in info["tracks"]], [True,False])
        self.assertTrue(info["folders"][0]["collapsed"])
        self.cli("edit", "folders.aims", "--out", "muted.aims", "--ops", "-", ops=[
            dict(op="folder", id="keys", mute=True), dict(op="mix", track=1, mute=True)])
        self.cli("render", "muted.aims", "--out", "silent.wav", "--check-signal", code=6)
        # Explicit track exports still work inside muted / soloed folders.
        self.cli("render", "muted.aims", "--track", 0, "--out", "inside.wav", "--check-signal")
        self.cli("edit", "muted.aims", "--out", "clear.aims", "--ops", "-", ops=[
            dict(op="all_switches", mute=False, solo=False)])
        clear = self.cli("validate", "clear.aims")
        self.assertEqual([t["audible"] for t in clear["tracks"]], [True,True])
        self.assertFalse(clear["folders"][0]["mute"] or clear["folders"][0]["solo"])
        self.cli("edit", "clear.aims", "--out", "ungrouped.aims", "--ops", "-", ops=[
            dict(op="folder", id="keys", remove=True)])
        removed = self.cli("validate", "ungrouped.aims")
        self.assertEqual(removed["folders"], [])
        self.assertEqual(removed["tracks"][0]["folder_id"], "")
        self.cli("edit", "clear.aims", "--dry-run", "--ops", "-", code=4, ops=[
            dict(op="mix", track=0, folder="missing")])

    def test_folder_combinations(self):
        info = self.cli("create", "--out", "groups.aims", "--ops", "-", ops=[
            dict(op="track", instrument="AI Piano", name="One"),
            dict(op="track", instrument="AI Piano", name="Two"),
            dict(op="track", instrument="AI Piano", name="Three"),
            dict(op="folder", id="empty", name="Empty", solo=True),
            dict(op="folder", id="group", name="Group"),
            dict(op="mix", track=0, folder="group", mute=True),
            dict(op="mix", track=1, folder="group")])
        # An empty soloed folder must not mute the mix.
        self.assertEqual([t["audible"] for t in info["tracks"]], [False, True, True])
        self.cli("edit", "groups.aims", "--out", "selected.aims", "--ops", "-", ops=[
            dict(op="folder", id="group", name="Renamed", solo=True, collapsed=True),
            dict(op="mix", track=2, solo=True)])
        info = self.cli("inspect", "selected.aims")
        self.assertEqual(info["folders"][1]["name"], "Renamed")
        self.assertEqual([t["audible"] for t in info["tracks"]], [False, True, True])
        info = self.cli("edit", "selected.aims", "--ops", "-", "--dry-run", ops=[
            dict(op="folder", id="group", mute=True), dict(op="all_switches", solo=False)])
        self.assertTrue(all(not item["solo"] for item in info["folders"] + info["tracks"]))
        self.assertEqual([t["audible"] for t in info["tracks"]], [False, False, True])
        info = self.cli("edit", "selected.aims", "--ops", "-", "--dry-run", ops=[
            dict(op="mix", track=1, folder=""), dict(op="all_switches", mute=False)])
        self.assertEqual([t["audible"] for t in info["tracks"]], [True, False, True])
        for bad in [dict(op="mix", track=0, folder=None), dict(op="all_switches"),
                    dict(op="folder", id="no_name"), dict(op="folder", id="group", mute=1)]:
            self.cli("edit", "groups.aims", "--ops", "-", "--dry-run", ops=[bad], code=4)
        doc = json.loads((self.cwd / "groups.aims").read_bytes())
        doc["project"]["track_folders"].append(doc["project"]["track_folders"][0])
        (self.cwd / "duplicate.aims").write_text(json.dumps(doc), encoding="utf-8")
        self.cli("validate", "duplicate.aims", code=4)

    def test_release_tools(self):
        if not INSTALLED:
            self.skipTest("requires --installed and an unpacked studio")
        from build_native_installers import project_version
        version = project_version()
        self.assertEqual(self.cli("--version")["version"], version)
        self.assertEqual((DATA / "VERSION.txt").read_text().strip().removeprefix("v"), version)
        for doc in ("Mutagen-CLI.md", "skills/mutagen-cli/SKILL.md", "docs/PersonalPads.md",
                    "skills/mutagen-cli/agents/openai.yaml", "scripts/generate_orbit_kicks.py"):
            self.assertGreater((DATA / doc).stat().st_size, 0)
        library = self.cwd / "Pad Library"
        subprocess.run([sys.executable, "-B", DATA / "scripts/import_pad_library.py",
                        DATA / "examples", "--output", library], cwd=self.cwd, check=True, timeout=45)
        rows = (library / "index.tsv").read_text(encoding="utf-8").splitlines()
        self.assertEqual([r.split("\t")[0] for r in rows], ["36"] * 4 + ["37"] * 4)
        self.assertEqual(len(list((library / "Audio").glob("*.wav"))), 4)

    def test_demos(self):
        projects = sorted((DATA / "Demos").glob("*.aims"))
        self.assertEqual(len(projects), 10)
        for project in projects:
            with self.subTest(demo=project.name):
                self.assertGreater(self.cli("validate", project)["notes"], 0)
        demo = projects[0]
        self.cli("edit", demo, "--ops", "-", "--out", "copy.aims", ops=[dict(op="mix", track=0, pan=0.1)])
        audio = self.cli("render", "copy.aims", "--out", "mix.wav", "--end", 1920, "--check-signal")
        self.assertGreater(audio["files"][0]["peak"], 0.001)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("exe", type=Path)
    parser.add_argument("--installed", action="store_true", help="Test the installed demos, importer and version")
    args = parser.parse_args()
    EXE = args.exe.resolve(strict=True)
    INSTALLED = args.installed
    DATA = Path(__file__).resolve().parents[1] / "distribution"
    if INSTALLED:
        DATA = EXE.parent.parent / "Resources" if sys.platform == "darwin" else EXE.parent
    unittest.main(argv=["test_mutagen_cli"], verbosity=2)
