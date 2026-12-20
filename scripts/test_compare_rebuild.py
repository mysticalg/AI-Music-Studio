"""Contract tests for comparing rendered Audio to VST/MIDI projects."""
import json
import math
from pathlib import Path
import tempfile
import unittest

try:
    import numpy as np
    import soundfile as sf
    from scipy import signal
except ModuleNotFoundError:
    np = None
else:
    if __package__:
        from .compare_rebuild import compare, validate_editable
    else:
        from compare_rebuild import compare, validate_editable


@unittest.skipIf(np is None, "Install numpy, scipy and soundfile to run the spectral tests")
class CompareRebuild(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        # Cross several analysis blocks and include a partial final hop.
        seconds = np.arange(51401) / 48000.
        self.wave = np.stack([.3 * np.sin(2 * np.pi * 440 * seconds),
                              .1 * np.cos(2 * np.pi * 5200 * seconds)], axis=1).astype('f')
        self.source = self.write(self.wave, "input.wav")

    def write(self, data, name="render.wav", rate=48000):
        path = self.root / name
        sf.write(path, data, rate, subtype="FLOAT")
        return path

    def test_identity_and_polarity(self):
        for sign in (1, -1):
            result = compare(self.source, self.write(sign * self.wave))
            self.assertEqual(result["sample_identical"], sign == 1)
            self.assertTrue(result["spectrogram_identical"])
            self.assertEqual(result["mean_convergence"], 0.)
            self.assertEqual(len(result["resolutions"]), 3)
            for measure in result["resolutions"]:
                self.assertEqual(measure["weighted_log_rmse_db"], 0.)
                self.assertEqual(measure["frames"], math.ceil(len(self.wave) / measure["hop"]))
                self.assertTrue(measure["identical_magnitudes"])

    def test_gain_and_channels_are_scored(self):
        result = compare(self.source, self.write(.5 * self.wave))
        self.assertAlmostEqual(result["mean_convergence"], .5, places=6)
        for measure in result["resolutions"]:
            # The -80 dB floor clips the difference in a few very quiet bins.
            self.assertAlmostEqual(measure["weighted_log_rmse_db"], -20 * math.log10(.5), delta=.01)
        swapped = compare(self.source, self.write(self.wave[:, ::-1]))
        self.assertFalse(swapped["spectrogram_identical"])
        self.assertGreater(swapped["mean_convergence"], 1.)

    def test_timing_and_length_are_scored(self):
        for y, ms in ((self.wave[:-4800], -100), (np.pad(self.wave, ((4800, 0), (0, 0))), 100)):
            result = compare(self.source, self.write(y))
            self.assertFalse(result["spectrogram_identical"])
            self.assertGreater(result["mean_convergence"], .1)
            self.assertAlmostEqual(result["duration_error_ms"], ms)
        changed = self.wave.copy()
        changed[-1] = -1.5
        result = compare(self.source, self.write(changed))
        self.assertEqual(result["above_full_scale"], 2)
        self.assertTrue(all(not v["identical_magnitudes"] for v in result["resolutions"]))

    def test_silence_nonfinite_and_resampling(self):
        empty = self.write(np.zeros_like(self.wave))
        with self.assertRaisesRegex(ValueError, "Silent reference"):
            compare(empty, self.source)
        self.assertEqual(compare(self.source, empty)["mean_convergence"], 1.)
        with self.assertRaisesRegex(ValueError, "finite"):
            compare(self.source, self.write(np.full(50, np.nan)))
        mono = self.wave[::2, 0]
        stereo = signal.resample_poly(mono, 2, 1)
        result = compare(self.write(mono, "mono.wav", 24000),
                         self.write(np.stack([stereo, stereo], axis=1)))
        self.assertTrue(result["sample_identical"])

    def test_project_cannot_substitute_recorded_audio(self):
        path = self.root / "edit.aims"
        def save(**overrides):
            project = dict(tracks=[{"notes": [{}, {}]}])
            project.update(overrides)
            path.write_text(json.dumps({"project": project}), encoding="utf-8")
            return validate_editable(path)
        self.assertEqual(save(), {"tracks": 1, "notes": 2})
        for field in ("sample_assets", "sample_clips"):
            with self.assertRaisesRegex(ValueError, "audio clips"):
                save(**{field: [{}]})
        with self.assertRaisesRegex(ValueError, "audio clips"):
            save(tracks=[{"notes": [{}], "rendered_audio_path": "source.wav"}])
        with self.assertRaisesRegex(ValueError, "No editable"):
            save(tracks=[{"notes": []}])


if __name__ == "__main__":
    unittest.main()
