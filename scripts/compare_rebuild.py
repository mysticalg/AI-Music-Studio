"""Compare a reference with a *rendered* rebuild. Requires numpy, scipy and soundfile."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import fft, signal


def stereo(path, rate):
    x, sr = sf.read(path, always_2d=True, dtype="float32")
    if len(x) == 0 or x.shape[1] not in (1, 2) or not np.isfinite(x).all():
        raise ValueError(f"Expected finite mono or stereo audio in {path}")
    if sr != rate:
        common = math.gcd(sr, rate)
        x = signal.resample_poly(x, rate // common, sr // common, axis=0)
    if x.shape[1] == 1:
        x = x.repeat(2, axis=1)
    return np.ascontiguousarray(x)


def distance(reference, render, size, rate):
    # Compare channel magnitudes on the clock of the recording. No gain
    # normalisation, alignment search, best-channel choice or silence trim.
    hop = size // 4
    window = signal.windows.hann(size, sym=False).astype(np.float32)
    floor = window.sum() * 0.5 * 1.e-4  # -80 dBFS bin-centred tone
    frequencies = fft.rfftfreq(size, 1 / rate)
    limits = [0, 120, 350, 1200, 3500, 8000, rate // 2 + 1]
    regions = np.searchsorted(frequencies, limits)
    source = played = cross = delta = log_error = weight = 0.
    energies = np.zeros((3, len(frequencies)))
    exact = True
    frames = 0
    count = max(len(reference), len(render))

    def spectra(x, start, length):
        # Bound peak memory even for long arrangements.
        block = np.zeros((length, 2), dtype=np.float32)
        a, b = max(0, start), min(len(x), start + length)
        if b > a:
            block[a - start:b - start] = x[a:b]
        slices = np.lib.stride_tricks.sliding_window_view(block, size, axis=0)[::hop]
        return np.abs(fft.rfft(slices * window, axis=-1))

    for i in range(0, count, 192 * hop):
        start = i - size // 2
        n = min(192, (count - i + hop - 1) // hop)
        a = spectra(reference, start, size + (n - 1) * hop)
        b = spectra(render, start, size + (n - 1) * hop)
        exact &= np.array_equal(a, b)
        frames += n
        energies[0] += np.sum(a * a, axis=(0, 1), dtype=np.float64)
        energies[1] += np.sum(b * b, axis=(0, 1), dtype=np.float64)
        energies[2] += np.sum((a - b) ** 2, axis=(0, 1), dtype=np.float64)
        cross += np.sum(a * b, dtype=np.float64)
        # Weight by the larger amplitude so missing notes AND spurious
        # notes count. Ignore bins below the common measurement floor.
        w = np.maximum(np.maximum(a, b) - floor, 0.)
        error = 20 * np.log10(np.maximum(a, floor) / np.maximum(b, floor))
        log_error += np.sum(w * error * error, dtype=np.float64)
        weight += np.sum(w, dtype=np.float64)
    source, played, delta = energies.sum(axis=1)
    if source <= 0:
        raise ValueError("Silent reference")
    result = {
        "fft": size, "hop": hop, "frames": frames,
        "identical_magnitudes": bool(exact and len(reference) == len(render)),
        "spectral_convergence": math.sqrt(delta / source),
        "magnitude_cosine": min(1., cross / math.sqrt(source * played)) if played else 0.,
        "weighted_log_rmse_db": math.sqrt(log_error / weight) if weight else 0.,
        "bands": [],
    }
    for index, (a, b) in enumerate(zip(regions, regions[1:])):
        x, y, d = energies[:, a:b].sum(axis=1)
        result["bands"].append({
            "from_hz": limits[index], "to_hz": min(limits[index + 1], rate // 2),
            "level_delta_db": 10 * math.log10((y + 1.e-18) / (x + 1.e-18)),
            "spectral_convergence": math.sqrt(d / x) if x else None,
        })
    return result


def compare(source, output, rate=48000, sizes=(256, 1024, 4096)):
    x, y = stereo(source, rate), stereo(output, rate)
    resolutions = [distance(x, y, size, rate) for size in sizes]
    return {
        "sample_rate": rate, "original_frames": len(x), "render_frames": len(y),
        "duration_error_ms": 1000 * (len(y) - len(x)) / rate,
        "peak": float(np.max(np.abs(y))), "above_full_scale": int((np.abs(y) > 1.).sum()),
        "sample_identical": bool(np.array_equal(x, y)),
        "spectrogram_identical": all(v["identical_magnitudes"] for v in resolutions),
        "mean_convergence": sum(v["spectral_convergence"] for v in resolutions) / len(resolutions),
        "resolutions": resolutions,
    }


def validate_editable(path):
    project = json.loads(path.read_text(encoding="utf-8-sig"))["project"]
    tracks = project["tracks"]
    if project.get("sample_assets") or project.get("sample_clips") or any(
        t.get("rendered_audio_path") for t in tracks
    ):
        raise ValueError("This project uses audio clips, sample assets or rendered tracks")
    notes = sum(len(t["notes"]) for t in tracks)
    if not notes:
        raise ValueError("No editable notes")
    return {"tracks": len(tracks), "notes": notes}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("render", type=Path)
    parser.add_argument("--project", type=Path, help="Reject projects that reference recorded audio")
    args = parser.parse_args()
    summary = compare(args.original, args.render)
    if args.project:
        summary["project"] = validate_editable(args.project)
    print(json.dumps(summary, indent=2, allow_nan=False))
