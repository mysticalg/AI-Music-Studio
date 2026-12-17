"""Local-only stem worker embedded in the desktop and CLI builds.

Usage: python -I separate.py input.wav empty-work-dir auto|htdemucs|htdemucs_6s
No model discovery on the network. Only the two known official checkpoints
are accepted. Never treat source media, a project, or a preset as a model.
"""
import contextlib
import hashlib
import importlib.util
import math
import os
from pathlib import Path
import sys

MODELS = {
    "htdemucs": ("955717e8-8726e21a.th", "8726e21a993978c7ba086d3872e7608d7d5bfca646ca4aca459ffda844faa8b4"),
    "htdemucs_6s": ("5c90dfd2-34c22ccb.th", "34c22ccb381c6f9fdbf324f04e1e2fe21aaaf293f5ded163a162697ff9a02ddd"),
}


def available(request):
    for package in ("demucs", "torch", "torchaudio", "soundfile", "numpy"):
        if importlib.util.find_spec(package) is None:
            raise RuntimeError("Missing Python package " + package)
    import torch
    cache = Path(torch.hub.get_dir()) / "checkpoints"
    for key in (("htdemucs", "htdemucs_6s") if request == "auto" else (request,)):
        filename, expected = MODELS[key]
        path = cache / filename
        if not path.is_file():
            continue
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1 << 20), b""):
                digest.update(block)
        if digest.hexdigest() == expected:
            return key, path
    raise RuntimeError("No verified " + request + " checkpoint in the local Torch cache")


def separate(source, out, request):
    key, checkpoint = available(request)
    import numpy as np
    import torch
    import torchaudio.functional as af
    import soundfile as sf
    from demucs.apply import apply_model
    from demucs.states import load_model

    torch.set_num_threads(min(5, max(1, (os.cpu_count() or 4) // 2)))
    torch.set_num_interop_threads(1)
    torch.manual_seed(0)
    with torch.inference_mode(), contextlib.ExitStack() as stack:
        # Check the full SHA-256 before any pickle deserialization.
        model = load_model(torch.load(checkpoint, map_location="cpu", weights_only=False)).eval()
        rate = model.samplerate
        device = "cpu"
        if torch.cuda.is_available():
            try:
                if torch.cuda.mem_get_info()[0] > 3 * 2 ** 30:
                    device = "cuda"
            except RuntimeError:
                pass
        inp = stack.enter_context(sf.SoundFile(source))
        n, sr = len(inp), inp.samplerate
        if n < 1 or inp.channels not in (1, 2):
            raise ValueError("Expected non-empty mono or stereo audio")
        sinks = [stack.enter_context(sf.SoundFile(out / (role + ".wav"), mode="x",
                 samplerate=rate, channels=2, subtype="FLOAT")) for role in model.sources]
        # One gain reference for the whole performance. A chunk boundary must
        # never reset the dynamics. Bound both CPU and GPU memory on long songs.
        power, count, dc = 0., 0, 0.
        for audio in inp.blocks(blocksize=sr, dtype="float32", always_2d=True):
            dc += float(np.sum(audio, dtype=np.float64))
            power += float(np.sum(audio * audio, dtype=np.float64))
            count += audio.size
        dc /= count
        gain = max(1e-7, math.sqrt(max(0., power / count - dc * dc)))
        step, pad = 36 * sr, 3 * sr
        for start in range(0, n, step):
            (out / "progress").write_text(str(round(1000 * start / n)), encoding="ascii")
            end = min(n, start + step)
            a, b = max(0, start - pad), min(n, end + pad)
            inp.seek(a)
            x = torch.from_numpy(inp.read(b - a, dtype="float32", always_2d=True).T.copy())
            if x.shape[0] == 1:
                x = x.repeat(2, 1)
            if sr != rate:
                x = af.resample(x, sr, rate)
            x = (x - dc) / gain

            def run(target):
                return apply_model(model, x[None], split=True, shifts=0, overlap=.25,
                                   device=target, progress=False)[0].cpu()
            try:
                separated = run(device)
            except RuntimeError:
                if device == "cpu":
                    raise
                model.cpu()
                device = "cpu"
                separated = run(device)
            begin = round((start - a) * rate / sr)
            stop = begin + round(end * rate / sr) - round(start * rate / sr)
            for sink, signal in zip(sinks, separated):
                block = (signal[:, begin:stop] * gain).T.contiguous().numpy()
                if len(block) != stop - begin or not np.isfinite(block).all():
                    raise RuntimeError("Invalid stem audio")
                sink.write(block)
    (out / "done").write_text(key + "\n" + device, encoding="ascii")


if __name__ == "__main__":
    src, dest, mode = sys.argv[1:]
    folder = Path(dest)
    folder.mkdir(exist_ok=True, parents=True)
    try:
        separate(src, folder, mode)
    except Exception as exc:
        (folder / "error").write_text(str(exc)[:500], encoding="utf-8")
        raise
