"""Keep development measurements out of the installer and the checkout."""

from pathlib import Path
import os

here = Path(__file__).resolve().parent
repo = here.parents[1]
cache = Path(
    os.environ.get(
        "MUTAGEN_CALIBRATION_CACHE", repo / ".cache" / "instrument-calibration"
    )
).resolve()
analysis = Path(os.environ.get("MUTAGEN_PROBE_CACHE", cache / "analysis")).resolve()
analysis.mkdir(parents=True, exist_ok=True)


def host():
    return Path(os.environ["MUTAGEN_CLI"]).resolve(strict=True)
