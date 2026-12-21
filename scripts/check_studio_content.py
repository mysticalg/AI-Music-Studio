"""Check --verify-content output from the installed app on all three platforms."""
from pathlib import Path
import sys


def verify_content(output: str) -> None:
    lines = output.splitlines()
    expected = (
        "Instruments=26 effects=14 demos=10",
        "Factory programs=213",
        "Recorded voices=46",
        "Embedded kits=12 sounding=276/276",
        "Session voices=9 sounding=9/9",
        "AI VEC1 Drum Pads programs=1 sounding=23/23",
    )
    for result in expected:
        if lines.count(result) != 1:
            raise RuntimeError(f"Expected one verification result for {result}")
    for label, count in ((" pitch=ok notes=8", 5),
                         (" FX signal=ok recall=ok bypass=ok", 14),
                         (".aims bpm=", 10)):
        names = [line.split(label)[0] for line in lines if label in line]
        if len(names) != count or len(set(names)) != count:
            raise RuntimeError(f"Expected {count} distinct checks with {label}, got {names}")


if __name__ == "__main__":
    verify_content(Path(sys.argv[1]).read_text(encoding="utf-8"))
