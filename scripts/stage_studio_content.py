"""Stage ten songs and the original kit without merging in a private library."""
from pathlib import Path
import shutil
import sys


def stage_studio_content(repo: Path, stage: Path, *, mac_app: bool = False) -> None:
    content = repo / "distribution"
    songs = sorted((content / "Demos").glob("*.aims"))
    sounds = sorted((content / "StudioKit").rglob("Studio *.wav"))
    if len(songs) != 10 or len(sounds) != 59:
        raise ValueError("Incomplete Studio demo content")
    vsti = stage / "Contents/PlugIns" if mac_app else stage / "vsti"
    resources = vsti / "AI VEC1 Drum Pads.vst3" / "Contents" / "Resources"
    if not resources.parent.is_dir():
        raise ValueError("Missing Studio drum player")
    if any(p.suffix.lower() in {".wav", ".sfz", ".sf2", ".mid", ".fxb", ".flac"} for p in vsti.rglob("*")):
        raise ValueError("Use a clean release tree without external samples or banks")
    data = stage / "Contents/Resources" if mac_app else stage
    demos = data / "Demos"
    demos.mkdir(exist_ok=True)
    for song in songs:
        shutil.copy2(song, demos / song.name)
    shutil.copy2(content / "Read Me.txt", data / "Read Me.txt")
    for sound in sounds:
        destination = resources / "VEC1" / sound.relative_to(content / "StudioKit")
        destination.parent.mkdir(exist_ok=True, parents=True)
        shutil.copy2(sound, destination)


if __name__ == "__main__":
    stage_studio_content(Path(sys.argv[1]), Path(sys.argv[2]))
