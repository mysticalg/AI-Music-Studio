"""Stage ten songs and the original kit without merging in a private library."""
from pathlib import Path
import os
import shutil
import subprocess
import sys


def check_windows_plugins(repo: Path, bundles: Path) -> None:
    """Require one module and manifest per product before any recursive copy."""
    from build_bundled_vsti import check_bundle_tree
    from build_instrument_group import group_targets

    check_bundle_tree(bundles)
    cmake = repo / "plugins/AdvancedVSTi/CMakeLists.txt"
    products = [name for group in range(1, 6) for _, name in group_targets(cmake, group)]
    expected = {f"{name}.vst3/Contents/{entry}" for name in products
                for entry in ("Resources/moduleinfo.json", f"x86_64-win/{name}.vst3")}
    actual = {file.relative_to(bundles).as_posix() for file in bundles.rglob("*") if file.is_file()}
    if actual != expected:
        raise ValueError(f"Expected only 31 clean x64 plug-ins: {len(expected - actual)} missing files, "
                         f"{len(actual - expected)} unexpected files")


def stage_runtime(repo: Path, stage: Path) -> None:
    # Use the matching Visual Studio redistributable, never the system DLLs.
    where = Path(os.environ["ProgramFiles(x86)"]) / "Microsoft Visual Studio/Installer/vswhere.exe"
    vs = subprocess.check_output([str(where), "-latest", "-products", "*", "-requires",
                                  "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                                  "-property", "installationPath"], text=True).strip()
    base = Path(vs) / "VC/Redist/MSVC"
    versions = sorted((p for p in base.iterdir() if p.name[0].isdigit()),
                      key=lambda p: tuple(map(int, p.name.split("."))), reverse=True)
    for version in versions:
        for crt in version.glob("x64/Microsoft.VC*.CRT"):
            dlls = [crt / name for name in ("msvcp140.dll", "vcruntime140.dll", "vcruntime140_1.dll")]
            if all(p.is_file() for p in dlls):
                for dll in dlls:
                    shutil.copy2(dll, stage / dll.name)
                shutil.copy2(repo / ".cache/JUCE/LICENSE.md", stage / "JUCE-LICENSE.md")
                return
    raise FileNotFoundError("Install the Visual Studio x64 C++ redistributable build files")


def stage_studio_content(repo: Path, stage: Path, *, mac_app: bool = False) -> None:
    content = repo / "distribution"
    songs = sorted((content / "Demos").glob("*.aims"))
    sounds = sorted((content / "StudioKit").rglob("Studio *.wav"))
    if len(songs) != 10 or len(sounds) != 59:
        raise ValueError("Incomplete Studio demo content")
    vsti = stage / "Contents/PlugIns" if mac_app else stage / "vsti"
    if len(list(vsti.glob("*.vst3"))) != 31:
        raise ValueError("The studio requires 18 instruments and 13 effects")
    if sys.platform == "win32":
        stage_runtime(repo, stage)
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
    root, stage, source = map(Path, sys.argv[1:])
    check_windows_plugins(root, source)
    shutil.copytree(source, stage / "vsti")
    stage_studio_content(root, stage)
