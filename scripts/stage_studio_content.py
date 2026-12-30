"""Stage ten songs and the original kit without merging in a private library."""
from pathlib import Path
import os
import platform
import shutil
import subprocess
import sys


def check_plugin_roster(repo: Path, bundles: Path, system: str | None = None) -> set[str]:
    """Keep the Windows bridge products out of the native macOS/Linux roster."""
    from build_bundled_vsti import expected_plugin_count, legacy_bridge_products
    from build_instrument_group import group_targets

    system = system or platform.system()
    cmake = repo / "plugins/AdvancedVSTi/CMakeLists.txt"
    products = [name for group in range(1, 6) for _, name in group_targets(cmake, group)]
    products.extend(name for _, name in legacy_bridge_products(system))
    expected = {name + ".vst3" for name in products}
    actual = {bundle.name for bundle in bundles.glob("*.vst3") if bundle.is_dir()}
    if len(expected) != expected_plugin_count(system) or actual != expected:
        raise ValueError(f"Expected the {system} roster of {expected_plugin_count(system)} plug-ins: "
                         f"{len(expected - actual)} missing, {len(actual - expected)} unexpected")
    return set(products)


def check_windows_plugins(repo: Path, bundles: Path) -> None:
    """Require exact clean modules, manifests and bridge runtime/notices."""
    from build_bundled_vsti import check_bundle_tree, LEGACY_BRIDGE_PRODUCTS, LEGACY_BRIDGE_RESOURCES

    check_bundle_tree(bundles)
    products = check_plugin_roster(repo, bundles, "Windows")
    expected = {f"{name}.vst3/Contents/{entry}" for name in products
                for entry in ("Resources/moduleinfo.json", f"x86_64-win/{name}.vst3")}
    expected.update(f"{name}.vst3/Contents/Resources/{resource}"
                    for _, name in LEGACY_BRIDGE_PRODUCTS for resource in LEGACY_BRIDGE_RESOURCES)
    actual = {file.relative_to(bundles).as_posix() for file in bundles.rglob("*") if file.is_file()}
    if actual != expected:
        raise ValueError(f"Expected only 42 clean x64 plug-ins and their bridge runtimes: {len(expected - actual)} missing files, "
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


def stage_tools(repo: Path, data: Path, binary_dir: Path, cli: Path) -> None:
    """Copy only the release tools and the four synthesised example sounds."""
    if not cli.is_file() or not os.access(cli, os.X_OK):
        raise ValueError(f"Missing executable command-line tool: {cli}")
    shutil.copy2(cli, binary_dir / cli.name)
    plugin = repo / "plugins/AdvancedVSTi"
    files = [
        (repo / "native/app/CLI.md", "Mutagen-CLI.md"),
        (repo / "native/app/AudioRebuild.md", "docs/AudioRebuild.md"),
        (plugin / "tools/Recitals.md", "docs/Recitals.md"),
        (repo / "native/app/skills/mutagen-cli/SKILL.md", "skills/mutagen-cli/SKILL.md"),
        (repo / "native/app/skills/mutagen-cli/agents/openai.yaml", "skills/mutagen-cli/agents/openai.yaml"),
    ]
    for path in ("docs/PersonalPads.md", "scripts/import_pad_library.py",
                 "scripts/test_pad_library.py", "scripts/generate_orbit_kicks.py"):
        files.append((plugin / path, path))
    for name in ("01 - Clean glide", "02 - Short pulse", "03 - Dark matter", "04 - Hard edge"):
        path = f"examples/Orbit/Kicks/Orbit {name}.wav"
        files.append((plugin / path, path))
    for source, relative in files:
        destination = data / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        if relative == "Mutagen-CLI.md":
            text = destination.read_text(encoding="utf-8")
            destination.write_text(text.replace("](AudioRebuild.md)", "](docs/AudioRebuild.md)"), encoding="utf-8")


def stage_studio_content(repo: Path, stage: Path, cli: Path, *, mac_app: bool = False) -> None:
    content = repo / "distribution"
    songs = sorted((content / "Demos").glob("*.aims"))
    sounds = sorted((content / "StudioKit").rglob("Studio *.wav"))
    if len(songs) != 10 or len(sounds) != 59:
        raise ValueError("Incomplete Studio demo content")
    vsti = stage / "Contents/PlugIns" if mac_app else stage / "vsti"
    check_plugin_roster(repo, vsti)
    if sys.platform == "win32":
        stage_runtime(repo, stage)
    resources = vsti / "AI VEC1 Drum Pads.vst3" / "Contents" / "Resources"
    if not resources.parent.is_dir():
        raise ValueError("Missing Studio drum player")
    if any(p.suffix.lower() in {".wav", ".sfz", ".sf2", ".mid", ".fxb", ".flac"} for p in vsti.rglob("*")):
        raise ValueError("Use a clean release tree without external samples or banks")
    data = stage / "Contents/Resources" if mac_app else stage
    stage_tools(repo, data, stage / "Contents/MacOS" if mac_app else stage, cli)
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
    root, stage, source, cli = map(Path, sys.argv[1:])
    check_windows_plugins(root, source)
    shutil.copytree(source, stage / "vsti")
    stage_studio_content(root, stage, cli)
