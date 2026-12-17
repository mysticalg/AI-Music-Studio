"""Make native, relocatable macOS and Linux releases from the studio build.

Run with Python 3.12+ on the target OS. All staging happens in a fresh
temporary directory. No plug-ins are installed into a shared VST3 folder.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import platform
import plistlib
import re
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path

from build_instrument_group import group_targets
from build_release_package import normalize_arch
from stage_studio_content import stage_studio_content

ROOT = Path(__file__).resolve().parents[1]


def execute(*args: str | Path, cwd: Path | None = None) -> None:
    subprocess.run([str(item) for item in args], cwd=cwd, check=True)


def project_version() -> str:
    source = (ROOT / "native/app/CMakeLists.txt").read_text()
    return re.search(r"project\(AIMusicStudioNative VERSION (\d+\.\d+\.\d+)\)", source)[1]


def unpack_instruments(files: Path, target: Path) -> None:
    target.mkdir(parents=True, exist_ok=True)
    for group in range(1, 6):
        names = {name + ".vst3" for _, name in group_targets(ROOT / "plugins/AdvancedVSTi/CMakeLists.txt", group)}
        with tarfile.open(files / f"vst3-{group}.tar.gz", "r:gz") as archive:
            if {item.name.split("/")[0] for item in archive} != names:
                raise ValueError(f"Unexpected VST3 roster in group {group}")
            if any(not (item.isfile() or item.isdir()) for item in archive):
                raise ValueError("Only self-contained VST3 files and directories are supported")
            archive.extractall(target, filter="data")
    bundles = list(target.glob("*.vst3"))
    if len(bundles) != 40 or not all((b / "Contents").is_dir() for b in bundles):
        raise ValueError("Missing native instruments or effects")


def stage(files: Path, payload: Path, mac: bool) -> Path:
    app = payload / "Mutagen.app" if mac else payload / "Mutagen"
    if mac:
        shutil.copytree(files / "Mutagen.app", app)
        data = app / "Contents/Resources"
        instruments = app / "Contents/PlugIns"
        binary = app / "Contents/MacOS/Mutagen"
    else:
        app.mkdir(parents=True)
        data = app
        instruments = app / "vsti"
        binary = app / "Mutagen"
        shutil.copy2(files / "Mutagen", binary)
    if not os.access(binary, os.X_OK):
        raise ValueError(f"Not executable: {binary}")
    unpack_instruments(files, instruments)
    stage_studio_content(ROOT, app, files / "mutagen-cli", mac_app=mac)
    shutil.copy2(files / "JUCE-LICENSE.md", data)
    (data / "VERSION.txt").write_text(project_version() + "\n", encoding="ascii")
    if len(list(instruments.rglob("*.wav"))) != 59:
        raise ValueError("The original Studio Kit has exactly 59 WAV files")
    return app


def macos(app: Path, output: Path, version: str, scratch: Path) -> list[Path]:
    arch = normalize_arch()
    prefix = f"Mutagen-v{version}-macos-{arch}"
    package, portable = output / (prefix + ".pkg"), output / (prefix + ".zip")
    with (app / "Contents/Info.plist").open("rb") as f:
        info = plistlib.load(f)
    if info["CFBundleShortVersionString"] != version or info["CFBundleIdentifier"] != "com.mutagen.native":
        raise ValueError("Unexpected studio bundle version or identity")

    # Inserting the original kit changes the resource seal of its VST3.
    # Seal nested code first. This is an ad hoc signature, not Developer ID.
    nested = sorted((app / "Contents/PlugIns").glob("*.vst3"))
    for bundle in [*nested, app / "Contents/MacOS/mutagen-cli", app]:
        execute("codesign", "--force", "--sign", "-", "--timestamp=none", bundle)
    execute("codesign", "--verify", "--deep", "--strict", "--verbose=2", app)
    components = scratch / "components.plist"
    components.write_bytes(plistlib.dumps([{
        "RootRelativeBundlePath": app.name,
        "BundleIsRelocatable": False,
        "BundleIsVersionChecked": True,
        "BundleHasStrictIdentifier": True,
        "BundleOverwriteAction": "upgrade",
    }]))
    execute("pkgbuild", "--root", app.parent, "--identifier", "com.mutagen.native.pkg",
            "--version", version, "--install-location", "/Applications",
            "--component-plist", components, "--ownership", "recommended", package)
    execute("ditto", "-c", "-k", "--keepParent", app, portable)
    return [package, portable]


def linux_dependencies(app: Path, scratch: Path) -> str:
    # Generate the compiler/ABI limits from the actual host and shared objects.
    # JUCE additionally opens a number of X11 and audio libraries dynamically.
    work = scratch / "dependencies"
    (work / "debian").mkdir(parents=True)
    (work / "debian/control").write_text("Source: mutagen\nSection: sound\n\nPackage: mutagen\nArchitecture: any\n")
    binaries = [app / "Mutagen", app / "mutagen-cli", *sorted((app / "vsti").rglob("*.so"))]
    if len(binaries) != 42:
        raise ValueError("Expected the Linux studio, CLI and 40 shared objects")
    raw = subprocess.check_output(["dpkg-shlibdeps", "-O", *map(str, binaries)], text=True, cwd=work)
    detected = next(line.split("=", 1)[1] for line in raw.splitlines() if line.startswith("shlibs:Depends="))
    dependencies = detected.split(", ")
    for name in ("libasound2t64", "libfontconfig1", "libfreetype6", "libgl1", "libx11-6", "libxcomposite1",
                 "libxcursor1", "libxext6", "libxinerama1", "libxrandr2", "libxrender1", "libxfixes3"):
        if not any(item.split()[0] == name for item in dependencies):
            dependencies.append(name)
    return ", ".join(dependencies)


def linux(app: Path, output: Path, version: str, scratch: Path) -> list[Path]:
    if normalize_arch() != "x64":
        raise ValueError("The Debian installer currently targets amd64")
    package = output / f"Mutagen-v{version}-linux-amd64.deb"
    portable = output / f"Mutagen-v{version}-linux-x64.tar.gz"
    deps = linux_dependencies(app, scratch)
    with tarfile.open(portable, "w:gz", compresslevel=6) as archive:
        archive.add(app, arcname="Mutagen")
    root = scratch / "debian-root"
    (root / "opt").mkdir(parents=True)
    app.rename(root / "opt/mutagen")
    desktop = root / "usr/share/applications/com.mutagen.native.desktop"
    desktop.parent.mkdir(parents=True)
    desktop.write_text("""[Desktop Entry]
Type=Application
Name=Mutagen
GenericName=Music workstation
Comment=Sequence MIDI, play instruments and mix songs
Exec=/opt/mutagen/Mutagen
Icon=mutagen
Terminal=false
Categories=AudioVideo;Audio;Midi;Sequencer;
""", encoding="utf-8")
    execute("desktop-file-validate", desktop)
    icons = root / "usr/share/pixmaps"
    icons.mkdir(parents=True)
    shutil.copy2(ROOT / "native/app/Assets/mutagen-logo-80.png", icons / "mutagen.png")
    size = sum((path.stat().st_size + 1023) // 1024 for path in root.rglob("*") if path.is_file())
    control = root / "DEBIAN/control"
    control.parent.mkdir()
    control.write_text(f"""Package: mutagen-music-studio
Version: {version}
Section: sound
Priority: optional
Architecture: amd64
Maintainer: Mutagen Studio <mysticalg@users.noreply.github.com>
Installed-Size: {size}
Depends: {deps}
Suggests: jackd2
Homepage: https://mysticalg.github.io/AI-Music-Studio/
Description: MIDI workstation with 26 instruments, 14 effects and ten editable sessions
 Compose, arrange, automate and mix music using the included VST3
 instruments, effects and original Studio Kit.
""", encoding="utf-8")
    print("Linux runtime dependencies:", deps, flush=True)
    execute("dpkg-deb", "--build", "--root-owner-group", "-Zxz", "-z5", root, package)
    return [package, portable]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True, help="Native executable, JUCE license and VST3 archives")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    version = project_version()
    if os.environ.get("GITHUB_REF_TYPE") == "tag" and os.environ.get("GITHUB_REF_NAME") != "v" + version:
        raise ValueError("The tag must match the studio version")
    system = platform.system()
    if system not in ("Darwin", "Linux"):
        parser.error("Build on the target Mac or Linux system")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="mutagen-") as work:
        scratch = Path(work)
        app = stage(args.inputs.resolve(), scratch / "payload", system == "Darwin")
        build = macos if system == "Darwin" else linux
        for result in build(app, output, version, scratch):
            digest = hashlib.sha256(result.read_bytes()).hexdigest()
            print(digest, result.name)
            result.with_name(result.name + ".sha256").write_text(f"{digest}  {result.name}\n", encoding="ascii")


if __name__ == "__main__":
    main()
