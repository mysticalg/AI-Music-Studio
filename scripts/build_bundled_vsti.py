from __future__ import annotations

import argparse
import os
import platform
import re
import shutil
import stat
import subprocess
from pathlib import Path


def run(command: list[str], cwd: Path) -> None:
    subprocess.run(command, cwd=cwd, check=True)


def ensure_juce_clone(juce_dir: Path) -> None:
    if juce_dir.exists():
        return

    juce_dir.parent.mkdir(parents=True, exist_ok=True)
    run(
        ["git", "clone", "--branch", "8.0.15", "--depth", "1", "https://github.com/juce-framework/JUCE.git", str(juce_dir)],
        cwd=juce_dir.parent,
    )


def studio_options(source: Path) -> list[str]:
    # A cached standalone catalog build uses different processors under
    # overlapping VST3 IDs. Always select the Studio set for the workstation.
    if source.name == "AdvancedVSTi":
        return ["-DAIMS_CLASSIC_PACK=OFF", "-DAIMS_BUILD_STANDALONE=OFF"]
    return []


def _remove_readonly(func, path, excinfo) -> None:
    os.chmod(path, stat.S_IWRITE)
    func(path)


def remove_tree(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path, onexc=_remove_readonly)


def reject_redirected(path: Path) -> None:
    # Calling resolve() first would hide a junction to a private sample library.
    if path.is_symlink() or (path.exists() and getattr(path.lstat(), "st_file_attributes", 0)
                            & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)):
        raise ValueError(f"Refusing to stage through a link or junction: {path}")


def check_bundle_tree(path: Path) -> None:
    reject_redirected(path)
    for child in path.iterdir():
        reject_redirected(child)
        if child.is_dir():
            check_bundle_tree(child)
        elif child.suffix.lower() in {".wav", ".sfz", ".sf2", ".mid", ".fxb", ".flac", ".fxp", ".aif", ".aiff"}:
            raise ValueError(f"Staging directory contains external content: {child}")


def copy_tree_filtered(source: Path, destination: Path) -> None:
    shutil.copytree(
        source,
        destination,
        ignore=shutil.ignore_patterns(".git", ".gitignore", ".gitmodules", ".gitattributes"),
    )


def default_build_dir(repo_root: Path) -> Path:
    system = platform.system()
    if system == "Windows":
        suffix = "windows"
    elif system == "Darwin":
        suffix = "macos"
    else:
        suffix = "linux"
    return repo_root / "plugins" / "AdvancedVSTi" / f"build-{suffix}"


def build_set(source: Path, build: Path, repo: Path, juce: Path, count: int) -> list[Path]:
    # Never pick a Debug copy, a standalone binary or a stale product found
    # recursively in a Visual Studio build tree.
    products = re.findall(r'^add_ai_music_(?:fx_)?vst3\((\w+)\s+"([^"]+)"',
                          (source / "CMakeLists.txt").read_text(), re.M)
    if source == repo / "native/fx":
        products.append(("AICleanGuitar", "AI Clean Guitar"))
    if len(products) != count or len({name for _, name in products}) != count:
        raise ValueError(f"Review release plug-in roster for {source}")
    run(["cmake", "-S", str(source), "-B", str(build), f"-DJUCE_DIR={juce}",
         "-DCMAKE_BUILD_TYPE=Release", *studio_options(source)], cwd=repo)
    run(["cmake", "--build", str(build), "--config", "Release", "--parallel", "3",
         "--target", *(target + "_VST3" for target, _ in products)], cwd=repo)
    bundles = []
    for target, name in products:
        bundle = build / f"{target}_artefacts/Release/VST3/{name}.vst3"
        if not (bundle / "Contents").is_dir():
            raise FileNotFoundError(bundle)
        bundles.append(bundle)
    return bundles


def main() -> int:
    parser = argparse.ArgumentParser(description="Build the Studio instrument and insert plug-ins and copy VST3 bundles into an output folder.")
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--juce-dir", type=Path)
    parser.add_argument("--build-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    repo_root = args.repo_root.resolve()
    juce_dir = (args.juce_dir or (repo_root / ".cache" / "JUCE")).resolve()
    build_dir = (args.build_dir or default_build_dir(repo_root)).resolve()
    output_dir = (args.output_dir or (repo_root / "vsti")).absolute()
    reject_redirected(output_dir)
    plugin_root = repo_root / "plugins" / "AdvancedVSTi"

    ensure_juce_clone(juce_dir)

    plugin_bundles = build_set(plugin_root, build_dir, repo_root, juce_dir, 25)
    plugin_bundles += build_set(repo_root / "native/fx", repo_root / "build/fx", repo_root, juce_dir, 15)
    for bundle in plugin_bundles:
        check_bundle_tree(bundle)
    if output_dir.exists():
        check_bundle_tree(output_dir)
        allowed = {p.name for p in plugin_bundles}
        if any(p.name not in allowed for p in output_dir.iterdir()):
            raise ValueError("Use an empty output folder or a previous clean plug-in build")
        for bundle in plugin_bundles:
            remove_tree(output_dir / bundle.name)
    output_dir.mkdir(parents=True, exist_ok=True)

    for bundle in plugin_bundles:
        destination = output_dir / bundle.name
        if bundle.is_dir():
            copy_tree_filtered(bundle, destination)
        else:
            shutil.copy2(bundle, destination)

    print(output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
