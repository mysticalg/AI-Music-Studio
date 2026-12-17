"""Build one of five disjoint VST3 groups for the native installer jobs."""
import argparse
import re
import tarfile
from pathlib import Path

from build_bundled_vsti import ensure_juce_clone, run, studio_options


def group_targets(cmake: Path, group: int) -> list[tuple[str, str]]:
    if group in (4, 5):
        effects = cmake.parents[2] / "native/fx/CMakeLists.txt"
        definitions = re.findall(r'^add_ai_music_fx_vst3\((\w+)\s+"([^"]+)"', effects.read_text(), re.M)
        if len(definitions) != 14 or len({name for _, name in definitions}) != 14:
            raise ValueError("Review the insert groups after changing the studio roster")
        # The guitar shares the native JUCE core and hardware controls.
        definitions.append(("AICleanGuitar", "AI Clean Guitar"))
        return definitions[group - 4::2]
    definitions = re.findall(r'^add_ai_music_vst3\((\w+)\s+"([^"]+)"', cmake.read_text(), re.M)
    if len(definitions) != 25 or len({name for _, name in definitions}) != 25:
        raise ValueError("Review the instrument groups after changing the studio roster")
    return definitions[group - 1::3]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", type=int, choices=(1, 2, 3, 4, 5))
    group = parser.parse_args().group
    repo = Path(__file__).resolve().parents[1]
    source = repo / "plugins/AdvancedVSTi"
    targets = group_targets(source / "CMakeLists.txt", group)
    if group >= 4:
        source = repo / "native/fx"
    build = repo / "build" / f"instruments-{group}"
    juce = repo / ".cache/JUCE"
    ensure_juce_clone(juce)
    run(["cmake", "-S", str(source), "-B", str(build), "-DCMAKE_BUILD_TYPE=Release",
         f"-DJUCE_DIR={juce}", *studio_options(source)], repo)
    run(["cmake", "--build", str(build), "--parallel", "3", "--config", "Release",
         "--target", *(name + "_VST3" for name, _ in targets)], repo)
    with tarfile.open(repo / f"vst3-{group}.tar.gz", "w:gz", compresslevel=4) as archive:
        for target, name in targets:
            bundle = build / f"{target}_artefacts/Release/VST3/{name}.vst3"
            if not (bundle / "Contents").is_dir():
                raise FileNotFoundError(bundle)
            archive.add(bundle, arcname=bundle.name)


if __name__ == "__main__":
    main()
