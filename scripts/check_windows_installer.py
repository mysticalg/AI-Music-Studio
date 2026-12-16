"""Verify the actual per-user installer without writing shortcuts or uninstall info."""
import argparse
import hashlib
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys
import tempfile
import zipfile


def verify_payload(archive: Path, installed: Path) -> None:
    """Check every installed byte, allowing a single enclosing Mutagen folder."""
    with zipfile.ZipFile(archive) as portable:
        prefix = "Mutagen/" if "Mutagen/Mutagen.exe" in portable.namelist() else ""
        seen = set()
        for info in portable.infolist():
            if info.is_dir():
                continue
            name = info.filename.replace("\\", "/").removeprefix(prefix)
            relative = PurePosixPath(name)
            if relative.is_absolute() or ".." in relative.parts or ":" in name or name in seen:
                raise ValueError(f"Invalid portable file {name}")
            seen.add(name)
            file = installed / relative
            if (not file.is_file() or file.stat().st_size != info.file_size
                    or hashlib.sha256(file.read_bytes()).digest() != hashlib.sha256(portable.read(info)).digest()):
                raise ValueError(f"Installed payload differs from ZIP at {name}")
        actual = {p.relative_to(installed).as_posix() for p in installed.rglob("*") if p.is_file()}
        if actual != seen:
            raise ValueError(f"Unexpected installed files: {actual - seen}")
        print(f"Installer and ZIP match ({len(seen)} files)", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("installer", type=Path)
    parser.add_argument("portable", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="Mutagen Release ") as temp:
        root = Path(temp) / "Studio with spaces"
        subprocess.run([args.installer.resolve(), "/CHECK=1", "/NOICONS", "/NORESTART", "/VERYSILENT",
                        "/SUPPRESSMSGBOXES", f"/DIR={root}"], cwd=temp, timeout=240, check=True)
        verify_payload(args.portable, root)
        env = os.environ.copy()
        env.pop("MUTAGEN_VEC1_DIR", None)
        env["MUTAGEN_PAD_LIBRARY"] = str(Path(temp) / "Empty library")
        cli_checks = Path(__file__).resolve().with_name("test_mutagen_cli.py")
        subprocess.run([sys.executable, "-B", cli_checks, "--installed", root / "mutagen-cli.exe"],
                       cwd=temp, env=env, check=True, timeout=600)
        process = subprocess.run([root / "Mutagen.exe", "--verify-content"], cwd=root, env=env,
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=1500)
        output = process.stdout.decode("utf-8", errors="replace")
        print(output, flush=True)
        process.check_returncode()
        if ("Instruments=19 effects=14 demos=10" not in output or "Factory programs=178" not in output
                or "Embedded kits=11 sounding=253/253" not in output
                or "Session voices=9 sounding=9/9" not in output
                or output.count(" pitch=ok notes=8") != 5
                or "AI VEC1 Drum Pads programs=1 sounding=23/23" not in output
                or output.count("FX signal=ok recall=ok bypass=ok") != 14 or output.count(".aims bpm=") != 10):
            raise RuntimeError("Missing plug-in, pad or demo verification results")


if __name__ == "__main__":
    main()
