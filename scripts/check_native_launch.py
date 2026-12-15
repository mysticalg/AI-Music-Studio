"""Launch the freshly installed studio on a disposable native test runner."""
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path


def main() -> None:
    binary, demo, report = map(Path, sys.argv[1:])
    home = Path.home()
    mac = platform.system() == "Darwin"
    data = home / "Library" if mac else Path(os.environ.get("XDG_CONFIG_HOME", home / ".config"))
    logs = data / "Mutagen/logs"
    existing = {f: f.stat().st_size for f in logs.glob("native-activity-*.log")}
    if not demo.is_file():
        raise FileNotFoundError(demo)
    with (report / "startup.txt").open("w") as out:
        app = subprocess.Popen([binary, "--project", demo], stdout=out, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 90
            while time.monotonic() < deadline:
                if app.poll() is not None:
                    raise RuntimeError(f"Studio quit during startup with {app.returncode}")
                for log in logs.glob("native-activity-*.log"):
                    with log.open("rb") as stream:
                        stream.seek(existing.get(log, 0))
                        entries = stream.read().decode("utf-8", errors="replace")
                    if "Loaded project\n" + str(demo) in entries:
                        # The native shell writes this only after loading the
                        # document, synchronising the rack and refreshing its UI.
                        time.sleep(3)
                        if app.poll() is not None:
                            raise RuntimeError("Studio quit after loading the demo")
                        message = f"Visible studio launched and opened {demo.name} on {platform.system()} {platform.machine()}"
                        print(message)
                        (report / "launch.txt").write_text(message + "\n")
                        if not mac and shutil.which("import"):
                            subprocess.run(["import", "-window", "root", "-silent", str(report / "Studio.png")],
                                           check=False, timeout=20)
                        return
                time.sleep(0.25)
            raise TimeoutError("The installed studio did not confirm opening its bundled project")
        finally:
            if app.poll() is None:
                app.terminate()
                try:
                    app.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    app.kill()
                    app.wait()


if __name__ == "__main__":
    main()
