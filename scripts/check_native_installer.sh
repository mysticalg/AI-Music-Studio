#!/usr/bin/env bash
# End-to-end install test for disposable GitHub-hosted macOS and Ubuntu runners.
set -euo pipefail
launch="$PWD/scripts/check_native_launch.py"
cli_checks="$PWD/scripts/test_mutagen_cli.py"
cd release-assets
out="$PWD/../verification"
mkdir -p "$out"
extracted=$(mktemp -d)
unset MUTAGEN_VEC1_DIR MUTAGEN_PAD_LIBRARY

case "$(uname -s)" in
  Darwin)
    shasum -a 256 -c ./*.sha256
    pkgutil --payload-files ./*.pkg > "$out/contents.txt"
    sudo installer -pkg ./*.pkg -target /
    pkgutil --pkg-info com.mutagen.native.pkg | tee "$out/receipt.txt"
    ditto -x -k ./*.zip "$extracted"
    app=/Applications/Mutagen.app
    codesign --verify --deep --strict "$app"
    codesign --verify --deep --strict "$extracted/Mutagen.app"
    diff -qr "$extracted/Mutagen.app" "$app"
    lipo -archs "$app/Contents/MacOS/Mutagen" | grep arm64
    lipo -archs "$app/Contents/MacOS/mutagen-cli" | grep arm64
    cd "$extracted"
    python3 -B "$cli_checks" --installed "$app/Contents/MacOS/mutagen-cli"
    "$app/Contents/MacOS/Mutagen" --verify-content | tee "$out/render.txt"
    python3 "$launch" "$app/Contents/MacOS/Mutagen" "$app/Contents/Resources/Demos/Night Bus.aims" "$out"
    ;;
  Linux)
    sha256sum -c ./*.sha256
    dpkg-deb --contents ./*.deb > "$out/contents.txt"
    sudo apt-get install -y --no-install-recommends ./*.deb
    dpkg-query -s mutagen-music-studio | tee "$out/receipt.txt"
    tar -xzf ./*.tar.gz -C "$extracted"
    diff -qr "$extracted/Mutagen" /opt/mutagen
    desktop-file-validate /usr/share/applications/com.mutagen.native.desktop
    # JUCE registries must be local to each VST3. A process-wide registry
    # can retain a pointer to an unloaded plug-in when changing projects.
    for module in /opt/mutagen/vsti/*.vst3/Contents/x86_64-linux/*.so; do
      # GCC emits two libstdc++ identity tags in the VST3 client. Neither
      # contains plug-in state. Check the raw names so a demangler change
      # cannot hide a shared registry or a new process-wide singleton.
      symbols=$(readelf -W --dyn-syms "$module")
      unsafe=$(awk '
        /4juce3dsp3FFT6Engine10getEngines/ { print; next }
        $5 == "UNIQUE" && $6 == "DEFAULT" &&
        $8 != "_ZSt19piecewise_construct" &&
        $8 != "_ZZNSt19_Sp_make_shared_tag5_S_tiEvE5__tag" { print }
      ' <<< "$symbols")
      if [[ -n "$unsafe" ]]; then
        printf 'Shared plug-in registry in %s\n%s\n' "$module" "$unsafe" >&2
        exit 1
      fi
    done
    test -x /opt/mutagen/Mutagen
    cd "$extracted"
    xvfb-run -a python3 -B "$cli_checks" --installed /opt/mutagen/mutagen-cli
    xvfb-run -a /opt/mutagen/Mutagen --verify-content | tee "$out/render.txt"
    xvfb-run -a -s "-screen 0 1600x1000x24" python3 "$launch" /opt/mutagen/Mutagen "/opt/mutagen/Demos/Night Bus.aims" "$out"
    ;;
  *) exit 1 ;;
esac
grep -Fx "Instruments=19 effects=14 demos=10" "$out/render.txt"
test "$(grep -c ' FX signal=ok recall=ok bypass=ok' "$out/render.txt")" -eq 14
grep -Fx "Factory programs=178" "$out/render.txt"
grep -Fx "Embedded kits=11 sounding=253/253" "$out/render.txt"
grep -Fx "Session voices=9 sounding=9/9" "$out/render.txt"
test "$(grep -c ' pitch=ok notes=8' "$out/render.txt")" -eq 5
grep -F "AI VEC1 Drum Pads programs=1 sounding=23/23" "$out/render.txt"
test "$(grep -c '.aims bpm=' "$out/render.txt")" -eq 10
