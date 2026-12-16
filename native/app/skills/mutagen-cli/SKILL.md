---
name: mutagen-cli
description: Inspect, compose, edit and render local Mutagen .aims music projects using the offline mutagen-cli and bundled instruments. Use for Mutagen music production, excluding file synchronization and audio tag editing.
---

Run `Get-Command mutagen-cli` then `mutagen-cli --json doctor`. The executable needs its matching sibling vsti directory. No network, account or desktop session is needed.

Read `mutagen-cli --json inspect song.aims`, then use `--track 0` for settings and section IDs or `--pattern ID` for shared notes. Use `--raw` only when necessary. It can include local paths and large state blobs. Check `validate` before rendering.

Discover exact IDs via `plugins`, then `presets "AI Piano"` and `params "AI Piano" --search cutoff`. Use `operations` for fields or its JSON `data.example` as a runnable array. Track and preset indexes start at zero. A quarter note is 480 ticks. Parameter values use 0–100. Editing a pattern changes every placement. Set an explicit range when extending a song.

Batch changes in order. Use a new destination for each pass. With `--json`, check exit status and `ok` before reading `data`. Review warnings on the project and each file. Use `--check-signal` for previews expected to be audible. Keep work local and preserve sources, settings and open sessions. Only play or share music on request.

PowerShell example

```powershell
(mutagen-cli --json operations | ConvertFrom-Json).data.example | ConvertTo-Json -Depth 12 | mutagen-cli --json create --ops - --out riff.aims
'[{"op":"mix","track":0,"pan":0.2}]' | mutagen-cli --json edit riff.aims --ops - --dry-run
mutagen-cli --json render riff.aims --end 1920 --check-signal --out riff-preview.wav
```
