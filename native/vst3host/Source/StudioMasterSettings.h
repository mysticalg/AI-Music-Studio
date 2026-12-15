#pragma once

namespace aims
{
// Plain values only. The same settings are used for project load, undo and
// the next-block update. No song, plug-in or JSON ownership crosses threads.
struct StudioMasterSettings
{
    double duckDb = 0, releaseMs = 120, compressorDb = 0;
    double ceilingDb = 0, width = 1;
    int key = -1;
    bool removeDc = false, bypass = false;

    bool operator==(const StudioMasterSettings&) const = default;
};
}
