#pragma once

// Shared display and audibility rules for the desktop, native engine and CLI.
namespace aims
{
inline int trackFolderIndex(const ProjectState& p, const juce::String& id)
{
    if (id.isEmpty()) return -1;
    for (int i = 0; i < (int)p.trackFolders.size(); ++i)
        if (p.trackFolders[(size_t)i].id == id) return i;
    return -1;
}

inline bool projectHasSolo(const ProjectState& p)
{
    for (const auto& t : p.tracks) if (t.solo) return true;
    for (const auto& f : p.trackFolders)
        if (f.solo)
            for (const auto& t : p.tracks) if (t.folderId == f.id) return true;
    return false;
}

inline bool projectTrackIsAudible(const ProjectState& p, int index, int isolated = -1)
{
    if (!juce::isPositiveAndBelow(index, (int)p.tracks.size())) return false;
    const auto& t = p.tracks[(size_t)index];
    const int folder = trackFolderIndex(p, t.folderId);
    const auto* f = folder >= 0 ? &p.trackFolders[(size_t)folder] : nullptr;
    if (t.mute || (f && f->mute)) return false;
    if (isolated >= 0) return index == isolated;
    return !projectHasSolo(p) || t.solo || (f && f->solo);
}

struct TrackDisplayRow
{
    int track = -1;
    int folder = -1;
    juce::String automationTarget;
};

inline std::vector<TrackDisplayRow> trackDisplayRows(const ProjectState& p)
{
    std::vector<TrackDisplayRow> rows;
    auto appendTrack = [&](int i)
    {
        rows.push_back({i, -1, {}});
        const auto& t = p.tracks[(size_t)i];
        if (t.arrangementVisibleAutomationTargets.isEmpty()) return;
        for (const auto& target : visibleArrangementAutomationTargets(t))
            rows.push_back({i, -1, target});
    };
    for (int folder = 0; folder < (int)p.trackFolders.size(); ++folder)
    {
        const auto& f = p.trackFolders[(size_t)folder];
        rows.push_back({-1, folder, {}});
        if (!f.collapsed)
            for (int i = 0; i < (int)p.tracks.size(); ++i)
                if (p.tracks[(size_t)i].folderId == f.id) appendTrack(i);
    }
    for (int i = 0; i < (int)p.tracks.size(); ++i)
        if (trackFolderIndex(p, p.tracks[(size_t)i].folderId) < 0) appendTrack(i);
    return rows;
}

inline int trackDisplayRowIndex(const ProjectState& p, int track)
{
    const auto rows = trackDisplayRows(p);
    for (int i = 0; i < (int)rows.size(); ++i)
        if (rows[(size_t)i].track == track && rows[(size_t)i].automationTarget.isEmpty()) return i;
    return -1;
}
} // namespace aims
