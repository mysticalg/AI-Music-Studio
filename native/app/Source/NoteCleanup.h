#pragma once
#include "ProjectModel.h"
#include <algorithm>
#include <map>
#include <set>

namespace aims
{
// Work in pattern-local ticks. A selected note includes its entire stack,
// so clicking the top of a stack works even when the rest are hidden.
inline size_t mergeDuplicateNotes(MidiPattern& pattern, bool selectedOnly)
{
    using Key = std::pair<int, int>;
    std::set<Key> selected;
    if (selectedOnly)
        for (const auto& n : pattern.notes)
            if (n.selected) selected.emplace(n.startTick, n.pitch);

    std::map<Key, size_t> first;
    size_t count = 0;
    auto& notes = pattern.notes;
    for (const auto& n : notes)
    {
        const Key key {n.startTick, n.pitch};
        if (!selectedOnly || selected.count(key))
        {
            const auto [it, inserted] = first.emplace(key, count);
            if (!inserted)
            {
                auto& kept = notes[it->second];
                kept.velocity = std::max(kept.velocity, n.velocity);
                kept.durationTick = std::max(kept.durationTick, n.durationTick);
                kept.selected |= n.selected;
                continue;
            }
        }
        notes[count++] = n;
    }
    const auto removed = notes.size() - count;
    notes.resize(count);
    return removed;
}

inline void replaceEditedPattern(ProjectState& state, int index, MidiPattern pattern)
{
    auto& clip = state.midiSections[(size_t) index];
    if (std::any_of(state.midiSections.begin(), state.midiSections.end(),
                    [&clip](const auto& other) { return &other != &clip && other.patternId == clip.patternId; }))
    {
        clip.patternId = pattern.id = juce::Uuid().toString();
        state.midiPatterns.push_back(std::move(pattern));
    }
    else if (auto* old = findMidiPattern(state, clip.patternId))
        *old = std::move(pattern);
}
}
