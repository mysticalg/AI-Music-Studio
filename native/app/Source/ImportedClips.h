#pragma once
#include "ProjectModel.h"
#include <algorithm>
#include <map>
#include <set>

namespace aims::imported
{
// Anchor every lane to the same four-bar phrases, even if its first
// attack is syncopated. Empty phrases need no clip. Keep the export
// locator at the decoded sample end, including a partial final phrase.
template<class Emit>
void blocks(std::vector<MidiNote> notes, int bar, int length, Emit emit)
{
    const int span = 4 * bar;
    length = std::max(length, kMinSequenceSnapTicks);
    std::stable_sort(notes.begin(), notes.end(), [](const auto& a, const auto& b) {
        return a.startTick < b.startTick;
    });
    for (size_t i = 0; i < notes.size();)
    {
        // A fragment shorter than the editor minimum stays in the last
        // full phrase rather than creating a sliver at the right locator.
        const int start = std::min(notes[i].startTick, length - kMinSequenceSnapTicks) / span * span;
        const int width = length - start < span + kMinSequenceSnapTicks ? length - start : span;
        const int last = start / bar + 1 + (width - 1) / bar;
        const auto first = start / bar + 1;
        MidiPattern block;
        block.lengthTicks = width;
        block.name = first == last ? "Bar " + juce::String(first)
            : "Bars " + juce::String(first) + juce::String::charToString(0x2013) + juce::String(last);
        block.allowNoteTails = true;
        do
        {
            auto note = notes[i++];
            note.startTick -= start;
            block.notes.push_back(note);
        } while (i < notes.size() && notes[i].startTick < start + width);
        emit(start, std::move(block));
    }
}

// Upgrade only the untouched container structure of earlier audio imports.
// A renamed, shared or controller-bearing pattern may be intentional. Leave
// that whole lane alone rather than severing links or overlapping edits.
inline int alignLegacy(ProjectState& project)
{
    std::map<juce::String, const MidiPattern*> patterns;
    std::map<juce::String, int> used;
    std::map<int, std::vector<const MidiSection*>> lanes;
    for (const auto& p : project.midiPatterns) patterns[p.id] = &p;
    for (const auto& s : project.midiSections)
    {
        ++used[s.patternId];
        lanes[s.trackIndex].push_back(&s);
    }
    std::set<juce::String> replaced;
    std::vector<MidiPattern> next;
    std::vector<MidiSection> placed;
    int changed = 0;
    for (const auto& [track, clips] : lanes)
    {
        const auto canAlign = [&](const MidiSection* clip)
        {
            const auto& id = clip->patternId;
            const auto digits = id.substring(7);
            const auto index = digits.upToFirstOccurrenceOf("-", false, false);
            const auto sequence = digits.fromFirstOccurrenceOf("-", false, false);
            const auto found = patterns.find(id);
            if (!id.startsWith("import-") || index.isEmpty() || sequence.isEmpty() ||
                !index.containsOnly("0123456789") || !sequence.containsOnly("0123456789") ||
                found == patterns.end() || used[id] != 1 || clip->name != id)
                return false;
            const auto& p = *found->second;
            return p.name == id && !p.notes.empty() && p.controllerLanes.empty() && !p.allowNoteTails;
        };
        if (!std::all_of(clips.begin(), clips.end(), canAlign)) continue;
        int length = project.rightLocatorTick;
        std::vector<MidiNote> notes;
        for (const auto* clip : clips)
        {
            replaced.insert(clip->patternId);
            for (auto note : patterns.at(clip->patternId)->notes)
            {
                note.startTick += clip->startTick;
                length = std::max(length, note.startTick + note.durationTick);
                notes.push_back(note);
            }
        }
        size_t n = 0;
        blocks(std::move(notes), ticksPerBar(project), length, [&](int start, MidiPattern block) {
            block.id = n < clips.size() ? clips[n++]->patternId : juce::Uuid().toString();
            MidiSection clip;
            clip.trackIndex = track;
            clip.patternId = block.id;
            clip.name = block.name;
            clip.startTick = start;
            clip.lengthTicks = block.lengthTicks;
            placed.push_back(std::move(clip));
            next.push_back(std::move(block));
        });
        ++changed;
    }
    if (changed)
    {
        std::erase_if(project.midiPatterns, [&](const auto& x) { return replaced.count(x.id) != 0; });
        std::erase_if(project.midiSections, [&](const auto& x) { return replaced.count(x.patternId) != 0; });
        for (auto& p : next) project.midiPatterns.push_back(std::move(p));
        for (auto& s : placed) project.midiSections.push_back(std::move(s));
    }
    return changed;
}
} // namespace aims::imported
