#pragma once
#include "ProjectModel.h"
#include "../../vst3host/Source/VelocityPreview.h"
#include <juce_data_structures/juce_data_structures.h>
#include <functional>

namespace aims
{
inline mutagen::VelocityPreview::Changes velocityChanges(const ProjectState& project, const MidiPattern& preview)
{
    mutagen::VelocityPreview::Changes result;
    const auto* pattern = findMidiPattern(project, preview.id);
    if (!pattern || pattern->notes.size() != preview.notes.size()) return result;

    std::vector<const MidiNote*> changed;
    for (size_t i = 0; i < preview.notes.size(); ++i)
    {
        const auto& note = preview.notes[i];
        const auto& original = pattern->notes[i];
        if (note.startTick != original.startTick || note.durationTick != original.durationTick
            || note.pitch != original.pitch) return {};
        if (note.velocity != original.velocity)
            changed.push_back(&note);
    }
    if (changed.empty()) return result;
    for (const auto& section : project.midiSections)
    {
        if (section.patternId != preview.id) continue;
        for (const auto* note : changed)
        {
            const int start = section.startTick + note->startTick;
            result.push_back({section.trackIndex, start, start + note->durationTick, note->pitch, note->velocity});
        }
    }
    return result;
}

// Store the two note lists only. Resolve the pattern and its linked clips
// again on undo/redo, as a different edit can replace the whole project.
class PatternNoteAction final : public juce::UndoableAction
{
public:
    using Notify = std::function<void(const juce::Array<int>&, bool)>;
    PatternNoteAction(ProjectState& state, const MidiPattern& old, const MidiPattern& next, Notify callback)
        : project(state), id(old.id), before(old.notes), after(next.notes), notify(std::move(callback))
    {
        velocityOnly = before.size() == after.size()
            && std::equal(before.begin(), before.end(), after.begin(), [] (const MidiNote& a, const MidiNote& b)
            {
                return a.startTick == b.startTick && a.durationTick == b.durationTick && a.pitch == b.pitch;
            });
    }
    bool perform() override { return apply(after); }
    bool undo() override { return apply(before); }

private:
    bool apply(const std::vector<MidiNote>& notes)
    {
        auto* target = findMidiPattern(project, id);
        if (!target) return false;
        target->notes = notes;
        juce::Array<int> tracks;
        for (const auto& part : project.midiSections)
            if (part.patternId == id && juce::isPositiveAndBelow(part.trackIndex, (int)project.tracks.size()))
                tracks.addIfNotAlreadyThere(part.trackIndex);
        synchroniseEditedPattern(project, *target, tracks);
        notify(tracks, velocityOnly);
        return true;
    }

    ProjectState& project;
    juce::String id;
    std::vector<MidiNote> before, after;
    Notify notify;
    bool velocityOnly = false;
};
}
