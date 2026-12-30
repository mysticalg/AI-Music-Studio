#pragma once
#include "Plugins.h"

namespace cli
{
inline void checkNotes(const var& data)
{
    for (auto& note : list(data, "notes"))
    {
        integer(note["pitch"], "pitch", 0, 127);
        integer(note["velocity"], "velocity", 1, 127);
        integer(note["start_tick"], "start_tick");
        integer(note["duration_tick"], "duration_tick", 1);
        if (note.hasProperty("channel")) integer(note["channel"], "channel", -1, 15);
    }
}

// The GUI migrates and clamps on load. Diagnose invalid input before this can mask it.
inline ProjectFileData load(const File& file)
{
    auto root = readJson(file);
    require(root["format"].toString() == "ai_music_studio_project", "Expected a Mutagen .aims document");
    integer(root["version"], "version", 1, kProjectFileVersion);
    auto& p = root["project"];
    integer(p["bpm"], "bpm", 20, 300);
    auto& tracks = list(p["tracks"], "project.tracks");
    require(!tracks.isEmpty(), "Expected at least one track");
    int left = integer(p.getProperty("left_locator_tick", 0), "left_locator_tick");
    if (p.hasProperty("right_locator_tick"))
        integer(p["right_locator_tick"], "right_locator_tick", left + 1);

    number(p.getProperty("master_volume", 1.), "master_volume", 0, 2);
    number(p.getProperty("output_ceiling_db", 0.), "output_ceiling_db", -12, 0);
    if (p.hasProperty("performance_map"))
    {
        auto& map = p["performance_map"];
        fields(map, "performance_map");
        for (auto key : {"tempo", "swing"})
        {
            if (!map.hasProperty(key))
                continue;
            auto& points = list(map[key], key);
            require(points.size() % 2 == 0, "Expected tick/value pairs in performance_map");
            int prev = -1;
            for (int i = 0; i < points.size(); i += 2)
            {
                prev = integer(points[i], "timing.tick", prev + 1);
                bool tempo = String(key) == "tempo";
                number(points[i + 1], key, tempo ? 20 : 0, tempo ? 300 : 100);
            }
        }
    }
    std::set<String> folderIds;
    if (p.hasProperty("track_folders"))
        for (const auto& folder : list(p["track_folders"],"track_folders"))
        {
            require(folderIds.insert(str(folder["id"],"folder.id")).second,"Duplicate folder id");
            str(folder["name"],"folder.name");
            for (auto key : {"mute","solo","collapsed"})
                if (folder.hasProperty(key)) flag(folder[key],key);
        }
    for (auto& track : tracks)
    {
        require(!track.hasProperty("folder_id") || track["folder_id"].isString(), "folder_id must be a string");
        auto folder = track.getProperty("folder_id", "").toString();
        require(folder.isEmpty() || folderIds.count(folder),"Unknown track folder: " + folder);
        fields(track, "track");
        auto type = track.getProperty("track_type", "instrument").toString();
        require(type == "instrument" || type == "sample", "Invalid track_type: " + type);
        for (auto key : {"mute", "solo", "vst_fx_bypassed"})
            if (track.hasProperty(key))
                flag(track[key], key);
        if (track.hasProperty("vst_fx_chain"))
            for (auto& item : list(track["vst_fx_chain"], "vst_fx_chain"))
                str(item, "FX reference");
        StringArray targets;
        number(track.getProperty("volume", 0.8), "volume", 0, 2);
        number(track.getProperty("pan", 0.), "pan", -1, 1);
        number(track.getProperty("vsti_output_gain_db", 0.), "vsti_output_gain_db", -48, 24);
        if (track.hasProperty("notes"))
            checkNotes(track["notes"]);
        if (track.hasProperty("vsti_parameters"))
            for (auto& item : fields(track["vsti_parameters"], "vsti_parameters"))
                number(item.value, item.name.toString(), 0, 100);
        if (track.hasProperty("automation_lanes"))
            for (auto& lane : list(track["automation_lanes"], "automation_lanes"))
            {
                String target = str(lane["target"], "lane.target");
                require(!targets.contains(target, true), "Duplicate automation target: " + target);
                targets.add(target);
                require(target == "volume" || target == "pan" || target == "vsti_output_gain_db" ||
                            automationTargetIsVstParameter(target),
                        "Unknown automation target: " + target);
                auto [lo, hi] = automationTargetBounds({}, target);
                const Identifier tickKey("tick"), valueKey("value");
                for (auto& point : list(lane["points"], "lane.points"))
                {
                    integer(point[tickKey], "tick");
                    number(point[valueKey], target, lo, hi);
                }
            }
    }
    std::set<String> ids, used;
    if (p.hasProperty("midi_patterns"))
        for (auto& pattern : list(p["midi_patterns"], "midi_patterns"))
        {
            auto id = str(pattern["id"], "pattern.id");
            require(ids.insert(id).second, "Duplicate pattern " + id);
            checkNotes(pattern["notes"]);
            if (pattern.hasProperty("allow_note_tails"))
                flag(pattern["allow_note_tails"], "allow_note_tails");
            if (pattern.hasProperty("length_ticks"))
                integer(pattern["length_ticks"], "length_ticks", kMinSequenceSnapTicks);
        }
    if (p.hasProperty("midi_sections"))
        for (auto& section : list(p["midi_sections"], "midi_sections"))
        {
            integer(section["track_index"], "section.track_index", 0, tracks.size() - 1);
            if (section.hasProperty("start_tick"))
                integer(section["start_tick"], "section.start_tick");
            auto id = section["pattern_id"].toString();
            if (id.isEmpty() && ids.empty())
                continue;
            require(ids.count(id) != 0, "Unknown section pattern '" + id + "'");
            used.insert(id);
        }
    require(ids == used, "Unplaced pattern would be discarded on load");
    if (p.hasProperty("sample_clips"))
        for (auto& clip : list(p["sample_clips"], "sample_clips"))
            integer(clip["track_index"], "clip.track_index", 0, tracks.size() - 1);
    ProjectFileData doc;
    check(loadProjectData(file, root, doc), 4);
    // The desktop saver expands @bundled names into installation paths.
    // Match only named .vst3 bundles under vsti and always use this CLI's local copy.
    for (auto& entry : doc.project.vstRack)
    {
        auto stored = File(entry.path);
        if (stored.getParentDirectory().getFileName() == "vsti" && stored.hasFileExtension(".vst3") &&
            stored.getFileNameWithoutExtension() == entry.name)
            entry.path = bundledInstrumentsDirectory().getChildFile(stored.getFileName()).getFullPathName();
    }
    return doc;
}

inline String pluginId(const ProjectState& project, const String& ref, bool instrument)
{
    int i = findRackInstrumentIndexByReference(project, ref);
    require(i >= 0, "Missing rack entry for '" + ref + "'", 5);
    auto& entry = project.vstRack[(size_t)i];
    require(entry.hostSupported && entry.isInstrument != entry.isEffect &&
                (instrument ? entry.isInstrument : entry.isEffect),
            "Wrong rack type for " + ref, 5);
    return File(entry.path).getFileNameWithoutExtension();
}

inline String instrumentId(const ProjectState& p, const TrackState& track)
{
    auto ref = track.rackVst.isEmpty() ? track.instrument : track.rackVst;
    return pluginId(p, ref, true);
}

inline void validate(const ProjectState& p, Library& lib)
{
    require(!p.tracks.empty(), "Add a track before saving");
    std::set<String> folderIds;
    for (const auto& folder : p.trackFolders)
    {
        require(folder.id.isNotEmpty() && folder.name.isNotEmpty(),"Folder id and name must be nonempty");
        require(folderIds.insert(folder.id).second,"Duplicate folder id");
    }
    for (const auto& track : p.tracks)
        require(track.folderId.isEmpty() || folderIds.count(track.folderId),"Unknown track folder: " + track.folderId);
    require(p.rightLocatorTick > p.leftLocatorTick, "End tick must follow start");
    for (auto& entry : p.vstRack)
    {
        auto file = File(entry.path);
        require(file == lib.file(file.getFileNameWithoutExtension()),
                "External rack entry '" + entry.name + "'. Use @bundled references.", 5);
    }
    auto effect = [&](String ref) {
        auto id = pluginId(p, ref, false);
        const auto& entry = p.vstRack[(size_t)findRackInstrumentIndexByReference(p, ref)];
        require(ref.equalsIgnoreCase(entry.name) || ref.equalsIgnoreCase(entry.pluginName),
                "Use a named effect reference for " + id, 5);
        require(!lib.info(id).description.isInstrument, id + " is not an effect", 5);
        return id;
    };
    for (int i=0; i<p.masterFxChain.size(); ++i)
    {
        const auto id = effect(p.masterFxChain[i]);
        const auto settings = insertSettings::read(p.masterFxParameters,p.masterFxChain,i);
        if (!settings.isVoid())
            lib.parameters(id, fields(settings, "master FX parameters"), "Master");
    }
    for (auto& bus : p.sharedFxBuses)
    {
        lib.parameters(effect(bus.effect), bus.parameters);
        require(bus.statePath.isEmpty(), "External bus state is unsupported: " + bus.name);
    }
    for (auto& clip : p.sampleClips)
        require(File(clip.path).existsAsFile(), "Missing sample: " + clip.path, 3);
    int index = 0;
    for (auto& t : p.tracks)
    {
        try
        {
            if (t.renderedAudioPath.isNotEmpty())
                require(File(t.renderedAudioPath).existsAsFile(), "Missing rendered audio", 3);
            if (t.trackType == "instrument")
            {
                auto id = instrumentId(p, t);
                require(File(resolveRackPluginPath(p, t)) == lib.file(id) && lib.info(id).description.isInstrument,
                        "Expected bundled instrument " + id, 5);
                require(t.vstiStateBase64.isEmpty() || validSnapshot(t.vstiStateBase64), "Invalid embedded VST3 state");
                require(t.vstiStatePath.isEmpty() || t.vstiStateBase64.isNotEmpty(), "Use embedded instrument state");
                if (id == "AI Sampler" && t.vstiStateBase64.isNotEmpty())
                {
                    MemoryOutputStream decoded;
                    if (Base64::convertFromBase64(decoded, t.vstiStateBase64))
                    {
                        const MemoryBlock state(decoded.getData(), decoded.getDataSize());
                        if (const auto component = aims::samplerComponentXml(state))
                        {
                            const auto map = component->getStringAttribute("CUSTOM_SFZ_PATH");
                            require(map.isEmpty() || File(map).existsAsFile(), "Missing SFZ map: " + map, 3);
                        }
                    }
                }
                lib.parameters(id, t.vstiParameters);
                for (auto& lane : t.automationLanes)
                    if (automationTargetIsVstParameter(lane.target))
                        lib.control(id, automationTargetParameterName(lane.target));
            }
            else
                require(resolveRackPluginPath(p, t).isEmpty(), "Sample track resolves to an instrument", 5);
            for (int i=0; i<t.vstFxChain.size(); ++i)
            {
                auto id = effect(t.vstFxChain[i]);
                auto settings = insertSettings::read(t.vstFxParameters,t.vstFxChain,i);
                if (!settings.isVoid())
                    lib.parameters(id, fields(settings, "FX parameters"), "Track " + String(index));
            }
        }
        catch (Failure& e)
        {
            e.message = "Track " + String(index) + " (" + t.name + "): " + e.message;
            throw;
        }
        ++index;
    }
}

inline var summary(const ProjectState& p, StringArray warnings = {})
{
    Array<var> tracks;
    for (auto& t : p.tracks)
        tracks.add(obj({{"track", tracks.size()},
                        {"name", t.name},
                        {"instrument", t.rackVst},
                        {"folder_id",t.folderId},
                        {"audible",projectTrackIsAudible(p,(int)tracks.size())},
                        {"notes", (int)t.notes.size()},
                        {"volume", t.volume},
                        {"pan", t.pan},
                        {"mute", t.mute},
                        {"solo", t.solo},
                        {"fx", t.vstFxChain},
                        {"lanes", (int)t.automationLanes.size()},
                        {"embedded", t.vstiStateBase64.isNotEmpty()},
                        {"sample_map", t.recoveredSampleMapPath}}));
    if (!p.getTotalNoteCount() && p.sampleClips.empty())
        warnings.add("No MIDI notes or sample clips");
    for (auto& s : p.midiSections)
        if (s.startTick + s.lengthTicks > p.rightLocatorTick)
        {
            warnings.add("Sections extend beyond the right locator");
            break;
        }
    Array<var> folders;
    for (const auto& f : p.trackFolders)
        folders.add(obj({{"id",f.id},{"name",f.name},{"mute",f.mute},{"solo",f.solo},{"collapsed",f.collapsed}}));
    return obj({{"bpm", p.bpm},
                {"meter", timeSignatureDisplayName(p)},
                {"ticks_per_quarter", kTicksPerBeat},
                {"start", p.leftLocatorTick},
                {"end", p.rightLocatorTick},
                {"seconds", p.rightLocatorSec - p.leftLocatorSec},
                {"timing", p.timing.save()},
                {"master", p.masterVolume},
                {"master_fx", p.masterFxChain},
                {"master_fx_parameters", p.masterFxParameters},
                {"folders", folders},
                {"tracks", tracks},
                {"patterns", (int)p.midiPatterns.size()},
                {"sections", (int)p.midiSections.size()},
                {"notes", p.getTotalNoteCount()},
                {"warnings", warnings}});
}

inline var inspect(Args& args)
{
    bool raw = args.take("--raw");
    auto pattern = args.option("--pattern");
    int track = args.index("--track", -1);
    require((int)raw + (int)pattern.isNotEmpty() + (int)(track >= 0) <= 1, "Choose one inspection mode", 2);
    auto file = path(args.finish(true));
    if (raw)
        return readJson(file);
    auto doc = load(file);
    auto& p = doc.project;
    if (pattern.isNotEmpty())
    {
        auto data = toVar(p);
        for (auto& item : list(data["midi_patterns"], "midi_patterns"))
            if (item["id"].toString() == pattern)
                return item;
        throw Failure{4, "Unknown pattern " + pattern};
    }
    if (track < 0)
        return summary(p);
    require(track < (int)p.tracks.size(), "No such track");
    auto result = toVar(p.tracks[(size_t)track]);
    result.getDynamicObject()->removeProperty("notes");
    result.getDynamicObject()->removeProperty("vsti_state_b64");
    Array<var> sections;
    for (auto& s : p.midiSections)
        if (s.trackIndex == track)
            sections.add(obj({{"pattern", s.patternId}, {"start", s.startTick}, {"length", s.lengthTicks}}));
    put(result, "sections", sections);
    return result;
}
} // namespace cli
