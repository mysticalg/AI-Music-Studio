#pragma once
#include "Project.h"
#include "../ImportedClips.h"

namespace cli
{
constexpr auto operations = R"(Pass a UTF-8 JSON array via --ops FILE or --ops - (stdin). Example for create:
[
  {"op":"track","name":"Guitar","instrument":"AI Clean Guitar","preset":"Velvet neck"},
  {"op":"pattern","track":0,"id":"A","length":1920,"notes":[[0,420,56,94],[960,480,63,83]]},
  {"op":"place","track":0,"id":"A","start":1920},
  {"op":"notes","id":"A","mode":"append","notes":[[480,240,60,87]]},
  {"op":"mix","track":0,"volume":0.7,"pan":-0.2,"gain_db":0,"mute":false,"solo":false},
  {"op":"params","track":0,"values":{"Pickup":65}},
  {"op":"automation","track":0,"target":"pan","points":[[0,-0.2],[3840,0.3]]},
  {"op":"fx","track":0,"chain":[{"id":"AI Delay","values":{"FX Mix":18},"bypass":false}]},
  {"op":"tempo","bpm":120,"points":[[0,120],[3840,128]],"swing":10,"numerator":4,"denominator":4},
  {"op":"master","volume":0.9,"ceiling_db":-1,"stereo_width":1.25},
  {"op":"range","start":0,"end":3840}
]
Notes are [offset,duration,MIDI pitch,velocity]. 'pattern' creates and places at start (default 0).
Optional allow_note_tails lets notes starting inside a pattern ring beyond its end.
{"op":"align_imports"} lays out legacy audio imports on shared four-bar boundaries.
'notes' defaults to replace, affecting all placements. 'place' reuses an ID. Set range for longer songs.
Folders: {"op":"folder","id":"drums","name":"Drums","solo":false,"collapsed":false}.
Assign: {"op":"mix","track":0,"folder":"drums"}; use folder:"" to ungroup.
Clear all track and folder switches: {"op":"all_switches","mute":false,"solo":false}.
Remove a folder keeping its tracks: {"op":"folder","id":"drums","remove":true}.
Mix fields are optional, including name. Automation replaces a lane, [] removes it.
Targets: volume, pan, vsti_output_gain_db or vsti_parameter:NAME. FX replaces the chain, [] clears.
Use "track":"master" for master FX. Optional slot values override a factory preset.
{"op":"fx","track":"master","chain":[{"id":"AI Compressor","preset":"Bus glue"}]}
{"op":"instrument","track":0,"instrument":"AI Piano","preset":"Felt Upright"}
{"op":"preset","track":0,"preset":2}
{"op":"sample-map","track":0,"sfz":"C:/My sounds/Choir.sfz"}
{"op":"recall","track":0,"from":"source.aims","source_track":1}
{"op":"sound","track":0,"from":"one-track-patch.aims"}
Sound imports a single voice and inserts, retaining your notes and mix.
Changing instruments removes old plugin-specific lanes.
Recall uses embedded state and overrides for the same instrument. Indices are zero based.)";

inline void addRack(ProjectState& p, Library& lib, String id, bool instrument)
{
    auto& desc = lib.info(id).description;
    require(desc.isInstrument == instrument, "Wrong plugin kind: " + id);
    if (findRackInstrumentIndexByReference(p, id) >= 0)
        return;
    VstInstrument entry;
    entry.path = lib.file(id).getFullPathName();
    entry.name = entry.pluginName = id;
    entry.isInstrument = instrument;
    entry.isEffect = !instrument;
    entry.category = instrument ? "Instrument" : "Effect";
    p.vstRack.push_back(entry);
}

inline void notes(MidiPattern& pattern, const var& rows)
{
    for (auto& row : list(rows, "notes"))
    {
        require(row.isArray() && row.size() == 4, "Expected [start,duration,pitch,velocity]");
        MidiNote n;
        n.startTick = integer(row[0], "start");
        n.durationTick = integer(row[1], "duration", 1);
        n.pitch = integer(row[2], "pitch", 0, 127);
        n.velocity = integer(row[3], "velocity", 1, 127);
        require(n.startTick < pattern.lengthTicks &&
                (pattern.allowNoteTails || n.durationTick <= pattern.lengthTicks - n.startTick),
                "Note extends past pattern " + pattern.id);
        pattern.notes.push_back(n);
    }
}

template <class Lane> void readPoints(Lane& lane, const var& values, double lo, double hi)
{
    lane.clear();
    const auto& points = list(values, "points");
    lane.reserve(size_t(points.size()));
    for (auto& pair : points)
    {
        if (!pair.isArray() || pair.size() != 2)
            throw Failure{4, "Expected [tick,value]"};
        int tick = integer(pair[0], "tick");
        if (!lane.empty() && tick <= lane.back().tick)
            throw Failure{4, "Point ticks must be strictly increasing"};
        lane.push_back({tick, number(pair[1], "value", lo, hi)});
    }
}

inline void fx(ProjectState& p, Library& lib, const var& op, TrackState* t)
{
    keys(op, "track chain bypass");
    auto& chain = t ? t->vstFxChain : p.masterFxChain;
    auto& bypass = t ? t->vstFxSlotBypassed : p.masterFxSlotBypassed;
    (t ? t->vstFxBypassed : p.masterFxBypassed) = flag(op.getProperty("bypass", false), "bypass");
    chain.clear();
    bypass.clear();
    auto& settings = t ? t->vstFxParameters : p.masterFxParameters;
    settings = obj();
    for (auto& slot : list(op["chain"], "chain"))
    {
        keys(slot, "id values bypass preset state");
        auto id = str(slot["id"], "id");
        addRack(p, lib, id, false);
        chain.add(id);
        bypass.push_back(flag(slot.getProperty("bypass", false), "bypass"));
        auto params = slot.hasProperty("preset") ? lib.effectPreset(id,slot["preset"]) : obj();
        if (slot.hasProperty("state"))
        {
            const auto snapshot = path(str(slot["state"], "state"));
            MemoryBlock bytes;
            require(snapshot.existsAsFile() && snapshot.getSize() <= 32 * 1024 * 1024
                    && snapshot.loadFileAsData(bytes)
                    && validSnapshot(Base64::toBase64(bytes.getData(), bytes.getSize())),
                    "Select a valid saved VST3 effect state", 5);
            put(params, "__state_path", snapshot.getFullPathName());
        }
        if (slot.hasProperty("values"))
        {
            lib.parameters(id, fields(slot["values"], "values"));
            for (const auto& entry : fields(slot["values"], "values"))
                put(params, entry.name, entry.value);
        }
        if (slot.hasProperty("values") || slot.hasProperty("preset") || slot.hasProperty("state") || chain.indexOf(id)!=chain.size()-1)
            put(settings, insertSettings::key(chain,chain.size()-1), params);
    }
}

inline void apply(ProjectState& p, Library& lib, const var& op)
{
    auto action = str(op["op"], "op");
    if (action == "align_imports")
    {
        keys(op, "");
        aims::imported::alignLegacy(p);
        return;
    }
    if (action == "folder")
    {
        keys(op,"id name mute solo collapsed remove");
        const auto id = str(op["id"],"folder.id");
        int index = trackFolderIndex(p,id);
        if (op.hasProperty("remove") && flag(op["remove"],"remove"))
        {
            require(index >= 0,"Unknown folder: " + id);
            for (auto& t : p.tracks) if (t.folderId == id) t.folderId.clear();
            p.trackFolders.erase(p.trackFolders.begin()+index);
            return;
        }
        if (index < 0)
        {
            TrackFolder folder; folder.id = id; folder.name = str(op["name"],"folder.name");
            p.trackFolders.push_back(folder); index = (int)p.trackFolders.size()-1;
        }
        auto& folder = p.trackFolders[(size_t)index];
        if (op.hasProperty("name")) folder.name = str(op["name"],"folder.name");
        if (op.hasProperty("mute")) folder.mute = flag(op["mute"],"mute");
        if (op.hasProperty("solo")) folder.solo = flag(op["solo"],"solo");
        if (op.hasProperty("collapsed")) folder.collapsed = flag(op["collapsed"],"collapsed");
        return;
    }
    if (action == "all_switches")
    {
        keys(op,"mute solo");
        require(op.hasProperty("mute") || op.hasProperty("solo"), "Specify mute or solo");
        const bool mute = op.hasProperty("mute") && flag(op["mute"],"mute");
        const bool solo = op.hasProperty("solo") && flag(op["solo"],"solo");
        for (auto& t : p.tracks)
        {
            if (op.hasProperty("mute")) t.mute = mute;
            if (op.hasProperty("solo")) t.solo = solo;
        }
        for (auto& f : p.trackFolders)
        {
            if (op.hasProperty("mute")) f.mute = false;
            if (op.hasProperty("solo")) f.solo = false;
        }
        return;
    }
    if (action == "tempo")
    {
        keys(op, "bpm points swing numerator denominator");
        require(op.hasProperty("bpm") || op.hasProperty("points") || op.hasProperty("swing") ||
                op.hasProperty("numerator") || op.hasProperty("denominator"),
                "Supply bpm, points, swing or a time signature");
        if (op.hasProperty("numerator"))
            p.timeSigNumerator = integer(op["numerator"], "numerator", 1, 32);
        if (op.hasProperty("denominator"))
        {
            const int d = integer(op["denominator"], "denominator", 1, 32);
            require(d == normaliseTimeSignatureDenominator(d), "Time signature denominator must be a power of two");
            p.timeSigDenominator = d;
        }
        if (op.hasProperty("bpm"))
        {
            p.bpm = integer(op["bpm"], "bpm", 20, 300);
            p.timing.tempo.clear();
        }
        if (op.hasProperty("swing"))
            p.timing.amount = number(op["swing"], "swing", 0, 100);
        if (op.hasProperty("points"))
            readPoints(p.timing.tempo, op["points"], 20, 300);
        return;
    }
    if (action == "range")
    {
        keys(op, "start end");
        p.leftLocatorTick = integer(op["start"], "start");
        p.rightLocatorTick = integer(op["end"], "end", p.leftLocatorTick + 1);
        return;
    }
    if (action == "master")
    {
        keys(op, "volume ceiling_db stereo_width");
        if (op.hasProperty("stereo_width"))
            p.stereoWidth = number(op["stereo_width"], "stereo_width", 0, 2);
        if (op.hasProperty("volume"))
            p.masterVolume = number(op["volume"], "volume", 0, 2);
        if (op.hasProperty("ceiling_db"))
            p.outputCeilingDb = number(op["ceiling_db"], "ceiling_db", -12, 0);
        return;
    }
    if (action == "track")
    {
        keys(op, "name instrument preset");
        TrackState t;
        t.rackVst = t.instrument = str(op["instrument"], "instrument");
        addRack(p, lib, t.instrument, true);
        t.name = str(op.getProperty("name", t.instrument), "name");
        t.instrumentMode = "VSTI Rack";
        t.themeColourSlot = (int)p.tracks.size();
        if (op.hasProperty("preset"))
            t.vstiStateBase64 = lib.preset(t.instrument, op["preset"]);
        if (t.instrument == "AI Clean Guitar")
            t.vstiParameters.set("Tone profile", 20.0);
        p.tracks.push_back(t);
        return;
    }
    if (action == "notes")
    {
        keys(op, "id notes mode");
        auto id = str(op["id"], "id");
        auto* pattern = findMidiPattern(p, id);
        require(pattern, "Unknown pattern " + id);
        auto mode = op.getProperty("mode", "replace").toString();
        require(mode == "replace" || mode == "append", "Use replace or append");
        if (mode == "replace")
            pattern->notes.clear();
        notes(*pattern, op["notes"]);
        return;
    }
    if (action == "fx" && op["track"].toString() == "master")
        return fx(p, lib, op, nullptr);
    require(
        StringArray{"mix", "fx", "pattern", "place", "instrument", "sound", "preset", "params", "recall", "automation", "sample-map"}
            .contains(action),
        "Unknown op '" + action + "'. See operations.");
    int index = integer(op["track"], "track", 0, (int)p.tracks.size() - 1);
    auto& t = p.tracks[(size_t)index];
    if (action == "mix")
    {
        keys(op, "track name volume pan gain_db mute solo folder");
        if (op.hasProperty("folder"))
        {
            require(op["folder"].isString(), "folder must be an ID or an empty string");
            const auto id = op["folder"].toString();
            require(id.isEmpty() || trackFolderIndex(p,id) >= 0,"Unknown folder: " + id);
            t.folderId = id;
        }
        if (op.hasProperty("name"))
            t.name = str(op["name"], "name");
        if (op.hasProperty("volume"))
            t.volume = number(op["volume"], "volume", 0, 2);
        if (op.hasProperty("pan"))
            t.pan = number(op["pan"], "pan", -1, 1);
        if (op.hasProperty("gain_db"))
            t.vstiOutputGainDb = number(op["gain_db"], "gain_db", -48, 24);
        if (op.hasProperty("mute"))
            t.mute = flag(op["mute"], "mute");
        if (op.hasProperty("solo"))
            t.solo = flag(op["solo"], "solo");
        return;
    }
    if (action == "fx")
        return fx(p, lib, op, &t);
    if (action == "sample-map")
    {
        keys(op, "track sfz");
        const auto map = path(str(op["sfz"], "sfz"));
        const auto snapshot = lib.sampleMap(map);
        addRack(p, lib, "AI Sampler", true);
        std::erase_if(t.automationLanes, [](auto& lane) { return automationTargetIsVstParameter(lane.target); });
        sanitiseArrangementAutomationLaneVisibility(t);
        t.trackType = "instrument";
        t.instrumentMode = "VSTI Rack";
        t.rackVst = "AI Sampler";
        t.instrument = map.getFileNameWithoutExtension();
        t.recoveredSampleMapPath = map.getFullPathName();
        t.synthProfile = "vst_instrument";
        t.vstiStateBase64 = snapshot;
        t.vstiStatePath.clear();
        t.vstiParameters.clear();
        t.vstiInputBusRoutes.clear();
        t.vstiOutputBusRoutes.clear();
        return;
    }
    if (action == "automation")
    {
        keys(op, "track target points enabled");
        AutomationLane lane;
        lane.target = str(op["target"], "target");
        if (automationTargetIsVstParameter(lane.target))
            lib.control(instrumentId(p, t), automationTargetParameterName(lane.target));
        else
            require(availableAutomationTargets(t).contains(lane.target), "Invalid target: " + lane.target);
        lane.enabled = flag(op.getProperty("enabled", true), "enabled");
        if (lane.target == "volume")
            lane.mixReference = t.volume;
        if (lane.target == "pan")
            lane.mixReference = t.pan;
        auto [lo, hi] = automationTargetBounds(t, lane.target);
        readPoints(lane.points, op["points"], lo, hi);
        std::erase_if(t.automationLanes, [&](auto& l) { return l.target.equalsIgnoreCase(lane.target); });
        if (!lane.points.empty())
            t.automationLanes.push_back(std::move(lane));
        return;
    }
    require(t.trackType == "instrument", "Expected instrument track");
    if (action == "pattern" || action == "place")
    {
        auto id = str(op["id"], "id");
        if (action == "pattern")
        {
            keys(op, "id name track start notes length allow_note_tails");
            require(id == id.trim(), "Remove leading or trailing spaces from the pattern ID");
            require(!findMidiPattern(p, id), "Duplicate pattern " + id);
            MidiPattern pattern;
            pattern.id = id;
            pattern.name = str(op.getProperty("name", id), "name");
            pattern.allowNoteTails = flag(op.getProperty("allow_note_tails", false), "allow_note_tails");
            pattern.lengthTicks = integer(op.getProperty("length", ticksPerBar(p)), "length", kMinSequenceSnapTicks);
            if (op.hasProperty("notes"))
                notes(pattern, op["notes"]);
            p.midiPatterns.push_back(pattern);
        }
        else
            keys(op, "id track start");
        auto* pattern = findMidiPattern(p, id);
        require(pattern, "Unknown pattern " + id);
        MidiSection section;
        section.patternId = id;
        section.name = pattern->name;
        section.trackIndex = index;
        section.startTick = integer(op.getProperty("start", 0), "start");
        section.lengthTicks = pattern->lengthTicks;
        p.midiSections.push_back(section);
        return;
    }
    if (action == "instrument" || action == "sound")
    {
        TrackState voice;
        if (action == "sound")
        {
            keys(op, "track from");
            auto source = load(path(str(op["from"], "from")));
            require(source.project.tracks.size() == 1 && source.project.tracks[0].trackType == "instrument",
                    "Use a one-instrument .aims sound");
            validate(source.project, lib);
            voice = source.project.tracks[0];
            require(voice.rackVst == instrumentId(source.project, voice), "Expected named bundled instrument");
            for (auto ref : voice.vstFxChain)
                addRack(p, lib, ref, false);
            t.vstFxChain = voice.vstFxChain;
            t.vstFxParameters = voice.vstFxParameters;
            t.vstFxSlotBypassed = voice.vstFxSlotBypassed;
            t.vstFxBypassed = voice.vstFxBypassed;
        }
        else
        {
            keys(op, "track instrument preset");
            voice.rackVst = str(op["instrument"], "instrument");
            require(lib.info(voice.rackVst).description.isInstrument, "Expected an instrument");
            if (op.hasProperty("preset"))
                voice.vstiStateBase64 = lib.preset(voice.rackVst, op["preset"]);
            if (voice.rackVst == "AI Clean Guitar")
                voice.vstiParameters.set("Tone profile", 20.0);
        }
        addRack(p, lib, voice.rackVst, true);
        if (t.rackVst != voice.rackVst)
        {
            std::erase_if(t.automationLanes, [](auto& lane) { return automationTargetIsVstParameter(lane.target); });
            sanitiseArrangementAutomationLaneVisibility(t);
            t.vstiInputBusRoutes.clear();
            t.vstiOutputBusRoutes.clear();
        }
        t.instrumentMode = "VSTI Rack";
        t.instrument = t.rackVst = voice.rackVst;
        t.vstiStatePath.clear();
        t.vstiStateBase64 = voice.vstiStateBase64;
        t.recoveredSampleMapPath = voice.recoveredSampleMapPath;
        t.vstiParameters = voice.vstiParameters;
        t.midiProgram = voice.midiProgram;
        t.synthProfile = voice.synthProfile;
        t.vstiWetMix = voice.vstiWetMix;
        return;
    }
    auto id = instrumentId(p, t);
    if (action == "preset")
    {
        keys(op, "track preset");
        t.vstiStateBase64 = lib.preset(id, op["preset"]);
        t.recoveredSampleMapPath.clear();
        t.vstiStatePath.clear();
        // Guitar programmes change the original 20 knobs. Keep explicit
        // playing-style overrides just as the instrument's preset menu does.
        juce::NamedValueSet playing;
        if (id == "AI Clean Guitar")
            for (auto key : { "Tone profile", "Technique", "Variation", "Legato", "Slide time", "Cabinet", "Strum",
                              "Pitch Offset", "Recorded Voice", "Recorded Mix" })
                if (t.vstiParameters.contains(key))
                    playing.set(key, t.vstiParameters[key]);
        t.vstiParameters = std::move(playing);
    }
    else if (action == "recall")
    {
        keys(op, "track from source_track");
        auto other = load(path(str(op["from"], "from")));
        auto& source = other.project;
        auto& original =
            source.tracks[(size_t)integer(op["source_track"], "source_track", 0, (int)source.tracks.size() - 1)];
        require(instrumentId(source, original) == id, "Recall requires the same instrument");
        require(validSnapshot(original.vstiStateBase64), "Source has no valid embedded state");
        t.vstiStateBase64 = original.vstiStateBase64;
        t.recoveredSampleMapPath = original.recoveredSampleMapPath;
        t.vstiStatePath.clear();
        t.vstiParameters = original.vstiParameters;
    }
    else
    {
        keys(op, "track values");
        auto& values = fields(op["values"], "values");
        lib.parameters(id, values);
        for (auto& item : values)
            t.vstiParameters.set(item.name, item.value);
    }
}

inline void edit(ProjectState& p, Library& lib, const String& source)
{
    var ops;
    if (source == "-")
    {
        std::string input((std::istreambuf_iterator<char>(std::cin)), {});
        ops = parse(String::fromUTF8(input.data(), (int)input.size()));
    }
    else
        ops = readJson(path(source));
    int i = 0;
    for (auto& op : list(ops, "operations"))
    {
        try
        {
            apply(p, lib, op);
        }
        catch (Failure& e)
        {
            e.message = "ops[" + String(i) + "]: " + e.message;
            throw;
        }
        ++i;
    }
}
} // namespace cli
