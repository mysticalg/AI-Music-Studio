#include "CprFileIO.h"
#include "BundledContent.h"
#include "SampleFileIO.h"
#include "CprRecoveredPresets.h"
#include "InsertSettings.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <deque>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <vector>

namespace aims
{
namespace
{
constexpr size_t maxCprBytes = 64u * 1024u * 1024u;
constexpr int sourceTicksPerBeat = 480; // Observed Cubase 5 MIDI project tick resolution.

struct Bytes
{
    const uint8_t* data = nullptr;
    size_t size = 0;

    bool has(size_t at, size_t count) const { return at <= size && count <= size - at; }
    uint16_t u16(size_t at) const
    {
        return has(at, 2) ? static_cast<uint16_t>((data[at] << 8) | data[at + 1]) : 0;
    }
    uint32_t u32(size_t at) const
    {
        return has(at, 4) ? (uint32_t(data[at]) << 24) | (uint32_t(data[at + 1]) << 16)
                                  | (uint32_t(data[at + 2]) << 8) | uint32_t(data[at + 3]) : 0;
    }
    uint64_t u64(size_t at) const { return (uint64_t(u32(at)) << 32) | u32(at + 4); }
    double f64(size_t at) const
    {
        const auto bits = u64(at);
        double value = 0.0;
        std::memcpy(&value, &bits, sizeof(value));
        return value;
    }
    float f32(size_t at) const
    {
        const auto bits = u32(at);
        float value = 0.0f;
        std::memcpy(&value, &bits, sizeof(value));
        return value;
    }
    bool equals(size_t at, const char* text, size_t length) const
    {
        return has(at, length) && std::memcmp(data + at, text, length) == 0;
    }
    size_t find(const char* text, size_t length, size_t begin, size_t end) const
    {
        end = std::min(end, size);
        if (length == 0 || begin > end || length > end - begin)
            return size;
        for (auto p = begin; p <= end - length; ++p)
            if (equals(p, text, length))
                return p;
        return size;
    }
};

struct Chunk { size_t payload = 0, size = 0; juce::String tag; };
struct Span { size_t header = 0, body = 0, size = 0; };
struct RawNote { double position = 0.0, duration = 0.0; int channel = 0, pitch = 0, velocity = 0; };
struct ParsedPart
{
    juce::String name;
    std::vector<RawNote> notes;
    uint32_t eventCount = 0;
};

bool readString(const Bytes& bytes, size_t& position, size_t end, juce::String& value)
{
    if (position > end || end > bytes.size || end - position < 4)
        return false;
    const auto length = bytes.u32(position);
    if (length < 1 || length > 4096 || length > end - position - 4)
        return false;
    const auto text = position + 4;
    size_t textLength = length;
    if (length >= 4 && bytes.data[text + length - 4] == 0
        && bytes.data[text + length - 3] == 0xef
        && bytes.data[text + length - 2] == 0xbb
        && bytes.data[text + length - 1] == 0xbf)
        textLength -= 4;
    else if (bytes.data[text + length - 1] == 0)
        --textLength;
    else
        return false;
    value = juce::String::fromUTF8(reinterpret_cast<const char*>(bytes.data + text),
                                   static_cast<int>(textLength));
    position = text + length;
    return true;
}

bool readTrackName(const Bytes& bytes, const Span& track, juce::String& value)
{
    if (track.size < 38)
        return false;
    const auto end = track.body + track.size;
    const auto token = bytes.u32(track.body + 26);
    size_t nameAt = 0;
    if (token == 0xffffffffu)
    {
        // The first MListNode occurrence can declare the class inline.
        if (track.size < 54 || bytes.u32(track.body + 30) != 10
            || !bytes.equals(track.body + 34, "MListNode", 9)
            || !bytes.has(track.body + 43, 1) || bytes.data[track.body + 43] != 0)
            return false;
        nameAt = track.body + 50;
    }
    else if ((token & 0x80000000u) != 0)
        nameAt = track.body + 34;
    else
        return false;
    return readString(bytes, nameAt, end, value);
}

bool envelope(const Bytes& bytes, std::vector<Chunk>& chunks, size_t& arrangementBegin,
              size_t& arrangementEnd, juce::String& error)
{
    if (bytes.size < 20 || !bytes.equals(0, "RIFF", 4) || !bytes.equals(8, "NUND", 4))
    {
        error = "This CPR is not a supported Cubase RIFF/NUND project.";
        return false;
    }
    if (uint64_t(bytes.u32(4)) + 12 != bytes.size)
    {
        error = "The CPR RIFF length does not match the file size.";
        return false;
    }
    for (size_t p = 12; p < bytes.size;)
    {
        if (!bytes.has(p, 8) || bytes.u32(p + 4) > bytes.size - p - 8)
        {
            error = "A CPR chunk extends past the end of the file.";
            return false;
        }
        const auto length = bytes.u32(p + 4);
        chunks.push_back({ p + 8, length,
                           juce::String::fromUTF8(reinterpret_cast<const char*>(bytes.data + p), 4) });
        p += 8 + length;
    }
    for (size_t i = 0; i + 1 < chunks.size(); ++i)
    {
        const auto& root = chunks[i];
        const auto& archive = chunks[i + 1];
        if (root.tag != "ROOT" || archive.tag != "ARCH")
            continue;
        if (bytes.find("Arrangement1", 12, root.payload, root.payload + root.size) != bytes.size)
        {
            arrangementBegin = archive.payload;
            arrangementEnd = archive.payload + archive.size;
            return true;
        }
    }
    error = "The CPR has no Arrangement1 archive.";
    return false;
}

std::optional<double> cycleLocatorSeconds(const Bytes& bytes, const std::vector<Chunk>& chunks,
                                          const char* locatorName)
{
    const auto nameLength = std::strlen(locatorName) + 1;
    for (size_t i = 0; i + 1 < chunks.size(); ++i)
    {
        const auto& root = chunks[i];
        const auto& archive = chunks[i + 1];
        if (root.tag != "ROOT" || archive.tag != "ARCH"
            || bytes.find("Devices", 7, root.payload, root.payload + root.size) == bytes.size)
            continue;
        auto p = archive.payload;
        const auto end = archive.payload + archive.size;
        while ((p = bytes.find(locatorName, nameLength, p, end)) != bytes.size)
        {
            if (p >= archive.payload + 4 && bytes.u32(p - 4) == nameLength)
            {
                const auto container = p + nameLength;
                if (bytes.has(container, 8) && bytes.u16(container) == 2
                    && bytes.u16(container + 2) == 6 && bytes.u32(container + 4) >= 1)
                {
                    const auto timeRecord = container + 8;
                    if (bytes.has(timeRecord, 19) && bytes.u32(timeRecord) == 5
                        && bytes.equals(timeRecord + 4, "Time", 4)
                        && bytes.data[timeRecord + 8] == 0 && bytes.u16(timeRecord + 9) == 4)
                    {
                        const auto seconds = bytes.f64(timeRecord + 11);
                        if (std::isfinite(seconds) && seconds >= 0 && seconds < 100000)
                            return seconds;
                    }
                }
            }
            ++p;
        }
    }
    return std::nullopt;
}

juce::String savedByCubaseVersion(const Bytes& bytes)
{
    constexpr char prefix[] = "Version ";
    const std::pair<size_t, size_t> regions[]
    {
        { 0, std::min<size_t>(bytes.size, 512) },
        { bytes.size > 2048 ? bytes.size - 2048 : 0, bytes.size }
    };
    for (const auto& [begin, end] : regions)
    {
        auto p = begin;
        while ((p = bytes.find(prefix, 8, p, end)) != bytes.size)
        {
            auto q = p + 8;
            while (q < end && q - p <= 24
                   && ((bytes.data[q] >= '0' && bytes.data[q] <= '9') || bytes.data[q] == '.'))
                ++q;
            if (q > p + 8 && q < end && bytes.data[q] == 0)
                return juce::String::fromUTF8(reinterpret_cast<const char*>(bytes.data + p),
                                              static_cast<int>(q - p));
            ++p;
        }
    }
    return {};
}

bool classSpans(const Bytes& bytes, size_t begin, size_t end, const char* className,
                std::vector<Span>& spans)
{
    const auto nameLength = std::strlen(className) + 1;
    const auto name = bytes.find(className, nameLength, begin, end);
    if (name == bytes.size || name < begin + 8 || bytes.u32(name - 8) != 0xffffffffu
        || bytes.u32(name - 4) != nameLength)
        return false;
    const auto symbol = name - 8 - begin;
    if (symbol >= 0x80000000u)
        return false;
    const auto inlineSizeAt = name + nameLength + 2;
    if (!bytes.has(inlineSizeAt, 4))
        return false;
    const auto add = [&](size_t header, size_t sizeAt)
    {
        if (sizeAt > end || end - sizeAt < 4)
            return;
        const auto size = bytes.u32(sizeAt);
        if (size > 0 && size <= end - sizeAt - 4)
            spans.push_back({ header, sizeAt + 4, size });
    };
    add(name - 8, inlineSizeAt);
    const auto token = 0x80000000u | static_cast<uint32_t>(symbol);
    for (auto p = begin; p + 8 <= end; ++p)
        if (bytes.u32(p) == token)
            add(p, p + 4);
    return !spans.empty();
}

bool skipObject(const Bytes& bytes, size_t& position, size_t end)
{
    if (position > end || end - position < 4)
        return false;
    auto token = bytes.u32(position);
    position += 4;
    while (token == 0xfffffffeu)
    {
        juce::String ignored;
        if (!readString(bytes, position, end, ignored) || end - position < 6)
            return false;
        position += 2; // class revision
        token = bytes.u32(position);
        position += 4;
    }
    if (token == 0xffffffffu)
    {
        juce::String ignored;
        if (!readString(bytes, position, end, ignored) || end - position < 2)
            return false;
        position += 2;
    }
    else if ((token & 0x80000000u) == 0)
        return true; // a previous object reference
    if (end - position < 4)
        return false;
    const auto bodySize = bytes.u32(position);
    position += 4;
    if (bodySize > end - position)
        return false;
    position += bodySize;
    return true;
}

bool parsePart(const Bytes& bytes, const Span& part, ParsedPart& parsed, juce::String& error)
{
    const auto end = part.body + part.size;
    auto p = part.body;
    if (!readString(bytes, p, end, parsed.name) || end - p < 16)
    {
        error = "Cannot read a Cubase MIDI part name or header.";
        return false;
    }
    const auto kind = bytes.u32(p);
    if (kind != 0 && kind != 17 && (kind < 1 || kind > 15))
    {
        error = "Unsupported Cubase MIDI part reference kind " + juce::String(kind) + ".";
        return false;
    }
    p += 12; // kind and two archive references (all supported Cubase 5 variants use this extent)
    parsed.eventCount = bytes.u32(p);
    p += 4;
    if (parsed.eventCount > 250000)
    {
        error = "Cubase MIDI part exceeds the bounded event count.";
        return false;
    }
    if (parsed.eventCount == 0 && p == end)
        return true;
    if (p >= end)
    {
        error = "A Cubase MIDI part has no class declaration count.";
        return false;
    }
    const auto classCount = bytes.data[p++];
    for (int i = 0; i < classCount; ++i)
    {
        if (!skipObject(bytes, p, end))
        {
            error = "A Cubase MIDI event class declaration is malformed.";
            return false;
        }
    }
    parsed.notes.reserve(parsed.eventCount);
    for (uint32_t index = 0; index < parsed.eventCount; ++index)
    {
        if (p >= end)
        {
            error = "A Cubase MIDI part ends before its declared event count.";
            return false;
        }
        const auto status = bytes.data[p++];
        if (status == 0)
        {
            if (!skipObject(bytes, p, end))
            {
                error = "An embedded Cubase MIDI event is malformed.";
                return false;
            }
            continue;
        }
        if (status != 0x40 && status != 0x70 && status != 0x80 && status != 0x90
            && status != 0xa0 && status != 0xb0 && status != 0xc0 && status != 0xd0
            && status != 0xe0 && status != 0xf0)
        {
            error = "Unsupported packed Cubase MIDI event at byte " + juce::String(static_cast<juce::int64>(p - 1)) + ".";
            return false;
        }
        const auto base = p;
        if (end - base < 17)
        {
            error = "A packed Cubase MIDI event has an incomplete header.";
            return false;
        }
        const auto attributes = bytes.u32(base + 13);
        if (attributes > 16)
        {
            error = "A packed Cubase MIDI event has an unsupported attribute count.";
            return false;
        }
        size_t prefix = 17;
        for (uint32_t attribute = 0; attribute < attributes; ++attribute)
        {
            if (prefix > end - base || end - base - prefix < 14)
            {
                error = "A packed Cubase MIDI attribute is incomplete.";
                return false;
            }
            const auto flags = bytes.u16(base + prefix + 4);
            if (flags != 1 && flags != 4)
            {
                error = "A nested Cubase MIDI attribute needs a newer CPR reader.";
                return false;
            }
            prefix += 14;
        }
        size_t tail = status == 0x80 || status == 0x90 ? 25 : status == 0x70 ? 26 : status == 0x40 ? 14 : 0;
        if (status == 0xf0)
        {
            if (prefix > end - base || end - base - prefix < 8)
            {
                error = "A Cubase SysEx event is incomplete.";
                return false;
            }
            const auto sysExSize = bytes.u32(base + prefix);
            if (sysExSize > end - base - prefix - 8)
            {
                error = "A Cubase SysEx event exceeds its part.";
                return false;
            }
            tail = 8 + sysExSize;
        }
        if (prefix > end - base || tail > end - base - prefix)
        {
            error = "A packed Cubase MIDI event exceeds its part.";
            return false;
        }
        if (status == 0x80 || status == 0x90)
        {
            const auto position = bytes.f64(base);
            const auto duration = bytes.f64(base + prefix);
            const auto channel = int(bytes.data[base + 8]);
            const auto pitch = int(bytes.data[base + 9]);
            const auto velocity = int(bytes.data[base + 10]);
            if (!std::isfinite(position) || !std::isfinite(duration) || std::abs(position) >= 1e9
                || duration < 0 || duration >= 1e8 || channel > 15 || pitch > 127 || velocity > 127)
            {
                error = "A packed Cubase MIDI note has invalid musical values.";
                return false;
            }
            parsed.notes.push_back({ position, duration, channel, pitch, velocity });
        }
        p = base + prefix + tail;
    }
    if (p != end)
    {
        error = "A Cubase MIDI part has bytes after its declared events; the layout may differ.";
        return false;
    }
    return true;
}

int scaleTick(double sourceTick)
{
    return juce::jlimit(0, 100000000, juce::roundToInt(sourceTick * double(kTicksPerBeat) / sourceTicksPerBeat));
}

struct InstrumentChoice { const char* plugin; const char* preset; };

int mappedDrumPitch(const juce::String& trackName, int sourcePitch)
{
    // The Cubase drum lanes below use notes from a legacy kit. The bundled
    // Classic 909 preset assigns these sounds to a different keyboard layout.
    if (trackName.equalsIgnoreCase("ride") && sourcePitch == 49) return 46;
    if (trackName.equalsIgnoreCase("cymbals"))
    {
        if (sourcePitch == 42) return 40;
        if (sourcePitch == 46) return 41;
    }
    if (trackName.equalsIgnoreCase("sh") && sourcePitch == 44) return 40;
    return sourcePitch;
}

InstrumentChoice instrumentForTrack(const juce::String& rawName)
{
    const auto name = rawName.toLowerCase();
    if (name == "kick" || name == "ride" || name == "cymbals" || name == "sh" || name == "drums")
        return { "AI Drum Machine", "Classic 909" };
    if (name == "string ensemble 1") return { "AI Strings", "Lush Section" };
    if (name == "string ensemble 2") return { "AI Strings", "Chamber Ensemble" };
    if (name.startsWith("choir aahs")) return { "AI Choir", "Mixed Choir" };
    if (name == "contrabass") return { "AI Upright Bass", "Warm Upright" };
    if (name == "copy of contrabass") return { "AI Bass Synth", "Square Bass" };
    if (name.contains("bellz")) return { "AI Mallets", "Glockenspiel" };
    if (name.contains("hands up bells")) return { "AI Pluck Synth", "Bell Pluck" };
    if (name.contains("wavetable rotor")) return { "Virus Synth", "Wide Pad" };
    if (name.contains("drum") || name.contains("kit") || name.contains("percussion"))
        return { "AI Drum Machine", "Classic 909" };
    if (name.contains("synth bass") || name.contains("sub bass"))
        return { "AI Bass Synth", "Sub Bass" };
    if (name.contains("upright bass") || name.contains("double bass") || name.contains("contrabass"))
        return { "AI Upright Bass", "Warm Upright" };
    if (name.contains("bass")) return { "AI Bass Guitar", "Round Bass" };
    if (name.contains("synth string")) return { "AI String Synth", "Soft Strings" };
    if (name.contains("string") || name.contains("ensemble") || name.contains("ensmble")
        || name.contains("violin") || name.contains("viola") || name.contains("cello"))
        return { "AI Strings", "Chamber Ensemble" };
    if (name.contains("choir") || name.contains("voice") || name.contains("vocal"))
        return { "AI Choir", "Mixed Choir" };
    if (name.contains("bell") || name.contains("pluck"))
        return { "AI Pluck Synth", "Bell Pluck" };
    if (name.contains("mallet") || name.contains("marimba") || name.contains("vibraphone"))
        return { "AI Mallets", "Concert Vibraphone" };
    if (name.contains("guitar")) return { "AI Clean Guitar", "Upstroke" };
    if (name.contains("organ")) return { "AI Organ", "Warm Diapason" };
    if (name.contains("harp")) return { "AI Harp", "Concert Harp" };
    if (name.contains("flute") || name.contains("whistle")) return { "AI Flute", "Concert Flute" };
    if (name.contains("reed") || name.contains("oboe") || name.contains("clarinet"))
        return { "AI Reeds", "Orchestral Clarinet" };
    if (name.contains("brass") || name.contains("horn") || name.contains("trumpet"))
        return { "AI Brass", "Brass Section" };
    if (name.contains("pad") || name.contains("atmosphere")) return { "AI Pad Synth", "Warm Pad" };
    if (name.contains("lead") || name.contains("synth")) return { "AI Lead Synth", "Soft Lead" };
    if (name.contains("electric piano") || name.contains("rhodes"))
        return { "AI Electric Piano", "Stage Tines" };
    if (name.contains("piano") || name.contains("keys")) return { "AI Piano", "Concert Grand" };
    return { "AI Piano", "Concert Grand" };
}

void addRackInstrument(ProjectState& project, const juce::String& plugin, juce::StringArray& warnings)
{
    for (const auto& entry : project.vstRack)
        if (entry.name.equalsIgnoreCase(plugin))
            return;
    const auto bundle = bundledInstrumentsDirectory().getChildFile(plugin + ".vst3");
    VstInstrument entry;
    entry.name = plugin;
    entry.path = bundle.getFullPathName();
    entry.pluginName = plugin;
    entry.isInstrument = true;
    entry.hostSupported = bundle.exists();
    if (!entry.hostSupported)
    {
        entry.hostError = "Bundled VST3 not found at import time";
        warnings.addIfNotAlreadyThere(plugin + ": bundled VST3 was not found beside this Mutagen executable.");
    }
    project.vstRack.push_back(std::move(entry));
    project.vstiPaths.addIfNotAlreadyThere(bundle.getFullPathName());
}

juce::StringArray legacyPluginNames(const Bytes& bytes)
{
    constexpr char key[] = "Plugin Name\0";
    juce::StringArray found;
    for (size_t p = 0; p + 4 + sizeof(key) + 2 + 4 < bytes.size; ++p)
    {
        if (bytes.u32(p) != 12 || !bytes.equals(p + 4, key, 12) || bytes.u16(p + 16) != 8)
            continue;
        auto valueAt = p + 18;
        juce::String name;
        if (readString(bytes, valueAt, bytes.size, name) && name.isNotEmpty()
            && !name.equalsIgnoreCase("Standard Panner"))
            found.addIfNotAlreadyThere(name);
    }
    return found;
}

struct AudioSource
{
    juce::String displayName, filename, storedDirectory;
    juce::File resolved;
    SampleAsset asset;
};

std::map<uint32_t, AudioSource> readAudioSources(const Bytes& bytes, size_t arrangementBegin,
                                                  const std::vector<Span>& clipSpans)
{
    std::map<uint32_t, AudioSource> sources;
    for (const auto& clipSpan : clipSpans)
    {
        AudioSource source;
        auto nameAt = clipSpan.body;
        readString(bytes, nameAt, clipSpan.body + clipSpan.size, source.displayName);
        juce::String pendingFilename;
        const auto end = clipSpan.body + clipSpan.size;
        for (auto p = clipSpan.body; p + 8 <= end; ++p)
        {
            auto next = p;
            juce::String value;
            if (!readString(bytes, next, end, value) || value.length() > 512)
                continue;
            if (value.endsWithIgnoreCase(".wav") && !value.containsChar('\\') && !value.containsChar('/'))
                pendingFilename = value;
            else if (value.contains(":\\") && value.endsWithChar('\\') && pendingFilename.isNotEmpty())
            {
                source.filename = pendingFilename;
                source.storedDirectory = value;
            }
        }
        if (source.filename.isEmpty())
            source.filename = pendingFilename;
        if (clipSpan.body >= arrangementBegin + 4 && source.filename.isNotEmpty())
            sources[static_cast<uint32_t>(clipSpan.body - 4 - arrangementBegin)] = std::move(source);
    }
    return sources;
}

int directorySuffixScore(const juce::String& originalPath, const juce::File& candidate)
{
    if (originalPath.isEmpty())
        return 0;
    auto original = juce::File(originalPath);
    auto current = candidate.getParentDirectory();
    int score = 0;
    for (int depth = 0; depth < 6; ++depth)
    {
        if (!original.getFileName().equalsIgnoreCase(current.getFileName()))
            break;
        score += 10;
        const auto originalParent = original.getParentDirectory();
        const auto currentParent = current.getParentDirectory();
        if (originalParent == original || currentParent == current)
            break;
        original = originalParent;
        current = currentParent;
    }
    return score;
}

void resolveAudioSources(const juce::File& cprFile, std::map<uint32_t, AudioSource>& sources,
                         juce::StringArray& warnings)
{
    std::set<std::string> namesToFind;
    for (auto& [id, source] : sources)
    {
        juce::ignoreUnused(id);
        if (source.storedDirectory.isNotEmpty())
        {
            auto stored = juce::File(source.storedDirectory).getChildFile(source.filename);
            if (stored.existsAsFile())
                source.resolved = stored;
        }
        if (!source.resolved.existsAsFile())
            namesToFind.insert(source.filename.toLowerCase().toStdString());
    }
    if (!namesToFind.empty())
    {
        auto root = cprFile.getParentDirectory();
        for (int depth = 0; depth < 3; ++depth)
        {
            const auto parent = root.getParentDirectory();
            if (parent == root || parent.getParentDirectory() == parent)
                break; // never recurse from a whole drive root
            root = parent;
        }
        // One bounded pass finds all requested names. Non-recursive listing and
        // explicit link checks prevent junctions from escaping the selected tree.
        std::map<std::string, std::vector<juce::File>> found;
        std::deque<std::pair<juce::File, int>> queue;
        if (root.isDirectory() && !root.isSymbolicLink())
            queue.emplace_back(root, 0);
        int directories = 0, entries = 0;
        while (!queue.empty() && directories < 12000 && entries < 160000)
        {
            auto [folder, depth] = queue.front();
            queue.pop_front();
            ++directories;
            for (const auto& child : folder.findChildFiles(juce::File::findFilesAndDirectories, false))
            {
                if (++entries >= 160000)
                    break;
                if (child.isSymbolicLink())
                    continue;
                if (child.isDirectory())
                {
                    if (depth < 12)
                        queue.emplace_back(child, depth + 1);
                    continue;
                }
                const auto key = child.getFileName().toLowerCase().toStdString();
                if (namesToFind.contains(key))
                    found[key].push_back(child);
            }
        }
        if (directories >= 12000 || entries >= 160000)
            warnings.add("Sample search reached its directory/file limit; some media may need manual relinking.");
        for (auto& [id, source] : sources)
        {
            juce::ignoreUnused(id);
            if (source.resolved.existsAsFile())
                continue;
            const auto it = found.find(source.filename.toLowerCase().toStdString());
            if (it == found.end())
                continue;
            auto bestScore = std::numeric_limits<int>::min();
            for (const auto& candidate : it->second)
            {
                const auto score = directorySuffixScore(source.storedDirectory, candidate);
                if (score > bestScore)
                {
                    bestScore = score;
                    source.resolved = candidate;
                }
            }
        }
    }
    for (auto& [id, source] : sources)
    {
        juce::ignoreUnused(id);
        if (source.resolved.existsAsFile())
        {
            if (auto result = loadSampleAssetFromFile(source.resolved, source.asset); result.failed())
                warnings.add(source.filename + ": file exists but its audio format could not be read.");
        }
        else
            warnings.add(source.filename + ": Cubase sample could not be found; original folder was "
                         + source.storedDirectory);
    }
}
} // namespace

juce::Result importCprFileToProject(const juce::File& file,
                                    ProjectState& project,
                                    juce::StringArray& warnings)
{
    if (!file.existsAsFile())
        return juce::Result::fail("CPR file not found.");
    if (file.getSize() <= 0 || file.getSize() > static_cast<juce::int64>(maxCprBytes))
        return juce::Result::fail("CPR exceeds the supported 64 MB import limit.");
    juce::MemoryBlock source;
    if (!file.loadFileAsData(source))
        return juce::Result::fail("Could not read the CPR file.");
    const Bytes bytes { static_cast<const uint8_t*>(source.getData()), source.getSize() };
    std::vector<Chunk> chunks;
    size_t arrangementBegin = 0, arrangementEnd = 0;
    juce::String error;
    if (!envelope(bytes, chunks, arrangementBegin, arrangementEnd, error))
        return juce::Result::fail(error);
    const auto cubaseVersion = savedByCubaseVersion(bytes);
    if (!cubaseVersion.startsWith("Version 1.") && !cubaseVersion.startsWith("Version 2.")
        && !cubaseVersion.startsWith("Version 3.") && !cubaseVersion.startsWith("Version 5."))
        return juce::Result::fail("This CPR uses a Cubase version outside the supported RIFF/NUND 1/2/3/5 layouts.");

    std::vector<Span> trackSpans, instrumentTrackSpans, eventSpans, partSpans, tempoSpans,
                      audioTrackSpans, audioEventSpans, audioClipSpans, signatureSpans;
    classSpans(bytes, arrangementBegin, arrangementEnd, "MMidiTrackEvent", trackSpans);
    classSpans(bytes, arrangementBegin, arrangementEnd, "MInstrumentTrackEvent", instrumentTrackSpans);
    trackSpans.insert(trackSpans.end(), instrumentTrackSpans.begin(), instrumentTrackSpans.end());
    std::sort(trackSpans.begin(), trackSpans.end(),
              [] (const Span& a, const Span& b) { return a.header < b.header; });
    classSpans(bytes, arrangementBegin, arrangementEnd, "MMidiPartEvent", eventSpans);
    classSpans(bytes, arrangementBegin, arrangementEnd, "MMidiPart", partSpans);
    if (!classSpans(bytes, arrangementBegin, arrangementEnd, "MTempoTrackEvent", tempoSpans))
        return juce::Result::fail("This CPR has no supported Cubase tempo track.");
    classSpans(bytes, arrangementBegin, arrangementEnd, "MSignatureTrackEvent", signatureSpans);
    classSpans(bytes, arrangementBegin, arrangementEnd, "MAudioTrackEvent", audioTrackSpans);
    if (trackSpans.empty() && audioTrackSpans.empty())
        return juce::Result::fail("This CPR has no supported Cubase MIDI or audio track records.");
    if (eventSpans.empty() != partSpans.empty())
        return juce::Result::fail("This CPR uses a MIDI part layout that the importer cannot decode yet.");
    if (!audioTrackSpans.empty()
        && (!classSpans(bytes, arrangementBegin, arrangementEnd, "MAudioEvent", audioEventSpans)
            || !classSpans(bytes, arrangementBegin, arrangementEnd, "PAudioClip", audioClipSpans)))
        return juce::Result::fail("Cubase audio tracks are present, but their clip records need a newer CPR reader.");

    ProjectState imported;
    imported.tracks.clear();
    imported.midiPatterns.clear();
    imported.midiSections.clear();
    imported.sampleClips.clear();
    imported.sampleAssets.clear();
    imported.vstRack.clear();
    imported.vstiPaths.clear();
    imported.tempoMarkers.clear();
    imported.leftLocatorTick = 0;
    imported.playheadTick = 0;
    imported.masterVolume = 0.32;
    imported.outputCeilingDb = -1.0;

    if (!tempoSpans.empty() && tempoSpans.front().size >= 8 && bytes.u32(tempoSpans.front().body) >= 1)
    {
        const auto secondsPerBeat = bytes.f32(tempoSpans.front().body + 4);
        if (!std::isfinite(secondsPerBeat) || secondsPerBeat < 0.1f || secondsPerBeat > 5.0f)
            return juce::Result::fail("The Cubase tempo record is outside the supported range.");
        imported.bpm = juce::jlimit(20, 300, juce::roundToInt(60.0 / secondsPerBeat));
        imported.tempoMarkers.push_back({ 0, imported.bpm });
        if (bytes.u32(tempoSpans.front().body) > 1)
            return juce::Result::fail("This CPR has tempo changes that require a newer importer.");
    }
    else
        return juce::Result::fail("This CPR has no readable Cubase tempo record.");
    if (!signatureSpans.empty() && signatureSpans.front().size >= 12
        && bytes.u32(signatureSpans.front().body) >= 1)
    {
        const auto numerator = int(bytes.u16(signatureSpans.front().body + 8));
        const auto denominator = int(bytes.u16(signatureSpans.front().body + 10));
        if (numerator >= 1 && numerator <= 32
            && (denominator == 1 || denominator == 2 || denominator == 4
                || denominator == 8 || denominator == 16))
        {
            imported.timeSigNumerator = numerator;
            imported.timeSigDenominator = denominator;
        }
        else
            warnings.add("The Cubase time-signature record was not decoded; 4/4 was used.");
        if (bytes.u32(signatureSpans.front().body) > 1)
            warnings.add("Later Cubase time-signature changes were not imported.");
    }

    auto maxEndTick = imported.defaultPatternTicks;
    int rawNotes = 0, visibleNotes = 0, hiddenNotes = 0, trimmedTails = 0;
    int mutedMidiParts = 0, mutedNotes = 0, mutedAudioClips = 0;
    int negativeSourceOffsets = 0;
    size_t ownedEvents = 0;
    for (const auto& trackSpan : trackSpans)
    {
        juce::String trackName;
        if (!readTrackName(bytes, trackSpan, trackName))
            return juce::Result::fail("A Cubase MIDI track name has an unsupported layout.");
        TrackState track;
        track.name = trackName.isNotEmpty() ? trackName : "Cubase MIDI";
        track.trackType = "instrument";
        track.instrumentMode = "VSTI Rack";
        track.synthProfile = "vst_instrument";
        track.themeColourSlot = static_cast<int>(imported.tracks.size());
        const auto trackIndex = static_cast<int>(imported.tracks.size());
        imported.tracks.push_back(std::move(track));
        juce::String firstPartName;
        std::map<std::pair<int, int>, int> drumPitchChanges;

        for (const auto& eventSpan : eventSpans)
        {
            if (eventSpan.header < trackSpan.body || eventSpan.header >= trackSpan.body + trackSpan.size)
                continue;
            ++ownedEvents;
            if (eventSpan.size < 26)
                return juce::Result::fail("A Cubase MIDI part event is too short.");
            const bool partMuted = (bytes.u16(eventSpan.body) & 2) != 0;
            if (partMuted) ++mutedMidiParts;
            const auto sourceStart = bytes.f64(eventSpan.body + 2);
            const auto sourceLength = bytes.f64(eventSpan.body + 10);
            const auto sourceOffset = bytes.f64(eventSpan.body + 18);
            if (!std::isfinite(sourceStart) || !std::isfinite(sourceLength) || !std::isfinite(sourceOffset)
                || sourceStart < 0 || sourceLength <= 0
                || sourceStart >= 1e9 || sourceLength >= 1e9 || std::abs(sourceOffset) >= 1e9)
                return juce::Result::fail("A Cubase MIDI part has invalid timing fields.");
            if (sourceOffset < 0)
                ++negativeSourceOffsets;
            const Span* child = nullptr;
            for (const auto& partSpan : partSpans)
            {
                if (partSpan.header >= eventSpan.body && partSpan.header < eventSpan.body + eventSpan.size)
                {
                    if (child != nullptr)
                        return juce::Result::fail("A Cubase MIDI part event contains multiple part bodies.");
                    child = &partSpan;
                }
            }
            if (child == nullptr)
                return juce::Result::fail("A Cubase MIDI part event has no part body.");
            ParsedPart parsed;
            if (!parsePart(bytes, *child, parsed, error))
                return juce::Result::fail(error + " File offset: " + juce::String(static_cast<juce::int64>(child->body)));
            if (firstPartName.isEmpty() && parsed.name.isNotEmpty())
                firstPartName = parsed.name;
            rawNotes += static_cast<int>(parsed.notes.size());
            MidiPattern pattern;
            pattern.id = juce::Uuid().toString();
            pattern.name = parsed.name.isNotEmpty() ? parsed.name : trackName;
            pattern.lengthTicks = juce::jmax(kMinSequenceSnapTicks, scaleTick(sourceLength));
            const auto windowEnd = sourceOffset + sourceLength;
            for (const auto& sourceNote : parsed.notes)
            {
                if (sourceNote.position < sourceOffset || sourceNote.position >= windowEnd)
                {
                    ++hiddenNotes;
                    continue;
                }
                MidiNote note;
                note.startTick = scaleTick(sourceNote.position - sourceOffset);
                const auto endTick = juce::jmin(pattern.lengthTicks,
                    scaleTick(sourceNote.position + sourceNote.duration - sourceOffset));
                note.durationTick = juce::jmax(1, endTick - note.startTick);
                if (sourceNote.position + sourceNote.duration > windowEnd)
                    ++trimmedTails;
                note.pitch = mappedDrumPitch(trackName, sourceNote.pitch);
                if (note.pitch != sourceNote.pitch)
                    ++drumPitchChanges[{ sourceNote.pitch, note.pitch }];
                note.velocity = juce::jlimit(1, 127, sourceNote.velocity);
                note.channel = sourceNote.channel;
                pattern.notes.push_back(note);
                if (partMuted) ++mutedNotes;
                else ++visibleNotes;
            }
            MidiSection section;
            section.muted = partMuted;
            section.trackIndex = trackIndex;
            section.startTick = scaleTick(sourceStart);
            section.lengthTicks = pattern.lengthTicks;
            section.name = pattern.name;
            section.patternId = pattern.id;
            maxEndTick = juce::jmax(maxEndTick, section.startTick + section.lengthTicks);
            imported.midiPatterns.push_back(std::move(pattern));
            imported.midiSections.push_back(std::move(section));
        }
        const auto genericMidiName = trackName.equalsIgnoreCase("MIDI")
            || trackName.startsWithIgnoreCase("MIDI ");
        const auto mappingCue = genericMidiName && firstPartName.isNotEmpty() ? firstPartName : trackName;
        const auto choice = instrumentForTrack(mappingCue);
        auto& importedTrack = imported.tracks[static_cast<size_t>(trackIndex)];
        importedTrack.rackVst = choice.plugin;
        importedTrack.instrument = choice.preset; // factory preset helper captures the matching VST3 state later
        addRackInstrument(imported, choice.plugin, warnings);
        if (mappingCue != trackName)
            warnings.add(trackName + ": used Cubase part name '" + mappingCue
                         + "' as the VST3 sound-category cue; legacy slot state still needs auditioning.");
        juce::StringArray sourceNoteMap;
        for (const auto& change : drumPitchChanges)
        {
            sourceNoteMap.add(juce::String(change.first.first) + "->" + juce::String(change.first.second));
            warnings.add(trackName + ": translated " + juce::String(change.second)
                         + " legacy-kit notes from MIDI " + juce::String(change.first.first)
                         + " to bundled Classic 909 MIDI " + juce::String(change.first.second)
                         + "; this changes the imported kit sound while the source CPR stays intact.");
        }
        importedTrack.cubaseSourceNoteMap = sourceNoteMap.joinIntoString(", ");
    }
    if (ownedEvents != eventSpans.size())
        return juce::Result::fail("Some Cubase MIDI part events could not be assigned to tracks.");

    struct PendingAudioClip
    {
        int trackIndex = 0;
        uint32_t sourceId = 0;
        double positionTicks = 0.0, frames = 0.0, sourceOffsetFrames = 0.0;
        bool muted = false;
    };
    std::vector<PendingAudioClip> pendingAudio;
    std::set<uint32_t> usedAudioSourceIds;
    size_t ownedAudioEvents = 0;
    for (const auto& trackSpan : audioTrackSpans)
    {
        juce::String trackName;
        if (!readTrackName(bytes, trackSpan, trackName))
            return juce::Result::fail("A Cubase audio track name has an unsupported layout.");
        TrackState track;
        track.name = trackName.isNotEmpty() ? trackName : "Cubase Audio";
        track.trackType = "sample";
        track.instrumentMode = "Audio Clip";
        track.instrument = "Sample";
        track.themeColourSlot = static_cast<int>(imported.tracks.size());
        const auto trackIndex = static_cast<int>(imported.tracks.size());
        imported.tracks.push_back(std::move(track));
        for (const auto& eventSpan : audioEventSpans)
        {
            if (eventSpan.header < trackSpan.body || eventSpan.header >= trackSpan.body + trackSpan.size)
                continue;
            ++ownedAudioEvents;
            if (eventSpan.size < 30)
                return juce::Result::fail("A Cubase audio event is too short.");
            const auto position = bytes.f64(eventSpan.body + 2);
            const auto frames = bytes.f64(eventSpan.body + 10);
            const auto sourceOffset = bytes.f64(eventSpan.body + 18);
            if (!std::isfinite(position) || !std::isfinite(frames) || !std::isfinite(sourceOffset)
                || position < 0 || position >= 1e9 || frames <= 0 || frames >= 1e9
                || sourceOffset < 0 || sourceOffset >= 1e9)
                return juce::Result::fail("A Cubase audio event has invalid timing or source fields.");
            const Span* inlineClip = nullptr;
            for (const auto& clipSpan : audioClipSpans)
            {
                if (clipSpan.header >= eventSpan.body && clipSpan.header < eventSpan.body + eventSpan.size)
                {
                    if (inlineClip != nullptr)
                        return juce::Result::fail("A Cubase audio event contains multiple inline clips.");
                    inlineClip = &clipSpan;
                }
            }
            const auto sourceId = inlineClip != nullptr
                ? static_cast<uint32_t>(inlineClip->body - 4 - arrangementBegin)
                : bytes.u32(eventSpan.body + 26);
            const bool eventMuted = (bytes.u16(eventSpan.body) & 2) != 0;
            if (eventMuted) ++mutedAudioClips;
            pendingAudio.push_back({ trackIndex, sourceId, position, frames, sourceOffset, eventMuted });
            usedAudioSourceIds.insert(sourceId);
        }
    }
    if (ownedAudioEvents != audioEventSpans.size())
        return juce::Result::fail("Some Cubase audio events could not be assigned to tracks.");
    auto audioSources = readAudioSources(bytes, arrangementBegin, audioClipSpans);
    for (auto it = audioSources.begin(); it != audioSources.end();)
        it = usedAudioSourceIds.contains(it->first) ? std::next(it) : audioSources.erase(it);
    if (audioSources.size() != usedAudioSourceIds.size())
        return juce::Result::fail("A Cubase audio event points to an unknown clip source.");
    if (!audioSources.empty())
        resolveAudioSources(file, audioSources, warnings);
    int unresolvedAudio = 0;
    for (const auto& event : pendingAudio)
    {
        const auto& media = audioSources.at(event.sourceId);
        const auto found = media.resolved.existsAsFile();
        const auto rate = found ? juce::jmax(1, media.asset.sampleRate) : 44100;
        SampleClip clip;
        clip.muted = event.muted;
        clip.path = found ? media.resolved.getFullPathName()
                          : juce::File(media.storedDirectory).getChildFile(media.filename).getFullPathName();
        clip.trackIndex = event.trackIndex;
        clip.startSec = event.positionTicks * 60.0 / (imported.bpm * sourceTicksPerBeat);
        clip.durationSec = event.frames / rate;
        clip.sourceOffsetSec = event.sourceOffsetFrames / rate;
        clip.sourceFileDurationSec = found ? media.asset.durationSec : 0.0;
        clip.sampleRate = rate;
        if (!found)
            ++unresolvedAudio;
        maxEndTick = juce::jmax(maxEndTick, secondsToTick(imported, clip.startSec + clip.durationSec));
        imported.sampleClips.push_back(std::move(clip));
    }
    for (const auto& [id, media] : audioSources)
    {
        juce::ignoreUnused(id);
        if (media.resolved.existsAsFile())
            imported.sampleAssets.push_back(media.asset);
    }
    // Convert supported source audio inserts before MIDI rack merging changes
    // track indices. Audio channels follow the source MIDI track containers.
    for (const auto& insert : findCprAudioChannelInserts(file, warnings))
    {
        if (!juce::isPositiveAndBelow(insert.audioTrackIndex, static_cast<int>(audioTrackSpans.size())))
            continue;
        const auto bundle = bundledInstrumentsDirectory().getChildFile(insert.targetPlugin + ".vst3");
        if (!bundle.exists())
        {
            warnings.add(insert.sourcePlugin + ": audio insert conversion requires the bundled " + insert.targetPlugin + ".");
            continue;
        }
        auto& track = imported.tracks[trackSpans.size() + static_cast<size_t>(insert.audioTrackIndex)];
        addRackInstrument(imported, insert.targetPlugin, warnings);
        for (auto& entry : imported.vstRack)
            if (entry.name == insert.targetPlugin)
            { entry.isInstrument = false; entry.isEffect = true; entry.category = "Effect"; }
        track.vstFxChain.add(insert.targetPlugin);
        track.vstFxSlotBypassed.push_back(false);
        insertSettings::write(track.vstFxParameters, track.vstFxChain, track.vstFxChain.size() - 1, insert.settings);
    }
    imported.rightLocatorTick = maxEndTick;
    if (const auto leftSeconds = cycleLocatorSeconds(bytes, chunks, "Cycle Left"))
        imported.leftLocatorTick = secondsToTick(imported, *leftSeconds);
    if (const auto rightSeconds = cycleLocatorSeconds(bytes, chunks, "Cycle Right"))
    {
        const auto cubaseRightTick = secondsToTick(imported, *rightSeconds);
        if (cubaseRightTick > imported.leftLocatorTick)
        {
            imported.rightLocatorTick = cubaseRightTick;
            if (maxEndTick > cubaseRightTick)
                warnings.add("Cubase right locator ends before a placed clip tail; the clip was retained beyond the default export range.");
        }
    }
    std::map<int, juce::String> originalPluginUids;
    for (const auto& preset : findRecoveredCprPresets(file, warnings))
    {
        if (!juce::isPositiveAndBelow(preset.midiTrackIndex, static_cast<int>(trackSpans.size())))
            continue;
        auto& track = imported.tracks[static_cast<size_t>(preset.midiTrackIndex)];
        // A sampled legacy kit uses its original MIDI keys. Undo only the explicit
        // fallback translation made above for the bundled synthetic kit.
        if (track.cubaseSourceNoteMap.isNotEmpty())
        {
            std::map<int, int> inverse;
            for (const auto& pair : juce::StringArray::fromTokens(track.cubaseSourceNoteMap, ",", ""))
            {
                const auto original = pair.upToFirstOccurrenceOf("->", false, false).trim().getIntValue();
                const auto mapped = pair.fromFirstOccurrenceOf("->", false, false).trim().getIntValue();
                inverse[mapped] = original;
            }
            std::set<juce::String> updated;
            for (const auto& section : imported.midiSections)
            {
                if (section.trackIndex != preset.midiTrackIndex || !updated.insert(section.patternId).second)
                    continue;
                if (auto* pattern = findMidiPattern(imported, section.patternId))
                    for (auto& note : pattern->notes)
                        if (const auto found = inverse.find(note.pitch); found != inverse.end())
                            note.pitch = found->second;
            }
            track.cubaseSourceNoteMap.clear();
        }
        const bool originalEngine = preset.legacyStateFile.existsAsFile();
        track.rackVst = originalEngine ? "AI Legacy Instrument" : "AI Sampler";
        track.instrument = preset.label;
        track.recoveredSampleMapPath = originalEngine ? juce::String() : preset.sfz.getFullPathName();
        if (originalEngine)
        {
            track.vstiStatePath = preset.legacyStateFile.getFullPathName();
            originalPluginUids[preset.midiTrackIndex] = preset.serializedUid;
            if (preset.sourceOutputGainsDb.size() > 1)
                for (size_t pair = 0; pair < preset.sourceOutputGainsDb.size() && pair < 16; ++pair)
                    track.vstiParameters.set(juce::Identifier("Return Gain " + juce::String(static_cast<int>(pair) + 1)),
                        100.0 * (juce::jlimit(-60.0, 12.0, preset.sourceOutputGainsDb[pair]) + 60.0) / 72.0);
        }
        if (preset.hasSourceOutputGain)
        {
            track.volume = 1.0;
            track.vstiOutputGainDb = juce::jlimit(-48.0, 24.0, preset.sourceOutputGainDb + 3.01029995664);
            warnings.add(track.name + ": restored Cubase return level "
                         + juce::String(preset.sourceOutputGainDb, 2)
                         + " dB with stereo centre-pan compensation.");
        }
        addRackInstrument(imported, track.rackVst, warnings);
        warnings.add(track.name + ": recovered " + preset.sourcePlugin + " / " + preset.label
                     + (originalEngine ? " using its original installed engine and exact saved state; original MIDI keys retained."
                                       : " from an exact saved-state match in the private sample library; original MIDI keys retained."));
    }
    int automationLaneCount = 0, automationPointCount = 0;
    for (const auto& curve : findCprPluginAutomation(file, warnings))
    {
        bool restored = false;
        for (const auto& routed : originalPluginUids)
        {
            if (routed.second != curve.serializedUid || curve.points.empty()) continue;
            AutomationLane lane;
            lane.target = "vsti_parameter:Legacy Parameter " + juce::String(curve.originalVst2ParameterIndex);
            std::map<int, double> points;
            double atZero = curve.points.front().second;
            for (size_t point = 0; point < curve.points.size(); ++point)
            {
                const auto& value = curve.points[point];
                if (value.first <= 0) atZero = value.second;
                if (point > 0 && curve.points[point-1].first < 0 && value.first > 0)
                {
                    const auto& previous = curve.points[point-1];
                    atZero = previous.second + (value.second - previous.second)
                        * (0.0 - previous.first) / (value.first - previous.first);
                }
                if (value.first >= 0) points[value.first] = value.second;
            }
            points[0] = atZero;
            for (const auto& point : points) lane.points.push_back({point.first, 100.0 * point.second});
            imported.tracks[static_cast<size_t>(routed.first)].automationLanes.push_back(std::move(lane));
            restored = true;
        }
        if (restored) { ++automationLaneCount; automationPointCount += static_cast<int>(curve.points.size()); }
        else warnings.add("Cubase plug-in automation for " + curve.serializedUid
                          + " requires its recovered original instrument engine.");
    }
    // One original rack slot must receive its MIDI parts together: Battery's
    // choke groups and the shared synth effects act across the routed parts.
    std::map<juce::String, int> firstTrackForSlot;
    std::vector<int> canonical(imported.tracks.size());
    for (size_t i = 0; i < canonical.size(); ++i) canonical[i] = static_cast<int>(i);
    for (const auto& routed : originalPluginUids)
    {
        const auto inserted = firstTrackForSlot.emplace(routed.second, routed.first);
        if (inserted.second) continue;
        const auto first = inserted.first->second;
        canonical[static_cast<size_t>(routed.first)] = first;
        imported.tracks[static_cast<size_t>(first)].name += " / " + imported.tracks[static_cast<size_t>(routed.first)].name;
    }
    for (auto& section : imported.midiSections)
    {
        const auto oldTrack = section.trackIndex;
        const auto first = canonical[static_cast<size_t>(oldTrack)];
        if (originalPluginUids.count(oldTrack) != 0)
        {
            const auto prefix = imported.tracks[static_cast<size_t>(oldTrack)].name.upToFirstOccurrenceOf(" / ", false, false);
            section.name = prefix + ": " + section.name;
            if (auto* pattern = findMidiPattern(imported, section.patternId)) pattern->name = section.name;
        }
        section.trackIndex = first;
    }
    std::vector<int> oldToNew(canonical.size(), -1);
    std::vector<TrackState> merged;
    for (size_t i = 0; i < canonical.size(); ++i)
        if (canonical[i] == static_cast<int>(i))
        { oldToNew[i] = static_cast<int>(merged.size()); merged.push_back(std::move(imported.tracks[i])); }
    for (size_t i = 0; i < canonical.size(); ++i) oldToNew[i] = oldToNew[static_cast<size_t>(canonical[i])];
    for (auto& section : imported.midiSections) section.trackIndex = oldToNew[static_cast<size_t>(section.trackIndex)];
    for (auto& clip : imported.sampleClips) clip.trackIndex = oldToNew[static_cast<size_t>(clip.trackIndex)];
    const auto mergedCount = static_cast<int>(imported.tracks.size() - merged.size());
    imported.tracks = std::move(merged);
    if (automationLaneCount > 0)
        warnings.add("Restored " + juce::String(automationLaneCount) + " original plug-in automation lanes ("
                     + juce::String(automationPointCount) + " source points), including filter and volume moves.");
    if (mergedCount > 0)
        warnings.add("Combined " + juce::String(mergedCount) + " separately routed MIDI tracks into their original shared rack slots; editable parts and mute states retained.");
    for (const auto& effect : findRecoveredCprMasterEffects(file, warnings))
    {
        const auto bundle = bundledInstrumentsDirectory().getChildFile("AI Legacy FX.vst3");
        if (!bundle.exists())
        {
            warnings.add(effect.sourcePlugin + ": recovered master state requires the AI Legacy FX bundle.");
            continue;
        }
        addRackInstrument(imported, "AI Legacy FX", warnings);
        for (auto& entry : imported.vstRack)
            if (entry.name == "AI Legacy FX")
            { entry.isInstrument = false; entry.isEffect = true; entry.category = "Effect"; }
        imported.masterFxChain.add("AI Legacy FX");
        imported.masterFxSlotBypassed.push_back(false);
        auto settings = juce::var(new juce::DynamicObject());
        settings.getDynamicObject()->setProperty("__state_path", effect.stateFile.getFullPathName());
        insertSettings::write(imported.masterFxParameters, imported.masterFxChain,
                              imported.masterFxChain.size() - 1, settings);
        imported.masterVolume = 1.0;
        imported.outputCeilingDb = 0.0;
        warnings.add("Restored original master insert " + effect.sourcePlugin + " / " + effect.label
                     + " through its exact-state private bridge preset.");
    }
    imported.recalculateTimeFields();
    if (imported.getTotalNoteCount() != visibleNotes)
        return juce::Result::fail("The Mutagen clip model changed the imported MIDI note count.");

    warnings.add("Cubase MIDI (" + cubaseVersion + "): "
                 + juce::String(static_cast<int>(trackSpans.size())) + " track containers, "
                 + juce::String(static_cast<int>(eventSpans.size())) + " parts, " + juce::String(rawNotes)
                 + " source notes; " + juce::String(visibleNotes) + " visible note attacks imported at 480 PPQ.");
    warnings.add("Cubase mute state preserved: " + juce::String(mutedMidiParts)
                 + " muted MIDI parts (" + juce::String(mutedNotes) + " note attacks) and "
                 + juce::String(mutedAudioClips) + " muted audio clips retained without playback.");
    if (hiddenNotes > 0 || trimmedTails > 0)
        warnings.add(juce::String(hiddenNotes) + " notes outside their Cubase part windows and "
                     + juce::String(trimmedTails) + " crossing note tails were clipped to preserve audible part boundaries.");
    if (negativeSourceOffsets > 0)
        warnings.add(juce::String(negativeSourceOffsets)
                     + " Cubase MIDI part source offsets were negative; their note windows were preserved.");
    if (!audioTrackSpans.empty())
        warnings.add("Cubase audio: " + juce::String(static_cast<int>(audioTrackSpans.size()))
                     + " tracks, " + juce::String(static_cast<int>(pendingAudio.size())) + " clips, "
                     + juce::String(static_cast<int>(audioSources.size())) + " distinct media sources; "
                     + juce::String(unresolvedAudio) + " clip placements unresolved.");
    if (imported.masterFxChain.isEmpty())
        warnings.add("Conservative playback level: master gain 0.32 and output ceiling -1 dBFS. "
                     "Unrecovered Cubase faders and effects need review after auditioning.");
    else
        warnings.add("Recovered master insert uses unity master gain and its original output limiting. "
                     "Unrecovered track effects still need review after auditioning.");
    const auto originalPlugins = legacyPluginNames(bytes);
    if (!originalPlugins.isEmpty())
        warnings.add("Original Cubase plug-in references: " + originalPlugins.joinIntoString(", ")
                     + ". Exact-state private presets were reused where available; remaining bundled sound matches are approximations.");
    project = std::move(imported);
    return juce::Result::ok();
}
} // namespace aims
