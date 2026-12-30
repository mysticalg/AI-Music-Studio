#include "CprPresetCapture.h"
#include "BundledContent.h"
#include "SamplerPresetState.h"

#include <juce_audio_processors/juce_audio_processors.h>

#include <map>

namespace aims
{
namespace
{
struct PreparedPlugin
{
    std::unique_ptr<juce::AudioPluginInstance> instance;
    juce::String error;

    ~PreparedPlugin()
    {
        if (instance != nullptr)
            instance->releaseResources();
    }
};

juce::String trackLabel(const TrackState& track, size_t index)
{
    return "Track " + juce::String(static_cast<int>(index) + 1) + " (" + track.name + ")";
}

bool isValidVst3State(const juce::MemoryBlock& state)
{
    if (state.getSize() <= 8 || state.getSize() > 32 * 1024 * 1024)
        return false;
    const auto xml = juce::AudioProcessor::getXmlFromBinary(state.getData(),
                                                              static_cast<int>(state.getSize()));
    return xml != nullptr && xml->hasTagName("VST3PluginState")
        && (xml->getChildByName("IComponent") != nullptr
            || xml->getChildByName("IEditController") != nullptr);
}

int programNameScore(const juce::String& requested, const juce::String& program)
{
    const auto candidate = program.toLowerCase();
    const auto words = juce::StringArray::fromTokens(requested.toLowerCase(),
                                                     " _-./()[],:;", "");
    int score = 0;
    for (auto word : words)
    {
        if (word == "vo" || word == "pl" || word == "bk" || word == "patch"
            || word == "preset" || word == "synth1" || word == "sound"
            || word == "kit" || word.length() < 3)
            continue;
        if (word.containsOnly("0123456789") && word != "808" && word != "909")
            continue;
        if (word.endsWithChar('s') && word != "bass" && word != "brass"
            && word != "glass")
            word = word.dropLastCharacters(1);
        if (candidate.contains(word))
        {
            score += word.length() >= 5 ? 4 : 3;
            continue;
        }
        if (word == "bell" && (candidate.contains("glock") || candidate.contains("celesta")
                               || candidate.contains("chime")))
            score += 3;
        else if (word == "classical" && (candidate.contains("concert")
                                         || candidate.contains("chamber")))
            score += 2;
        else if (word == "choir" && (candidate.contains("vocal") || candidate.contains("voice")
                                      || candidate.contains("chamber oo")
                                      || candidate.contains("solo ah")))
            score += 2;
        else if (word == "piano" && candidate.contains("keys"))
            score += 2;
        else if (word == "electro" && candidate.contains("digital"))
            score += 2;
    }
    return score;
}
}

juce::Result applyImportedCubasePresets(ProjectState& project, juce::StringArray& audit)
{
    juce::AudioPluginFormatManager formats;
    formats.addFormat(std::make_unique<juce::VST3PluginFormat>());
    std::map<juce::String, PreparedPlugin> opened;

    for (size_t index = 0; index < project.tracks.size(); ++index)
    {
        auto& track = project.tracks[index];
        if (!track.trackType.equalsIgnoreCase("instrument")
            || !track.instrumentMode.equalsIgnoreCase("VSTI Rack"))
            continue;

        const auto id = track.rackVst.trim();
        if (id.isEmpty())
            return juce::Result::fail(trackLabel(track, index) + ": no bundled VST3 assigned.");

        if (id == "AI Legacy Instrument" && track.vstiStatePath.isNotEmpty())
        {
            juce::MemoryBlock state;
            const auto file = juce::File(track.vstiStatePath);
            if (!file.existsAsFile() || file.getSize() > 32 * 1024 * 1024
                || !file.loadFileAsData(state) || !isValidVst3State(state))
                return juce::Result::fail(trackLabel(track, index) + ": invalid recovered original-instrument state.");
            track.vstiStateBase64 = juce::Base64::toBase64(state.getData(), state.getSize());
            track.vstiStatePath.clear();
            audit.add(trackLabel(track, index) + ": embedded original instrument bridge state with saved automation; local original DLL is required.");
            continue;
        }

        auto& plugin = opened[id];
        if (plugin.instance == nullptr && plugin.error.isEmpty())
        {
            const auto bundle = bundledInstrumentsDirectory().getChildFile(id + ".vst3");
            if (!bundle.exists())
                plugin.error = "bundled VST3 not found: " + bundle.getFullPathName();
            else
            {
                juce::OwnedArray<juce::PluginDescription> descriptions;
                formats.getFormat(0)->findAllTypesForFile(descriptions, bundle.getFullPathName());
                const juce::PluginDescription* selected = nullptr;
                for (const auto* description : descriptions)
                    if (description != nullptr && description->isInstrument)
                    {
                        selected = description;
                        break;
                    }
                if (selected == nullptr)
                    plugin.error = "bundled VST3 has no instrument component: " + id;
                else
                {
                    juce::String loadError;
                    plugin.instance = formats.createPluginInstance(*selected, 48000.0, 128, loadError);
                    if (plugin.instance == nullptr)
                        plugin.error = "cannot load " + id + ": " + loadError;
                    else
                    {
                        plugin.instance->disableNonMainBuses();
                        plugin.instance->setNonRealtime(true);
                        plugin.instance->setRateAndBufferSizeDetails(48000.0, 128);
                        plugin.instance->prepareToPlay(48000.0, 128);
                    }
                }
            }
        }
        if (plugin.instance == nullptr)
            return juce::Result::fail(trackLabel(track, index) + ": " + plugin.error);

        auto& instance = *plugin.instance;
        if (track.recoveredSampleMapPath.isNotEmpty())
        {
            if (id != "AI Sampler")
                return juce::Result::fail(trackLabel(track, index) + ": recovered sample map requires AI Sampler.");
            const auto loaded = applySamplerMapState(instance, juce::File(track.recoveredSampleMapPath));
            if (loaded.failed())
                return juce::Result::fail(trackLabel(track, index) + ": " + loaded.getErrorMessage());
            juce::MemoryBlock state;
            instance.getStateInformation(state);
            if (!isValidVst3State(state))
                return juce::Result::fail(trackLabel(track, index) + ": recovered sample state was invalid.");
            track.vstiStatePath.clear();
            track.vstiParameters.clear();
            track.vstiStateBase64 = juce::Base64::toBase64(state.getData(), state.getSize());
            audit.add(trackLabel(track, index) + ": loaded recovered original-patch samples from "
                      + track.recoveredSampleMapPath + " (per-instance stereo SFZ, embedded sampler state).");
            continue;
        }
        const auto programCount = instance.getNumPrograms();
        if (programCount <= 0)
        {
            audit.add(trackLabel(track, index) + ": " + id
                      + " has no factory program list; retained its default sound.");
            continue;
        }

        const auto requested = track.instrument.trim();
        int programIndex = -1;
        for (int candidate = 0; candidate < programCount; ++candidate)
            if (requested.isNotEmpty()
                && instance.getProgramName(candidate).equalsIgnoreCase(requested))
            {
                programIndex = candidate;
                break;
            }
        const bool exact = programIndex >= 0;
        if (!exact)
        {
            programIndex = 0;
            int bestScore = 0;
            for (int candidate = 0; candidate < programCount; ++candidate)
            {
                const auto score = programNameScore(requested, instance.getProgramName(candidate));
                if (score > bestScore)
                {
                    bestScore = score;
                    programIndex = candidate;
                }
            }
        }
        const auto heuristic = !exact && programNameScore(requested,
                                                instance.getProgramName(programIndex)) > 0;

        instance.setCurrentProgram(programIndex);
        // Some VST3s apply program changes on the next process callback.
        juce::AudioBuffer<float> block(2, 128);
        block.clear();
        juce::MidiBuffer midi;
        instance.processBlock(block, midi);
        if (instance.getCurrentProgram() != programIndex)
        {
            audit.add(trackLabel(track, index) + ": " + id
                      + " did not confirm program " + juce::String(programIndex)
                      + "; retained its default sound.");
            continue;
        }

        juce::MemoryBlock state;
        instance.getStateInformation(state);
        if (!isValidVst3State(state))
        {
            audit.add(trackLabel(track, index) + ": " + id
                      + " returned no usable VST3 state; retained its default sound.");
            continue;
        }
        track.vstiStatePath.clear();
        track.vstiParameters.clear();
        track.vstiStateBase64 = juce::Base64::toBase64(state.getData(), state.getSize());
        const auto selectedName = instance.getProgramName(programIndex);
        track.instrument = selectedName;
        if (exact)
            audit.add(trackLabel(track, index) + ": selected " + id + " / "
                      + selectedName + " (factory preset, embedded VST3 state).");
        else if (heuristic)
            audit.add(trackLabel(track, index) + ": requested Cubase patch '" + requested
                      + "'; selected " + id + " / " + selectedName
                      + " by name similarity (embedded VST3 state; review by ear).");
        else
            audit.add(trackLabel(track, index) + ": requested preset '" + requested
                      + "' was unavailable; selected " + id + " / " + selectedName
                      + " (factory fallback, embedded VST3 state).");
    }
    return juce::Result::ok();
}
} // namespace aims
