#pragma once
#include "Common.h"
#include "../SamplerPresetState.h"

namespace cli
{
inline bool validSnapshot(const String& data)
{
    MemoryOutputStream stream;
    if (data.length() > 4 * ((32 * 1024 * 1024 + 2) / 3) || !Base64::convertFromBase64(stream, data) ||
        stream.getDataSize() > 32 * 1024 * 1024 || stream.getDataSize() <= 8)
        return false;
    auto xml = AudioProcessor::getXmlFromBinary(stream.getData(), (int)stream.getDataSize());
    return xml && xml->hasTagName("VST3PluginState") &&
           (xml->getChildByName("IComponent") || xml->getChildByName("IEditController"));
}

inline String paramName(AudioProcessorParameter& param, int i)
{
    auto name = param.getName(256).trim();
    return name.isEmpty() ? "Param " + String(i + 1) : name;
}

struct Plugin
{
    PluginDescription description;
    StringArray controls;
};

// Never ask a VST loader to open a path supplied by a project or operation.
class Library
{
    AudioPluginFormatManager formats;
    std::map<String, Plugin> cache;

  public:
    StringArray names, warnings, missing;
    Library()
    {
        formats.addFormat(std::make_unique<VST3PluginFormat>());
        for (auto id : StringArray::fromTokens(MUTAGEN_CLI_ROSTER, "|", ""))
        {
            auto bundle = bundledInstrumentsDirectory().getChildFile(id + ".vst3");
            (bundle.exists() ? names : missing).add(id);
        }
        names.sortNatural();
    }

    File file(String id) const
    {
        require(names.contains(id), "Unknown bundled plugin '" + id + "'. Run plugins to list exact IDs.", 5);
        return bundledInstrumentsDirectory().getChildFile(id + ".vst3");
    }

    Plugin& info(String id)
    {
        auto& result = cache[id];
        if (result.description.name.isEmpty())
        {
            OwnedArray<PluginDescription> descriptions;
            formats.getFormat(0)->findAllTypesForFile(descriptions, file(id).getFullPathName());
            require(!descriptions.isEmpty(), "Cannot describe " + id + ". Check the vsti bundle and architecture.", 5);
            result.description = *descriptions[0];
        }
        return result;
    }

    std::unique_ptr<AudioPluginInstance> open(String id)
    {
        auto& plugin = info(id);
        String error;
        auto instance = formats.createPluginInstance(plugin.description, 48000, 128, error);
        require(instance != nullptr, "Cannot load " + id + ": " + error, 5);
        instance->disableNonMainBuses();
        instance->setNonRealtime(true);
        instance->setRateAndBufferSizeDetails(48000, 128);
        instance->prepareToPlay(48000, 128);
        if (plugin.controls.isEmpty())
            for (auto* p : instance->getParameters())
                plugin.controls.add(paramName(*p, plugin.controls.size()));
        return instance;
    }

    void control(String id, String name)
    {
        auto& plugin = info(id);
        if (plugin.controls.isEmpty())
            open(id)->releaseResources();
        require(plugin.controls.contains(name),
                "Unknown parameter '" + name + "' for " + id + ". Run params \"" + id + "\".");
    }

    void parameters(String id, const NamedValueSet& values, String existingTrack = {})
    {
        for (auto& item : values)
        {
            auto name = item.name.toString();
            if (name == "__state_path")
            {
                const auto snapshot = File(item.value.toString());
                MemoryBlock bytes;
                require(snapshot.existsAsFile() && snapshot.getSize() <= 32 * 1024 * 1024
                        && snapshot.loadFileAsData(bytes)
                        && validSnapshot(Base64::toBase64(bytes.getData(), bytes.getSize())),
                        "Missing or invalid VST3 effect state: " + snapshot.getFullPathName(), 5);
                continue;
            }
            if (existingTrack.isEmpty())
                control(id, name);
            else
            {
                auto& plugin = info(id);
                if (plugin.controls.isEmpty())
                    open(id)->releaseResources();
                if (!plugin.controls.contains(name, true))
                    warnings.addIfNotAlreadyThere(existingTrack + ": unrecognised " + id + " setting '" + name +
                                                  "' retained");
            }
            number(item.value, name, 0, 100);
        }
    }

    std::unique_ptr<AudioPluginInstance> withProgram(String id, const var& selector)
    {
        auto instance = open(id);
        int n = instance->getNumPrograms();
        require(n > 0, id + " has no factory programs");
        int index = -1;
        if (selector.isString())
        {
            for (int i = 0; i < n; ++i)
                if (instance->getProgramName(i) == selector.toString())
                {
                    require(index < 0, "Ambiguous preset. Use its numeric index.");
                    index = i;
                }
            require(index >= 0, "Preset not found. Run presets \"" + id + "\".");
        }
        else
            index = integer(selector, "preset", 0, n - 1);
        instance->setCurrentProgram(index);
        // VST3 program changes can be delivered in the next process call.
        AudioBuffer<float> block(2, 128);
        block.clear();
        MidiBuffer midi;
        instance->processBlock(block, midi);
        require(instance->getCurrentProgram() == index, "Plugin did not select program " + String(index), 5);
        return instance;
    }

    var effectPreset(String id, const var& selector)
    {
        auto instance = withProgram(id, selector);
        auto settings = obj();
        int i = 0;
        for (auto* param : instance->getParameters())
        {
            const auto key = paramName(*param, i++);
            if (param == instance->getBypassParameter() || key.startsWith("MIDI CC ")
                || key == "Program" || key == "Factory Presets" || key == "Bypass")
                continue;
            put(settings, Identifier(key), 100. * param->getValue());
        }
        instance->releaseResources();
        return settings;
    }

    String preset(String id, const var& selector)
    {
        auto instance = withProgram(id, selector);
        MemoryBlock state;
        instance->getStateInformation(state);
        instance->releaseResources();
        auto encoded = Base64::toBase64(state.getData(), state.getSize());
        require(validSnapshot(encoded), "Invalid VST3 snapshot for " + id, 5);
        return encoded;
    }

    String sampleMap(const File& map)
    {
        auto instance = open("AI Sampler");
        const auto loaded = aims::applySamplerMapState (*instance, map);
        require(loaded.wasOk(), loaded.getErrorMessage(), 5);
        MemoryBlock state;
        instance->getStateInformation(state);
        instance->releaseResources();
        auto encoded = Base64::toBase64(state.getData(), state.getSize());
        require(validSnapshot(encoded), "Invalid sampler VST3 snapshot", 5);
        return encoded;
    }

    var discover(Args& args)
    {
        auto start = args.index("--offset", 0), limit = args.index("--limit", 100);
        auto filter = args.option("--search");
        auto match = [&](String name) { return filter.isEmpty() || name.containsIgnoreCase(filter); };
        Array<var> rows;
        if (args.command == "plugins")
        {
            for (auto id : names)
                if (match(id))
                    rows.add(obj({{"id", id}, {"kind", info(id).description.isInstrument ? "instrument" : "effect"}}));
            auto result = page(start, limit, rows);
            args.finish();
            return result;
        }
        auto id = args.finish(true);
        auto plugin = open(id);
        if (args.command == "params")
        {
            int i = 0;
            for (auto* param : plugin->getParameters())
            {
                auto name = paramName(*param, i++);
                if (match(name) && !name.startsWith("MIDI CC "))
                    rows.add(obj({{"name", name},
                                  {"default", 100. * param->getDefaultValue()},
                                  {"text", param->getText(param->getDefaultValue(), 64)},
                                  {"unit", param->getLabel()},
                                  {"steps", param->isDiscrete() ? param->getNumSteps() : 0}}));
            }
        }
        else
            for (int i = 0; i < plugin->getNumPrograms(); ++i)
            {
                auto name = plugin->getProgramName(i);
                if (match(name))
                    rows.add(obj({{"index", i}, {"name", name}}));
            }
        plugin->releaseResources();
        auto result = page(start, limit, rows);
        put(result, "plugin", id);
        return result;
    }
};
} // namespace cli
