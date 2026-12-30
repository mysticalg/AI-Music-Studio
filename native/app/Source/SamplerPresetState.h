#pragma once
#include <juce_audio_processors/juce_audio_processors.h>

namespace aims
{
inline std::unique_ptr<juce::XmlElement> samplerComponentXml (const juce::MemoryBlock& state)
{
    auto outer = juce::AudioProcessor::getXmlFromBinary (state.getData(), (int) state.getSize());
    if (! outer || ! outer->hasTagName ("VST3PluginState")) return {};
    const auto* component = outer->getChildByName ("IComponent");
    juce::MemoryBlock inner;
    if (! component || ! inner.fromBase64Encoding (component->getAllSubText())) return {};
    return juce::AudioProcessor::getXmlFromBinary (inner.getData(), (int) inner.getSize());
}

// This operates on the bundled JUCE AI Sampler's documented state, rather than
// inventing parameters or changing process-wide sample library settings.
inline juce::Result applySamplerMapState (juce::AudioPluginInstance& instance, const juce::File& map)
{
    if (! map.existsAsFile() || map.getFileExtension().toLowerCase() != ".sfz")
        return juce::Result::fail ("Select an existing local .sfz sample map");
    juce::MemoryBlock state;
    instance.getStateInformation (state);
    auto outer = juce::AudioProcessor::getXmlFromBinary (state.getData(), (int) state.getSize());
    auto inner = samplerComponentXml (state);
    if (! outer || ! inner)
        return juce::Result::fail ("AI Sampler returned an unsupported state format");
    inner->setAttribute ("CUSTOM_SFZ_PATH", map.getFullPathName());
    juce::MemoryBlock changed;
    juce::AudioProcessor::copyXmlToBinary (*inner, changed);
    auto* component = outer->getChildByName ("IComponent");
    component->deleteAllTextElements();
    component->addTextElement (changed.toBase64Encoding());
    juce::AudioProcessor::copyXmlToBinary (*outer, changed);
    instance.setStateInformation (changed.getData(), (int) changed.getSize());
    instance.getStateInformation (state);
    auto loaded = samplerComponentXml (state);
    if (! loaded || loaded->getStringAttribute ("CUSTOM_SFZ_PATH") != map.getFullPathName())
        return juce::Result::fail ("This AI Sampler build does not support private SFZ maps");
    if (loaded->getIntAttribute ("CUSTOM_SFZ_REGIONS") <= 0 || loaded->getStringAttribute ("CUSTOM_SFZ_ERROR").isNotEmpty())
        return juce::Result::fail ("SFZ load failed: " + loaded->getStringAttribute ("CUSTOM_SFZ_ERROR"));
    return juce::Result::ok();
}
}
