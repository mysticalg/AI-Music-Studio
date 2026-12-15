#pragma once

#include <juce_core/juce_core.h>

namespace aims
{
// Check a release from the same executable and paths as an interactive session.
// Returns a process result and never starts a hardware audio device.
int verifyBundledContent();

// A Mac installer carries all content inside Mutagen.app. Also recognise
// the older portable archives which keep both folders beside the app.
inline juce::File bundledInstrumentsDirectory()
{
    const auto app = juce::File::getSpecialLocation(juce::File::currentApplicationFile);
   #if JUCE_MAC
    const auto plugins = app.getChildFile("Contents/PlugIns");
    if (plugins.getChildFile("Virus Synth.vst3").isDirectory())
        return plugins;
   #endif
    return app.getSiblingFile("vsti");
}

inline juce::File bundledDemosDirectory()
{
    const auto app = juce::File::getSpecialLocation(juce::File::currentApplicationFile);
   #if JUCE_MAC
    const auto demos = app.getChildFile("Contents/Resources/Demos");
    if (demos.isDirectory())
        return demos;
   #endif
    return app.getSiblingFile("Demos");
}
} // namespace aims
