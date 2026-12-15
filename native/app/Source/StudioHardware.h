#pragma once
#if __has_include("../../../plugins/AdvancedVSTi/Source/ConsoleHardware.h")
 #define MUTAGEN_HARDWARE_ART 1
 #include "../../../plugins/AdvancedVSTi/Source/ConsoleHardware.h"
#else
namespace mutagenConsole
{
    using Feel = juce::LookAndFeel_V4;
    inline void press(juce::Graphics& g,juce::Rectangle<int> b,juce::Colour c,bool active,bool,bool)
    {
        g.setColour(active ? c : juce::Colour(0xff252a30));
        g.fillRoundedRectangle(b.toFloat(),5.f);
    }
    inline void panel(juce::Graphics&,juce::Rectangle<int>,float) {}
}
#endif
