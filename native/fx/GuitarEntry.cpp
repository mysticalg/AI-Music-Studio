#include <juce_audio_processors/juce_audio_processors.h>
juce::AudioProcessor* createSessionInstrument(int, const char*);
juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter()
{
    return createSessionInstrument(1, "AI Clean Guitar");
}
