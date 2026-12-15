#include <juce_audio_processors/juce_audio_processors.h>

juce::AudioProcessor* createStudioEffect(int flavor, const char* name);

juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter()
{
    return createStudioEffect(STUDIO_EFFECT_ID, JucePlugin_Name);
}
