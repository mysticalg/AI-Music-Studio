#pragma once
#include <juce_core/juce_core.h>
#include <vector>
#include <utility>

struct CprRecoveredPreset
{
    int midiTrackIndex = -1;
    juce::File sfz;
    juce::String label, sourcePlugin, chunkSha256;
    double sourceOutputGainDb = 0.0;
    bool hasSourceOutputGain = false;
    juce::String serializedUid;
    juce::File legacyStateFile;
    std::vector<double> sourceOutputGainsDb;
};

// Exact CPR state matches from the user's private, locally captured sample maps.
// Multi-output captures may create a separate derived SFZ with the source return gains.
std::vector<CprRecoveredPreset> findRecoveredCprPresets(const juce::File& cpr,
                                                       juce::StringArray& warnings);

struct CprRecoveredMasterEffect
{
    juce::String label, sourcePlugin;
    juce::File stateFile;
};

// Preserve the saved insert order of exact-state matches on the default output bus.
std::vector<CprRecoveredMasterEffect> findRecoveredCprMasterEffects(const juce::File& cpr,
                                                                   juce::StringArray& warnings);

struct CprPluginAutomation
{
    juce::String serializedUid;
    int originalVst2ParameterIndex = -1;
    std::vector<std::pair<int,double>> points; // Absolute Mutagen/Cubase 480-PPQ ticks, normalized 0..1.
    uint32_t curveFlags = 0;
};

std::vector<CprPluginAutomation> findCprPluginAutomation(const juce::File& cpr,
                                                        juce::StringArray& warnings);

struct CprAudioChannelInsert
{
    int audioTrackIndex = -1;
    int sourceSlot = -1;
    juce::String sourcePlugin, targetPlugin;
    juce::var settings; // Named, normalized 0..100 insert startup values.
};

std::vector<CprAudioChannelInsert> findCprAudioChannelInserts(const juce::File& cpr,
                                                            juce::StringArray& warnings);
