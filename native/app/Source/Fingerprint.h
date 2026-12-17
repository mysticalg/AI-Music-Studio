#pragma once
#if __has_include("MixProfiles.h")
#include "MixProfiles.h"
#else
#include "../../fx/MixProfiles.h"
#endif
namespace aims::rebuild::fingerprint
{
using namespace mutagenFX;
enum
{
    automatic = -2,
    off = -1
};
template <class T> inline juce::StringArray names(const T &bank)
{
    juce::StringArray list{"Auto", "Off"};
    for (const auto &item : bank)
        list.add(item.label);
    return list;
}
template <class T> inline int parse(const T &bank, juce::String key)
{
    if (key.isEmpty() || key.equalsIgnoreCase("auto"))
        return automatic;
    if (key.equalsIgnoreCase("off"))
        return off;
    int id = 0;
    for (const auto &item : bank)
    {
        if (key.equalsIgnoreCase(item.key) || key.equalsIgnoreCase(item.label))
            return id;
        ++id;
    }
    throw std::runtime_error(
        ("Unknown FX fingerprint '" + key + "'. Choose " + names(bank).joinIntoString(", ")).toStdString());
}
struct Fingerprint
{
    double width = 0, movement = 0, decay = 0, colour = 0, left = 0, right = 0, positive = 0, negative = 0;
    double crest = 0, range = 0, attack = 0;
    double gapMs = 0, noteMs = 0, dropDb = 0;
    double spaceScore = 0, motionScore = 0;
    int chorusProfile = off, flangeProfile = off, phaseProfile = off, spaceProfile = off;
    int echo = off;
    bool measured = false;
};
} // namespace aims::rebuild::fingerprint
