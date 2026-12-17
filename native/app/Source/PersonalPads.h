#pragma once
#include "InstrumentMatch.h"
#include <juce_core/juce_core.h>

// A catalogue is a private, machine-local extension to the measured kit
// bank. Personal samples are never included in the project or the app.
namespace aims::rebuild::personal
{
inline constexpr const char* controls[]={
    "Bassdrum C","Bassdrum C#","Snare D","Snare D#","Clap E","Clap F","Closed HH","Open HH",
    "Ride","Crash","Rev Crash","Perc","FX","Fills","Breaks","303 Acid","Long Bass","Offbeat",
    "Loops","Multis","Sounds","Special","Vinyl FX"
};
struct Entry
{
    int key=0,slot=0;
    juce::String digest;
};
struct Catalogue
{
    juce::File root;
    std::vector<Entry> entries;
    Catalogue();
    juce::File audio(const Entry& e) const;
};
struct Result
{
    int slots=0,sounds=0,skipped=0;
};
// Explicit CLI command. Replaces only Mutagen's derived measurement file.
Result index(const performance::Report& progress={});
// A proposed editable performance. Return an empty line when the
// catalogue has no independently confirmed sound in this recording.
performance::Line identify(const performance::Signal&,const performance::Line&,
                           const performance::Report& progress={});
struct Match
{
    int slot=0;
    float fit=0,pitch=0;
};
using Recommendation=std::array<std::array<Match,3>,23>;
Recommendation candidates(const performance::Line&,int program,const performance::Analysis&,
                          const performance::Report& progress={});
}
