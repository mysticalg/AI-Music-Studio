#pragma once

#include "ImportTiming.h"
#include "InstrumentMatch.h"

namespace aims::rebuild::stems
{
enum class Mode { automatic, direct, native, demucs4, demucs6 };
Mode parse(const juce::String&);
using Update = std::function<void(double,const juce::String&)>;

struct Stem
{
    juce::String name;
    juce::File path;
    int hint = -1;
    bool spatial = false;
    size_t position = 0;
};

// Own only scratch files. A pre-separated folder always remains read-only.
class Session
{
public:
    Session() = default;
    ~Session();
    void prepare(const juce::File& input, ImportTiming timing, double seconds,
                 Mode mode, const juce::File& preSeparated,
                 const performance::Arrangement& guide, const performance::SourceMap*,const Update&,
                 const std::vector<float>& positions={},const performance::Signal* original=nullptr,
                 bool stereoAccompaniment=false);
    juce::String method, detail;
    std::vector<Stem> files;
private:
    void collect(const juce::File&, double seconds);
    bool separatePair(const juce::File&,ImportTiming,const performance::Arrangement&,
                      const performance::Signal&,const std::vector<float>&,const Update&);
    bool demucs(const juce::File&, ImportTiming,double seconds,Mode,const Update&);
    void native(const juce::File&,ImportTiming,const performance::Arrangement&,
                const performance::SourceMap*,const Update&,const std::vector<float>&,bool);
    juce::File scratch;
    JUCE_DECLARE_NON_COPYABLE(Session)
};
} // namespace aims::rebuild::stems
