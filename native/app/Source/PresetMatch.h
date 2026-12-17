#pragma once
#include "InstrumentMatch.h"

namespace aims::rebuild::performance::presets
{
// Editable control values only. No note, reference song or audio file is
// needed to play a matched patch. Never restore a plugin state from a probe.
struct Recipe
{
    int program=-1;
    std::string name;
    std::map<std::string,float> settings;
    std::vector<Insert> effects;
};
struct ResponseMatch
{
    int program=-1, hits=0, trials=0;
    float support=0, score=0;
    const Recipe* recipe=nullptr;
};
struct Attack
{
    int key=0, sample=0, velocity=0;
    float support=0, agreement=0;
    int gate=0;
    float phase=0;
};
struct Patch
{
    int id=-1;
    ResponseMatch match;
    std::vector<Attack> notes;
    float evidence=0;
};
struct Survey
{
    std::vector<Patch> patches;
    // Note-length alternatives for a recurring phrase have a different
    // distribution of false positives from the factory discovery pass.
    std::vector<Patch> phrases;
    int windows=0;
};
// Look for independently played attacks even when a separator has
// suppressed the fundamental, or two players coincide on one key.
Survey listen(const Signal&,const Report& report={});
// Re-measure a short list of keys through a fresh instance of the
// instrument. The audio stays in the caller's scratch buffer.
std::vector<Attack> follow(const Signal& original, const Patch& patch,
                           const std::vector<Played>& probes, const std::vector<float>& rendered,
                           const Report& report={});
ResponseMatch recognise(const Signal&,const Line&,const Selection&,const Report& report={});
ResponseMatch processed(const Line&,const Selection&);
} // namespace aims::rebuild::performance::presets
