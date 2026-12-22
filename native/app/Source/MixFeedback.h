#pragma once
#include "PerformanceAnalysis.h"
#include <juce_core/juce_core.h>

namespace aims::rebuild
{
namespace performance {struct Arrangement;}
using MixReport = std::function<void(double, const juce::String&)>;
// Audition the actual project, including clip placement, automation,
// insert order, stereo processing and the master output stage.
juce::var matchMix(juce::Array<juce::var>& operations,const performance::Analysis& target,
                   const performance::Arrangement& parts,const performance::Signal* reference,
                   double bpm,bool width,const MixReport& report);
}
