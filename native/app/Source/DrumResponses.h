#pragma once
#include "InstrumentMatch.h"

namespace aims::rebuild::performance::strokes
{
using Listen=std::function<std::vector<float>(const Line&)>;
// Search for independently tuned kit pieces using the unmasked signal.
// The caller validates the proposed performance against the drum stem.
Arrangement identify(const Signal&,const Selection&,const Line&,const Listen&,const Report&);
}
