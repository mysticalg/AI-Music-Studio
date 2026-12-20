#pragma once
#include "InstrumentMatch.h"

namespace aims::rebuild::performance
{
// Resolve the editor's portable profiles against the measured instrument
// bank by name. An optional or unavailable patch is never silently remapped.
inline const std::vector<Fingerprint>& references()
{
    static const auto entries=[]{
        std::vector<Fingerprint> result;
        for (const auto& profile : mutagen::tone::references())
        {
            for(int p=0;p<programCount();++p)
                if (std::string(instrumentName(programFamily(p)))==profile.instrument
                    && std::string(programName(p))==profile.preset)
                {
                    Fingerprint f;
                    static_cast<mutagen::tone::Profile&>(f)=profile;
                    f.program=p;
                    f.examples=profile.recordings;
                    f.custom=true;
                    result.push_back(std::move(f));
                    break;
                }
        }
        return result;
    }();
    return entries;
}
} // namespace aims::rebuild::performance
