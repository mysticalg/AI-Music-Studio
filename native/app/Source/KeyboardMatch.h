#pragma once

#include "PerformanceAnalysis.h"
#include <algorithm>
#include <cmath>
#include <numeric>

namespace aims::rebuild::performance::keyboardFit
{
using Shape=std::array<float,108>;
inline float length(const Shape& x)
{
    return std::sqrt(std::inner_product(x.begin(),x.end(),x.begin(),0.f));
}
inline Shape spectrum(const Analysis::Spectrum& frame)
{
    // Broad low-frequency peaks span more keys than high ones. Compensate
    // for their density before comparing a candidate with a chord.
    static const Shape weights=[]{
        Shape a{};
        for(size_t k=0;k<a.size();++k)
            a[k]=std::clamp(std::exp2((float(k)-33.f)/25.f),.47f,1.f);
        return a;
    }();
    Shape out{};
    for(size_t k=0;k<out.size();++k)out[k]=std::pow(frame[k][0],1.08f)*weights[k];
    return out;
}

// Fit the played combination of keys to a frame, with a penalty for extra
// notes. A single organ key producing several stops can beat a fit making
// each of those partials a separate note. Evaluate frames together so the
// inner loops can be vectorised on both ARM and x86.
constexpr size_t samples=48;
using Block=std::array<float,samples>;
using Frames=std::array<Block,108>;
inline float cost(const Frames& target,const std::vector<Probe>& basis)
{
    if(basis.empty())return 1.f;
    auto difference=target;
    Block improvement{};
    constexpr float threshold=.14f;
    for(int step=0;step<5;++step)
    {
        Block strongest{};
        std::array<size_t,samples> best{};
        for(size_t p=0;p<basis.size();++p)
        {
            Block match{};
            for(size_t k=0;k<difference.size();++k)
            {
                const float amp=basis[p].response[k];
                if(amp==0)continue;
                for(size_t j=0;j<samples;++j)match[j]+=amp*difference[k][j];
            }
            for(size_t j=0;j<samples;++j)
                if(match[j]>strongest[j]){strongest[j]=match[j];best[j]=p;}
        }
        bool changed=false;
        for(size_t j=0;j<samples;++j)
        {
            const auto amount=strongest[j]-threshold;
            if(amount<=0.f)continue;
            improvement[j]+=amount*strongest[j];
            auto& response=basis[best[j]].response;
            for(size_t k=0;k<difference.size();++k)difference[k][j]-=amount*response[k];
            changed=true;
        }
        if(!changed)break;
    }
    return 1.f-std::accumulate(improvement.begin(),improvement.end(),0.f)/float(samples);
}

inline std::vector<float> score(const Analysis& track,const ProbeBook& bank)
{
    if(track.timbre.empty() || bank.empty())return {};
    std::vector<float> level;
    level.reserve(track.timbre.size());
    for(const auto& frame:track.timbre)
    {
        float e=0;
        for(auto& key:frame)e+=key[0]*key[0];
        level.push_back(e);
    }
    const auto gate=.0132f * *std::max_element(level.begin(),level.end());
    std::vector<size_t> active;
    for(size_t i=0;i<level.size();++i)if(level[i]>gate)active.push_back(i);
    if(active.empty())return {};
    Frames selected{};
    for(size_t j=0;j<samples;++j)
    {
        auto values=spectrum(track.timbre[active[(active.size()-1)*j/(samples-1)]]);
        const auto scale=1.f/std::max(1.e-10f,length(values));
        for(size_t k=0;k<values.size();++k)selected[k][j]=values[k]*scale;
    }
    std::vector<float> losses;
    losses.reserve(bank.size());
    for(auto& candidates:bank)losses.push_back(cost(selected,candidates));
    return losses;
}
} // namespace aims::rebuild::performance::keyboardFit
