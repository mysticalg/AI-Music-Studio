#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

namespace aims::rebuild::performance::registration
{
// One key may sound 16', 8', 5 1/3', 4', 2 2/3', 2' and mixture
// ranks at the same time. Fit complete registrations, allowing a different
// balance in the bass and treble, before considering extra played keys.
using Peaks=std::array<float,128>;
constexpr int interval[]{-12,0,7,12,19,24,31,36,43,48};
constexpr float ranks[][10]{
    {.34f,.79f,0,.52f,.32f,1,.41f,.64f,.19f,.08f},     // full mixture
    {.15f,.23f,.07f,1,.06f,.45f,.16f,.25f,.28f,.45f}, // principal chorus
    {1,.81f,0,.56f,0,.38f,0,.16f,0,0},                  // octave drawbars
    {1,.48f,.60f,.91f,0,.10f,0,0,0,0},                  // percussion and fifth
    {.82f,1,.46f,.15f,.02f,0,0,0,0,0},                 // quint
    {0,1,0,.39f,.10f,.06f,.02f,.01f,0,0},              // principal
    {0,1,0,.81f,.44f,.26f,.13f,.06f,0,0},              // bright 8'
    {0,1,0,.15f,.09f,.03f,0,.01f,0,0},                 // stopped 8'
    {1,.45f,.065f,.12f,.10f,.19f,0,0,0,0},             // 16' with upper drawbars
    {.82f,1,.6f,.55f,.05f,.065f,.025f,.01f,0,0},       // overdriven quint
    {1,.44f,.03f,.13f,.09f,.09f,.02f,0,0,0},           // folded back upper register
    {0,1,0,.98f,.78f,.06f,.015f,.01f,0,0},              // lower vocal formant
    {0,1,0,.76f,.59f,.04f,0,0,0,0}                      // upper vocal formant
};
constexpr int stops[][2]{{0,1},{2,-1},{3,-1},{4,5},{5,-1},{6,-1},{7,-1},{8,-1}};
struct Fit
{
    float error=1.f;
    std::vector<std::pair<int,float>> keys;
};

// Small, non-negative sparse fit. Use only the ten bins belonging to each
// hypothetical key. Missing pipes count against a candidate, particularly
// in the bass where octave and fifth errors are otherwise easy to make.
inline Fit solve(const Peaks& peaks,int type,int split=0)
{
    const bool chord=split!=0;
    const int alternate[]{type,type+1};
    struct Candidate {int key,rank;float level=0,energy=.015f;};
    std::vector<Candidate> candidates;
    Peaks weights{};
    float total=0;
    for(size_t k=0;k<weights.size();++k)
    {
        auto w=peaks[k]>.04f ? 1.f : 1.67f;
        if(k<60)w*=chord?1.38f:2.2f;
        if(k>=(chord?80:104))w*=.76f;
        weights[k]=w*w;
        total+=peaks[k]*peaks[k]*weights[k];
    }
    if(total<1.e-6f)return {};
    for(int key=34;key<=93;++key)
        for(int rank:chord?alternate:stops[type])
        {
            if(chord && (rank==type)!=(key<split))continue;
            if(rank<0 || peaks[size_t(key)]<.04f)continue;
            if(peaks[size_t(key-(ranks[rank][0]>0?12:0))]<.047f)continue;
            if(rank==0 && (key<50 || peaks[size_t(key+24)]<.087f))continue;
            if(rank==1 && (key>=65 || peaks[size_t(key+12)]<.145f))continue;
            Candidate c{key,rank};
            for(size_t i=0;i<std::size(interval);++i)
            {
                const size_t band=size_t(key+interval[i]);
                if(band<120)c.energy+=weights[band]*ranks[rank][i]*ranks[rank][i];
            }
            candidates.push_back(c);
        }
    if(candidates.empty())return {};
    Peaks residual=peaks;
    for(int pass=0;pass<40;++pass)
    {
        float largest=0;
        for(auto& c:candidates)
        {
            float dot=-(chord?.075f:.16f)-.015f*c.level;
            for(size_t i=0;i<std::size(interval);++i)
            {
                const size_t band=size_t(c.key+interval[i]);
                if(band<120)dot+=residual[band]*weights[band]*ranks[c.rank][i];
            }
            const auto change=std::max(-c.level,dot/c.energy);
            if(change==0.f)continue;
            c.level+=change;
            largest=std::max(largest,std::abs(change));
            for(size_t i=0;i<std::size(interval);++i)
            {
                const size_t band=size_t(c.key+interval[i]);
                if(band<120)residual[band]-=change*ranks[c.rank][i];
            }
        }
        if(largest<.0002f)break;
    }
    Peaks levels{};
    for(auto& c:candidates)levels[size_t(c.key)]+=c.level;
    const auto threshold=std::max(chord?.128f:.16f,*std::max_element(levels.begin(),levels.end())*.275f);
    Fit result;
    float error=0;
    for(size_t k=0;k<levels.size();++k)
    {
        error+=residual[k]*residual[k]*weights[k];
        if(levels[k]>threshold)result.keys.emplace_back(int(k),levels[k]);
    }
    if(!result.keys.empty())result.error=std::sqrt(error/total)+(chord?.028f:.036f)*float(result.keys.size());
    return result;
}
} // namespace aims::rebuild::performance::registration
