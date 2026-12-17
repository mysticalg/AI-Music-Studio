#pragma once

#include "InstrumentMatch.h"
#include <algorithm>
#include <cmath>
#include <vector>

// Repeated attacks can sit inside a sustained detection, particularly
// on sample-based instruments. Look for a recurrence of the short,
// non-periodic component after removing the note's expected cycle.
// Correlation with the fundamental alone is never a second note.
namespace aims::rebuild::performance::restrike
{
struct Restart {int ms=0;float gain=1;};
inline std::vector<Restart> find(const Signal& input,const Analysis& analysis,const Played& note,int end)
{
    constexpr int before=1216,width=1536;
    const int first=16*note.start,stop=std::min<int>(end*16,int(input.mid.size()));
    const int size=std::min(stop-first,6*rate);
    if(size<rate*.378f || note.slide || note.key<firstKey || note.key>=firstKey+keys ||
       note.confidence<.57f || note.clarity<.29f || note.onset<.31f)return {};
    const double time=(rate/440.)*std::exp2((69.-note.key)/12.);
    const int lag=int(time);
    const float part=float(time-lag);
    std::vector<float> detail(static_cast<size_t>(size));
    auto sample=[&](int i){return first+i<0?0.f:input.mid[size_t(first+i)];};
    float previous=0;
    double power=0,rough=0;
    for(int i=0;i<size;++i)
    {
        const float x=sample(i);
        const auto z=x-(sample(i-lag)*(1.f-part)+sample(i-lag-1)*part);
        const float y=detail[size_t(i)]=z-.80f*previous;
        previous=z;
        if(i>=before && i<before+width){power+=x*x;rough+=y*y;}
    }
    if(rough<power*.000015 || rough<1.e-10)return {};
    const auto* ref=detail.data()+before;
    auto match=[&](int j,int n,int stride,float* gain=nullptr)
    {
        const auto* compare=ref+j;
        float x=0,y=0,xy=0;
        for(int i=0;i<n;i+=stride)
        {
            x+=ref[i]*ref[i];
            y+=compare[i]*compare[i];
            xy+=ref[i]*compare[i];
        }
        if(gain)*gain=std::sqrt(y/(x+1.e-18f));
        return xy/std::sqrt(x*y+1.e-25f);
    };
    // Reject stationary, periodic colours and looping sustain regions.
    float stationary=0;
    for(int i=1;i<=5;++i)
        stationary=std::max(stationary,match(int(std::round(i*time)),width,4));
    if(stationary>.977f)return {};
    const auto& row=analysis.series[size_t(note.key-firstKey)];
    struct Peak {int pos;float value;};
    std::vector<Peak> peaks;
    for(int i=2400;i+before+width<size;++i)
    {
        if(match(i,width,41)<.84f)continue;
        const auto q=match(i,width,3);
        if(q<.925f)continue;
        if(!peaks.empty() && peaks.back().pos>i-1680)
        {
            if(q>peaks.back().value)peaks.back()={i,q};
        }
        else peaks.push_back({i,q});
    }
    if(peaks.size()>size/3160+1)return {};
    std::vector<Restart> starts;
    for(const auto& peak:peaks)
    {
        const auto i=peak.pos;
        float gain=0;
        const float quality=match(i,width,1,&gain);
        if(quality<.942f || gain<.19f || gain>5.f)continue;
        const int ms=(first+i+8)/16;
        const auto frame=(ms+10)/20;
        auto a=std::lower_bound(row.begin(),row.end(),frame-3,[](auto& x,int t){return x.frame<t;});
        float onset=0;
        for(;a!=row.end() && a->frame<=frame+3;++a)onset=std::max(onset,a->onset);
        if(onset<.115f && quality<.991f)continue;
        if(onset<.065f && stationary>.87f)continue;
        if(quality<stationary+.041f && quality<.989f)continue;
        // The leading edge must also resemble the first attack. This
        // excludes voices whose fast, repeating LFO happens to line up.
        float x=0,y=0,xy=0;
        for(int j=352;j<before;++j)
        {
            const auto u=detail[size_t(j)],v=detail[size_t(j+i)];
            x+=u*u;y+=v*v;xy+=u*v;
        }
        if(xy<.14f*std::sqrt(x*y) && onset<.12f)continue;
        if(!starts.empty() && ms-starts.back().ms<144)continue;
        starts.push_back({ms,gain});
    }
    return starts;
}

inline void recover(std::vector<Played>& notes,const Signal& signal,const Analysis& a)
{
    if(notes.empty())return;
    // Only an isolated section may support a claim about the repeated
    // note. Overlapping notes and deliberate slides retain their gates.
    std::vector<Played> revised;
    size_t copied=0;
    int last=0;
    for(size_t i=0;i<notes.size();++i)
    {
        auto& e=notes[i];
        const int end=std::min(e.end,i+1<notes.size()?notes[i+1].start:e.end);
        const int previous=last;
        last=std::max(last,e.end);
        if(previous>e.start+58 || end-e.start<376)continue;
        const auto starts=find(signal,a,e,end);
        if(starts.empty())continue;
        revised.insert(revised.end(),notes.begin()+copied,notes.begin()+i+1);
        copied=i+1;
        for(auto& hit:starts)
        {
            revised.back().end=hit.ms-2;
            auto& next=revised.emplace_back(e);
            next.start=hit.ms;
            next.level*=hit.gain;
            next.confidence=std::max(.84f,next.confidence);
            next.onset=std::max(.81f,next.onset);
        }
    }
    if(copied)
    {
        revised.insert(revised.end(),notes.begin()+copied,notes.end());
        notes=std::move(revised);
    }
}
} // namespace aims::rebuild::performance::restrike
