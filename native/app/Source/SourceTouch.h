#pragma once

#include <algorithm>
#include <cmath>

namespace aims::rebuild::performance::touch
{
// Combine per-pitch timbre, the surrounding phrase and the attack before
// making a choice between related instruments within a separated part.
inline Played::SourceTouch estimate(const Played& note,const SourceMap& map)
{
    Played::SourceTouch out;
    if(note.key<12 || note.key>=120 || map.frames.empty())return out;
    const auto k=size_t(note.key-12);
    const int from=std::max(0,(note.start+9)/20);
    const int to=std::min(int(map.frames.size()),std::clamp((note.end+9)/20,from+2,from+30));
    float mass=0,total=0,peak=0;
    for(int i=from;i<to;++i)
    {
        const auto& frame=map.frames[size_t(i)];
        const auto& voice=frame.voices[k];
        const auto& current=frame.notes[k][0];
        const auto activity=std::max(current.activity,current.onset)/255.f;
        if(activity<.12f || voice.probability[0]==0)continue;
        const float w=activity*(i-from<6?1.f:.64f);
        peak=std::max(peak,activity);
        for(size_t r=0;r<voice.family.size();++r)
        {
            const auto index=size_t(voice.family[r]);
            if(index>=out.identity.size())continue;
            const float position=frame.context[index]/255.f;
            const float prior=.65f+.35f*std::min(1.f,position*3.f);
            const float vote=w*prior*voice.probability[r]/255.f;
            out.identity[index]+=vote;
            total+=vote;
        }
        out.velocity+=w*voice.velocity*.5f;
        out.pan+=w*voice.pan/127.f;
        mass+=w;
    }
    if(mass<.26f || total<.14f)return {};
    out.pan/=mass;
    out.velocity=std::clamp(out.velocity/mass,15.f,125.f);
    const float direct=*std::max_element(out.identity.begin(),out.identity.end())/mass;
    for(auto& p:out.identity)p/=total;
    out.weight=std::clamp((peak-.15f)*1.74f,0.f,1.f)*std::clamp((direct-.13f)*1.68f,0.f,1.f);
    return out;
}

inline SourceBalance context(const SourceMap& map)
{
    SourceBalance roles{};
    for(size_t t=0;t<map.frames.size();t+=5)
    {
        const auto& frame=map.frames[t];
        for(size_t k=0;k<frame.context.size();++k)
            roles[size_t(sourceGroup(int(k)))]+=frame.context[k]/255.f;
    }
    const float n=float(std::max(size_t(1),(map.frames.size()+4)/5));
    for(auto& x:roles)x=std::min(1.f,x/n);
    return roles;
}
} // namespace aims::rebuild::performance::touch
