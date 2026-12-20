#pragma once

#include "AdagioParts.h"
#include "PitchContours.h"

// Listen to the actual played voice. A sampled contrabass can have a
// louder octave than root on just one key, and an individual bow can
// have residual intonation even after correcting the library take.
// Only ordinary per-note parameter changes leave this step.
namespace aims::rebuild::performance::bow
{
using Frame=Line::BowFrame;
using Levels=decltype(Frame::power);
using Profile=std::vector<Frame>;

inline void listen(Profile& output,const Signal& signal,const Line& part,int first,int n,int overlap)
{
    if(part.bowTarget.empty())return;
    if(output.empty())output.resize(part.bowTarget.size());
    auto ear=std::make_unique<adagio::Ears>();
    for(int j=0;j<n && first+j<int(output.size());++j)
    {
        const auto& want=part.bowTarget[size_t(first+j)];
        if(!want.key)continue;
        auto& f=output[size_t(first+j)];
        const bool bass=want.key<53;
        const auto at=(j+overlap)*hop;
        if(!bass && want.trust>0)
        {
            const auto read=pitch::measure(signal,at,want.key);
            f.pitch=read.offset;
            f.trust=read.reliability;
        }
        ear->read(signal,at,bass?2240:896);
        const auto root=(440.f/adagio::binHz)*std::exp2((want.key-69.f)/12.f);
        for(size_t h=0;h<f.power.size();++h)
        {
            const auto centre=root*(h+1);
            const auto radius=std::min(.42f*root,std::max(bass?7.f:18.f,.041f*centre));
            for(int b=std::max(1,int(centre-radius));b<std::min(adagio::bins,int(centre+radius)+1);++b)
                f.power[h]+=ear->mid[b]+.19f*ear->side[b];
        }
    }
}

inline float total(const Levels& x)
{
    return std::accumulate(x.begin(),x.end(),0.f);
}

// Compare the relative contributions at the same point on the bow.
// Volume is deliberately fitted later, so this step cannot reward a
// better level at the expense of a worse tone.
inline double loss(const Profile& target,const Profile& played)
{
    if(target.empty() || target.size()!=played.size())return 1.e10;
    double error=0;
    for(size_t i=0;i<target.size();++i)
    {
        const auto &a=target[i],&b=played[i];
        if(!a.key)continue;
        const auto weight=total(a.power);
        const auto level=total(b.power)+1.e-15f;
        for(size_t j=0;j<a.power.size();++j)
        {
            const auto diff=std::sqrt(a.power[j])-std::sqrt(weight*b.power[j]/level);
            error+=diff*diff;
        }
        const float drift=std::clamp(a.pitch-b.pitch,-.25f,.25f);
        error+=weight*std::min(1.f,12.f*std::min(a.trust,b.trust))*drift*drift*9.f;
    }
    return error;
}

inline float correction(float a,float b,float floor)
{
    return 10.f*std::log10((a+floor)/(b+floor));
}

// A note-wise EQ avoids beating against an added oscillator at the
// fundamental. Limit the boost on weak or poorly resolved harmonics.
inline void bassNote(Line& part,const Played& note,const Profile& played,int begin,int end)
{
    if(end-begin<9)return;
    Levels source{},render{};
    for(int i=begin+4;i<end-2;++i)
    {
        const auto& a=part.bowTarget[size_t(i)].power;
        const auto& b=played[size_t(i)].power;
        for(size_t h=0;h<a.size();++h)
        {
            source[h]+=a[h];
            render[h]+=b[h];
        }
    }
    const float s=total(source),r=total(render);
    if(s<1.e-12f || r<1.e-12f)return;
    for(size_t j=0;j<source.size();++j)
    {
        const auto db=std::clamp(.94f*correction(source[j]/s,render[j]/r,.003f),-11.f,12.f);
        const auto gain=50.f+db/.36f;
        auto& lane=part.motion["Harmonic "+std::to_string(j+1)+" Gain"];
        lane.emplace_back(note.start,gain);
        lane.emplace_back(std::max(note.start+1,note.end-24),gain);
    }
}

inline void soloNote(Line& part,const Played& note,const Profile& played,int begin,int end,Line::Curve& pitchLane)
{
    if(end<=begin)return;
    // Undo the measured residual gently. An unstable or masked partial
    // is poor evidence for a pitch change. Reject those frames.
    const auto first=std::lower_bound(part.bends.begin(),part.bends.end(),note.start,
        [](const auto& point,int time){return point.first<time;});
    size_t index=size_t(first-part.bends.begin());
    if(index>0)--index;
    for(int i=begin;i<end;++i)
    {
        const auto& target=part.bowTarget[size_t(i)];
        const int at=std::max(note.start,20*i-27);
        while(index+1<part.bends.size() && part.bends[index+1].first<=at)++index;
        const auto [x,y]=part.bends[index];
        float value=y;
        if(index+1<part.bends.size())
        {
            const auto [u,v]=part.bends[index+1];
            value+=(v-y)*std::clamp(float(at-x)/std::max(1,u-x),0.f,1.f);
        }
        float offset=0,mass=0;
        Levels source{},render{};
        for(int t=std::max(begin,i-1);t<=std::min(end-1,i+1);++t)
        {
            const float w=t==i?2.f:1.f;
            const auto &a=part.bowTarget[size_t(t)],&b=played[size_t(t)];
            const float trust=w*std::min(1.f,13.f*std::min(a.trust,b.trust));
            offset+=trust*std::clamp(a.pitch-b.pitch,-.14f,.14f);
            mass+=trust;
            for(size_t h=0;h<source.size();++h)
            {
                source[h]+=w*a.power[h];
                render[h]+=w*b.power[h];
            }
        }
        value+=.91f*offset/(mass+.34f)*(100.f/24.f);
        if(!pitchLane.empty() && pitchLane.back().first==at)pitchLane.pop_back();
        pitchLane.emplace_back(at,value);
        if(!target.key)continue;
        // The player already has a spectral envelope. Adjust that same
        // envelope rather than feeding the voice through another filter.
        const auto s=total(source)+1.e-15f,r=total(render)+1.e-15f;
        const auto high=*std::max_element(target.power.begin(),target.power.end());
        if(high<=1.e-15f)continue;
        Levels gains{};
        for(size_t h=0;h<source.size();++h)
        {
            const float db=std::clamp(.78f*correction(source[h]/s,render[h]/r,.003f),-6.f,6.f);
            gains[h]=std::sqrt((.56f*target.power[h]+.11f*source[h])/high)*std::exp2(db/6.0206f);
        }
        const float peak=std::max(.1f,*std::max_element(gains.begin(),gains.end()));
        for(size_t h=0;h<gains.size();++h)
        {
            auto& lane=part.motion["Match Partial "+std::to_string(h+1)];
            lane.emplace_back(std::max(note.start,20*i-14),100.f*gains[h]/peak);
        }
    }
}

inline bool adjust(Line& part,const Profile& played)
{
    if(played.empty() || played.size()!=part.bowTarget.size() || part.bends.empty())return false;
    const bool bass=part.family==uprightBass;
    if(!bass)
        for(size_t h=0;h<Levels{}.size();++h)
            part.motion.erase("Match Partial "+std::to_string(h+1));
    Line::Curve pitchLane;
    for(const auto& note:part.notes)
    {
        int first=std::max(0,(note.start+18)/20);
        int last=std::min(int(played.size()),(note.end+18)/20);
        if(bass)bassNote(part,note,played,first,last);
        else soloNote(part,note,played,first,last,pitchLane);
    }
    if(!bass && !pitchLane.empty())
    {
        partials::thin(pitchLane,.032f);
        part.bends=std::move(pitchLane);
        for(size_t h=0;h<Levels{}.size();++h)
            partials::thin(part.motion["Match Partial "+std::to_string(h+1)],2.7f);
    }
    return true;
}
} // namespace aims::rebuild::performance::bow
