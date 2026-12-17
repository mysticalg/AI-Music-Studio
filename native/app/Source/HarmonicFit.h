#pragma once

#include "InstrumentMatch.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>

// Score colour at each point in a performance independently of the
// monitoring level. Quiet overtones, air and attacks are easily lost when
// comparing only the loudest FFT bins. Fit the partials of the *rendered*
// VST to the source, with a separate estimate of the note's overall gain.
namespace aims::rebuild::performance::overtones
{
inline constexpr std::array<int,12> ratios{1,2,3,4,5,6,7,8,9,10,12,16};
inline std::string control(size_t j){return "Harmonic "+std::to_string(ratios[j])+" Gain";}
inline float clip(float x){return std::clamp(x,0.f,1.f);}
inline float level(float v){return 50.f+v*(100.f/36.f);}
inline float rms(const Response& x){return std::sqrt(x.rms*x.rms+x.side*x.side);}

template<size_t N>
inline float difference(const std::array<float,N>& a,const std::array<float,N>& b,int n)
{
    float x=0,y=0,cross=0;
    for(int k=0;k<n;++k)
    {
        const auto p=a[size_t(k)],q=b[size_t(k)];
        x+=p;y+=q;cross+=std::sqrt(p*q);
    }
    return 1.f-clip(cross/std::sqrt(x*y+1.e-22f));
}

template<class Target>
float distance(const Target& fit,const std::vector<Response>& frames)
{
    if(fit.target.size()!=frames.size())return 1.f;
    float diff=0,mass=0,previous=0;
    for(size_t i=0;i<frames.size();++i)
    {
        const auto& a=fit.target[i];
        const auto& b=frames[i];
        const float volume=rms(a)/(fit.peak+1.e-10f);
        const float rise=clip(3.f*(volume-previous));
        previous=volume;
        if(volume<.018f)continue;
        const float amount=fit.weights[i]*std::sqrt(volume)*(1.f+.68f*rise);
        diff+=amount*(.62f*difference(a.pitches,b.pitches,96)+
                     .38f*difference(a.energy,b.energy,fit.available));
        mass+=amount;
    }
    return diff/(mass+1.e-11f);
}

struct Band
{
    double sum=0,mass=0;
    void measure(float x,float w){sum+=w*x;mass+=w;}
    float mean()const{return float(sum/(mass+1.e-10));}
};
using Bands=std::array<Band,ratios.size()>;

struct Fit
{
    std::map<std::string,float> params;
    std::map<std::string,Line::Curve> motion;
};

struct Window
{
    int first,last;
    Bands overall,front,tail;
};

inline float energy(const Response& frame,float pitch)
{
    const int bin=int(pitch);
    const float frac=pitch-float(bin);
    const auto power=[&](int index)
    {
        if(index<0 || index>=96)return 0.f;
        const float y=frame.pitches[size_t(index)];
        return y*y;
    };
    // Preserve the full main bin. Neighbours receive smooth fractional
    // weights to tolerate vibrato and lower-register FFT resolution.
    return power(bin)+power(bin-1)*(.86f-.64f*frac)+power(bin+1)*(.22f+.64f*frac);
}

inline void estimate(Window& window,const Response& a,const Response& b,float root,
                     float importance,bool attack,bool late)
{
    const float x=rms(a),y=rms(b);
    if(x<1.e-8f || y<1.e-8f)return;
    for(size_t k=0;k<ratios.size();++k)
    {
        const float pitch=root+12.f*std::log2(float(ratios[k]));
        if(pitch<.25f || pitch>=95.f)continue;
        const float q=std::sqrt(energy(a,pitch))/x;
        const float r=std::sqrt(energy(b,pitch))/y;
        if(r<.008f || q+r<.052f)continue;
        const float weight=importance*clip((q+r)*2.45f)*clip(r*36.f);
        const float db=std::clamp(20.f*std::log10((q+.007f)/(r+.007f)),-13.f,11.f);
        window.overall[k].measure(db,weight);
        if(attack)window.front[k].measure(db,weight);
        if(late)window.tail[k].measure(db,weight);
    }
}

// Short notes in a dense accompaniment may never be exposed on their
// own. Attribute a harmonic only while no other sounding note could be
// responsible for the same peak. A moving chord supplies different
// uncontested partials as its voicing changes.
template<class Target,class Segments>
Fit chordColour(const Line& line,const Target& reference,const std::vector<Response>& rendered,
                const Segments& sections)
{
    Fit result;
    if(line.notes.size()<8 || rendered.size()!=reference.target.size())return result;
    std::array<float,ratios.size()> offsets{};
    for(size_t h=0;h<offsets.size();++h)
        offsets[h]=12.f*std::log2(ratios[h]*440.f/31.25f)-69.f;
    Bands harmonicBands;
    struct Tone {float pitch,weight;int owner;size_t index;};
    std::vector<Tone> active;
    size_t frame=0;
    int chords=0;
    for(auto section:sections)
    {
        size_t first=0;
        for(int j=0;j<section.frames;++j,++frame)
        {
            const int now=(section.start+j)*20;
            const auto& a=reference.target[frame];
            const auto& b=rendered[frame];
            const float x=rms(a),y=rms(b);
            if(x<reference.peak*.037f || y<1.e-7f || reference.weights[frame]<.5f)continue;
            while(first<line.notes.size() && line.notes[first].end<now-52)++first;
            active.clear();
            std::array<int,96> owner{};
            int count=0;
            for(size_t i=first;i<line.notes.size() && line.notes[i].start<=now+18;++i)
            {
                const auto& note=line.notes[i];
                if(note.end<now-52)continue;
                ++count;
                const float weight=now>=note.start+16 && now<note.end && !note.slide ?
                    note.confidence*std::min(1.f,note.velocity/85.f) : 0.f;
                for(size_t h=0;h<ratios.size();++h)
                {
                    const float pitch=note.key+offsets[h]+std::clamp(note.tuning,-.3f,.3f);
                    if(pitch<1.f || pitch>=94.9f)continue;
                    const int bin=int(pitch);
                    const int radius=bin<31?2:1;
                    for(int k=std::max(0,bin-radius);k<=bin+radius;++k)
                        owner[k]=!owner[k] || owner[k]==count?count:-1;
                    if(weight>0)active.push_back({pitch,weight,count,h});
                }
            }
            if(count>1)++chords;
            for(const auto& tone:active)
            {
                if(owner[int(tone.pitch)]!=tone.owner)continue;
                const float q=std::sqrt(energy(a,tone.pitch))/x;
                const float r=std::sqrt(energy(b,tone.pitch))/y;
                if(r<.021f || q+r<.071f)continue;
                const float w=tone.weight*clip(4.f*(q+r))*clip(r*15.f)*std::sqrt(x/(reference.peak+1.e-8f));
                const auto gain=20.f*std::log10((q+.013f)/(r+.013f));
                harmonicBands[tone.index].measure(std::clamp(gain,-11.f,10.f),w);
            }
        }
    }
    if(chords<16)return {};
    for(size_t h=0;h<harmonicBands.size();++h)
    {
        const auto& band=harmonicBands[h];
        if(band.mass<2.8)continue;
        const float correction=.84f*band.mean()*clip(float(band.mass)*.071f);
        if(std::abs(correction)>.48f)result.params[control(h)]=level(correction);
    }
    return result;
}

// Use the uncovered register for each note. A second note in the same
// chord may be the entire third harmonic of the lower one. Never learn
// such a coincidence as a new, permanent timbre.
template<class Target,class Segments>
Fit fit(const Line& line,const Target& reference,const std::vector<Response>& rendered,
        const Segments& sections,bool adaptive)
{
    Fit result;
    if(rendered.size()!=reference.target.size() || line.notes.empty())return result;
    std::vector<Window> windows;
    Bands average;
    int offset=0,overlapping=0,total=0;
    for(const auto& region:sections)
    {
        const int begin=region.start*20,end=begin+region.frames*20;
        int till=begin;
        for(size_t j=0;j<line.notes.size();++j)
        {
            const auto& n=line.notes[j];
            if(n.end<=begin)continue;
            if(n.start>=end)break;
            const int previous=till;
            till=std::max(till,n.end);
            const int next=j+1<line.notes.size()?line.notes[j+1].start:end;
            ++total;
            if(n.start<previous-45 || next<n.end-45)++overlapping;
            if(n.start<begin || n.end-n.start<72 || n.confidence<.39f)continue;
            const int first=std::max(previous-16,n.start);
            const int last=std::min({n.end,next+15,end,n.start+1700});
            if(last-first<66)continue;
            Window w{n.start,last,{},{},{}};
            const float root=float(n.key)-69.f+12.f*std::log2(440.f/31.25f)+std::clamp(n.tuning,-.31f,.31f);
            for(int t=(first-begin+24)/20;t<region.frames && begin+t*20<last-12;++t)
            {
                const auto i=size_t(offset+t);
                const auto& target=reference.target[i];
                const auto volume=rms(target)/(reference.peak+1.e-8f);
                if(volume<.025f || reference.weights[i]<.3f)continue;
                const auto age=begin+t*20-n.start;
                estimate(w,target,rendered[i],root,n.confidence*std::sqrt(volume),age<120,age>=195);
            }
            for(size_t k=0;k<ratios.size();++k)
            {
                const auto& b=w.overall[k];
                average[k].measure(b.mean(),clip(float(b.mass)*.73f));
            }
            windows.push_back(w);
        }
        offset+=region.frames;
    }
    if(windows.empty())return result;
    const bool vary=adaptive && windows.size()>=3 && windows.size()<=1100 &&
                    overlapping<.29f*total && sections.size()==1 && sections.front().start==0;
    for(size_t k=0;k<ratios.size();++k)
    {
        const auto& band=average[k];
        if(band.mass<.45)continue;
        const float global=std::clamp(band.mean()*.86f*clip(float(band.mass)*.60f),-9.5f,8.f);
        const auto name=control(k);
        if(std::abs(global)>.47f)result.params[name]=level(global);
        if(!vary || k>=8 || band.mass<.17*windows.size())continue;
        Line::Curve curve;
        float spread=0,previous=0;
        int count=0;
        auto put=[&](int ms,float v)
        {
            if(!curve.empty() && ms<=curve.back().first)return;
            curve.emplace_back(ms,level(v));
        };
        for(const auto& w:windows)
        {
            const auto& local=w.overall[k];
            const auto& onset=w.front[k];
            const auto& sustain=w.tail[k];
            const auto localDb=.93f*local.mean();
            float value=global+.87f*clip(float(local.mass)*.68f)*(localDb-global);
            const bool moves=w.last-w.first>=355 && onset.mass>.63 && sustain.mass>1.f &&
                             std::abs(onset.mean()-sustain.mean())>1.65f;
            if(moves)value+=.65f*(.94f*onset.mean()-value);
            value=std::clamp(value,-12.f,10.f);
            if(curve.empty())put(0,value);
            else if(std::abs(value-previous)>.42f)
            {
                put(std::max(0,w.first-26),previous);
                put(std::max(1,w.first-1),value);
            }
            else value=previous;
            spread+=std::abs(value-global);++count;
            if(moves)
            {
                put(w.first+55,value);
                value=std::clamp(.84f*sustain.mean()+.16f*value,-12.f,10.f);
                put(std::min(w.first+289,w.last-58),value);
                spread+=.47f*std::abs(value-global);
            }
            previous=value;
        }
        if(spread>.83f*count && curve.size()>1)
        {
            result.params[name]=curve.front().second;
            result.motion[name]=std::move(curve);
        }
    }
    return result;
}
} // namespace aims::rebuild::performance::overtones
