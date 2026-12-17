#pragma once
#include "InstrumentMatch.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <numbers>
#include <numeric>

// Repeated drum samples retain their phase across velocities and through
// most bus processing. Use that evidence only on a steady, isolated kit.
// Templates are short-lived measurements. No sample is put in the project.
namespace aims::rebuild::performance::recurrence
{
struct Pulse
{
    double bpm=0, phase=0, support=0;
    int count=0;
    double step() const {return 15000./bpm;}
    double time(int i) const {return phase+i*step();}
    int nearest(int ms) const {return int(std::round((ms-phase)/step()));}
};

inline double repeatScore(const std::vector<float>& audio,double bpm)
{
    double total=0;
    int windows=0;
    for(int beats:{2,4,8,16,32,64})
    {
        const int lag=int(std::round(beats*60.*rate/bpm));
        if(lag>.82*audio.size())break;
        const int stop=int(audio.size())-lag;
        const int stride=std::max(1,stop/90000);
        double xx=0,xy=0,yy=0;
        // First differences make a sustained pedal note a weak clock.
        for(int j=1;j<stop;j+=stride)
        {
            const double x=audio[j]-audio[j-1],y=audio[j+lag]-audio[j+lag-1];
            xx+=x*x;xy+=x*y;yy+=y*y;
        }
        total+=xy/std::sqrt(xx*yy+1.e-20);
        ++windows;
    }
    return windows>=3?total/windows:0.;
}

inline Pulse findPulse(const std::vector<float>& audio,const Line& kit,double tempo,double minimum=.19)
{
    if(kit.notes.size()<32 || audio.size()<rate*8 || !(tempo>=40 && tempo<=240))return {};
    Pulse pulse;
    // A displayed BPM rounded to hundredths can drift by tens of
    // milliseconds. Accept a nearby exact clock only on waveform evidence.
    for(int scale:{1,2,4,10,100})
    {
        const double bpm=std::round(tempo*scale)/scale;
        if(std::abs(bpm-tempo)>.115 || bpm==pulse.bpm)continue;
        const auto score=repeatScore(audio,bpm);
        if(score>pulse.support+.001){pulse.bpm=bpm;pulse.support=score;}
    }
    if(pulse.support<minimum)return {};
    const int n=int(std::round(pulse.step()));
    std::vector<int> bins(size_t(n),0);
    for(const auto& e:kit.notes)
    {
        const double pos=e.start/pulse.step();
        const int index=int(std::round((pos-std::floor(pos))*n));
        for(int d=-7;d<=7;++d)bins[(index+d+n)%n]+=8-std::abs(d);
    }
    pulse.phase=double(std::max_element(bins.begin(),bins.end())-bins.begin())*pulse.step()/n;
    std::vector<double> residual;
    for(const auto& e:kit.notes)
    {
        const auto dt=e.start-pulse.time(pulse.nearest(e.start));
        if(std::abs(dt)<8.)residual.push_back(dt);
    }
    if(residual.size()<.62*kit.notes.size())return {};
    const auto mid=residual.begin()+std::ptrdiff_t(residual.size()/2);
    std::nth_element(residual.begin(),mid,residual.end());
    pulse.phase+=*mid;
    if(pulse.phase>pulse.step()-4.)pulse.phase-=pulse.step();
    pulse.count=int(std::ceil((audio.size()*1000./rate-70.-pulse.phase)/pulse.step()));
    return pulse;
}

// Two cascaded sections keep the front of a neighbouring kick out of
// the hat comparison. The same filter is applied to every observation.
inline void filter(std::vector<float>& audio,double hz,bool high)
{
    const double k=std::tan(std::numbers::pi*hz/rate);
    const double norm=1./(1.+std::sqrt(2.)*k+k*k);
    const double b=high?norm:k*k*norm;
    const double a1=2*(k*k-1)*norm,a2=(1-std::sqrt(2.)*k+k*k)*norm;
    for(int section=0;section<2;++section)
    {
        double z=0,w=0;
        for(auto& s:audio)
        {
            const double x=s*b,y=x+z;
            z=w+(high?-2.:2.)*x-a1*y;
            w=x-a2*y;
            s=float(y);
        }
    }
}

struct Slot
{
    int sample=0,index=-1;
    float level=0,match=0;
};
inline float inner(const float* a,const float* b,int count)
{
    float sum=0;
    for(int j=0;j<count;++j)sum+=a[j]*b[j];
    return sum/count;
}

inline float median(std::vector<float>& v)
{
    if(v.empty())return 0.f;
    const auto middle=v.begin()+std::ptrdiff_t(v.size()/2);
    std::nth_element(v.begin(),middle,v.end());
    return *middle;
}

// Require a consistent waveform on independent occurrences. Hat attacks
// are often most exposed where the detector missed them. Learn their
// shared high-frequency component across the grid, then reject outliers.
inline void repair(const std::vector<float>& wave,const Pulse& pulse,Line& kit,int kind)
{
    const bool hat=kind==4;
    const int span=(hat?65:kind==0?67:61)*(rate/1000);
    if(pulse.count<=0 || pulse.bpm<=0 || int(wave.size())<span+2)return;
    auto relevant=[&](const Played& e){return e.key==kind || (hat && e.key==5);};
    std::vector<Slot> slots(size_t(pulse.count));
    int candidates=0;
    for(size_t i=0;i<kit.notes.size();++i)
    {
        const auto& e=kit.notes[i];
        if(!relevant(e))continue;
        const int slot=pulse.nearest(e.start);
        if(slot<0 || slot>=pulse.count || std::abs(e.start-pulse.time(slot))>38.)continue;
        if(slots[slot].index<0)++candidates;
        slots[slot].index=int(i);
    }
    if(candidates<16 || (hat && candidates<.22*pulse.count))return;
    auto compare=[&](int frames,double high,double low,int offset)
    {
        float coherence=0;
        auto audio=wave;
        filter(audio,high,true);
        filter(audio,low,false);
        std::vector<float> levels;
        for(int i=0;i<pulse.count;++i)
        {
            auto& s=slots[i];
            s.sample=std::clamp(int(std::round((pulse.time(i)+offset)*rate/1000.)),1,int(wave.size())-frames-1);
            const float* x=audio.data()+s.sample;
            s.level=std::sqrt(inner(x,x,frames));
            if(s.index>=0)levels.push_back(s.level);
        }
        const float typical=median(levels);
        if(typical<1.e-6f)return 0.f;

        for(int pass=0;pass<(hat?2:1);++pass)
        {
            std::vector<float> model(size_t(frames),0.f);
            int count=0;
            auto use=[&](const Slot& s){return hat?(!pass || s.match>.355f):s.index>=0;};
            for(auto& s:slots)
            {
                if(!use(s))continue;
                const float scale=1.f/std::max(s.level,.12f*typical);
                const float* x=audio.data()+s.sample;
                for(int j=0;j<frames;++j)model[j]+=x[j]*scale;
                ++count;
            }
            if(count<16)return 0.f;
            const float norm=std::sqrt(inner(model.data(),model.data(),frames));
            coherence=norm/count;
            if(coherence<(hat?(pass?.405f:.22f):.40f))return 0.f;
            for(auto& s:slots)
            {
                const auto* x=audio.data()+s.sample;
                const float scale=1.f/std::max(s.level,.12f*typical);
                const float self=use(s)?scale:0;
                const float length=std::sqrt(std::max(.01f,norm*norm-2.f*self*inner(x,model.data(),frames)
                                                           +self*self*s.level*s.level));
                s.match=0.f;
                for(int d=-1;d<=1;++d)
                {
                    // Exclude the observation itself from its reference.
                    const float dot=inner(x+d,model.data(),frames)-self*inner(x+d,x,frames);
                    s.match=std::max(s.match,dot*scale/length);
                }
            }
        }
        return coherence;
    };
    const auto body=compare(span,hat?4900.:kind==0?42.:265.,hat?7490.:kind==0?350.:3400.,hat?0:2);
    bool beater=false;
    if(kind==0 && body>=.48f && body<.60f)
    {
        // Toms can share the kick's low resonance. In that case require
        // a distinct, recurring beater attack before changing any hits.
        const auto lows=slots;
        if(compare(23*(rate/1000),1400.,7000.,0)<.42f)return;
        beater=true;
        for(size_t i=0;i<slots.size();++i)
            if(lows[i].match<.19f && slots[i].index<0)slots[i].match=0.f;
    }
    else if(body<(hat?.405f:.60f))return;
    const float threshold=hat?.32f:beater?.36f:.62f;
    int present=0,agree=0,clear=0;
    std::vector<float> amplitude,velocity;
    for(const auto& s:slots)
    {
        if(s.match>=threshold)
        {
            ++present;
            if(s.index<0)continue;
            ++agree;
            amplitude.push_back(s.level*s.match);
            velocity.push_back(kit.notes[s.index].velocity);
        }
        else if(s.index>=0 && s.match<(beater?.27f:.14f))++clear;
    }
    // Keep layered/alternating sounds and expressive kits when evidence
    // for one repeated attack is weak. A hat may accompany a snare, but
    // must also be audible independent of the louder drums.
    if(agree<12 || agree<(hat?.52:.68)*candidates || agree<(hat?.44:.63)*present)return;
    if(hat)
    {
        std::vector<bool> busy(slots.size());
        for(const auto& e:kit.notes)
        {
            if(e.key>3)continue;
            const int i=pulse.nearest(e.start);
            if(i>=0 && i<pulse.count)busy[i]=true;
        }
        int alone=0;
        for(size_t i=0;i<slots.size();++i)
            if(!busy[i] && slots[i].match>=threshold)++alone;
        if(alone<.19*present || alone<9)return;
    }
    const float anchor=median(amplitude),strength=median(velocity);
    if(anchor<=0)return;
    const bool distinct=hat ? body>.48f && present>=.48*pulse.count &&
                              agree>=.58*candidates && agree+clear>=.88*candidates :
                              agree+clear>=.90*candidates && agree>=.72*candidates;
    const int length=int((wave.size()+rate/1000-1)/(rate/1000));
    const auto original=kit.notes.size();
    std::vector<int> positions;
    for(const auto& e:kit.notes)if(relevant(e))positions.push_back(e.start);
    std::vector<bool> remove(original);
    for(int i=0;i<pulse.count;++i)
    {
        const auto& slot=slots[i];
        const int time=std::max(0,int(std::round(pulse.time(i))));
        const auto ratio=slot.match*slot.level/anchor;
        if(slot.index>=0)
        {
            auto& e=kit.notes[slot.index];
            if(slot.match>=threshold && std::abs(e.start-time)>=11 && !hat)
            {
                e.end=std::min(length,e.end+time-e.start);
                e.start=time;
                ++kit.aligned;
            }
            else if(distinct && e.key==kind && slot.match<(hat?.225f:beater?.255f:.12f) &&
                    (hat || beater || ratio<.18f) && (e.padKey<0 || e.padKey==(hat?42:kind==0?36:38)))
            {
                remove[slot.index]=true;
                ++kit.excluded;
            }
            continue;
        }
        if(slot.match<threshold || ratio<(hat?.105f:.29f))continue;
        // Do not double a displaced or swung hit just outside the window.
        const auto nearby=std::lower_bound(positions.begin(),positions.end(),time-54);
        if(nearby!=positions.end() && *nearby<=time+54)continue;
        Played e;
        e.key=kind;
        e.start=time;
        e.end=std::min(length,time+100);
        e.confidence=e.strength=std::clamp(.51f+.45f*slot.match,.62f,.98f);
        e.velocity=std::clamp(strength*std::pow(ratio,.48f),23.f,122.f);
        e.level=slot.level;
        kit.notes.push_back(e);
        ++kit.recovered;
    }
    size_t write=0;
    for(size_t i=0;i<kit.notes.size();++i)
        if(i>=original || !remove[i])
        {
            if(write<i)kit.notes[write]=std::move(kit.notes[i]);
            ++write;
        }
    kit.notes.resize(write);
    std::stable_sort(kit.notes.begin(),kit.notes.end(),[](const auto& a,const auto& b){return a.start<b.start;});
}

// The personal sample matcher can recognise a fraction of one closed
// hat as a second, simultaneous open hat, and miss the real open hits.
// Use this only on a kit with repeated collisions and another recurring
// high-frequency attack in the gaps. Leave genuine layered kits alone
// when the recording offers no evidence for a second rhythm.
inline void separateHats(const std::vector<float>& wave,double bpm,Line& kit)
{
    if(kit.notes.size()<96 || kit.waveformFit>.99f || kit.waveformFit<.32f)return;
    std::vector<int> hats;
    std::vector<float> velocities;
    std::vector<bool> duplicate(kit.notes.size());
    int count=0;
    for(size_t j=0;j<kit.notes.size();++j)
    {
        const auto& e=kit.notes[j];
        if(e.padKey!=42 && e.padKey!=43)continue;
        hats.push_back(e.start);
        if(e.padKey==42)continue;
        velocities.push_back(e.velocity);
        auto i=j;
        while(i>0 && kit.notes[i-1].start>=e.start-4)--i;
        for(;i<kit.notes.size() && kit.notes[i].start<=e.start+4;++i)
            if(kit.notes[i].padKey==42)
            {
                duplicate[j]=true;
                ++count;
                break;
            }
    }
    if(count<24 || count<.24*(hats.size()-count) || count<.38*velocities.size())return;
    const auto pulse=findPulse(wave,kit,bpm,.095);
    if(!pulse.count || pulse.step()<88. || pulse.step()>185.)return;
    constexpr int unit=rate/1000, span=87*unit, attack=50*unit;
    auto filtered=wave;
    filter(filtered,4750.,true);
    filter(filtered,7520.,false);
    std::vector<float> levels;
    for(auto t:hats)
    {
        const int at=t*unit;
        if(at<0 || at+span>int(filtered.size()))continue;
        const auto* x=filtered.data()+at;
        levels.push_back(std::sqrt(inner(x,x,span)));
    }
    if(levels.empty())return;
    const auto middle=levels.begin()+std::ptrdiff_t(levels.size()*3/5);
    std::nth_element(levels.begin(),middle,levels.end());
    const auto typical=*middle;
    if(typical<1.e-6f)return;
    struct Strike {int time=0; const float* audio=nullptr;float level=0,norm=0;};
    std::vector<Strike> attacks;
    for(int i=0;i<pulse.count;++i)
    {
        const auto time=pulse.time(i);
        const auto start=int(std::round(time*unit));
        if(start<20*unit || start+span>=int(filtered.size()))continue;
        const auto p=std::lower_bound(hats.begin(),hats.end(),time-48.);
        if(p!=hats.end() && *p<time+48.)continue;
        const auto* x=filtered.data()+start;
        const auto level=std::sqrt(inner(x,x,span));
        if(level<.15f*typical || level<.92f*std::sqrt(inner(x-20*unit,x-20*unit,20*unit)))continue;
        if(inner(x+54*unit,x+54*unit,33*unit)<.029f*inner(x,x,20*unit))continue;
        const auto strength=std::sqrt(inner(x,x,attack));
        if(strength>1.e-7f)attacks.push_back({int(std::round(time)),x,level,strength});
    }
    if(attacks.size()<16 || attacks.size()<.32*count)return;
    std::vector<Played> add;
    const auto gain=median(velocities);
    const size_t probes=std::min<size_t>(384,attacks.size());
    const auto need=std::max(9,int(std::ceil(.027*probes)));
    for(const auto& hit:attacks)
    {
        int support=0;
        for(size_t k=0;k<probes && support<need;++k)
        {
            const auto& other=attacks[k*attacks.size()/probes];
            if(&hit==&other)continue;
            for(int offset=-1;offset<=1;++offset)
                if(inner(hit.audio,other.audio+offset,attack)>.43f*hit.norm*other.norm)
                {
                    ++support;
                    break;
                }
        }
        if(support<need)continue;
        Played note;
        note.start=hit.time;
        note.end=std::min(int(wave.size()/unit),note.start+int(1.25*pulse.step()));
        note.key=5;
        note.padKey=43;
        note.padProgram=kit.program;
        note.confidence=.68f;
        note.velocity=std::clamp(1.12f*gain*std::pow(hit.level/typical,.60f),6.f,78.f);
        add.push_back(note);
    }
    if(add.size()<.30*count || add.size()>1.6*count)return;
    size_t write=0;
    for(size_t i=0;i<kit.notes.size();++i)
        if(!duplicate[i])
        {
            if(i!=write)kit.notes[write]=std::move(kit.notes[i]);
            ++write;
        }
    kit.notes.resize(write);
    kit.recovered+=int(add.size());
    kit.excluded+=count;
    kit.notes.insert(kit.notes.end(),add.begin(),add.end());
    std::stable_sort(kit.notes.begin(),kit.notes.end(),[](auto& l,auto& r){return l.start<r.start;});
    int next=0;
    for(auto it=kit.notes.rbegin();it!=kit.notes.rend();++it)
        if(it->padKey==42 || it->padKey==43)
        {
            if(next>it->start+1)it->end=std::min(it->end,next-1);
            next=it->start;
        }
}
} // namespace aims::rebuild::performance::recurrence
