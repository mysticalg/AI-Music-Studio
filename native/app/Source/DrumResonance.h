#pragma once
#include "RecurrentDrums.h"

// A drum fill can contain two toms on one attack or a tom under a kick.
// Subtract the recurring kick and snare waveforms first. A lower or higher
// drum must then have its own phase-consistent series of attacks.
namespace aims::rebuild::performance::recurrence
{
namespace toms
{
constexpr int samples=83*(rate/1000), first=10, last=76;
using Slice=std::array<float,samples>;
inline float norm(const Slice& x)
{
    return std::sqrt(inner(x.data(),x.data(),samples));
}
inline float scaleAt(std::vector<float> values,double fraction)
{
    if(values.empty())return 0.f;
    const auto at=values.begin()+std::ptrdiff_t(fraction*(values.size()-1));
    std::nth_element(values.begin(),at,values.end());
    return *at;
}
struct Beat
{
    Slice sound{};
    int attacks=0;
    float level=0,residual=0,strongest=0;
    struct Band {float x=0,y=0,amp=0;};
    std::array<Band,last> spectrum{};
};

inline void subtract(std::vector<Beat>& beats,int bit)
{
    std::vector<float> levels;
    for(auto& b:beats)if(b.attacks&bit)levels.push_back(b.level);
    if(levels.size()<12)return;
    const auto floor=std::max(1.e-8f,.14f*scaleAt(levels,.70));
    Slice basis{};
    for(int pass=0;pass<3;++pass)
    {
        std::vector<float> scores;
        if(pass)
            for(auto& b:beats)
                if(b.attacks&bit)scores.push_back(inner(b.sound.data(),basis.data(),samples)/std::max(floor,b.level));
        const auto threshold=std::max(.50f,scaleAt(scores,.48));
        Slice total{};
        int count=0;
        size_t j=0;
        for(auto& b:beats)
        {
            if(!(b.attacks&bit) || (pass && scores[j++]<threshold))continue;
            const float gain=1.f/std::max(floor,b.level);
            for(int s=0;s<samples;++s)total[s]+=gain*b.sound[s];
            ++count;
        }
        if(count<7)return;
        const float size=norm(total);
        if(size<.12f*count)return;
        for(int s=0;s<samples;++s)basis[s]=total[s]/size;
    }
    int clear=0;
    for(auto& b:beats)
        if((b.attacks&bit) && inner(b.sound.data(),basis.data(),samples)>.75f*std::max(floor,b.level))++clear;
    if(clear<.36*levels.size())return;
    for(auto& b:beats)
    {
        const auto gain=std::max(0.f,inner(b.sound.data(),basis.data(),samples));
        for(int i=0;i<samples;++i)b.sound[i]-=gain*basis[i];
    }
}

// Measure just the low frequency bins. The phase of these projections
// distinguishes the same recorded drum from other notes at its pitch.
struct Bank
{
    struct Pair {Slice x,y;};
    std::vector<Pair> filters;
    Bank():filters(last-first)
    {
        for(int i=0;i<samples;++i)
        {
            const double s=std::sin(std::numbers::pi*i/(samples-1));
            const auto w=std::pow(s*s,.61);
            for(int k=first;k<last;++k)
            {
                const auto a=2.*std::numbers::pi*i*k/4096.;
                filters[k-first].x[i]=float(w*std::cos(a));
                filters[k-first].y[i]=float(w*std::sin(a));
            }
        }
    }
    void analyse(Beat& b) const
    {
        for(int k=first;k<last;++k)
        {
            auto& band=b.spectrum[k];
            band.x=inner(b.sound.data(),filters[k-first].x.data(),samples);
            band.y=inner(b.sound.data(),filters[k-first].y.data(),samples);
            band.amp=std::hypot(band.x,band.y);
            b.strongest=std::max(b.strongest,band.amp);
        }
    }
};

struct Resonance
{
    int bin=0,independent=0;
    float score=0,reference=0;
    std::vector<int> times;
    double hz() const {return bin*rate/4096.;}
};

inline std::vector<Resonance> identify(const std::vector<Beat>& beats,float peak)
{
    std::vector<Resonance> matches;
    for(int k=19;k<66;++k)
    {
        float x=0,y=0;
        Slice shape{};
        std::vector<float> levels;
        for(auto& b:beats)
        {
            auto& band=b.spectrum[k];
            if(b.residual<.275f*peak || b.residual<.42f*b.level ||
               band.amp<.093f*peak || band.amp<.67f*b.strongest)continue;
            const float amount=1.f/b.residual;
            for(int i=0;i<samples;++i)shape[i]+=b.sound[i]*amount;
            x+=band.x/band.amp;
            y+=band.y/band.amp;
            levels.push_back(band.amp);
        }
        if(levels.size()<8 || levels.size()<.012*beats.size())continue;
        const auto coherence=norm(shape)/levels.size(),phase=std::hypot(x,y);
        if(coherence<.57f || phase<.63f*levels.size())continue;
        Resonance r;
        r.bin=k;
        r.reference=median(levels);
        r.score=std::accumulate(levels.begin(),levels.end(),0.f)*coherence*phase/levels.size();
        for(int i=0;i<int(beats.size());++i)
        {
            const auto& b=beats[i];
            const auto& band=b.spectrum[k];
            if(band.amp<std::max(.34f*r.reference,.056f*peak) || band.amp<.115f*b.residual ||
               x*band.x+y*band.y<.76f*phase*band.amp)continue;
            r.times.push_back(i);
            if(!b.attacks)++r.independent;
        }
        if(r.times.size()>=12)matches.push_back(std::move(r));
    }
    std::stable_sort(matches.begin(),matches.end(),[](const auto& a,const auto& b){return a.score>b.score;});
    std::vector<Resonance> result;
    for(auto& r:matches)
    {
        bool duplicate=false;
        for(auto& prior:result)
        {
            if(std::abs(prior.bin-r.bin)<std::max(7.,.22*r.bin)){duplicate=true;break;}
            size_t shared=0;
            for(auto t:r.times)
                if(std::binary_search(prior.times.begin(),prior.times.end(),t))++shared;
            if(shared>.84*std::min(prior.times.size(),r.times.size())){duplicate=true;break;}
        }
        if(duplicate)continue;
        result.push_back(std::move(r));
        if(result.size()==3)break;
    }
    return result;
}

inline Line candidate(const std::vector<float>& wave,const Pulse& pulse,const Line& kit)
{
    if(pulse.count<96 || pulse.count>20000 || pulse.support<.22 || !kit.drums ||
       wave.size()<samples || !kit.voicing.empty() || kit.waveformFit>.45f)return {};
    std::vector<Beat> beats(size_t(pulse.count));
    for(auto& hit:kit.notes)
    {
        if(hit.key!=0 && hit.key!=2)continue;
        const int at=pulse.nearest(hit.start);
        if(at>=0 && at<pulse.count && std::abs(pulse.time(at)-hit.start)<34.)
            beats[at].attacks|=hit.key==0?1:2;
    }
    for(int bit:{1,2})
        if(std::count_if(beats.begin(),beats.end(),[&](auto& b){return (b.attacks&bit)!=0;})<16)return {};
    std::vector<float> levels;
    {
        auto filtered=wave;
        filter(filtered,40,true);
        filter(filtered,450,false);
        for(int i=0;i<pulse.count;++i)
        {
            auto& b=beats[i];
            const auto start=std::clamp(int(std::round((pulse.time(i)+2.)*rate/1000.)),0,int(wave.size())-samples);
            std::copy_n(filtered.data()+start,samples,b.sound.data());
            b.level=norm(b.sound);
            levels.push_back(b.level);
        }
    }
    const float peak=scaleAt(levels,.91);
    if(peak<.0001f)return {};
    subtract(beats,1);
    subtract(beats,2);
    static const Bank bank;
    for(auto& b:beats)
    {
        b.residual=norm(b.sound);
        if(b.residual>.22f*peak)bank.analyse(b);
    }
    auto tones=identify(beats,peak);
    auto kind=[](const Resonance& t){return t.hz()<111.?6:t.hz()<170.?7:8;};
    // Keep the strongest member of a register. Two adjacent peaks can
    // be the attack and ringing tone of the very same drum.
    std::array<bool,3> used{};
    std::erase_if(tones,[&](const Resonance& tone){
        auto& seen=used[kind(tone)-6];
        if(seen)return true;
        seen=true;
        return false;
    });
    // One strong series alone is easily the pitched tail of an 808.
    // Require two distinct resonances with their own independent attacks.
    if(std::count_if(tones.begin(),tones.end(),[](auto& t){
        return t.independent>=8 && t.independent>=.21*t.times.size();
    })<2)return {};
    auto out=kit;
    out.resonantFills=true;
    std::vector<bool> filled(beats.size());
    for(auto& t:tones)for(auto slot:t.times)filled[slot]=true;
    // Keep independently supported cymbals. Replace low percussion at
    // the identified positions instead of playing the fill twice.
    std::erase_if(out.notes,[&](const auto& hit){
        if((hit.key<6 || hit.key>8) && hit.key!=15)return false;
        const int pos=pulse.nearest(hit.start);
        return pos>=0 && pos<pulse.count && filled[pos] && std::abs(pulse.time(pos)-hit.start)<43.;
    });
    const int duration=int(wave.size()/(rate/1000));
    for(auto& tone:tones)
    {
        for(int at:tone.times)
        {
            auto& band=beats[at].spectrum[tone.bin];
            auto& hit=out.notes.emplace_back();
            hit.start=std::max(0,int(std::round(pulse.time(at))));
            hit.end=std::min(duration,hit.start+138);
            hit.key=kind(tone);
            hit.strength=std::clamp(band.amp/(.32f*peak),.22f,1.f);
            hit.velocity=std::round(110.f*std::sqrt(hit.strength));
            hit.confidence=hit.onset=.88f;
            hit.level=band.amp;
            ++out.recovered;
        }
    }
    std::stable_sort(out.notes.begin(),out.notes.end(),[](const auto& a,const auto& b){return a.start<b.start;});
    return out;
}
} // namespace toms
} // namespace aims::rebuild::performance::recurrence
