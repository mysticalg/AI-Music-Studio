#pragma once
#include "RecurringVoices.h"
#include <juce_dsp/juce_dsp.h>

// A strummed part and a keyboard can play nearly the same notes through
// different stereo paths. Look for a second set of attacks at one common
// time, against the real sound of each plausible preset. Require evidence
// both in several chords and on different keys before splitting a part.
namespace aims::rebuild::performance::comping
{
using presets::Patch;
using repetition::clip;
using Candidate=std::shared_ptr<Line>;
using Keys=std::array<float,128>;
struct Chord
{
    int time=0;
    std::vector<const Played*> notes;
    Keys prior{};
};
struct Proposal
{
    const Patch* patch=nullptr;
    float support=0;
    int count=0;
};
struct Guide
{
    std::vector<Chord> chords;
    std::vector<int> keys;
    std::vector<Proposal> candidates;
    const Patch* strum=nullptr;
    float strumFit=0;
    int duration=0;
    Keys mass{};

    Guide(const Line& source,const Selection& options)
    {
        if(!options.survey || !options.original || !options.audition || !options.harmony ||
           options.solo || options.instrument>=0 || options.requested.program>=0 ||
           !source.stem.starts_with("other") || source.family!=guitar || source.notes.size()<19 ||
           !source.bends.empty() || source.fingerprint.custom || !source.voicing.empty())return;
        std::vector<int> gates;
        for(auto& n:source.notes)
        {
            if(chords.empty() || n.start-chords.back().time>64)
                chords.push_back(Chord{n.start,{},{}});
            auto& a=chords.back();
            a.notes.push_back(&n);
            for(int offset:{0,-12,12,-24})
            {
                const auto key=n.key+offset;
                if(key<38 || key>86)continue;
                const auto v=offset==0 ? 1.f:offset==-12 ? .62f:offset==12 ? .28f:.25f;
                a.prior[size_t(key)]=std::max(a.prior[size_t(key)],v);
            }
            gates.push_back(n.end-n.start);
        }
        if(chords.size()<9 || std::count_if(chords.begin(),chords.end(),[](auto& a){return a.notes.size()>=2;})
                <std::max(5,int(chords.size()/3)))return;
        std::sort(gates.begin(),gates.end());
        duration=gates[gates.size()/2];
        if(duration>465)return;
        for(auto& ch:chords)
            for(int k=38;k<=86;++k)mass[size_t(k)]+=ch.prior[size_t(k)];
        const auto peak=*std::max_element(mass.begin(),mass.end());
        if(peak<2.7f)return;
        for(int k=38;k<=86;++k)
            if(mass[size_t(k)]>.017f*peak)keys.push_back(k);
        if(keys.size()<4)return;
        if(keys.size()>29)
        {
            std::stable_sort(keys.begin(),keys.end(),[&](int a,int b){return mass[size_t(a)]>mass[size_t(b)];});
            keys.resize(29);
            std::sort(keys.begin(),keys.end());
        }
        for(auto& patch:options.survey->patches)
        {
            const auto family=programFamily(patch.match.program);
            if(!isKeyboard(family) && family!=sampler && family!=guitar)continue;
            if(patch.match.recipe && !options.autoInserts)continue;
            if(patch.notes.size()<4 || patch.match.support<.32f)continue;
            size_t pos=0;
            float votes=0;
            int hits=0;
            Keys distinct{};
            for(auto& attack:patch.notes)
            {
                const auto ms=(attack.sample+8)/16;
                while(pos<chords.size() && chords[pos].time<ms-67)++pos;
                if(pos>=chords.size())break;
                if(chords[pos].time>ms+58)continue;
                const auto key=size_t(attack.key);
                const auto prior=chords[pos].prior[key];
                if(prior<.25f && mass[key]<.045f*peak)continue;
                const auto vote=(.17f+.83f*prior)*std::sqrt(attack.support);
                votes+=vote;
                distinct[key]+=vote;
                ++hits;
            }
            const auto variety=std::count_if(distinct.begin(),distinct.end(),[](float v){return v>.08f;});
            if(hits<3 || variety<2 || votes<.85f)continue;
            const auto strength=votes*std::sqrt(float(hits)/patch.notes.size());
            if(family==guitar)
            {
                if(strength>strumFit){strumFit=strength;strum=&patch;}
            }
            else candidates.push_back({&patch,strength,hits});
        }
        // Try both the standard program and a configured FX rack. A
        // quieter custom patch may only be evident at a few attacks.
        std::stable_sort(candidates.begin(),candidates.end(),[](auto& a,auto& b){
            return a.support>b.support;
        });
        std::array<int,machine> tried{};
        int recipes=0,standard=0;
        std::erase_if(candidates,[&](auto& item){
            auto& patch=*item.patch;
            if(patch.match.recipe)return ++recipes>4;
            if(++tried[size_t(programFamily(patch.match.program))]>2)return true;
            return ++standard>5;
        });
    }
    Line probes(const Patch& patch)const
    {
        Line test;
        test.program=patch.match.program;
        test.family=programFamily(test.program);
        if(patch.match.recipe)test.parameters=patch.match.recipe->settings;
        else test.parameters=programControls(test.program);
        for(int k:keys)
        {
            Played n;
            n.key=k;
            n.velocity=109;
            n.start=48+int(test.notes.size())*438;
            n.end=n.start+61;
            test.notes.push_back(n);
        }
        return test;
    }
};

struct Match
{
    int at=0;
    float weight=0,contrast=0;
    Keys amplitudes{};
    std::array<float,3> direction{};
};
struct Cluster
{
    const Patch* patch=nullptr;
    std::vector<Match> events;
    float power=0,contrast=0,axis=0,rank=0,density=0;
    int high=0;
};

// Align the measured attacks on a sub-millisecond grid. Reward several
// distinct notes arriving at the same instant over a single loud peak.
class Listener
{
    static constexpr int order=12,length=1<<order,stop=int(length*.455f);
    static constexpr int radius=900,lead=radius+445,gate=1040;
    using Complex=std::complex<float>;
    using Spectrum=std::array<Complex,stop>;
    using Response=std::array<float,radius*2>;
    juce::dsp::FFT fft{order};
    std::vector<float> data=std::vector<float>(length*2);
    std::array<float,length> window{};
    std::vector<Spectrum> reference;
    std::vector<Response> matrix;
    const Signal& input;

    void scale(Spectrum& output,float power)
    {
        fft.performRealOnlyForwardTransform(data.data(),true);
        std::array<float,stop+1> sums{};
        float peak=0;
        for(int k=15;k<stop;++k)
        {
            output[k]={data[2*k],data[2*k+1]};
            const float e=std::norm(output[k]);
            sums[k+1]=sums[k]+e;
            peak=std::max(peak,e);
        }
        const auto floor=std::max(1.e-15f,2.25e-6f*peak);
        double total=0;
        for(int k=15;k<stop;++k)
        {
            const auto v=sums[std::min(stop,k+11)]-sums[std::max(0,k-10)];
            output[k]*=std::pow(floor+std::max(0.f,v)/21.f,-.5f*power);
            total+=std::norm(output[k]);
        }
        const float gain=1.f/float(std::sqrt(total)+1.e-10);
        for(int k=15;k<stop;++k)output[k]*=gain;
    }

    void align(const Spectrum& source,const Spectrum& test,Response& result)
    {
        std::fill(data.begin(),data.end(),0.f);
        float mass=0,variance=0;
        for(int k=15;k<stop;++k)
        {
            auto v=source[k]*std::conj(test[k]);
            data[k*2]=v.real(); data[k*2+1]=v.imag();
            const auto e=std::norm(v);
            variance+=e; mass+=std::sqrt(e);
        }
        fft.performRealOnlyInverseTransform(data.data());
        const float amplitude=std::pow(.5f*variance+1.e-15f,-.29f)*std::pow(mass+1.e-8f,-.32f);
        for(int i=0;i<int(result.size());++i)
        {
            const float v=data[size_t(lead-radius+i)];
            result[size_t(i)]=v>0 ? amplitude*std::pow(v*length*.5f,1.4f):0.f;
        }
    }

public:
    explicit Listener(const Signal& pcm):input(pcm)
    {
        for(int i=0;i<length;++i)
        {
            const float r=std::min(1.f,std::min(i,length-1-i)/(.11f*(length-1)));
            window[i]=.5f-.5f*std::cos(juce::MathConstants<float>::pi*r);
        }
    }
    bool prepare(const Line& notes,const std::vector<float>& audio)
    {
        reference.resize(notes.notes.size());
        matrix.resize(notes.notes.size());
        for(size_t j=0;j<notes.notes.size();++j)
        {
            const size_t offset=size_t(notes.notes[j].start)*16;
            if(offset+gate>audio.size())return false;
            std::fill(data.begin(),data.end(),0.f);
            for(int k=0;k<gate;++k)
                data[size_t(k)]=audio[offset+k]*std::min(1.f,(gate-1-k)/148.f);
            scale(reference[j],.4f);
        }
        return true;
    }
    Match hear(const Guide& guide,const Chord& ch)
    {
        Match result;
        const bool stereo=input.side.size()==input.mid.size();
        const float high=*std::max_element(guide.mass.begin(),guide.mass.end());
        for(int view=0;view<(stereo?3:1);++view)
        {
            const float change=view==1?3.f:-3.f;
            const int start=ch.time*16-lead;
            for(int j=0;j<length;++j)
            {
                const auto i=size_t(start+j);
                data[size_t(j)]=i<input.mid.size() ?
                    (input.mid[i]+(view?change*input.side[i]:0.f))*window[size_t(j)]:0.f;
            }
            Spectrum source{};
            scale(source,.77f);
            struct Best
            {
                std::array<float,4> slots{};
                void contribute(float x)
                {
                    if(x<=slots.back())return;
                    int j=3;
                    while(j>0 && x>slots[j-1]){slots[j]=slots[j-1];--j;}
                    slots[j]=x;
                }
                float total() const {return slots[0]*.55f+slots[1]+slots[2]+slots[3];}
            };
            std::array<Best,radius*2> at{};
            for(size_t i=0;i<guide.keys.size();++i)
            {
                auto& values=matrix[i];
                align(source,reference[i],values);
                const auto k=size_t(guide.keys[i]);
                const float prior=.65f+ch.prior[k]+.31f*std::sqrt(guide.mass[k]/high);
                for(int j=3;j<int(values.size())-3;++j)
                {
                    auto* first=values.data()+j-3;
                    const float a=*std::max_element(first,first+7);
                    at[size_t(j)].contribute(a>.06f ? std::pow(a,1.65f)*prior:0.f);
                }
            }
            float peak=0,total=0,power=0;
            size_t when=3;
            for(size_t i=3;i+3<at.size();++i)
            {
                const float v=at[i].total();
                if(v>peak){when=i;peak=v;}
                total+=v;
                power+=v*v;
            }
            const auto mean=total/float(at.size()-6);
            const auto contrast=(peak-mean)/(.001f+std::sqrt(std::max(0.f,power/float(at.size()-6)-mean*mean)));
            result.direction[size_t(view)]=peak;
            if(peak<=result.weight)continue;
            result.weight=peak;
            result.contrast=contrast;
            result.at=ch.time*16+int(when)-radius;
            for(size_t i=0;i<guide.keys.size();++i)
            {
                const auto first=matrix[i].begin()+when-3;
                result.amplitudes[size_t(guide.keys[i])]=*std::max_element(first,first+7);
            }
        }
        return result;
    }
    Cluster score(const Guide& guide,const Proposal& option)
    {
        Cluster c;
        c.patch=option.patch;
        const auto n=std::min<size_t>(guide.chords.size(),17);
        double centre=0,left=0,right=0;
        for(size_t i=0;i<n;++i)
        {
            auto event=hear(guide,guide.chords[i*guide.chords.size()/n]);
            c.power+=event.weight;
            c.contrast+=event.contrast;
            centre+=event.direction[0];
            left+=event.direction[1];right+=event.direction[2];
            const auto close=std::count_if(event.amplitudes.begin(),event.amplitudes.end(),
                [](float v){return v>.50f;});
            c.high+=close>=3;
            c.density+=std::min(4,int(close));
        }
        c.power/=n;c.contrast/=n;c.density/=n;
        c.axis=float((right-left)/(std::max({centre,left,right})+1.e-7));
        const auto evidence=clip(option.support/4.f);
        c.rank=c.power*(.4f+.6f*clip((c.contrast-3.2f)/2.6f))+.22f*evidence;
        return c;
    }
};

inline Candidate sound(const Patch& patch,float pan)
{
    auto t=std::make_shared<Line>();
    t->program=patch.match.program;
    t->family=programFamily(t->program);
    t->parameters=programControls(t->program);
    t->pan=pan;
    t->stem="mix";
    t->chords=true;
    if(auto* recipe=patch.match.recipe)
    {
        t->variant=recipe->name;
        t->presetInserts=recipe->effects;
        for(auto [k,v]:recipe->settings)t->parameters[k]=v;
    }
    return t;
}

inline Candidate transcribe(const Guide& guide,const Cluster& evidence,int length)
{
    auto& patch=*evidence.patch;
    const bool confident=evidence.contrast>6.4f;
    const auto pan=std::copysign(std::clamp(std::abs(evidence.axis)*.60f,.15f,.43f),evidence.axis);
    auto take=sound(patch,std::abs(evidence.axis)>.11f?pan:0.f);
    const auto& events=evidence.events;
    Keys active{};
    for(auto& m:events)
        for(int k:guide.keys)active[size_t(k)]+=m.amplitudes[size_t(k)]>.52f;
    const int limit=std::clamp(guide.duration,72,confident?133:245);
    int count=0;
    for(size_t i=0;i<guide.chords.size();++i)
    {
        const auto& a=guide.chords[i];
        auto& h=events[i];
        if(h.weight<(confident?1.15f:2.15f) || h.contrast<(confident?4.4f:3.5f))continue;
        std::vector<std::pair<float,int>> keys;
        for(int key:guide.keys)
        {
            auto k=size_t(key);
            const auto v=h.amplitudes[k];
            const auto share=clip((active[k]-1.f)/(.16f*events.size()));
            const float amount=v+.114f*share+.085f*a.prior[k];
            if(amount>(confident?.64f:.96f))keys.emplace_back(amount,key);
        }
        if(keys.size()<2)continue;
        std::sort(keys.begin(),keys.end(),std::greater<>());
        if(keys.size()>5)keys.resize(5);
        auto when=std::max(0,(h.at+8)/16);
        if(when>=length-30 || (!take->notes.empty() && when-take->notes.back().start<52))continue;
        int end=std::min(length,when+limit);
        for(auto it=take->notes.rbegin();it!=take->notes.rend() && it->end>when;++it)it->end=when-3;
        for(auto [score,key]:keys)
        {
            Played n;
            n.key=key;
            n.start=when;
            n.end=end;
            n.velocity=std::clamp(float(std::round(60.+27*score)),62.f,115.f);
            n.confidence=clip(.37f+.38f*score);
            n.onset=score;
            take->notes.push_back(n);
        }
        ++count;
    }
    if(count<6 || count<.34f*events.size())return {};
    take->responseVotes=take->aligned=count;
    take->confidence=take->responseSupport=clip(.57f+.34f*count/events.size());
    take->recovered=int(take->notes.size());
    take->choices.push_back({take->program,take->confidence});
    return take;
}

// Render just the likely keys at the same velocity and articulation.
// A short screening pass bounds the number of whole-song searches.
template<class Render,class Check>
inline std::pair<Candidate,Candidate> split(const Line& original,const Selection& options,
                                             Render render,Check check)
{
    Guide guide(original,options);
    if(guide.candidates.empty())return {};
    const auto& pcm=*options.original;
    Listener reader(pcm);
    Cluster best;
    std::vector<float> selected;
    for(auto& proposal:guide.candidates)
    {
        check();
        auto& patch=*proposal.patch;
        auto notes=guide.probes(patch);
        auto probeAudio=render(notes,patch);
        if(!reader.prepare(notes,probeAudio))continue;
        auto c=reader.score(guide,proposal);
        const bool strong=c.contrast>6.35f && c.power>1.62f && c.high>=3;
        const bool stereo=guide.strumFit>2.2f && std::abs(c.axis)>.12f &&
                          c.contrast>4.28f && c.power>2.8f && c.density>2.5f;
        if((strong || stereo) && c.rank>best.rank)
        {
            best=c;
            selected=std::move(probeAudio);
        }
    }
    if(!best.patch || !reader.prepare(guide.probes(*best.patch),selected))return {};
    // On very long performances avoid assigning a single set of key
    // responses to distant sections that may have different instruments.
    if(guide.chords.size()>2200)return {};
    for(size_t i=0;i<guide.chords.size();++i)
    {
        if(!(i%12))check();
        best.events.push_back(reader.hear(guide,guide.chords[i]));
    }
    auto keys=transcribe(guide,best,int(pcm.mid.size()/16));
    if(!keys)return {};
    int shared=0;
    for(auto& n:original.notes)
        for(int d:{0,12,24})
            if(repetition::played(*keys,n.start,n.key-d)){++shared;break;}
    if(shared<.36f*original.notes.size())return {};
    auto strings=std::make_shared<Line>(original);
    if(guide.strum && guide.strumFit>1.8f)
    {
        auto patch=sound(*guide.strum,original.pan);
        strings->program=patch->program;
        strings->variant=patch->variant;
        strings->parameters=std::move(patch->parameters);
        strings->presetInserts=std::move(patch->presetInserts);
    }
    if(std::abs(keys->pan)>.12f && keys->pan*strings->pan>=0)
        strings->pan=-std::copysign(std::max(.13f,std::abs(strings->pan)),keys->pan);
    if(best.contrast>6.35f && best.power>1.62f && shared>.53f*original.notes.size())
    {
        // When both parts move together, let each attack of a quiet,
        // rapidly brushed chord retain the player's original direction.
        strings->notes.clear();
        size_t pos=0;
        for(size_t i=0;i<keys->notes.size();)
        {
            size_t end=i+1;
            while(end<keys->notes.size() && keys->notes[end].start==keys->notes[i].start)++end;
            const auto ms=keys->notes[i].start;
            while(pos<guide.chords.size() && guide.chords[pos].time<ms-60)++pos;
            if(pos==guide.chords.size() || guide.chords[pos].time>ms+60){i=end;continue;}
            std::vector<Played> chord(keys->notes.begin()+i,keys->notes.begin()+end);
            std::sort(chord.begin(),chord.end(),[](auto& a,auto& b){return a.key<b.key;});
            for(size_t k=0;k<chord.size();++k)
            {
                auto& n=chord[k];
                n.start=std::max(0,ms+int(k)*4-4);
                n.velocity=std::min(115.f,n.velocity+3.f);
                n.end=std::max(n.end,n.start+22);
                strings->notes.push_back(n);
            }
            i=end;
        }
        strings->motion.clear();
        strings->recovered=int(strings->notes.size());
    }
    strings->aligned=shared;
    strings->responseSupport=std::max(.54f,strings->responseSupport);
    strings->responseVotes=std::max(shared/3,strings->responseVotes);
    return {keys,strings};
}
} // namespace aims::rebuild::performance::comping
