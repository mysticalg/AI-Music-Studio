#include "PresetMatch.h"
#include "AnalysisThread.h"
#include "AttackWeights.h"
#include "DiscoveryWeights.h"
#include "MutagenStemWorker.h"
#include <juce_dsp/juce_dsp.h>

#include <algorithm>
#include <atomic>
#include <exception>
#include <array>
#include <cmath>
#include <complex>
#include <mutex>
#include <numeric>
#include <thread>

namespace aims::rebuild::performance::presets
{
namespace
{
constexpr int order=12, length=1<<order, lead=int(.213*length), cells=96;
constexpr int half=length/2;
struct Cell
{
    std::uint16_t bin=0;
    std::int8_t re=0,im=0;
};
static_assert(sizeof(Cell)==4);
struct Template
{
    int id=0,velocity=0;
    float norm=0;
    std::array<Cell,cells> samples;
    int gate=0;
};
using Set=std::vector<Template>;
struct Register
{
    const char* data=nullptr;
    int size=0, count=0;
    mutable std::once_flag seen;
    mutable Set notes;
    const Set& read()const
    {
        std::call_once(seen,[this]{
            if(!data || !size)return;
            juce::MemoryInputStream stream(data,size_t(size),false);
            juce::GZIPDecompressorInputStream input(stream);
            Set list;
            list.reserve(size_t(count));
            for(int j=0;j<count;++j)
            {
                Template t;
                t.id=input.readShort();
                t.velocity=input.readByte();
                input.readByte();
                if(input.read(t.samples.data(),int(sizeof(t.samples)))!=int(sizeof(t.samples)))return;
                float power=0;
                for(auto c:t.samples)
                {
                    if(c.bin>=half)return;
                    power+=c.re*c.re+c.im*c.im;
                }
                if(power<1)continue;
                t.norm=1.f/std::sqrt(power);
                list.push_back(std::move(t));
            }
            notes=std::move(list);
        });
        return notes;
    }
};

std::map<std::string,float> controls(const juce::var& data)
{
    std::map<std::string,float> result;
    if(auto* values=data.getDynamicObject())
        for(const auto& item:values->getProperties())
            result.emplace(item.name.toString().toStdString(),float(double(item.value)));
    return result;
}
struct Catalog
{
    int count=0;
    std::vector<Recipe> variations;
    std::array<Register,keys> registers;
    Catalog()
    {
        juce::MemoryInputStream in(MutagenStemWorker::Responses_mtg,MutagenStemWorker::Responses_mtgSize,false);
        if(in.readInt()!=0x31475250)return;
        const int first=in.readInt();
        if(first<1 || first>programCount() || in.readInt()!=cells)return;
        const int n=in.readInt();
        if(n<0 || n>2048)return;
        variations.resize(size_t(n));
        for(auto& item:variations)
        {
            int bytes=in.readInt();
            if(bytes<1 || bytes>in.getNumBytesRemaining())return;
            auto* p=static_cast<const char*>(in.getData())+in.getPosition();
            auto json=juce::JSON::parse(juce::String::fromUTF8(p,bytes));
            in.skipNextBytes(bytes);
            if(!json.isObject())return;
            const auto base=int(json["base"]);
            if(base<0 || base>=first || json["id"].toString()!=instrumentName(programFamily(base)))return;
            item.program=base;
            item.name=json["name"].toString().toStdString();
            item.settings=controls(json["settings"]);
            if(auto* list=json["fx"].getArray())
                for(auto& slot:*list)
                    item.effects.push_back({slot["id"].toString().toStdString(),controls(slot["values"])});
        }
        for(auto& reg:registers)
        {
            reg.count=in.readInt();
            reg.size=in.readInt();
            if(reg.count<0 || reg.count>8192 || reg.size<0 || reg.size>in.getNumBytesRemaining())return;
            reg.data=static_cast<const char*>(in.getData())+in.getPosition();
            in.skipNextBytes(reg.size);
        }
        count=first+n;
    }
    const Recipe* recipe(int id)const
    {
        const auto slot=id-count+int(variations.size());
        return slot>=0 && slot<int(variations.size()) ? &variations[size_t(slot)] : nullptr;
    }
    // The ensemble recogniser stores rack slots after its own frozen
    // program list. Resolve by slot so adding an acoustic program cannot
    // shift a preset vote to the adjacent instrument or effects chain.
    int rackSlot(int slot)const
    {
        return slot>=0 && slot<int(variations.size()) ? count-int(variations.size())+slot : -1;
    }
    int base(int id)const
    {
        if(auto* v=recipe(id))return v->program;
        return id;
    }
};

const Catalog& catalog()
{
    static const Catalog book;
    return book;
}

struct Match
{
    float score=0;
    int offset=0;
};
struct Reader
{
    juce::dsp::FFT fft{order};
    std::array<float,length> taper{};
    std::array<float,half+1> energy{},volume{};
    std::array<std::complex<float>,half+1> spectrum{};
    std::array<float,2*length> data{};
    explicit Reader()
    {
        const float edge=.195f*(length-1);
        for(int i=0;i<length;++i)
        {
            const float d=float(std::min(i,length-1-i));
            taper[size_t(i)]=d<edge?.5f-.5f*std::cos(juce::MathConstants<float>::pi*d/edge):1.f;
        }
    }
    // Local spectral whitening reduces the influence of other players
    // sharing the note. Retain phase: two instruments can have the same
    // fundamental and a similar spectral centroid, but quite different
    // phase relationships over the attack.
    bool analyse(const Signal& pcm,int sample)
    {
        const int base=sample-lead;
        if(base+length<0 || base>=int(pcm.mid.size()))return false;
        for(int j=0;j<length;++j)
        {
            const auto i=size_t(base+j);
            data[size_t(j)]=i<pcm.mid.size()?pcm.mid[i]*taper[size_t(j)]:0.f;
        }
        fft.performRealOnlyForwardTransform(data.data(),true);
        float peak=0;
        for(int j=0;j<=half;++j)
        {
            const auto i=size_t(j);
            auto& s=spectrum[i];
            s=j>0 && j<int(.456*length)?std::complex<float>{data[2*i],data[2*i+1]}:std::complex<float>{};
            energy[i]=std::norm(s);
            peak=std::max(peak,energy[i]);
        }
        if(peak<1.e-9f)return false;
        constexpr int radius=length/104/2;
        auto mirror=[](int k){return size_t(k<0?-k-1:k>half?2*half-k+1:k);};
        double mass=0,area=0;
        for(int k=-radius;k<radius;++k)area+=energy[mirror(k)];
        for(int j=0;j<=half;++j)
        {
            const auto i=size_t(j);
            area+=energy[mirror(j+radius)];
            const auto weight=std::pow(std::max(1.e-18f,4.e-6f*peak+float(area/(2*radius+1))),-.399f);
            spectrum[i]*=weight;
            mass+=std::norm(spectrum[i]);
            area-=energy[mirror(j-radius)];
        }
        const auto scale=1.f/std::sqrt(float(mass)+1.e-9f);
        for(size_t j=0;j<spectrum.size();++j)
        {
            spectrum[j]*=scale;
            volume[j]=std::abs(spectrum[j]);
        }
        return true;
    }

    float bound(const Template& test)const
    {
        float sum=0;
        for(auto c:test.samples)sum+=volume[c.bin]*std::sqrt(float(c.re*c.re+c.im*c.im));
        return sum*test.norm;
    }
    Match align(const Template& test,bool weighted=true)
    {
        std::fill(data.begin(),data.end(),0.f);
        for(auto c:test.samples)
        {
            const auto s=spectrum[c.bin];
            data[2*c.bin]=s.real()*c.re+s.imag()*c.im;
            data[2*c.bin+1]=s.imag()*c.re-s.real()*c.im;
        }
        fft.performRealOnlyInverseTransform(data.data());
        Match hit;
        const int search=weighted?lead:716;
        for(int i=-search;i<search;++i)
        {
            float a=data[size_t((i+length)%length)];
            if(a<=hit.score)continue;
            const float d=std::abs(float(i))/lead;
            if(weighted)a*=1.f-.21f*d*std::sqrt(d);
            if(a>hit.score)hit={a,i};
        }
        hit.score*=half*test.norm;
        return hit;
    }
};
struct Ballot
{
    static constexpr size_t capacity=20;
    std::array<Match,capacity> events{};
    std::array<const Template*,capacity> signatures{};
    float score=0;
    int wins=0,close=0;
    void summarise(int n)
    {
        std::array<float,capacity> values{};
        float average=0,squares=0;
        for(int i=0;i<n;++i)
        {
            const auto& e=events[size_t(i)];
            const auto s=values[size_t(i)]=e.score;
            average+=s;
            squares+=s*s;
            if(s>.144f && std::abs(e.offset)<176)++close;
        }
        std::sort(values.begin(),values.begin()+n);
        const auto p=.78f*(n-1);
        const auto a=int(p);
        const float robust=values[size_t(a)]+(values[size_t(std::min(a+1,n-1))]-values[size_t(a)])*(p-a);
        score=(.32f*average+squares)/n+.60f*robust;
    }
};

struct Candidate
{
    const Template* tone=nullptr;
    float score=0;
};
#include "AttackSearch.h"
#include "NoteProbes.h"
} // namespace

Survey listen(const Signal& s,const Report& report)
{
    return search(s,report);
}

std::vector<Attack> follow(const Signal& original,const Patch& patch,
                           const std::vector<Played>& probes,const std::vector<float>& rendered,
                           const Report& report)
{
    return probesFor(original,patch,probes,rendered,report);
}

// A resonant note can correlate strongly with a synthesizer playing a
// matching sine. For an isolated player, require a second measurement
// of the proposed instrumental role across the phrase.
static bool supportedSolo(const Line& line,int voice,const Selection& settings)
{
    if(line.family==voice)return true;
    if(!settings.solo || (!line.stem.empty() && line.stem!="melody"))return true;
    if(voice<0 || voice>=machine || line.family>=machine)return false;
    float mass=0,primary=0,proposed=0,repeated=0;
    for(const auto& e:line.notes)
    {
        if(e.proposal)continue;
        const auto w=.4f+.6f*e.confidence;
        const auto score=[&](int k){
            return .49f*e.ensemble.family[size_t(k)]+.24f*e.factory.family[size_t(k)]+.27f*e.family[size_t(k)];
        };
        const auto vote=score(voice);
        proposed+=w*vote;
        primary+=w*score(line.family);
        mass+=w;
        if(vote>.13f)repeated+=w;
    }
    return mass>1.1f && proposed>mass*.14f && repeated>mass*.325f && proposed>.47f*primary;
}

static ResponseMatch inspect(const Signal& pcm,const Line& line,const Selection& settings,const Report& report)
{
    if(line.drums || line.notes.empty() || settings.requested.program>=0 || line.fingerprint.custom ||
       !line.voicing.empty() || !settings.audition || line.stem=="vocals")return {};
    const auto& book=catalog();
    if(!book.count)return {};
    // Use short, well separated groups of clean attacks across the song.
    // Cap work on very long arrangements independently of the note count.
    const auto& notes=line.notes;
    const size_t n=std::min(Ballot::capacity,notes.size());
    std::vector<Ballot> votes(size_t(book.count));
    auto reader=std::make_unique<Reader>();
    std::vector<Candidate> possible;
    std::array<const Played*,Ballot::capacity> observed{};
    int count=0;
    for(size_t step=0;step<n;++step)
    {
        if(report)report(double(step)/n);
        const Played* selected=nullptr;
        float best=-1;
        for(size_t i=step*notes.size()/n;i<(step+1)*notes.size()/n;++i)
        {
            auto& e=notes[i];
            if(e.key<firstKey || e.key>=firstKey+keys || e.end-e.start<35)continue;
            const auto weight=e.onset+.65f*e.confidence+.32f*e.clarity+.17f*std::min(1.f,(e.end-e.start)/162.f);
            if(weight>best){best=weight;selected=&e;}
        }
        if(!selected)continue;
        const auto& entries=book.registers[size_t(selected->key-firstKey)].read();
        if(entries.empty() || !reader->analyse(pcm,selected->start*16))continue;
        observed[size_t(count)]=selected;
        possible.clear();
        for(const auto& t:entries)
        {
            if(t.id<0 || t.id>=book.count)continue;
            if(settings.instrument>=0 && programFamily(book.base(t.id))!=settings.instrument)continue;
            const auto bound=reader->bound(t);
            if(bound>.094f)possible.push_back({&t,bound});
        }
        const auto end=possible.begin()+std::min<size_t>(96,possible.size());
        std::partial_sort(possible.begin(),end,possible.end(),[](auto& a,auto& b){return a.score>b.score;});
        int winner=-1;
        float high=.12f;
        for(auto it=possible.begin();it!=end;++it)
        {
            if(it->score<.75f*high)break;
            const auto& t=*it->tone;
            auto& entry=votes[size_t(t.id)].events[size_t(count)];
            if(it->score<entry.score)continue;
            const auto m=reader->align(t);
            if(m.score<=entry.score)continue;
            entry=m;
            votes[size_t(t.id)].signatures[size_t(count)]=&t;
            if(m.score>high){high=m.score;winner=t.id;}
        }
        if(winner>=0)++votes[size_t(winner)].wins;
        ++count;
    }
    if(!count)return {};
    for(auto& item:votes)item.summarise(count);
    auto best=std::max_element(votes.begin(),votes.end(),[](auto& a,auto& b){return a.score<b.score;});
    const auto index=int(best-votes.begin());
    const auto program=book.base(index);
    const auto family=programFamily(program);
    const auto related=sourceGroup(family)==sourceGroup(line.family);
    const auto alternateWind=isWind(family) && isWind(line.family);
    const auto* recipe=book.recipe(index);
    float alternative=0;
    for(int i=0;i<book.count;++i)
        if(i!=index && (related || programFamily(book.base(i))!=family))
            alternative=std::max(alternative,votes[size_t(i)].score);
    const auto margin=best->score-alternative;
    const auto share=float(best->wins)/count;
    const auto support=std::clamp(.48f*share+2.f*margin+.78f*best->score+.16f*best->close/count,0.f,1.f);
    // A slowly sounding pad under piano can pick up its note attacks.
    // Require distinct, repeated matches to change the instrumental role.
    if(count<3 && (best->score<.57f || share<.65f || margin<.075f))return {};
    if(best->wins<std::min(3,count) || share<.23f || support<.41f || best->score<.184f)return {};
    if(!related && !alternateWind)
    {
        const bool point=recipe && share>.43f && margin>.023f && count>=6;
        if(!point && (best->score<.34f || margin<.064f || share<.49f || count<5))return {};
        if(settings.guided && !point && (line.chords || line.confidence>.78f))return {};
    }
    if(!related && alternateWind && (margin<.021f || share<.36f))return {};
    if(settings.solo && (line.stem.empty() || line.stem=="melody" || settings.field) &&
       (family!=line.family || recipe || (family==mallets && line.fingerprint.partials[1]>.93f &&
        line.fingerprint.partials[2]+line.fingerprint.partials[3]<.09f)))
    {
        if(!supportedSolo(line,family,settings))return {};
        // Optimising the delay of a single sustained sine can produce a
        // near-perfect correlation against an unrelated patch. Require
        // several independently aligned attacks, including quieter
        // overtones, before replacing a soloist or loading a full rack.
        attacks::Detail detail;
        int verified=0;
        for(int j=0;j<count;++j)
        {
            auto* tone=best->signatures[size_t(j)];
            if(!tone)continue;
            const auto* e=observed[size_t(j)];
            const auto& event=best->events[size_t(j)];
            if(event.score<.165f || std::abs(event.offset)>572)continue;
            const attacks::Descriptor probe(*tone,e->key);
            float phase=0;
            const auto q=detail.estimate(*reader,probe,pcm,e->start*16+event.offset,nullptr,&phase);
            if(q>.45f && phase>.46f && probe.spread<.155f)++verified;
        }
        if(verified<std::min(3,count) || verified<count*.18f)return {};
        if(family==mallets && line.fingerprint.partials[1]>.93f &&
           line.fingerprint.partials[2]+line.fingerprint.partials[3]<.09f &&
           (verified*2<count || best->wins*2<count))return {};
    }
    return {program,best->wins,count,support,best->score,recipe};
}

ResponseMatch processed(const Line& line,const Selection& settings)
{
    if(line.drums || !settings.autoInserts || !settings.audition || line.notes.size()<3 ||
       settings.requested.program>=0 || line.fingerprint.custom || !line.voicing.empty() ||
       line.stem=="vocals")return {};
    const auto& book=catalog();
    if(!book.count)return {};
    struct Score {float mass=0;int hits=0;};
    std::vector<Score> evidence(size_t(book.count));
    float weight=0;
    for(auto& e:line.notes)
    {
        const float w=.35f+.65f*e.confidence;
        weight+=w;
        for(const auto& vote:e.ensemble.variations)
        {
            const auto id=book.rackSlot(vote.program);
            if(vote.weight<.015f || id<0)continue;
            const auto* choice=book.recipe(id);
            if(!choice)continue;
            const auto voice=programFamily(choice->program);
            if(settings.instrument>=0 && settings.instrument!=voice)continue;
            auto& heard=evidence[size_t(id)];
            heard.mass+=w*std::sqrt(vote.weight)*(.4f+.6f*e.ensemble.family[size_t(voice)]);
            if(vote.weight>.105f)++heard.hits;
        }
    }
    const auto best=std::max_element(evidence.begin(),evidence.end(),
        [](const Score& a,const Score& b){return a.mass<b.mass;});
    if(best->hits<3 || best->mass<weight*.093f)return {};
    const auto* choice=book.recipe(int(best-evidence.begin()));
    if(!choice)return {};
    const auto voice=programFamily(choice->program);
    if(!supportedSolo(line,voice,settings))return {};
    // The harmony often doubles the low line. A processed patch vote
    // alone cannot displace an identified bass player in a stem. A
    // phase-coherent probe in recognise() can still propose a synth.
    if((line.stem=="bass" || line.traced) && isBass(line.family) && !isBass(voice))return {};
    const bool same=sourceGroup(voice)==sourceGroup(line.family) ||
        (isBass(voice) && isBass(line.family)) || (voice>=bassSynth && voice<=virus &&
                                                 line.family>=bassSynth && line.family<=virus);
    const auto density=float(best->hits)/float(line.notes.size());
    const auto score=best->mass/std::max(.001f,weight);
    if(!same && (density<.41f || score<.242f || best->hits<5))return {};
    if(density<.14f)return {};
    const auto support=std::min(.87f,score*1.11f+.28f*density);
    return {choice->program,best->hits,int(line.notes.size()),support,score,choice};
}

ResponseMatch recognise(const Signal& pcm,const Line& line,const Selection& settings,const Report& report)
{
    if(line.drums)return {};
    size_t movements=0;
    for(const auto& n:line.notes)movements+=n.crossings.size();
    if(movements<4)return inspect(pcm,line,settings,report);
    const auto primary=inspect(pcm,line,settings,[&](double p){if(report)report(.5*p);});
    if(primary.support>.84f && primary.hits>=4)return primary;
    // Pitch-wheel reconstruction combines semitone detections to avoid
    // retriggers. Their local pitch and timing are still useful evidence
    // for a distinctive waveform, including during the middle of a bend.
    auto view=line;
    view.notes.clear();
    view.notes.reserve(movements+line.notes.size());
    for(const auto& e:line.notes)
    {
        if(e.crossings.empty()){view.notes.push_back(e);continue;}
        for(const auto& c:e.crossings)
        {
            auto& n=view.notes.emplace_back();
            n.key=c.key;n.start=c.start;n.end=c.end;
            n.onset=c.onset;n.confidence=c.confidence;n.clarity=c.clarity;
        }
    }
    const auto trajectory=inspect(pcm,view,settings,[&](double p){if(report)report(.5+.5*p);});
    if(trajectory.hits>=4 && trajectory.support>primary.support+.04f)return trajectory;
    return primary;
}
} // namespace aims::rebuild::performance::presets
