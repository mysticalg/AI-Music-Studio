#include "DrumResponses.h"
#include "AnalysisKernels.h"
#include "MutagenStemWorker.h"
#include "PersonalPads.h"
#include <juce_dsp/juce_dsp.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>
#include <numbers>
#include <set>

// Matched-filter bank of individual hits played through tuned factory
// instruments and their insert chains. Survey a bounded number of attacks
// first. Only corroborated filters are applied over the entire recording.
namespace aims::rebuild::performance::strokes
{
namespace
{
constexpr int order=11,n=1<<order,span=1152,stride=n-span,bins=922,lead=64;
constexpr float tau=2.f*std::numbers::pi_v<float>;
using Block=std::array<float,n*2>;
using Spectrum=std::array<float,2*bins>;
using Levels=std::array<float,bins>;
float clip(float x){return std::clamp(x,0.f,1.f);}

struct Response
{
    int patch=0,key=0,velocity=0;
    Spectrum filter{};
    Levels power{};
    std::array<float,span> attack{};
    void normalise(float peak)
    {
        float sum=0,maximum=0;
        for(size_t j=0;j<bins;++j)
        {
            auto a=filter[2*j],b=filter[2*j+1];
            const auto s=a*a+b*b;
            sum+=s;
            power[j]=std::sqrt(s);
            maximum=std::max(power[j],maximum);
        }
        const auto scale=1.f/std::sqrt(std::max(sum,1.e-15f));
        // Undo the spectral weighting for the amplitude estimate.
        for(size_t j=0;j<bins;++j)
        {
            auto partial=power[j]/std::max(maximum,1.e-8f);
            auto value=partial;
            for(int k=0;k<3;++k)value=partial*std::pow((value+.013f)/1.013f,.35f);
            power[j]*=scale*peak*value;
        }
        for(auto& f:filter)f*=scale;
    }
    void restore(juce::dsp::FFT& fft)
    {
        // Undo the whitening to check the body independently of the
        // transient. This rejects a shared click on unrelated instruments.
        Block u{};
        for(size_t j=0;j<bins;++j)
        {
            const auto a=filter[j*2],b=filter[j*2+1];
            const auto ratio=power[j]/std::max(1.e-13f,a*a+b*b);
            u[j*2]=a*ratio;
            u[j*2+1]=b*ratio;
        }
        fft.performRealOnlyInverseTransform(u.data());
        std::copy_n(u.begin(),span,attack.begin());
    }
};

struct Library
{
    std::vector<Response> voices;
    std::vector<Line> kits;

    bool load()
    {
        juce::MemoryInputStream data(MutagenStemWorker::DrumResponses_mtg,
                                     size_t(MutagenStemWorker::DrumResponses_mtgSize),false);
        if(data.readInt()!=0x31444150)return false;
        const int count=data.readInt(),size=data.readInt();
        if(count<1 || count>512 || size<1 || size>4096 || data.readInt()!=bins)return false;
        auto read=[](const juce::var& values,auto& settings)
        {
            if(auto* params=values.getDynamicObject())
                for(auto& item:params->getProperties())
                    settings[item.name.toString().toStdString()]=float(double(item.value));
        };
        for(int i=0;i<count;++i)
        {
            const auto length=data.readInt();
            if(length<1 || length>data.getNumBytesRemaining())return false;
            const auto json=juce::JSON::parse(juce::String::fromUTF8(
                static_cast<const char*>(data.getData())+data.getPosition(),length));
            data.skipNextBytes(length);
            if(!json.isObject())return false;
            Line kit;
            kit.drums=true;
            kit.program=int(json["program"]);
            if(kit.program<0 || kit.program>=programCount() || programFamily(kit.program)!=pads)return false;
            kit.family=pads;
            kit.variant=json["name"].toString().toStdString();
            read(json["values"],kit.voicing);
            if(auto* inserts=json["fx"].getArray())
                for(auto& item:*inserts)
                {
                    auto& fx=kit.presetInserts.emplace_back();
                    fx.id=item["id"].toString().toStdString();
                    read(item["values"],fx.controls);
                }
            kits.push_back(std::move(kit));
        }
        voices.reserve(size_t(size));
        std::array<std::int8_t,2*bins> code;
        for(int i=0;i<size;++i)
        {
            auto& v=voices.emplace_back();
            v.patch=data.readShort();
            v.key=int(data.readByte());
            v.velocity=int(data.readByte());
            const auto peak=data.readFloat();
            if(v.patch<0 || v.patch>=count || v.key<36 || v.key>58 || v.velocity<1 || !(peak>0) ||
               data.read(code.data(),int(code.size()))!=int(code.size()))return false;
            for(size_t j=0;j<code.size();++j)v.filter[j]=float(code[j]);
            v.normalise(peak);
        }
        return true;
    }

    void add(const Line& probes,const std::vector<float>& audio)
    {
        juce::dsp::FFT fft(order);
        Block x;
        const int index=int(kits.size());
        for(const auto& e:probes.notes)
        {
            const int start=e.start*16-lead;
            if(start<0 || start+span>int(audio.size()) || e.padKey<36 || e.padKey>58)continue;
            x.fill(0);
            for(int j=56;j<span;++j)x[j]=audio[size_t(start+j)]*std::min(1.f,float(span-1-j)/127);
            fft.performRealOnlyForwardTransform(x.data(),true);
            x[0]=x[1]=0;
            Levels level;
            float peak=0;
            for(size_t i=0;i<bins;++i)
            {
                const auto a=x[2*i],b=x[2*i+1];
                level[i]=std::sqrt(a*a+b*b);
                peak=std::max(peak,level[i]);
            }
            if(peak<1.e-5f)continue;
            auto& v=voices.emplace_back();
            v.patch=index;
            v.key=e.padKey;
            v.velocity=int(e.velocity);
            for(size_t i=0;i<bins;++i)
            {
                const auto scale=std::pow(level[i]+peak*.013f,-.35f);
                v.filter[2*i]=x[2*i]*scale;
                v.filter[2*i+1]=x[2*i+1]*scale;
            }
            v.normalise(peak);
        }
        auto& line=kits.emplace_back(probes);
        line.notes.clear();
    }
};

struct Cue
{
    int sample=0,id=0;
    float strength=0,clarity=0,level=0,pan=0;
    float agreement=0;
};

float verify(const Response& v,const Signal& audio,const Cue& h)
{
    const auto start=h.sample-lead;
    const int begin=std::max(lead+76,2-start),end=std::min(1040,int(audio.mid.size())-start-2);
    if(end-begin<128)return .14f;
    auto sample=[&](int j)
    {
        const auto index=size_t(start+j);
        const auto mid=audio.mid[index];
        if(audio.side.empty())return mid;
        return mid-std::clamp(h.pan*3.f,-1.f,1.f)*audio.side[index];
    };
    float best=0;
    for(int dt:{-1,0,1})
    {
        float xx=0,xy=0,yy=0,dx=0,dxy=0,dy=0;
        auto prev=v.attack[begin-1];
        auto last=sample(begin-1+dt);
        for(int j=begin;j<end;++j)
        {
            const auto x=v.attack[j],y=sample(j+dt);
            const auto a=x-prev,b=y-last;
            xx+=x*x;xy+=x*y;yy+=y*y;
            dx+=a*a;dy+=b*b;dxy+=a*b;
            prev=x;last=y;
        }
        const auto body=xy/std::sqrt(xx*yy+1.e-14f);
        const auto edge=dxy/std::sqrt(dx*dy+1.e-14f);
        best=std::max(best,std::max(.65f*body,edge));
    }
    return best;
}

struct Window
{
    Spectrum spectrum{};
    Levels weight{};
    void load(juce::dsp::FFT& fft,const std::vector<float>& x,int at)
    {
        Block work{};
        for(int j=std::max(0,-at);j<std::min(n,int(x.size())-at);++j)
        {
            const auto ramp=std::min({1.f,.1f+j*(.9f/23),.1f+(n-1-j)*(.9f/47)});
            work[j]=ramp*x[size_t(at+j)];
        }
        fft.performRealOnlyForwardTransform(work.data(),true);
        work[0]=work[1]=0;
        float peak=0;
        for(size_t j=0;j<bins;++j)
        {
            const auto a=work[2*j],b=work[2*j+1];
            weight[j]=std::sqrt(a*a+b*b);
            peak=std::max(peak,weight[j]);
        }
        float sum=1.e-10f;
        for(size_t j=0;j<bins;++j)
        {
            const auto k=std::pow(weight[j]+.006f*peak+1.e-10f,-.91f);
            sum+=weight[j]*weight[j]*k*k;
            weight[j]=k;
        }
        const float norm=1.f/std::sqrt(sum);
        for(size_t j=0;j<bins;++j)
        {
            weight[j]*=norm;
            spectrum[2*j]=work[2*j]*weight[j];
            spectrum[2*j+1]=work[2*j+1]*weight[j];
        }
    }
};

struct Scanner
{
    juce::dsp::FFT fft{order};
    Window mid,side;
    Block work{};
    void detect(const Response& v,int id,int at,bool difference,bool survey,std::vector<Cue>& result)
    {
        const auto& x=(difference?side:mid).spectrum;
        float energy=0;
        for(size_t j=0;j<bins*2;j+=2)
        {
            const float a=v.filter[j],b=v.filter[j+1];
            const float r=x[j]*a+x[j+1]*b,i=x[j+1]*a-x[j]*b;
            work[j]=r;work[j+1]=i;
            energy+=r*r+i*i;
        }
        if(energy<1.e-11f)return;
        std::fill(work.begin()+bins*2,work.begin()+n+2,0.f);
        fft.performRealOnlyInverseTransform(work.data());
        int offset=0;
        float peak=0;
        for(int j=0;j<stride;++j)
        {
            const auto q=difference?std::abs(work[j]):work[j];
            if(q>peak){peak=q;offset=j;}
        }
        const auto div=std::sqrt(.5f*energy);
        if(peak*(n/2)<div*(survey?6.5f:4.39f))return;
        const auto a=work[(offset+n-1)%n],b=work[offset],c=work[offset+1];
        const auto fraction=std::clamp(.5f*(c-a)/(2.f*b-c-a+1.e-12f),-.5f,.5f);
        const auto angle=tau*(offset+fraction)/n;
        const auto cosine=std::cos(angle),sine=std::sin(angle);
        float re=1,im=0,common=0,lateral=0,axis=0,other=0;
        for(size_t j=0;j<bins;++j)
        {
            const auto k=2*j;
            const auto u=v.filter[k]*re+v.filter[k+1]*im;
            const auto w=v.filter[k+1]*re-v.filter[k]*im;
            common+=mid.spectrum[k]*u+mid.spectrum[k+1]*w;
            lateral+=side.spectrum[k]*u+side.spectrum[k+1]*w;
            axis+=mid.weight[j]*v.power[j];
            other+=side.weight[j]*v.power[j];
            const auto after=re*cosine-im*sine;
            im=im*cosine+re*sine;
            re=after;
        }
        const auto clarity=difference?std::abs(lateral):common;
        const auto z=clarity/div;
        if(common<.012f || z<(survey?7.f:4.74f) || clarity<.039f)return;
        const auto level=common/std::max(axis,1.e-8f);
        // Signal.side is half the left-minus-right amplitude.
        const auto pan=std::clamp(-lateral/std::max(1.e-8f,other*level),-1.f,1.f);
        const auto s=at+offset+lead+int(std::lround(fraction));
        result.push_back({s,id,z,clarity,level*v.velocity/104.f,pan});
    }
};

using List=std::vector<Cue>;
using Candidates=std::vector<List>;
Candidates search(const Signal& audio,Library& lib,const std::vector<int>& ids,
                  const std::vector<int>& offsets,bool survey,const Report& report)
{
    Candidates found(lib.voices.size());
    const auto count=int(offsets.size());
    AnalysisWorkers pool(count);
    if(!survey)
    {
        juce::dsp::FFT fft(order);
        for(auto id:ids)lib.voices[size_t(id)].restore(fft);
    }
    // The FFT belongs to a worker, never to the real-time audio callback.
    auto batch=survey?48:256;
    for(int start=0;start<count;start+=batch)
    {
        if(report)report(double(start)/count);
        const int length=std::min(batch,count-start);
        std::vector<List> outputs(size_t(length),List{});
        pool.each(length,[&](int slot){
            thread_local Scanner scanner;
            const auto offset=offsets[size_t(start+slot)];
            auto& result=outputs[size_t(slot)];
            scanner.mid.load(scanner.fft,audio.mid,offset);
            if(!audio.side.empty())scanner.side.load(scanner.fft,audio.side,offset);
            else scanner.side={};
            for(const int id:ids)
                scanner.detect(lib.voices[size_t(id)],id,offset,false,survey,result);
            if(!audio.side.empty())
                for(const int id:ids)
                    scanner.detect(lib.voices[size_t(id)],id,offset,true,survey,result);
        });
        for(const auto& frame:outputs)
            for(auto& hit:frame)
                if(hit.sample>=-96 && hit.sample<int(audio.mid.size())-32)
                {
                    auto& candidate=found[size_t(hit.id)].emplace_back(hit);
                    if(!survey)candidate.agreement=verify(lib.voices[size_t(hit.id)],audio,hit);
                }
    }
    for(auto& hits:found)
    {
        std::sort(hits.begin(),hits.end(),[](auto& a,auto& b){
            return a.sample!=b.sample?a.sample<b.sample:a.strength>b.strength;
        });
        size_t used=0;
        for(auto& h:hits)
        {
            if(!used || h.sample>hits[used-1].sample+372)hits[used++]=h;
            else if(h.strength>hits[used-1].strength)hits[used-1]=h;
        }
        hits.resize(used);
    }
    return found;
}

std::vector<int> discover(const Signal& audio,const Line& guide,Library& lib,const Report& report)
{
    std::vector<int> frames;
    const auto m=std::min<size_t>(128,guide.notes.size());
    for(size_t j=0;j<m;++j)
    {
        const int t=guide.notes[j*guide.notes.size()/m].start*16;
        if(frames.empty() || t>frames.back()+stride+lead)frames.push_back(t-lead-stride/2);
    }
    if(frames.empty())return {};
    std::vector<int> ids(lib.voices.size());
    std::iota(ids.begin(),ids.end(),0);
    const auto found=search(audio,lib,ids,frames,true,report);
    std::vector<float> keys(ids.size()),racks(lib.kits.size());
    for(size_t i=0;i<found.size();++i)
    {
        float best=0;
        for(auto& h:found[i])
        {
            const float clarity=clip((h.clarity-.039f)*11.f);
            const float amount=clip((h.strength-7.f)/4.7f)*clarity;
            keys[i]+=amount;
            best=std::max(best,amount);
        }
        keys[i]=best+.8f*std::sqrt(keys[i]);
        if(keys[i]>1.33f)racks[size_t(lib.voices[i].patch)]+=keys[i]-1.f;
    }
    auto weight=[&](int id){
        const auto k=size_t(id);
        return keys[k]+.82f*std::min(racks[size_t(lib.voices[k].patch)],4.f);
    };
    // One isolated tonal peak is inadequate evidence of a kit layer.
    if(*std::max_element(keys.begin(),keys.end())<1.89f)return {};
    std::erase_if(ids,[&](int i){return weight(i)<1.24f;});
    std::stable_sort(ids.begin(),ids.end(),[&](int a,int b){return weight(a)>weight(b);});
    if(ids.size()>96)ids.resize(96);
    return ids;
}

struct Part
{
    int patch=0,key=0;
    float confidence=0,threshold=0,peak=0,pan=0,high=0;
    List hits;
    void measure()
    {
        std::sort(hits.begin(),hits.end(),[](auto& a,auto& b){
            return a.sample!=b.sample?a.sample<b.sample:a.strength>b.strength;
        });
        size_t keep=0;
        for(auto& h:hits)
        {
            if(!keep || h.sample>hits[keep-1].sample+372)hits[keep++]=h;
            else if(h.strength>hits[keep-1].strength)hits[keep-1]=h;
        }
        hits.resize(keep);
        std::vector<float> values;
        std::array<float,5> strongest{};
        std::vector<float> amplitude;
        float evidence=0;
        for(auto& h:hits)
        {
            auto x=h.strength*clip(.52f+h.clarity*6.5f)*clip(.45f+3.45f*h.agreement);
            for(auto& value:strongest)if(x>value)std::swap(value,x);
            if(h.strength>=7.1f && h.clarity>.061f && h.agreement>.086f)
            {
                values.push_back(h.pan);
                amplitude.push_back(h.level);
                evidence+=clip((h.strength-7.3f)*.36f);
            }
        }
        if(amplitude.empty())return;
        std::sort(values.begin(),values.end());
        std::sort(amplitude.begin(),amplitude.end());
        peak=amplitude[size_t((amplitude.size()-1)*.87)];
        pan=values[values.size()/2];
        high=strongest[0];
        const auto strength=.65f*strongest[0]+.35f*strongest[1];
        confidence=clip((strength-7.f)/6.f)*.75f+.25f*clip(evidence/3.f);
        threshold=std::max(5.48f,6.61f-confidence*1.2f);
    }
};

std::vector<Part> select(const Library& lib,Candidates& matches)
{
    std::vector<Part> pieces;
    for(size_t i=0;i<matches.size();++i)
    {
        auto& entries=matches[i];
        if(entries.empty())continue;
        const auto& v=lib.voices[i];
        auto it=std::find_if(pieces.begin(),pieces.end(),[&](auto& p){
            return p.patch==v.patch && p.key==v.key;
        });
        if(it==pieces.end())
        {
            auto& p=pieces.emplace_back();
            p.patch=v.patch;p.key=v.key;
            p.hits=std::move(entries);
        }
        else it->hits.insert(it->hits.end(),entries.begin(),entries.end());
    }
    std::vector<float> weight(lib.kits.size());
    for(auto& p:pieces)
    {
        p.measure();
        if(p.confidence>.58f)weight[size_t(p.patch)]+=p.confidence;
    }
    // Require repeated attacks with independent spectral detail. Within
    // a well-established rack softer cymbals may have weaker evidence.
    for(auto& p:pieces)
    {
        const auto support=weight[size_t(p.patch)];
        if(p.confidence<.36f && (support<1.25f || p.confidence<.115f))
        {
            p.hits.clear();
            continue;
        }
        // For tight, panned strokes reject off-axis, quieter coincidences
        // more aggressively. A broad run of quiet hits with consistent
        // position and amplitude can survive a lower threshold.
        const bool sparse=p.hits.size()<32;
        const auto minimum=sparse?.23f:.105f;
        std::erase_if(p.hits,[&](auto& h){
            const auto distance=std::abs(h.pan-p.pan);
            const auto weak=clip((.104f-h.clarity)*13.f);
            const auto threshold=p.threshold+std::min(1.f,1.8f*distance)+.38f*weak+
                                 (sparse?.55f:0.f)-.69f*clip((h.level/p.peak-.27f)*2.f);
            const auto timed=h.agreement>.155f && distance<.38f;
            return h.level<minimum*p.peak || (h.agreement<.07f && h.strength<9.9f) ||
                   (distance>1.06f && std::abs(p.pan)>.55f && h.strength<11.f) ||
                   (h.agreement<.12f && h.strength<6.68f) || h.strength<threshold-(timed?.71f:0.f) ||
                   (h.strength<6.35f && distance>.39f);
        });
    }
    std::erase_if(pieces,[](auto& p){return p.hits.empty();});
    // The same strike is sometimes present in adjacent velocity layers
    // or in another mix of the same kit. Resolve local collisions by
    // timing, spectral agreement and sustained evidence for each rack.
    auto rank=[&](const Part& p,const Cue& h)
    {
        return h.strength*(.59f+.30f*clip(h.clarity*3.5f)+.32f*clip(h.agreement*2.f))+
               1.84f*p.confidence+.54f*std::min(weight[size_t(p.patch)],3.f);
    };
    for(size_t i=0;i<pieces.size();++i)
    {
        auto& a=pieces[i];
        for(size_t j=i+1;j<pieces.size();++j)
        {
            auto& b=pieces[j];
            if(a.key!=b.key)continue;
            size_t right=0;
            for(auto& x:a.hits)
            {
                if(x.level<=0)continue;
                while(right<b.hits.size() && b.hits[right].sample<x.sample-145)++right;
                if(right>=b.hits.size())break;
                auto& y=b.hits[right];
                if(y.sample>x.sample+145 || y.level<=0)continue;
                // A double tracked instrument can use the same sample on
                // opposite sides. The individual positions must be stable
                // across strokes, not just in a single analysis frame.
                if(a.hits.size()>4 && b.hits.size()>4 && std::abs(a.pan-b.pan)>.89f &&
                   std::abs(x.pan-y.pan)>.78f && std::abs(x.pan-a.pan)<.54f &&
                   std::abs(y.pan-b.pan)<.54f && std::min(x.strength,y.strength)>5.85f)continue;
                if(std::min(x.strength,y.strength)>5.6f && std::min(x.agreement,y.agreement)>.108f)
                {
                    // Two independent drummers can strike the same MIDI
                    // key together. Require related spectra before merging.
                    const auto& f=lib.voices[size_t(x.id)].filter;
                    const auto& g=lib.voices[size_t(y.id)].filter;
                    const auto similarity=std::inner_product(f.begin(),f.end(),g.begin(),0.f);
                    if(std::abs(similarity)<.36f && (std::abs(x.pan-y.pan)>.16f ||
                       std::abs(x.sample-y.sample)>14 || std::min(x.strength,y.strength)>8.f))continue;
                }
                if(rank(a,x)<rank(b,y))x.level=0;
                else y.level=0;
            }
        }
    }
    for(auto& p:pieces)
        std::erase_if(p.hits,[](auto& h){return h.level<=0;});
    std::erase_if(pieces,[&](auto& p){
        if(p.hits.empty())return true;
        if(p.hits.size()<3 && weight[size_t(p.patch)]<1.22f)return true;
        return std::none_of(p.hits.begin(),p.hits.end(),[&](auto& h){
            return h.strength>(weight[size_t(p.patch)]>1.22f?7.5f:8.81f);
        });
    });
    // Avoid inventing a second kit from the leading edges of a louder
    // pattern. For an isolated, weak pad on a different kit, require
    // independent attacks or a consistent stereo position.
    std::map<int,size_t> families;
    for(auto& p:pieces)families[lib.kits[size_t(p.patch)].program]+=p.hits.size();
    if(families.size()>1)
    {
        const auto leading=std::max_element(families.begin(),families.end(),
            [](auto a,auto b){return a.second<b.second;});
        std::vector<int> times;
        for(auto& p:pieces)
            if(lib.kits[size_t(p.patch)].program==leading->first)
                for(auto& h:p.hits)times.push_back(h.sample);
        std::sort(times.begin(),times.end());
        std::erase_if(pieces,[&](auto& p){
            const auto program=lib.kits[size_t(p.patch)].program;
            if(leading->second<72 || families[program]*6>=leading->second || p.hits.size()<5)return false;
            float deviation=0,peak=0;
            int together=0;
            for(auto& h:p.hits)
            {
                const auto at=std::lower_bound(times.begin(),times.end(),h.sample-136);
                if(at!=times.end() && *at<=h.sample+136)++together;
                deviation+=std::min(.45f,std::abs(h.pan-p.pan));
                peak=std::max(peak,h.strength);
            }
            return peak<10.85f && together>.68f*p.hits.size() && deviation>.043f*p.hits.size();
        });
    }
    return pieces;
}

Arrangement arrange(const Library& lib,const Line& guide,const std::vector<Part>& pieces,int length)
{
    Arrangement song;
    size_t confident=0,anchors=0,total=0;
    for(const auto& p:pieces)
        for(const auto& h:p.hits)
        {
            ++total;
            if(h.strength>9.3f && h.clarity>.075f)++confident;
            const auto time=h.sample/16;
            auto at=std::lower_bound(guide.notes.begin(),guide.notes.end(),time-42,
                                     [](auto& e,int t){return e.start<t;});
            if(at!=guide.notes.end() && at->start<=time+42)++anchors;
        }
    if(confident<7 || anchors<5 || anchors*3<total || total*6<guide.notes.size())return {};
    std::vector<size_t> count(lib.kits.size());
    for(auto& p:pieces)count[size_t(p.patch)]+=p.hits.size();
    std::vector<int> ordered(lib.kits.size());
    std::iota(ordered.begin(),ordered.end(),0);
    std::stable_sort(ordered.begin(),ordered.end(),[&](int a,int b){return count[a]>count[b];});
    std::array<bool,kitPieces> present{};
    const size_t largest=count[ordered.front()];
    for(int id:ordered)
    {
        const auto number=count[size_t(id)];
        if(number<3 || number*72<largest || song.lines.size()>=16)break;
        auto part=lib.kits[size_t(id)];
        part.stem="drums";
        float pan=0,support=0,mass=0;
        for(const auto& p:pieces)
        {
            if(p.patch!=id)continue;
            constexpr int common[]{0,0,2,2,3,1,4,5,10,9,13,14,11,6,6,7,8,8,15,15,15,15,15};
            constexpr int live[]{0,0,2,2,2,1,4,5,10,9,4,13,11,6,8,2,2,10,15,15,12,14,14};
            const auto kind=(part.program==202?live:common)[p.key-36];
            const auto control=std::string(personal::controls[p.key-36])+" Sustain";
            const auto sustain=part.voicing.find(control);
            int gate=kind==9 || kind==10?278:kind==5?176:96;
            if(sustain!=part.voicing.end())
                gate=std::clamp(int(std::lround(120000*std::pow(sustain->second*.01,1./.35))),34,420);
            if(p.hits.size()>=2 && p.confidence>.42f)present[size_t(kind)]=true;
            const float w=p.confidence*std::sqrt(float(p.hits.size()));
            pan+=p.pan*w;support+=p.confidence*w;mass+=w;
            for(auto& h:p.hits)
            {
                const int ms=std::max(0,(h.sample+8)/16);
                if(ms>=length-8)continue;
                auto& e=part.notes.emplace_back();
                e.start=ms;e.end=std::min(ms+gate,length);
                e.key=kind;
                e.padKey=p.key;e.padProgram=part.program;
                e.pan=p.pan;
                e.onset=e.confidence=clip(.44f*p.confidence+.56f*clip((h.strength-4)/5.f));
                e.strength=std::clamp(h.level/std::max(1.e-6f,p.peak),.08f,1.23f);
                e.velocity=std::round(std::min(126.f,107.f*std::pow(e.strength,.7f)));
            }
        }
        if(part.notes.empty())continue;
        std::stable_sort(part.notes.begin(),part.notes.end(),[](auto& a,auto& b){return a.start<b.start;});
        part.pan=std::clamp(1.16f*pan/std::max(.001f,mass),-.92f,.92f);
        part.confidence=clip(support/std::max(.001f,mass));
        part.responseSupport=part.confidence;
        part.responseVotes=part.recovered=int(part.notes.size());
        part.choices.push_back({part.program,part.confidence});
        song.lines.push_back(std::move(part));
    }
    if(song.lines.empty())return {};
    // An identified hat pattern does not account for the rest of the
    // band. Retain independently detected articulations on another track.
    std::vector<int> times;
    for(auto& part:song.lines)
        for(auto& n:part.notes)times.push_back(n.start);
    std::sort(times.begin(),times.end());
    auto companion=guide;
    std::erase_if(companion.notes,[&](auto& e){
        if(e.key<0 || e.key>=kitPieces)return true;
        if(present[size_t(e.key)])return true;
        if((e.key==3 || e.key==2) && (present[2] || present[3]))return true;
        if((e.key==4 || e.key==5) && (present[4] || present[5]))return true;
        const auto at=std::lower_bound(times.begin(),times.end(),e.start-37);
        if(at!=times.end() && *at<=e.start+37 && e.key!=0 && e.key!=2)return true;
        if(e.key!=0 && e.key!=2 && total*10>guide.notes.size()*7)
            return e.confidence<.78f || e.velocity<76;
        return e.confidence<.51f && e.velocity<78;
    });
    if(!companion.notes.empty())song.lines.push_back(std::move(companion));
    return song;
}
} // namespace

Arrangement identify(const Signal& pcm,const Selection& selection,const Line& guide,
                     const Listen& listen,const Report& report)
{
    if(guide.notes.empty() || !guide.drums || pcm.mid.size()<2*rate)return {};
    Library lib;
    if(!lib.load())return {};
    if(selection.localRacks)
    {
        const auto local=selection.localRacks();
        for(size_t i=0;i<local.size();++i)
        {
            if(report)report(.10*i/local.size());
            if(!local[i].notes.empty())lib.add(local[i],listen(local[i]));
        }
    }
    const auto active=discover(pcm,guide,lib,[&](double p){if(report)report(.10+.36*p);});
    if(active.empty())return {};
    std::vector<int> frames;
    // Half-overlap on the confirmed responses makes weak double strokes
    // visible even when the stronger one wins in a neighbouring window.
    for(int t=-lead;t<int(pcm.mid.size())-lead;t+=stride/2)frames.push_back(t);
    auto matches=search(pcm,lib,active,frames,false,[&](double p){if(report)report(.46+.52*p);});
    const auto pieces=select(lib,matches);
    if(report)report(1.);
    return arrange(lib,guide,pieces,int(pcm.mid.size()+15)/16);
}
} // namespace aims::rebuild::performance::strokes
