#include "InstrumentMatch.h"
#include "PlayerEvidence.h"
#include "HarmonicFit.h"
#include "PartialContours.h"
#include "BowResponse.h"
#include "TonalFingerprints.h"
#include "PersonalPads.h"
#include "KickResponse.h"
#include "../../../plugins/AdvancedVSTi/Source/PercussionModel.h"
#include "../../../plugins/AdvancedVSTi/Source/DrumModes.h"
#include "DrumResponses.h"
#include "DrumResonance.h"
#include "PresetMatch.h"
#include "AttackRecovery.h"
#include "RecurringVoices.h"
#include "ParallelVoices.h"
#include "GatedChords.h"
#include "BassTracking.h"
#include "PitchContours.h"
#include "EnsembleLayers.h"
#include "FilterMotion.h"
#include "cli/Plugins.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <stdexcept>
#include <cmath>
#include <cstring>
#include <future>
#include <deque>
#include <limits>
#include <map>
#include <numeric>
#include <numbers>
#include <thread>

namespace aims::rebuild::performance
{
namespace
{
using Parameters = std::map<std::string,float>;
constexpr int sampleRate=48000;
constexpr int blockSize=128;
constexpr float floorLevel=1.e-7f;
float square(float x) {return x*x;}
float decibels(float x){return 20.f*std::log10(std::max(x,floorLevel));}
float cap(float x,float lo=0.f,float hi=1.f){return std::clamp(x,lo,hi);}
float magnitude(const Response& sample){return std::sqrt(square(sample.rms)+square(sample.side));}
struct Segment
{
    int start, frames;
};

std::vector<Segment> selectSegments(const Analysis& a,const Arrangement& song)
{
    // Bound the time spent auditioning factory patches, including on long
    // files. Prefer passages that add an as-yet unheard part to the trial.
    const int n=int(a.spectrum.size());
    if(n<=900)return {{0,n}};
    constexpr int length=200;
    std::vector<Segment> result;
    std::vector<float> uncovered(song.lines.size(),1.f);
    for(int trial=0; trial<4; ++trial)
    {
        float best=0;
        int at=-1;
        std::vector<float> found;
        for(int t=0;t+length<=n;t+=50)
        {
            if (std::any_of(result.begin(),result.end(),[&](auto& s){return std::abs(t-s.start)<length;}))
                continue;
            float score=0;
            std::vector<float> played;
            for (size_t j=0;j<song.lines.size();++j)
            {
                const auto& notes=song.lines[j].notes;
                auto it=std::lower_bound(notes.begin(),notes.end(),t*20,[](auto& e,int ms){return e.start<ms;});
                float strength=0;
                for(;it!=notes.end() && it->start<(t+length-8)*20;++it)
                    strength+=it->confidence*.34f;
                played.push_back(cap(strength));
                score+=uncovered[j]*cap(strength);
            }
            float volume=0;
            for(int j=0;j<length;j+=10)
                volume+=magnitude(a.spectrum[size_t(t+j)]);
            if (volume<.0001f)continue;
            score+=.15f*std::sqrt(volume);
            for(auto& s:result)score-=.12f*cap(1.f-std::abs(t-s.start)/float(n)*4.f);
            if(score>best)
            {
                best=score;
                at=t;
                found=std::move(played);
            }
        }
        if(at<0)break;
        result.push_back({at,length});
        for(size_t j=0;j<uncovered.size();++j) uncovered[j]*=1-.86f*found[j];
    }
    if(result.empty())result.push_back({0,length});
    std::sort(result.begin(),result.end(),[](auto& x,auto& y){return x.start<y.start;});
    return result;
}

// Keep octave energy separately from the sparse, much larger pitch
// comparisons. A snare and a sustained chord may share a beat without
// sharing a volume envelope.
using Octaves=std::array<float,mixBands/2>;
Octaves octavePower(const Response& response)
{
    Octaves out{};
    for(size_t i=0;i<out.size();++i)
        out[i]=square(response.energy[2*i])+square(response.energy[2*i+1]);
    return out;
}
struct Trial
{
    int program=-1;
    presets::ResponseMatch response;
    std::shared_ptr<const Line> performance;
    std::vector<Response> frames;
    std::vector<float> wetPower, firstHalf;
    bow::Profile bowResponse;
    std::vector<Octaves> wetBands;
    double wetSide=0;
    std::vector<float> envelope;
    std::vector<pitch::Reading> tuning;
    std::vector<float> features;
    std::vector<float> magnitudes;
    Parameters controls, adjustments;
    double power=0;
    double preference=0;
    double colourLoss=0;
    std::string profile;
};
using Trials=std::vector<std::vector<Trial>>;

// Centred 8 ms RMS windows at one-millisecond intervals. Audio samples
// stay inside the comparison and never become project data.
std::vector<float> energyCurve(const Signal& pcm)
{
    constexpr int samples=rate/1000;
    const size_t count=pcm.mid.size()/samples;
    std::vector<float> y(count);
    std::array<double,8> history{};
    double sum=0;
    for (size_t i=0;i<count+4;++i)
    {
        float energy=0;
        if(i<count)
            for(size_t j=i*samples;j<(i+1)*samples;++j)
                energy+=square(pcm.mid[j])+(pcm.side.empty()?0.f:square(pcm.side[j]));
        sum+=energy-history[i%8];
        history[i%8]=energy;
        if(i>=4)y[i-4]=float(std::sqrt(std::max(0.,sum)/(8*samples)));
    }
    return y;
}

// Every trial gets a fresh DSP instance. Retain one released component
// per id so the loader can reuse the module, including its read-only
// resources, and avoid rediscovering each plugin for every control edit.
struct Rack
{
    std::unique_ptr<cli::Library> catalogue;
    std::map<int,juce::MemoryBlock> factory;
    std::map<juce::String,std::unique_ptr<juce::AudioPluginInstance>> modules;
    cli::Library& library()
    {
        if(!catalogue)catalogue=std::make_unique<cli::Library>();
        return *catalogue;
    }
};
thread_local Rack* currentRack=nullptr;
thread_local unsigned sessionCount=0;
} // namespace

AuditionSession::AuditionSession()
{
    if(!sessionCount)currentRack=new Rack;
    ++sessionCount;
}

AuditionSession::~AuditionSession()
{
    if(--sessionCount)return;
    auto* rack=currentRack;
    currentRack=nullptr;
    if(rack->catalogue)juce::MessageManager::callSync([rack]{delete rack;});
    else delete rack;
}

namespace
{
struct MessageThreadDeleter
{
    void operator()(juce::AudioPluginInstance* plugin) const
    {
        // VST3 component lifetime must stay on the JUCE message thread,
        // even though the desktop worker runs all of the DSP.
        juce::MessageManager::callSync([plugin,rack=currentRack]{
            std::unique_ptr<juce::AudioPluginInstance> released(plugin);
            plugin->releaseResources();
            if(rack && rack->modules.size()<18)
                rack->modules.try_emplace(plugin->getName(),std::move(released));
        });
    }
};

using Processor=std::unique_ptr<juce::AudioPluginInstance,MessageThreadDeleter>;
Processor create(int program,const Parameters& edits,Parameters& controls)
{
    Processor result;
    const int family=programFamily(program);
    const auto id=juce::String(instrumentName(family));
    // No user-supplied plugin IDs, discovery directories, files, transport
    // or live instances are used by the audition process.
    juce::MessageManager::callSync([&,rack=currentRack]{
        try
        {
            Rack local;
            auto& preview=rack?*rack:local;
            auto& library=preview.library();
            auto voice=library.open(id);
            if(family!=pads)
            {
                // A program change may just queue a patch on the message
                // thread. Snapshotting flushes it. Audition that snapshot
                // on a fresh instance, as the project renderer does, so
                // queued preset defaults cannot clobber the edits below.
                auto& state=preview.factory[program];
                if(state.getSize()==0)
                {
                    auto patch=library.withProgram(id,programIndex(program));
                    patch->getStateInformation(state);
                    patch->releaseResources();
                }
                if(state.getSize()==0)return;
                voice->setStateInformation(state.getData(),int(state.getSize()));
            }
            auto values=programControls(program);
            for(auto& [key,value]:edits)values[key]=value;
            for(auto* param:voice->getParameters())
            {
                const auto name=param->getName(256).toStdString();
                if(name.starts_with("MIDI CC "))continue;
                auto it=values.find(name);
                if(it!=values.end())param->setValueNotifyingHost(cap(it->second*.01f));
                controls[name]=100.f*param->getValue();
            }
            if(family==pads)
            {
                juce::MemoryBlock ready;
                voice->getStateInformation(ready);
            }
            result.reset(voice.release());
        }
        catch(const cli::Failure&) {}
        catch(const std::exception&) {}
    });
    return result;
}

struct Trigger
{
    int frame,key,velocity;
};
std::vector<Trigger> performanceFor(const Line& part,int program,const std::vector<Segment>& segments)
{
    std::vector<Trigger> events;
    int offset=0;
    for (auto segment:segments)
    {
        const int from=segment.start*20,to=from+segment.frames*20;
        for(const auto& note:part.notes)
        {
            if(note.start>=to)break;
            if(note.end<=from || (note.start<from && part.drums))continue;
            const int key=triggerKey(note,program,part.drums);
            const int velocity=int(std::round(note.velocity));
            events.push_back({offset+std::max(0,note.start-from)*48,key,velocity});
            events.push_back({offset+(std::min(to,note.end)-from)*48,key,0});
        }
        offset+=segment.frames*960;
    }
    std::stable_sort(events.begin(),events.end(),[](auto& a,auto& b){
        return a.frame==b.frame ? a.velocity<b.velocity : a.frame<b.frame;
    });
    return events;
}

Processor createInsert(const Insert& settings)
{
    Processor result;
    juce::MessageManager::callSync([&,rack=currentRack]{
        try
        {
            Rack local;
            auto& library=(rack?*rack:local).library();
            auto effect=library.open(juce::String(settings.id));
            for(auto* param:effect->getParameters())
            {
                const auto it=settings.controls.find(param->getName(256).toStdString());
                if(it!=settings.controls.end())
                    param->setValueNotifyingHost(cap(it->second*.01f));
            }
            result.reset(effect.release());
        }
        catch(const cli::Failure&) {}
        catch(const std::exception&) {}
    });
    return result;
}

// Keep fine-grained loudness for every frame. Thin the larger spectral
// vectors on long recordings, varying the offset to avoid locking to a beat.
bool forBalance(int frame,int stride)
{
    if(stride<=1)return true;
    const auto group=std::uint32_t(frame/stride);
    const auto offset=(group*2654435761u)>>16;
    return frame%stride==int(offset%std::uint32_t(stride));
}

struct Preview
{
    Trial trial;
    std::vector<Trigger> events;
    Processor voice;
    std::vector<Processor> effects;
    Preview(const Line& part,int program,const std::vector<Segment>& segments,
            const Parameters& edits,const std::vector<Insert>* rack)
    {
        trial.program=program;
        trial.adjustments=edits;
        events=performanceFor(part,program,segments);
        if(events.empty())return;
        auto plugin=create(program,edits,trial.controls);
        if(!plugin)return;
        // An older bundle may play the dry patch without offering the
        // newest response parameters. Keep only edits actually heard.
        std::erase_if(trial.adjustments,[&](const auto& item){return !trial.controls.count(item.first);});
        for(const auto& [id,value]:programControls(program))
            if(!trial.controls.count(id))return;
        if(rack)for(const auto& insert:*rack)
        {
            auto effect=createInsert(insert);
            if(!effect)return;
            effects.push_back(std::move(effect));
        }
        voice=std::move(plugin);
    }
};

using MeasurePreview=std::function<void(const Signal&,Trial&)>;
Trial playPreview(Preview& preview,const Line& part,const std::vector<Segment>& segments,
                  bool wet=false,int stride=1,const Report& progress={},std::vector<float>* probes=nullptr,
                  const MeasurePreview& measurePreview={})
{
    juce::ScopedNoDenormals noDenormals;
    auto trial=std::move(preview.trial);
    auto& plugin=preview.voice;
    if(!plugin)return trial;
    auto& events=preview.events;
    auto& effects=preview.effects;
    int frames=0;
    for(auto section:segments) frames+=section.frames;
    constexpr int margin=128, samples=sampleRate/50;
    const int count=frames*samples;
    const int chunk=wet?400:frames;
    const int overlap=wet?4:0;
    const int carry=2*overlap*samples+margin;
    const int capacity=(chunk+2*overlap)*samples+2*margin;
    juce::AudioBuffer<float> stereo(2,capacity);
    stereo.clear();
    juce::AudioBuffer<float> block(2,blockSize);
    juce::MidiBuffer midi;
    auto event=events.begin();
    const auto theta=(part.pan+1)*float(juce::MathConstants<double>::pi*.25);
    const float left=std::cos(theta),right=std::sin(theta);
    if(wet)
    {
        trial.wetPower.reserve(size_t(frames));
        trial.firstHalf.reserve(size_t(frames));
        trial.wetBands.reserve(size_t(frames));
    }
    trial.frames.reserve(size_t(frames/stride+1));
    struct Automation
    {
        juce::AudioProcessorParameter* parameter;
        const Line::Curve* points;
        size_t index=0;
    };
    std::vector<Automation> lanes;
    if(!part.bends.empty() || !part.motion.empty())
        for(auto* parameter:plugin->getParameters())
        {
            const auto name=parameter->getName(256).toStdString();
            if(name=="Pitch Offset" && !part.bends.empty())lanes.push_back({parameter,&part.bends});
            else if(auto it=part.motion.find(name);it!=part.motion.end() && !it->second.empty())
                lanes.push_back({parameter,&it->second});
        }
    size_t region=0;
    int before=0;
    auto automate=[&](int sample)
    {
        if(lanes.empty())return;
        while(region+1<segments.size() && sample>=before+samples*segments[region].frames)
        {
            before+=samples*segments[region].frames;
            ++region;
        }
        const float t=segments[region].start*20.f+(sample-before)*(1000.f/sampleRate);
        for(auto& [parameter,points,i]:lanes)
        {
            const auto& curve=*points;
            while(i+1<curve.size() && curve[i+1].first<=t)++i;
            const auto [x,y]=curve[i];
            float position=y;
            if(i+1<curve.size())
            {
                const auto [to,v]=curve[i+1];
                position+=cap((t-x)/std::max(1,to-x))*(v-y);
            }
            parameter->setValue(cap(position*.01f));
        }
    };
    // Maintain one live instance and one continuous effects tail per part.
    // The overlap belongs only to the analysis filter and its FFT windows.
    // Each input sample is played once, including at chunk boundaries.
    int rendered=0;
    for(int first=0;first<frames;first+=chunk)
    {
        if(progress)progress(double(first)/frames);
        const int n=std::min(chunk,frames-first);
        if(first)
            for(int c=0;c<2;++c)
            {
                auto* data=stereo.getWritePointer(c);
                std::memmove(data,data+chunk*samples,size_t(carry)*sizeof(float));
                std::fill(data+carry,data+capacity,0.f);
            }
        const int stop=std::min(count,(first+n+overlap)*samples);
        for(;rendered<stop;rendered+=blockSize)
        {
            midi.clear();
            block.clear();
            while(event!=events.end() && event->frame<rendered+blockSize)
            {
                auto msg=event->velocity ? juce::MidiMessage::noteOn(1,event->key,juce::uint8(event->velocity))
                                         : juce::MidiMessage::noteOff(1,event->key);
                midi.addEvent(msg,event->frame-rendered);
                ++event;
            }
            automate(rendered);
            plugin->processBlock(block,midi);
            for(auto& effect:effects)
            {
                midi.clear();
                effect->processBlock(block,midi);
            }
            const int amount=std::min(stop-rendered,blockSize);
            const int offset=margin+rendered+(overlap-first)*samples;
            stereo.copyFrom(0,offset,block.getReadPointer(0),amount,left);
            stereo.copyFrom(1,offset,block.getReadPointer(1),amount,right);
        }
        const auto size=n+2*overlap;
        Signal pcm(double(size)/50.,sampleRate,true);
        pcm.append(stereo.getReadPointer(0)+margin,stereo.getReadPointer(1)+margin,0,size*hop);
        if(probes)
        {
            *probes=std::move(pcm.mid);
            return trial;
        }
        if(measurePreview)measurePreview(pcm,trial);
        if(wet && !part.bowTarget.empty())
            bow::listen(trial.bowResponse,pcm,part,first,n,overlap);
        if(!wet && !part.drums)
        {
            trial.envelope=energyCurve(pcm);
            if(trial.controls.count("Pitch Offset") && pitch::expressive(part))
            {
                trial.tuning.resize(size_t(n));
                int offset=0;
                for(auto region:segments)
                {
                    pitch::collect(trial.tuning,pcm,part,offset,region.start,region.frames);
                    offset+=region.frames;
                }
            }
        }
        const auto data=measure(pcm);
        for(int i=0;i<n;++i)
        {
            const auto& frame=data[size_t(i+overlap)];
            if(wet)
            {
                trial.wetPower.push_back(square(frame.rms)+square(frame.side));
                trial.firstHalf.push_back(frame.firstHalf);
                trial.wetBands.push_back(octavePower(frame));
                trial.wetSide+=square(frame.side);
            }
            if(forBalance(first+i,stride))trial.frames.push_back(frame);
        }
    }
    return trial;
}

Trial audition(const Line& part,int program,const std::vector<Segment>& segments,const Parameters& edits={},
               bool wet=false,int stride=1,const Report& progress={},const presets::Recipe* recipe=nullptr,
               std::vector<float>* probes=nullptr)
{
    Preview preview(part,program,segments,edits,recipe?&recipe->effects:wet?&part.inserts:nullptr);
    return playPreview(preview,part,segments,wet,stride,progress,probes);
}

// Only the audio computation runs concurrently. Arrange for VST3
// construction, state transfer and destruction on the original thread
// via create() and MessageThreadDeleter. In particular, the CLI may
// itself be the message thread while it waits for the workers.
struct Comparisons
{
    struct Take
    {
        const Line& part;
        int program;
        Parameters edits;
        const std::vector<Insert>* effects;
    };
    std::vector<Take> takes;
    void add(const Line& line,int program,const Parameters& edits,const std::vector<Insert>* effects=nullptr)
    {
        takes.push_back({line,program,edits,effects});
    }
    std::vector<Trial> listen(const std::vector<Segment>& segments,const Report& report={},
                              const MeasurePreview& measurePreview={},int wetStride=0) const
    {
        struct Slot
        {
            std::unique_ptr<Preview> preview;
            std::atomic<double> fraction{0};
            // Release the worker before its DSP, including on cancellation.
            std::future<Trial> result;
        };
        const auto caller=std::this_thread::get_id();
        std::atomic<bool> cancelled{false};
        std::array<Slot,6> slots;
        const auto setting=juce::SystemStats::getEnvironmentVariable("MUTAGEN_RENDER_THREADS",{}).getIntValue();
        const auto limit=setting>0?unsigned(setting):std::thread::hardware_concurrency()/3;
        const auto concurrency=std::clamp<size_t>(limit,1,wetStride?4:slots.size());
        std::vector<Trial> output(takes.size());
        // Long passes publish only a fraction. Poll on the submitting thread
        // so the import can be cancelled without calling the UI on a worker.
        auto finish=[&](size_t index)
        {
            auto& slot=slots[index%concurrency];
            if(wetStride && report)
                while(slot.result.wait_for(std::chrono::milliseconds(80))==std::future_status::timeout)
                    report((index+slot.fraction.load())/takes.size());
            output[index]=slot.result.get();
            slot.preview.reset();
        };
        try
        {
            for(size_t i=0;i<takes.size();++i)
            {
                auto& slot=slots[i%concurrency];
                if(i>=concurrency)finish(i-concurrency);
                if(report && (!wetStride || i==0))report(double(i)/takes.size());
                auto& t=takes[i];
                slot.fraction=0;
                slot.preview=std::make_unique<Preview>(t.part,t.program,segments,t.edits,t.effects);
                auto listen=[&,i]{
                    if(!wetStride)return playPreview(*slot.preview,t.part,segments,false,1,{},{},measurePreview);
                    return playPreview(*slot.preview,t.part,segments,true,wetStride,[&](double p){
                        if(cancelled.load())throw std::runtime_error("Audition cancelled");
                        if(std::this_thread::get_id()==caller && report)
                            report((i+p)/takes.size());
                        else slot.fraction=p;
                    });
                };
                const bool serial=concurrency==1 || takes.size()==1;
                slot.result=std::async(serial?std::launch::deferred:std::launch::async|std::launch::deferred,listen);
            }
            for(size_t i=takes.size()-std::min(takes.size(),concurrency);i<takes.size();++i)finish(i);
        }
        catch (...)
        {
            cancelled=true;
            throw;
        }
        return output;
    }
};

struct Objective
{
    std::vector<Response> target;
    std::array<float,mixBands> scale{};
    int available=mixBands;
    std::vector<float> source;
    std::vector<float> weights;
    double norm=0;
    float peak=0;
    bool stereo=false;
    explicit Objective(const Analysis& a,const std::vector<Segment>& segments,int stride=1,bool compareSide=false)
        :stereo(compareSide)
    {
        available=a.availableBands;
        for(const auto& region:segments)
            for(int j=0;j<region.frames;++j)
            {
                if(!forBalance(region.start+j,stride))continue;
                const auto& s=a.spectrum[size_t(region.start+j)];
                target.push_back(s);
                weights.push_back(region.start && j<15 ? .12f : 1.f);
                peak=std::max(peak,magnitude(s));
                for(size_t k=0;k<scale.size();++k) scale[k]+=square(s.energy[k]);
            }
        // Compare a kit across the spectrum and across the bar. With
        // level-only weighting a matching kick can swamp a missing snare,
        // offbeat hats and ghost strokes. Bound both gains at the noise floor.
        for(auto& v:scale)
        {
            const auto band=std::sqrt(v/float(target.size()));
            v=stereo ? std::pow(band+.005f*peak+floorLevel,-.83f)
                     : 1.f/std::sqrt(band+.037f*peak+floorLevel);
        }
        if(stereo)
            for(size_t j=0;j<weights.size();++j)
                weights[j]*=cap(std::sqrt((peak+.02f*peak)/(magnitude(target[j])+.02f*peak+floorLevel)),1.f,3.1f);
        for(int k=available;k<mixBands;++k)scale[size_t(k)]=0;
        source=vectorize(target);
        norm=std::inner_product(source.begin(),source.end(),source.begin(),1.e-12);
    }
    std::vector<float> vectorize(const std::vector<Response>& frames) const
    {
        std::vector<float> v;
        v.reserve(frames.size()*(mixBands+96));
        for (size_t t=0;t<frames.size();++t)
        {
            const auto& s=frames[t];
            for(size_t i=0;i<mixBands;++i)
                v.push_back(.72f*weights[t]*scale[i]*s.energy[i]);
            for(size_t i=0;i<s.pitches.size();++i)
                v.push_back(weights[t]*scale[i/6]*s.pitches[i]);
            if(stereo)v.push_back(.60f*weights[t]*scale[6]*s.side);
        }
        return v;
    }
    void evaluate(Trial& p) const
    {
        if(p.frames.size()!=target.size())return;
        p.features=vectorize(p.frames);
        p.power=std::inner_product(p.features.begin(),p.features.end(),p.features.begin(),0.);
        if(!std::isfinite(p.power)) p.power=0;
    }
};
struct Solution
{
    std::vector<size_t> indices;
    std::vector<float> gain;
    double error=1.;
    // Instrument priors and perceptual tie breakers influence selection,
    // never the reported fraction of spectral energy explained.
    double penalty=0;
    double cost()const{return error+penalty;}
};
double dot(const std::vector<float>& a,const std::vector<float>& b)
{
    return std::inner_product(a.begin(),a.end(),b.begin(),0.);
}

// During a pass the rendered takes never change. Retain the inner
// products needed by successive combinations, including silence.
struct ComparisonsMatrix
{
    std::vector<size_t> offset;
    std::vector<double> target,pairs;
    explicit ComparisonsMatrix(const Objective& fit,const Trials& trials)
    {
        for(auto& choices:trials)
        {
            offset.push_back(target.size());
            for(auto& trial:choices)target.push_back(dot(trial.features,fit.source));
        }
        pairs.assign(target.size()*target.size(),std::numeric_limits<double>::quiet_NaN());
    }
    double cross(const Trial& a,size_t i,const Trial& b,size_t j)
    {
        auto& d=pairs[i*target.size()+j];
        if(std::isnan(d))d=dot(a.features,b.features);
        return d;
    }
};

// Fit all levels together with non-negative coordinate descent. The target
// has no isolated stems. Comparing every candidate to the entire mix at
// equal loudness would favour whichever instrument was already loudest.
Solution balance(const Objective& fit,const Trials& trials,const std::vector<size_t>& pick,
                 ComparisonsMatrix* cache=nullptr)
{
    const size_t n=pick.size();
    std::vector<double> gram(n*n),rhs(n),gain(n);
    for(size_t i=0;i<n;++i)
    {
        const auto& query=trials[i][pick[i]];
        gram[i*n+i]=query.power;
        const auto slot=cache?cache->offset[i]+pick[i]:0;
        rhs[i]=cache?cache->target[slot]:dot(query.features,fit.source);
        for(size_t j=0;j<i;++j)
        {
            const auto& other=trials[j][pick[j]];
            gram[i*n+j]=gram[j*n+i]=cache?cache->cross(query,slot,other,cache->offset[j]+pick[j])
                                             :dot(query.features,other.features);
        }
    }
    for(int pass=0;pass<18;++pass)
        for(size_t i=0;i<n;++i)
        {
            auto b=rhs[i];
            for(size_t j=0;j<n;++j)
                if(i!=j)b-=gram[i*n+j]*gain[j];
            gain[i]=std::clamp(b/(1.e-12+gram[i*n+i]),.0002,10.);
        }
    Solution out;
    out.indices=pick;
    out.error=1.;
    for(size_t i=0;i<n;++i)
    {
        out.gain.push_back(float(gain[i]));
        // The normal equations alone do not give the actual error when a
        // layer reaches a gain limit or two patches are nearly collinear.
        double rendered=0;
        for(size_t j=0;j<n;++j)rendered+=gain[j]*gram[i*n+j];
        out.error+=gain[i]*(rendered-2.*rhs[i])/fit.norm;
        out.penalty+=trials[i][pick[i]].preference+trials[i][pick[i]].colourLoss;
    }
    return out;
}

Solution compare(const Objective& fit,const Trials& trials)
{
    ComparisonsMatrix cache(fit,trials);
    auto selected=balance(fit,trials,std::vector<size_t>(trials.size(),0),&cache);
    for(int pass=0;pass<3;++pass)
    {
        bool changed=false;
        for(size_t j=0;j<trials.size();++j)
            for(size_t k=0;k<trials[j].size();++k)
                if(k!=selected.indices[j])
                {
                    auto pick=selected.indices;
                    pick[j]=k;
                    auto test=balance(fit,trials,pick,&cache);
                    if(test.cost()+.000005<selected.cost())
                    {
                        selected=std::move(test);
                        changed=true;
                    }
                }
        if(!changed)break;
    }
    return selected;
}

// Compare each band's level with the audible contribution of the trial.
// Reduce corrections in bands where another part dominates.
struct Residual
{
    std::array<float,mixBands> eq{};
    float lift=1,brightness=0,dynamics=0,side=0;
};

Residual residual(const Objective& fit,const Trials& trials,const Solution& mix,size_t track)
{
    const auto& query=trials[track][mix.indices[track]];
    const auto gain=mix.gain[track];
    std::array<double,mixBands> weight{},delta{};
    double ref=0,gen=0,sourceSide=0,outputSide=0;
    float peak=0,peakTarget=0;
    for(size_t t=0;t<fit.target.size();++t)
    {
        const auto& original=fit.target[t];
        const auto& generated=query.frames[t];
        auto measure=[&](auto feature) {
            double sum=0;
            for(size_t k=0;k<trials.size();++k)
                sum+=square(mix.gain[k]*feature(trials[k][mix.indices[k]].frames[t]));
            return float(std::sqrt(sum));
        };
        const float total=measure(magnitude),v=magnitude(original);
        const auto audibility=cap(gain*magnitude(generated)/(total+floorLevel));
        const auto w=fit.weights[t]*audibility;
        ref+=w*square(v);gen+=w*square(total);
        sourceSide+=square(original.side);
        outputSide+=square(measure([](auto& s){return s.side;}));
        peak=std::max(peak,w*total);
        peakTarget=std::max(peakTarget,w*v);
        for(size_t b=0;b<size_t(fit.available);++b)
        {
            const auto y=measure([b](auto& s){return s.energy[b];});
            const auto x=original.energy[b];
            const auto floor=fit.peak*.006f+floorLevel;
            const auto ratio=cap(gain*generated.energy[b]/(y+floor));
            const double active=square(ratio)*fit.weights[t]*std::min(y,x+floor);
            delta[b]+=active*cap(decibels((x+floor)/(y+floor)),-12.f,12.f);
            weight[b]+=active;
        }
    }
    Residual out;
    out.lift=cap(float(std::sqrt((ref+1.e-12)/(gen+1.e-12))),.74f,1.68f);
    out.side=float(std::sqrt(sourceSide/(outputSide+1.e-12)));
    out.dynamics=decibels((peak*out.lift+floorLevel)/(peakTarget+floorLevel));
    const double top=*std::max_element(weight.begin(),weight.end());
    for(size_t k=0;k<size_t(fit.available);++k)
    {
        const double factor=weight[k]/(weight[k]+.018*top+1.e-9);
        out.eq[k]=float(factor*(delta[k]/(weight[k]+1.e-9)-decibels(out.lift)));
        if(k>=10)out.brightness+=out.eq[k]/float(fit.available-10);
        if(k>=3 && k<=8)out.brightness-=out.eq[k]/6.f;
    }
    return out;
}

#include "KitBalance.h"

Parameters shape(const Line& part,const Trial& trial,const Residual& target,const Objective& fit,
                 const std::vector<Segment>& segments)
{
    Parameters edits;
    const auto& controls=trial.controls;
    auto adjust=[&](const char* key,float multiplier,float offset=0.f) {
        auto it=controls.find(key);
        if(it==controls.end())return;
        const float value=cap(it->second*multiplier+offset,0,100);
        if(std::abs(value-it->second)>.008f)edits[key]=value;
    };
    const float tilt=cap(target.brightness,-7.f,7.f);
    if (std::abs(tilt)>.56f)
    {
        if (part.drums)
        {
            adjust("Snare Snappy",1,tilt*2.4f);
            adjust("Closed Hat Level",1,tilt*2.6f);
            adjust("Open Hat Level",1,tilt*2.6f);
            adjust("Closed HH Level",1,tilt*2.6f);
            adjust("Open HH Level",1,tilt*2.6f);
        }
        else
        {
            adjust("Cutoff",std::exp2(.15f*tilt));
            adjust("Tone",1,tilt*3.2f);
            adjust("Osc Brightness",1,tilt*2.4f);
        }
    }
    if(part.drums)return edits;

    // Isolated attacks tell us whether to soften the envelope. Do not infer
    // a long release just because another note sounds underneath it.
    float early=0,late=0,tail=0,earlyMass=0,lateMass=0,tailMass=0;
    int offset=0;
    for(auto segment:segments)
    {
        int preceding=-1;
        for(size_t i=0;i<part.notes.size();++i)
        {
            const auto& note=part.notes[i];
            if(note.start<segment.start*20 || note.start>=(segment.start+segment.frames)*20)continue;
            const int start=offset+(note.start+10)/20-segment.start;
            const int end=offset+(note.end+10)/20-segment.start;
            const int next=i+1<part.notes.size() ? offset+(part.notes[i+1].start+10)/20-segment.start : offset+segment.frames;
            const auto before=preceding;
            preceding=std::max(preceding,end);
            if(start<before || end-start<6 || start+6>=offset+segment.frames)continue;
            auto ratio=[&](int j){
                const auto v=fit.peak*.015f+floorLevel;
                return decibels((magnitude(fit.target[size_t(j)])+v)/(magnitude(trial.frames[size_t(j)])+v));
            };
            const float anchor=ratio(start+4);
            early+=cap(ratio(start+1)-anchor,-12.f,12.f); ++earlyMass;
            if(start+11<std::min({end,next,offset+segment.frames}))
            {
                late+=cap(ratio(start+10)-anchor,-10.f,10.f);++lateMass;
            }
            if(end+4<std::min(next,offset+segment.frames))
            {
                tail+=cap(ratio(end+3)-anchor,-14.f,14.f);++tailMass;
            }
        }
        offset+=segment.frames;
    }
    early/=std::max(1.f,earlyMass);
    late/=std::max(1.f,lateMass);
    tail/=std::max(1.f,tailMass);
    if (std::abs(early)>1.2f)adjust("Amp Attack",std::exp2(-.16f*early),early<0 ? -.04f*early : 0.f);
    if (std::abs(late)>1.3f)
    {
        adjust("Amp Decay",std::exp2(.12f*late));
        adjust("Amp Sustain",1.f,late*3.f);
        adjust("Sustain",1.f,late*2.f);
    }
    if (std::abs(tail)>1.4f)
    {
        adjust("Amp Release",std::exp2(.11f*tail));
        adjust("Release",1.f,tail*1.6f);
        adjust("Reverb Mix",std::exp2(.075f*tail));
    }
    double pitch=0,weight=0;
    for(auto& note:part.notes)
        if(note.key>=41 && note.confidence>.66f && note.clarity>.37f)
        {
            pitch+=note.tuning*note.confidence;
            weight+=note.confidence;
        }
    if(weight>1.5 && std::abs(pitch/weight)>.034)
        adjust("Pitch Offset",1,float(pitch/weight)*100/24);
    return edits;
}

void trackMix(Line& part,const Trial& trial,const Residual& target,float gain,double error)
{
    if(trial.performance)
    {
        const auto& revision=*trial.performance;
        part.notes=revision.notes;
        part.bends=revision.bends;
        part.motion=revision.motion;
        part.recovered=revision.recovered;
        part.aligned=revision.aligned;
        part.excluded=revision.excluded;
    }
    if(!part.drums && part.family!=programFamily(trial.program) && programFamily(trial.program)<machine)
    {
        part.variant.clear();
        float evidence=0;
        const size_t family=size_t(programFamily(trial.program));
        for(const auto& e:part.notes)
            evidence+=std::max({e.family[family],e.factory.family[family],e.ensemble.family[family]});
        part.confidence=cap(evidence/float(part.notes.size()));
    }
    part.program=trial.program;
    part.family=programFamily(trial.program);
    std::erase_if(part.motion,[&](auto& lane){return !trial.controls.count(lane.first);});
    part.parameters=trial.adjustments;
    if(part.drums && part.parameters.count("Kick Synth Mix"))part.variant="Swept kick";
    if(!part.drums && !part.fingerprint.custom && part.voicing.empty())part.variant.clear();
    if(!trial.profile.empty())
    {
        part.variant=trial.profile;
        for(const auto& f:references())if(f.recordings && f.name==trial.profile)
        {
            part.fingerprint=f;
            break;
        }
    }
    part.responseSupport=trial.response.support;
    if(trial.performance)part.confidence=std::max(part.confidence,.9f*part.responseSupport);
    part.responseVotes=trial.response.hits;
    if(auto recipe=trial.response.recipe)
    {
        part.variant=recipe->name;
        part.presetInserts=recipe->effects;
    }
    part.gain=cap(gain*target.lift,.0001f,9.8f);
    part.similarity=cap(float(1.-error));
    part.dynamics=cap((target.dynamics-.6f)/6.f);
    // Smooth half-octave residuals into seven editable bell bands. Shrink
    // large mismatches: missing notes cannot be repaired with extreme EQ.
    constexpr float positions[]{1.f,3.5f,6.f,8.5f,11.f,13.5f,16.f};
    for(size_t i=0;i<part.eqDb.size();++i)
    {
        float sum=0,mass=0;
        for(size_t b=0;b<mixBands;++b)
        {
            const float w=std::max(0.f,1.f-std::abs(float(b)-positions[i])/(i==6?2.4f:1.75f));
            sum+=w*target.eq[b];
            mass+=w;
        }
        auto correction=cap(.77f*sum/mass,-6.f,6.f);
        part.eqDb[i]=std::abs(correction)>.26f ? correction : 0.f;
    }
}

// A bowed or blown note can reach its detectable attack after the MIDI
// trigger. Align short envelopes from the winning *rendered* preset. Use
// one correction for a chord, preserve its roll, and leave inconclusive,
// covered or deliberately staggered attacks alone.
void refineTiming(Line& part, size_t index, const std::vector<float>& reference,
                  const Trials& trials,const Solution& mix,const std::vector<Segment>& segments)
{
    const auto& trial=trials[index][mix.indices[index]];
    const auto& curve=trial.envelope;
    const int length=int(reference.size());
    if(curve.empty() || length<120)return;
    struct Attack { size_t first,past; int adjustment; };
    std::vector<Attack> shifts;
    int offset=0;
    for(const auto& s:segments)
    {
        const int from=s.start*20, until=std::min(length,from+s.frames*20);
        for (size_t i=0;i<part.notes.size();)
        {
            const int pos=part.notes[i].start;
            size_t first=i++;
            while(i<part.notes.size() && part.notes[i].start-pos<=14)++i;
            if(pos<from || pos>=until)continue;
            const int next=i<part.notes.size()?part.notes[i].start:length;
            const int previous=first==0?-200:part.notes[first-1].start;
            const int where=pos+offset-from;
            if(trials.size()>1)
            {
                double own=0,total=0;
                for(int j=where/20;j<std::min(int(trial.frames.size()),where/20+6);++j)
                    for(size_t k=0;k<trials.size();++k)
                    {
                        const auto power=square(mix.gain[k]*magnitude(trials[k][mix.indices[k]].frames[size_t(j)]));
                        total+=power;
                        if(index==k)own+=power;
                    }
                if (own<.55*total)continue;
            }
            constexpr int window=27;
            const int lo=std::max({from+window,pos-55,previous+25});
            const int hi=std::min({until-window,pos+190,next-16});
            if(hi-lo<72 || pos<window)continue;
            const auto compareAt=[&](int dt)
            {
                double aa=1.e-15,bb=1.e-15,ab=0;
                for(int t=lo;t<hi;++t)
                {
                    const double a=reference[size_t(t+dt)];
                    const double b=curve[size_t(offset+t-from)];
                    aa+=a*a;
                    bb+=b*b;
                    ab+=a*b;
                }
                return ab/std::sqrt(aa*bb)-.000084*std::abs(dt);
            };
            const double base=compareAt(0);
            double best=base;
            int move=0;
            for(int dt=-window;dt<=window;++dt)
            {
                if(pos+dt<previous+18 || pos+dt>=next-18)continue;
                const double score=compareAt(dt);
                if (score>best){best=score;move=dt;}
            }
            if(best>.90 && best>base+.0011 && std::abs(move)<window)
                shifts.push_back({first,i,move});
        }
        offset+=s.frames*20;
    }
    for(const auto& group:shifts)
        for(auto j=group.first;j<group.past;++j)
        {
            auto& n=part.notes[j];
            n.start=std::clamp(n.start+group.adjustment,0,length-1);
            n.end=std::clamp(n.end+group.adjustment,n.start+1,length);
        }
    std::stable_sort(part.notes.begin(),part.notes.end(),[](auto& a,auto& b){return a.start<b.start;});
    std::array<int,128> stop{};
    stop.fill(length+1);
    for(auto i=part.notes.rbegin();i!=part.notes.rend();++i)
    {
        auto& limit=stop[size_t(i->key)];
        i->end=std::max(i->start+1,std::min(i->end,limit-1));
        limit=i->start;
    }
}

// Estimate a velocity change from the frame/bands actually occupied by an
// event. Comparing a quiet piano note to the kick next to it would otherwise
// flatten the dynamics. Use a geometric centre to keep the trim independent.
void refineVelocity(Line& part, size_t index, const Objective& objective,
                    const Trials& trials,const Solution& mix,const std::vector<Segment>& segments)
{
    auto& rendered=trials[index][mix.indices[index]].frames;
    std::vector<float> corrections(part.notes.size());
    int offset=0;
    double sum=0,mass=0;
    for(auto& s:segments)
    {
        for(size_t j=0;j<part.notes.size();++j)
        {
            auto& note=part.notes[j];
            if(note.start<s.start*20 || note.start>=(s.start+s.frames)*20)continue;
            const int begin=offset+(note.start+10)/20-s.start;
            if(begin<offset || begin>=offset+s.frames)continue;
            const int span=part.drums ? (note.key==0?5:3) : std::clamp((note.end-note.start)/20,3,13);
            const int bin=int(std::floor(float(note.key)-69.f+12.f*std::log2(440.f/31.25f)));
            double target=0,estimate=0,weight=0,ownership=0;
            for(int t=begin;t<std::min(begin+span,offset+s.frames);++t)
            {
                const auto frame=size_t(t);
                if(objective.weights[frame]<.5f)continue;
                auto sample=[&](auto attr) {
                    float total=0;
                    for(size_t k=0;k<trials.size();++k)
                        total+=square(mix.gain[k]*attr(trials[k][mix.indices[k]].frames[frame]));
                    const float solo=square(mix.gain[index]*attr(rendered[frame]));
                    const float floor=square(.006f*objective.peak)+1.e-15f;
                    const float share=solo/(total+floor);
                    const float factor=square(share);
                    target+=factor*square(attr(objective.target[frame]));
                    estimate+=factor*total;
                    ownership+=factor*share;
                    weight+=factor;
                };
                if(part.drums)
                {
                    int lo=note.key==0 ? 0 : (note.key==4 || note.key==5) ? 12 : 4;
                    int hi=note.key==0 ? 5 : lo==12 ? objective.available : 13;
                    for(int k=lo;k<hi;++k)
                        sample([k](const auto& z){return z.energy[size_t(k)];});
                }
                else for(int k=std::max(0,bin-1);k<=std::min(95,bin+1);++k)
                    sample([k](const auto& z){return z.pitches[size_t(k)];});
            }
            if(estimate<1.e-10 || weight<.25)continue;
            const auto db=cap(float(10.*std::log10((target+1.e-10)/(estimate+1.e-10))),-8.f,8.f);
            const auto value=db*float(ownership/weight)*cap(note.confidence,.38f,1.f);
            corrections[j]=value;
            sum+=value; ++mass;
        }
        offset+=s.frames;
    }
    if(mass<3)return;
    const auto centre=float(sum/mass);
    for(size_t j=0;j<part.notes.size();++j)
    {
        if(corrections[j]==0)continue;
        auto& e=part.notes[j];
        const float move=cap((corrections[j]-centre)*(part.drums?.42f:.63f),-4.3f,3.7f);
        e.velocity=std::round(cap(e.velocity*std::pow(10.f,move/20.f),8.f,126.f));
    }
}

// Post-insert envelope fit in the same time base as the original decoded
// samples. Only introduce a lane when it has meaningful movement. Anchor
// both ends of sampled passages so silent gaps cannot inherit an arbitrary
// fader level from some other part of a long arrangement.
// Approximate a measured envelope with editable breakpoints. Keep corners
// and attack peaks. A long flat sustain should use just two points.
void writeCurve(std::vector<std::pair<int,float>>& points,const std::vector<float>& values,
                float tolerance,float origin,float multiplier,int offset=0,int interval=20,bool quietDetail=false)
{
    points.clear();
    if(values.size()<2)return;
    size_t start=0;
    auto put=[&](size_t i){points.emplace_back(int(i)*interval+offset,origin+multiplier*values[i]);};
    put(start);
    while(start+1<values.size())
    {
        float low=-1.e8f,high=1.e8f;
        size_t i=start+1;
        for(;i<values.size();++i)
        {
            const float span=float(i-start);
            const float difference=values[i]-values[start];
            const float slope=difference/span;
            if(slope<low || slope>high)break;
            // An absolute error can raise the end of a quiet phrase
            // by many dB, then abruptly mute a still-sounding release.
            const float exact=quietDetail?std::min(tolerance,.00012f+.065f*values[i]):tolerance;
            low=std::max(low,(difference-exact)/span);
            high=std::min(high,(difference+exact)/span);
        }
        start=i-1;
        put(start);
    }
}

float localPower(const std::vector<float>& power,size_t i,int radius)
{
    float sum=0,weight=0;
    for(int k=std::max(0,int(i)-radius);k<=std::min(int(power.size())-1,int(i)+radius);++k)
    {
        const float w=float(radius+1-std::abs(k-int(i)));
        sum+=w*power[size_t(k)];
        weight+=w;
    }
    return sum/weight;
}

// Fit the power carried by each instrument in each octave. Keep small
// independent voices audible when the linear audition fit assigns all
// their coincident harmonics to a louder part. Include an uncertainty
// floor, then use the proportion of a band accounted for by one player
// to decide how much that player should follow a change in level.
void octaveBalance(Arrangement& song,const Trials& wet,const Analysis& analysis,
                   std::vector<std::vector<float>>& corrections)
{
    const auto tracks=song.lines.size(),frames=analysis.spectrum.size();
    if(tracks<2 || !frames)return;
    const auto available=std::min<size_t>(Octaves{}.size(),(analysis.availableBands+1)/2);
    std::vector<Octaves> observed(frames),combined(frames),error(frames);
    Octaves average{},normalise{};
    float maxEnergy=0;
    for(size_t t=0;t<frames;++t)
    {
        observed[t]=octavePower(analysis.spectrum[t]);
        for(size_t b=0;b<available;++b)average[b]+=observed[t][b];
    }
    for(auto& level:average)
    {
        level/=frames;
        maxEnergy=std::max(maxEnergy,level);
    }
    if(maxEnergy<1.e-12f)return;
    for(size_t b=0;b<available;++b)
        normalise[b]=1.f/std::sqrt(average[b]+maxEnergy*.004f);
    auto amount=[](float ratio){return std::clamp(ratio,-1.76f,1.39f);};
    auto floor=[&](size_t b){return .024f*average[b]+.00071f*maxEnergy;};
    std::vector<float> delta(frames),weight(frames);
    for(int step=0;step<6;++step)
    {
        std::fill(combined.begin(),combined.end(),Octaves{});
        for(size_t i=0;i<tracks;++i)
        {
            const auto& voice=wet[i][0].wetBands;
            for(size_t t=0;t<frames;++t)
            {
                const float gain=square(song.lines[i].gain*corrections[i][t]);
                for(size_t b=0;b<available;++b)combined[t][b]+=gain*voice[t][b];
            }
        }
        for(size_t t=0;t<frames;++t)
            for(size_t b=0;b<available;++b)
            {
                const auto regularizer=floor(b);
                error[t][b]=amount(.5f*std::log((observed[t][b]+regularizer)/(combined[t][b]+regularizer)));
            }
        for(size_t i=0;i<tracks;++i)
        {
            auto& part=song.lines[i];
            const auto& voice=wet[i][0].wetBands;
            auto& curve=corrections[i];
            double total=0,mass=0;
            for(size_t t=0;t<frames;++t)
            {
                const float gain=square(part.gain*curve[t]);
                float d=0,w=0;
                for(size_t b=0;b<available;++b)
                {
                    const float own=voice[t][b]*gain;
                    const float share=own/(combined[t][b]+floor(b));
                    const auto influence=normalise[b]*own*std::sqrt(share);
                    d+=error[t][b]*influence;
                    w+=influence;
                }
                total+=d;
                mass+=w;
                delta[t]=d;
                weight[t]=w;
            }
            if(mass<1.e-9)continue;
            if(step<4)
            {
                const float change=cap(.67f*float(total/mass),-.32f,.28f);
                part.gain=cap(part.gain*std::exp(change),.00064f,12.f);
                continue;
            }
            const double background=.042*mass/frames;
            const int radius=part.drums?1:part.stem=="bass"?2:3;
            const float rateOfChange=part.drums?.42f:.34f;
            for(size_t t=0;t<frames;++t)
            {
                const auto w=localPower(weight,t,radius);
                if(w<.004*background)continue;
                const float move=float(localPower(delta,t,radius)/(w+background));
                curve[t]=cap(curve[t]*std::exp(rateOfChange*cap(move,-1.00f,.75f)),.29f,2.20f);
            }
        }
    }
}

// Balance simultaneous parts inside an octave. For example, an organ
// filling the gap between two choir notes has the right octave energy
// but the wrong pitches. Fit relative gains on the actual wet previews.
// Keep the measured dynamics of the whole mix for the later pass.
void pitchBalance(const Arrangement& song,const Trials& wet,const Analysis& analysis,
                  std::vector<std::vector<float>>& corrections)
{
    const auto count=song.lines.size(),frames=analysis.spectrum.size();
    if(count<2 || frames<25 || wet.size()!=count)return;
    const int stride=std::max(1,int(frames+4499)/4500);
    if(stride>10)return;
    std::vector<size_t> times;
    for(size_t t=0;t<frames;++t)if(forBalance(int(t),stride))times.push_back(t);
    for(auto& line:wet)if(line.empty() || line[0].frames.size()!=times.size())return;
    using Pitches=std::array<float,96>;
    using Curve=std::vector<float>;
    std::vector<Curve> gains(count,Curve(times.size(),1.f));
    std::vector<float> focus(count);
    std::vector<Curve> delta(count,Curve(times.size())),weight=delta;
    Pitches average{};
    for(auto t:times)
        for(size_t b=0;b<average.size();++b)average[b]+=square(analysis.spectrum[t].pitches[b]);
    const float high=*std::max_element(average.begin(),average.end())/float(times.size());
    if(high<1.e-12f)return;
    for(auto& v:average)v=1.f/std::pow(v/float(times.size())+.02f*high,.20f);
    auto powerAt=[&](size_t i,size_t u){
        return square(song.lines[i].gain*corrections[i][times[u]]);
    };
    // The gain gradient is the projection of the residual onto that
    // player's contribution to the magnitude, assuming unrelated phases.
    for(int pass=0;pass<3;++pass)
    {
        for(size_t u=0;u<times.size();++u)
        {
            const auto& target=analysis.spectrum[times[u]].pitches;
            Pitches sum{};
            for(size_t i=0;i<count;++i)
            {
                const auto& p=wet[i][0].frames[u].pitches;
                focus[i]=powerAt(i,u)*square(gains[i][u]);
                for(size_t b=0;b<p.size();++b)sum[b]+=focus[i]*square(p[b]);
            }
            const float actual=std::accumulate(sum.begin(),sum.end(),0.f);
            const float reference=std::inner_product(target.begin(),target.end(),target.begin(),0.f);
            const float floor=high*.0008f;
            const float level=cap(std::sqrt((actual+floor)/(reference+floor)),.32f,3.1f);
            for(size_t b=0;b<sum.size();++b)
                sum[b]=cap(level*target[b]/std::sqrt(sum[b]+floor),0.f,3.f)-1.f;
            for(size_t i=0;i<count;++i)
            {
                const auto& p=wet[i][0].frames[u].pitches;
                double d=0,w=0;
                for(size_t b=0;b<p.size();++b)
                {
                    const float influence=average[b]*square(p[b])*focus[i];
                    d+=sum[b]*influence;
                    w+=influence;
                }
                delta[i][u]=float(d);
                weight[i][u]=float(w);
            }
        }
        for(size_t i=0;i<count;++i)
        {
            const float background=.047f*std::accumulate(weight[i].begin(),weight[i].end(),0.f)/float(times.size());
            const int radius=std::max(1,(song.lines[i].drums?2:4)/stride);
            for(size_t u=0;u<times.size();++u)
            {
                float w=0,d=0;
                for(int v=std::max(0,int(u)-radius);v<=std::min(int(times.size())-1,int(u)+radius);++v)
                {
                    const float factor=float(radius+1-std::abs(v-int(u)));
                    w+=weight[i][v]*factor;
                    d+=delta[i][v]*factor;
                }
                const float move=d/(w+background*square(float(radius+1))+1.e-12f);
                gains[i][u]=cap(gains[i][u]*std::exp(.54f*cap(move,-.73f,.61f)),.34f,1.75f);
            }
        }
        for(size_t u=0;u<times.size();++u)
        {
            double before=0,after=0;
            for(size_t i=0;i<count;++i)
            {
                const float e=wet[i][0].wetPower[times[u]]*powerAt(i,u);
                before+=e;
                after+=e*square(gains[i][u]);
            }
            const float ratio=cap(float(std::sqrt((before+1.e-12)/(after+1.e-12))),.68f,1.47f);
            for(size_t i=0;i<count;++i)gains[i][u]=cap(gains[i][u]*ratio,.44f,1.65f);
        }
    }
    for(size_t i=0;i<count;++i)
    {
        size_t u=0;
        for(size_t t=0;t<frames;++t)
        {
            while(u+1<times.size() && times[u+1]<=t)++u;
            const auto v=std::min(u+1,times.size()-1);
            const float alpha=u==v?0.f:float(t-times[u])/float(times[v]-times[u]);
            const float amount=gains[i][u]+alpha*(gains[i][v]-gains[i][u]);
            corrections[i][t]*=amount;
        }
    }
}

// Compare the two halves of each frame after the slower instrumental
// contours have settled. Keep some smoothing even on a drum attack. At
// bass frequencies a single cycle may last longer than this interval.
void followAccents(Arrangement& song,const Trials& wet,const Analysis& a,
                   const std::vector<std::vector<float>>& curves,float floor)
{
    const auto tracks=song.lines.size(),frames=a.spectrum.size();
    if(tracks<2 || frames<3)return;
    std::vector<float> actual(frames*2),target(frames*2),adjust(frames*2);
    for(size_t t=0;t<frames;++t)
    {
        const auto& f=a.spectrum[t];
        const float energy=2.f*(square(f.rms)+square(f.side));
        target[2*t]=energy*f.firstHalf;
        target[2*t+1]=energy*(1.f-f.firstHalf);
        for(size_t i=0;i<tracks;++i)
        {
            const auto& trial=wet[i][0];
            const float value=2.f*trial.wetPower[t]*square(song.lines[i].gain*curves[i][t]);
            actual[2*t]+=value*trial.firstHalf[t];
            actual[2*t+1]+=value*(1.f-trial.firstHalf[t]);
        }
    }
    for(size_t j=0;j<actual.size();++j)
    {
        const float reference=.55f*target[j]+.45f*localPower(target,j,1);
        const float rendered=.55f*actual[j]+.45f*localPower(actual,j,1);
        const float delta=10.f*std::log10((reference+floor)/(rendered+floor));
        adjust[j]=cap(delta,-5.5f,3.5f)*rendered/(rendered+floor);
    }
    std::vector<float> refined(frames*2);
    for(size_t i=0;i<tracks;++i)
    {
        auto& part=song.lines[i];
        const float amount=part.drums?.77f:part.stem=="bass"?.44f:.57f;
        const auto& curve=curves[i];
        const auto& power=wet[i][0].wetPower;
        const float quiet=std::max(1.e-14f,*std::max_element(power.begin(),power.end())*1.e-5f);
        double effort=0,weight=0;
        for(size_t j=0;j<refined.size();++j)
        {
            const size_t t=j/2;
            const size_t neighbour=j%2?std::min(t+1,frames-1):(t>0?t-1:0);
            // Leave rests flat. Look either side of a boundary so an
            // attack or a fading note keeps its full gain envelope.
            if(power[t]<quiet && localPower(power,t,2)<quiet)
            {
                refined[j]=1.f;
                continue;
            }
            const auto base=.84f*curve[t]+.16f*curve[neighbour];
            refined[j]=cap(base*std::pow(10.f,.05f*amount*adjust[j]),.25f,2.f);
            effort+=square(adjust[j]*amount)*power[t];
            weight+=power[t];
        }
        if(!part.contour.empty() || effort>.135*(weight+1.e-12))
            writeCurve(part.contour,refined,.032f,0.f,1.f,5,10);
    }
}

void dynamics(Arrangement& song,const Trials& wet,const Analysis& a)
{
    const size_t tracks=song.lines.size(),frames=a.spectrum.size();
    if(!frames || !tracks)return;
    std::vector<float> target(frames,0.f),combined(frames,0.f);
    double energy=0,side=0,outputSide=0;
    float peak=0;
    for(size_t t=0;t<frames;++t)
    {
        target[t]=square(a.spectrum[t].rms)+square(a.spectrum[t].side);
        energy+=target[t];side+=square(a.spectrum[t].side);
        peak=std::max(peak,target[t]);
    }
    if(energy<1.e-12)return;
    const auto floor=peak*square(.028f);
    std::vector<std::vector<float>> curves(tracks,std::vector<float>(frames,1.f));
    for(size_t i=0;i<tracks;++i)
    {
        auto& part=song.lines[i];
        const auto& source=part.referencePower;
        const auto& rendered=wet[i][0].wetPower;
        auto& correction=curves[i];
        const bool independent=tracks>1 && source.size()>=2 &&
            std::abs(int(source.size())-int(frames))<=2;
        // Match the player's own accents before correcting the whole mix.
        // Do not amplify silent parts or a stem's background leakage.
        if(independent)
        {
            const auto sum=std::accumulate(source.begin(),source.end(),0.);
            const auto predicted=std::accumulate(rendered.begin(),rendered.end(),0.);
            const auto anchor=*std::max_element(source.begin(),source.end())*square(.049f)+1.e-12f;
            const float scale=float(sum/(predicted+1.e-12));
            const int radius=part.isolatedContour || part.drums?1:2;
            for(size_t t=0;t<std::min(frames,source.size());++t)
            {
                const auto r=localPower(rendered,t,radius)*scale;
                const auto q=localPower(source,t,radius);
                const auto ratio=cap((q+anchor)/(r+anchor),part.isolatedContour?.018f:.18f,3.16f);
                const auto trust=part.isolatedContour?.94f:.35f+.48f*part.similarity;
                const auto amount=cap(trust*r/(r+.38f*anchor));
                correction[t]=std::pow(ratio,.5f*amount);
            }
        }
    }
    octaveBalance(song,wet,a,curves);
    pitchBalance(song,wet,a,curves);
    for(size_t i=0;i<tracks;++i)
        for(size_t t=0;t<frames;++t)
            combined[t]+=wet[i][0].wetPower[t]*square(song.lines[i].gain*curves[i][t]);
    const auto total=std::accumulate(combined.begin(),combined.end(),0.);
    if(total<1.e-12)return;
    const float lift=cap(float(std::sqrt(energy/total)),.34f,4.f);
    for(auto& p:combined)p*=square(lift);
    double achieved=0;
    for(size_t i=0;i<tracks;++i)
    {
        auto& part=song.lines[i];
        auto& correction=curves[i];
        const auto& trial=wet[i][0];
        const auto& rendered=trial.wetPower;
        part.gain=cap(part.gain*lift,.00064f,12.f);
        const int radius=part.drums?1:2;
        double effort=0,weight=0;
        for(size_t t=0;t<frames;++t)
        {
            const float attack=tracks==1?.13f:part.drums?.55f:.29f;
            const float expected=(1.f-attack)*localPower(target,t,radius)+attack*target[t];
            const float actual=(1.f-attack)*localPower(combined,t,radius)+attack*combined[t];
            const float contribution=localPower(rendered,t,radius)*square(part.gain*correction[t]);
            const float responsibility=tracks==1?.92f:part.isolatedContour?.31f:.54f+.40f*cap(std::sqrt(contribution/(actual+floor)));
            const float db=10.f*std::log10((expected+floor)/(actual+floor));
            const float delta=cap(decibels(correction[t])+cap(db,-11.f,7.f)*responsibility,-12.f,6.f);
            effort+=square(delta)*rendered[t];
            weight+=rendered[t];
            correction[t]=std::abs(delta)>.18f ? std::pow(10.f,delta*.05f):1.f;
        }
        if(effort>.135*(weight+1.e-12))
            writeCurve(part.contour,correction,.021f,0.f,1.f,10);
        else
            std::fill(correction.begin(),correction.end(),1.f);
        double partPower=0;
        for(size_t t=0;t<frames;++t)
        {
            const auto value=square(part.gain*correction[t])*rendered[t];
            partPower+=value;
        }
        outputSide+=partPower*trial.wetSide/(weight+1.e-12);
        achieved+=partPower;
    }
    const float normalise=cap(float(std::sqrt(energy/(achieved+1.e-14))),.61f,1.50f);
    for(auto& part:song.lines)part.gain=cap(part.gain*normalise,.00064f,12.f);
    song.width=cap(float(std::sqrt(side/(outputSide*square(normalise)+1.e-12))),0.f,1.85f);
    if(outputSide<1.e-10 && side<1.e-10)song.width=1.f;
    followAccents(song,wet,a,curves,floor);
    if(tracks>1)
    {
        const float average=decibels(float(std::sqrt(energy/frames)));
        song.master=std::pow(10.f,.05f*cap((average+11.3f)*.22f,0.f,.86f));
    }
}

// A recognisable pitch can linger through many following attacks in a
// wet mix. Locate the first sustained drop of its *own* early partials,
// then audition a shorter gate through the same instrument. A late echo
// should not keep the oscillator at full sustain until the next note.
std::shared_ptr<Line> releasedNotes(const Line& part,const Analysis& a)
{
    if(part.drums || part.notes.size()<10 || !part.bends.empty() ||
       part.fingerprint.custom || !part.voicing.empty() || !part.presetInserts.empty())return {};
    const auto family=part.family;
    if(family!=lead && family!=virus && family!=pluck && family!=acid &&
       family!=stringSynth && family!=organ && family!=guitar && family!=brass)return {};
    auto gated=std::make_shared<Line>(part);
    int shorter=0;
    for(auto& e:gated->notes)
    {
        const auto start=(e.start+10)/20;
        const auto frames=std::min({(e.end-e.start)/20,int(a.spectrum.size())-start,38});
        if(e.key<43 || e.key>107 || frames<7 || e.slide || e.attack>119.f)continue;
        constexpr int partials[]{0,12,19,24};
        float peak[4]{},weight[4]{},sum=0;
        const auto power=[&](int t,int p)
        {
            const int k=e.key-24+partials[p];
            const auto& row=a.spectrum[size_t(start+t)].pitches;
            if(k>=int(row.size())-2)return 0.f;
            if(a.timbre.size()==a.spectrum.size())return a.timbre[size_t(start+t)][k+12][1];
            return std::sqrt(square(row[k])+.48f*square(row[k+1])+.16f*square(row[k-1]));
        };
        for(int p=0;p<4;++p)
        {
            for(int t=1;t<=4;++t)peak[p]=std::max(peak[p],power(t,p));
            const auto before=start>1?power(-2,p):0.f;
            weight[p]=(p==0?1.f:.5f)*std::sqrt(peak[p])*
                      cap(1.f-.95f*before/(peak[p]+floorLevel),.08f,1.f);
            sum+=weight[p];
        }
        if(sum<.0001f)continue;
        auto level=[&](int t)
        {
            float value=0;
            for(int p=0;p<4;++p)
                value+=weight[p]*std::min(1.2f,power(t,p)/(peak[p]+floorLevel));
            return value/sum;
        };
        // Allow slow attacks and vibrato, and keep a held voice which
        // merely dips briefly under another note.
        float high=0;
        for(int j=1;j<=4;++j)high=std::max(high,level(j));
        if(high<.67f)continue;
        for(int t=4;t+2<frames;++t)
        {
            const float now=level(t);
            if(now>.64f*high || (now+level(t+1)+level(t+2))>1.69f*high)continue;
            const int gate=std::max(62,t*20-18);
            if(e.end-e.start>gate+36)
            {
                e.end=e.start+gate;
                ++shorter;
            }
            break;
        }
    }
    if(shorter<4 || shorter<.12f*part.notes.size())return {};
    return gated;
}

// A fit to steady energy alone can favour a held chord over a line of
// distinct plucks with the same pitches. Compare the relative strength
// of each note's tail with the recording, independently of track gain.
float articulationLoss(const Objective& target,const Trial& playback,const Line& old,const Line& gated,
                       const std::vector<Segment>& segments)
{
    size_t offset=0;
    double total=0,mass=0;
    for(const auto& region:segments)
    {
        for(size_t i=0;i<old.notes.size();++i)
        {
            const auto& n=old.notes[i];
            if(n.end==gated.notes[i].end)continue;
            const int begin=(n.start+10)/20-region.start;
            const int stop=std::min({(n.end-n.start)/20,26,region.frames-begin});
            if(begin<0 || stop<7 || (region.start && begin==0 && n.start<region.start*20))continue;
            const int key=n.key-24;
            auto power=[&](const auto& spectrum,int t)
            {
                const auto& v=spectrum[offset+size_t(begin+t)].pitches;
                return square(v[key])+.5f*square(v[key+1])+.2f*square(v[key-1]);
            };
            float ref=0,gen=0;
            for(int t=1;t<=4;++t)
            {
                ref=std::max(ref,power(target.target,t));
                gen=std::max(gen,power(playback.frames,t));
            }
            const auto level=std::sqrt(ref);
            if(level<.018f*target.peak || gen<1.e-13f)continue;
            const float weight=std::sqrt(level/(target.peak+floorLevel));
            const auto first=std::max(5,(gated.notes[i].end-n.start)/20);
            if(first>=stop)continue;
            float loss=0;
            for(int t=first;t<stop;++t)
            {
                const auto a=std::min(1.24f,std::sqrt(power(target.target,t)/(ref+1.e-14f)));
                const auto b=std::min(1.24f,std::sqrt(power(playback.frames,t)/gen));
                loss+=square(a-b);
            }
            total+=weight*loss/(stop-first);
            mass+=weight;
        }
        offset+=size_t(region.frames);
    }
    return mass>1.?float(total/mass):0.f;
}

// Broad chords and a bass pedal can share a steady colour even when
// their note changes are independent. Test a separate player for the
// bottom register on the same passages before splitting a single line.
Arrangement sustainedBass(const Arrangement& song,const Selection& options,const Analysis& analysis)
{
    if(song.lines.size()!=1 || song.individual || song.pureTone || options.solo || !options.harmony ||
       options.instrument>=0 || !options.stem.empty() || options.requested.program>=0 ||
       options.requested.custom || analysis.spectrum.size()<220)return {};
    const auto& part=song.lines.front();
    if(part.drums || part.notes.size()<12 || !part.voicing.empty() || part.fingerprint.custom ||
       (part.family!=strings && part.family!=pad && part.family!=stringSynth &&
        part.family!=choir && part.family!=violin))return {};
    int deep=0,high=0;
    double lower=0,upper=0,power=0,lowEnergy=0;
    for(auto& n:part.notes)
    {
        if(n.key<=42 && n.end-n.start>=250){++deep;lower+=n.end-n.start;}
        if(n.key>=57 && n.end-n.start>=180){++high;upper+=n.end-n.start;}
    }
    const double ms=20.*analysis.spectrum.size();
    if(deep<3 || high<7 || lower<.32*ms || upper<1.18*ms)return {};
    for(const auto& frame:analysis.spectrum)
    {
        power+=square(frame.rms)+square(frame.side);
        for(int j=0;j<4;++j)lowEnergy+=square(frame.energy[j]);
    }
    if(lowEnergy<.075*power || lowEnergy>.78*power)return {};
    Line bass,top;
    top.chords=true;
    for(auto& note:part.notes)
        (note.key<=47?bass:top).notes.push_back(note);
    // A smooth crossover into the upper voices may be one instrument
    // spanning both ranges. Require multiple independent upper attacks.
    size_t held=0;
    int end=0;
    auto it=bass.notes.begin();
    for(auto& n:top.notes)
    {
        while(it!=bass.notes.end() && it->start+84<=n.start)
        {
            end=std::max(end,it->end);
            ++it;
        }
        if(end>n.start+60)++held;
    }
    if(held<4 || held<.18*top.notes.size())return {};
    auto prepare=[&](Line& group,int family,int alt,int other)
    {
        selectVoice(group,family,options);
        if(group.choices.size()>2)group.choices.resize(2);
        for(int choice:{alt,other})
        {
            Line second;
            second.notes=group.notes;
            selectVoice(second,choice,options);
            if(!second.choices.empty())group.choices.push_back(second.choices.front());
        }
    };
    prepare(bass,bassSynth,bassGuitar,uprightBass);
    prepare(top,part.family,part.family==pad?strings:pad,part.family==choir?stringSynth:choir);
    Arrangement split;
    split.tempo=song.tempo;
    split.beatSupport=song.beatSupport;
    split.beatsPerBar=song.beatsPerBar;
    split.layered=true;
    split.lines.push_back(std::move(bass));
    split.lines.push_back(std::move(top));
    return split;
}

void addControls(Line& part)
{
    for(const auto& [name,value]:programControls(part.program))
        part.parameters.try_emplace(name,value);
}
// Clarinet types have much the same odd-harmonic structure.
// The lowest sustained notes carry useful extra evidence.
bool bassClarinet(const Line& part)
{
    return part.family==reeds && part.notes.size()>=4 &&
        std::count_if(part.notes.begin(),part.notes.end(),[](const Played& n){
            return n.key<52 && n.end-n.start>=120 && n.confidence>.43f;
        })*9>=int(part.notes.size()) &&
        std::any_of(part.choices.begin(),part.choices.end(),[](auto c){return c.program==223;});
}
Parameters sculpt(const Line& part,const Trial& voice,float amount)
{
    const auto& f=part.fingerprint;
    auto values=voiceParameters(f,amount);
    auto set=[&](const char* name, float v) {
        if(voice.controls.count(name))values[name]=cap(v,0.f,100.f);
    };
    // Match Blend feeds the normal instrument signal path, including
    // filter and amp envelope. Avoid filtering the measured partials twice.
    const int family=programFamily(voice.program);
    const bool struck=isStruck(family);
    const bool sustained=family==organ || family==strings || family==pad || family==stringSynth || family==choir;
    const float attack=cap(f.attackMs*(struck?.19f:.81f),1.f,struck?23.f:500.f);
    set("Amp Attack",(attack-1.f)/99.99f);
    set("Amp Sustain",sustained?99.f:cap(f.sustain*23.f+79.f,72.f,100.f));
    set("Amp Decay",struck?2.65f:1.95f);
    set("Amp Release",cap(f.releaseMs/100.f,.22f,7.8f));
    set("Filter Type",0);
    set("Filter Balance",0);
    set("Osc Full Note",100);
    if(isWind(family) || family==violin)
        set("Vibrato Depth",cap(f.beating*7.f,0.f,5.f));
    if(f.width<.06f)
    {
        set("Delay Send",0.f);
        set("Reverb Mix",0.f);
        set("FX Mix",0.f);
    }
    return values;
}
#include "RoomMatch.h"
#include "EnvelopeMatch.h"
#include "SpectralSearch.h"
#include "ReleaseFit.h"
#include "TextureMatch.h"
#include "SynthPhrases.h"
#include "ChordStabs.h"
} // namespace

// The dry preset search compares a whole passage at once. For fast
// leads also compare the relative notes in each frame, after EQ and
// measured echoes. A long sustain should not win by filling the gaps.
float phraseFit(const Analysis& a,const Line& part,
                const std::vector<Insert>& chain)
{
    // Include the quiet runs as well as the louder sections. Otherwise
    // the ensemble entrance can occupy every comparison window.
    std::vector<Segment> regions;
    const int total=int(a.spectrum.size());
    if(total==0 || part.notes.empty())return 0.f;
    if(total<=2000)regions.push_back({0,total});
    else for(int j=0;j<6;++j)regions.push_back({(total-200)*j/5,200});
    const Objective objective(a,regions);
    Comparisons comparison;
    comparison.add(part,part.program,part.parameters,&chain);
    const auto output=comparison.listen(regions);
    if(output.empty())return 0.f;
    const auto& rendered=output.front().frames;
    if(rendered.size()!=objective.target.size())return 0.f;
    double value=0,weight=0;
    for(size_t t=0;t<rendered.size();++t)
    {
        const auto& x=objective.target[t];
        const auto& y=rendered[t];
        double xx=0,yy=0,xy=0;
        std::array<float,12> xTone{},yTone{};
        for(size_t j=0;j<x.pitches.size();++j)
        {
            xx+=square(x.pitches[j]);
            yy+=square(y.pitches[j]);
            xy+=x.pitches[j]*y.pitches[j];
            xTone[j%12]+=square(x.pitches[j]);
            yTone[j%12]+=square(y.pitches[j]);
        }
        // Group related overtones across octaves. Pickups and speaker
        // cabinets can redistribute energy without changing the notes.
        double tone=0;
        for(size_t j=0;j<xTone.size();++j)tone+=std::sqrt(xTone[j]*yTone[j]);
        const double w=objective.weights[t]*std::sqrt(std::sqrt(xx));
        value+=w*(.52*xy+.48*tone)/std::sqrt(xx*yy+1.e-20);
        weight+=w;
    }
    return float(value/(weight+1.e-10));
}

void refineAmbience(const Signal& pcm,const Analysis& a,const Selection& options,Arrangement& song,
                    bool room,bool chorus,const Report& report)
{
    ambience::match(pcm,a,song,room,chorus,[&](double p){if(report)report(.32*p);});
    envelope::refine(a,options,song,[&](double p){if(report)report(.32+.23*p);});
    spectral::refine(pcm,a,options,song,[&](double p){if(report)report(.55+.32*p);});
    keyRelease::refine(pcm,a,options,song,[&](double p){if(report)report(.87+.13*p);});
}

void refine(const Signal& pcm,const Analysis& a,const Selection& options,Arrangement& song,const Report& report,
            const Arrangement* passages)
{
    if(song.lines.empty())return;
    Arrangement fills;
    auto compareFills=[&](const Arrangement& layout)
    {
        if(fills.lines.empty())return;
        refine(pcm,a,options,fills,[&](double){if(report)report(.998);},&layout);
        // The passage score sees only short excerpts and may omit the
        // fills. Give repeated independent attacks a small advantage
        // when both renders fit, while rejecting an audibly worse kit.
        const auto& line=fills.lines.front();
        const auto added=std::max(0,line.recovered-layout.lines.front().recovered);
        const auto evidence=std::min(.018,.10*added/std::max<size_t>(1,line.notes.size()));
        if(fills.similarity+evidence>song.similarity+.002f)song=std::move(fills);
    };
    if(!passages && options.audition && options.drums && song.lines.size()==1 &&
       (song.lines.front().drums || (options.stem.empty() && !options.solo)) &&
       song.lines.front().voicing.empty() && (options.instrument<0 || options.instrument==pads) &&
       options.requested.program<0 && !options.requested.custom)
    {
        const auto& kit=song.lines.front();
        if(options.compareRacks && options.autoInserts && kit.drums && kit.notes.size()>=10 &&
           options.stem!="melody" && pcm.mid.size()>=size_t(rate)*2)
        {
            const auto listen=[](const Line& probes)
            {
                std::vector<float> audio;
                const int frames=(probes.notes.back().start+460)/20;
                presets::Recipe rack;
                rack.effects=probes.presetInserts;
                audition(probes,probes.program,{{0,frames}},probes.voicing,false,1,{},&rack,&audio);
                return audio;
            };
            auto alternative=strokes::identify(options.original?*options.original:pcm,options,kit,listen,
                                              [&](double p){if(report)report(.38*p);});
            if(!alternative.lines.empty())
            {
                auto standard=options;
                standard.compareRacks=false;
                auto layout=song;
                alternative.tempo=layout.tempo;
                alternative.beatSupport=layout.beatSupport;
                alternative.beatsPerBar=layout.beatsPerBar;
                alternative.style=layout.style;
                alternative.genre=layout.genre;
                alternative.genreSupport=layout.genreSupport;
                refine(pcm,a,standard,song,[&](double p){if(report)report(.38+.32*p);});
                refine(pcm,a,standard,alternative,[&](double p){if(report)report(.70+.30*p);},&layout);
                if(alternative.similarity>song.similarity+.002f)song=std::move(alternative);
                return;
            }
        }
        auto proposed=personal::identify(pcm,song.lines.front(),[&](double p){if(report)report(.18*p);});
        // Let sample identification see the untouched sequence. Keep its
        // evidence when a known kit explains most of the energy. A partial
        // match (for example, just the kick) still needs a timing check.
        if(options.drumsOnly && kit.drums && proposed.waveformFit<.70f)
        {
            const auto pulse=recurrence::findPulse(pcm.mid,kit,options.bpm);
            if(pulse.count>0)
            {
                for(int piece:{0,2,4})recurrence::repair(pcm.mid,pulse,song.lines.front(),piece);
                auto resonant=recurrence::toms::candidate(pcm.mid,pulse,kit);
                if(!resonant.notes.empty())
                {
                    fills=song;
                    fills.lines.front()=std::move(resonant);
                }
            }
        }
        if(!proposed.notes.empty())
        {
            if(options.drumsOnly)recurrence::separateHats(pcm.mid,options.bpm,proposed);
            // Use identical passages and the same VST renderer. Keep the
            // original transcription when the private kit cannot improve it.
            auto alternative=song;
            alternative.lines.front()=std::move(proposed);
            const auto layout=song;
            auto hybrid=alternative;
            auto& combined=hybrid.lines.front();
            const auto initial=combined.notes.size();
            if(combined.waveformFit<.88f && layout.lines.front().drums)
            {
                // A private one-shot may only account for some kit
                // pieces. Keep independent factory articulations as a
                // third hypothesis, including fills and overlapping toms.
                std::array<bool,23> present{};
                for(auto& h:combined.notes)present[size_t(h.padKey-36)]=true;
                for(const auto& h:layout.lines.front().notes)
                {
                    const int key=triggerKey(h,combined.program,true);
                    if(key<36 || key>58 || present[size_t(key-36)])continue;
                    if((key==37 && present[0]) || (key==39 && present[2]) || (key==41 && present[4]))continue;
                    if(h.confidence<.24f && h.onset<.29f && h.velocity<54)continue;
                    combined.notes.push_back(h);
                }
                std::stable_sort(combined.notes.begin(),combined.notes.end(),
                                 [](const auto& a,const auto& b){return a.start<b.start;});
            }
            const bool additional=combined.notes.size()>initial+1;
            refine(pcm,a,options,song,[&](double p){if(report)report(.18+.47*p);},&layout);
            refine(pcm,a,options,alternative,[&](double p){if(report)report(.65+(additional?.18:.35)*p);},&layout);
            if(additional)
            {
                refine(pcm,a,options,hybrid,[&](double p){if(report)report(.83+.17*p);},&layout);
                if(hybrid.similarity>alternative.similarity+.009f)alternative=std::move(hybrid);
            }
            const auto explained=alternative.lines.front().waveformFit;
            const auto secure=explained>.959f && alternative.similarity>.74f &&
                              alternative.similarity>song.similarity-.049f;
            if(secure || alternative.similarity>song.similarity+.0003f)song=std::move(alternative);
            compareFills(layout);
            return;
        }
    }
    const auto segments=selectSegments(a,passages ? *passages : song);
    const auto& layout=passages ? *passages : song;
    const Objective objective(a,segments,1,layout.lines.size()==1 && layout.lines.front().drums);
    Trials trials(song.lines.size());
    Arrangement bassChanges;
    for (auto& part:song.lines)
    {
        part.gain=part.drums ? .65f : cap(part.trim*.6f,.002f,2.1f);
        if (options.requested.custom && !part.drums)
            part.parameters=voiceParameters(options.requested,86.f);
        addControls(part);
    }
    if(!options.audition)return;
    if(!passages)bassChanges=sustainedBass(song,options,a);
    const auto count=trials.size();
    auto selection=options;
    // An unaccompanied instrument has a complete performance on which to
    // judge its identity. Individual stems have more risk of interference.
    if(count==1 && options.stem.empty())selection.solo=true;
    if(count==1 && !song.lines.front().stem.empty())
    {
        auto& envelope=song.lines.front().referencePower;
        envelope.reserve(a.spectrum.size());
        for(auto& s:a.spectrum)envelope.push_back(square(s.rms)+square(s.side));
    }
    for(size_t i=0;i<count;++i)
    {
        auto& part=song.lines[i];
        auto& choices=trials[i];
        auditionChoices(part,selection,count==1?6:count<=4?4:3);
        // The unmasked signal retains phase relationships that a stem
        // separator may discard. Only the isolated performance determines
        // whether the proposed sound and its inserts fit well enough.
        const auto& original=options.original?*options.original:pcm;
        auto match=presets::recognise(original,part,selection,[&](double p){
            if(report)report(.75*(double(i)+p*.23)/count);
        });
        if(match.recipe && !options.autoInserts)match={};
        if(match.program>=0 && !match.recipe && std::none_of(part.choices.begin(),part.choices.end(),
            [&](auto& v){return v.program==match.program;}))
            part.choices.push_back({match.program,match.support});
        const auto maximum=part.choices.size();
        float strongest=0;
        const bool lowReed=bassClarinet(part);
        if(part.characterTrust>0)
            for(const auto& option:part.choices)
                strongest=std::max(strongest,players::affinity(part.character,option.program));
        const auto heard=presets::processed(part,selection);
        Comparisons batch;
        for(auto& choice:part.choices)
            batch.add(part,choice.program,options.requested.custom?part.parameters:part.voicing,
                      part.presetInserts.empty()?nullptr:&part.presetInserts);
        if(match.recipe)
            batch.add(part,match.program,match.recipe->settings,&match.recipe->effects);
        if(heard.recipe && heard.recipe!=match.recipe)
            batch.add(part,heard.program,heard.recipe->settings,&heard.recipe->effects);
        auto rendered=batch.listen(segments,[&](double p){
            if(report)report(.75*(double(i)+.23+.77*p)/count);
        });
        for(size_t j=0;j<maximum;++j)
        {
            const int program=part.choices[j].program;
            auto candidate=std::move(rendered[j]);
            ++part.previews;
            objective.evaluate(candidate);
            if(candidate.power<1.e-11)continue;
            part.choices[j].audition=float(dot(candidate.features,objective.source)/
                                           std::sqrt(candidate.power*objective.norm));
            candidate.preference=.012*(part.choices.front().score-part.choices[j].score)/count;
            if(strongest>.24f && part.characterTrust>0)
            {
                const float affinity=players::affinity(part.character,program);
                const float difference=strongest-affinity;
                // A short, bright attack can give a nylon model the best
                // raw level fit to a steel string. Reward consistent
                // instrumental evidence, particularly on exposed solos.
                const double importance=count==1?(part.stem.empty()?.32:.26):.085;
                candidate.preference+=importance*part.characterTrust*difference/count;
                if(lowReed && (program==219 || program==258))
                    candidate.preference+=.077*part.characterTrust*affinity/count;
                if(!programControls(program).count("Recorded Voice") && (isWind(programFamily(program)) ||
                   isStruck(programFamily(program)) || programFamily(program)==guitar))
                    candidate.preference+=.021*part.characterTrust*affinity/count;
            }
            if(part.drums && j && part.confidence>.72f)
            {
                // A dry electronic transient can mimic the short attack
                // of an acoustic stroke. Account for independent evidence
                // across all hits, including resonance and articulation.
                const auto best=part.choices.front().program;
                const auto recorded=[](int p){return p==202 || p==275;};
                const auto gap=cap(part.choices.front().score-part.choices[1].score,0.f,.46f);
                if(recorded(best) && !recorded(program))candidate.preference+=.245*gap/count;
            }
            if(!part.drums && programFamily(program)!=part.family)
                candidate.preference+=(.009+.025*part.confidence)/count;
            // A separated sub can lose the upper partials of an electronic
            // bass. Use the pulse only to resolve a close comparison. Direct
            // response matches and a clear recorded articulation take priority.
            if(options.dance>.08f && part.stem=="bass" && options.instrument<0 &&
               options.requested.program<0 && !part.fingerprint.custom)
            {
                const auto family=programFamily(program);
                const auto acoustic=players::roles(part.character)[uprightBass];
                const auto uncertain=1.-cap((acoustic-.16f)*3.2f);
                const auto weight=options.dance*uncertain/count;
                if(family==uprightBass)candidate.preference+=.041*weight;
                if(family==bassSynth || family==acid)candidate.preference-=.018*weight;
            }
            if(!match.recipe && match.program==program)
            {
                candidate.response=match;
                candidate.preference=0;
            }
            if(!part.voicing.empty() && part.responseVotes>0)
            {
                candidate.response.support=part.responseSupport;
                candidate.response.hits=part.responseVotes;
            }
            choices.push_back(std::move(candidate));
        }
        if(part.drums && part.voicing.empty() && options.requested.program<0 &&
           (options.instrument<0 || options.instrument==pads))
        {
            if(auto kick=sweep::analyse(pcm,part))
            {
                auto revised=std::make_shared<Line>(part);
                sweep::checkUnisons(pcm,*revised);
                // Preserve kit articulations other than the measured kick.
                auto sound=std::find_if(part.choices.begin(),part.choices.end(),
                                        [](auto c){return programFamily(c.program)==pads;});
                const int program=sound==part.choices.end()?178:sound->program;
                for(auto& hit:revised->notes)
                    if(hit.key==0)
                    {
                        hit.padKey=36;
                        hit.padProgram=program;
                        hit.end=std::min(int(pcm.mid.size()+15)/16,hit.start+int(std::lround(kick.hold*1000)));
                    }
                const auto values=kick.parameters();
                auto test=audition(*revised,program,segments,values);
                ++part.previews;
                objective.evaluate(test);
                if(test.power>1.e-11 && test.adjustments.size()==values.size())
                {
                    test.performance=std::move(revised);
                    test.preference=(.00024+.08*kick.error)/count;
                    choices.push_back(std::move(test));
                }
            }
        }
        if(match.recipe)
        {
            auto variant=std::move(rendered[maximum]);
            ++part.previews;
            objective.evaluate(variant);
            if(variant.power>1.e-11 && variant.adjustments.size()==match.recipe->settings.size())
            {
                variant.response=match;
                choices.push_back(std::move(variant));
            }
        }
        if(std::any_of(choices.begin(),choices.end(),[](auto& v){return v.response.program>=0;}))
            for(auto& candidate:choices)
                if(candidate.response.program<0)
                    candidate.preference+=.052*match.support*match.support/count;
        if(heard.recipe && heard.recipe!=match.recipe)
        {
            auto variant=std::move(rendered.back());
            ++part.previews;
            objective.evaluate(variant);
            if(variant.power>1.e-11 && variant.adjustments.size()==heard.recipe->settings.size())
            {
                variant.response=heard;
                variant.preference=(.006+.034*match.support-.021*heard.support)/count;
                choices.push_back(std::move(variant));
            }
        }
        presets::Links links;
        if(auto patch=presets::plausible(part,selection,match,links))
        {
            const auto& suggested=patch->match;
            const auto* recipe=suggested.recipe;
            Comparisons recovered;
            std::vector<std::pair<std::shared_ptr<Line>,bool>> proposals;
            for(bool prune:{false,true})
                if(auto proposal=presets::recover(a,part,*patch,links,prune))
                {
                    recovered.add(*proposal,suggested.program,recipe?recipe->settings:proposal->voicing,
                                  recipe?&recipe->effects:nullptr);
                    proposals.emplace_back(std::move(proposal),prune);
                }
            auto results=recovered.listen(segments);
            for(size_t k=0;k<results.size();++k)
            {
                auto& candidate=results[k];
                ++part.previews;
                objective.evaluate(candidate);
                if(candidate.power<1.e-11 || (recipe && candidate.adjustments.size()!=recipe->settings.size()))
                    continue;
                candidate.performance=std::move(proposals[k].first);
                candidate.response=suggested;
                candidate.preference=(proposals[k].second?.002:.00015)/count;
                choices.push_back(std::move(candidate));
            }
        }
        if(count==1 && part.family==guitar && part.voicing.empty() && !options.guided &&
           !options.requested.custom && options.requested.program<0 && part.notes.size()>=12 &&
           std::count_if(part.notes.begin(),part.notes.end(),[](const Played& n){
               return n.end-n.start<=172;
           })*3>=int(part.notes.size()))
        {
            // Short fretted notes need the previous string to damp
            // before the next pick. Test a neck pickup and a brighter
            // bridge through both the close mic and speaker models.
            Comparisons attacks;
            for(auto& patch:part.choices)
            {
                const auto program=patch.program;
                if(programFamily(program)!=guitar)continue;
                const auto controls=programControls(program);
                const auto it=controls.find("Tone profile");
                if(it==controls.end())continue;
                const auto profile=it->second;
                if(programIndex(program)==2 && profile==20.f)
                    for(float cabinet:{10.f,94.f})
                        attacks.add(part,program,{{"Tone profile",80.f},{"Drive",58.f},{"Cabinet",cabinet},
                            {"Release",4.f},{"Legato",25.f},{"Strum",0.f},{"Sustain",84.f},{"Tone",42.f},{"Body",58.f}});
                else if(profile==60.f || profile==100.f)
                    for(float tone:{22.f,51.f})
                        attacks.add(part,program,{{"Drive",32.f},{"Cabinet",97.f},{"Release",4.f},
                            {"Legato",25.f},{"Strum",0.f},{"Sustain",86.f},{"Tone",tone},{"Body",70.f}});
            }
            for(auto& take:attacks.listen(segments,[&](double){if(report)report(.75);}))
            {
                objective.evaluate(take);
                ++part.previews;
                if(take.power<1.e-11)continue;
                take.preference=.00061;
                choices.push_back(std::move(take));
            }
        }
        if(selection.stem=="bass" && count==1 && part.voicing.empty() && !options.guided &&
           !options.requested.custom && options.requested.program<0 && part.notes.size()>=3)
        {
            const low::Tracker tracker(pcm,report?[&](double){report(.75);}:Report{});
            const auto notes=tracker.split();
            if(notes.size()>=2 && notes.size()<=part.notes.size()*2.8f)
            {
                if(!passages)bassChanges=low::divide(tracker,notes,selection,part);
                auto sounds=low::patches(selection,part,notes,match,heard);
                Comparisons compares;
                std::vector<std::shared_ptr<Line>> proposals;
                std::vector<presets::ResponseMatch> selected;
                for(auto& sound:sounds)
                {
                    auto candidate=low::arrange(tracker,notes,part,sound);
                    if(!candidate)continue;
                    compares.add(*candidate,sound.program,sound.recipe?sound.recipe->settings:Parameters{},
                                 sound.recipe?&sound.recipe->effects:nullptr);
                    selected.push_back(sound);
                    proposals.push_back(std::move(candidate));
                }
                auto tests=compares.listen(segments,[&](double){if(report)report(.75);});
                for(size_t j=0;j<tests.size();++j)
                {
                    auto& test=tests[j];
                    objective.evaluate(test);
                    ++part.previews;
                    const auto* recipe=selected[j].recipe;
                    if(test.power<1.e-11 || (recipe && test.adjustments.size()!=recipe->settings.size()) ||
                       (!proposals[j]->bends.empty() && !test.controls.count("Pitch Offset")))continue;
                    test.performance=proposals[j];
                    test.response=selected[j];
                    test.preference=.0034+.021*std::max(0.f,match.support-test.response.support);
                    choices.push_back(std::move(test));
                }
            }
        }
        // The analysed performance can still be opened if an audition
        // yields silence. Normal project validation reports missing plug-ins.
        if(choices.empty())return;
    }
    // A recorded instrument may have a different attack, release and
    // velocity curve from the player. Let the most likely voice adapt
    // before abandoning its timbre in favour of a different instrument.
    if(count==1 && !options.requested.custom && options.requested.program<0)
    {
        auto& part=song.lines.front();
        auto& choices=trials.front();
        auto& primary=choices.front();
        const auto recording=programControls(primary.program).count("Recorded Voice");
        if(!part.drums && part.voicing.empty() && part.presetInserts.empty() &&
           part.characterTrust>.15f && !primary.response.recipe && !primary.performance &&
           std::none_of(choices.begin(),choices.end(),[](const Trial& t){return t.response.hits>1;}) &&
           players::affinity(part.character,primary.program)>.23f)
        {
            Comparisons blend;
            if(recording && primary.controls.count("Recorded Mix"))
            {
                // The virtual mic and the model are independent sound
                // sources. Keep the recorded instrument as the principal
                // articulation when its player has strong support.
                for(float amount:{41.f,72.f})
                    blend.add(part,primary.program,{{"Recorded Mix",amount}});
            }
            if(primary.controls.count("Match Blend"))
                blend.add(part,primary.program,sculpt(part,primary,36.f));
            const auto cost=primary.preference;
            auto results=blend.listen(segments);
            for(auto& take:results)
            {
                ++part.previews;
                objective.evaluate(take);
                if(take.power<1.e-11)continue;
                take.preference=cost+.00046;
                choices.push_back(std::move(take));
            }
        }
    }
    const bool exposed=count==1 && !song.lines.front().drums;
    // The editor's named fingerprints are actual sets of VST controls.
    // Audition the nearest ones on the notes that were played. A name
    // alone never counts as an acoustic match.
    if(exposed && !options.requested.custom && options.requested.program<0)
    {
        auto& part=song.lines.front();
        auto& heard=trials.front();
        if(!part.fingerprint.custom && part.voicing.empty() && part.presetInserts.empty() &&
           std::none_of(heard.begin(),heard.end(),[](const auto& t){return t.response.hits>=3;}))
        {
            std::vector<std::pair<float,const Fingerprint*>> nearest;
            auto consider=[&](const Fingerprint& f)
            {
                if(f.program<0 || f.program>=programCount() || programFamily(f.program)!=part.family)return;
                const auto gap=distance(f,part.fingerprint);
                if(gap<.405f)nearest.emplace_back(gap,&f);
            };
            for(auto& f:options.library)consider(f);
            for(auto& f:references())consider(f);
            std::stable_sort(nearest.begin(),nearest.end(),[](auto& a,auto& b){return a.first<b.first;});
            if(nearest.size()>2)nearest.resize(2);
            // A real bow stroke and a vowel can have similar spectra
            // at a single instant. Let the whole phrase decide between
            // recorded performances when the family estimate is weak.
            if(options.library.empty() && options.instrument<0)
            {
                const auto articulated=std::count_if(part.notes.begin(),part.notes.end(),
                    [](const Played& p){return p.end-p.start<475;});
                for(const auto& f:references())if(f.recordings>0)
                {
                    const bool same=programFamily(f.program)==part.family;
                    if(!same && (!options.stem.empty() || part.confidence>.84f))continue;
                    const bool shortVoice=f.sustain<.56f && (f.bowing==.5f ||
                        (f.recordedVoice>.5f && f.recordedVoice<.8f));
                    if(!same && (shortVoice!=(articulated*2>int(part.notes.size()))))continue;
                    if(std::any_of(nearest.begin(),nearest.end(),[&](const auto& pair){return pair.second==&f;}))continue;
                    const auto gap=distance(f,part.fingerprint);
                    if(same || gap<.50f)nearest.emplace_back(gap,&f);
                }
            }
            Comparisons batch;
            for(auto [gap,f]:nearest)
                batch.add(part,f->program,voiceParameters(*f,86.f));
            auto results=batch.listen(segments);
            for(size_t k=0;k<results.size();++k)
            {
                ++part.previews;
                const auto [gap,f]=nearest[k];
                auto& take=results[k];
                objective.evaluate(take);
                if(take.power<1.e-11 || take.adjustments.size()!=batch.takes[k].edits.size())continue;
                take.profile=f->name;
                const auto similarity=float(dot(take.features,objective.source)/std::sqrt(take.power*objective.norm));
                part.profiles.push_back({f->name,f->program,gap,similarity});
                auto original=std::find_if(heard.begin(),heard.end(),[&](auto& t){return t.program==f->program;});
                take.preference=(original==heard.end()?.008:original->preference)+.003*gap;
                heard.push_back(std::move(take));
            }
        }
    }
    const auto reference=energyCurve(pcm);
    auto colour=[&](Trial& t)
    {
        if(!exposed)return;
        const auto& part=song.lines.front();
        t.colourLoss=.63*overtones::distance(objective,t.frames);
        if((part.family==bassSynth || part.family==acid) && pitch::expressive(part))
        {
            t.colourLoss+=.22*sweepFit::distance(objective,t.frames);
            if(part.steadyPulse)
                t.colourLoss+=.91*sweepFit::articulation(part,segments,reference,t.envelope);
        }
        if(options.requested.custom || options.requested.program>=0 || !part.voicing.empty() ||
           t.response.recipe || t.response.support>.47f || !t.controls.count("Match Blend"))return;
        // A fixed additive spectrum can win on RMS and tuning while
        // removing a player's evolving attack, bow noise or key release.
        // Prefer retaining that texture when the instrument is known.
        const auto natural=players::affinity(part.character,t.program)*part.characterTrust;
        auto blend=t.controls.at("Match Blend");
        if(t.performance && t.performance->motion.count("Match Blend"))
            for(auto [ms,value]:t.performance->motion.at("Match Blend"))blend=std::max(blend,value);
        const auto amount=cap((blend-22.f)/72.f);
        const auto follows=t.performance && std::any_of(t.performance->motion.begin(),t.performance->motion.end(),
            [](const auto& item){return item.first.starts_with("Match Partial ") || item.first.starts_with("Mode ");});
        t.colourLoss+=(follows?.036:.145)*natural*amount*amount;
    };
    if(exposed)for(auto& t:trials.front())colour(t);
    const auto dry=compare(objective,trials);
    for(size_t i=0;i<count;++i)
    {
        auto& part=song.lines[i];
        if(report)report(.75+.24*double(i)/count);
        auto& variants=trials[i];
        // Keep references stable through the full set of drum auditions.
        variants.reserve(variants.size()+18);
        const auto& winner=variants[dry.indices[i]];
        const auto profile=residual(objective,trials,dry,i);
        auto edits=shape(part,winner,profile,objective,segments);
        if(winner.response.recipe || winner.adjustments.count("Recorded Mix") || !winner.profile.empty())
            for(const auto& [name,value]:winner.adjustments)edits.try_emplace(name,value);
        if (options.requested.custom || !part.voicing.empty())
            for (const auto& [name,value]:winner.adjustments) edits[name]=value;
        // Gate, tuning and pad-level edits derived from the same dry
        // comparison are independent. Wait only when the next decision
        // needs their measured levels, and insert results in scoring order.
        Comparisons editsToPlay;
        struct EditSource
        {
            presets::ResponseMatch response;
            std::shared_ptr<const Line> performance;
            std::string profile;
            double preference;
        };
        std::vector<EditSource> sources;
        auto auditionEdit=[&](const Trial& source,const Parameters& values,double penalty)
        {
            if(values.empty() || !part.presetInserts.empty())return;
            auto changes=values;
            if(part.drums && source.performance)
                changes.insert(source.adjustments.begin(),source.adjustments.end());
            auto recipe=source.response.recipe;
            editsToPlay.add(source.performance?*source.performance:part,source.program,changes,
                            recipe?&recipe->effects:nullptr);
            sources.push_back({source.response,source.performance,source.profile,source.preference+penalty/count});
        };
        auto measureEdits=[&]
        {
            if(sources.empty())return;
            auto takes=editsToPlay.listen(segments);
            for(size_t j=0;j<takes.size();++j)
            {
                ++part.previews;
                auto& proposal=takes[j];
                objective.evaluate(proposal);
                if(proposal.power<1.e-11)continue;
                proposal.response=sources[j].response;
                proposal.performance=std::move(sources[j].performance);
                proposal.profile=std::move(sources[j].profile);
                proposal.preference=sources[j].preference;
                variants.push_back(std::move(proposal));
            }
            editsToPlay.takes.clear();
            sources.clear();
        };
        if(!part.drums && !winner.response.recipe && part.voicing.empty() && !options.requested.custom &&
           winner.controls.count("Match Blend") && dry.error>.003)
        {
            Comparisons batch;
            const auto& source=winner.performance?*winner.performance:part;
            std::vector<double> penalties;
            auto add=[&](const Parameters& values,double cost)
            {
                if(values.empty() || values==winner.adjustments)return;
                batch.add(source,winner.program,values);
                penalties.push_back(cost);
            };
            add(edits,.00016);
            add(sculpt(part,winner,52.f),.001);
            add(sculpt(part,winner,92.f),.0015);
            auto proposals=batch.listen(segments);
            for(size_t j=0;j<proposals.size();++j)
            {
                auto& proposal=proposals[j];
                proposal.response=winner.response;
                proposal.performance=winner.performance;
                if(j==0 && batch.takes[j].edits==edits)proposal.profile=winner.profile;
                ++part.previews;
                objective.evaluate(proposal);
                if(proposal.power<1.e-11)continue;
                proposal.preference=winner.preference+penalties[j]/count;
                variants.push_back(std::move(proposal));
            }
        }
        else if(edits!=winner.adjustments)auditionEdit(winner,edits,.00016);
        if(part.drums && part.voicing.empty())
        {
            auto tune=[&](const Trial& sample,float gain)
            {
                if(programFamily(sample.program)!=pads)return;
                PadBalance levels(sample.program);
                levels.measure(a,part,sample,gain,objective,segments);
                const auto dynamics=levels.edits(sample,false);
                auditionEdit(sample,dynamics,.000036);
                auto tuned=levels.edits(sample,true);
                // The measured oscillator already includes the kick pitch.
                if(sample.adjustments.count("Kick Synth Mix"))tuned.erase("Bassdrum C Tune");
                if(tuned!=dynamics)auditionEdit(sample,tuned,.00023);
                if(count==1 && !options.requested.custom && options.requested.program<0 &&
                   dry.error>.092 && part.confidence>.55f && !sample.response.recipe)
                {
                    const auto kit=PadBalance::microphones(sample,part,objective,segments,dynamics,
                        [&](double p){if(report)report(.75+.14*p);});
                    auditionEdit(sample,kit,.0016);
                }
            };
            const auto originals=variants.size();
            tune(winner,dry.gain[i]);
            // An unbalanced factory snare can cost a kit the comparison
            // even when its kick follows the measured pitch drop. Give that
            // performance and the strongest kit the same pad-level audition.
            for(size_t j=0;j<originals;++j)
            {
                if(j==dry.indices[i])continue;
                const auto& sample=variants[j];
                const bool identified=j==0 && part.confidence>.67f && programFamily(sample.program)==pads;
                const bool swept=sample.performance && sample.adjustments.count("Kick Synth Mix");
                if(!identified && !swept)continue;
                auto pick=dry.indices;
                pick[i]=j;
                const auto alternate=balance(objective,trials,pick);
                tune(sample,alternate.gain[i]);
            }
            if((options.instrument<0 || options.instrument==pads) && options.requested.program<0 && dry.error>.012)
            {
                // Score the sound of each strike against private one-shots.
                // The slot number alone never establishes a match. Play
                // all selected pads through VEC and compare the whole beat.
                Trial source;
                source.program=programFamily(winner.program)==pads?winner.program:186;
                source.preference=winner.preference;
                // Sparse one-shot spectra can resemble an acoustic hit
                // while losing its entire ring. Respect a reliable kit
                // identification unless replacing it is clearly better.
                // Waveform-verified personal kits are evaluated separately.
                if((source.program==275 || source.program==202) && !part.waveformFit)
                    source.preference+=.105*part.confidence/count;
                const auto picks=personal::candidates(part,source.program,a);
                for(size_t rank=0;rank<3;++rank)
                {
                    Parameters personalKit;
                    for(size_t k=0;k<picks.size();++k)
                    {
                        const auto& pick=picks[k][rank];
                        if(!pick.slot || pick.fit<(rank?.76f:.70f))continue;
                        const std::string control=PadBalance::controls[k];
                        personalKit[control+" Library"]=100.f*pick.slot/4095.f;
                        personalKit[control+" Tune"]=50.f+pick.pitch*(100.f/24.f);
                    }
                    if(personalKit.empty())break;
                    if(rank>0)
                    {
                        auditionEdit(source,personalKit,.0017);
                        continue;
                    }
                    measureEdits();
                    const auto n=variants.size();
                    auditionEdit(source,personalKit,.0017);
                    measureEdits();
                    if(variants.size()==n)continue;
                    auto pick=dry.indices;
                    pick[i]=n;
                    const auto alt=balance(objective,trials,pick);
                    PadBalance levels(source.program);
                    levels.measure(a,part,variants[n],alt.gain[i],objective,segments);
                    const auto adjustments=levels.edits(variants[n],false);
                    if(adjustments.empty())continue;
                    personalKit.insert(adjustments.begin(),adjustments.end());
                    auditionEdit(source,personalKit,.00183);
                }
            }
        }
        measureEdits();
    }
    if(exposed)
    {
        auto& part=song.lines.front();
        auto& optionsList=trials.front();
        std::vector<std::pair<double,size_t>> order;
        for(size_t j=0;j<optionsList.size();++j)
        {
            auto& t=optionsList[j];
            colour(t);
            order.emplace_back(balance(objective,trials,{j}).cost(),j);
        }
        std::sort(order.begin(),order.end());
        if(!options.requested.custom && part.voicing.empty() && part.presetInserts.empty() &&
           dry.error>.0015 && !optionsList[order.front().second].response.recipe)
        {
            struct Edit
            {
                size_t index;
                std::shared_ptr<const Line> line;
                double penalty;
                bool keepsProfile=true;
            };
            std::vector<Edit> edits;
            Comparisons batch;
            int tested=0;
            for(const auto& [cost,index]:order)
            {
                if(tested>=2 || cost>order.front().first+.135)break;
                const auto& t=optionsList[index];
                if(!t.controls.count("Harmonic 1 Gain") || t.response.recipe ||
                   t.response.support>.68f || t.adjustments.count("Harmonic 1 Gain"))continue;
                const auto& performance=t.performance?*t.performance:part;
                auto edit=overtones::fit(performance,objective,t.frames,segments,true);
                if(edit.params.empty())continue;
                ++tested;
                auto values=t.adjustments;
                values.insert(edit.params.begin(),edit.params.end());
                if(!edit.motion.empty())
                {
                    auto line=std::make_shared<Line>(performance);
                    line->motion.insert(edit.motion.begin(),edit.motion.end());
                    batch.add(*line,t.program,values);
                    edits.push_back({index,std::move(line),.0012});
                    if(tested==2)break;
                    edit=overtones::fit(performance,objective,t.frames,segments,false);
                    if(edit.params.empty())continue;
                    values=t.adjustments;
                    values.insert(edit.params.begin(),edit.params.end());
                }
                batch.add(performance,t.program,values);
                edits.push_back({index,t.performance,.00058});
            }
            const auto best=order.front().second;
            const auto& source=optionsList[best];
            if((part.family==bassSynth || part.family==acid || part.family==lead ||
                part.family==virus) && !part.fingerprint.custom && source.response.support<.49f &&
               source.controls.count("Cutoff") && source.controls.count("Resonance"))
            {
                const auto& performance=source.performance?*source.performance:part;
                for(float slope:{.83f,1.28f})
                {
                    auto curve=sweepFit::infer(performance,a,slope);
                    if(curve.motion.empty())break;
                    auto line=std::make_shared<Line>(performance);
                    line->motion=std::move(curve.motion);
                    auto use=[&](size_t index,bool shortGate)
                    {
                        const auto& t=optionsList[index];
                        auto values=t.adjustments;
                        for(auto& [name,v]:curve.params)values[name]=v;
                        if(shortGate)
                        {
                            values["Amp Attack"]=.02f;
                            values["Amp Decay"]=1.28f;
                            values["Amp Sustain"]=74.f;
                            values["Amp Release"]=.37f;
                        }
                        batch.add(*line,t.program,values);
                        edits.push_back({index,line,.00175,false});
                    };
                    use(best,false);
                    if(isBass(part.family))use(best,true);
                    if(part.steadyPulse)
                    {
                        auto gated=std::make_shared<Line>(*line);
                        for(size_t j=0;j<gated->notes.size();++j)
                        {
                            auto& n=gated->notes[j];
                            const auto stop=(j+1<gated->notes.size()?gated->notes[j+1].start:n.end);
                            if(stop-n.start<62 || stop-n.start>267)continue;
                            n.end=std::min(n.end,n.start+int(.68f*(stop-n.start)));
                        }
                        auto values=source.adjustments;
                        for(auto& [name,v]:curve.params)values[name]=v;
                        values["Amp Attack"]=.006f;
                        values["Amp Decay"]=.89f;
                        values["Amp Sustain"]=49.f;
                        values["Amp Release"]=.55f;
                        batch.add(*gated,source.program,values);
                        edits.push_back({best,gated,.00175,false});
                    }
                    for(auto [loss,index]:order)
                    {
                        auto& t=optionsList[index];
                        if(t.program==source.program || t.response.recipe || t.performance ||
                           programFamily(t.program)!=part.family || !t.controls.count("Cutoff"))continue;
                        use(index,isBass(part.family));
                        break;
                    }
                }
            }
            if(source.controls.count("Match Partial 1") && source.response.hits<2 && !source.response.recipe &&
               source.response.support<.4f && !part.fingerprint.custom)
            {
                const auto& performance=source.performance?*source.performance:part;
                auto shape=partials::follow(pcm,performance);
                if(!shape.motion.empty())
                {
                    auto line=std::make_shared<Line>(performance);
                    line->motion=std::move(shape.motion);
                    const auto submit=[&](size_t index,const std::shared_ptr<Line>& notes,float blend)
                    {
                        const auto& voice=optionsList[index];
                        auto values=sculpt(part,voice,blend);
                        for(auto& [name,value]:shape.params)values[name]=value;
                        for(auto name:{"Recorded Voice","Recorded Mix"})
                            if(voice.adjustments.count(name))values[name]=voice.adjustments.at(name);
                        batch.add(*notes,voice.program,values);
                        edits.push_back({index,notes,.0026,false});
                    };
                    for(const auto blend:{61.f,89.f})submit(best,line,blend);
                    // A good unmodified sustain should not be the sole
                    // criterion for deciding which attack to retain.
                    auto alternative=best;
                    const bool lowReed=bassClarinet(part);
                    auto top=players::affinity(part.character,source.program);
                    for(auto [cost,index]:order)
                    {
                        const auto& t=optionsList[index];
                        if(!t.profile.empty() || t.performance || t.response.recipe ||
                           !t.controls.count("Match Partial 1") || programFamily(t.program)!=part.family)continue;
                        const auto confidence=players::affinity(part.character,t.program);
                        if(confidence>.39f && (confidence>top+.125f ||
                           (lowReed && t.program==223 && source.program!=223)))
                        {
                            top=confidence;
                            alternative=index;
                        }
                    }
                    if(alternative!=best)submit(alternative,line,89.f);
                    if(part.characterTrust>.17f && top>.21f)
                    {
                        auto mix=partials::articulation(performance);
                        if(!mix.empty())
                        {
                            auto natural=std::make_shared<Line>(*line);
                            const auto first=mix.front().second;
                            natural->motion["Match Blend"]=std::move(mix);
                            submit(alternative,natural,first);
                        }
                    }
                }
            }
            auto results=batch.listen(segments);
            for(size_t j=0;j<results.size();++j)
            {
                auto& take=results[j];
                ++part.previews;
                objective.evaluate(take);
                if(take.power<1.e-11)continue;
                const auto& edit=edits[j];
                const auto& base=optionsList[edit.index];
                take.preference=base.preference+edit.penalty;
                take.response=base.response;
                take.performance=edit.line;
                if(edit.keepsProfile)take.profile=base.profile;
                colour(take);
                optionsList.push_back(std::move(take));
            }
        }
    }
    if(!options.requested.custom && options.requested.program<0 && !options.stem.empty())
    {
        const auto initial=compare(objective,trials);
        for(size_t i=0;i<count;++i)
        {
            auto& variants=trials[i];
            const auto& chosen=variants[initial.indices[i]];
            auto& part=song.lines[i];
            if(chosen.response.recipe || chosen.response.hits>=3 || !chosen.controls.count("Amp Release"))continue;
            const auto& initialLine=chosen.performance?*chosen.performance:part;
            auto gated=releasedNotes(initialLine,a);
            if(!gated)continue;
            Comparisons batch;
            batch.add(*gated,chosen.program,chosen.adjustments);
            auto clipped=chosen.adjustments;
            clipped["Amp Release"]=.58f;
            clipped["Amp Attack"]=.032f;
            clipped["Amp Sustain"]=74.f;
            batch.add(*gated,chosen.program,clipped);
            const double prior=chosen.preference+.00076/count;
            const auto original=chosen.performance;
            const auto& guide=original?*original:part;
            auto variantsForGate=batch.listen(segments);
            for(auto& take:variantsForGate)
            {
                ++part.previews;
                objective.evaluate(take);
                if(take.power<1.e-11)continue;
                take.preference=prior;
                take.performance=gated;
                if(count==1)colour(take);
                variants.push_back(std::move(take));
            }
            for(auto& v:variants)
            {
                const auto loss=articulationLoss(objective,v,guide,*gated,segments);
                v.preference+=.46*loss/count;
            }
        }
    }
    if(exposed && !options.requested.custom && options.requested.program<0)
    {
        auto& part=song.lines.front();
        auto& variants=trials.front();
        const auto selected=compare(objective,trials).indices.front();
        const auto& chosen=variants[selected];
        const auto& line=chosen.performance?*chosen.performance:part;
        if(part.voicing.empty() && part.presetInserts.empty() && !chosen.response.recipe &&
           chosen.response.support<.45f && chosen.controls.count("Harmonic 1 Gain") &&
           !chosen.adjustments.count("Harmonic 1 Gain") && line.motion.empty())
        {
            const auto change=overtones::chordColour(line,objective,chosen.frames,segments);
            if(!change.params.empty())
            {
                auto values=chosen.adjustments;
                values.insert(change.params.begin(),change.params.end());
                auto take=audition(line,chosen.program,segments,values,false);
                ++part.previews;
                objective.evaluate(take);
                if(take.power>1.e-11)
                {
                    take.preference=chosen.preference+.0008;
                    take.performance=chosen.performance;
                    take.response=chosen.response;
                    take.profile=chosen.profile;
                    colour(take);
                    variants.push_back(std::move(take));
                }
            }
        }
    }
    // The unmodified preset remains eligible, so parameter changes must
    // actually improve the comparison before they enter the project.
    const auto mix=compare(objective,trials);
    double width=0;
    for(size_t i=0;i<count;++i)
    {
        auto& part=song.lines[i];
        const auto profile=residual(objective,trials,mix,i);
        trackMix(part,trials[i][mix.indices[i]],profile,mix.gain[i],mix.error);
        if (options.requested.custom)
            for(auto& db:part.eqDb) db=cap(db,-2.f,2.f);
        refineVelocity(part,i,objective,trials,mix,segments);
        if(!part.drums && part.bends.empty()) refineTiming(part,i,reference,trials,mix,segments);
        const auto& winner=trials[i][mix.indices[i]];
        if(count==1 && part.bends.empty() && !part.steadyPulse && !winner.tuning.empty() &&
           !options.requested.custom && options.requested.program<0 && part.voicing.empty() && !winner.response.recipe &&
           winner.controls.count("Pitch Offset"))
        {
            // Do not add the preset's free-running pitch modulation on
            // top of the player's measured vibrato. Its phase depends on
            // the starting point, so subtracting a preview is unreliable.
            auto fine=pitch::inflections(pcm,part);
            if(!fine.empty())
            {
                for(auto name:{"Vibrato Depth","LFO1 -> Pitch"})
                    if(winner.controls.count(name))part.parameters[name]=0.f;
                part.parameters["Pitch Offset"]=50.f;
                // Advance the lane by the pitch smoother and half an
                // automation block. Keep the first point in the song.
                writeCurve(part.bends,fine,.004f,50.f,100.f/24.f,-3,10);
                part.bends.front().first=0;
            }
        }
        if(part.bends.empty() && !part.steadyPulse && !winner.tuning.empty() && (count==1 || part.confidence>.47f))
        {
            auto changes=pitch::correction(pcm,part,winner.tuning,segments);
            // A decoded sequencer pattern already fixes the key of
            // each step. Preserve bends relative to those keys.
            if(part.voicing.empty())pitch::centreKeys(part,changes);
            if(!changes.empty() && std::any_of(changes.begin(),changes.end(),[](float v){return std::abs(v)>.055f;}))
                writeCurve(part.bends,changes,.026f,winner.controls.at("Pitch Offset"),100.f/24.f);
        }
        addControls(part);
        width+=profile.side;
    }
    song.width=cap(float(width/count),0.f,1.8f);
    if(options.stem.empty())describeArrangement(song,options.bpm);
    song.similarity=cap(float(1.-mix.error));
    compareFills(song);
    if(!bassChanges.lines.empty())
    {
        refine(pcm,a,options,bassChanges,[&](double){if(report)report(.995);},&song);
        if(bassChanges.similarity>song.similarity+.004f)song=std::move(bassChanges);
    }
}

// Extra parts found only in the mix can jump from the bass to the
// keyboard as the loudest attack changes. An actual doubled performance
// generally has one consistent partner. Count exact pitches, including
// keys still held at the instant of a new attack, once per proposal.
inline bool followsSeveralPlayers(const Line& proposal,const Arrangement& song,
                                  const Trials& trials,const Solution& mix)
{
    const auto count=proposal.notes.size();
    if(count<10 || proposal.stem!="mix" || proposal.drums || !proposal.bends.empty())return false;
    const auto shortNotes=std::count_if(proposal.notes.begin(),proposal.notes.end(),
                                       [](auto& note){return note.end-note.start<=235;});
    if(shortNotes<.82*count)return false;
    std::vector<unsigned> heard(count);
    for(size_t i=0;i<song.lines.size();++i)
    {
        const auto& trial=trials[i][mix.indices[i]];
        if(trial.power<1.e-11)continue;
        const auto& voice=trial.performance?*trial.performance:song.lines[i];
        if(voice.drums || voice.stem=="mix" || voice.stem=="vocals")continue;
        const unsigned source=voice.stem=="bass" ? 1u : 2u;
        std::array<int,128> held,last;
        held.fill(-200);
        last.fill(-200);
        size_t cursor=0;
        for(size_t k=0;k<count;++k)
        {
            const auto& n=proposal.notes[k];
            while(cursor<voice.notes.size() && voice.notes[cursor].start<=n.start+65)
            {
                const auto& p=voice.notes[cursor++];
                if(p.key<0 || p.key>=128)continue;
                held[p.key]=std::max(held[p.key],p.end);
                last[p.key]=p.start;
            }
            if(n.key<0 || n.key>=128 || held[n.key]<n.start-50)continue;
            heard[k]|=source;
            if(last[n.key]>=n.start-65)heard[k]|=4u;
        }
    }
    size_t bass=0,upper=0,aligned=0,sounding=0;
    for(auto v:heard)
    {
        bass+=(v&3u)==1u;
        upper+=(v&3u)==2u;
        aligned+=(v&4u)!=0;
        sounding+=v!=0;
    }
    return bass>=.20*count && upper>=.18*count && aligned>=.43*count && sounding>=.72*count;
}

// Demucs can attenuate some partials more than others. A passage that
// sounds like a horn in isolation can still have the same bassoon attack
// throughout the original. Re-audition contested assignments with the
// other instruments present and re-fit every level before deciding.
void recheck(const Analysis& a,const Selection& options,Arrangement& song,const Report& report,
             const Arrangement* phrases,bool direct)
{
    const auto count=song.lines.size();
    if(!options.survey || !count || a.spectrum.empty() || !options.audition)return;
    auto plans=repetition::picking(options,song);
    if(direct && plans.empty())return;
    if(!direct)
        for(auto& plan:repetition::listenFor(options,song))plans.push_back(std::move(plan));
    using Candidate=std::shared_ptr<Line>;
    std::vector<std::vector<Candidate>> alternatives(count);
    size_t total=0;
    if(!direct)for(size_t j=0;j<count;++j)
    {
        const auto& part=song.lines[j];
        if(part.drums || !part.bends.empty() || part.responseSupport>.78f || !part.voicing.empty())continue;
        presets::Links links;
        const auto* patch=presets::plausible(part,options,{},links);
        if(!patch || patch->match.support<.65f || links.strength<1.55f || links.count<4)continue;
        const auto& match=patch->match;
        if(match.program==part.program && part.responseVotes && part.aligned)continue;
        for(bool prune:{false,true})
        {
            auto test=presets::recover(a,part,*patch,links,prune);
            if(!test)continue;
            test->family=programFamily(match.program);
            test->program=match.program;
            test->responseVotes=links.count;
            test->responseSupport=match.support;
            test->confidence=std::max(.86f*match.support,part.confidence);
            test->choices.insert(test->choices.begin(),{match.program,match.support});
            test->parameters.clear();
            test->variant.clear();
            test->presetInserts.clear();
            if(match.recipe)
            {
                test->variant=match.recipe->name;
                test->presetInserts=match.recipe->effects;
                test->parameters=match.recipe->settings;
            }
            addControls(*test);
            alternatives[j].push_back(std::move(test));
            ++total;
        }
    }
    std::vector<repetition::Part> supporting;
    for(size_t i=0;i<plans.size();++i)
    {
        auto& plan=plans[i];
        const auto signalProgress=[&](double p){if(report)report(.58*(i+p)/plans.size());};
        auto probes=plan.probes();
        const int frames=(probes.notes.back().start+460)/20;
        std::vector<float> wave;
        signalProgress(0.);
        audition(probes,probes.program,{{0,frames}},probes.parameters,false,1,{},
                 plan.patch->match.recipe,&wave);
        auto hits=presets::follow(*options.original,*plan.patch,probes.notes,wave,
            [&](double p){signalProgress(.12+.57*p);});
        const auto axis=repetition::direction(*options.original,hits,probes,wave);
        const bool picking=probes.family==guitar;
        if(picking && std::abs(axis)<.10f)continue;
        repetition::reinforce(hits,plan,*options.original,probes,wave,axis,
            [&](double p){signalProgress(.69+.31*p);});
        repetition::Phrase phrase(plan,hits);
        if(picking && (phrase.clock.regularity<.72 || phrase.energy<3.6f || phrase.events<10))continue;
        auto line=repetition::transcribe(plan,phrase,int(a.spectrum.size())*20);
        if(!line)continue;
        line->pan=cap(-1.27324f*std::atan(axis),-.90f,.90f);
        // Compare alternatives for the same part in one slot. In particular
        // a bright pluck must not be added once per similar-sounding patch.
        size_t place=alternatives.size();
        bool covered=false;
        for(size_t j=0;j<count;++j)
        {
            const auto& part=song.lines[j];
            if(part.drums || part.stem=="vocals" || part.fingerprint.custom)continue;
            const float shared=repetition::common(*line,part);
            if(picking)
            {
                // Do not replace a block chord with its arpeggio, even
                // when many notes attack in unison across the two parts.
                if(part.family==guitar && std::max(shared,repetition::common(part,*line))>.28f)
                {
                    // Do not double a confirmed or expressive performance.
                    if(!part.voicing.empty() || !part.bends.empty() ||
                       (shared>.75f && part.program==line->program && part.responseSupport>.7f))
                    {
                        covered=true;
                        break;
                    }
                    place=j;
                    line->stem=part.stem;
                    break;
                }
                continue;
            }
            auto sameVoice=[&](const Line& q){return q.program==line->program && q.variant==line->variant;};
            if(sameVoice(part) && part.stem=="bass" && shared>.20f)
            {
                // A low sample may also correlate with an overtone far
                // above its playing register. Preserve the isolated line.
                place=alternatives.size();
                covered=true;
                break;
            }
            const bool existing=sameVoice(part) || std::any_of(alternatives[j].begin(),alternatives[j].end(),
                [&](const auto& v){return v->stem!="mix" && sameVoice(*v);});
            if(existing && shared>.27f)
            {
                place=j;
                break;
            }
            if(shared<.48f)continue;
            const auto already=repetition::common(part,*line);
            if((shared>.89f && already>.73f) || !part.voicing.empty() || !part.bends.empty())
                covered=true;
            else if(already>.29f)
                place=j;
            else if(shared>.65f)covered=true;
        }
        if(covered && place==alternatives.size())continue;
        if(place==alternatives.size())
            for(size_t j=count;j<alternatives.size();++j)
            {
                auto& prior=*alternatives[j].front();
                const float a=repetition::common(*line,prior),b=repetition::common(prior,*line);
                if(std::min(a,b)>.55f || (std::max(a,b)>.84f && std::min(a,b)>.29f))
                {
                    place=j;
                    break;
                }
            }
        if(place==alternatives.size())alternatives.emplace_back();
        alternatives[place].push_back(line);
        if(!picking)supporting.emplace_back(place,line,std::move(hits));
        ++total;
        auto gate=std::make_shared<Line>(*line);
        bool changed=false;
        for(size_t j=0;j<gate->notes.size();++j)
        {
            auto& e=gate->notes[j];
            const int next=j+(line->chords?2:1)<gate->notes.size() ?
                gate->notes[j+(line->chords?2:1)].start-2 : int(a.spectrum.size())*20;
            const auto duration=e.end-e.start;
            const auto end=std::min(next,e.start+int(std::round(duration*(duration>132?.71:1.6))));
            changed|=std::abs(end-e.end)>15;
            e.end=end;
        }
        if(changed && !(line->parameters.count("Amp Sustain") && line->parameters.at("Amp Sustain")<13.f))
        {
            alternatives[place].push_back(std::move(gate));
            ++total;
        }
    }
    for(auto& part:supporting)
    {
        const auto anchor=repetition::companion(part,supporting);
        if(auto take=repetition::together(part,anchor,int(a.spectrum.size())*20))
        {
            alternatives[part.slot].push_back(std::move(take));
            ++total;
        }
    }
    // A clocked arrangement often has two voices sharing the same
    // articulation. Compare each independently with the decoded attack
    // and the full arrangement. It is common for a short stab and a
    // long pad to share just a few pitches in the same chord.
    std::vector<size_t> shared(count);
    std::vector<float> agreement(count);
    const auto extra=alternatives.size();
    if(phrases && phrases->similarity>.24f)
    {
        for(auto& phrase:phrases->lines)
        {
            if(phrase.notes.size()<3 || phrase.drums || phrase.stem!="other" ||
               phrase.family==choir || phrase.parameters.empty())continue;
            int matches=0;
            float strongest=0;
            size_t place=extra;
            for(auto& e:phrase.notes)
            {
                for(auto& part:song.lines)
                {
                    if(part.drums || !part.stem.starts_with("other"))continue;
                    if(repetition::played(part,e.start,e.key)){++matches;break;}
                }
            }
            const float coverage=float(matches)/phrase.notes.size();
            if(matches<3 || coverage<.24f)continue;
            bool masked=false;
            for(size_t j=0;j<extra;++j)
                for(auto& option:alternatives[j])
                    if(option->responseVotes>=8 && option->responseSupport>.41f &&
                       repetition::common(phrase,*option)>.63f)
                    {
                        masked=true;
                        break;
                    }
            if(masked)continue;
            for(size_t j=0;j<count;++j)
            {
                const auto& part=song.lines[j];
                if(part.drums || !part.stem.starts_with("other") || !part.voicing.empty() ||
                   part.responseSupport>.58f || part.fingerprint.custom)continue;
                const float recall=repetition::common(phrase,part);
                const float known=repetition::common(part,phrase);
                const float score=std::sqrt(recall*known)+.09f*(part.family==phrase.family);
                if(score>.17f && score>strongest){place=j;strongest=score;}
            }
            auto pick=std::make_shared<Line>(phrase);
            pick->aligned=matches;
            pick->confidence=std::min(phrase.confidence,.33f+.65f*coverage);
            // The first credible player can replace a single prediction.
            // For independent articulations or layers, evaluate a second
            // voice against silence, including all the other instruments.
            if(place<extra && !shared[place] && strongest>.37f)
            {
                ++shared[place];
                agreement[place]=strongest;
                alternatives[place].push_back(std::move(pick));
            }
            else
                alternatives.push_back({std::move(pick)});
            ++total;
        }
    }
    if(!direct)for(size_t i=0;i<count;++i)
    {
        auto& voice=song.lines[i];
        if(voice.family!=guitar || voice.drums)continue;
        auto measure=[&](const Line& probes,const presets::Patch& patch)
        {
            std::vector<float> audio;
            const auto frames=(probes.notes.back().end+365)/20;
            audition(probes,probes.program,{{0,frames}},probes.parameters,false,1,{},patch.match.recipe,&audio);
            return audio;
        };
        auto [keys,strings]=comping::split(voice,options,measure,[&]{if(report)report(.58);});
        if(!keys || !strings || strings->notes.empty())continue;
        bool present=false;
        for(auto& track:song.lines)
            if((isKeyboard(track.family) || track.family==sampler) &&
               repetition::common(*keys,track)>.40f)present=true;
        if(present)continue;
        alternatives[i].push_back(std::move(strings));
        alternatives.push_back({std::move(keys)});
        total+=2;
    }
    if(!total)return;
    // Include passages where a newly identified layer actually plays.
    Arrangement voices;
    for(auto& part:song.lines)
    {
        Line guide;
        guide.notes=part.notes;
        voices.lines.push_back(std::move(guide));
    }
    for(size_t i=count;i<alternatives.size();++i)
        voices.lines.push_back(*alternatives[i].front());
    const auto regions=selectSegments(a,voices);
    const Objective target(a,regions,1,true);
    Trials trials(alternatives.size());
    Comparisons batch;
    auto enqueue=[&](const Line& part)
    {
        batch.add(part,part.program,part.parameters,&part.presetInserts);
    };
    for(size_t i=0;i<trials.size();++i)
    {
        if(i<count)enqueue(song.lines[i]);
        for(auto& option:alternatives[i])enqueue(*option);
    }
    auto rendered=batch.listen(regions,[&](double fraction){
        if(report)report(.58+.42*fraction);
    });
    auto next=rendered.begin();
    for(size_t i=0;i<trials.size();++i)
    {
        auto take=[&]()
        {
            auto trial=std::move(*next++);
            target.evaluate(trial);
            return trial;
        };
        Trial original;
        if(i<count)original=take();
        // Give an extra layer a silent alternative. An existing part may
        // also be absent from every selected passage in a long song.
        if(original.features.size()!=target.source.size())
        {
            original.frames.resize(target.target.size());
            original.features.resize(target.source.size());
            original.power=0;
        }
        trials[i].push_back(std::move(original));
        if(i<count)
        {
            const auto& part=song.lines[i];
            const auto uncertain=part.stem.starts_with("other") && part.responseSupport<.33f &&
                                 part.voicing.empty() && !part.drums && !part.fingerprint.custom;
            if(uncertain)
            {
                // Instrumental leakage from a loud arpeggio can trigger
                // a second transcription. Charge it for duplicating
                // attacks also measured on an independent player.
                int confirmed=0,octaves=0;
                for(auto& e:part.notes)
                {
                    bool found=false,octave=false;
                    for(size_t j=0;j<alternatives.size() && !found;++j)
                        for(auto& candidate:alternatives[j])
                            if(candidate->responseVotes>=8 || (candidate->aligned>=6 && !candidate->voicing.empty()))
                            {
                                if(repetition::played(*candidate,e.start,e.key)){found=true;break;}
                                if(candidate->responseVotes>=20 && candidate->responseSupport>.44f)
                                    for(int shift:{12,24,36})
                                        octave=octave || repetition::played(*candidate,e.start,e.key-shift);
                            }
                    confirmed+=found;
                    octaves+=octave && !found;
                }
                const float overlap=float(confirmed)/std::max<size_t>(1,part.notes.size());
                const float echoes=float(confirmed+octaves)/std::max<size_t>(1,part.notes.size());
                if(overlap>.32f || (confirmed>=4 && echoes>.54f) ||
                   (phrases && part.confidence<.29f && part.similarity<.36f))
                {
                    Trial silence;
                    silence.frames.resize(target.target.size());
                    silence.features.resize(target.source.size());
                    trials[i].push_back(std::move(silence));
                    trials[i][0].preference=.003*overlap+.005*std::max(0.f,.42f-part.similarity);
                    // Reject a quiet transcription of the same clocked
                    // attacks and their overtones unless it contributes
                    // enough independent energy to improve the mix.
                    if(confirmed>=10 && echoes>.49f)
                        trials[i][0].preference+=.009*echoes*std::min(1.f,1.5f*overlap);
                }
            }
        }
        for(auto& option:alternatives[i])
        {
            auto v=take();
            if(i<count)++song.lines[i].previews;
            if(v.power<1.e-11 || v.adjustments.size()!=option->parameters.size())continue;
            // Small changes to short passages must outweigh the cost of
            // replacing a confirmed part with a more complex explanation.
            v.preference=i<count ? .00054+(option->excluded?.00045:0.) :
                .00035+.00094*(1.-option->confidence);
            if(option->aligned && !option->voicing.empty() && !option->responseVotes)
            {
                if(i>=count)v.preference*=.72;
                else v.preference-=.003*agreement[i];
            }
            if(option->recovered>=16 && option->responseVotes>=9 && option->responseSupport>.41f)
            {
                const auto evidence=std::min(1.,option->responseVotes/36.);
                if(i>=count)v.preference*=option->responseVotes>24?.035:.16;
                else if((option->variant==song.lines[i].variant ||
                        std::any_of(alternatives[i].begin(),alternatives[i].end(),[&](const auto& other){
                            return other->stem!="mix" && other->variant==option->variant;
                        })) && song.lines[i].notes.size()>option->notes.size()*1.45)
                    v.preference-=.010*evidence;
            }
            v.performance=option;
            trials[i].push_back(std::move(v));
        }
    }
    auto mix=compare(target,trials);
    // Compare a part against the voices that actually won the audition.
    // A note series present both in the accompaniment mask and in the
    // verified mix is not necessarily a separate player. Genuine unisons
    // (different attacks, sustained harmonies or two verified sources)
    // can justify themselves through their independent contribution.
    std::vector<double> benefit(trials.size(),-1);
    ComparisonsMatrix cache(target,trials);
    const auto silentIndex=[&](size_t i)
    {
        for(size_t j=0;j<trials[i].size();++j)
            if(trials[i][j].power<1.e-11 && !trials[i][j].performance)return j;
        return trials[i].size();
    };
    auto improvement=[&](size_t i,size_t silent)
    {
        auto pick=mix.indices;
        pick[i]=silent;
        return balance(target,trials,pick,&cache).error-mix.error;
    };
    for(size_t i=0;i<trials.size();++i)
    {
        const auto silent=silentIndex(i);
        if(silent==trials[i].size() || mix.indices[i]==silent)continue;
        const auto& trial=trials[i][mix.indices[i]];
        const auto& line=trial.performance?*trial.performance:song.lines[i];
        const bool additional=i>=count;
        if(line.drums || line.fingerprint.custom || !line.voicing.empty())continue;
        const auto change=improvement(i,silent);
        if(additional)
        {
            // A repeating filtered bass can match dozens of attacks in
            // another patch. Test whether the new part adds independently
            // audible detail, or just notes at the bass harmonics. Allow a
            // quiet parallel voice confirmed by a second verified phrase.
            bool paired=line.aligned>=8 && change>=.0005;
            size_t partials=0;
            size_t unisons=0;
            if(change<.006 && line.stem=="mix" && !paired && !line.notes.empty())
            {
                std::vector<bool> covered(line.notes.size());
                std::vector<bool> repeated(line.notes.size());
                for(size_t j=0;j<trials.size();++j)
                {
                    if(i==j)continue;
                    const auto& t=trials[j][mix.indices[j]];
                    if(t.power<1.e-11)continue;
                    const auto& other=t.performance?*t.performance:song.lines[j];
                    if(other.drums || other.stem=="vocals")continue;
                    // A weak extra synth can copy a sequence of exact
                    // attacks from several already separated players.
                    // Count each explained note just once.
                    if(j<count && change<.0012 && other.stem!="mix")
                        for(size_t k=0;k<line.notes.size();++k)
                            if(repetition::played(other,line.notes[k].start,line.notes[k].key))
                                repeated[k]=true;
                    const bool low=isBass(other.family) || other.stem=="bass";
                    const bool parallel=!low && other.responseVotes>=16 && other.aligned>=8;
                    if(!low && !parallel)continue;
                    for(int d:{0,7,12,19,24,28,31,36,-7,-12,-19,-24})
                    {
                        if(low && d<0)continue;
                        size_t votes=0;
                        for(size_t k=0;k<line.notes.size();++k)
                        {
                            const auto& n=line.notes[k];
                            if(!repetition::played(other,n.start,n.key-d))continue;
                            if(low)covered[k]=true;
                            ++votes;
                        }
                        if(parallel && d && votes>=12 && votes>=.6*line.notes.size())paired=true;
                    }
                }
                partials=std::count(covered.begin(),covered.end(),true);
                unisons=std::count(repeated.begin(),repeated.end(),true);
            }
            const bool ghost=!paired && line.stem=="mix" &&
                (change<.00057 || (change<.0038 && partials>.52*line.notes.size()) ||
                 (unisons>=8 && unisons>.48*line.notes.size()));
            const bool composite=change<.0075 && followsSeveralPlayers(line,song,trials,mix);
            if(ghost || composite || (change<.00064 && line.responseVotes<22 && line.responseSupport<.73f))
            {
                auto pick=mix.indices;
                pick[i]=silent;
                mix=balance(target,trials,pick,&cache);
            }
            continue;
        }
        if(change>.038 || trial.performance || line.responseVotes>2 ||
           !line.stem.starts_with("other") || line.notes.size()<5)continue;
        std::vector<const Line*> anchors;
        for(size_t j=0;j<trials.size();++j)
        {
            if(i==j)continue;
            const auto& t=trials[j][mix.indices[j]];
            if(t.power<1.e-11)continue;
            const auto& played=t.performance?*t.performance:song.lines[j];
            if(played.drums || played.stem=="vocals" || played.responseVotes<8 || played.responseSupport<.40f)continue;
            anchors.push_back(&played);
        }
        if(anchors.empty())continue;
        size_t together=0,harmonics=0;
        for(auto& n:line.notes)
        {
            bool exact=false,partial=false;
            for(auto* voice:anchors)
            {
                if(repetition::played(*voice,n.start,n.key)){exact=true;break;}
                if(voice->responseVotes>=18)
                    for(int offset:{12,19,24,36})
                        partial=partial || repetition::played(*voice,n.start,n.key-offset);
            }
            together+=exact;
            harmonics+=partial && !exact;
        }
        const auto shared=float(together)/line.notes.size();
        const auto covered=float(together+harmonics)/line.notes.size();
        if(together<4 || covered<.54f || (shared<.20f && line.confidence>.37f))continue;
        const auto cost=(.011f+.037f*shared+.013f*(1.f-line.confidence))*covered;
        if(change<cost)
        {
            auto pick=mix.indices;
            pick[i]=silent;
            mix=balance(target,trials,pick,&cache);
        }
    }
    for(size_t i=0;i<trials.size();++i)
    {
        const auto silent=silentIndex(i);
        if(silent<trials[i].size() && mix.indices[i]!=silent)
            benefit[i]=std::max(0.,improvement(i,silent));
    }
    for(size_t i=0;i<trials.size();++i)
    {
        const auto& trial=trials[i][mix.indices[i]];
        if(!trial.performance)
        {
            if(i<count)song.lines[i].contribution=float(benefit[i]);
            continue;
        }
        auto& part=i<count ? song.lines[i]:song.lines.emplace_back();
        const auto previews=i<count?part.previews:int(alternatives[i].size())+1;
        part=*trial.performance;
        part.previews=previews;
        part.contribution=float(benefit[i]);
        const auto profile=residual(target,trials,mix,i);
        part.gain=cap(mix.gain[i]*profile.lift,.00064f,12.f);
        part.eqDb.fill(0.f);
    }
    for(size_t i=count;i-->0;)
    {
        if(!mix.indices[i] || song.lines.size()<=1)continue;
        const auto& chosen=trials[i][mix.indices[i]];
        if(chosen.program<0 && !chosen.performance)song.lines.erase(song.lines.begin()+i);
    }
    if(report)report(1.);
}

#include "LayerMatch.h"
#include "ChoirLayer.h"
#include "KeyboardParts.h"
#include "CymbalResponse.h"

bool matchTexture(const Signal& pcm,const Selection& options,Arrangement& song,const Report& progress)
{
    if(!options.audition || options.solo || !options.harmony || options.drumsOnly ||
       options.instrument>=0 || options.requested.custom || options.requested.program>=0 ||
       !options.library.empty() || song.individual || song.pureTone || song.adagio)return false;
    const bool textureSelected=texture::choose(pcm,song,[&](double p){if(progress)progress(.78*p);});
    const bool phrasesSelected=options.original && phrases::apply(pcm,*options.original,song,
        options.autoInserts,[&](double p){if(progress)progress(.78+.22*p);});
    const bool chords=stabs::apply(pcm,song);
    return textureSelected || phrasesSelected || chords;
}

// Validate the continuous-tone interpretation by rendering the actual
// installed patches. Compare both orchestrations on identical passages,
// keeping the separated kit and any explicit source selection intact.
bool matchSustains(const Signal& pcm,const Analysis& analysis,const Selection& options,
                   Arrangement& song,const Report& report)
{
    if(!options.audition || options.solo || options.drumsOnly || !options.harmony ||
       options.instrument>=0 || options.requested.custom || !options.library.empty() ||
       song.individual || song.pureTone || analysis.spectrum.empty() ||
       std::count_if(song.lines.begin(),song.lines.end(),[](const Line& p){return !p.drums;})<2 ||
       std::any_of(song.lines.begin(),song.lines.end(),[](const Line& p){return p.stem=="vocals";}))
        return false;
    sustained::Layers layers;
    if(!sustained::analyse(pcm,layers,[&](double p){if(report)report(.12*p);}))return false;

    const int length=int(analysis.spectrum.size());
    std::vector<Segment> regions;
    if(length<1400)regions.push_back({0,length});
    else for(int i=0;i<6;++i)regions.push_back({(length-200)*i/5,200});
    Objective target(analysis,regions);
    Comparisons batch;
    for(auto& p:song.lines)batch.add(p,p.program,p.parameters,&p.presetInserts);

    // The choir and the section have different registers, starts and
    // expression. Only keep a supporting layer if it explains additional
    // energy once the other instruments have been rebalanced.
    std::vector<size_t> groups;
    using namespace sustained;
    const float swell=cap(layers.attack*.008f,.31f,1.3f);
    double side=0,mid=0;
    for(const auto& frame:target.target){side+=square(frame.side);mid+=square(frame.rms);}
    const float width=cap(float(std::sqrt(side/(mid+1.e-14))),0.f,.83f);
    // Preserve the mid/side balance of the ensemble without a long,
    // synthetic room. Keep the lowest register in the centre.
    layers.parts[section].pan=.83f*width;
    layers.parts[voices].pan=-.68f*width;
    layers.parts[doubling].pan=.28f*width;
    layers.parts[sustained::articulation].pan=-.24f*width;
    auto propose=[&](Part index,int family,std::initializer_list<std::string_view> names,bool shapeStrike=false)
    {
        auto& part=layers.parts[index];
        if(part.notes.empty())return;
        const bool low=index==foundation || index==doubling;
        const bool hit=index==sustained::articulation;
        for(int p=0;p<programCount();++p)
        {
            if(programFamily(p)!=family || std::find(names.begin(),names.end(),programName(p))==names.end())
                continue;
            Parameters values{{"Amp Attack",hit?.036f:low?.24f:swell},
                              {"Amp Release",hit?.39f+.86f*layers.decay:low?.87f:1.3f+.55f*swell},
                              {"Amp Sustain",hit?47.f+35.f*layers.decay:96.f},
                              {"Reverb Mix",0.f},{"FX Mix",low?0.f:cap(32.f*width,0.f,24.f)},{"Delay Send",0.f}};
            if(family==choir && shapeStrike)
            {
                const auto profile=std::find_if(references().begin(),references().end(),
                    [&](const auto& f){return f.program==p && f.choirDepth>0;});
                if(profile==references().end())continue;
                auto tone=voiceParameters(*profile,86.f);
                values.insert(tone.begin(),tone.end());
                values["Breath"]=32.f;
                values["Voice Spread"]=71.f;
            }
            if(hit)values["Amp Decay"]=.85f+2.15f*layers.decay;
            if(hit && shapeStrike)
            {
                // Estimate the transient colour after the sustained part
                // has been subtracted, leaving the patch's natural body.
                const float maximum=*std::max_element(layers.strike.begin(),layers.strike.end());
                if(maximum<1.e-6f)continue;
                for(size_t j=0;j<layers.strike.size();++j)
                    values["Match Partial "+std::to_string(j+1)]=
                        100.f*cap((.32f+.18f*j)*layers.strike[j]/maximum);
                values["Match Partial 16"]=14.f;
                values["Match Blend"]=73.f;
                values["Match Beating"]=23.f;
                values["Match Strike"]=92.f;
                values["Match Air"]=51.f;
                values["Match Decay"]=43.f-27.f*layers.decay;
                values["Match Damping"]=31.f-17.f*layers.decay;
            }
            batch.add(part,p,values);
            groups.push_back(index);
        }
    };
    propose(foundation,organ,{"Cathedral Principal","Soft Stops","Warm Diapason","Recorded Full Organ"});
    propose(foundation,strings,{"Recorded Cello Section"});
    propose(doubling,strings,{"Chamber Ensemble","Recorded Cello Section","Recorded Viola Section"});
    propose(doubling,organ,{"Soft Stops","Recorded Church Diapason"});
    propose(voices,choir,{"Solo Ah","Chamber Oo","Bright Ee","Mixed Choir","Hummed Mm"});
    propose(voices,choir,{"Chamber Oo","Mixed Choir"},true);
    propose(section,strings,{"Chamber Ensemble","Lush Section","Recorded Violin Section","Recorded Viola Section"});
    propose(section,organ,{"Recorded Full Organ"});
    for(const auto& f:references())if(f.recordings>0)
    {
        const bool shortNote=f.bowing==.5f || (f.recordedVoice>.5f && f.recordedVoice<.8f);
        const auto instrument=programFamily(f.program);
        if(instrument==choir && shortNote)continue;
        const auto role=instrument==choir?voices:shortNote?sustained::articulation:section;
        if(layers.parts[role].notes.empty())continue;
        auto settings=voiceParameters(f,0.f);
        settings["Amp Attack"]=shortNote?.02f:.17f;
        settings["Amp Release"]=shortNote?.7f:1.55f;
        settings["Amp Sustain"]=97.f;
        settings["FX Mix"]=cap(width*26.f,0.f,18.f);
        settings["Delay Send"]=settings["Reverb Mix"]=0.f;
        batch.add(layers.parts[role],f.program,settings);
        groups.push_back(role);
    }
    propose(sustained::articulation,organ,{"Bright Mixture","Recorded Full Organ","Cathedral Principal"});
    propose(sustained::articulation,organ,{"Bright Mixture","Cathedral Principal"},true);
    propose(sustained::articulation,mallets,{"Glockenspiel","Celesta","Recorded Orchestral Bells"});
    propose(sustained::articulation,mallets,{"Celesta"},true);
    propose(sustained::articulation,strings,{"Recorded Plucked Section"});
    auto rendered=batch.listen(regions,[&](double p){if(report)report(.12+.54*p);});
    Trials original,alternatives;
    Arrangement candidate=song;
    candidate.lines.clear();
    std::array<std::vector<Trial>,sustained::count> bins;
    for(size_t i=0;i<rendered.size();++i)
    {
        auto& take=rendered[i];
        target.evaluate(take);
        if(take.power<1.e-10)continue;
        if(i<song.lines.size())
        {
            original.emplace_back().push_back(std::move(take));
            if(song.lines[i].drums)
            {
                alternatives.push_back(original.back());
                candidate.lines.push_back(song.lines[i]);
            }
        }
        else
        {
            if(take.adjustments.count("Choir Depth"))
                take.profile=take.adjustments.at("Vowel")<30.f?"Full Ahs":"Symphonic Oohs";
            for(const auto& f:references())if(f.recordings && f.program==take.program)
            {
                const char* parameter=f.bowing>0?"Section Bowing":"Recorded Voice";
                const auto value=take.adjustments.find(parameter);
                const float selection=std::max({f.bowing,f.recordedVoice,f.adagioVoice,f.soloVoice});
                if(value!=take.adjustments.end() && std::abs(value->second-100.f*selection)<.1f &&
                   (f.adagioVoice<=0 || take.adjustments.count("Adagio Blend")) &&
                   (f.soloVoice<=0 || take.adjustments.count("Solo Bow Blend")))take.profile=f.name;
            }
            bins[groups[i-song.lines.size()]].push_back(std::move(take));
        }
    }
    if(original.empty() || bins[foundation].empty() || bins[voices].empty())return false;
    for(size_t i=0;i<sustained::count;++i)
    {
        if(bins[i].empty())continue;
        auto& part=layers.parts[i];
        part.program=bins[i].front().program;
        part.family=programFamily(part.program);
        part.previews=int(bins[i].size());
        for(auto& take:bins[i])
        {
            const auto score=float(dot(take.features,target.source)/std::sqrt(take.power*target.norm));
            part.choices.push_back({take.program,cap(score),cap(score)});
        }
        alternatives.push_back(std::move(bins[i]));
        candidate.lines.push_back(std::move(part));
    }
    if(report)report(.94);
    auto first=compare(target,original);
    auto mix=compare(target,alternatives);
    if(mix.error+.001>=first.error)return false;
    for(size_t i=0;i<alternatives.size();++i)
    {
        auto& line=candidate.lines[i];
        if(line.drums)continue;
        const auto& chosen=alternatives[i][mix.indices[i]];
        const auto share=square(mix.gain[i])*chosen.power/target.norm;
        if(share<.001){line.notes.clear();continue;}
        const auto profile=residual(target,alternatives,mix,i);
        line.family=programFamily(chosen.program);
        trackMix(line,chosen,profile,mix.gain[i],mix.error);
        line.fingerprint=measured(line.program,line.notes[line.notes.size()/2].key);
        if(!chosen.profile.empty())
            for(const auto& f:references())if(f.name==chosen.profile)line.fingerprint=f;
        addControls(line);
    }
    std::erase_if(candidate.lines,[](const Line& p){return p.notes.empty();});
    if(candidate.lines.size()<2)return false;
    candidate.similarity=cap(1.f-float(mix.error));
    candidate.layered=true;
    candidate.genre="Orchestral / sustained";
    candidate.genreSupport=std::min(.91f,candidate.similarity);
    song=std::move(candidate);
    if(options.original)
        spectral::refine(*options.original,analysis,options,song,[&](double p){
            if(report)report(.66+.34*p);
        });
    if(report)report(1.);
    return true;
}

void master(const Analysis& a,Arrangement& song,const Report& report)
{
    const auto count=song.lines.size();
    if(!count || song.similarity<=0.f)return;
    if(a.spectrum.empty())return;
    const std::vector<Segment> regions{{0,int(a.spectrum.size())}};
    const int stride=std::max(1,int(a.spectrum.size()+4499)/4500);
    const Objective target(a,regions,stride);
    // Each part needs its own continuous insert state. Audition independent
    // parts together, then evaluate and apply corrections in song order.
    Comparisons batch;
    size_t passes=count;
    for(const auto& part:song.lines)
    {
        batch.add(part,part.program,part.parameters,&part.inserts);
        if(!part.bowTarget.empty())++passes;
    }
    auto measured=batch.listen(regions,[&](double f){
        if(report)report(f*count/passes);
    },{},stride);
    size_t completed=count;
    Trials wet(count);
    for(size_t i=0;i<count;++i)
    {
        auto& part=song.lines[i];
        auto& p=measured[i];
        if(report)report(double(completed)/passes);
        const bool bowed=!part.bowTarget.empty();
        if(!p.bowResponse.empty())
        {
            auto revised=part;
            if(bow::adjust(revised,p.bowResponse))
            {
                auto take=audition(revised,revised.program,regions,revised.parameters,true,stride,[&](double f){
                    if(report)report((completed+f)/passes);
                });
                if(take.wetPower.size()==p.wetPower.size() &&
                   bow::loss(part.bowTarget,take.bowResponse)<.998*bow::loss(part.bowTarget,p.bowResponse))
                {
                    p=std::move(take);
                    part=std::move(revised);
                }
                ++part.previews;
            }
            part.bowTarget={};
            p.bowResponse={};
        }
        if(bowed)++completed;
        target.evaluate(p);
        if(p.power<1.e-11 || p.wetPower.size()!=a.spectrum.size())return;
        wet[i].push_back(std::move(p));
    }
    const auto mix=compare(target,wet);
    if(song.adagio)
    {
        // Fit the measured energy of each desk against that desk's actual
        // VST response, including the natural bow rise and release. One
        // shared correction follows the original orchestral crescendo.
        const size_t n=a.spectrum.size();
        std::vector<float> goal(n),captured(n);
        double side=0,wide=0,total=0,synth=0;
        if(song.bowedFraction.size()!=n)return;
        for(size_t t=0;t<n;++t)
        {
            const float audible=song.bowedFraction[t];
            goal[t]=audible*(square(a.spectrum[t].rms)+square(a.spectrum[t].side));
            total+=goal[t];
            side+=audible*square(a.spectrum[t].side);
        }
        for(const auto& part:song.lines)
        {
            if(part.referencePower.size()!=n)return;
            for(size_t t=0;t<n;++t)captured[t]+=part.referencePower[t];
        }
        std::vector<std::vector<float>> contours(count,std::vector<float>(n));
        for(size_t i=0;i<count;++i)
        {
            auto& part=song.lines[i];
            part.gain=1.f;
            const auto& power=wet[i][0].wetPower;
            auto& curve=contours[i];
            const float floor=1.e-12f+*std::max_element(power.begin(),power.end())*.0003f;
            for(size_t t=0;t<n;++t)
            {
                const auto current=localPower(power,t,1);
                const bool single=part.parameters.count("Solo Bow Blend")!=0;
                const auto portion=single ? .50f*(part.referencePower[t]+part.referencePower[std::min(t+1,n-1)]) :
                                            localPower(part.referencePower,t,1);
                const auto lift=cap(localPower(goal,t,2)/(localPower(captured,t,2)+1.e-14f),.04f,3.2f);
                const auto measured=single ? .74f*power[t]+.26f*current : current;
                curve[t]=std::min(9.f,std::sqrt(portion*lift/(measured+floor)));
            }
        }
        // Match the contribution of overlapping registers against their
        // actual pitch energy, retaining the measured ensemble swells.
        pitchBalance(song,wet,a,contours);
        // A momentary dip between recorded players should not become a
        // fader spike. Keep the rest boundaries, smooth within each bow,
        // then compensate the whole section for the source crescendo.
        std::vector<float> predicted(n);
        for(size_t i=0;i<count;++i)
        {
            const auto& power=wet[i][0].wetPower;
            auto& curve=contours[i];
            if(song.lines[i].family==strings)
            {
                const auto before=curve;
                for(size_t t=0;t<n;++t)
                {
                    if(before[t]<=0)continue;
                    float sum=0,weight=0;
                    for(int k=std::max(0,int(t)-3);k<=std::min(int(n)-1,int(t)+3);++k)
                    {
                        if(before[k]<=0)continue;
                        const float w=float(4-std::abs(k-int(t)))*std::sqrt(power[k]+1.e-14f);
                        sum+=w*before[k];
                        weight+=w;
                    }
                    curve[t]=.38f*before[t]+.62f*sum/(weight+1.e-13f);
                }
            }
            for(size_t t=0;t<n;++t)predicted[t]+=square(curve[t])*power[t];
        }
        for(size_t t=0;t<n;++t)
        {
            const float factor=cap(std::sqrt((localPower(goal,t,1)+1.e-11f)/
                                              (localPower(predicted,t,1)+1.e-11f)),.73f,1.26f);
            for(auto& curve:contours)curve[t]*=factor;
        }
        for(size_t i=0;i<count;++i)
        {
            auto& part=song.lines[i];
            const auto& response=wet[i][0];
            const auto& power=response.wetPower;
            auto& curve=contours[i];
            double sum=0;
            for(size_t t=0;t<n;++t)sum+=square(curve[t])*power[t];
            const auto gain=std::max(.001f,*std::max_element(curve.begin(),curve.end()));
            part.gain=gain;
            for(auto& v:curve)v/=gain;
            writeCurve(part.contour,curve,.006f,0.f,1.f,10,20,true);
            synth+=sum;
            wide+=sum*response.wetSide/(std::accumulate(power.begin(),power.end(),0.)+1.e-12);
            ++part.previews;
        }
        const auto scale=cap(float(std::sqrt(total/(synth+1.e-14))),.55f,1.8f);
        for(auto& part:song.lines)part.gain=cap(part.gain*scale,.00064f,12.f);
        song.width=cap(float(std::sqrt(side/(wide*square(scale)+1.e-12))),0.f,1.85f);
        song.similarity=cap(1.f-float(mix.error));
        return;
    }
    for(size_t i=0;i<count;++i)
    {
        const auto profile=residual(target,wet,mix,i);
        auto& part=song.lines[i];
        const float anchor=(count>1 && (part.responseVotes>=3 || !part.voicing.empty()) && part.similarity>.45f)?
            .31f*part.gain:0.f;
        // A 20 ms broad-band fit can assign a brief resonance to a
        // simultaneous hi-hat. Keep it near the onset-based estimate.
        const float fitted=std::max(anchor,mix.gain[i]*profile.lift);
        part.gain=part.resonantPhrase?cap(fitted,.74f*part.gain,1.35f*part.gain):
            cap(fitted,.00064f,12.f);
    }
    dynamics(song,wet,a);
    song.similarity=cap(1.f-float(mix.error));
}
} // namespace aims::rebuild::performance
