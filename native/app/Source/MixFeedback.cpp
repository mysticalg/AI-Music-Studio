#include "MixFeedback.h"
#include "NativeVstHostSession.h"
#include "RebuildSession.h"
#include <juce_events/juce_events.h>
#include <algorithm>
#include <cmath>
#include <numeric>
#include <cstring>
#include <map>

namespace aims::rebuild
{
namespace
{
using juce::Array;
using juce::var;
using juce::String;
using performance::Response;
using performance::Report;
using Frames=std::vector<Response>;
using Values=std::vector<double>;
using Bands=std::array<double,performance::mixBands>;
using Operations=Array<var>;
constexpr int block=256,sampleRate=48000;
constexpr double small=1.e-16;
double squared(double v){return v*v;}
double ratioDb(double a,double b){return 10.*std::log10((a+small)/(b+small));}
void set(var& value,const juce::Identifier& key,const var& item)
{
    value.getDynamicObject()->setProperty(key,item);
}

struct ReleaseSession
{
    void operator()(NativeVstHostSession* session)const
    {
        juce::MessageManager::callSync([session]{delete session;});
    }
};

// The import worker never touches the running sequencer, audio device
// or any live processor. VST creation and teardown stay on the message
// thread. The audio loop is cancellable even during a long project.
Frames playback(const Operations& ops,int count,const Report& progress)
{
    std::unique_ptr<NativeVstHostSession,ReleaseSession> renderer;
    juce::MessageManager::callSync([&]
    {
        ProjectFileData data;
        if(makeSession(ops,data).failed())return;
        data.project.loopEnabled=false;
        data.project.metronomeEnabled=false;
        auto session=std::make_unique<NativeVstHostSession>(true);
        if(session->ensureCreated(sampleRate,block).failed() ||
           session->setAudioEngineState(data.project).failed() ||
           session->startAudioEngine(0).failed())return;
        renderer.reset(session.release());
    });
    if(!renderer)return {};
    juce::ScopedNoDenormals noDenormals;
    // Four frames on each side cover the spectral window. Always
    // advance the renderer in export-sized blocks, including at joins.
    constexpr int hop=sampleRate/50,chunk=256,overlap=4,padding=128;
    constexpr int capacity=(chunk+2*overlap)*hop+2*padding;
    constexpr int retained=2*overlap*hop+2*padding;
    static_assert(chunk*hop%block==0 && overlap*hop%block==0);
    juce::AudioBuffer<float> audio(2,capacity);
    audio.clear();
    Frames result;
    result.reserve(count);
    int rendered=0;
    for(int first=0;first<count;first+=chunk)
    {
        const int frames=std::min(chunk,count-first);
        if(first)
            for(int c=0;c<2;++c)
            {
                auto* channel=audio.getWritePointer(c);
                std::memmove(channel,channel+chunk*hop,retained*sizeof(float));
                std::fill(channel+retained,channel+capacity,0.f);
            }
        const int end=std::min(count,first+frames+overlap)*hop;
        while(rendered<end)
        {
            if(progress && rendered%(block*64)==0)progress(double(rendered)/(count*hop));
            const int offset=padding+(overlap-first)*hop+rendered;
            const int take=std::min(block,end-rendered);
            if(renderer->renderBridgeBlock(audio.getWritePointer(0)+offset,
                                           audio.getWritePointer(1)+offset,take).failed())return {};
            rendered+=take;
        }
        const int length=frames+2*overlap;
        performance::Signal buffer((length*performance::hop-.25)/performance::rate,sampleRate,true);
        buffer.append(audio.getReadPointer(0)+padding,audio.getReadPointer(1)+padding,
                      0,length*performance::hop);
        const auto measured=performance::measure(buffer);
        result.insert(result.end(),measured.begin()+overlap,measured.begin()+overlap+frames);
    }
    if(progress)progress(1.);
    return result;
}

struct Meter
{
    Values level,prefix{0.};
    // Keep the temporal distribution. A long pad can match the mean
    // spectrum perfectly while missing every short attack.
    std::vector<std::array<float,performance::mixBands>> energy;
    std::vector<std::array<float,96>> pitches;
    Bands bands{};
    double mid=0,side=0,peak=0;
    explicit Meter(const Frames& frames)
    {
        level.reserve(2*frames.size());
        prefix.reserve(2*frames.size()+1);
        energy.reserve(frames.size());
        pitches.reserve(frames.size());
        for(const auto& f:frames)
        {
            energy.push_back(f.energy);
            pitches.push_back(f.pitches);
            const double l=squared(f.rms),r=squared(f.side);
            mid+=l;
            side+=r;
            for(size_t j=0;j<bands.size();++j)bands[j]+=squared(f.energy[j]);
            for(double fraction:{double(f.firstHalf),1.-double(f.firstHalf)})
            {
                const double v=2.*(l+r)*fraction;
                level.push_back(v);
                prefix.push_back(prefix.back()+v);
                peak=std::max(peak,v);
            }
        }
    }
    double total()const{return mid+side;}
    double average(int t,int radius)const
    {
        const int a=std::max(0,t-radius),b=std::min(int(level.size()),t+radius+1);
        return (prefix[b]-prefix[a])/(b-a);
    }
    double width()const{return std::clamp(ratioDb(side,mid),-52.,12.);}
};

struct Error
{
    double envelope=0,shape=0,colour=0,width=0,level=0,bandTime=0,pitchTime=0;
    double cost()const
    {
        return envelope+.42*shape+.10*colour+.025*width+.13*level+2.4*bandTime+1.8*pitchTime;
    }
    var describe()const
    {
        var result(new juce::DynamicObject());
        set(result,"envelope_rmse_db",envelope);
        set(result,"phrase_rmse_db",shape);
        set(result,"spectrum_rmse_db",colour);
        set(result,"band_time_error",bandTime);
        set(result,"pitch_time_error",pitchTime);
        set(result,"width_error_db",width);
        set(result,"level_error_db",level);
        return result;
    }
};

Error compare(const Meter& target,const Meter& played,int available)
{
    Error value;
    double mass=0;
    const double floor=target.peak*.0016+small;
    for(int i=0;i<int(target.level.size());++i)
    {
        const double weight=std::sqrt(std::max(target.level[i],played.level[i]));
        mass+=weight;
        value.envelope+=weight*squared(ratioDb(target.level[i]+floor,played.level[i]+floor));
        value.shape+=weight*squared(ratioDb(target.average(i,7)+floor,played.average(i,7)+floor));
    }
    value.envelope=std::sqrt(value.envelope/(mass+small));
    value.shape=std::sqrt(value.shape/(mass+small));
    const auto offset=ratioDb(target.total(),played.total());
    value.level=std::abs(offset);
    value.width=std::abs(target.width()-played.width());
    for(int b=0;b<available;++b)
    {
        const auto a=target.bands[b]+target.total()*1.e-5;
        const auto c=played.bands[b]+played.total()*1.e-5;
        value.colour+=squared(ratioDb(a,c)-offset);
    }
    value.colour=std::sqrt(value.colour/std::max(1,available));
    auto relative=[](const auto& original,const auto& trial,int bins)
    {
        double sum=0,reference=0;
        for(size_t t=0;t<original.size();++t)
            for(int j=0;j<bins;++j)
            {
                sum+=squared(double(original[t][j])-trial[t][j]);
                reference+=squared(original[t][j]);
            }
        return reference>1.e-12?std::sqrt(sum/reference):0.;
    };
    value.bandTime=relative(target.energy,played.energy,available);
    value.pitchTime=relative(target.pitches,played.pitches,96);
    return value;
}

struct Correction
{
    Values gain;
    std::array<double,7> eq{};
    double width=1.;
    Correction(const Meter& target,const Meter& played,int available)
    {
        const double floor=target.peak*.0016+small;
        gain.reserve(target.level.size());
        for(int i=0;i<int(target.level.size());++i)
        {
            const auto db=[&](int radius){
                return ratioDb(target.average(i,radius)+floor,played.average(i,radius)+floor);
            };
            // Preserve the attack while responding to ducking and tails.
            // A missing note cannot be restored by boosting near silence.
            const double near=played.average(i,1);
            const double trust=near/(near+.32*floor);
            const double dbGain=trust*std::clamp(.43*db(0)+.31*db(1)+.17*db(4)+.06*db(14),-6.,4.);
            gain.push_back(std::pow(10.,dbGain*.05));
        }
        if(played.side>played.mid*1.e-6)
            width=std::pow(10.,.05*std::clamp(.84*(target.width()-played.width()),-4.,4.));
        constexpr double centres[]{55,125,300,700,1700,3900,9600};
        for(size_t i=0;i<eq.size();++i)
        {
            double a=0,c=0;
            for(int b=0;b<available;++b)
            {
                const double frequency=b<performance::bands ?
                    31.25*std::exp2(.5*(b+.5)):b==performance::bands?9200.:13800.;
                const double weight=std::max(0.,1.-std::abs(std::log2(frequency/centres[i])));
                a+=target.bands[b]*weight;
                c+=played.bands[b]*weight;
            }
            if(a<target.total()*1.e-6 || c<played.total()*1.e-6)continue;
            const double delta=ratioDb(a,c)-ratioDb(target.total(),played.total());
            if(std::abs(delta)>.52)eq[i]=std::clamp(.51*delta,-2.8,2.8);
        }
    }
};


// Preserve all the existing variation by evaluating the track's own
// fader first. Simplify the result in fader units, so sustained notes
// with little change don't acquire thousands of redundant points.
var adjustedLane(const var& lane,double fader,const Values& gain,double bpm)
{
    const auto* source=lane.getArray();
    const auto hasPoints=source && !source->isEmpty();
    const double ticks=bpm*8.;
    int left=0;
    auto sample=[&](int tick)
    {
        if(!hasPoints)return fader;
        while(left+1<source->size() && int(source->getReference(left+1)[0])<=tick)++left;
        const auto& a=source->getReference(left);
        if(left+1>=source->size() || int(a[0])>=tick)return double(a[1]);
        const auto& b=source->getReference(left+1);
        const double fraction=double(tick-int(a[0]))/std::max(1,int(b[0])-int(a[0]));
        return std::lerp(double(a[1]),double(b[1]),fraction);
    };
    Array<var> points;
    const auto tickAt=[&](size_t i){return int(std::round((double(i)+.5)*.01*ticks));};
    Values curve;
    curve.reserve(gain.size());
    for(size_t i=0;i<gain.size();++i)
        curve.push_back(std::clamp(gain[i]*sample(tickAt(i)),0.,1.5));
    auto put=[&](size_t i){points.add(var(Array<var>{var(tickAt(i)),var(curve[i])}));};
    size_t start=0;
    put(start);
    while(start+1<curve.size())
    {
        double minimum=-1.e9,maximum=1.e9;
        size_t j=start+1;
        for(;j<curve.size();++j)
        {
            const double dt=tickAt(j)-tickAt(start);
            const double diff=curve[j]-curve[start];
            if(diff<dt*minimum || diff>dt*maximum)break;
            minimum=std::max(minimum,(diff-.009)/dt);
            maximum=std::min(maximum,(diff+.009)/dt);
        }
        start=j-1;
        put(start);
    }
    return var(points);
}

void correct(Operations& ops,const Correction& delta,double bpm,bool width)
{
    std::map<int,double> faders;
    for(auto& op:ops)
    {
        const auto action=op["op"].toString();
        if(action=="mix")faders[int(op["track"])]=double(op["volume"]);
        if(action=="automation" && op["target"].toString()=="volume")
        {
            auto at=faders.find(int(op["track"]));
            if(at==faders.end())continue;
            set(op,"points",adjustedLane(op["points"],at->second,delta.gain,bpm));
            faders.erase(at);
        }
        if(action=="master" && width)
            set(op,"stereo_width",std::clamp(double(op["stereo_width"])*delta.width,0.,2.));
        if(action=="fx")
            if(const auto* rack=op["chain"].getArray())
                for(const auto& insert:*rack)
                {
                    if(insert["id"].toString()!="AI Parametric EQ")continue;
                    auto values=insert["values"];
                    if(double(values["Parametric EQ Mode"])!=100.)continue;
                    for(size_t j=0;j<delta.eq.size();++j)
                    {
                        const juce::Identifier key("Param EQ Gain "+String(int(j)+1));
                        if(values.hasProperty(key))
                            set(values,key,std::clamp(double(values[key])+delta.eq[j]*100./36.,0.,100.));
                    }
                }
    }
    for(auto [track,fader]:faders)
    {
        auto points=adjustedLane({},fader,delta.gain,bpm);
        var op(new juce::DynamicObject());
        set(op,"op","automation");
        set(op,"track",track);
        set(op,"target","volume");
        set(op,"points",points);
        ops.add(op);
    }
}
} // namespace

var matchMix(Operations& ops,const performance::Analysis& target,double bpm,bool width,const Report& report)
{
    const int frames=int(target.spectrum.size());
    if(frames<12 || bpm<20 || !std::isfinite(bpm))return {};
    const int available=std::clamp(target.availableBands,1,performance::mixBands);
    const Meter original(target.spectrum);
    if(!(original.total()>small))return {};
    const Meter first(playback(ops,frames,[&](double f){if(report)report(.5*f);}));
    if(first.level.size()!=original.level.size() || !(first.total()>small))return {};
    const auto before=compare(original,first,available);
    var info(new juce::DynamicObject());
    set(info,"accepted",false);
    set(info,"before",before.describe());
    if(before.envelope<.12 && before.colour<.6 && before.width<.45)return info;

    // A JUCE var normally shares its nested objects. Clone them so
    // declining a trial really does leave the first mix untouched.
    Operations attempt;
    for(const auto& op:ops)attempt.add(op.clone());
    correct(attempt,Correction(original,first,available),bpm,width);
    const Meter second(playback(attempt,frames,[&](double f){if(report)report(.5+.5*f);}));
    if(second.level.size()!=original.level.size() || !(second.total()>small))return info;
    const auto after=compare(original,second,available);
    set(info,"trial",after.describe());
    if(after.cost()+.008<before.cost() && after.envelope<=before.envelope+.025 &&
       after.shape<=before.shape+.09 && after.colour<=before.colour+.3 &&
       after.width<=before.width+.8 && after.level<=before.level+.24 &&
       after.bandTime<=before.bandTime+.004 && after.pitchTime<=before.pitchTime+.006)
    {
        ops.swapWith(attempt);
        set(info,"accepted",true);
    }
    return info;
}
} // namespace aims::rebuild
