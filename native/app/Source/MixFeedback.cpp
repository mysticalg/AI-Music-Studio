#include "MixFeedback.h"
#include "InstrumentMatch.h"
#include "NativeVstHostSession.h"
#include "RebuildSession.h"
#include <juce_events/juce_events.h>
#include <juce_dsp/juce_dsp.h>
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

// The regular 96 ms spectrum averages a hat's stick attack and its
// decay together. Keep just two stereo power readings every 5 ms while
// auditioning the kit. Use identical windows on the input and playback.
struct StrokeBands
{
    std::vector<std::array<float,2>> readings;
    void append(const performance::Signal& pcm,int first,int frames)
    {
        constexpr int width=240,step=performance::hop/4;
        juce::dsp::FFT fft(8);
        std::array<float,width> window{};
        std::array<float,512> buffer{};
        for(int i=0;i<width;++i)
            window[i]=float((1.-std::cos(juce::MathConstants<double>::twoPi*i/width))/width);
        for(int t=4*first;t<4*(first+frames);++t)
        {
            const int start=t*step-width/2;
            std::array<float,2> power{};
            for(const auto* source:{&pcm.mid,&pcm.side})
            {
                if(source->empty())continue;
                buffer.fill(0.f);
                for(int j=std::max(0,-start);j<std::min(width,int(source->size())-start);++j)
                    buffer[j]=window[j]*(*source)[start+j];
                fft.performFrequencyOnlyForwardTransform(buffer.data(),true);
                // Shell and wires at 750 Hz to 4 kHz, metal at 4 to 7.5 kHz.
                for(int k=12;k<120;++k)power[k>=64]+=buffer[k]*buffer[k];
            }
            readings.push_back(power);
        }
    }
    double mean(int band,int t,int first,int end)const
    {
        double sum=0;
        for(int j=first;j<end;++j)sum+=readings[t+j][band];
        return sum/(end-first);
    }
};

// For a solo part, separate a consistent signed pan from uncorrelated
// stereo detail. A width meter alone would boost the room sound to
// compensate for a misplaced instrument.
struct StereoImage
{
    double mid=0,cross=0,side=0;
    void add(const performance::Signal& s,size_t begin,size_t count)
    {
        if(s.mid.size()!=s.side.size())return;
        const auto stop=std::min(s.mid.size(),begin+count);
        for(size_t i=begin;i<stop;++i)
        {
            const double m=s.mid[i],d=s.side[i];
            mid+=m*m;
            cross+=m*d;
            side+=d*d;
        }
    }
    double position()const{return cross/(mid+small);}
    double diffuse()const{return std::sqrt(std::max(0.,side/(mid+small)-squared(position())));}
    void place(Operations& ops,const StereoImage& played,double width)const
    {
        if(mid<=small || played.mid<=small || width<.5 || std::abs(position())<.02 ||
           squared(cross)<.90*mid*side)return;
        const double spread=played.diffuse()>.002 ? std::clamp(width*diffuse()/played.diffuse(),.75,1.25):1.;
        const double shift=position()/spread-played.position()/width;
        if(std::abs(shift)>.30 || std::abs(shift)<.01)return;
        for(auto& op:ops)
        {
            if(op["op"].toString()=="master")set(op,"stereo_width",spread);
            if(op["op"].toString()=="mix")
                set(op,"pan",std::clamp(double(op["pan"])-1.27323954*std::atan(shift),-.95,.95));
        }
    }
};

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
Frames playback(const Operations& ops,int count,const Report& progress,StrokeBands* strokes=nullptr,
                StereoImage* image=nullptr)
{
    if(progress)progress(0.);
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
        if(image)image->add(buffer,overlap*performance::hop,frames*performance::hop);
        if(strokes)strokes->append(buffer,overlap,frames);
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

// Compare the level-normalised spectrum at repeated note attacks with
// the following body. Two interleaved sets of strokes must agree before
// changing a band. A bright isolated cymbal should not revoice a piano.
using Curve=std::array<double,7>;
constexpr Curve centres{55,125,300,700,1700,3900,9600};

double spectralWeight(int band,double centre)
{
    const double frequency=band<performance::bands?
        31.25*std::exp2(.5*(band+.5)):band==performance::bands?9200.:13800.;
    return std::max(0.,1.-std::abs(std::log2(frequency/centre)));
}

struct Articulation
{
    std::array<Bands,2> hit{},body{};
    std::array<double,2> fast{},sustain{};
    void add(const Meter& meter,int t,int fold,int available)
    {
        // An onset can straddle a frame edge. Reserve the first
        // 40 ms for the stroke and leave the next frame as a guard.
        for(int i=t;i<=t+6;++i)
        {
            if(i==t+2)continue;
            const bool transient=i<t+2;
            auto& bins=transient?hit[fold]:body[fold];
            auto& total=transient?fast[fold]:sustain[fold];
            for(int j=0;j<available;++j)
            {
                const double value=squared(meter.energy[i][j]);
                bins[j]+=value;
                total+=value;
            }
        }
    }
    double contrast(int fold,double centre,int available)const
    {
        double peak=0,tail=0;
        for(int j=0;j<available;++j)
        {
            const auto w=spectralWeight(j,centre);
            peak+=w*hit[fold][j];
            tail+=w*body[fold][j];
        }

        constexpr double floor=.0008;
        return ratioDb(peak/fast[fold]+floor,tail/sustain[fold]+floor);
    }
};

struct AttackTrial
{
    std::map<int,Curve> moves;
    std::vector<bool> regions;
    AttackTrial(const performance::Arrangement& parts,const Meter& target,const Meter& played,int available)
        :regions(target.energy.size(),false)
    {
        int track=-1;
        for(const auto& part:parts.lines)
        {
            if(part.notes.empty())continue;
            ++track;
            if(!part.drums && !performance::isStruck(part.family) && part.family!=performance::guitar &&
               part.family!=performance::bassGuitar && part.family!=performance::uprightBass &&
               part.family!=performance::strings && part.family!=performance::violin)continue;
            std::vector<int> times;
            for(const auto& note:part.notes)
            {
                const int t=std::max(0,note.start/20);
                if(t+6>=int(target.energy.size()))continue;
                if((part.family==performance::strings || part.family==performance::violin)
                    && note.end-note.start>620)continue;
                if(target.average(t*2+1,1)<.004*target.peak ||
                   played.average(t*2+1,1)<.004*played.peak)continue;
                times.push_back(t);
            }
            std::sort(times.begin(),times.end());
            Articulation original,trial;
            int votes=0,last=-10;
            for(int t:times)
            {
                if(t-last<4)continue;
                last=t;
                original.add(target,t,votes%2,available);
                trial.add(played,t,votes%2,available);
                ++votes;
            }
            if(votes<5)continue;
            bool tails=true;
            for(int fold=0;fold<2;++fold)
                for(const auto* envelope:{&original,&trial})
                    if(envelope->fast[fold]<small || envelope->sustain[fold]<.008*envelope->fast[fold])
                        tails=false;
            if(!tails)continue;
            Curve knobs{};
            bool adjusted=false;
            for(size_t b=0;b<knobs.size();++b)
            {
                auto difference=[&](int fold)
                {
                    return original.contrast(fold,centres[b],available)-trial.contrast(fold,centres[b],available);
                };
                const double a=difference(0),c=difference(1);
                if(a*c<=0. || std::min(std::abs(a),std::abs(c))<.6)continue;
                knobs[b]=std::clamp(.34*(a+c),-4.,4.);
                adjusted=true;
            }
            if(!adjusted)continue;
            moves.emplace(track,knobs);
            for(int t:times)regions[t]=regions[t+1]=true;
        }
    }

    int apply(Operations& ops)const
    {
        int count=0;
        for(auto& op:ops)
        {
            if(op["op"].toString()!="fx")continue;
            auto it=moves.find(int(op["track"]));
            if(it==moves.end())continue;
            if(auto* rack=op["chain"].getArray())
                for(const auto& insert:*rack)
                {
                    if(insert["id"].toString()!="AI Parametric EQ")continue;
                    auto values=insert["values"];
                    if(double(values["Parametric EQ Mode"])!=100.)continue;
                    // Only tune the known seven-band correction. Never
                    // reinterpret an insert loaded from a named patch.
                    bool standard=true;
                    for(size_t j=0;j<centres.size();++j)
                    {
                        const double hz=20.+19980.*std::pow(double(values[juce::Identifier("Param EQ Freq "+String(int(j)+1))])/100.,1./.28);
                        if(std::abs(hz-centres[j])>1.)standard=false;
                    }
                    if(!standard)continue;
                    for(size_t j=0;j<it->second.size();++j)
                        if(it->second[j]!=0.)
                            set(values,"Param EQ Attack "+String(int(j)+1),50.+it->second[j]*100./24.);
                    ++count;
                }
        }
        return count;
    }

    double error(const Meter& target,const Meter& played,int available)const
    {
        double sum=0,mass=0;
        for(size_t t=0;t<regions.size();++t)
            if(regions[t])
                for(int j=0;j<available;++j)
                {
                    sum+=squared(double(target.energy[t][j])-played.energy[t][j]);
                    mass+=squared(target.energy[t][j]);
                }
        return std::sqrt(sum/(small+mass));
    }
};

// Check each recovered snare against its place in the complete mix.
// Keep the velocity edits only when replay improves the accent errors
// without a material loss of pitch, colour or whole-mix dynamics.
struct SnareBalance
{
    std::vector<int> times;
    static double attack(const Meter& m,int t)
    {
        // Four 20 ms frames, approximately 800 Hz to 4 kHz. Refer to
        // the local programme level so mastering gain cancels out.
        double energy=0;
        for(int j=t;j<t+4;++j)
        {
            energy+=.60*squared(m.energy[j][9]);
            for(int k=10;k<14;++k)energy+=squared(m.energy[j][k]);
        }
        return ratioDb(energy*.25,m.average(2*t,1000));
    }

    int apply(Operations& ops,const performance::Arrangement& parts,const Meter& target,
              const Meter& played,double bpm)
    {
        int edits=0;
        for(auto& op:ops)
        {
            if(op["op"].toString()!="pattern")continue;
            const auto track=size_t(int(op["track"]));
            if(track>=parts.lines.size() || !parts.lines[track].backbeatLayer)continue;
            auto* notes=op["notes"].getArray();
            if(!notes)continue;
            for(auto& row:*notes)
            {
                auto* fields=row.getArray();
                if(!fields || fields->size()!=4 || int(row[2])!=39)continue;
                const auto t=int(std::round((int(op["start"])+int(row[0]))*50./(8.*bpm)));
                if(t<0 || t+4>int(target.energy.size()) || target.average(2*t+3,3)<target.peak*.0001)continue;
                const double delta=attack(target,t)-attack(played,t);
                times.push_back(t);
                if(std::abs(delta)<.32)continue;
                const double db=std::clamp(.65*delta,-3.8,2.3);
                const int velocity=std::clamp(int(std::lround(int(row[3])*std::pow(10.,.05*db))),1,127);
                if(velocity==int(row[3]))continue;
                fields->set(3,var(velocity));
                ++edits;
            }
        }
        return edits;
    }
    double error(const Meter& target,const Meter& played)const
    {
        double sum=0;
        for(int t:times)sum+=std::abs(attack(target,t)-attack(played,t));
        return sum/std::max<size_t>(1,times.size());
    }
};

// A cymbal can be too sharp while the snare underneath lacks attack.
// Compare each pad in its own band against the surrounding programme.
// Only change the existing attack velocities, keeping the groove intact.
struct KitAttacks
{
    struct Hit {int frame,first,end;};
    std::vector<Hit> hits;
    static int findKit(const performance::Arrangement& parts)
    {
        int track=-1;
        for(size_t i=0;i<parts.lines.size();++i)
        {
            const auto& line=parts.lines[i];
            if(!line.drums || line.notes.empty())continue;
            // Two different kits on the same beat make attribution ambiguous.
            if(track>=0 || line.family!=performance::pads || line.waveformFit>0.f ||
               !line.voicing.empty() || line.fingerprint.custom || line.notes.size()<24)return -1;
            track=int(i);
        }
        return track;
    }

    static double power(const Meter& m,const Hit& h,int offset)
    {
        double sum=0;
        for(int k=h.first;k<h.end;++k)sum+=squared(m.energy[h.frame+offset][k]);
        return sum;
    }
    static double front(const Meter& m,const Hit& h)
    {
        return .30*power(m,h,0)+.50*power(m,h,1)+.20*power(m,h,2);
    }
    static double accent(const Meter& m,const Hit& h)
    {
        // Discount ringing notes already present before the strike.
        // Retain a floor for rolls and hits over sustained bass.
        const double early=front(m,h);
        const double prior=.5*(power(m,h,-2)+power(m,h,-1));
        const double local=m.average(2*h.frame,1000);
        return ratioDb(std::max(.22*early,early-.60*prior)+.0001*local,local);
    }
    static double contrast(const Meter& m,const Hit& h)
    {
        return ratioDb(front(m,h),.5*(power(m,h,3)+power(m,h,4)));
    }
    int apply(Operations& ops,int track,bool layered,const Meter& target,const Meter& played,double bpm)
    {
        int edits=0;
        double slope[2]{};
        int accents=0;
        for(auto& op:ops)
        {
            if(op["op"].toString()!="pattern" || int(op["track"])!=track)continue;
            auto* notes=op["notes"].getArray();
            if(!notes)continue;
            for(auto& row:*notes)
            {
                auto* fields=row.getArray();
                if(!fields || fields->size()!=4)continue;
                const int t=int(std::round((int(op["start"])+int(row[0]))*50./(8.*bpm)));
                if(t<2 || t+4>=int(target.energy.size()) ||
                   target.average(2*t+2,2)<target.peak*.0001 || played.average(2*t+2,2)<played.peak*.0001)continue;
                const int key=int(row[2]);
                Hit hit{};
                switch(key)
                {
                    case 36:hit={t,0,6};break;   // kick, below 250 Hz
                    case 38:hit={t,7,13};break;  // snare, 350 Hz to 2.8 kHz
                    case 39:case 40:hit={t,9,14};break; // wires and claps
                    case 42:hit={t,14,16};break; // closed hat, 4 to 8 kHz
                    default:continue;
                }
                if(key==39 && layered)
                {
                    slope[accents%2]+=std::clamp(contrast(target,hit)-contrast(played,hit),-4.,4.);
                    ++accents;
                }
                hits.push_back(hit);
                const double error=accent(target,hit)-accent(played,hit);
                if(std::abs(error)<.5)continue;
                const double change=std::clamp(.64*error,-3.6,2.5);
                const int velocity=std::clamp(int(std::lround(int(row[3])*std::pow(10.,.05*change))),1,127);
                if(velocity==int(row[3]))continue;
                fields->set(3,var(velocity));
                ++edits;
            }
        }
        // On the recovered wire layer only, check two interleaved groups.
        // A consistently soft front calls for more shell and sample attack
        // and a shorter burst of noise. Leave deliberate long tails alone.
        if(accents>=10)
        {
            const double amount=std::min(slope[0]/((accents+1)/2),slope[1]/(accents/2));
            if(amount>.45)
                for(auto& op:ops)
                {
                    if(op["op"].toString()!="params" || int(op["track"])!=track)continue;
                    auto values=op["values"];
                    if(!values.hasProperty("Snare D# Noise ms") || !values.hasProperty("Snare D# Body Mix") ||
                       !values.hasProperty("Snare D# Synth Mix"))continue;
                    const double strength=std::min(1.,amount);
                    set(values,"Snare D# Noise ms",double(values["Snare D# Noise ms"])*(1.-.29*strength));
                    set(values,"Snare D# Body Mix",std::min(100.,double(values["Snare D# Body Mix"])+6.*strength));
                    set(values,"Snare D# Synth Mix",double(values["Snare D# Synth Mix"])*(1.-.20*strength));
                }
        }
        return edits;
    }

    double error(const Meter& target,const Meter& played)const
    {
        double sum=0;
        for(const auto& hit:hits)sum+=std::abs(accent(target,hit)-accent(played,hit));
        return sum/std::max<size_t>(1,hits.size());
    }

    // Positive changes of compressed band energy describe the onset
    // pattern, independently of the mastering level of either mix.
    static double similarity(const Meter& target,const Meter& played)
    {
        double xx=0,xy=0,yy=0;
        const auto rise=[](const Meter& m,size_t t)
        {
            double total=0;
            for(int j=0;j<16;++j)
                total+=std::max(0.,std::sqrt(double(m.energy[t][j]))-std::sqrt(double(m.energy[t-1][j])));
            return total;
        };
        for(size_t t=1;t<target.energy.size();++t)
        {
            const double x=rise(target,t),y=rise(played,t);
            xx+=x*x;
            xy+=x*y;
            yy+=y*y;
        }
        return xy/std::sqrt(xx*yy+small);
    }
};

// Use the shape shared by repeated hits to set one attack per pad.
// Use velocity for individual accents, even on a shared backbeat.
struct StrokeTrial
{
    struct Hit {int t,key;};
    struct Shape
    {
        double head=0,body=0,tail=0;
        void add(const StrokeBands& bands,Hit h)
        {
            const int band=h.key>=42;
            head+=bands.mean(band,h.t,0,2);
            body+=bands.mean(band,h.t,2,10);
            tail+=bands.mean(band,h.t,12,18);
        }
    };
    struct Pad
    {
        int count=0;
        Shape source[2],played[2];
        double shortfall(bool tail)const
        {
            // Require both interleaved sets to support the same edit.
            double amount=4.;
            for(int i=0;i<2;++i)
            {
                const auto& a=source[i];
                const auto& b=played[i];
                if(std::min(a.body,b.body)<1.e-9)return 0.;
                const double delta=ratioDb(a.body,tail?a.tail:a.head)-ratioDb(b.body,tail?b.tail:b.head);
                amount=std::min(amount,delta);
            }
            return amount;
        }
    };
    std::map<int,Pad> pads;
    std::vector<Hit> hits;
    int edits=0,knobs=0;

    static double level(const StrokeBands& bands,const Meter& mix,Hit h)
    {
        const int high=h.key>=42;
        const double body=bands.mean(high,h.t,2,10);
        const double pre=bands.mean(high,h.t,-7,-2);
        const double local=mix.average(h.t/2,1000);
        return ratioDb(std::max(.22*body,body-.68*pre)+.0002*local,local);
    }
    void apply(Operations& ops,int track,const performance::Line& kit,double bpm,
               const StrokeBands& source,const Meter& target,const StrokeBands& played,const Meter& prior)
    {
        if(source.readings.size()!=played.readings.size())return;
        for(auto& op:ops)
        {
            if(op["op"].toString()!="pattern" || int(op["track"])!=track)continue;
            auto* rows=op["notes"].getArray();
            if(!rows)continue;
            for(auto& row:*rows)
            {
                auto* fields=row.getArray();
                if(!fields || fields->size()!=4)continue;
                const int key=int(row[2]);
                if(key!=38 && key!=39 && key!=40 && key!=42 && key!=43)continue;
                const int t=int(std::round((int(op["start"])+int(row[0]))*200./(8.*bpm)));
                if(t<7 || t+18>int(source.readings.size()) ||
                   target.average(t/2+2,2)<target.peak*.0001 || prior.average(t/2+2,2)<prior.peak*.0001)continue;
                const Hit hit{t,key};
                hits.push_back(hit);
                auto& pad=pads[key];
                const int fold=pad.count++%2;
                pad.source[fold].add(source,hit);
                pad.played[fold].add(played,hit);
                const double delta=level(source,target,hit)-level(played,prior,hit);
                if(std::abs(delta)<.45)continue;
                const double gain=std::clamp(.60*delta,-3.,3.);
                const int v=std::clamp(int(std::lround(int(row[3])*std::pow(10.,.05*gain))),1,127);
                if(v==int(row[3]))continue;
                fields->set(3,var(v));
                ++edits;
            }
        }
        for(auto& op:ops)
        {
            if(op["op"].toString()!="params" || int(op["track"])!=track)continue;
            auto values=op["values"];
            for(const auto& [key,pad]:pads)
            {
                if(pad.count<12)continue;
                const bool hat=key>=42;
                const std::string name=key==38?"Snare D":key==39?"Snare D#":key==40?"Clap E":
                    key==42?"Closed HH":"Open HH";
                const auto attack=name+" Attack";
                const auto amount=pad.shortfall(false);
                if(amount>(hat?1.:1.6) && !kit.motion.count(attack) && !kit.parameters.count(attack))
                {
                    // VEC1 attack spans 0..80 ms with a 0.4 skew.
                    const double ms=std::min(hat?7.:3.,amount*(hat?2.5:1.5));
                    set(values,String(attack),100.*std::pow(ms/80.,.4));
                    ++knobs;
                }
                if(key==42 && values.hasProperty("Closed HH Noise ms") &&
                   !kit.motion.count("Closed HH Noise ms") && double(values["Closed HH Synth Mix"])>0.)
                {
                    const double late=pad.shortfall(true);
                    if(late>1.2)
                    {
                        const double noise=double(values["Closed HH Noise ms"]);
                        set(values,"Closed HH Noise ms",noise*std::max(.55,1.-.17*late));
                        ++knobs;
                    }
                }
            }
        }
    }

    double error(const StrokeBands& source,const Meter& target,const StrokeBands& played,const Meter& mix)const
    {
        double sum=0;
        for(auto hit:hits)
        {
            Shape a,b;
            a.add(source,hit);
            b.add(played,hit);
            const auto contrast=[](const Shape& s){return std::clamp(ratioDb(s.body,s.head),-18.,18.);};
            sum+=std::abs(level(source,target,hit)-level(played,mix,hit))+.35*std::abs(contrast(a)-contrast(b));
        }
        return sum/std::max<size_t>(1,hits.size());
    }
};

void refineStrokes(Operations& ops,int kit,const performance::Line& line,double bpm,
                   const performance::Signal& reference,const StrokeBands& played,
                   const Meter& original,const Meter& adjusted,int available,const Error& candidate,
                   double improved,var& info,const Report& report)
{
    StrokeBands source,rendered;
    const int frames=int(original.energy.size());
    source.append(reference,0,frames);
    Operations finer;
    for(const auto& op:ops)finer.add(op.clone());
    StrokeTrial fine;
    fine.apply(finer,kit,line,bpm,source,original,played,adjusted);
    if(fine.edits<8 || fine.hits.size()<24)return;
    const Meter replay(playback(finer,frames,[&](double f){
        if(report)report(f);
    },&rendered));
    if(replay.level.size()!=original.level.size() || rendered.readings.size()!=source.readings.size()
       || !(replay.total()>small))return;
    const auto next=compare(original,replay,available);
    const double beforeHit=fine.error(source,original,played,adjusted);
    const double afterHit=fine.error(source,original,rendered,replay);
    const double rise=KitAttacks::similarity(original,replay);
    const bool use=afterHit+.03<beforeHit && rise>=improved-.00025 &&
        next.cost()<=candidate.cost()+.05 && next.envelope<=candidate.envelope+.04 &&
        next.colour<=candidate.colour+.1 && next.bandTime<=candidate.bandTime+.001 &&
        next.pitchTime<=candidate.pitchTime+.001;
    var check(new juce::DynamicObject());
    set(check,"velocities",fine.edits);
    set(check,"envelope_controls",fine.knobs);
    set(check,"before_db",beforeHit);
    set(check,"trial_db",afterHit);
    set(check,"rise_before",improved);
    set(check,"rise_trial",rise);
    set(check,"accepted",use);
    set(info,"snare_hats",check);
    if(use)
    {
        ops.swapWith(finer);
        set(info,"trial",next.describe());
    }
}

struct Correction
{
    Values gain;
    std::array<double,7> eq{};
    double width=1.,widthNeeded=1.;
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
        {
            widthNeeded=std::pow(10.,.05*std::clamp(.84*(target.width()-played.width()),-4.,8.));
            width=std::min(widthNeeded,std::pow(10.,.2));
        }
        for(size_t i=0;i<eq.size();++i)
        {
            double a=0,c=0;
            for(int b=0;b<available;++b)
            {
                const double weight=spectralWeight(b,centres[i]);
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
var adjustedLane(const var& lane,double fader,const Values& gain,double bpm,bool quietDetail)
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
            const double tolerance=quietDetail?std::min(.006,.0001+.06*curve[j]):.009;
            minimum=std::max(minimum,(diff-tolerance)/dt);
            maximum=std::min(maximum,(diff+tolerance)/dt);
        }
        start=j-1;
        put(start);
    }
    return var(points);
}

void correct(Operations& ops,const Correction& delta,double bpm,bool width,bool quietDetail)
{
    // A master width of 200% cannot restore missing side energy
    // if the chorus on a broad accompaniment was mixed too quietly.
    // Adjust an existing chorus only when that limit is reached. Leave
    // reverbs and delays alone so that a wider image adds no longer tail.
    double spread=1.;
    if(width)
        for(const auto& op:ops)
            if(op["op"].toString()=="master")
            {
                const double needed=double(op["stereo_width"])*delta.widthNeeded;
                spread=std::clamp(needed/2.,1.,1.72);
            }
    std::map<int,double> faders;
    for(auto& op:ops)
    {
        const auto action=op["op"].toString();
        if(action=="mix")faders[int(op["track"])]=double(op["volume"]);
        if(action=="automation" && op["target"].toString()=="volume")
        {
            auto at=faders.find(int(op["track"]));
            if(at==faders.end())continue;
            set(op,"points",adjustedLane(op["points"],at->second,delta.gain,bpm,quietDetail));
            faders.erase(at);
        }
        if(action=="master" && width)
            set(op,"stereo_width",std::clamp(double(op["stereo_width"])*delta.width,0.,2.));
        if(action=="fx")
            if(const auto* rack=op["chain"].getArray())
                for(const auto& insert:*rack)
                {
                    auto values=insert["values"];
                    if(spread>1.10 && insert["id"].toString()=="AI Chorus" && values.hasProperty("FX Mix"))
                    {
                        const double mix=double(values["FX Mix"]);
                        if(mix>0 && mix<68.)set(values,"FX Mix",std::min(68.,mix*spread));
                    }
                    if(insert["id"].toString()!="AI Parametric EQ")continue;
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
        auto points=adjustedLane({},fader,delta.gain,bpm,quietDetail);
        var op(new juce::DynamicObject());
        set(op,"op","automation");
        set(op,"track",track);
        set(op,"target","volume");
        set(op,"points",points);
        ops.add(op);
    }
}
} // namespace

var matchMix(Operations& ops,const performance::Analysis& target,const performance::Arrangement& parts,
             const performance::Signal* reference,double bpm,bool width,const MixReport& report)
{
    const int frames=int(target.spectrum.size());
    if(frames<12 || bpm<20 || !std::isfinite(bpm))return {};
    const int available=std::clamp(target.availableBands,1,performance::mixBands);
    const Meter original(target.spectrum);
    if(!(original.total()>small))return {};
    const bool snare=available>=14 && std::any_of(parts.lines.begin(),parts.lines.end(),
        [](const auto& p){return p.backbeatLayer;});
    const int kit=available>=16?KitAttacks::findKit(parts):-1;
    const bool detail=kit>=0 && reference && reference->fullBand.size()==target.spectrum.size() &&
        std::count_if(parts.lines[kit].notes.begin(),parts.lines[kit].notes.end(),[&](const auto& n){
            const int key=performance::triggerKey(n,parts.lines[kit].program,true);
            return key==38 || key==39 || key==40 || key==42 || key==43;
        })>=24;
    const double passes=3.+int(snare)+int(kit>=0)+int(detail);
    // Some candidates are skipped. Show the position within the actual
    // render instead of promising a fixed number of passes.
    const auto pass=[&](double index,const char* name) -> Report
    {
        if(!report)return {};
        return [&,index,name](double f)
        {
            const auto time=[](int seconds)
            {
                return String(seconds/60)+":"+String(seconds%60).paddedLeft('0',2);
            };
            report((index+f)/passes,String(name)+"  "+time(int(f*frames/50))+" / "+time(frames/50));
        };
    };
    const bool solo=width && reference && !reference->side.empty() && parts.lines.size()==1 &&
                    !parts.lines.front().drums;
    StereoImage image;
    Meter first(playback(ops,frames,pass(0,"Checking the initial balance"),nullptr,solo?&image:nullptr));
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
    correct(attempt,Correction(original,first,available),bpm,width,parts.adagio);
    if(solo && before.width>2.)
    {
        StereoImage source;
        source.add(*reference,0,reference->mid.size());
        source.place(attempt,image,parts.width);
    }
    Meter second(playback(attempt,frames,pass(1,"Checking level and EQ changes")));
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
    const bool corrected=bool(info["accepted"]);
    auto kept=corrected?std::move(second):std::move(first);
    auto best=corrected?after:before;
    const AttackTrial attack(parts,original,kept,available);
    if(!attack.moves.empty())
    {
        Operations strikes;
        for(const auto& op:ops)strikes.add(op.clone());
        const int count=attack.apply(strikes);
        if(count>0)
        {
            Meter third(playback(strikes,frames,pass(2,"Checking note attacks")));
            if(third.level.size()==original.level.size() && third.total()>small)
            {
                const auto candidate=compare(original,third,available);
                const double was=attack.error(original,kept,available);
                const double now=attack.error(original,third,available);
                const bool accept=now+.00015<was && candidate.cost()<best.cost() &&
                    candidate.bandTime<=best.bandTime+.0003 && candidate.pitchTime<=best.pitchTime+.0005 &&
                    candidate.envelope<=best.envelope+.015 && candidate.colour<=best.colour+.06;
                var decision(new juce::DynamicObject());
                set(decision,"tracks",count);
                set(decision,"before",was);
                set(decision,"trial",now);
                set(decision,"accepted",accept);
                set(info,"attack_eq",decision);
                if(accept)
                {
                    ops.swapWith(strikes);
                    kept=std::move(third);
                    best=candidate;
                    set(info,"trial",candidate.describe());
                    set(info,"accepted",true);
                }
            }
        }
    }
    if(snare)
    {
        Operations changes;
        for(const auto& op:ops)changes.add(op.clone());
        SnareBalance tuning;
        const int count=tuning.apply(changes,parts,original,kept,bpm);
        if(count>0)
        {
            Meter adjusted(playback(changes,frames,pass(3,"Checking snare balance")));
            if(adjusted.level.size()==original.level.size() && adjusted.total()>small)
            {
                const auto candidate=compare(original,adjusted,available);
                const double was=tuning.error(original,kept),now=tuning.error(original,adjusted);
                const bool accept=now+.025<was && candidate.cost()<best.cost()+.015 &&
                    candidate.envelope<=best.envelope+.01 && candidate.colour<=best.colour+.04 &&
                    candidate.pitchTime<=best.pitchTime+.0005 && candidate.bandTime<=best.bandTime+.0005;
                var decision(new juce::DynamicObject());
                set(decision,"velocities",count);
                set(decision,"before_db",was);
                set(decision,"trial_db",now);
                set(decision,"accepted",accept);
                set(info,"snare_balance",decision);
                if(accept)
                {
                    ops.swapWith(changes);
                    best=candidate;
                    kept=std::move(adjusted);
                    set(info,"trial",candidate.describe());
                    set(info,"accepted",true);
                }
            }
        }
    }
    if(kit>=0)
    {
        Operations trial;
        for(const auto& op:ops)trial.add(op.clone());
        KitAttacks accents;
        const int count=accents.apply(trial,kit,parts.lines[kit].backbeatLayer,original,kept,bpm);
        if(count>=6 && accents.hits.size()>=16)
        {
            StrokeBands played;
            const Meter adjusted(playback(trial,frames,pass(passes-1.-int(detail),"Checking drum accents"),
                                          detail?&played:nullptr));
            if(adjusted.level.size()==original.level.size() && adjusted.total()>small)
            {
                const auto candidate=compare(original,adjusted,available);
                const double was=accents.error(original,kept),now=accents.error(original,adjusted);
                const auto prior=KitAttacks::similarity(original,kept);
                const auto improved=KitAttacks::similarity(original,adjusted);
                const bool accept=now+.04<was && improved>prior+.0001 &&
                    candidate.cost()<=best.cost()+.045 && candidate.envelope<=best.envelope+.035 &&
                    candidate.colour<=best.colour+.08 && candidate.bandTime<=best.bandTime+.001 &&
                    candidate.pitchTime<=best.pitchTime+.001;
                var decision(new juce::DynamicObject());
                set(decision,"velocities",count);
                set(decision,"before_db",was);
                set(decision,"trial_db",now);
                set(decision,"rise_before",prior);
                set(decision,"rise_trial",improved);
                set(decision,"accepted",accept);
                set(info,"kit_transients",decision);
                if(accept)
                {
                    ops.swapWith(trial);
                    set(info,"trial",candidate.describe());
                    set(info,"accepted",true);
                    if(detail)
                        refineStrokes(ops,kit,parts.lines[kit],bpm,*reference,played,original,adjusted,
                                      available,candidate,improved,info,pass(passes-1.,"Checking snare and hi-hats"));
                }
            }
        }
    }
    if(report)report(1.,"Finishing mix checks");
    return info;
}
} // namespace aims::rebuild
