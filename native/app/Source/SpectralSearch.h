#pragma once

// Render the chosen instrument again with alternative *playable* controls.
// Only the winning knob positions and automation leave this comparison.
namespace spectral
{
#include "PercussionFit.h"
#include "ResonanceFit.h"
#include "ShortKickFit.h"
constexpr int shortSize=256,longSize=2048;
constexpr int bandsPerFrame=shortSize+longSize/2+2;
using Spectrum=std::vector<float>;

// Measure 16 ms windows on either half of the frame and one 128 ms
// window for pitched detail. Equal energy weighting between resolutions.
// Mid/side power survives mono cancellation in a wide arrangement.
inline Spectrum spectrum(const Signal& pcm,const std::vector<Segment>& regions,bool concatenated)
{
    int count=0;
    for(auto& r:regions)count+=r.frames;
    Spectrum out(size_t(count)*bandsPerFrame);
    for(int order:{8,11})
    {
        const int n=1<<order;
        const int slices=n==shortSize ? 2:1;
        juce::dsp::FFT fft(order);
        std::vector<float> window(n),data(2*n);
        for(int j=0;j<n;++j)
            window[j]=float((1.-std::cos(2.*std::numbers::pi*j/n))/(n*std::sqrt(double(slices))));
        int offset=0;
        for(auto r:regions)
        {
            for(int t=0;t<r.frames;++t)
                for(int step=0;step<slices;++step)
                {
                    const int start=((concatenated?offset:r.start)+t)*hop+hop*(2*step+1)/(2*slices)-n/2;
                    float* row=out.data()+size_t(t+offset)*bandsPerFrame+(slices==1?shortSize:step*n/2);
                    // Ignore the end of a cut and allow the instrument
                    // to settle after entering part way through a phrase.
                    if((r.start>0 && t<10) || t+3>=r.frames)continue;
                    if(slices==1)
                    {
                        const auto& top=pcm.fullBand[(concatenated?offset:r.start)+t];
                        row[n/2]=1.5f*square(top[2]);
                        row[n/2+1]=1.5f*square(top[3]);
                    }
                    for(const auto* input:{&pcm.mid,&pcm.side})
                    {
                        if(input->empty())continue;
                        std::fill_n(data.begin(),n,0.f);
                        for(int j=std::max(0,-start);j<std::min(n,int(input->size())-start);++j)
                            data[j]=window[j]*(*input)[start+j];
                        fft.performFrequencyOnlyForwardTransform(data.data(),true);
                        for(int j=1;j<n/2;++j)row[j]+=square(data[j]);
                    }
                }
            offset+=r.frames;
        }
    }
    for(auto& x:out)x=std::sqrt(x);
    return out;
}

struct Fit
{
    struct Moments
    {
        double xx=0,yy=0,xy=0,x=0,y=0,overlap=0;
        void add(float a,float b)
        {
            xx+=a*a;
            yy+=b*b;
            xy+=a*b;
            x+=a;
            y+=b;
            overlap+=std::sqrt(a*b);
        }
        double loss()const
        {
            if(xx<1.e-16)return 0.;
            if(yy<1.e-16)return 1.;
            // Use both linear and compressed magnitudes. A bass note
            // can dominate the linear score even with a missing attack.
            return std::max(0.,1.-.64*xy/std::sqrt(xx*yy)-.36*overlap/std::sqrt(x*y));
        }
    };
    double total=1,even=1,odd=1;
    Fit(const Spectrum& original,const Spectrum& take)
    {
        if(original.size()!=take.size())return;
        Moments moments[2];
        for(size_t i=0;i<take.size();i+=bandsPerFrame)
        {
            auto& section=moments[(i/(bandsPerFrame*17))%2];
            for(int j=0;j<bandsPerFrame;++j)section.add(original[i+j],take[i+j]);
        }
        even=moments[0].loss();
        odd=moments[1].loss();
        const auto a=std::sqrt(moments[0].xx),b=std::sqrt(moments[1].xx);
        if(a+b>1.e-9)total=(a*even+b*odd)/(a+b);
    }
    bool beats(const Fit& best)const
    {
        return total+.00012+.002*best.total<best.total &&
               even<best.even+.0015 && odd<best.odd+.0015;
    }
};

#include "BowFrictionFit.h"
#include "KickTailFit.h"
#include "BackbeatFit.h"

inline Spectrum component(const Spectrum& original,const Trials& parts,const Solution& mix,size_t index)
{
    if(parts.size()==1)return original;
    // A soft time-frequency mask derived from the actual VSTs prevents
    // the piano learning the hats, or every section adding the same bass.
    Spectrum out(original.size());
    for(size_t j=0;j<out.size();++j)
    {
        double all=1.e-17,mine=0;
        for(size_t i=0;i<parts.size();++i)
        {
            const double e=square(parts[i].front().magnitudes[j]*mix.gain[i]);
            all+=e;
            if(i==index)mine=e;
        }
        out[j]=original[j]*float(std::sqrt(mine/all));
    }
    return out;
}

// Compare the real spectral ridges of a held note with the same note
// played through the selected instrument and inserts. Use narrow windows
// in Hz near the bottom of the scale and wider windows for upper partials.
// The editable harmonic EQ follows each played key, including on a chord.
inline Parameters overtoneShape(const Line& line,const std::vector<Segment>& regions,
                                const Spectrum& target,const Spectrum& rendered)
{
    if(line.notes.empty() || target.size()!=rendered.size())return {};
    using namespace overtones;
    constexpr size_t count=ratios.size();
    std::array<std::vector<float>,count> shifts;
    size_t offset=0;
    for(const auto& region:regions)
    {
        std::vector<std::vector<int>> active(region.frames);
        for(const auto& note:line.notes)
        {
            const int start=std::max(0,(note.start+40)/20-region.start);
            const int end=std::min(region.frames,(note.end-18)/20-region.start);
            for(int t=start;t<end;++t)
                if(active[t].size()<=6)active[t].push_back(note.key);
        }
        for(int t=0;t<region.frames;t+=2)
        {
            if(active[t].empty() || active[t].size()>6)continue;
            const auto base=(offset+t)*bandsPerFrame+shortSize;
            auto bin=[](int key){return (440.f*longSize/rate)*std::exp2((key-69)/12.f);};
            for(int key:active[t])
            {
                const float root=bin(key);
                // A 128 ms window still resolves five bins between the
                // partials of a 40 Hz monophonic bass. Avoid shared bins
                // in chords and very low notes with unresolved harmonics.
                if(root<10.f && (root<4.8f || line.family!=bassSynth || active[t].size()!=1))continue;
                std::array<float,count> x{},y{};
                float xx=0,yy=0;
                for(size_t j=0;j<count;++j)
                {
                    const auto centre=root*ratios[j];
                    if(centre>.472f*longSize)break;
                    const float radius=std::min(.39f*root,std::max(1.85f,.023f*centre));
                    bool shared=false;
                    for(int other:active[t])if(other!=key)
                    {
                        const float f=bin(other),h=std::round(centre/f);
                        if(h>=1.f && h<=14.f && std::abs(centre-h*f)<1.42f*radius)shared=true;
                    }
                    if(shared)continue;
                    for(int b=int(std::ceil(centre-radius));b<=int(centre+radius);++b)
                    {
                        x[j]+=square(target[base+b]);
                        y[j]+=square(rendered[base+b]);
                    }
                    xx+=x[j];
                    yy+=y[j];
                }
                if(xx<1.e-10f || yy<1.e-10f || x[0]<.012f*xx || y[0]<.012f*yy)continue;
                for(size_t j=0;j<count;++j)
                {
                    const float a=x[j]/xx,b=y[j]/yy;
                    if(a+b<.00071f || b<.00005f)continue;
                    shifts[j].push_back(10.f*std::log10((a+.00028f)/(b+.00028f)));
                }
            }
        }
        offset+=region.frames;
    }
    Parameters changes;
    if(shifts[0].size()<6)return changes;
    for(size_t j=0;j<count;++j)
    {
        auto& series=shifts[j];
        if(series.size()<std::max<size_t>(5,shifts[0].size()/7))continue;
        auto median=series.begin()+series.size()/2;
        std::nth_element(series.begin(),median,series.end());
        const float adjustment=cap(*median,-10.f,8.f);
        if(std::abs(adjustment)>.52f)changes[control(j)]=level(adjustment);
    }
    return changes;
}

struct Movement
{
    float hz=0,amount=0,confidence=0;
    Line::Curve sweep;
    // Look for repeated modulation in brightness *within* notes. Remove
    // their mean level and ignore each fresh attack. Absolute sample time
    // keeps phase continuous across the audition windows.
    Movement(const std::vector<Segment>& regions,const Line& part,const Trial& voice,
             const Objective& source,bool solo)
    {
        if(!solo || !voice.controls.count("Cutoff") || part.motion.count("Cutoff") || part.notes.empty())return;
        const float cutoff=voice.controls.at("Cutoff");
        if(cutoff<.2f)return;
        struct Point {float seconds,value;};
        std::vector<Point> changes;
        int offset=0;
        for(const auto& r:regions)
        {
            int end=-1;
            for(auto& note:part.notes)
            {
                const int a=std::max(note.start/20+4,r.start+(r.start?10:0));
                const int b=std::min(note.end/20,r.start+r.frames-3);
                if(b-a<18 || a<end-2)continue;
                end=b;
                const int split=std::clamp((note.key-24)/6+5,5,13);
                auto tilt=[&](const Response& p)
                {
                    double low=0,high=0;
                    for(int j=std::max(0,split-6);j<std::min(source.available,split+6);++j)
                        (j<split?low:high)+=square(p.energy[j]);
                    const double floor=(low+high)*.001+1.e-16;
                    return float(10.*std::log10((high+floor)/(low+floor)));
                };
                double sum=0;
                size_t from=changes.size();
                for(int j=a;j<b;++j)
                {
                    const int t=offset+j-r.start;
                    if(magnitude(source.target[t])<.035f*source.peak)continue;
                    const float v=cap(tilt(source.target[t])-tilt(voice.frames[t]),-24.f,24.f);
                    changes.push_back({.02f*j,v});
                    sum+=v;
                }
                if(changes.size()==from)continue;
                const float mean=float(sum/(changes.size()-from));
                for(size_t j=from;j<changes.size();++j)changes[j].value-=mean;
            }
            offset+=r.frames;
        }
        if(changes.size()<44)return;
        double energy=0;
        for(auto& p:changes)energy+=square(p.value);
        if(energy<1.8*changes.size())return;
        // Reject an isolated decay masquerading as a slow oscillator.
        const double seconds=changes.back().seconds-changes.front().seconds;
        for(double f=.15;f<9.01;f+=.025)
        {
            if(seconds*f<2.25)continue;
            double x=0,y=0;
            for(auto& p:changes)
            {
                const double phase=p.seconds*2.*std::numbers::pi*f;
                x+=p.value*std::cos(phase);
                y+=p.value*std::sin(phase);
            }
            const float score=float(2*(x*x+y*y)/(energy*changes.size()));
            if(score>confidence)
            {
                confidence=score;
                hz=float(f);
                amount=float(2.*std::hypot(x,y)/changes.size());
            }
        }
        // Only write a measured free curve if the entire performance
        // was observed. Never loop a short audition over an unseen verse.
        if(regions.size()!=1 || regions.front().start!=0 ||
           part.notes.back().end>regions.front().frames*20+20)return;
        int previous=-10000;
        for(size_t j=0;j<changes.size();j+=3)
        {
            const int ms=int(std::lround(changes[j].seconds*1000.));
            if(ms-previous>220)
            {
                if(previous>=0)sweep.emplace_back(previous+40,cutoff);
                sweep.emplace_back(std::max(0,ms-40),cutoff);
            }
            double sum=0;
            int n=0;
            for(int k=std::max(0,int(j)-2);k<std::min(int(j)+3,int(changes.size()));++k)
                if(std::abs(changes[k].seconds-changes[j].seconds)<.07f){sum+=changes[k].value;++n;}
            sweep.emplace_back(ms,cap(cutoff*std::exp2(cap(float(sum/n)*.059f,-.85f,.85f)),.2f,100.f));
            previous=ms;
        }
        if(previous>=0)sweep.emplace_back(previous+60,cutoff);
    }
};

struct Patch
{
    Parameters controls;
    std::vector<Insert> rack;
    Line::Curve sweep;
    std::map<std::string,Line::Curve> movement;
};

inline void refine(const Signal& pcm,const Analysis& analysis,const Selection& options,
                   Arrangement& song,const Report& report)
{
    const size_t count=song.lines.size();
    if(!options.audition || !options.autoInserts || options.requested.custom ||
       options.requested.program>=0 || options.instrument>=0 || !options.library.empty() ||
       count==0 || count>12 || analysis.spectrum.size()<18)return;
    auto regions=selectSegments(analysis,song);
    // Bound search independently of song length. Preserve coverage of
    // different instruments rather than rendering just the opening bars.
    if(regions.size()==1 && regions.front().frames>410)
    {
        const int n=regions.front().frames;
        regions={{0,130},{(n-130)/2,130},{n-130,130}};
    }
    else if(regions.size()>=3)
        for(auto& r:regions)r.frames=std::min(r.frames,125);
    const Objective objective(analysis,regions);
    if(objective.norm<1.e-9)return;
    const auto source=spectrum(pcm,regions,false);
    const MeasurePreview measurePreview=[&](const Signal& audio,Trial& trial){
        trial.magnitudes=spectrum(audio,regions,true);
    };
    Comparisons baseline;
    for(const auto& line:song.lines)baseline.add(line,line.program,line.parameters,&line.presetInserts);
    auto voices=baseline.listen(regions,[&](double p){if(report)report(.10*p);},measurePreview);
    Trials original(count);
    for(size_t i=0;i<count;++i)
    {
        objective.evaluate(voices[i]);
        if(voices[i].power<1.e-12 || voices[i].magnitudes.size()!=source.size())return;
        original[i].push_back(std::move(voices[i]));
    }
    const auto mix=compare(objective,original);
    for(size_t index=0;index<count;++index)
    {
        auto& part=song.lines[index];
        if((part.fingerprint.custom && !part.fingerprint.recordings) ||
           part.notes.empty() || part.stem=="vocals")continue;
        auto& voice=original[index].front();
        const auto mask=component(source,original,mix,index);
        Fit start(mask,voice.magnitudes),best=start;
        if(start.total<.001 || start.total>.78)continue;
        const auto profile=residual(objective,original,mix,index);
        const auto& dials=voice.controls;
        const bool solo=count==1;
        const auto family=part.family;
        const bool synth=family==lead || family==pad || family==bassSynth ||
                         family==pluck || family==stringSynth || family==virus || family==acid;
        const auto adjusted=shape(part,voice,profile,objective,regions);
        Patch winner{part.parameters,part.presetInserts,{},{}};
        const auto modes=striking::analyse(pcm,part,dials);
        auto thumps=shortKick::candidates(pcm,part,dials);
        if(thumps.empty())thumps=kickTail::candidates(pcm,part,dials,regions,mask,voice.magnitudes);
        const int rounds=2+int(modes.size())*2+int(!thumps.empty());
        const Movement motion(regions,part,voice,objective,solo && synth);
        int attempts=0;
        for(int round=0;round<rounds;++round)
        {
            std::deque<Patch> patches;
            auto get=[&](const std::string& name)
            {
                if(auto i=winner.controls.find(name);i!=winner.controls.end())return i->second;
                if(auto i=dials.find(name);i!=dials.end())return i->second;
                return 0.f;
            };
            auto propose=[&](Parameters edits)
            {
                auto patch=winner;
                for(auto& [name,v]:edits)
                    if(dials.count(name) && !part.motion.count(name) && std::abs(get(name)-v)>.002f)
                        patch.controls[name]=cap(v,0.f,100.f);
                if(patch.controls!=winner.controls)patches.push_back(std::move(patch));
            };
            if(!thumps.empty() && round==rounds-1)
            {
                for(auto kick:thumps)
                {
                    if(dials.count("Bassdrum C Ring"))kick["Bassdrum C Ring"]=0.f;
                    propose(kick);
                }
            }
            else if(round>=2)
            {
                // Keep the unmodified kit in the comparison. Measure
                // dry blend, gain and damping, then try strike dynamics.
                const auto& bank=modes[size_t(round-2)/2];
                if(round%2)
                {
                    // Try the measured accent and overtone changes on the
                    // actual winning tuning, decay, gain and blend.
                    const auto gain=striking::ring::control(bank.slot,1).name;
                    if(!winner.controls.count(gain))continue;
                    auto dynamic=winner;
                    if(!bank.relativeGain.empty())
                    {
                        auto& curve=dynamic.movement[gain];
                        for(auto [time,value]:bank.relativeGain)
                            curve.emplace_back(time,cap(winner.controls.at(gain)*value,0.f,100.f));
                        patches.push_back(dynamic);
                    }
                    if(!bank.movement.empty())
                    {
                        auto animated=winner;
                        animated.movement.insert(bank.movement.begin(),bank.movement.end());
                        patches.push_back(std::move(animated));
                        if(!bank.relativeGain.empty())
                        {
                            dynamic.movement.insert(bank.movement.begin(),bank.movement.end());
                            patches.push_back(std::move(dynamic));
                        }
                    }
                }
                else
                {
                    for(float level:{.69f,1.f,1.37f})
                    {
                        auto candidate=winner;
                        bank.apply(candidate.controls,1.f,level,1.f);
                        patches.push_back(std::move(candidate));
                    }
                    auto shortTail=winner;
                    bank.apply(shortTail.controls,.86f,1.18f,.74f);
                    patches.push_back(std::move(shortTail));
                }
            }
            else if(part.drums)
            {
                if(!round)propose(adjusted);
                const auto drums=percussionPatch(analysis,part,dials,round!=0,100.f);
                if(!drums.empty())
                    for(float mixLevel:{27.f,59.f,93.f})
                    {
                        auto settings=drums;
                        for(auto& [knob,value]:settings)
                            if(knob.ends_with(" Synth Mix"))value=mixLevel;
                        propose(std::move(settings));
                    }
                // Tune the relative component levels rather than scaling
                // the entire kit when the snare shares a beat with a kick.
                for(float f:{.70f,1.42f})
                {
                    Parameters group;
                    for(auto& [name,value]:dials)
                    {
                        if(!name.ends_with(" Level"))continue;
                        const bool backbeat=name.starts_with("Snare") || name.starts_with("Clap");
                        const bool cymbals=name.find("HH ")!=std::string::npos ||
                                           name.find("Hat ")!=std::string::npos;
                        if(round?cymbals:backbeat)group[name]=get(name)*f;
                    }
                    propose(group);
                }
                if(round)for(float f:{.6f,1.65f})
                    propose({{"Snare Snappy",get("Snare Snappy")*f},
                             {"Closed Hat Decay",get("Closed Hat Decay")*f},
                             {"Open Hat Decay",get("Open Hat Decay")*f}});
            }
            else if(!round)
            {
                propose(adjusted);
                if(dials.count("Harmonic 1 Gain") && part.motion.empty() &&
                   !part.parameters.count("Harmonic 1 Gain") && part.responseVotes<3)
                {
                    const auto harmonics=overtoneShape(part,regions,mask,voice.magnitudes);
                    if(!harmonics.empty())
                    {
                        propose(harmonics);
                        auto soft=harmonics;
                        for(auto& [name,v]:soft)v=50.f+.52f*(v-50.f);
                        propose(std::move(soft));
                    }
                }
                // Listen on either side of the measured colour. A bright
                // hammer and a resonant low-pass can have the same mean.
                for(float f:{.55f,1.82f})
                    propose({{"Cutoff",get("Cutoff")*f},{"Resonance",get("Resonance")/std::sqrt(f)}});
                if(synth)
                {
                    propose({{"Filter Attack",.04f},{"Filter Env Amount",0.f},{"LFO2 -> Filter",0.f}});
                    propose({{"Filter Attack",.025f},{"Filter Decay",1.65f},{"Filter Sustain",13.f},
                             {"Filter Env Amount",38.f},{"Cutoff",.53f*get("Cutoff")}});
                }
                if(family==mallets)
                    for(float f:{.55f,1.55f})
                        propose({{"Mallet Hardness",f*get("Mallet Hardness")},
                                 {"Bar Damping",get("Bar Damping")/f},{"Mode 1 Level",get("Mode 1 Level")*f}});
                if(family==choir)
                    for(float vowel:{5.f,65.f})
                        propose({{"Vowel",vowel},{"Choir Depth",88.f}});
                if((family==choir || family==strings) && dials.count("Recorded Mix") &&
                   (get("Recorded Voice")>0.f || get("Section Bowing")>0.f))
                    for(float amount:{62.f,97.f})propose({{"Recorded Mix",amount}});
                if(get("Match Blend")>6.f)
                    for(float blend:{34.f,98.f})propose({{"Match Blend",blend}});
            }
            else
            {
                const float decay=get("Amp Decay"),sustain=get("Amp Sustain");
                propose({{"Amp Attack",std::max(.02f,.5f*get("Amp Attack"))},
                         {"Amp Decay",.58f*decay},{"Amp Sustain",.72f*sustain},
                         {"Amp Release",.57f*get("Amp Release")}});
                propose({{"Amp Attack",.086f+1.54f*get("Amp Attack")},
                         {"Amp Decay",1.47f*decay},{"Amp Sustain",sustain+12.f},
                         {"Amp Release",1.58f*get("Amp Release")}});
                propose({{"FX Mix",.25f*get("FX Mix")},{"Reverb Mix",.19f*get("Reverb Mix")},
                         {"Delay Send",.23f*get("Delay Send")}});
                if(synth && motion.confidence>.20f && motion.amount>1.f)
                    for(float amount:{.67f,1.35f})
                    {
                        const float depth=cap(amount*motion.amount*3.8f,3.f,56.f);
                        propose({{"LFO2 Rate",(motion.hz-.05f)*100.f/39.95f},{"LFO2 Shape",0.f},
                                 {"LFO2 Enabled",100.f},{"LFO2 Env Mode",0.f},{"LFO2 -> Filter",depth},
                                 {"LFO2 Destination",50.f},{"LFO2 Amount",50.f+.5f*depth}});
                    }
                if(synth && !motion.sweep.empty())
                {
                    auto moving=winner;
                    moving.sweep=motion.sweep;
                    patches.push_back(std::move(moving));
                }
                if(part.family==bassSynth && part.stem=="bass" && part.responseVotes<3)
                {
                    // A dry low oscillator often sits under a wide riff.
                    // Compare the actual insert removed, not just a lower
                    // send into the same long room. The original remains
                    // available if the tails really are part of the voice.
                    auto dry=winner;
                    if(std::erase_if(dry.rack,[](const auto& fx){return fx.id=="AI Reverb";}))
                        patches.push_back(dry);
                    for(float release:{.5f,1.f})
                    {
                        auto tight=dry;
                        auto edit=[&](const char* id,float value)
                        {
                            if(dials.count(id) && !part.motion.count(id))
                                tight.controls[id]=cap(value,0.f,100.f);
                        };
                        edit("Amp Release",release*get("Amp Release"));
                        edit("Amp Attack",std::min(.19f,.065f+get("Amp Attack")));
                        edit("Amp Sustain",std::max(72.f,sustain));
                        edit("Filter Decay",.56f*get("Filter Decay"));
                        edit("Filter Env Amount",.48f*get("Filter Env Amount"));
                        patches.push_back(std::move(tight));
                    }
                }
                if(part.family==bassSynth && part.stem=="bass")
                {
                    // Compare a round oscillator with a brief filter attack.
                    // Estimate brightness from sounding frames in the bass stem
                    // and keep the release proportionate to the actual gates.
                    std::vector<float> gates,brightness;
                    for(const auto& note:part.notes)
                    {
                        const int t=(note.start+note.end)/40;
                        if(t<0 || t>=int(analysis.spectrum.size()))continue;
                        const auto& band=analysis.spectrum[t].energy;
                        float body=0,edge=0;
                        for(int i=0;i<5;++i)body+=square(band[i]);
                        for(int i=5;i<10;++i)edge+=square(band[i]);
                        if(body<1.e-8f)continue;
                        gates.push_back(float(note.end-note.start));
                        brightness.push_back(std::sqrt(edge/(body+edge)));
                    }
                    if(gates.size()>=4)
                    {
                        const float bright=cap(2.f*striking::quantile(brightness,.6f));
                        const float release=cap(.0035f*striking::quantile(gates,.5f),.48f,1.6f);
                        Parameters roundBass={{"Osc Type",25.f},{"Osc Brightness",32.f},
                            {"Amp Attack",.14f},{"Amp Decay",.96f},{"Amp Sustain",80.f},
                            {"Amp Release",release},{"Cutoff",.46f+bright},{"Resonance",2.8f},
                            {"Filter Attack",0.f},{"Filter Decay",.57f},{"Filter Sustain",5.f},
                            {"Filter Release",.58f},{"Filter Env Amount",.25f+17.f*bright}};
                        propose(roundBass);
                        roundBass.insert({{"Harmonic EQ Mix",91.f},{"Harmonic 2 Gain",22.f},
                            {"Harmonic 3 Gain",69.f},{"Harmonic 4 Gain",36.f},
                            {"Harmonic Width",54.f},{"Harmonic Rise",2.f}});
                        propose(roundBass);
                    }
                }
                if(!winner.rack.empty())
                    for(float scale:{.54f,1.39f})
                    {
                        auto patch=winner;
                        bool changed=false;
                        for(auto& fx:patch.rack)
                            if(fx.id=="AI Phaser" || fx.id=="AI Chorus" || fx.id=="AI Flanger" ||
                               fx.id=="AI Delay" || fx.id=="AI Reverb")
                                for(auto& [id,value]:fx.controls)
                                    if(id=="FX Mix" || id=="Delay Mix" || id=="Reverb Mix")
                                    {
                                        value=cap(value*scale,0.f,100.f);
                                        changed=true;
                                    }
                        if(changed)patches.push_back(std::move(patch));
                    }
            }
            if(patches.empty())continue;
            Comparisons batch;
            std::deque<Line> changes;
            for(auto& patch:patches)
            {
                const Line* line=&part;
                if(!patch.sweep.empty() || !patch.movement.empty())
                {
                    auto& changed=changes.emplace_back(part);
                    if(!patch.sweep.empty())changed.motion["Cutoff"]=patch.sweep;
                    changed.motion.insert(patch.movement.begin(),patch.movement.end());
                    line=&changed;
                }
                batch.add(*line,part.program,patch.controls,&patch.rack);
            }
            auto candidates=batch.listen(regions,[&](double p){
                if(report)report(.10+.90*(index+(round+p)/rounds)/count);
            },measurePreview);
            attempts+=int(candidates.size());
            for(size_t j=0;j<candidates.size();++j)
            {
                const auto& candidate=candidates[j];
                const Fit fit(mask,candidate.magnitudes);
                if(!fit.beats(best))continue;
                if(!patches[j].sweep.empty() && fit.total+.0015>=best.total)continue;
                best=fit;
                winner=std::move(patches[j]);
            }
        }
        part.previews+=attempts;
        part.spectralTrials=attempts;
        part.spectralBefore=float(start.total);
        part.spectralAfter=part.spectralBefore;
        const bool changed=best.beats(start);
        if(changed)
        {
            part.spectralAfter=float(best.total);
            part.parameters=std::move(winner.controls);
            part.presetInserts=std::move(winner.rack);
            if(!winner.sweep.empty())part.motion["Cutoff"]=std::move(winner.sweep);
            part.motion.merge(winner.movement);
        }
        if(solo && part.drums)backbeat::refine(pcm,part,dials,mask,regions,measurePreview);
        if(solo)friction::match(part,dials,mask,voice.magnitudes,regions,measurePreview,changed);
    }
    if(report)report(1.);
}
} // namespace spectral
