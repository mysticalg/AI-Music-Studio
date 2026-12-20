#pragma once
#include "HarmonicFit.h"
#include "PitchContours.h"
#include <array>
#include <cmath>
#include <numbers>

// Follow the spectrum of a single exposed voice. The performance stays
// editable as MIDI with ordinary Mutagen partial controls. Analysis yields
// relative harmonic levels only, with no samples, phase data or audio clips.
namespace aims::rebuild::performance::partials
{
inline constexpr int numbers[]{1,2,3,4,5,6,7,8,9,10,11,12,16,20};
// Keep the four continuous modes free for bells and mallets. For
// strings and winds they can supply missing upper harmonics instead.
inline constexpr int extra[]{13,14,15,17,18,19};
using Levels=std::array<float,std::size(numbers)+std::size(extra)>;
struct Frame
{
    int ms=0;
    Levels weights{};
    float clarity=0,energy=0;
};

inline Frame analyse(const Signal& pcm,int ms,int key,float stretch,bool upper)
{
    Frame result;
    result.ms=ms;
    const auto centre=ms*16;
    auto tuning=upper?pitch::harmonicPitch<7>(pcm,centre,key):pitch::measure(pcm,centre,key);
    const auto offset=tuning.reliability>.12f?std::clamp(tuning.offset,-.68f,.68f):0.f;
    const double hz=440.*std::exp2((key-69+offset)/12.);
    // At low pitches the fundamental requires more time to resolve.
    const int width=std::clamp(int(std::round(4.65*rate/hz)),264,1232);
    const int first=std::max(centre-width,0);
    const int last=std::min(centre+width,int(pcm.mid.size()));
    if(last-first<width)return result;
    const double a=std::numbers::pi/width;
    const auto c=std::cos(a),s=std::sin(a);
    double x=std::cos((first-centre)*a),y=std::sin((first-centre)*a);
    double power=0,volume=0;
    std::array<float,2464> window;
    for(int t=first;t<last;++t)
    {
        const auto w=.5*(1.+x);
        const auto v=pcm.mid[size_t(t)];
        window[size_t(t-first)]=float(w*v);
        power+=w*v*v;volume+=w;
        const auto z=x*c-y*s;
        y=y*c+x*s;x=z;
    }
    if(power<1.e-11)return result;
    result.energy=float(std::sqrt(power/volume));
    double explained=0;
    float peak=0;
    for(size_t k=0;k<result.weights.size();++k)
    {
        const bool fixed=k<std::size(numbers);
        if(!fixed && !upper)break;
        const auto h=fixed?numbers[k]:extra[k-std::size(numbers)];
        const auto tone=hz*h*(fixed?std::sqrt(1.+.0018*stretch*stretch*(h*h-1)):1.);
        if(upper && tone>7020. && !pcm.upper.empty())
        {
            const auto t=size_t(ms/20);
            if(t<pcm.upper.size())
            {
                const float width=std::min(float(.23*hz),std::max(44.f,float(.012*tone)));
                float magnitude=0.f;
                for(auto [frequency,level]:pcm.upper[t])
                {
                    if(level==0)break;
                    const auto gap=float(std::abs(frequency-tone))/width;
                    if(gap<1.f)magnitude=std::max(magnitude,level*(1.f-gap*gap));
                }
                result.weights[k]=std::min(.9f,magnitude*.7071068f/result.energy);
            }
            continue;
        }
        if(tone>rate*.466)continue;
        const auto omega=tone*(2*std::numbers::pi/rate);
        const auto cs=std::cos(omega),sn=std::sin(omega);
        double u=1,v=0,re=0,im=0;
        for(int j=0;j<last-first;++j)
        {
            const auto value=window[size_t(j)];
            re+=u*value;im+=v*value;
            const auto next=u*cs-v*sn;
            v=v*cs+u*sn;u=next;
        }
        const auto contribution=2.*(re*re+im*im)/(volume*power);
        const auto amp=float(std::sqrt(contribution));
        result.weights[k]=amp;
        peak=std::max(peak,amp);
        explained+=contribution;
    }
    result.clarity=std::min(1.f,float(explained));
    for(auto& v:result.weights)
        v=std::clamp((v-.008f)/std::max(peak-.008f,.11f),0.f,1.f);
    return result;
}

// Keep only points needed for an audible change. Curves pass through
// their end points, including the preparation just before each new note.
inline void thin(Line::Curve& line,float error)
{
    if(line.size()<3)return;
    size_t write=0;
    for(size_t start=0;start+1<line.size();)
    {
        float low=-1.e7f,high=1.e7f;
        size_t j=start+1;
        for(;j<line.size();++j)
        {
            const auto dt=float(line[j].first-line[start].first);
            const auto delta=line[j].second-line[start].second;
            if(delta<low*dt || delta>high*dt)break;
            low=std::max(low,(delta-error)/dt);
            high=std::min(high,(delta+error)/dt);
        }
        start=j-1;
        line[++write]=line[start];
    }
    line.resize(write+1);
}

// Bells and bars radiate strong modes in between integer harmonics.
// Follow them with the four freely tuned resonators. Ratios remain
// relative to the MIDI key, so an edited part still transposes.
inline void modes(overtones::Fit& result,const Signal& pcm,const Line& line)
{
    if(line.family!=mallets && line.family!=electricPiano && line.family!=harp &&
       line.family!=pluck && line.family!=organ)return;
    std::array<Line::Curve,4> frequency,level;
    for(size_t i=0;i<line.notes.size();++i)
    {
        const auto& n=line.notes[i];
        const auto stop=i+1<line.notes.size()?std::min(n.end,line.notes[i+1].start):n.end;
        const int start=n.start+3;
        auto peaks=resonances(pcm,n.key,start,std::min(start+139,stop));
        std::erase_if(peaks,[](const Peak& p)
        {
            if(p.ratio<.53f || p.ratio>20.48f || p.amplitude<.058f)return true;
            for(const auto h:numbers)
                if(std::abs(p.ratio-h)<.012f*h+.018f)return true;
            return false;
        });
        const auto sustain=stop>start+235?resonances(pcm,n.key,start+148,std::min(start+337,stop)):std::vector<Peak>{};
        for(size_t j=0;j<frequency.size();++j)
        {
            auto& hz=frequency[j];
            auto& curve=level[j];
            if(j>=peaks.size() && hz.empty())continue;
            const auto y=j<peaks.size()?std::min(100.f,100.f*peaks[j].amplitude):0.f;
            const auto ratio=y>0?5.f*(peaks[j].ratio-.5f):hz.back().second;
            auto set=[&](Line::Curve& c,float value)
            {
                if(c.empty())c.emplace_back(0,i?0.f:value);
                if(c.back().first<start-28)c.emplace_back(start-28,c.back().second);
                if(c.back().first<start-3)c.emplace_back(start-3,value);
                else c.back().second=value;
            };
            set(hz,ratio);
            set(curve,y);
            if(y>.5f && !sustain.empty())
            {
                float later=0;
                for(auto& v:sustain)
                    if(std::abs(v.ratio-peaks[j].ratio)<.017f*v.ratio)
                        later=std::max(later,100.f*v.amplitude);
                if(std::abs(y-later)>3.f)
                {
                    curve.emplace_back(start+44,y);
                    curve.emplace_back(std::min(start+201,stop-25),std::min(100.f,later));
                }
            }
        }
    }
    for(size_t j=0;j<frequency.size();++j)
    {
        if(frequency[j].empty())continue;
        const auto prefix="Mode "+std::to_string(j+1);
        auto add=[&](const std::string& name,Line::Curve& c,float error)
        {
            thin(c,error);
            result.params[name]=c.front().second;
            if(std::any_of(c.begin(),c.end(),[&](auto& v){return std::abs(v.second-c.front().second)>error;}))
                result.motion[name]=std::move(c);
        };
        add(prefix+" Ratio",frequency[j],.033f);
        add(prefix+" Level",level[j],1.1f);
    }
}

inline overtones::Fit follow(const Signal& pcm,const Line& part)
{
    overtones::Fit result;
    if(part.drums || part.notes.size()<2 || !part.motion.empty() || !part.bends.empty())return result;
    size_t simultaneous=0,glides=0;
    int until=0;
    for(auto& n:part.notes)
    {
        if(n.start+55<until)++simultaneous;
        if(n.slide)++glides;
        until=std::max(until,n.end);
    }
    if(simultaneous*11>part.notes.size() || glides*5>part.notes.size() || part.notes.size()>2200)return result;
    const int step=std::clamp(until/8800,32,212);
    // A large stretch calibrated on one note may incorrectly remove
    // a high partial on an instrument that is less inharmonic elsewhere.
    const float stretch=std::min(part.fingerprint.stretch,part.family==piano?.29f:.075f);
    const auto upper=part.family==violin || part.family==strings || isWind(part.family);
    std::array<Line::Curve,std::tuple_size_v<Levels>> curves;
    float quality=0;
    size_t measured=0;
    std::vector<Frame> frames;
    for(size_t i=0;i<part.notes.size();++i)
    {
        const auto& n=part.notes[i];
        const int next=i+1<part.notes.size()?part.notes[i+1].start:int(pcm.mid.size()/16);
        const int end=std::min(n.end,next)-13;
        const auto start=n.start+std::clamp((end-n.start)/4,14,31);
        frames.clear();
        float peak=0;
        if(n.slide || end<=start || n.confidence<.35f)continue;
        for(int t=start;t<end;t+=step)
        {
            const auto y=analyse(pcm,t,n.key,stretch,upper);
            if(y.energy<.000013f || y.clarity<.245f)continue;
            peak=std::max(peak,y.energy);
            frames.push_back(y);
        }
        if(frames.empty())continue;
        std::erase_if(frames,[&](auto& f){return f.energy<peak*.074f || f.clarity<.34f;});
        if(frames.empty())continue;
        float average=0;
        for(auto& frame:frames)average+=frame.clarity;
        quality+=average/float(frames.size());
        ++measured;
        for(size_t k=0;k<curves.size();++k)
        {
            auto& line=curves[k];
            float previous=0;
            for(size_t j=0;j<frames.size();++j)
            {
                const auto& f=frames[j];
                const auto r=f.weights[k];
                const auto before=j?frames[j-1].weights[k]:r;
                const auto after=j+1<frames.size()?frames[j+1].weights[k]:r;
                const auto value=100.f*(.66f*r+.17f*(before+after));
                if(!j)
                {
                    if(line.empty())line.emplace_back(0,value);
                    if(line.back().first<n.start-32)line.emplace_back(n.start-32,line.back().second);
                    if(line.back().first<n.start-2)line.emplace_back(n.start-2,value);
                }
                if(f.ms>line.back().first)line.emplace_back(f.ms,value);
                previous=value;
            }
            if(line.back().first<end)line.emplace_back(end,previous);
        }
    }
    if(measured<2 || measured*5<part.notes.size()*4 || quality<.61f*measured)return result;
    for(size_t k=0;k<std::size(numbers);++k)
    {
        auto& curve=curves[k];
        const auto [a,b]=std::minmax_element(curve.begin(),curve.end(),[](auto& x,auto& y){
            return x.second<y.second;
        });
        const auto control="Match Partial "+std::to_string(numbers[k]);
        result.params[control]=b->second<1.5f?0.f:curve.front().second;
        if(b->second-a->second<3.2f)continue;
        thin(curve,k<5?2.6f:3.6f);
        if(curve.size()>=2)result.motion[control]=std::move(curve);
    }
    result.params["Match Key Tilt"]=50.f;
    result.params["Match Touch"]=0.f;
    result.params["Match Beating"]=std::min(7.f,part.fingerprint.beating*52.f);
    result.params["Match Stretch"]=100.f*stretch;
    result.params["Match Damping"]=0.f;
    result.params["Match Sub"]=0.f;
    if(upper)
    {
        // Use one fixed ratio per mode for the whole phrase. Changing
        // a sounding resonator's frequency at note boundaries would
        // bend the previous release into the new attack.
        std::array<double,std::size(extra)> power{};
        for(size_t i=0;i<power.size();++i)
        {
            const auto& lane=curves[std::size(numbers)+i];
            for(auto [time,gain]:lane)power[i]+=gain*gain;
            power[i]/=lane.size();
        }
        for(int i=0;i<4;++i)
        {
            const auto peak=std::max_element(power.begin(),power.end());
            if(*peak<.24)break;
            const auto k=size_t(peak-power.begin());
            *peak=0;
            auto& lane=curves[std::size(numbers)+k];
            const auto prefix="Mode "+std::to_string(i+1);
            thin(lane,.7f);
            result.params[prefix+" Ratio"]=5.f*(extra[k]-.5f);
            result.params[prefix+" Level"]=lane.front().second;
            if(lane.size()>1)result.motion[prefix+" Level"]=std::move(lane);
        }
    }
    else modes(result,pcm,part);
    return result;
}
// An analysed sustain has no key click, bow friction or chiff of its own.
// Let the instrument articulate the starts of exposed notes. Account for
// short, adjacent notes without making step changes mid-attack.
inline Line::Curve articulation(const Line& part)
{
    Line::Curve mix;
    if(part.notes.empty())return mix;
    const bool struck=isStruck(part.family);
    const float first=struck?42.f:51.f;
    const int rise=std::clamp(int(part.fingerprint.attackMs)+38,64,138);
    mix.emplace_back(0,first);
    for(size_t i=0;i<part.notes.size();++i)
    {
        const auto& e=part.notes[i];
        const auto next=i+1<part.notes.size()?part.notes[i+1].start:e.end+40;
        const int stop=std::min(e.end-9,next-22);
        if(stop<e.start+45 || e.slide)continue;
        auto add=[&](int t,float v){if(t>mix.back().first)mix.emplace_back(t,v);};
        add(e.start-35,mix.back().second);
        add(e.start-3,first);
        add(e.start+std::min(24,(stop-e.start)/4),first);
        add(std::min(stop,e.start+rise),89.f);
    }
    if(mix.size()<4)mix.clear();
    return mix;
}
} // namespace aims::rebuild::performance::partials
