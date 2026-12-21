#pragma once
#include "InstrumentMatch.h"
#include <juce_dsp/juce_dsp.h>
#include <algorithm>
#include <cmath>
#include <numbers>

// A distorted string, its harmonics and its echo can be assigned to three
// different players. Before subdividing the accompaniment, test whether a
// single moving fundamental accounts for most of the audible peaks.
namespace aims::rebuild::performance::melody
{
struct Tracker
{
    static constexpr int bottom=38, count=56, partials=15;
    static constexpr int order=12, size=1<<order, bins=6100*size/rate;
    static constexpr int width=1456, stride=rate/100;
    struct Frame
    {
        std::array<std::uint8_t,count> previous{};
        float level=0,focus=0,fundamental=0;
        int key=0;
    };
    struct Region {int lo=0,hi=0;};
    std::array<std::array<Region,partials>,count> areas{};
    std::array<int,count> peaks{};
    std::array<float,partials> weights{};
    std::array<float,width> hann{};
    std::vector<Frame> frames;
    float top=0;
    Tracker()
    {
        for(int i=0;i<width;++i)
            hann[i]=float(.5-.5*std::cos(2.*std::numbers::pi*i/(width-1)));
        for(int i=0;i<partials;++i)weights[i]=1.f/std::sqrt(float(i+1));
        for(int k=0;k<count;++k)
        {
            const double u=440.*std::exp2((bottom+k-69.)/12.)*size/rate;
            peaks[k]=int(std::round(u));
            for(int j=0;j<partials;++j)
            {
                const auto p=(j+1)*u;
                areas[k][j]={std::min(bins,int(std::floor(.98*p-1.38))),
                             std::min(bins,int(std::ceil(1.02*p+1.38))+1)};
            }
        }
    }

    void analyse(const std::vector<float>& x,const Report& progress,bool legato=false)
    {
        juce::dsp::FFT fft(order);
        std::array<float,2*size> spectrum;
        std::array<float,bins+1> accumulated{};
        std::array<float,count> score{},next{};
        const int total=int((x.size()+stride-1)/stride);
        frames.resize(size_t(total));
        for(int t=0;t<total;++t)
        {
            if(progress && !(t%256))progress(double(t)/total);
            auto& frame=frames[size_t(t)];
            spectrum.fill(0);
            const int start=t*stride-width/2;
            for(int i=std::max(0,-start);i<std::min(width,int(x.size())-start);++i)
                spectrum[size_t(i)]=x[size_t(start+i)]*hann[size_t(i)];
            fft.performFrequencyOnlyForwardTransform(spectrum.data(),true);
            float peak=1.e-9f;
            for(int j=12;j<bins;++j)
            {
                const auto s=spectrum[j];
                const bool maximum=s>spectrum[j-1] && s>spectrum[j+1];
                accumulated[j+1]=accumulated[j]+(maximum?s*s:0.f);
                peak=std::max(peak,s);
            }
            frame.level=std::sqrt(accumulated.back())*4/width;
            top=std::max(top,frame.level);
            const float scale=1.f/(accumulated.back()+1.e-10f);
            float best=0;
            for(int k=0;k<count;++k)
            {
                float focus=0,votes=0,first=0,odd=0,even=0,support=0;
                for(int h=0;h<partials;++h)
                {
                    const auto region=areas[k][h];
                    if(region.lo>=bins)break;
                    const float power=(accumulated[region.hi]-accumulated[region.lo])*scale;
                    if(h==0)first=power;
                    const float amplitude=std::sqrt(power);
                    if(legato && h<8)
                    {
                        (h%2?even:odd)+=amplitude;
                        support+=std::min(1.f,8*amplitude);
                    }
                    focus+=power;
                    votes+=amplitude*(.44f*weights[h]-(h%2?.05f:0.f));
                }
                const auto centre=spectrum.begin()+peaks[k];
                const auto direct=*std::max_element(centre-2,centre+3)/peak;
                // A moving formant can shift the loudest peak several
                // octaves while both odd and even harmonics keep ringing.
                // An octave below a pure note has no odd support.
                const float offer=legato ? .72f*focus+.30f*votes+.25f*std::sqrt(std::min(odd,even))+.11f*support
                                         : votes+.53f*focus+.16f*std::pow(first,.35f);
                if(offer>best)
                {
                    best=offer;
                    frame.focus=focus;
                    frame.fundamental=first;
                }
                // Changes of string cost less than an isolated octave
                // outlier. Never require the pitches to fit a scale.
                float prior=score[k];
                frame.previous[k]=std::uint8_t(k);
                for(int j=0;j<count;++j)
                {
                    const float path=legato ? score[j]-1.23f-.08f*std::abs(j-k)
                                            : score[j]-.55f-.014f*std::abs(j-k);
                    if(path>prior){prior=path;frame.previous[k]=std::uint8_t(j);}
                }
                next[k]=prior+offer+(legato?.18f:.37f)*direct-.01f*std::max(0,51-bottom-k);
            }
            const float ceiling=*std::max_element(next.begin(),next.end());
            for(int k=0;k<count;++k)score[k]=next[k]-ceiling;
        }
        int k=int(std::max_element(score.begin(),score.end())-score.begin());
        for(auto it=frames.rbegin();it!=frames.rend();++it)
        {
            it->key=k+bottom;
            k=it->previous[k];
        }
    }
    // Fraction of the clearly pitched frames where the polyphonic
    // reading holds several keys even as one new note dominates.
    float overlap(const Arrangement& scene) const
    {
        std::vector<int> changes(frames.size()+1);
        for(const auto& part:scene.lines)
            for(const auto& e:part.notes)
            {
                const int a=std::clamp((e.start+5)/10,0,int(frames.size()));
                const int b=std::clamp(e.end/10,a,int(frames.size()));
                ++changes[size_t(a)];--changes[size_t(b)];
            }
        int active=0,shared=0,held=0;
        for(size_t i=0;i<frames.size();++i)
        {
            held+=changes[i];
            const auto& f=frames[i];
            if(f.level<.125f*top || f.focus<.69f || f.fundamental<.24f)continue;
            ++active;
            if(held>=2)++shared;
        }
        return float(shared)/std::max(active,1);
    }
    bool focused() const
    {
        int active=0,strong=0,upper=0;
        double fundamental=0,energy=0;
        for(const auto& f:frames)
            if(f.level>top*.125f)
            {
                ++active;
                if(f.focus>.80f)++strong;
                if(f.key>=56)++upper;
                energy+=f.focus;
                fundamental+=f.fundamental;
            }
        return active>120 && strong>.24f*active && upper>.50f*active &&
               fundamental>.26*active && energy>.638*active;
    }

    Line phrase(const Arrangement& scene,bool legato=false) const
    {
        const int n=int(frames.size());
        Line line;
        const auto nearby=[&](int begin,int end,int pitch)->const Played*{
            const Played* winner=nullptr;
            int closest=76;
            for(const auto& part:scene.lines)
            {
                auto it=std::lower_bound(part.notes.begin(),part.notes.end(),begin-75,
                    [](const auto& e,int t){return e.start<t;});
                for(;it!=part.notes.end() && it->start<std::min(end,begin+75);++it)
                {
                    const int d=std::abs(it->start-begin);
                    if(it->key==pitch && d<closest){winner=&*it;closest=d;}
                }
            }
            return winner;
        };
        int next=0;
        for(int a=0;a<n;a=next)
        {
            if(legato && frames[size_t(a)].level<top*.021f){next=a+1;continue;}
            const int key=frames[size_t(a)].key;
            float high=0,focus=0;
            for(next=a;next<n && frames[size_t(next)].key==key;++next)
            {
                const auto& frame=frames[size_t(next)];
                if(legato && frame.level<top*.021f)break;
                focus+=frame.focus;
                high=std::max(high,frame.level);
            }
            focus/=next-a;
            if(next-a<(legato?7:4) || high<(legato?.043f:.082f)*top || focus<.46f)continue;
            int start=a*10,end=next*10-10;
            while(end>start+36 && frames[size_t(end/10)].level<.13f*high)end-=10;
            if(legato)
            {
                while(start+36<end && frames[size_t(start/10)].level<.09f*high)start+=10;
                if(end-start<50)continue;
            }
            Played note;
            if(auto old=nearby(start,end,key))
            {
                note=*old;
                if(std::abs(old->start-start)<16 && old->start+30<=end)start=old->start;
                ++line.aligned;
            }
            else ++line.recovered;
            if(!line.notes.empty())line.notes.back().end=std::min(line.notes.back().end,start-1);
            note.key=key;
            note.start=start;
            note.end=end;
            note.level=high;
            note.strength=high/top;
            note.clarity=note.confidence=focus;
            note.onset=std::max(.61f,note.onset);
            note.slide=false;
            line.notes.push_back(std::move(note));
        }
        if(legato)return line;
        // A held chord or double-stop can interrupt the run. Retain the
        // polyphonic reading there, including pitches on different strings.
        const auto runs=line.notes.size();
        if(runs<7)return {};
        for(auto& part:scene.lines)
            for(const auto& old:part.notes)
            {
                const auto a=std::clamp(old.start/10,0,n),b=std::clamp(old.end/10,a,std::min(n,a+17));
                if(b-a<3)continue;
                float focus=0;
                for(int t=a;t<b;++t)focus+=frames[size_t(t)].focus;
                if(focus>.54f*(b-a))continue;
                auto it=std::lower_bound(line.notes.begin(),line.notes.begin()+runs,old.start-54,
                    [](const auto& e,int t){return e.start<t;});
                while(it!=line.notes.begin()+runs && it->start<old.end && it->key!=old.key)++it;
                if(it==line.notes.begin()+runs || it->start>=old.end)line.notes.push_back(old);
            }
        std::stable_sort(line.notes.begin(),line.notes.end(),[](auto& x,auto& y){return x.start<y.start;});
        return line;
    }
};

// A separator's melody channel can carry sustained synth and wind
// phrases as well as voices. Keep the existing instrument judgement and
// compare two performances only where the melody readings disagree.
inline Arrangement sustained(const Signal& signal,const Arrangement& scene,
                             const Selection& options,const Report& progress)
{
    const bool direct=options.stem.empty();
    if((!direct && options.stem!="vocals") || !options.audition || options.instrument>=0 ||
       options.requested.custom || options.requested.program>=0 || scene.lines.empty() ||
       scene.lines.size()>(direct?3:1) || signal.mid.size()<2*rate || scene.adagio || scene.individual)return {};
    int bottom=128,top=0,held=0;
    for(const auto& part:scene.lines)
    {
        if(part.drums || part.chords || !part.voicing.empty() || part.notes.empty() ||
           part.fingerprint.custom || part.steadyPulse || part.resonantPhrase)return {};
        for(const auto& n:part.notes)
        {
            bottom=std::min(bottom,n.key);
            top=std::max(top,n.key);
            if(n.end-n.start>=400)++held;
        }
    }
    if(!held || (direct && top-bottom<18))return {};
    Tracker tracker;
    tracker.analyse(signal.mid,progress,true);
    if(tracker.top<1.e-6f)return {};
    auto line=tracker.phrase(scene,true);
    if(line.notes.size()<3)return {};
    // Require evidence that notes were actually transcribed on higher
    // harmonics. Close neighbouring keys are often deliberate ornaments.
    // On a full mix demand that the other parts also follow the lower
    // line. Preserve independent players and octave doubles.
    size_t choice=0;
    int readings=0,explained=0,upper=0,matched=-1;
    for(size_t i=0;i<scene.lines.size();++i)
    {
        int roots=0;
        for(const auto& n:scene.lines[i].notes)
            for(int t=std::max(0,n.start/10);t<int(tracker.frames.size()) && t*10<n.end;t+=3)
            {
                const auto& frame=tracker.frames[size_t(t)];
                if(frame.level<.06f*tracker.top)continue;
                ++readings;
                const auto gap=n.key-frame.key;
                if(gap==0)++roots;
                const auto multiple=std::round(std::exp2(gap/12.f));
                if(multiple>=1 && multiple<=12 && std::abs(gap-12.f*std::log2(multiple))<.55f)
                {
                    ++explained;
                    if(multiple>=3)++upper;
                }
            }
        if(roots>matched){matched=roots;choice=i;}
    }
    if(upper<12 || upper<.07f*readings || (direct && explained<.85f*readings))return {};
    int duration=0;
    for(const auto& n:line.notes)duration+=n.end-n.start;
    if(duration<1250)return {};
    auto result=scene;
    result.lines={scene.lines[choice]};
    auto& take=result.lines.front();
    take.notes=std::move(line.notes);
    take.aligned=line.aligned;
    take.recovered=line.recovered;
    for(auto& n:take.notes)
        n.velocity=std::clamp(112.f*std::sqrt(n.strength),24.f,120.f);
    if(scene.lines.size()>1)
    {
        // When the detector split a tone, compare voices suggested by
        // both the attack and the sustain on the reunited performance.
        for(const auto& other:scene.lines)
            if(!other.choices.empty() && std::none_of(take.choices.begin(),take.choices.end(),
               [&](const auto& c){return c.program==other.choices.front().program;}))
                take.choices.insert(take.choices.begin()+std::min<size_t>(1,take.choices.size()),other.choices.front());
    }
    return result;
}

struct ListeningTest
{
    bool compared=false,selected=false;
    float original=0,revised=0,pitch=0,originalPitch=0;
};

// Use the same passages for both readings. On separated parts require
// better pitch agreement as well. A direct mix may contain several
// original parts, so require a strong absolute fit from the solo.
inline ListeningTest compareSustain(const Signal& signal,const Analysis& analysis,const Selection& options,
                                    Arrangement& scene,const Report& progress)
{
    auto held=sustained(signal,scene,options,[&](double p){progress(.1*p);});
    if(held.lines.empty())return {};
    const auto layout=scene;
    refine(signal,analysis,options,scene,[&](double p){progress(.1+.43*p);});
    refine(signal,analysis,options,held,[&](double p){progress(.53+.43*p);},&layout);
    ListeningTest trial;
    trial.compared=true;
    trial.original=scene.similarity;
    trial.revised=held.similarity;
    const auto pitchFit=[&](const auto& line){
        return phraseFit(analysis,line,line.presetInserts);
    };
    trial.pitch=pitchFit(held.lines.front());
    if(scene.lines.size()==1)trial.originalPitch=pitchFit(scene.lines.front());
    trial.selected=scene.lines.size()==1
        ? trial.pitch>trial.originalPitch+.006f && trial.revised>trial.original+.002f
        : trial.pitch>.93f && trial.revised>trial.original+.015f;
    if(trial.selected)scene=std::move(held);
    return trial;
}

inline Arrangement candidate(const Signal& source,const Arrangement& scene,const Arrangement& guide,
                             const Selection& options,float& overlap,const Report& progress)
{
    if(source.mid.size()<rate*2 || scene.lines.empty() || options.requested.program>=0 || options.requested.custom ||
       options.instrument>=0 || !options.audition || options.guided)return {};
    auto guitarPart=[](auto& song){
        return std::any_of(song.lines.begin(),song.lines.end(),[](auto& p){
            return p.family==guitar && p.notes.size()>=8;
        });
    };
    if(!guitarPart(scene) && !guitarPart(guide))return {};
    Tracker tracker;
    tracker.analyse(source.mid,progress);
    if(!tracker.focused())return {};
    overlap=tracker.overlap(scene);
    auto part=tracker.phrase(scene);
    if(part.notes.empty())return {};
    part.stem=options.stem;
    selectVoice(part,guitar,options);
    Arrangement result;
    result.lines.push_back(std::move(part));
    return result;
}
} // namespace aims::rebuild::performance::melody
