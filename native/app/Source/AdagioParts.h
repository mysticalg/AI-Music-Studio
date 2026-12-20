#pragma once

#include "InstrumentMatch.h"
#include "PartialContours.h"
#include <juce_dsp/juce_dsp.h>

// A bowed section often has no isolated onset at a change of note. Resolve
// overlapping voices on a common tuning grid before trying to follow any
// one of them. Keep only keys, relative harmonic levels and performance
// curves. The VST creates the audio from its own instruments and oscillators.
namespace aims::rebuild::performance::adagio
{
constexpr int order=13, size=1<<order, bins=3750, first=28, last=93;
constexpr int stepMs=40;
constexpr float binHz=float(rate)/size;
constexpr int harmonics[]={1,2,3,4,5,6,7,8,9,10,11,12,16,20};
using Keys=std::array<float,128>;

struct Ears
{
    juce::dsp::FFT fft{order};
    std::vector<float> data=std::vector<float>(2*size);
    std::array<float,bins> midi{},mid{},side{};
    std::vector<float> window;

    Ears()
    {
        for(int b=1;b<bins;++b)midi[b]=69.f+12.f*std::log2(binHz*b/440.f);
    }
    void read(const Signal& pcm,int at,int width)
    {
        if(int(window.size())!=width)
        {
            window.resize(size_t(width));
            for(int j=0;j<width;++j)
                window[j]=float(.5-.5*std::cos(j*(2.*std::numbers::pi/(width-1))));
        }
        auto scan=[&](const auto& samples,auto& power)
        {
            if(samples.empty()){power.fill(0);return;}
            const int start=at-width/2;
            std::fill_n(data.begin(),size,0.f);
            for(int j=std::max(0,-start);j<std::min(width,int(samples.size())-start);++j)
                data[j]=window[j]*samples[size_t(start+j)];
            fft.performFrequencyOnlyForwardTransform(data.data(),true);
            // The real FFT contains only the positive half of the Hann spectrum.
            const float scale=16.f/(3.f*(width-1)*size);
            for(int b=0;b<bins;++b)power[b]=data[b]*data[b]*scale;
        };
        scan(pcm.mid,mid);
        scan(pcm.side,side);
    }
};
inline float quantile(std::vector<float> v,float q)
{
    if(v.empty())return 0.f;
    auto a=v.begin()+int(q*float(v.size()-1));
    std::nth_element(v.begin(),a,v.end());
    return *a;
}

struct Concert
{
    float tuning=0, persistence=0, spread=0, expression=0;
    bool listen(const Signal& pcm,const Arrangement& initial,Ears& ear,bool explicitStrings)
    {
        const int n=int(pcm.fullBand.size());
        if(n<155)return false;
        bool bowed=false;
        for(const auto& line:initial.lines)
            bowed|=line.family==strings || line.family==violin || line.family==uprightBass;
        std::vector<float> levels;
        for(const auto& f:pcm.fullBand)levels.push_back(f[0]*f[0]+f[1]*f[1]);
        const auto floor=std::max(1.e-10f,.0005f*quantile(levels,.96f));
        int moving=0,rising=0;
        double energy=0,stereo=0;
        for(int t=5;t<n;++t)
        {
            if(levels[t]<floor)continue;
            ++moving;
            rising+=levels[t]>4.f*levels[t-5];
            energy+=levels[t];
            stereo+=double(pcm.fullBand[t][1])*pcm.fullBand[t][1];
        }
        // Strong attacks at drum or keyboard rates are evidence against
        // connected bows. Stereo width alone is never a positive decision.
        if(moving<85 || rising>.11*moving || (!explicitStrings && !bowed && stereo<.10*energy))return false;
        std::array<float,1200> previous{};
        std::vector<float> motion,volume,width,high;
        double x=0,y=0,weight=0;
        const int period=std::max(1,n/1500)*5;
        for(int start=2;start<n;start+=period)
        {
            if(levels[start]<floor || start+5>=n)continue;
            for(int offset:{0,5})
            {
                ear.read(pcm,(start+offset)*hop,4096);
                double sum=0,edge=0,apart=0;
                for(int b=18;b<bins;++b)
                {
                    const auto p=ear.mid[b]+ear.side[b];
                    sum+=p;
                    apart+=ear.side[b];
                    if(b>2304)edge+=p;
                }
                const float norm=1.f/float(sum+1.e-15);
                if(offset==0)
                {
                    volume.push_back(10.f*std::log10(float(sum)+1.e-14f));
                    width.push_back(float(apart)*norm);
                    high.push_back(float(edge)*norm);
                }
                float correlation=0,power=0,old=0;
                for(int b=18;b<int(previous.size());++b)
                {
                    const float v=(ear.mid[b]+ear.side[b])*norm;
                    if(offset==0 && b>=44 && b<=768 && v>.0001f)
                    {
                        const float a=2.f*std::numbers::pi_v<float>*ear.midi[b];
                        x+=v*std::cos(a);y+=v*std::sin(a);weight+=v;
                    }
                    correlation+=std::sqrt(v*previous[b]);
                    power+=v;
                    old+=previous[b];
                    previous[b]=v;
                }
                if(offset>0)motion.push_back(correlation/std::sqrt(power*old+1.e-10f));
            }
        }
        if(motion.size()<12 || weight<=0)return false;
        persistence=quantile(motion,.5f);
        spread=quantile(width,.5f);
        expression=quantile(volume,.9f)-quantile(volume,.1f);
        tuning=float(std::atan2(y,x)/(2.*std::numbers::pi));
        const auto support=std::hypot(x,y)/weight;
        const auto seated=spread>.115f && quantile(width,.9f)-quantile(width,.1f)>.075f;
        if(persistence<.864f || quantile(motion,.1f)<.755f || support<.15 ||
           quantile(high,.50f)>.057f)return false;
        // A stable oscillator, a static stereo effect or a choir with
        // accompaniment must not consume all the other instruments.
        return explicitStrings || (expression>3.75f && persistence<.987f && seated &&
            (bowed || (spread>.18f && expression>5.5f && support>.25 &&
                        quantile(motion,.10f)>.806f && rising<.035*moving)));
    }
};

struct Row
{
    Keys power{},basis{};
    float energy=0;
};
inline void pitches(Row& row,const Ears& ear,float tuning)
{
    // Pick maxima, then integrate the skirt around each peak. A bass
    // partial wider than one semitone still belongs to just one key.
    for(int b=19;b+1<bins;++b)
    {
        auto p=[&](int j){return ear.mid[j]+ear.side[j];};
        const float y=p(b),l=p(b-1),r=p(b+1);
        if(y<=l || y<r || y<1.e-16f)continue;
        const float a=std::sqrt(y),u=std::sqrt(l),v=std::sqrt(r);
        const float pitch=ear.midi[b]-tuning+float(8.65617/b)*(v-u)/std::max(1.e-14f,2*a-v-u);
        const int key=int(std::round(pitch));
        if(key<first || key>=126)continue;
        float mass=y;
        for(int i=b-1;i>17 && p(i)<=p(i+1) && p(i)>p(i-1);--i)mass+=p(i);
        for(int i=b+1;i+1<bins && p(i)<=p(i-1) && p(i)>=p(i+1);++i)mass+=p(i);
        row.power[key]+=mass;
        row.energy+=mass;
    }
}

struct Note
{
    int k=0,begin=0,end=0;
    float strength=0;
};

inline void roots(std::vector<Row>& frames,int t)
{
    // The same pitch may be a fundamental and a harmonic of the desks
    // below it. Score coherent runs, with extra support from odd harmonics.
    Keys power{};
    const int n=int(frames.size());
    float level=0;
    for(int i=std::max(0,t-3);i<=std::min(n-1,t+3);++i)
    {
        const float weight=float(4-std::abs(i-t));
        for(int k=first;k<126;++k)power[k]+=weight*frames[i].power[k];
        level+=weight*frames[i].energy;
    }
    if(level<1.e-13f)return;
    for(auto& v:power)v=std::sqrt(v/level);
    auto& result=frames[t].basis;
    constexpr int offsets[]={0,12,19,24,28,31,34,36,38,40,42,43};
    constexpr float weight[]={1.f,.91f,.68f,.54f,.39f,.35f,.25f,.25f,.17f,.13f,.12f,.12f};
    for(int voice=0;voice<9;++voice)
    {
        float best=0;
        int key=0;
        for(int k=first;k<=last;++k)
        {
            if(result[k]>0)continue;
            const float root=power[k],second=power[k+12],third=power[k+19];
            // Broadband rumble and room hum can masquerade as a double
            // bass through the harmonics of much higher instruments.
            if(k<36 && (root<.128f || (second<.038f && third<.045f)))continue;
            if(root<.032f && (second<.071f || third<.046f || k>72))continue;
            const float neighbor=std::max(power[k-1],power[k+1]);
            const float clear=std::clamp(1.23f-neighbor/(root+.06f),.36f,1.f);
            const float link=std::min(root,second)+.79f*std::min(std::max(root,second),third);
            const float cap=std::max(root,.64f*std::min(second,third));
            float sound=1.03f*root*clear+.83f*link;
            for(size_t j=1;j<std::size(offsets) && k+offsets[j]<126;++j)
                sound+=weight[j]*std::min(power[k+offsets[j]],1.9f*cap);
            if(k>81 && second<.10f)sound*=.71f;
            if(t>0 && frames[t-1].basis[k]>.19f && root>.045f)sound*=1.18f;
            if(sound>best){best=sound;key=k;}
        }
        if(!key || best<.13f)break;
        result[key]=best;
        for(int gap:offsets)
        {
            const int j=key+gap;
            if(j>=126)break;
            power[j]*=gap==0 ? 0.f : gap==12 ? .20f : .125f;
            power[j-1]*=.43f;
            power[j+1]*=.43f;
        }
    }
}

inline std::vector<Note> phrases(std::vector<Row>& frames)
{
    const int n=int(frames.size());
    std::vector<float> levels;
    for(int i=0;i<n;++i){roots(frames,i);levels.push_back(frames[i].energy);}
    const float floor=std::max(1.e-12f,quantile(levels,.97f)*.000028f);
    std::vector<Note> notes;
    for(int k=first;k<=last;++k)
    {
        // A violin can coincide with a cello harmonic for several
        // beats. Preserve the independent line through the crossing if
        // the same pitch is still sounding. Do not bridge a genuine rest.
        std::vector<float> support(size_t(n),0.f);
        for(int t=0;t<n;++t)
        {
            const auto& row=frames[t];
            if(row.energy<floor)continue;
            const float relative=row.power[k]/row.energy;
            const float octave=row.power[k+12]/row.energy;
            const float contrast=row.power[k]/(row.power[k+1]+row.power[k-1]+.003f*row.energy);
            const bool clear=contrast>.85f && (relative>.022f || (relative>.0065f && octave>.0045f));
            if(k>=36 && k<=88 && clear)support[t]=std::min(1.f,relative*26.f+octave*9.f);
        }
        int begin=-1,end=0,count=0;
        float peak=0;
        float evidence=0;
        for(int t=0;t<=n;++t)
        {
            const float value=t<n && frames[t].energy>floor ? frames[t].basis[k] : 0.f;
            if(value>.172f || (begin>=0 && t<n && support[t]>.40f && peak>.36f))
            {
                if(begin<0)begin=t;
                ++count;
                evidence+=value;
                peak=std::max(peak,value);
                end=t+1;
            }
            if(begin>=0 && (t==n || t-end>=4))
            {
                if(count>=5 && count*2>=end-begin && (peak>.36f || count>=12) && evidence>1.82f)
                {
                    while(begin>0 && support[begin-1]>.62f)--begin;
                    // The root decision averages seven frames. Locate
                    // each edge in the unsmoothed energy of that line
                    // before assigning desks, or a single change of
                    // finger can be mistaken for two simultaneous bows.
                    const auto strength=[&](int i){
                        const auto& p=frames[size_t(i)].power;
                        return p[k]+.28f*p[k+12]+.13f*p[k+19];
                    };
                    if(end-begin>=9)
                    {
                        float in=0,out=0;
                        for(int i=2;i<=6;++i)
                        {
                            in+=strength(begin+i);
                            out+=strength(end-1-i);
                        }
                        const int from=begin,to=end;
                        while(begin<from+4 && strength(begin)<.055f*in)++begin;
                        while(end>to-4 && end-begin>4 && strength(end-1)<.055f*out)--end;
                    }
                    if(!notes.empty() && notes.back().k==k && begin-notes.back().end<52)
                    {
                        auto& prev=notes.back();
                        int quiet=0;
                        for(int b=prev.end;b<begin;++b)quiet+=support[b]<.15f;
                        if(quiet<=1 || quiet*5<begin-prev.end)
                        {
                            begin=prev.begin;
                            peak=std::max(peak,prev.strength);
                            notes.pop_back();
                        }
                    }
                    notes.push_back({k,begin,end,peak});
                }
                begin=-1;peak=0;count=0;evidence=0;
            }
        }
    }
    std::sort(notes.begin(),notes.end(),[](const auto& a,const auto& b){
        return a.begin!=b.begin ? a.begin<b.begin : a.strength>b.strength;
    });
    return notes;
}


using Levels=std::array<float,std::size(harmonics)>;
struct Envelope
{
    Levels body{};
    float mid=0,side=0,offset=0,confidence=0,variance=0;
    void add(const Envelope& other,float gain)
    {
        for(size_t j=0;j<body.size();++j)body[j]+=gain*other.body[j];
        mid+=gain*other.mid;
        side+=gain*other.side;
        offset+=gain*other.offset;
        confidence+=gain*other.confidence;
        variance+=gain*other.variance;
    }
};
struct Seat
{
    std::vector<Note> notes;
    std::vector<Envelope> bows;
    size_t cursor=0;
    int typical=60,low=0,high=127;
};

inline std::vector<Seat> divide(const std::vector<Note>& notes,const std::vector<Row>& frames)
{
    // Adjacent lines stay on the same desk, even across changes of
    // register. Unisons may rejoin after a divisi passage.
    std::vector<Seat> seats;
    struct Range {int root,lo,hi;};
    // The blended registers overlap. Never hand a bass entry to a
    // violin just because its previous sound ended on the same beat.
    constexpr Range registers[]{{34,28,40},{42,36,58},{48,36,67},{55,38,73},
                                {59,48,79},{64,48,84},{69,55,87},{73,55,91},
                                {77,59,93},{81,64,93},{86,67,93}};
    for(auto r:registers)
    {
        auto& seat=seats.emplace_back();
        seat.typical=r.root;
        seat.low=r.lo;
        seat.high=r.hi;
    }
    for(const auto& note:notes)
    {
        float best=1.e6f;
        Seat* winner=nullptr;
        for(auto& seat:seats)
        {
            if(note.k<seat.low || note.k>seat.high)continue;
            float cost=.68f*std::abs(float(seat.typical-note.k));
            if(!seat.notes.empty())
            {
                const auto& previous=seat.notes.back();
                const int gap=note.begin-previous.end;
                const float step=std::abs(float(note.k-previous.k));
                const bool slur=step<=5.f && note.end-note.begin>10 && previous.end-previous.begin>10;
                if(gap<(slur?-5:-2) || (gap<0 && previous.end-previous.begin<7))continue;
                cost+=.45f*std::min(step,18.f);
                if(gap<=8)cost+=std::min(.78f*step,12.f)-10.f;
                if(gap<0)cost-=1.15f*gap;
            }
            else cost+=9.f;
            if(cost<best){best=cost;winner=&seat;}
        }
        if(!winner)continue;
        auto entry=note;
        if(!winner->notes.empty() && winner->notes.back().end>note.begin)
        {
            // Locate the change of finger where the two competing
            // fundamentals cross. A window can straddle the boundary.
            auto& prev=winner->notes.back();
            float bestError=std::numeric_limits<float>::max();
            for(int cut=note.begin;cut<=std::min(note.end-1,prev.end);++cut)
            {
                float error=0.f;
                for(int t=note.begin;t<prev.end;++t)
                {
                    const auto& p=frames[size_t(t)].power;
                    const int discarded=t<cut ? note.k : prev.k;
                    error+=p[discarded]+.17f*p[discarded+12];
                }
                if(error<bestError){entry.begin=cut;bestError=error;}
            }
            prev.end=entry.begin;
        }
        winner->notes.push_back(entry);
    }
    std::erase_if(seats,[](const auto& v){return v.notes.empty();});
    for(auto& seat:seats)seat.bows.resize(frames.size()*2);
    return seats;
}

// Attribute energy only once when a harmonic is shared by several keys.
// No phase or frequency-bin data leaves this step.
inline void colour(const Ears& ear,const Concert& concert,std::vector<Seat>& seats,int t)
{
    struct Partial {int i,j;float pitch,prior;};
    std::array<Partial,11*std::size(harmonics)> partials{};
    int count=0;
    const int at=t/2;
    static const Levels offsets=[]{
        Levels out{};
        for(size_t j=0;j<out.size();++j)out[j]=12.f*std::log2(float(harmonics[j]));
        return out;
    }();
    for(size_t i=0;i<seats.size();++i)
    {
        auto& seat=seats[i];
        while(seat.cursor<seat.notes.size() && seat.notes[seat.cursor].end<=at)++seat.cursor;
        if(seat.cursor==seat.notes.size() || at<seat.notes[seat.cursor].begin)continue;
        const auto& note=seat.notes[seat.cursor];
        for(size_t j=0;j<offsets.size();++j)
        {
            const float pitch=note.k+concert.tuning+offsets[j];
            if(pitch>124.f)break;
            const float prior=std::sqrt(std::min(1.f,note.strength))/(1.f+.35f*j);
            partials[count++]={int(i),int(j),pitch,prior};
        }
    }
    if(!count)return;
    std::array<float,bins> mass{};
    auto visit=[&](const Partial& p,auto record)
    {
        const float centre=(440.f/binHz)*std::exp2((p.pitch-69.f)/12.f);
        const float radius=std::max(6.2f,.042f*centre);
        for(int b=std::max(18,int(centre-radius));b<std::min(bins,int(centre+radius+1));++b)
        {
            const float u=(b-centre)/radius;
            const float f=std::max(0.f,1.f-u*u);
            record(b,p.prior*f*f);
        }
    };
    for(int i=0;i<count;++i)
        visit(partials[i],[&](int b,float w){mass[b]+=w;});
    for(int i=0;i<count;++i)
    {
        const auto& p=partials[i];
        auto& bow=seats[size_t(p.i)].bows[size_t(t)];
        visit(p,[&](int b,float w){
            const float share=w/(mass[b]+.004f);
            const float mid=share*ear.mid[b],side=share*ear.side[b];
            const float detail=mid+.19f*side;
            bow.mid+=mid;
            bow.side+=side;
            bow.body[p.j]+=detail;
            const float trust=detail*std::min(1.f,.000079f*b*b);
            const float delta=std::clamp(ear.midi[b]-p.pitch,-.48f,.48f);
            bow.offset+=trust*delta;
            // Correct for the measured spectral width of the Hann
            // window itself. Do not misread low-note resolution as vibrato.
            const float width=4096.f/float(ear.window.size());
            bow.variance+=trust*(delta*delta-400.f*width*width/(b*b));
            bow.confidence+=trust;
        });
    }
}

inline Line perform(const Seat& seat,const Concert& concert,const Signal& pcm)
{
    Line part;
    part.family=strings;
    part.confidence=.88f;
    part.stem="strings";
    part.isolatedContour=true;
    std::vector<float> keysPlayed;
    float peak=0;
    for(const auto& e:seat.notes)
    {
        const int duration=e.end-e.begin;
        for(int t=e.begin*2;t<e.end*2;++t)
        {
            const auto& bow=seat.bows[size_t(t)];
            peak=std::max(peak,bow.mid+bow.side);
        }
        keysPlayed.insert(keysPlayed.end(),size_t(duration),float(e.k));
    }
    if(peak<=1.e-11f)return part;
    const float key=quantile(keysPlayed,.5f);
    const bool low=seat.low<36;
    const bool cello=seat.low<48;
    const bool viola=!cello && (seat.low<55 || key<64);
    const std::string preset=low?"Recorded Bowed Bass":cello?"Recorded Cello Section":
                              viola?"Recorded Viola Section":"Recorded Violin Section";
    part.family=low?uprightBass:strings;
    for(int i=0;i<programCount();++i)
        if(programFamily(i)==part.family && preset==programName(i)){part.program=i;break;}
    if(programFamily(part.program)!=part.family)return part;
    part.variant=low?"Adagio basses":cello?"Adagio cellos":viola?"Adagio violas":
                 key<70?"Adagio second violins":"Adagio first violins";
    part.parameters=programControls(part.program);
    auto& controls=part.parameters;
    for(auto [name,v]:std::map<std::string,float>{
        {"Adagio Blend",100.f},{"Bow Rise",4.6f},{"Connected Bows",76.f},
        {"Bow Swell",12.f},{"Desk Spread",44.f},{"Section Width",52.f},
        {"String Vibrato",27.f},{"String Warmth",13.f},{"Bow Spectrum",58.f},{"Bow Air",23.f},
        {"Match Blend",83.f},{"Match Decay",0.f},{"Match Damping",0.f},{"Match Air",0.f},
        {"Match Strike",0.f},{"Match Touch",0.f},{"Match Beating",0.f},
        {"Amp Attack",.046f},{"Amp Release",.69f},{"Amp Sustain",100.f},
        {"LFO1 -> Pitch",0.f},{"FX Mix",0.f},{"Reverb Mix",0.f},{"Delay Send",0.f},
        {"Cutoff",78.f},{"Filter Env Amount",0.f}})
        controls[name]=v;
    if(low)
    {
        for(auto id:{"Adagio Blend","Bow Rise","Connected Bows","Bow Swell","Desk Spread",
                     "Section Width","String Vibrato","String Warmth","Bow Spectrum","Bow Air","LFO1 -> Pitch"})
            controls.erase(id);
    }
    part.referencePower.resize(pcm.fullBand.size());
    const int length=int(pcm.mid.size()/16);
    std::array<Line::Curve,std::size(harmonics)> partial;
    Line::Curve stage,spread,vibrato,character,texture;
    for(const auto& note:seat.notes)
    {
        double sum=0;
        const int begin=2*note.begin,end=2*note.end;
        for(int i=begin;i<end;++i)
        {
            const auto& bow=seat.bows[size_t(i)];
            sum+=bow.mid+bow.side;
        }
        const float local=float(sum/(end-begin));
        if(local<peak*1.e-6f)continue;
        auto& n=part.notes.emplace_back();
        n.key=note.k;
        n.start=std::max(0,note.begin*stepMs-18);
        n.end=std::min(length,note.end*stepMs-18);
        n.attack=34;
        n.confidence=std::min(1.f,note.strength);
        n.sustain=.96f;
        n.strength=n.level=std::sqrt(local);
        n.velocity=std::clamp(112.f*std::pow(local/peak,.16f),29.f,115.f);
        for(int t=begin;t<end && t<int(part.referencePower.size());++t)
        {
            const auto& bow=seat.bows[size_t(t)];
            part.referencePower[size_t(t)]=bow.mid+bow.side;
            Envelope filtered;
            for(int i=std::max(begin,t-1);i<=std::min(end-1,t+1);++i)
                filtered.add(seat.bows[size_t(i)],t==i ? 4.f : 1.f);
            const float maximum=*std::max_element(filtered.body.begin(),filtered.body.end());
            if(maximum<1.e-15f)continue;
            const int at=t*(stepMs/2);
            const float delta=filtered.offset/(filtered.confidence+1.e-14f);
            const float pitch=concert.tuning+delta;
            Envelope localBow;
            for(int i=std::max(begin,t-8);i<=std::min(end-1,t+8);++i)
                localBow.add(seat.bows[size_t(i)],float(9-std::abs(i-t)));
            const float weight=1.f/(localBow.confidence+1.e-14f);
            const float shift=localBow.offset*weight;
            const float dispersion=std::sqrt(std::max(0.f,localBow.variance*weight-shift*shift));
            const float singing=std::clamp((note.k-55.f)/25.f,0.f,1.f);
            const float opening=std::clamp((dispersion-.045f)*5.f,0.f,1.f)*(.6f+.4f*singing);
            spread.emplace_back(at,9.f+60.f*opening+17.f*singing);
            vibrato.emplace_back(at,17.f+32.f*opening+14.f*singing);
            const float sky=std::clamp((note.k-69.f)/11.f,0.f,1.f);
            texture.emplace_back(at,50.f-25.f*sky);
            character.emplace_back(at,low ? 36.f : 78.f+5.f*singing);
            part.bends.emplace_back(std::max(0,at-3),50.f+pitch*(100.f/24.f));
            const float width=std::sqrt((filtered.side+.10f*local)/(filtered.mid+.10f*local));
            stage.emplace_back(at,std::clamp((78.f+3.f*sky)*width,0.f,100.f));
            for(size_t h=0;h<partial.size();++h)
                partial[h].emplace_back(at,100.f*std::sqrt(filtered.body[h]/maximum));
        }
    }
    if(part.notes.empty())return part;
    partials::thin(part.bends,.085f);
    controls["Pitch Offset"]=part.bends.empty()?50.f:part.bends.front().second;
    auto automate=[&](const std::string& name,Line::Curve& lane,float tolerance){
        if(lane.empty())return;
        partials::thin(lane,tolerance);
        const float value=lane.front().second;
        controls[name]=value;
        if(std::any_of(lane.begin(),lane.end(),[&](const auto& p){return std::abs(p.second-value)>tolerance;}))
            part.motion[name]=std::move(lane);
    };
    if(!low)
    {
        automate("Bow Spectrum",texture,3.f);
        automate("Section Width",stage,6.f);
        automate("Desk Spread",spread,6.f);
        automate("String Vibrato",vibrato,5.f);
    }
    automate("Match Blend",character,2.f);
    for(size_t j=0;j<partial.size();++j)
        automate("Match Partial "+std::to_string(harmonics[j]),partial[j],j<=4 ? 3.4f : 4.6f);
    part.fingerprint=measured(part.program,int(key));
    part.fingerprint.name=part.variant;
    if(!low)part.fingerprint.adagioVoice=controls.at("Recorded Voice")*.01f;
    part.fingerprint.program=part.program;
    return part;
}

bool arrange(const Signal& pcm,const Selection& options,Arrangement& initial,const Report& report)
{
    const bool targeted=options.instrument==strings;
    if(!options.audition || (!targeted && (options.solo || options.instrument>=0)) ||
       options.drumsOnly || !options.harmony || options.requested.program>=0 || options.requested.custom)
        return false;
    Ears ear;
    Concert concert;
    if(!concert.listen(pcm,initial,ear,targeted))return false;
    const int n=int(pcm.fullBand.size()+1)/2;
    std::vector<Row> frames(static_cast<size_t>(n));
    Arrangement song;
    song.bowedFraction.resize(pcm.fullBand.size());
    for(int t=0;t<n;++t)
    {
        if(report && t%128==0)report(.40*t/n);
        ear.read(pcm,t*2*hop,4096);
        pitches(frames[t],ear,concert.tuning);
        // Low-frequency room motion must not turn into audible held
        // notes when the orchestra falls silent. Estimate the proportion
        // with the long window to keep the lowest bass strings intact.
        float below=.5f*(ear.mid[0]+ear.side[0]), inRange=0.f;
        for(int b=1;b<bins;++b)
            (b<18?below:inRange)+=ear.mid[b]+ear.side[b];
        const float share=inRange/(inRange+below+1.e-19f);
        song.bowedFraction[size_t(2*t)]=share;
        if(2*t+1<int(song.bowedFraction.size()))song.bowedFraction[size_t(2*t+1)]=share;
    }
    auto notes=phrases(frames);
    if(notes.size()<3)return false;
    auto seats=divide(notes,frames);
    if(seats.size()<2)return false;
    int active=0;
    for(const auto& seat:seats)for(const auto& note:seat.notes)active+=note.end-note.begin;
    if(active<n*1.25)return false;
    for(int t=0;t<int(pcm.fullBand.size());++t)
    {
        if(report && t%128==0)report(.44+.25*t/n);
        // A faster analysis for the upper strings resolves bow movement
        // that is smeared by the window needed for low fundamentals.
        const auto& row=frames[t/2];
        const float high=std::accumulate(row.power.begin()+76,row.power.end(),0.f);
        ear.read(pcm,t*hop,high>.57f*row.energy ? 1008 : 1672);
        colour(ear,concert,seats,t);
    }
    song.style="Bowed strings";
    song.genre="Orchestral / legato strings";
    song.tempo=options.bpm;
    song.genreSupport=concert.persistence;
    song.layered=true;
    song.adagio=true;
    for(const auto& seat:seats)
    {
        auto part=perform(seat,concert,pcm);
        if(!part.notes.empty())song.lines.push_back(std::move(part));
    }
    if(song.lines.size()<2)return false;
    std::map<std::string,int> desks,ordinals;
    for(auto& line:song.lines)++desks[line.variant];
    for(auto& line:song.lines)
        if(desks[line.variant]>1)
        {
            const auto i=++ordinals[line.variant];
            line.variant+=" "+std::to_string(i);
        }
    song.similarity=concert.persistence;
    initial=std::move(song);
    return true;
}
} // namespace aims::rebuild::performance::adagio
