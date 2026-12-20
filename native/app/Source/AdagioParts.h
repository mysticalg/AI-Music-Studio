#pragma once

#include "InstrumentMatch.h"
#include "PartialContours.h"
#include "PitchContours.h"
#include "TonalFingerprints.h"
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
        const bool singleSection=bowed && initial.lines.size()==1 && !initial.lines.front().drums;
        if(moving<85 || rising>.11*moving || (!explicitStrings && !bowed && stereo<.10*energy))return false;
        // A piano in a reverberant room can be as wide and persistent
        // as an ensemble. Count distinct, abrupt increases of both level
        // and treble over 40 ms, ignoring a single opening downbeat.
        if(!explicitStrings)
        {
            std::array<float,3> edge{};
            int strikes=0,lastStrike=-7;
            const float gate=.015f*quantile(levels,.95f);
            for(int t=0;t<n;++t)
            {
                const size_t from=size_t(t)*hop,to=std::min(pcm.mid.size(),from+hop);
                float power=0;
                for(size_t i=from+1;i<to;++i)
                {
                    const float l=pcm.mid[i]-pcm.mid[i-1];
                    const float r=i<pcm.side.size()?pcm.side[i]-pcm.side[i-1]:0.f;
                    power+=l*l+r*r;
                }
                edge[t%3]=power;
                if(t<2 || t-lastStrike<7 || levels[t]<gate)continue;
                const bool hammer=levels[t]>1.85f*levels[t-2] && power>5.f*edge[(t-2)%3];
                if(hammer || (t>=3 && levels[t]>6.f*levels[t-3]))
                {
                    lastStrike=t;
                    ++strikes;
                }
            }
            if(strikes>=3 && strikes>.0055f*moving)return false;
        }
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
        const float quiet=quantile(motion,.1f);
        if(persistence<.825f || quiet<.69f || support<.15 || quantile(high,.50f)>.057f)return false;
        // A narrow recording can contain a whole section. Insist on
        // agreement with the initial timbre, independent movement and
        // a continuous tone before treating it as more than one line.
        // A bass and its upper partials can first be classified as a
        // separate synth. Check whether the bowed voices still carry
        // the performance, including its exposed responses.
        size_t totalNotes=0,stringNotes=0;
        bool kit=false;
        for(const auto& line:initial.lines)
        {
            totalNotes+=line.notes.size();
            kit|=line.drums;
            if(line.family==violin || line.family==strings || line.family==uprightBass)
                stringNotes+=line.notes.size();
        }
        const bool foreground=!kit && stringNotes*5>=3*totalNotes && stringNotes>=12 &&
            initial.lines.size()<=3 && quiet>.75f && expression>7.f &&
            quantile(width,.9f)-quantile(width,.1f)>.11f;
        // A rapid succession of separate bow strokes needs the short
        // onset windows. Do not turn them into held chords.
        if(!explicitStrings && totalNotes*50>8*n && persistence<.86f)return false;
        if((singleSection || foreground) && expression>3.75f && persistence<.973f && rising<.033*moving &&
           support>.235 && support<.65 && quantile(high,.5f)>.000012f)
            return true;
        if(persistence<.864f || quiet<.755f)return false;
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
        const float body=std::max(power[key],power[key+12]);
        for(int gap:offsets)
        {
            const int j=key+gap;
            if(j>=126)break;
            // A violin can move independently through the third or
            // fifth partial of the low strings. Keep a strong root with
            // a coherent upper series available to the next pass.
            const bool distinct=gap>=19 && j<=last && power[j]>std::max(.17f,.84f*body) &&
                 power[j+12]>.072f && (power[j+19]>.047f || power[j+24]>.062f);
            power[j]*=distinct ? .78f : gap==0 ? 0.f : gap==12 ? .20f : .125f;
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


// A plucked accompaniment can disappear before a long-window pitch
// tracker settles. Look for repeated ensembles of fast onsets, then
// reconcile each group with the sustained energy of the bowed players.
struct Continuo
{
    struct Chord
    {
        int start=0, end=0;
        std::vector<Played> keys;
        int bassDrop=0;
    };
    std::vector<Chord> changes;
    std::vector<Played> shortNotes;
    float tempo=0.f;
    bool triple=false;
    // Estimate the pulse from simultaneous chord changes. A noisy
    // attack may be split into several short detections across stems.
    // Group them only on a reliable pulse, retaining played times.
    bool regroup(const std::vector<Played>& attacks)
    {
        if(changes.size()<7)return false;
        double best=0;
        int period=0;
        const auto start=changes.front().start;
        for(int step=500;step<=1650;++step)
        {
            double sum=0;
            int adjacent=0,last=-99;
            for(const auto& chord:changes)
            {
                const double beats=double(chord.start-start)/step;
                const int index=int(std::round(beats));
                adjacent+=index==last+1;
                last=index;
                const double distance=beats-index;
                sum+=std::max(0.,1.-32.*distance*distance);
            }
            if(adjacent>=2 && sum>best){period=step;best=sum;}
        }
        if(!period || best<.77*changes.size())return false;
        tempo=60000.f/period;
        // The chord accents distinguish a slow triple metre from a
        // four-beat default. Require several independent downbeats.
        std::array<int,3> three{};
        std::array<int,4> four{};
        int previous=-1;
        for(const auto& c:changes)
        {
            const int beat=int(std::round(double(c.start-start)/period));
            if(beat==previous)continue;
            ++three[beat%3];
            ++four[beat%4];
            previous=beat;
        }
        const int accents=*std::max_element(three.begin(),three.end());
        triple=accents>=5 && accents>.56f*changes.size() &&
               accents>=*std::max_element(four.begin(),four.end())+2;
        // Do not replace already coherent attacks. This second pass
        // is for split and delayed groups, not a note quantiser.
        int off=0;
        for(const auto& c:changes)
            if(std::abs(std::remainder(double(c.start-start),period))>68.)++off;
        if(off==0)return false;
        std::map<int,Chord> groups;
        const int radius=std::min(218,int(.19*period));
        for(auto key:attacks)
        {
            const auto index=int(std::round(double(key.start-start)/period));
            const auto expected=start+period*index;
            if(std::abs(key.start-expected)>radius)continue;
            auto& chord=groups[index];
            auto& keys=chord.keys;
            auto same=std::find_if(keys.begin(),keys.end(),[&](const auto& v){return v.key==key.key;});
            if(same!=keys.end())
            {
                if(std::abs(key.start-expected)<std::abs(same->start-expected))same->start=key.start;
                same->end=std::max(same->end,key.end);
            }
            else keys.push_back(key);
            chord.end=std::max(key.end,chord.end);
        }
        std::vector<Chord> resolved;
        for(auto& [index,chord]:groups)
        {
            if(chord.keys.size()<3)continue;
            int bottom=127,held=0;
            std::vector<int> times;
            for(auto& note:chord.keys)
            {
                bottom=std::min(bottom,note.key);
                held+=note.end-note.start>period*.54;
                if(std::abs(note.start-start-index*period)<=95)times.push_back(note.start);
            }
            if((bottom>=60 && held<2) || (chord.keys.size()==3 && bottom>58) || times.size()<2)continue;
            std::sort(times.begin(),times.end());
            chord.start=times[times.size()/3];
            resolved.push_back(std::move(chord));
        }
        if(resolved.size()<changes.size())return false;
        for(auto& chord:resolved)
        {
            // Very early fragments belong to the outgoing player.
            std::erase_if(chord.keys,[&](const auto& note){return note.start<chord.start-110;});
        }
        changes=std::move(resolved);
        return true;
    }

    bool collect(const Arrangement& initial,const std::vector<Row>& frames)
    {
        std::vector<Played> attacks;
        for(const auto& part:initial.lines)
            if(!part.drums)
                for(const auto& p:part.notes)
                    if(p.key>=first && p.key<=last && p.end-p.start>=48)attacks.push_back(p);
        std::sort(attacks.begin(),attacks.end(),[](const auto& a,const auto& b){return a.start<b.start;});
        int struck=0,low=0;
        for(size_t i=0;i<attacks.size();)
        {
            const int start=attacks[i].start;
            Chord chord;
            chord.start=start;
            int brief=0,held=0,bottom=127;
            for(;i<attacks.size() && attacks[i].start<=start+116 &&
                (chord.keys.empty() || attacks[i].start<=chord.keys.back().start+76);++i)
            {
                const auto& key=attacks[i];
                if(std::any_of(chord.keys.begin(),chord.keys.end(),[&](auto& p){return p.key==key.key;}))continue;
                chord.keys.push_back(key);
                bottom=std::min(bottom,key.key);
                const auto length=key.end-key.start;
                if(length<710 && key.key>=48 && key.key<=77)++brief;
                if(length>720)++held;
                chord.end=std::max(chord.end,key.end);
            }
            if((chord.keys.size()<4 && !(bottom<60 && chord.keys.size()==3 && held>=2)) || held<1)continue;
            // A short pickup should not pull the pulse earlier.
            chord.start=chord.keys[chord.keys.size()/3].start;
            if(brief>=2)++struck;
            if(bottom<=54)++low;
            changes.push_back(std::move(chord));
        }
        if(changes.size()<3 || struck<3 || low*2<int(changes.size()))return false;
        const bool joined=regroup(attacks);
        const int n=int(frames.size());
        for(size_t j=0;j<changes.size();++j)
        {
            auto& chord=changes[j];
            const int next=j+1<changes.size()?changes[j+1].start:n*stepMs;
            int end=joined?next:std::min(next,chord.end);
            // Evidence for the chord ending earlier than the next attack
            // comes from a sustained loss in its bottom two octaves.
            const int begin=std::clamp((chord.start+20)/stepMs,0,n-1);
            const int stop=std::clamp((end+20)/stepMs,begin+1,n);
            int bass=127;
            for(auto& key:chord.keys)bass=std::min(bass,key.key);
            if(bass<58 && stop-begin>12)
            {
                auto energy=[&](int i){
                    const auto& r=frames[size_t(i)];
                    return (r.power[bass]+.7f*r.power[bass+12]+.32f*r.power[bass+19])/(r.energy+1.e-13f);
                };
                float support=0;
                for(int i=begin+2;i<begin+10;++i)support+=energy(i)/8;
                int quiet=0;
                for(int i=begin+10;i<stop;++i)
                {
                    quiet=energy(i)<.075f*support?quiet+1:0;
                    if(quiet==6){end=std::min(end,(i-5)*stepMs);break;}
                }
            }
            if(joined)
            {
                const int pulse=int(std::round(60000.f/tempo));
                for(int when=chord.start+pulse;when<next-pulse/3;when+=pulse)
                {
                    const int t=(when+20)/stepMs;
                    if(t<begin+7 || t+7>=n)continue;
                    // A change in the octave below the chord often
                    // comes through first on its third harmonic.
                    if(bass>=first+24 && bass<=60)
                    {
                        const int k=bass-24;
                        float before=0,after=0,third=0,octave=0;
                        for(int u=2;u<=7;++u)
                        {
                            const auto& r=frames[t+u];
                            const auto& p=frames[t-u];
                            before+=p.power[k+19]/(p.energy+1.e-14f);
                            after+=(r.power[k-1]+r.power[k]+r.power[k+1])/(r.energy+1.e-14f);
                            third+=r.power[k+19]/(r.energy+1.e-14f);
                            octave+=r.power[k+12]/(r.energy+1.e-14f);
                        }
                        if(after>.021f && third>.014f && third>7.f*before && octave>.6f)
                            chord.bassDrop=t;
                    }
                    if(end<when-90)continue;
                    float before=0,after=0;
                    for(int u=2;u<=7;++u)
                    {
                        before+=frames[t-u].energy;
                        after+=frames[t+u].energy;
                    }
                    // The previous chord may still be reverberating
                    // when the exposed line begins. Confirm the drop on
                    // the full signal and the new solo attack together.
                    if(after<.19f*before)
                    {
                        for(const auto& hit:attacks)
                            if(hit.key>=65 && std::abs(hit.start-when)<130)
                                end=std::min(end,when);
                    }
                }
            }
            // A high exposed reply often starts as soon as the chord
            // releases. Do not let the room tail hide its first attack.
            for(const auto& hit:attacks)
                if(hit.key>65 && hit.start>chord.start+380 && hit.start<next-300 &&
                   hit.start<end && end-hit.start<240 && hit.end-hit.start>460)
                    end=hit.start;
            if(next-end<285)end=next;
            chord.end=end;
            // A lower string can change octave underneath several held
            // upper voices without starting a new chord. Confirm its new
            // fundamental after the bass attack before splitting a gate.
            for(const auto& hit:attacks)
            {
                if(hit.start<chord.start+360 || hit.start>end-360 ||
                   bass-hit.key!=24 || hit.end-hit.start<360)continue;
                const int shift=(hit.start+20)/stepMs;
                int support=0;
                for(int j=std::max(0,shift-6);j<shift+8 && j<n;++j)
                {
                    const auto& row=frames[j];
                    const auto v=row.power[hit.key];
                    if(v>.0025f*row.energy && v>3.f*(row.power[hit.key-1]+row.power[hit.key+1]))
                        support+=j<shift?-1:1;
                }
                if(support>=4)chord.bassDrop=shift;
            }
        }
        return true;
    }

    // A high player can share a fundamental with a lower instrument's
    // overtone. Check whether its own upper partials persist after the
    // plucked attacks. A single bright octave alone is insufficient.
    static std::vector<int> sustained(const Chord& chord,const std::vector<Row>& frames,
                                      int begin,int end,Keys& level,Keys& onset)
    {
        const int after=std::min(begin+8,begin+(end-begin)/3);
        const int stop=std::max(after+1,end-std::min(5,(end-begin)/6));
        Keys presence{};
        for(int i=begin;i<stop;++i)
        {
            const auto& row=frames[size_t(i)];
            const auto scale=1.f/(row.energy+1.e-15f);
            for(int k=first;k<126;++k)
            {
                const float value=row.power[k]*scale;
                if(i<after)onset[k]+=value/(after-begin);
                else
                {
                    level[k]+=value/(stop-after);
                    presence[k]+=value>.004f?1.f:0.f;
                }
            }
        }
        std::vector<int> result;
        for(int k=60;k<=86;++k)
        {
            const float root=level[k],octave=level[k+12],third=level[k+19];
            if(root<.006f || octave<.0018f || third<.0011f || presence[k]<.42f*(stop-after))continue;
            const auto lower=std::max({level[k-12],level[k-19],level[k-24]});
            const auto attack=std::find_if(chord.keys.begin(),chord.keys.end(),[&](auto& p){return p.key==k;});
            const bool played=attack!=chord.keys.end();
            if(octave>4.f*root || octave<.026f*root || (k<67 && root<.04f))continue;
            if(!played && level[k-12]>.03f && third<.009f &&
               (level[k+28]<.0075f || (level[k-12]>5.f*root && octave<.08f*root)))continue;
            // Require independent odd harmonics when a lower, stronger
            // source can explain the even series.
            // When both low strings play the same pitch class, the
            // sixth and seventh partials can identify a separate high
            // player even where the fundamental and octave coincide.
            const bool independent=k>=70 && played && root>.015f && third>.002f &&
                level[k+31]>.007f && level[k+34]>.004f;
            if(!independent && lower>.03f && level[k+28]<.003f && third<.009f)continue;
            if(third<.043f*root && level[k+28]<.012f)continue;
            float score=std::pow(root*octave*third*level[k+24]*level[k+28]*level[k+31],1.f/6.f);
            if(played)score*=1.4f;
            if(!played && lower>.91f*root)score*=.52f;
            if(lower>.03f)score*=std::min(1.f,.36f+106.f*level[k+28]);
            if(score>.0029f || independent)result.push_back(k);
        }
        return result;
    }

    bool chamber=false;
    void ensemble(std::vector<Note>& notes,const Chord& chord,const std::vector<Row>& frames,
                  int begin,int end)
    {
        Keys level{},onset{};
        auto held=sustained(chord,frames,begin,end,level,onset);
        auto has=[&](int k){return std::find(held.begin(),held.end(),k)!=held.end();};
        auto heard=[&](int k){return std::any_of(chord.keys.begin(),chord.keys.end(),
                                                [&](const auto& p){return p.key==k;});};
        auto add=[&](int k){
            if(k>=first && k<=last && !has(k))held.push_back(k);
        };
        int lowest=127;
        for(const auto& p:chord.keys)lowest=std::min(lowest,p.key);
        if(lowest<=58)
        {
            add(lowest);
            // A soft bass may be missing from the fast onset analysis.
            // Look for a distinct peak one octave down, not just energy
            // spread across the bass register by the room.
            const int sub=lowest-12;
            if(sub>=first)
            {
                const float neighbours=level[sub-1]+level[sub+1];
                const bool supported=level[sub]>.000072f && level[sub]>.50f*neighbours &&
                    level[sub+12]>.12f && level[sub+19]>.00024f && level[sub+31]>.012f;
                if((level[sub]>.00047f && level[sub]>5.f*neighbours) || supported)add(sub);
            }
            // Listen above a detected bass as well. A cello in octaves
            // may have a weak attack and several strong odd harmonics.
            if(lowest<47 && !has(lowest+12) && level[lowest+12]>.115f &&
               level[lowest+24]>.028f && level[lowest+31]>.023f)add(lowest+12);
        }
        const int drop=chord.bassDrop;
        const bool descending=drop>begin+6 && drop<end-6 && has(lowest-12);
        std::erase_if(held,[&](int k){
            return k-lowest==36 && level[k+31]<.001f && level[k+34]<.001f &&
                   level[k+12]<.04f*level[k];
        });
        // A melody note can move onto the third partial of the bass.
        // Preserve it when a voice in the preceding chord supplies a
        // distinct register and the fifth and sixth partials persist.
        for(auto& note:notes)
        {
            if(note.end<begin-2 || note.begin>=begin || note.k<62 || note.k>82)continue;
            const int k=note.k;
            const bool masked=level[k-19]>.27f && level[k]>.018f && level[k+24]>.006f;
            if((level[k]>.065f || masked) && level[k+12]>.0027f && level[k+19]>.0014f &&
               level[k+28]>.00048f && (level[k+31]>.0006f || masked) && level[k-19]>.085f)add(k);
        }
        for(auto key:chord.keys)
        {
            const int k=key.key;
            const int length=key.end-key.start;
            const bool aboveBass=k-lowest==12 || k-lowest==19 || k-lowest==24;
            if(has(k))continue;
            if(((k>=48 && k<61) || k>=75) && onset[k]<.55f*std::max(onset[k-1],onset[k+1]) &&
               level[k]<.12f*std::max(level[k-1],level[k+1]))continue;
            if(k<60 && (k==lowest+12 || (!aboveBass && length>=720 && level[k]>.012f)))
            {
                add(k);
                continue;
            }
            if(k<48 || k>79 || (length>1450 && (k<60 || onset[k]<.014f)))continue;
            // With both bass and cello present the fourth partial
            // can be very loud. A separately plucked key should have
            // its own attack, before the low strings reach full level.
            const bool overTwo=has(k-24) && has(k-12);
            if(overTwo && onset[k]<.36f*level[k])continue;
            if(aboveBass && length<1400 && onset[k]<1.26f*level[k] &&
               !(k-lowest==24 && onset[k]>std::max(.05f,level[k])))continue;
            if(k>71 && onset[k]<1.55f*level[k])continue;
            if(level[k]>.025f && onset[k]<.64f*level[k] && length<1400)continue;
            key.start=chord.start;
            key.end=chord.end;
            shortNotes.push_back(key);
        }
        // Find a quiet key that was audible on previous strikes and
        // decays into the chord too fast for the main onset detector.
        Keys seen{};
        for(const auto& key:shortNotes)if(key.start<chord.start)++seen[key.key];
        for(int k=53;k<=73;++k)
        {
            if(has(k) || heard(k) || seen[k]<2.f || onset[k]<.03f || onset[k]<6.f*level[k])continue;
            if(onset[k]<5.f*(onset[k-1]+onset[k+1]))continue;
            auto key=chord.keys.front();
            key.key=k;
            key.start=chord.start;
            key.end=chord.end;
            key.velocity=76.f;
            shortNotes.push_back(key);
        }
        // Only replace the material inside this attack group. If a
        // previous partial becomes an exposed note afterwards, keep it.
        for(auto& note:notes)
        {
            if(tempo>0 && note.k>=65 && note.begin>end && note.begin<=end+3 && note.end>=end+12)
            {
                // Only bridge a short detector delay with genuine
                // energy from the entering pitch.
                const auto& row=frames[note.begin-1];
                if(row.power[note.k]>.035f*row.energy)note.begin=end;
            }
            if(note.end<=begin || note.begin>=end)continue;
            if(note.begin<begin-5)
            {
                if(note.end<=begin+12 || has(note.k))note.end=begin;
                continue;
            }
            if(note.k<60 && !has(note.k) && !heard(note.k) && note.end-note.begin>=12 &&
               note.k<lowest && level[note.k]>.0006f && !descending)
            {
                note.begin=begin;
                note.end=end;
                continue;
            }
            float before=0;
            for(int t=std::max(begin,end-11);t<end;++t)
                before=std::max(before,frames[t].power[note.k]);
            int remains=0;
            for(int t=end+3;t<std::min(end+20,note.end);++t)
            {
                const auto& row=frames[t];
                if(row.power[note.k]>std::max(.020f*row.energy,.14f*before))++remains;
            }
            if(remains>=5)note.begin=end;
            else note.end=note.begin;
        }
        std::erase_if(notes,[](const auto& p){return p.end<=p.begin;});
        if(descending)
        {
            notes.push_back({lowest-24,drop,end,1.f});
            notes.push_back({lowest-12,drop,end,1.f});
        }
        for(int k:held)
        {
            if(descending && (k==lowest || k==lowest-12))
            {
                notes.push_back({k,begin,drop,1.f});
                continue;
            }
            const auto hit=std::find_if(chord.keys.begin(),chord.keys.end(),[&](auto& p){return p.key==k;});
            auto previous=std::find_if(notes.begin(),notes.end(),[&](auto& p){
                return p.k==k && p.end>=begin-2 && p.begin<begin;
            });
            if(previous!=notes.end() && hit==chord.keys.end() && lowest>50 &&
               level[k]>.40f*onset[k] && previous->begin<begin-10)
                previous->end=end;
            else if(previous!=notes.end() && hit==chord.keys.end() &&
                    level[k-19]>.27f && level[k]>.018f && level[k+24]>.006f)
                previous->end=end;
            else notes.push_back({k,begin,end,1.f});
        }
    }

    void reconcile(std::vector<Note>& notes,const std::vector<Row>& frames)
    {
        const int n=int(frames.size());
        for(const auto& chord:changes)
        {
            // Notes start slightly ahead of the measured attack to allow
            // for the instrument envelope and block scheduling.
            const int begin=std::clamp((chord.start+28)/stepMs,0,n-1);
            const int end=std::clamp((chord.end+24)/stepMs,begin+1,n);
            if(end-begin<6)continue;
            if(chamber){ensemble(notes,chord,frames,begin,end);continue;}
            auto seen=[&](int key){
                return std::any_of(chord.keys.begin(),chord.keys.end(),
                                   [&](auto& p){return p.key==key;});
            };
            for(auto& note:notes)
            {
                if(note.end<=begin || note.begin>=end)continue;
                if(note.begin<begin-5)
                {
                    if(note.end<=begin+7 || seen(note.k))note.end=begin;
                    continue;
                }
                const bool overtone=std::any_of(chord.keys.begin(),chord.keys.end(),[&](auto& p){
                    const int d=note.k-p.key;
                    return d==12 || d==19 || d==24 || d==28 || d==31;
                });
                if(seen(note.k) || (overtone && note.begin<begin+(end-begin)/2))note.end=note.begin;
            }
            std::erase_if(notes,[](const auto& p){return p.end<=p.begin;});
            for(auto p:chord.keys)
            {
                const int sustain=p.end-p.start;
                bool stable=false;
                int count=0,total=0;
                for(int t=begin+8;t<end;++t)
                {
                    auto& row=frames[size_t(t)];
                    count+=row.power[p.key]>.010f*row.energy;
                    ++total;
                }
                stable=total>0 && count>.46f*total;
                const bool pluck=p.key>=49 && p.key<=76 && sustain<740 &&
                                 (!stable || (p.key<70 && !seen(p.key-12)));
                // A short, pitched key press may be held after the
                // strings on the instrument have decayed. Preserve the
                // key gate separately from the sounding length.
                if(pluck)
                {
                    p.start=chord.start;
                    p.end=chord.end;
                    shortNotes.push_back(p);
                }
                else
                {
                    const int until=stable || sustain>650 || p.key<49 || p.key>=72 ?
                        end:std::min(end,begin+std::max(4,sustain/stepMs));
                    notes.push_back({p.key,begin,until,stable?1.f:.78f});
                }
            }
        }
        std::sort(notes.begin(),notes.end(),[](auto& a,auto& b){
            return a.begin!=b.begin?a.begin<b.begin:a.k<b.k;
        });
    }

    Line play(const Signal& pcm,const Concert& concert,const std::vector<Row>& frames) const
    {
        Line line;
        if(shortNotes.empty())return line;
        const auto& tones=references();
        const auto found=std::find_if(tones.begin(),tones.end(),[](const auto& p){return p.name=="Harpsichord";});
        if(found==tones.end())return line;
        line.program=found->program;
        line.family=programFamily(line.program);
        line.fingerprint=*found;
        line.stem="other";
        line.variant="Continuo";
        line.isolatedContour=true;
        line.confidence=.77f;
        line.parameters=voiceParameters(*found,74.f);
        line.parameters["Amp Attack"]=.024f;
        line.parameters["Amp Decay"]=1.14f;
        line.parameters["Amp Release"]=.56f;
        line.parameters["Amp Sustain"]=45.f;
        if(chamber)
        {
            // A harpsichord plucks once at each key press. The light,
            // bright contact should emerge through the slower bow rise.
            line.parameters["Match Blend"]=95.f;
            line.parameters["Match Damping"]=26.f;
            line.parameters["Match Air"]=6.f;
            line.parameters["Match Strike"]=51.f;
            line.parameters["Match Beating"]=9.f;
            line.parameters["Match Partial 16"]=12.f;
            line.parameters["Match Partial 20"]=9.f;
        }
        line.parameters["Pitch Offset"]=50.f+concert.tuning*(100.f/24.f);
        for(auto id:{"Reverb Mix","Delay Send","FX Mix"})line.parameters[id]=0.f;
        line.referencePower.resize(pcm.fullBand.size());
        for(auto key:shortNotes)
        {
            key.velocity=std::clamp(key.velocity,chamber?82.f:57.f,110.f);
            line.notes.push_back(key);
            for(int t=key.start/20;t<int(line.referencePower.size()) && t*20<key.end;++t)
            {
                const auto& r=frames[size_t(t/2)];
                const auto age=std::max(0,t*20-key.start)*.001f;
                const float estimate=r.power[key.key]+.22f*r.power[key.key+12]+.16f*r.power[key.key+19];
                const float level=chamber ? std::clamp(estimate,.019f*r.energy,.065f*r.energy) : std::min(estimate,.045f*r.energy);
                const float accent=chamber ? 1.28f+1.2f*std::exp(-13.f*age) : 1.f;
                line.referencePower[size_t(t)]+=level*accent*std::exp(-4.4f*age);
            }
        }
        return line;
    }
};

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
    bool principal=false,second=false;
};

// Keep a line that emerges between chords on a single playable instrument.
// Permit the two violins to cross when the melody is moving stepwise.
inline std::vector<Seat> chamberPlayers(const std::vector<Note>& notes,const std::vector<Row>& frames)
{
    std::vector<Seat> players(7);
    players[0].low=28;
    players[1].low=players[2].low=38;
    players[3].low=players[4].low=52;
    players[5].low=players[6].low=55;
    players[5].second=true;
    players[6].principal=true;
    for(size_t i=0;i<notes.size();)
    {
        const int begin=notes[i].begin;
        std::vector<Note> group;
        for(;i<notes.size() && notes[i].begin<=begin+1;++i)
        {
            const auto& note=notes[i];
            if(note.end-note.begin>=6 && note.k<=89)group.push_back(note);
        }
        if(group.empty())continue;
        std::sort(group.begin(),group.end(),[](auto& a,auto& b){return a.k>b.k;});
        auto& leader=players[6].notes;
        if(!leader.empty() && group.size()>=2 && group[1].k>=64 && leader.back().end<=begin+9)
        {
            const auto last=leader.back().k;
            const auto near=std::abs(group[1].k-last);
            const auto far=std::abs(group[0].k-last);
            const auto& other=players[5].notes;
            const bool crossed=!other.empty() && other.back().end>=begin-3 && other.back().end<=begin+5 &&
                               other.back().k>last;
            const bool exposed=other.empty() || other.back().end<begin-6;
            if((near<=3 && far>=near+3 && group[0].k-group[1].k<=7) ||
               (exposed && near<=1 && near<far && group[0].k-group[1].k<=5) ||
               (near<=6 && group[0].k-group[1].k<=9 && crossed &&
                near+std::abs(other.back().k-group[0].k)<=far+std::abs(other.back().k-group[1].k)))
                std::swap(group[0],group[1]);
        }
        for(auto note:group)
        {
            const bool foundation=note.k<=48 && note.k==group.back().k &&
                std::any_of(group.begin(),group.end(),[&](const auto& above){return above.k==note.k+12;});
            int place=note.k<44 || foundation?0:note.k<60?1:6;
            if(place==0 && group.back().k<note.k)place=1;
            if(place==1 && !players[1].notes.empty() && players[1].notes.back().end>begin+5)place=2;
            if(place==6)
            {
                while(place>=3 && !players[place].notes.empty() &&
                      (players[place].notes.back().end>begin+9 || players[place].notes.back().begin>=begin-1))--place;
                // The two violins sometimes resolve in unison. Avoid
                // moving a low viola up onto the vacant violin chair.
                if(place==5 && note.k<68 && group.front().k-note.k>=8 &&
                   (players[4].notes.empty() || players[4].notes.back().end<=begin+3))place=4;
                if(place<3)continue;
            }
            auto& voice=players[place].notes;
            if(!voice.empty() && voice.back().end>note.begin)
            {
                if(voice.back().begin>=note.begin)continue;
                voice.back().end=note.begin;
            }
            // A held line does not reattack with the neighbouring part.
            if(!voice.empty() && voice.back().k==note.k && voice.back().end+1>=note.begin &&
               (place<=2 || place==5) && note.begin>=4 && note.begin+3<int(frames.size()))
            {
                float low=1.e10f,high=0;
                for(int t=note.begin-4;t<note.begin+4;++t)
                {
                    low=std::min(low,frames[t].power[note.k]);
                    high=std::max(high,frames[t].power[note.k]);
                }
                const bool longStroke=note.begin-voice.back().begin>=61 && note.end-note.begin>=50;
                if(!longStroke && low>.40f*high){voice.back().end=note.end;continue;}
            }
            voice.push_back(note);
        }
    }
    std::erase_if(players,[](const auto& p){return p.notes.empty();});
    for(auto& player:players)player.bows.resize(2*frames.size());
    return players;
}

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
inline void colour(const Ears& ear,const Concert& concert,std::vector<Seat>& seats,int t,bool tails)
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
        const bool released=seat.cursor==seat.notes.size() || at<seat.notes[seat.cursor].begin;
        if(released && (!tails || !seat.cursor || at-seat.notes[seat.cursor-1].end>=5))continue;
        const auto& note=seat.notes[seat.cursor-size_t(released)];
        const float remaining=released?.66f*std::exp(-.26f*(t-2*note.end)):1.f;
        for(size_t j=0;j<offsets.size();++j)
        {
            const float pitch=note.k+concert.tuning+offsets[j];
            if(pitch>124.f)break;
            const float prior=remaining*std::sqrt(std::min(1.f,note.strength))/(1.f+.54f*j);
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

inline Line perform(const Seat& seat,const Concert& concert,const Signal& pcm,bool chamber)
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
    const bool solo=seat.principal || seat.second;
    const bool low=seat.low<36;
    const bool cello=seat.low<48;
    const bool viola=!cello && (seat.low<55 || key<64);
    const std::string preset=solo?"Recorded Solo Bow":low?"Recorded Bowed Bass":cello?"Recorded Cello Section":
                              viola?"Recorded Viola Section":"Recorded Violin Section";
    part.family=solo?violin:low?uprightBass:strings;
    for(int i=0;i<programCount();++i)
        if(programFamily(i)==part.family && preset==programName(i)){part.program=i;break;}
    if(programFamily(part.program)!=part.family)return part;
    part.variant=seat.principal?"First violin":seat.second?"Second violin":
                 low?"Adagio basses":cello?"Adagio cellos":viola?"Adagio violas":
                 key<70?"Adagio second violins":"Adagio first violins";
    part.parameters=programControls(part.program);
    auto& controls=part.parameters;
    for(auto [name,v]:std::map<std::string,float>{
        {"Adagio Blend",100.f},{"Bow Rise",5.f},{"Connected Bows",89.f},
        {"Concert Mics",100.f},{"Bow Release",82.f},
        {"Bow Swell",15.f},{"Desk Spread",45.f},{"Section Width",64.f},
        {"String Vibrato",8.f},{"String Warmth",33.f},{"Bow Spectrum",100.f},{"Bow Air",7.f},
        {"Match Blend",94.f},{"Match Decay",0.f},{"Match Damping",0.f},{"Match Air",0.f},
        {"Match Strike",0.f},{"Match Touch",0.f},{"Match Beating",0.f},
        {"Amp Attack",.046f},{"Amp Release",low?.69f:2.95f},{"Amp Sustain",100.f},
        {"LFO1 -> Pitch",0.f},{"FX Mix",0.f},{"Reverb Mix",0.f},{"Delay Send",0.f},
        {"Cutoff",78.f},{"Filter Env Amount",0.f}})
        controls[name]=v;
    if(low)
    {
        for(auto id:{"Adagio Blend","Bow Rise","Connected Bows","Bow Swell","Desk Spread",
                     "Section Width","String Vibrato","String Warmth","Bow Spectrum","Bow Air","Concert Mics","Bow Release","LFO1 -> Pitch"})
            controls.erase(id);
    }
    if(solo)
    {
        for(auto id:{"Adagio Blend","Section Width","Desk Spread","Concert Mics"})controls.erase(id);
        controls["Solo Bow Blend"]=100.f;
        controls["Solo Width"]=40.f;
        controls["Pitch Follow"]=100.f;
        controls["String Vibrato"]=0.f;
        controls["Bow Pressure"]=57.f;
        controls["Bow Rise"]=2.7f;
        controls["Connected Bows"]=63.f;
        controls["Bow Swell"]=8.f;
        controls["Bow Release"]=82.f;
        controls["String Warmth"]=24.f;
        controls["Bow Air"]=9.f;
        controls["Amp Release"]=1.7f;
        controls["Cutoff"]=86.f;
    }
    part.referencePower.resize(pcm.fullBand.size());
    if(chamber && (solo || low))part.bowTarget.resize(part.referencePower.size());
    const int length=int(pcm.mid.size()/16);
    std::array<Line::Curve,std::size(harmonics)> partial;
    Line::Curve stage,spread,vibrato,character;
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
            if(!part.bowTarget.empty())
            {
                auto& target=part.bowTarget[size_t(t)];
                target.key=n.key;
                std::copy_n(bow.body.begin(),target.power.size(),target.power.begin());
                if(solo)
                {
                    const auto f=pitch::measure(pcm,t*hop,n.key);
                    if(std::abs(f.offset-concert.tuning)<.32f)
                    {
                        target.pitch=f.offset;
                        target.trust=f.reliability;
                    }
                }
            }
            Envelope filtered;
            // A section changes colour over the stroke. Suppress short
            // dips caused by players cancelling one another in a single
            // FFT frame. Never smear the attack into a different note.
            const int radius=solo?1:3;
            for(int i=std::max(begin,t-radius);i<=std::min(end-1,t+radius);++i)
                filtered.add(seat.bows[size_t(i)],float(radius+1-std::abs(i-t)));
            const float maximum=*std::max_element(filtered.body.begin(),filtered.body.end());
            if(maximum<1.e-15f)continue;
            const int at=t*(stepMs/2);
            const float delta=filtered.offset/(filtered.confidence+1.e-14f);
            // Smooth the tracking error across a bow without flattening
            // the section's measured tuning or the recorded vibrato.
            const float pitch=concert.tuning+.30f*delta;
            Envelope localBow;
            for(int i=std::max(begin,t-8);i<=std::min(end-1,t+8);++i)
                localBow.add(seat.bows[size_t(i)],float(9-std::abs(i-t)));
            const float weight=1.f/(localBow.confidence+1.e-14f);
            const float shift=localBow.offset*weight;
            const float dispersion=std::sqrt(std::max(0.f,localBow.variance*weight-shift*shift));
            const float singing=std::clamp((note.k-55.f)/25.f,0.f,1.f);
            const float opening=std::clamp((dispersion-.045f)*5.f,0.f,1.f)*(.6f+.4f*singing);
            spread.emplace_back(at,28.f+27.f*opening+10.f*singing);
            vibrato.emplace_back(at,3.f+6.f*opening+2.f*singing);
            const float sky=std::clamp((note.k-69.f)/11.f,0.f,1.f);
            character.emplace_back(at,solo ? 98.f : low ? 26.f : 90.f+6.f*singing);
            const auto measuredPitch=solo?concert.tuning+1.43f*delta:pitch+.70f*shift;
            // The solo sample prefetches a short spectral window. Place
            // its bend ahead of that window so the motion reaches the
            // output together with the level and timbre changes.
            const auto bendTime=solo ? std::max(n.start,at-27) : std::max(0,at-3);
            if(!part.bends.empty() && part.bends.back().first==bendTime)part.bends.pop_back();
            part.bends.emplace_back(bendTime,50.f+measuredPitch*(100.f/24.f));
            const float width=std::sqrt((filtered.side+.10f*local)/(filtered.mid+.10f*local));
            stage.emplace_back(at,std::clamp((83.f+7.f*sky)*width,0.f,100.f));
            for(size_t h=0;h<partial.size();++h)
                partial[h].emplace_back(solo ? std::max(n.start,at-18) : at,
                                        100.f*std::sqrt(filtered.body[h]/maximum));
        }
    }
    if(part.notes.empty())return part;
    if(chamber)
    {
        // Keep measured sound after key-up, without extending MIDI
        // lengths or filling an actual rest with a synthetic room.
        for(const auto& note:seat.notes)
        {
            const auto end=2*note.end;
            if(end<2 || end>=int(part.referencePower.size()))continue;
            float envelope=part.referencePower[size_t(end-1)];
            for(int t=end;t<std::min(end+(low?3:10),int(part.referencePower.size()));++t)
            {
                if(part.referencePower[size_t(t)]>0)break;
                const auto& bow=seat.bows[size_t(t)];
                envelope=std::min(bow.mid+bow.side,envelope*.83f);
                part.referencePower[size_t(t)]=envelope;
            }
        }
    }
    partials::thin(part.bends,solo?.04f:.085f);
    controls["Pitch Offset"]=part.bends.empty()?50.f:part.bends.front().second;
    auto automate=[&](const std::string& name,Line::Curve& lane,float tolerance){
        if(lane.empty())return;
        partials::thin(lane,tolerance);
        const float value=lane.front().second;
        controls[name]=value;
        if(std::any_of(lane.begin(),lane.end(),[&](const auto& p){return std::abs(p.second-value)>tolerance;}))
            part.motion[name]=std::move(lane);
    };
    if(solo)
        automate("Solo Width",stage,6.f);
    else if(!low)
    {
        automate("Section Width",stage,6.f);
        automate("Desk Spread",spread,6.f);
        automate("String Vibrato",vibrato,5.f);
    }
    automate("Match Blend",character,2.f);
    for(size_t j=0;j<partial.size();++j)
        automate("Match Partial "+std::to_string(harmonics[j]),partial[j],j<=4 ? 3.4f : 4.6f);
    part.fingerprint=measured(part.program,int(key));
    part.fingerprint.name=part.variant;
    if(solo)part.fingerprint.soloVoice=controls.at("Recorded Voice")*.01f;
    else if(!low)part.fingerprint.adagioVoice=controls.at("Recorded Voice")*.01f;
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
    Continuo keys;
    if(!targeted && keys.collect(initial,frames))
    {
        keys.chamber=concert.spread<.10f;
        keys.reconcile(notes,frames);
    }
    auto seats=keys.chamber?chamberPlayers(notes,frames):divide(notes,frames);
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
        colour(ear,concert,seats,t,keys.chamber);
    }
    song.style="Bowed strings";
    song.genre="Orchestral / legato strings";
    song.tempo=initial.beatSupport>0 && !options.tempoLocked ? initial.tempo : options.bpm;
    song.beatSupport=initial.beatSupport;
    if(keys.chamber && keys.tempo>0.f && !options.tempoLocked &&
       std::abs(song.tempo-keys.tempo)>.12f*keys.tempo)
    {
        song.tempo=keys.tempo;
        song.beatSupport=std::max(song.beatSupport,.73);
    }
    song.beatsPerBar=keys.chamber && keys.triple?3:initial.beatsPerBar;
    song.genreSupport=concert.persistence;
    song.layered=true;
    song.adagio=true;
    for(const auto& seat:seats)
    {
        auto part=perform(seat,concert,pcm,keys.chamber);
        if(keys.chamber && part.family==uprightBass)
        {
            // No coherent second oscillator under a single recorded
            // bass. Correct partials on the played instrument instead.
            part.parameters["Match Blend"]=0.f;
            part.motion.erase("Match Blend");
        }
        if(!part.notes.empty())song.lines.push_back(std::move(part));
    }
    if(song.lines.size()<2)return false;
    if(!keys.shortNotes.empty())
    {
        auto part=keys.play(pcm,concert,frames);
        if(!part.notes.empty())song.lines.push_back(std::move(part));
    }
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
