#include "InstrumentMatch.h"
#include "InstrumentResponses.h"
#include "PlayerEvidence.h"
#include "TonalFingerprints.h"
#include "OrganRegistration.h"
#include "SourceTouch.h"
#include "VoiceTracing.h"
#include "FocusTracing.h"
#include "PitchContours.h"
#include "RepeatedAttack.h"
#include "RecurrentDrums.h"
#include "ChordRecovery.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <numbers>
#include <numeric>
#include <limits>

namespace aims::rebuild::performance
{
static_assert(std::size(bank::instruments) == pitchedFamilies + 3);
static_assert(std::size(bank::presets) >= pitchedPrograms + kitPrograms);
int programCount() { return int(std::size(bank::presets)); }
const char* instrumentName(int family) { return bank::instruments[family]; }
const char* programName(int program) { return bank::presets[program].name; }
int programIndex(int program) { return bank::presets[program].index; }
int programFamily(int program) { return bank::presets[program].family; }
std::map<std::string,float> programControls(int program)
{
    std::map<std::string,float> parameters;
    const auto& p=bank::presets[program];
    if(p.family==pads)parameters["Drum Kit"]=10.f*float(p.index);
    // Both the track creator and calibration keyboard open Clean Guitar
    // on Studio electric. A bare VST instance starts on Original for old
    // songs. Set the same starting voice for preview and saved playback.
    if(p.family==guitar)parameters["Tone profile"]=20.f;
    if(p.control[0])parameters[p.control]=p.value;
    return parameters;
}

SourceBalance attribution(const Played& e,const SourceMap& sources)
{
    SourceBalance combined{},peak{},attack{},shares{};
    if(e.key<12 || e.key>119 || sources.frames.empty())return combined;
    const auto k=size_t(e.key-12);
    const auto start=std::max(0,(e.start+10)/20);
    const int stop=std::min(int(sources.frames.size()),std::max(start+1,(e.end+10)/20));
    float total=0;
    for(int t=std::max(0,start-1);t<stop;t+=t<start+6?1:std::max(1,(stop-start)/26))
    {
        const auto& frame=sources.frames[size_t(t)];
        const float weight=t<start?.38f:t<start+8?1.f:.61f;
        for(auto& note:frame.notes[k])
        {
            const auto p=note.activity/255.f;
            const auto index=size_t(note.group);
            peak[index]=std::max(peak[index],p);
            if(t<=start+3)attack[index]=std::max(attack[index],note.onset/255.f);
            combined[index]+=weight*p;
        }
        for(size_t i=0;i<shares.size();++i)
            shares[i]+=weight*frame.shares[k][i]/255.f;
        total+=weight;
    }
    if(total>0)
        for(size_t i=0;i<combined.size();++i)
            combined[i]=(.38f*combined[i]+.2f*shares[i])/total+.2f*peak[i]+.22f*attack[i];
    return combined;
}

PadSpectrum padSpectrum(int program,int midiKey)
{
    PadSpectrum result{};
    const auto& p=bank::presets[program];
    if(p.family!=pads || midiKey<36 || midiKey>=36+p.count)return result;
    const auto& source=bank::hits[p.first+midiKey-36];
    for(size_t t=0;t<result.size();++t)
        for(size_t k=0;k<result[t].size();++k)
        {
            const auto x=source.response[t][k]/255.f;
            result[t][k]=x*x*float(source.onset)/65535.f;
        }
    return result;
}

int drumKey(int program, int kind)
{
    // The modelled, recorded and library kits share the first few pads
    // but place toms, side stick, shaker, cowbell and congas differently.
    constexpr int modelled[]{36,41,38,40,42,43,49,51,53,45,44,48,41,46,47,55,38};
    constexpr int recorded[]{36,41,38,40,42,43,49,50,50,45,44,48,56,47,57,55,38};
    constexpr int concert[]{36,41,38,58,42,43,49,50,51,45,44,48,56,47,57,55,40};
    constexpr int library[]{36,39,38,40,42,43,47,47,47,45,44,47,47,47,47,47,38};
    kind=std::clamp(kind,0,kitPieces-1);
    if(programFamily(program)!=pads)return kind==16?38:36+std::min(14,kind);
    if(program==202)return recorded[kind];
    if(program==275)return concert[kind];
    return (programIndex(program)==0 || programIndex(program)==10 || programIndex(program)==3) ?
        library[kind] : modelled[kind];
}

namespace
{
using Notes = std::vector<Played>;
constexpr float tiny = 1.e-7f;
float cap(float x, float a = 0.f, float b = 1.f) { return std::clamp(x, a, b); }
float square(float x) { return x * x; }
float decibels(float x) { return 20.f * std::log10(std::max(tiny,x)); }
template <typename List> int bestIndex(const List& a)
{
    return int(std::max_element(a.begin(), a.end()) - a.begin());
}
template <typename List, typename Field>
float quantile(const List& a, Field field, double ratio = .5)
{
    std::vector<float> v;
    for (const auto& x : a)
        v.push_back(float(field(x)));
    if (v.empty())
        return 0;
    const auto it = v.begin() + int(ratio * double(v.size() - 1));
    std::nth_element(v.begin(), it, v.end());
    return *it;
}
const bank::Tone& tone(int program, int key)
{
    auto p = bank::presets[program];
    const auto* first = bank::tones + p.first;
    const auto* x = std::lower_bound(first, first + p.count, key,
        [](const bank::Tone& sample, int k) { return sample.key < k; });
    if (x == first + p.count || (x != first && x->key - key > key - (x - 1)->key))
        --x;
    return *x;
}
const bank::Hit& hit(int program, int kind)
{
    auto p = bank::presets[program];
    return bank::hits[p.first + std::clamp(drumKey(program,kind)-36,0,p.count-1)];
}

// Keep timing in physical milliseconds. The tempo map only changes the
// coordinate system used by the final MIDI events.
class Attacks
{
    struct Power { float bass = 0, body = 0, high = 0; };
    std::vector<Power> curve;
public:
    const Signal& signal;
    explicit Attacks(const Signal& pcm) : curve((pcm.mid.size()+15)/16), signal(pcm)
    {
        float low = 0, previous = 0, lastSide = 0;
        for (size_t j=0; j<pcm.mid.size(); ++j)
        {
            auto& x = curve[j/16];
            const auto m = pcm.mid[j], s = pcm.side.empty() ? 0.f : pcm.side[j];
            low += .061f * (m - low);
            x.bass += low * low;
            x.body += m * m + .55f * s * s;
            x.high += square(m-previous) + .55f * square(s-lastSide);
            previous = m;
            lastSide = s;
        }
    }
    float amplitude(int pos, int duration, int kind) const
    {
        float e = 0;
        for (int i=std::max(0,pos); i<std::min(int(curve.size()),pos+duration); ++i)
        {
            const auto& x = curve[size_t(i)];
            e += kind < 0 ? x.body : kind == 0 ? x.bass : kind == 2 || kind == 3 ? x.body + x.high : x.high;
        }
        return std::sqrt(e / float(16 * duration));
    }
    int snap(int at, int kind = -1) const
    {
        int chosen = at;
        float best = 0;
        const int span = kind < 0 ? 32 : 22;
        const auto peak = amplitude(at-span,span*2,kind);
        for (int j=std::max(0,at-span); j<=std::min(int(curve.size())-1,at+span); ++j)
        {
            const float after = amplitude(j,6,kind), before = amplitude(j-8,8,kind);
            const float contrast = (after - before) / (tiny + after + before + peak * .20f);
            if (contrast < (kind < 0 ? .32f : .14f))
                continue;
            const float score = contrast * std::sqrt(after / (peak + tiny))
                              - .32f * std::abs(float(j-at)) / float(span);
            if (score > best)
            {
                best = score;
                chosen = j;
            }
        }
        return std::clamp(chosen,0,int(curve.size())-1);
    }
};

void describeNote(Notes& notes, int key, const std::vector<Observation>& row, size_t start, size_t stop,
                  const Attacks& attacks, const Analysis& analysis, int length)
{
    if (stop <= start)
        return;
    size_t first = start, peak = start, last = stop-1;
    for (size_t j=start; j<stop; ++j)
    {
        if (row[j].frame <= row[start].frame+3 && row[j].onset>row[first].onset)
            first=j;
        if (row[j].activity>row[peak].activity)
            peak=j;
    }
    const float attack = row[first].onset, height = row[peak].activity;
    if (height < .42f && attack < .66f)
        return;
    if (attack < .30f)
        while (first<peak && row[first].activity<.5f)
            ++first;
    while (last>first && row[last].activity<.40f)
        --last;
    const int duration = (row[last].frame - row[first].frame + 1)*20;
    if ((duration < 45 && attack < .55f) || (duration < 81 && height < .62f && attack < .46f))
        return;
    Played e;
    e.key = key;
    e.start = attacks.snap(20 * row[first].frame);
    e.end = std::min(length, (row[last].frame+1)*20);
    if (e.end-e.start < 18)
        return;
    e.onset = attack;
    float mass=0, power=0, early=0, hold=0, body=0, presence=0;
    float front=0,back=0,bright=0,faded=0,blow=0,breath=0,tuningMoment=0;
    int reached=0,tailAge=0;
    for (size_t j=start; j<=last; ++j)
    {
        const auto& x = row[j];
        const auto age = x.frame-row[first].frame;
        const float a = std::sqrt(std::inner_product(x.partials.begin(), x.partials.end(), x.partials.begin(), 0.f));
        const float fundamental = x.partials.front();
        const float measured = .42f*a + .58f*fundamental;
        const auto& scene = analysis.spectrum[size_t(x.frame)];
        float weight = square(x.activity) + .18f*x.onset;
        weight *= age > 16 ? .46f : 1.f;
        mass += weight;
        power += measured * measured * weight;
        body += (scene.rms+.45f*scene.side)*weight;
        presence += weight * x.activity;
        e.strength += x.strength * weight;
        e.pan += x.pan * weight;
        e.width += x.width * weight;
        e.tuning += x.tuning * weight;
        for (size_t i=0; i<e.partials.size(); ++i)
            e.partials[i] += weight*x.partials[i];
        for(size_t i=0;i<e.additional.size();++i)
            e.additional[i]+=weight*x.additional[i];
        tuningMoment+=x.tuning*x.tuning*weight;
        if(age>=0 && age<5)
        {
            front=std::max(front,measured);
            bright=std::max(bright,x.high);
            blow=std::max(blow,x.noise);
        }
        if(age>=6 && age<=20)
        {
            if(age>tailAge+3) back=faded=breath=0;
            back=.42f*back+.58f*measured;
            faded=.42f*faded+.58f*x.high;
            breath=.42f*breath+.58f*x.noise;
            tailAge=age;
        }
        for (size_t i=0; i<x.family.size(); ++i)
            e.family[i] += weight*x.family[i];
        for (const auto& v:x.programs)
            e.votes[size_t(v.program)] += weight*v.weight;
        if (age>=0 && measured>early*1.25f)
            reached = age;
        early = std::max(early,measured);
        if (20*age >= duration*.62f)
            hold = std::max(hold,measured);
    }
    if (mass<.06f)
        return;
    e.strength/=mass;
    e.pan/=mass;
    e.width/=mass;
    e.tuning/=mass;
    e.beating=cap(std::sqrt(std::max(0.f,tuningMoment/mass-square(e.tuning)))*4.f);
    e.level=std::sqrt(power/mass);
    e.clarity=cap(e.level*mass/(body+tiny));
    e.attack=float(reached*20);
    e.sustain=cap(hold/(early+tiny));
    for (auto& x:e.family) x/=mass;
    for (auto& x:e.votes) x/=mass;
    const auto norm=std::sqrt(std::inner_product(e.partials.begin(),e.partials.end(),e.partials.begin(),tiny));
    for (auto& x:e.partials) x/=norm;
    for (auto& x:e.additional) x/=norm;
    if(tailAge>6 && front>tiny)
    {
        const float time=float(tailAge-2)*.02f;
        const float decayRate=std::log((front+tiny)/(back+tiny))/time;
        e.decay=std::sqrt(cap(decayRate/18.f));
        e.damping=std::sqrt(cap((std::log((bright+tiny)/(faded+tiny))/time-decayRate)/12.f));
        e.air=cap(.48f*breath/(back+tiny));
    }
    e.strike=cap(.26f*(blow-breath)/(front+tiny));
    e.confidence=.49f*height+.28f*presence/mass+.23f*attack;
    if (e.level<1.e-6f || (e.confidence<.46f && attack<.46f))
        return;
    e.timbre=classify(analysis,e.key,e.start,e.end,e.colours,e.factory);
    e.ensemble=inContext(analysis,e.key,e.start,e.end);
    notes.push_back(std::move(e));
}

Notes trackPitches(const Analysis& a,const Attacks& attacks,int length,const Analysis* profiles=nullptr)
{
    Notes result;
    for (size_t k=0; k<a.series.size(); ++k)
    {
        const auto& row=a.series[k];
        for (size_t i=0; i<row.size();)
        {
            if (row[i].activity<.36f && row[i].onset<.32f)
            {
                ++i;
                continue;
            }
            size_t j=i+1, last=i;
            float release=0;
            for (;j<row.size();++j)
            {
                const auto& x=row[j];
                if (x.frame-row[last].frame>3)
                    break;
                const bool onset=x.onset>row[j-1].onset && (j+1==row.size() || x.onset>=row[j+1].onset);
                if(onset && x.frame-row[i].frame>=7 && x.onset>.235f && x.onset<=.71f &&
                   x.activity>.45f && j+2<row.size() && row[j+2].activity>.55f)
                {
                    // The next mallet or hammer can strike while the
                    // previous note is still ringing. Confirm a new attack
                    // in the original signal at millisecond resolution.
                    const int pos=attacks.snap(x.frame*20);
                    const auto gain=attacks.amplitude(pos,14,-1)/(attacks.amplitude(pos-19,16,-1)+.00006f);
                    const auto bright=attacks.amplitude(pos,20,4)/(attacks.amplitude(pos-22,20,4)+.000025f);
                    if((gain>2.25f && bright>1.85f) || (gain>1.31f && bright>2.85f))
                        break;
                }
                if (x.frame-row[i].frame>=4 && onset && x.onset>.43f
                    && (x.onset>.71f || release>.22f || row[j-1].activity<.46f))
                    break;
                if (x.activity>=.32f) last=j;
                release=std::max(x.release,.66f*release);
            }
            describeNote(result,int(k)+firstKey,row,i,j,attacks,profiles?*profiles:a,length);
            i=j;
        }
    }
    std::stable_sort(result.begin(),result.end(),[](auto& a,auto& b){return a.start<b.start;});
    return result;
}

float drumSimilarity(const Analysis& analysis, int frame, const bank::Hit& ref, int kind)
{
    // Half-octave, time-dependent residual above the pre-hit spectrum.
    // Ignore low frequencies when matching a hat over a simultaneous kick.
    const int lo = kind==0 ? 0 : (kind==4 || kind==5 || kind==9 || kind==10) ? 10 : 4;
    const int hi = kind==0 ? 9 : bands;
    const auto& before = analysis.spectrum[size_t(std::max(0,frame-3))];
    float xy=0,xx=tiny,yy=tiny;
    constexpr int times[]{0,1,2,4,6};
    for (size_t j=0; j<std::size(times); ++j)
    {
        const auto& now=analysis.spectrum[std::min(analysis.spectrum.size()-1,size_t(frame+times[j]))];
        for(int k=lo;k<hi;++k)
        {
            const auto x=std::max(0.f,now.energy[size_t(k)]-(frame>2 ? .74f*before.energy[size_t(k)] : 0.f));
            const auto y=square(ref.response[j][k]/255.f);
            xy+=x*y;xx+=x*x;yy+=y*y;
        }
    }
    return xy/std::sqrt(xx*yy);
}
#include "RhythmMatch.h"
#include "DrumImage.h"

Line percussion(const Analysis& a, const Attacks& attacks, int length, const Selection& options)
{
    Line part;
    part.drums=true;
    if (!options.drums || options.solo || (options.instrument>=0 && options.instrument<machine))
        return part;
    const int n=int(a.drums.size());
    std::array<int,drumVoices> last{};
    last.fill(-1000);
    for (int t=0;t<n;++t)
    {
        const auto& frame=a.drums[size_t(t)];
        const auto& pre=a.drums[size_t(std::max(0,t-1))];
        const auto& after=a.drums[size_t(std::min(n-1,t+1))];
        for (size_t k=0;k<frame.hit.size();++k)
        {
            const auto y=frame.hit[k];
            const float support = (k==0 || k==2 || k==4) ? .43f : .51f;
            if (y<support || (t>0 && pre.hit[k]>=y) || (t+1<n && after.hit[k]>y))
                continue;
            // An open and a closed hi-hat cannot be struck on the same
            // cymbal at once. Do not erase a simultaneous snare or kick.
            const int other = k==4 ? 5 : k==5 ? 4 : k==2 ? 3 : k==3 ? 2 : -1;
            if (other>=0 && y<std::max({frame.hit[size_t(other)],pre.hit[size_t(other)],after.hit[size_t(other)]}))
                continue;
            const float d=(after.hit[k]-pre.hit[k])/std::max(.01f,2*(2*y-pre.hit[k]-after.hit[k]));
            int start=attacks.snap(t*20+(t==0||t+1==n ? 0 : int(std::round(cap(d,-.5f,.5f)*20))),int(k));
            if (start-last[k] < (k==4?46:66) || (other>=0 && start-last[size_t(other)]<39))
                continue;
            last[k]=start;
            Played e;
            e.start=start; e.end=std::min(length,start+100);e.key=int(k);
            e.confidence=y;
            e.level=attacks.amplitude(start,k==0?70:33,int(k));
            e.strength=y;
            if (e.level>1.e-6f && e.end>e.start)
                part.notes.push_back(e);
        }
    }
    const StrikeEvidence detail(a,attacks);
    detail.merge(part.notes,attacks,length,options.drumsOnly);
    if(options.stem=="drums")removeDrumBleed(part,a);
    if(detail.candidate==275 && detail.confidence>.65f && detail.confident>=6 &&
       part.notes.size()>=7 && (options.stem.empty() || options.stem=="drums"))
        drumImage::listen(part.notes,attacks,detail,length);
    std::stable_sort(part.notes.begin(),part.notes.end(),[](const auto& x,const auto& y){return x.start<y.start;});
    if (part.notes.empty())
        return part;
    for (int id=0;id<programCount()-pitchedPrograms;++id)
    {
        const int program=pitchedPrograms+id;
        if(programFamily(program)<machine || (options.requested.program>=0 && options.requested.program!=program))
            continue;
        if (options.instrument>=0 && programFamily(program)!=options.instrument)
            continue;
        float mass=0,quality=0;
        for (size_t j=0;j<part.notes.size();j+=std::max(size_t(1),part.notes.size()/200))
        {
            const auto& note=part.notes[j];
            const int t=std::min(n-1,(note.start+10)/20);
            float kit=0,model=0;
            for(int s=std::max(0,t-1);s<=std::min(n-1,t+1);++s)
            {
                if (id<kitPrograms)kit=std::max(kit,a.drums[size_t(s)].kit[size_t(id)]);
                model=std::max(model,a.drums[size_t(s)].machine[size_t(programFamily(program)-machine)]);
            }
            const auto response=drumSimilarity(a,t,hit(program,note.key),note.key);
            const auto w=note.confidence*(note.key==0||note.key==2 ? 1.6f : 1.f);
            mass+=w;
            quality+=w*((id<kitPrograms?.58f:.79f)*response+.25f*kit+.17f*model);
        }
        const auto played=quality/(mass+tiny);
        const auto influence=(detail.candidate>=178?.47f:.24f)*cap(float(detail.confident)/10.f)*cap(detail.confidence*2.f);
        auto prior=detail.preference(program);
        // A kit can have just one short rimshot or a full passage of
        // resonating toms. Include the strongest kit identification among
        // the auditions while preserving the attack-based alternatives.
        part.choices.push_back({program,played+influence*prior});
    }
    if (part.choices.empty())
        return {};
    std::stable_sort(part.choices.begin(),part.choices.end(),[](auto& x,auto& y){return x.score>y.score;});
    part.program=part.choices.front().program;
    part.family=programFamily(part.program);
    part.confidence=cap(part.choices.front().score);
    std::array<float,kitPieces> anchor{};
    for (size_t k=0;k<anchor.size();++k)
    {
        std::vector<float> levels;
        for(const auto& note:part.notes)
            if(note.key==int(k)) levels.push_back(note.level);
        anchor[k]=quantile(levels,[](float v){return v;},.78);
    }
    for(auto& note:part.notes)
    {
        const float rel=note.level/(anchor[size_t(note.key)]+tiny);
        const float velocity=note.key==0 ? 106.f : note.key==4 || note.key==5 ? 84.f : 99.f;
        const auto fromAttack=cap(velocity*std::pow(rel,.69f),23.f,123.f);
        const auto weight=cap((note.onset-.38f)*.87f);
        note.velocity=cap(fromAttack+weight*(note.velocity-fromAttack),19.f,126.f);
    }
    return part;
}

float harmonicSimilarity(const Played& note, const bank::Tone& ref)
{
    // Simultaneous played octaves can increase a partial by a large amount.
    // Compress the observation before comparing the harmonic pattern.
    float dot=0,aa=tiny,bb=tiny;
    for (size_t i=0;i<note.partials.size();++i)
    {
        const auto a=std::sqrt(note.partials[i]);
        const auto b=std::sqrt(ref.harmonics[i]/255.f);
        dot+=a*b;aa+=a*a;bb+=b*b;
    }
    return dot/std::sqrt(aa*bb);
}

float strength(const Played& e)
{
    return std::max(.05f,e.confidence*std::sqrt(std::max(e.level,.00005f))*
                    cap(float(e.end-e.start)/200.f,.5f,1.32f)*(.64f+.36f*e.clarity));
}

// Compare several attacks in pitch-relative coordinates. Fixed instrument
// resonances move with the key, whereas bleed from a chord or another part
// tends to move independently. Skip overlaps instead of learning the chord.
void matchResonances(Fingerprint& f,const Notes& notes,const Signal& signal,int family)
{
    const bool struck=family==mallets || family==harp || family==electricPiano;
    if(!(struck || family==organ || family==pluck || family==lead || family==virus ||
         family==piano || family==sampler || family==reeds))return;
    if(notes.empty())return;
    std::vector<const Played*> candidates;
    int previousEnd=0;
    for(size_t i=0;i<notes.size();++i)
    {
        const auto& n=notes[i];
        const int gap=i+1<notes.size()?notes[i+1].start-n.start:1000;
        if(n.start>=previousEnd-42 && gap>105 && n.end-n.start>91 &&
           (n.clarity>.32f || family==mallets || family==organ) && n.confidence>.51f)
            candidates.push_back(&n);
        previousEnd=std::max(previousEnd,n.end);
    }
    if(candidates.size()<std::min(size_t(3),notes.size()))return;
    std::vector<std::vector<Peak>> frames;
    const size_t count=std::min(size_t(28),candidates.size());
    for(size_t j=0;j<count;++j)
    {
        const auto& n=*candidates[j*candidates.size()/count];
        auto peaks=resonances(signal,n.key,n.start+(struck?4:19),std::min(n.end,n.start+(struck?210:311)));
        if(!peaks.empty())frames.push_back(std::move(peaks));
    }
    if(frames.size()<std::min(size_t(3),notes.size()))return;
    auto close=[](float x,float y){return std::abs(x-y)<.009f*std::max(x,y)+.006f;};
    auto fixed=[](float r){
        if(std::abs(r-.5f)<.027f)return true;
        const auto k=std::round(r);
        return (k<=12 || k==16 || k==20) && std::abs(r-k)<.018f*k+.014f;
    };
    std::vector<Peak> candidatesByRatio;
    for(const auto& peaks:frames)
        for(auto peak:peaks)
        {
            if(peak.ratio<.54f || peak.ratio>20.5f || peak.amplitude<.069f || fixed(peak.ratio))continue;
            if(!struck && family!=organ && peak.ratio<1.08f)continue;
            if(std::any_of(candidatesByRatio.begin(),candidatesByRatio.end(),[&](auto& p){return close(p.ratio,peak.ratio);}))continue;
            std::vector<Peak> found;
            for(auto& sample:frames)
            {
                auto it=std::find_if(sample.begin(),sample.end(),[&](auto& p){return close(p.ratio,peak.ratio);});
                if(it!=sample.end())found.push_back(*it);
            }
            // One key is useful for a learned bell tone. Require most
            // keys to agree for other families and ignore incidental peaks.
            const auto support=float(found.size())/float(frames.size());
            if(support<(struck?.44f:.64f) || (frames.size()<3 && !struck))continue;
            const auto ratio=quantile(found,[](auto p){return p.ratio;});
            const auto amplitude=quantile(found,[](auto p){return p.amplitude;});
            if(amplitude<(struck||family==organ?.066f:.145f))continue;
            if(family==piano && (ratio<2.4f || amplitude<.22f))continue;
            candidatesByRatio.push_back({ratio,amplitude*cap(support*1.48f)});
        }
    if(candidatesByRatio.empty())return;
    std::stable_sort(candidatesByRatio.begin(),candidatesByRatio.end(),[](auto a,auto b){return a.amplitude>b.amplitude;});
    for(size_t i=0;i<std::min(f.modes.size(),candidatesByRatio.size());++i)
        f.modes[i]={candidatesByRatio[i].ratio,candidatesByRatio[i].amplitude};
    // Preserve the level of the fundamental relative to a louder bar
    // mode or drawbar. The earlier harmonic-only pass normalises it to 1.
    float loudestHarmonic=0;
    std::array<float,15> measured{};
    for(size_t k=0;k<measured.size();++k)
    {
        const float ratio=k==0?.5f:k==13?16.f:k==14?20.f:float(k);
        measured[k]=quantile(frames,[&](const auto& peaks) {
            for(const auto& p:peaks)
                if(std::abs(p.ratio-ratio)<.018f*ratio+.014f)return p.amplitude;
            return 0.f;
        });
        loudestHarmonic=std::max(loudestHarmonic,measured[k]);
    }
    if(loudestHarmonic>.04f)
    {
        const float trust=family==organ||struck?.96f:.67f;
        for(size_t k=0;k<measured.size();++k)
            f.partials[k]=trust*measured[k]+(1.f-trust)*f.partials[k]*loudestHarmonic;
    }
    if(f.modes[0].amplitude>.49f && struck)
    {
        f.damping=std::min(.095f,f.damping);
        f.touch=std::min(.19f,f.touch);
    }
}

Fingerprint summarize(const Notes& notes,int family)
{
    Fingerprint f;
    std::vector<const Played*> candidates;
    const auto step=std::max(size_t(1),notes.size()/360);
    for(size_t i=0;i<notes.size();i+=step)
    {
        const auto& note=notes[i];
        if(note.confidence>.61f && note.clarity>.19f && note.end-note.start>75)
            candidates.push_back(&note);
    }
    if(candidates.size()<3)
    {
        candidates.clear();
        for(size_t i=0;i<notes.size();i+=step)candidates.push_back(&notes[i]);
    }
    if(candidates.empty())return f;
    f.examples=int(notes.size());
    auto characteristic=[&](auto field,float ratio=.50f) {
        return quantile(candidates,[&](const Played* note){return field(*note);},ratio);
    };
    f.attackMs=characteristic([](auto& n){return n.attack;});
    f.sustain=characteristic([](auto& n){return n.sustain;});
    f.width=characteristic([](auto& n){return n.width;});
    f.width=cap(f.width);
    const bool held=family==organ || family==strings || family==stringSynth || family==pad || family==choir;
    const bool hammered=isStruck(family) || family==guitar || family==uprightBass;
    const bool bow=family==violin || family==strings;
    const bool wind=isWind(family);
    f.decay=characteristic([](auto& n){return n.decay;},.64f);
    f.damping=characteristic([](auto& n){return n.damping;},.65f);
    f.strike=characteristic([](auto& n){return n.strike;},.69f);
    f.air=characteristic([](auto& n){return n.air;});
    f.beating=characteristic([](auto& n){return n.beating;});
    f.stretch=family==piano?.25f:family==guitar?.085f:0.f;
    f.touch=family==organ?.08f:hammered?.67f:wind?.40f:.25f;
    f.keyTilt=family==piano?.34f:.5f;
    f.releaseMs=held?260.f:hammered?143.f:102.f;
    // Avoid turning energy from surrounding instruments into artificial
    // noise. Use the fraction of the local signal explained by each note.
    const float isolated=cap(characteristic([](auto& n){return n.clarity;}));
    f.air*=isolated*(wind||bow?.50f:.12f);
    f.strike*=isolated*(hammered?.90f:.44f);
    f.decay*=held?.45f:1.f;
    f.damping*=held?.55f:1.f;
    f.beating=cap(f.beating*isolated,0.f,bow?.75f:.54f);
    const float percentile=.3f+.18f*isolated;
    for(size_t k=0;k<f.partials.size();++k)
    {
        auto partial=[k](const Played& n) {
            if(k>=1 && k<=10)return n.partials[k-1];
            return n.additional[k?k-10:0];
        };
        f.partials[k]=characteristic(partial,percentile);
        if(k==0 && family!=organ && family!=virus && family!=bassSynth)
            f.partials[k]*=.15f;
        if(k>1)
            f.partials[k]*=.64f+.36f*isolated;
    }
    const auto top=*std::max_element(f.partials.begin(),f.partials.end());
    for(auto& value:f.partials)
    {
        value=cap(value/(top+tiny));
        if(value<.014f)value=0;
    }
    return f;
}
} // namespace

Fingerprint measured(int program,int key)
{
    Fingerprint f;
    f.program=program;
    f.name=programName(program);
    f.examples=bank::presets[program].count;
    if(programFamily(program)>=machine)
        return f;
    const auto& ref=tone(program,key);
    auto peak=*std::max_element(std::begin(ref.harmonics),std::end(ref.harmonics));
    for(size_t i=0;i<10;++i)f.partials[i+1]=float(ref.harmonics[i])/std::max(1.f,float(peak));
    f.attackMs=5.f*ref.attack;f.releaseMs=5.f*ref.release;
    f.sustain=ref.hold/255.f;f.width=ref.width/255.f;
    f.decay=std::sqrt(cap(-std::log(std::max(.002f,f.sustain))/9.f));
    return f;
}

const std::vector<Fingerprint>& palette()
{
    static const auto bank=[] {
        std::vector<Fingerprint> all;
        for(int i=0;i<programCount();++i)
        {
            const auto family=programFamily(i);
            const int middle=isBass(family) ? 40 : 62;
            all.push_back(measured(i,middle));
        }
        all.insert(all.end(),references().begin(),references().end());
        return all;
    }();
    return bank;
}

float distance(const Fingerprint& a,const Fingerprint& b)
{
    // Hellinger distance on relative harmonic amplitudes remains useful
    // when a microphone or a compressor has changed the absolute gain.
    float dot=0,xx=0,yy=0;
    for(size_t k=0;k<a.partials.size();++k)
    {
        const float x=a.partials[k],y=b.partials[k];
        dot+=std::sqrt(x*y);
        xx+=x;yy+=y;
    }
    std::array<bool,4> used{};
    for(const auto& peak:b.modes)yy+=peak.amplitude;
    for(const auto& peak:a.modes)
    {
        xx+=peak.amplitude;
        float best=0;
        size_t selected=0;
        for(size_t j=0;j<b.modes.size();++j)
        {
            if(used[j])continue;
            const auto& candidate=b.modes[j];
            const float deviation=std::log2(peak.ratio/candidate.ratio);
            const float fit=std::sqrt(peak.amplitude*candidate.amplitude)*std::exp(-950.f*square(deviation));
            if(fit>best){best=fit;selected=j;}
        }
        if(best>0){used[selected]=true;dot+=best;}
    }
    const auto timbre=std::sqrt(cap(1-dot/std::sqrt(xx*yy+tiny)));
    const auto onset=std::abs(std::log2((a.attackMs+30.f)/(b.attackMs+30.f)));
    return .66f*timbre+.074f*std::min(2.f,onset)+.20f*std::abs(a.sustain-b.sustain)
            +.086f*std::abs(a.width-b.width)+.07f*std::abs(a.decay-b.decay);
}

std::map<std::string,float> voiceParameters(const Fingerprint& f,float percent)
{
    if (f.program>=0 && programFamily(f.program)==guitar)
    {
        // Clean Guitar uses an independent physical string model. Shape
        // its exciter, resonator and pickup in the native control range.
        const float upper=std::accumulate(f.partials.begin()+5,f.partials.end(),0.f);
        return {{"Hardness",100.f*cap(.22f+f.strike*1.7f+.1f*upper)},
                {"Tone",100.f*cap(.24f+.22f*upper)},{"String age",100.f*cap(f.damping)},
                {"Sustain",100.f*cap(.25f+.7f*f.sustain)},{"Release",100.f*cap(f.releaseMs/600.f)},
                {"Palm mute",100.f*cap(.88f*f.decay-.12f)},{"Width",100.f*cap(f.width)}};
    }
    std::map<std::string,float> values{
        {"Match Blend",cap(percent,0.f,100.f)},
        {"Match Sub",100.f*f.partials[0]},
        {"Match Decay",100.f*f.decay},
        {"Match Damping",100.f*f.damping},
        {"Match Stretch",100.f*f.stretch},
        {"Match Beating",100.f*f.beating},
        {"Match Strike",100.f*f.strike},
        {"Match Air",100.f*f.air},
        {"Match Touch",100.f*f.touch},
        {"Match Key Tilt",100.f*f.keyTilt}
    };
    if(f.recordedVoice>0 && f.program>=0 && programFamily(f.program)==choir)
    {
        values["Recorded Voice"]=100.f*cap(f.recordedVoice);
        values["Recorded Mix"]=100.f;
        values["Match Blend"]=0.f;
    }
    if(f.soloVoice>0 && f.program>=0 && programFamily(f.program)==violin)
    {
        values["Solo Bow Blend"]=100.f;
        values["Recorded Voice"]=100.f*cap(f.soloVoice);
        values["Recorded Mix"]=100.f;
        values["Match Blend"]=0.f;
    }
    if(f.adagioVoice>0 && f.program>=0 && programFamily(f.program)==strings)
    {
        values["Adagio Blend"]=100.f;
        values["Concert Mics"]=100.f;
        values["Recorded Voice"]=100.f*cap(f.adagioVoice);
        values["Recorded Mix"]=100.f;
        values["Section Bowing"]=0.f;
        values["Match Blend"]=0.f;
    }
    if(f.bowing>0 && f.program>=0 && programFamily(f.program)==strings)
    {
        values["Section Bowing"]=100.f*cap(f.bowing);
        values["Recorded Mix"]=100.f;
        values["Match Blend"]=0.f;
    }
    if(f.choirDepth>0 && f.program>=0 && programFamily(f.program)==choir)
    {
        values["Choir Depth"]=100.f*cap(f.choirDepth);
        values["Vowel"]=100.f*cap(f.vowel);
        values["Match Blend"]=cap(percent*(16.f/86.f),0.f,100.f);
    }
    for(size_t k=1;k<f.partials.size();++k)
        values["Match Partial "+std::to_string(k==13?16:k==14?20:int(k))]=100.f*cap(f.partials[k]);
    for(size_t k=0;k<f.modes.size();++k)
    {
        const auto name="Mode "+std::to_string(k+1);
        values[name+" Ratio"]=5.f*(cap(f.modes[k].ratio,.5f,20.5f)-.5f);
        values[name+" Level"]=100.f*cap(f.modes[k].amplitude);
    }
    return values;
}

namespace
{

void choose(Line& line, const Selection& options,const Signal* signal)
{
    auto& signature=line.fingerprint;
    const auto previousModes=signature.modes;
    signature=summarize(line.notes,line.family);
    if(signal)
        matchResonances(signature,line.notes,*signal,line.family);
    else
        signature.modes=previousModes;
    float nearest=1.f;
    const Fingerprint* reference=nullptr;
    auto consider=[&](const Fingerprint& f) {
        if(programFamily(f.program)!=line.family)return;
        const auto gap=distance(signature,f);
        if(gap<nearest){nearest=gap;reference=&f;}
    };
    for(const auto& f:references())consider(f);
    const auto* originalReference=reference;
    for(const auto& f:options.library)consider(f);
    const bool personal=reference!=originalReference;
    const auto& hint=options.requested;
    if(hint.program>=0)
    {
        reference=&hint;
        nearest=0;
    }
    if(reference && nearest<.32f)
    {
        line.variant=reference->name;
        if(hint.custom || (hint.program<0 && personal && nearest<.205f))
            signature=*reference;
        else
        {
            const float amount=.46f*cap(1.f-nearest/.32f);
            auto blend=[&](float& x,float y){x+=(y-x)*amount;};
            blend(signature.stretch,reference->stretch);
            blend(signature.beating,reference->beating);
            blend(signature.strike,reference->strike);
            blend(signature.air,reference->air);
            blend(signature.decay,reference->decay);
            blend(signature.damping,reference->damping);
            blend(signature.touch,reference->touch);
        }
    }
    const players::Profile heard(line.notes);
    line.character=heard.tone;
    line.characterTrust=(hint.program>=0 || personal || !line.voicing.empty() || heard.size<3) ? 0.f :
        cap((.81f-heard.known)*3.5f)*cap((int(heard.size)-1)*.22f);
    if(line.characterTrust>.21f)
        players::resonancePrior(line.character,signature,line.family,heard.centre);
    for (int program=0;program<programCount();++program)
    {
        if (programFamily(program)!=line.family || (hint.program>=0 && program!=hint.program))
            continue;
        float score=0,mass=0;
        for (size_t j=0;j<line.notes.size();j+=std::max(size_t(1),line.notes.size()/120))
        {
            const auto& note=line.notes[j];
            const auto& ref=tone(program,note.key);
            const float distance=std::abs(note.sustain-ref.hold/255.f);
            const float attack=std::abs(std::log2((note.attack+42.f)/(5.f*float(ref.attack)+42.f)));
            const float w=strength(note);
            const float vote=program<pitchedPrograms?note.votes[size_t(program)]:0.f;
            float fit=.82f*harmonicSimilarity(note,ref)+.19f*std::sqrt(vote);
            for(const auto& match:note.factory.candidates)
                if(match.program==program && match.weight>.055f)
                    fit+=.24f*std::sqrt(match.weight)*note.factory.family[size_t(line.family)];
            for(const auto& match:note.ensemble.candidates)
                if(match.program==program && match.weight>.035f)
                    fit+=.24f*std::sqrt(match.weight)*note.ensemble.family[size_t(line.family)];
            fit-=.032f*attack+.054f*std::abs(note.width-ref.width/255.f);
            if (note.end-note.start>370) fit-=.075f*distance;
            if (ref.rms<64) fit-=.38f;
            if (std::abs(ref.key-note.key)>5) fit-=.15f;
            // Some sampled and FX programs play a fixed phrase rather than
            // tracking the keyboard. Require direct evidence before use.
            if (ref.harmonics[0]<26 && vote<.15f) fit-=.15f;
            mass+=w;
            score+=w*fit;
        }
        float prior=0;
        if(reference && reference->program==program)
            prior=.12f*cap(1.f-nearest/.31f);
        prior+=.33f*line.characterTrust*players::affinity(line.character,program);
        // Below a soprano clarinet's normal range a bass clarinet is
        // a more useful starting point, even if the patch is quieter.
        if(program==223 && heard.centre<59.f)
            prior+=.21f*line.characterTrust*players::affinity(line.character,program)*
                   cap((59.f-heard.centre)/5.f);
        line.choices.push_back({program,score/(mass+tiny)+prior});
    }
    std::stable_sort(line.choices.begin(),line.choices.end(),[](auto& x,auto& y){return x.score>y.score;});
    line.program=line.choices.front().program;
    signature.program=line.program;
    line.width=quantile(line.notes,[](auto& e){return e.width;});
    const auto pan=quantile(line.notes,[](auto& e){return e.pan;});
    line.pan=cap(1.27324f*std::atan(pan),-.94f,.94f);
    if (std::abs(line.pan)<.044f) line.pan=0;
    line.confidence=quantile(line.notes,[&](auto& e){return e.family[size_t(line.family)];});
    if(line.traced)
    {
        float heard=0,weight=0;
        const auto index=size_t(line.family);
        for(const auto& e:line.notes)
        {
            if(e.proposal)continue;
            const auto w=.37f+.63f*e.confidence;
            heard+=w*std::max({e.family[index],e.ensemble.family[index],e.factory.family[index]});
            weight+=w;
        }
        if(weight>=2.f)line.confidence=std::max(line.confidence,heard/weight);
    }
    const auto trim=quantile(line.notes,[&](auto& e){
        const float gain=tone(line.program,e.key).amplitude/65535.f;
        return e.level/std::max(gain,.005f);
    },.75);
    line.trim=cap(trim,.002f,25.f);
    for (auto& e:line.notes)
    {
        e.velocity=float(velocityFor(e,line.program,line.trim));
        const float weight=e.touch.weight*(e.proposal?.72f:.34f);
        if(weight>0)
            e.velocity=cap(e.velocity+weight*(e.touch.velocity-e.velocity),12.f,126.f);
    }
}

using Scores = std::array<float,pitchedFamilies>;
void removeGhosts(Notes& notes, int length, bool hasBeat)
{
    // Look for spurious short continuations of sustained notes, coincident
    // overtones with no attack of their own, and pitch bends crossing a bin.
    // Independent attacks, panned parts and a true doubled octave survive.
    std::array<int,128> last{};
    last.fill(-1);
    Notes keep;
    for(auto& note:notes)
    {
        const int duration=note.end-note.start;
        if (note.onset<.27f && note.confidence<.64f && duration<140 && note.start>32)
            continue;
        if (note.onset<.17f && note.confidence<.63f && duration<330 && note.clarity<.36f && note.start>32)
            continue;
        if (duration<71 && note.confidence<.69f && note.onset<.66f && note.end<length-15)
            continue;
        if (hasBeat && note.confidence<.62f && note.clarity<.26f && duration<146)
            continue;
        bool ghost=false;
        for (int j=int(keep.size())-1; j>=0;--j)
        {
            const auto& low=keep[size_t(j)];
            if (low.start<note.start-3200) break;
            if (low.end<=note.start+25 || std::abs(note.pan-low.pan)>.28f) continue;
            if(std::abs(note.key-low.key)==1 && low.level>1.45f*note.level && duration<100 && note.onset<.74f)
                ghost=true;
            const int d=note.key-low.key;
            if((d==12 || d==19 || d==24) && note.start>low.start+76 && note.end<low.end+100
                && note.attack<8 && note.onset<.17f && low.confidence>note.confidence+.11f
                && low.level>.85f*note.level && low.end-low.start>580)
                ghost=true;
            if((d==12 || d==19 || d==24 || d==28 || d==31 || d==36)
               && note.end<low.end+65 && note.onset<.39f && low.confidence>note.confidence+.06f
               && low.level>1.6f*note.level)
                ghost=true;
        }
        if (ghost) continue;
        auto& pos=last[size_t(note.key)];
        if (pos>=0)
        {
            auto& old=keep[size_t(pos)];
            const int gap=note.start-old.end;
            // A key release can excite a very short second sound. Test
            // against the previous level of *this key* so quiet independent
            // voices (and deliberately repeated attacks) remain possible.
            if (gap<190 && old.end-old.start>380 && duration<640 && note.onset<.9f
                && note.level<old.level*(note.attack<10 ? .32f : .145f)
                && (note.confidence<old.confidence || note.level<.105f*old.level))
                continue;
            if (gap<346 && note.onset<.13f && old.end-old.start>340
                && note.level>old.level*.45f && std::abs(note.pan-old.pan)<.12f)
            {
                old.end=std::max(old.end,note.end);
                continue;
            }
            if (gap<32 && old.end-old.start>460 && note.end-note.start>560 && note.attack<8
                && old.sustain>.86f && note.onset<.66f && old.confidence>note.confidence+.065f
                && std::abs(old.pan-note.pan)<.10f)
            {
                old.end=std::max(old.end,note.end);
                continue;
            }
            if ((gap<86 && note.onset<.39f && (old.end-old.start>80 || std::abs(note.pan-old.pan)<.17f))
                || note.start-old.start<54)
            {
                old.end=std::max(old.end,note.end);
                continue;
            }
            old.end=std::min(old.end,note.start-3);
        }
        pos=int(keep.size());
        keep.push_back(std::move(note));
    }
    notes=std::move(keep);
}

// A synth with a sub-oscillator can produce a second, quieter pitch that
// follows the main oscillator exactly. Require repeated octave pairs with
// the same spatial position and stronger evidence for the upper voice.
// Piano octaves, block chords and independent bass attacks stay intact.
void removeSubOscillator(Notes& notes)
{
    std::vector<size_t> sub;
    int attacks=0, polyphonic=0;
    for(size_t i=0;i<notes.size();)
    {
        size_t end=i+1;
        while(end<notes.size() && notes[end].start-notes[i].start<=35)++end;
        ++attacks;
        if (end-i>2)++polyphonic;
        if (end-i==2)
        {
            const size_t lo=notes[i].key<notes[i+1].key ? i : i+1;
            const auto& a=notes[lo];
            const auto& b=notes[lo==i?i+1:i];
            if (b.key-a.key==12 && std::abs(a.pan-b.pan)<.22f && a.end<=b.end+90
                && a.level<.86f*b.level && a.confidence+.035f<b.confidence
                && b.family[virus]+b.family[lead]+b.family[bassSynth]>.52f
                && a.partials[1]>.30f && a.partials[0]<.80f)
                sub.push_back(lo);
        }
        i=end;
    }
    if(sub.size()>=3 && sub.size()>.32f*attacks && polyphonic*8<=attacks)
    {
        for(auto i:sub)notes[i].confidence=0;
        std::erase_if(notes,[](const Played& e){return e.confidence==0;});
    }
}

// Slow rotor, tremolo and string beating can split one sustained key
// repeatedly. Reconnect a key only when there is neither a level dip nor a
// new physical attack. A staccato repeat has a clear edge and is preserved.
void connectSustain(Notes& notes,const Attacks& attacks)
{
    std::array<int,128> last;
    last.fill(-1);
    Notes saved;
    for(auto& e:notes)
    {
        auto& pos=last[size_t(e.key)];
        if(pos>=0)
        {
            auto& old=saved[size_t(pos)];
            if(e.start-old.end<24 && e.onset<.84f && old.sustain>.67f &&
               std::abs(e.pan-old.pan)<.18f && old.confidence>.65f &&
               (old.end-old.start<421 || e.onset<.55f || e.attack<9) &&
               (e.family[organ]+old.family[organ]>.60f ||
                old.colours[4]+e.colours[4]>.81f || old.colours[13]+e.colours[13]>.74f))
            {
                const float left=attacks.amplitude(e.start-35,24,-1);
                const float edge=attacks.amplitude(e.start-9,12,-1);
                const float right=attacks.amplitude(e.start+2,24,-1);
                if(edge>.49f*std::max(left,right) && right<left*1.92f && left>tiny)
                {
                    old.end=std::max(old.end,e.end);
                    old.level=std::max(old.level,e.level);
                    continue;
                }
            }
        }
        pos=int(saved.size());
        saved.push_back(e);
    }
    // Isolated close repeats are more often intentional (legato phrasing).
    if(saved.size()+1<notes.size())notes=std::move(saved);
}

// A struck bar can ring more strongly at an inharmonic mode than at its
// fundamental. Check that the unusual interval follows multiple attacks
// and shares the same position. Ordinary chord voicings stay intact.
void rejectResonances(Notes& notes,const Analysis* source=nullptr)
{
    if(notes.size()<6)return;
    // A short squeak several octaves over a clear bowed bass can
    // survive the onset gate even though it is a tiny part of the note.
    for(size_t i=0;i<notes.size();++i)
    {
        auto& e=notes[i];
        if(e.key<75 || e.clarity>.098f || e.confidence>.81f)continue;
        for(size_t j=i;j-->0 && e.start<=notes[j].start+85;)
        {
            const auto& low=notes[j];
            const auto faint=e.clarity<.074f && e.confidence<.58f &&
                e.start<=low.start+19 && low.clarity>.92f && low.confidence>.93f;
            if((low.key+43<=e.key || (faint && low.key+13<=e.key)) && low.clarity>.77f && low.confidence>.83f &&
               e.end<=low.end+25 && std::abs(e.pan-low.pan)<.14f)
                e.confidence=0;
        }
    }
    std::erase_if(notes,[](const Played& e){return e.confidence==0;});
    if(notes.size()<6)return;
    int singles=0,groups=0,chords=0;
    std::array<int,64> intervals{};
    std::vector<std::pair<size_t,size_t>> pairs;
    float mallet=0,wind=0,sub=0;
    for(size_t i=0;i<notes.size();)
    {
        size_t j=i+1;
        while(j<notes.size() && notes[j].start-notes[i].start<=45)++j;
        ++groups;
        if(j-i==1)++singles;
        if(j-i>2)++chords;
        const auto low=std::min_element(notes.begin()+i,notes.begin()+j,
                                        [](const auto& a,const auto& b){return a.key<b.key;});
        mallet+=low->colours[12];
        wind+=low->colours[10]+low->family[saxophone];
        if(j-i==2)
        {
            const size_t a=size_t(low-notes.begin()),b=(i==a?i+1:i);
            const auto d=notes[b].key-notes[a].key;
            if(d>0 && d<64 && std::abs(notes[a].pan-notes[b].pan)<.21f)
            {
                pairs.emplace_back(a,b);
                ++intervals[size_t(d)];
                if(d==12 && notes[a].confidence+.055f<notes[b].confidence &&
                   std::abs(notes[a].tuning)>.05f+std::abs(notes[b].tuning) && notes[b].attack>=39)++sub;
            }
        }
        i=j;
    }
    if(groups<4 || chords>.22*groups)return;
    const int main=bestIndex(intervals);
    // A high bowed note can present a stronger octave or twelfth than
    // its own fundamental. Only thin a predominantly single-note phrase
    // with consistent bow evidence, matching attacks and common releases.
    if(source && !source->colour.empty() && singles*2>groups && main==12 &&
       intervals[12]>=3 && quantile(notes,[](auto& n){return n.key;})>=70)
    {
        int heard=0;
        float bows=0;
        for(auto [lo,hi]:pairs)
        {
            const auto& n=notes[lo];
            if(notes[hi].key-n.key!=12)continue;
            const auto id=hearPlayer(*source,n.key,n.start,n.end);
            bows+=players::at(id,Player::violin)+players::at(id,Player::viola);
            if(++heard==12)break;
        }
        if(heard && bows>.40f*heard)
        {
            for(size_t i=0;i<notes.size();)
            {
                size_t j=i+1;
                while(j<notes.size() && notes[j].start-notes[i].start<=43)++j;
                const auto low=std::min_element(notes.begin()+i,notes.begin()+j,
                                                [](auto& a,auto& b){return a.key<b.key;});
                for(size_t k=i;k<j;++k)
                {
                    const auto diff=notes[k].key-low->key;
                    if((diff==12 || diff==19) && std::abs(notes[k].end-low->end)<104 &&
                       low->confidence>.81f && std::abs(low->pan-notes[k].pan)<.082f)
                        notes[k].confidence=0;
                }
                i=j;
            }
            std::erase_if(notes,[](auto& n){return n.confidence==0;});
            return;
        }
    }
    const bool struck=mallet>.49f*groups && main>=14 && intervals[size_t(main)]>.29*groups;
    if(struck)
    {
        for(size_t i=0;i<notes.size();)
        {
            size_t j=i+1;
            while(j<notes.size() && notes[j].start-notes[i].start<=45)++j;
            const auto low=std::min_element(notes.begin()+i,notes.begin()+j,
                                            [](const auto& a,const auto& b){return a.key<b.key;});
            for(size_t k=i;k<j;++k)
                if(notes[k].key-low->key>=15 && (low->colours[12]>.27f || notes[k].clarity<.43f))
                    notes[k].confidence=0;
            i=j;
        }
    }
    else if(main==7 && intervals[7]>.82f*groups)
    {
        // A faint, slightly flat side mode consistently locked to a
        // principal across the entire phrase (e.g. tuned metal).
        for(auto [a,b]:pairs)
            if(notes[b].key-notes[a].key==7 && notes[b].clarity<.44f &&
               notes[a].clarity>.85f && notes[b].level<.38f*notes[a].level &&
               notes[b].tuning<notes[a].tuning-.021f && notes[a].attack<48 &&
               std::abs(notes[a].end-notes[b].end)<64)
                notes[b].confidence=0;
    }
    else if(main==12 && intervals[12]>=3 && chords==0)
    {
        for(auto [a,b]:pairs)
        {
            auto& lower=notes[a];
            auto& upper=notes[b];
            if(upper.key-lower.key!=12)continue;
            if(sub>.51f*groups && upper.confidence>lower.confidence && lower.end<=upper.end+55)
                lower.confidence=0;
            else if(upper.end<=lower.end+80 && std::abs(lower.pan-upper.pan)<.11f &&
                    ((wind>.36f*groups && lower.attack>=35 && lower.confidence>.76f &&
                      lower.onset>upper.onset-.04f) ||
                     (lower.confidence>upper.confidence+.19f && upper.confidence<.78f &&
                      (lower.family[organ]+lower.colours[4]>.55f || (singles>.48*groups &&
                       lower.confidence>.89f && upper.end+64<lower.end)))))
                upper.confidence=0;
        }
    }
    std::erase_if(notes,[](const Played& e){return e.confidence==0;});
}

// The kit specialist will sometimes hear percussion in a piano hammer,
// pick or organ key. Check the independent, pitch-aware detector at the
// same instants. A kick doubled with the bass can have zero timing offset.
bool instrumentalAttacks(const Analysis& analysis,const Line& drums,const Notes& notes)
{
    if(notes.size()<3 || drums.notes.empty() || drums.notes.size()>notes.size()*1.37)return false;
    std::array<bool,128> keysHeard{};
    int held=0;
    for(const auto& e:notes)
        if(e.confidence>.62f && e.end>=e.start+105)
        {
            ++held;
            keysHeard[size_t(e.key)]=true;
        }
    const bool malletsOnly=quantile(notes,[](const Played& n){return n.colours[12];})>.63f;
    if(!malletsOnly && (held<notes.size()*.53f || std::count(keysHeard.begin(),keysHeard.end(),true)<3))
        return false;
    int aligned=0,independent=0,clear=0;
    float support=0;
    for(auto& event:drums.notes)
    {
        const auto near=std::lower_bound(notes.begin(),notes.end(),event.start-57,
                                          [](auto& n,int t){return n.start<t;});
        const bool played=near!=notes.end() && near->start<=event.start+57;
        if(played)++aligned;
        float peak=0;
        const int centre=(event.start+10)/20;
        for(int j=std::max(0,centre-2);j<=centre+2 && j<int(analysis.drums.size());++j)
            for(auto p:analysis.drums[size_t(j)].hit)peak=std::max(peak,p);
        support+=peak;
        if(peak>.755f)++clear;
        if(!played && (peak>.56f || event.confidence>.81f))++independent;
    }
    const auto n=drums.notes.size();
    // A tuned metal strike is easily mistaken for a closed hat and a
    // bell at once. Require an exposed fundamental on almost every note
    // and no separate low or backbeat instrument to discard those hits.
    if(notes.size()>=5 && n<=notes.size() && aligned>=.73*n &&
       std::all_of(drums.notes.begin(),drums.notes.end(),[](auto& e){return e.key==4 || e.key==12;}) &&
       quantile(notes,[](const Played& e){return e.key;},.23f)>=65 &&
       quantile(notes,[](const Played& e){return e.clarity;},.20f)>.81f &&
       quantile(notes,[](const Played& e){return e.partials[0];})>.89f)return true;
    if(clear>=std::max(2,int(n*.15f)) || independent>=std::max(2,int(n*.085f)))return false;
    return (aligned>=.80*n && support<.43f*n) ||
           (aligned>=.65*n && support<.365f*n && !independent &&
            quantile(notes,[](auto& e){return e.confidence;})>.89f);
}

// Use the same stop combination across successive chord attacks. A dense
// chord on its own is insufficient evidence for collapsing octaves.
void resolveRegistration(Notes& notes,const Signal& signal,const Analysis& analysis)
{
    if(notes.size()<4)return;
    float support=0,held=0,mass=0;
    for(auto& e:notes)
    {
        const auto w=e.level*e.confidence;
        support+=w*(.41f*e.family[organ]+.27f*e.timbre[organ]+.32f*e.colours[4]);
        held+=w*e.sustain;
        mass+=w;
    }
    if(support<.184f*mass || held<.784f*mass)return;
    struct Cluster
    {
        size_t first,stop;
        int start,end;
        registration::Peaks peaks;
    };
    std::vector<Cluster> chords;
    for(size_t i=0;i<notes.size();)
    {
        size_t stop=i+1;
        while(stop<notes.size() && notes[stop].start<=notes[i].start+83)++stop;
        std::vector<int> releases;
        for(size_t j=i;j<stop;++j)releases.push_back(notes[j].end);
        const auto end=int(quantile(releases,[](int e){return e;},.9));
        const int start=notes[(i+stop-1)/2].start;
        if(end>=start+163)
        {
            auto peaks=sustainedPeaks(signal,start+47,end-9);
            if(*std::max_element(peaks.begin(),peaks.end())>.5f)
                chords.push_back({i,stop,start,end,peaks});
        }
        i=stop;
    }
    if(chords.size()<3)return;
    const bool single=std::count_if(chords.begin(),chords.end(),[](const Cluster& c){
        return c.stop-c.first>1;
    })<2;
    if(single && (chords.size()<5 || support<.40f*mass))return;
    std::array<float,std::size(registration::stops)> costs{};
    int count=0;
    for(size_t j=0;j<chords.size();j+=std::max(size_t(1),chords.size()/48))
    {
        for(size_t k=0;k<costs.size();++k)
            costs[k]+=registration::solve(chords[j].peaks,int(k)).error;
        ++count;
    }
    for(auto& x:costs)x/=count;
    const auto best=std::min_element(costs.begin(),costs.end());
    int registrationIndex=int(best-costs.begin());
    // A melody on a bass-heavy registration can have all its apparent
    // fundamentals an octave below the keys. Insist on recurrent evidence
    // from the remaining drawbars before moving any of the played notes.
    if(single)
    {
        size_t drawbar=0;
        for(auto& c:chords)
        {
            const auto k=size_t(notes[c.first].key);
            if(k>87 || c.peaks[k]<.80f)continue;
            const auto octave=c.peaks[k+12],fourth=c.peaks[k+24];
            if(octave>.30f && octave<.59f && fourth>.066f && fourth<.218f &&
               c.peaks[k+19]<.14f && c.peaks[k+31]>.041f && c.peaks[k+36]>.067f)++drawbar;
        }
        if(drawbar<chords.size()*.54 || costs[7]>.355f)return;
        registrationIndex=7;
    }
    if(*best>.48f || (registrationIndex>2 && support<.46f*mass))return;
    // A fifth stop can live above or below the played pitch. Only shift
    // octave when that particular register has repeated direct evidence.
    if(registrationIndex==3 && *best>.27f)return;
    if(registrationIndex>3 && *best>.39f)return;
    Notes replacement;
    size_t previous=0;
    int resolved=0;
    for(const auto& c:chords)
    {
        auto fit=registration::solve(c.peaks,registrationIndex);
        if(single && registrationIndex==7)
        {
            const int k=notes[c.first].key;
            if(k>87 || c.peaks[size_t(k)]<.6f || c.peaks[size_t(k+12)]<.26f)continue;
            fit.keys={{k+12,1.f}};
            fit.error=std::min(.30f,fit.error);
        }
        if(fit.error>(single?.32f:.625f) || fit.keys.empty() || fit.keys.size()>c.stop-c.first+1)continue;
        if(registrationIndex>=3 && fit.keys.size()>c.stop-c.first)
        {
            if(c.stop>c.first+1)continue;
            auto key=std::max_element(fit.keys.begin(),fit.keys.end(),[](auto& x,auto& y){
                return x.second<y.second;
            });
            fit.keys={*key};
        }
        if(c.stop==c.first+1 && fit.keys.size()==1 && fit.keys[0].first==notes[c.first].key)continue;
        replacement.insert(replacement.end(),notes.begin()+previous,notes.begin()+c.first);
        previous=c.stop;
        ++resolved;
        const auto loud=std::max_element(notes.begin()+c.first,notes.begin()+c.stop,[](auto& a,auto& b){
            return a.level<b.level;
        });
        const auto peak=std::max_element(fit.keys.begin(),fit.keys.end(),[](auto& a,auto& b){
            return a.second<b.second;
        })->second;
        for(auto [key,amplitude]:fit.keys)
        {
            auto match=std::find_if(notes.begin()+c.first,notes.begin()+c.stop,[&](auto& e){return e.key==key;});
            const bool found=match!=notes.begin()+c.stop;
            auto e=found?*match:*loud;
            if(!found)
            {
                e.key=key;
                e.start=c.start;
                e.tuning=0;
                e.votes.fill(0.f);
                e.confidence=cap(.98f-.58f*fit.error);
            }
            if(!found || e.end<e.start+.75f*(c.end-c.start))e.end=c.end;
            e.level=loud->level*(.4f+.6f*amplitude/peak);
            e.strength=loud->strength*std::sqrt(amplitude/peak);
            e.sustain=std::max(.79f,e.sustain);
            e.family.fill(0.f);
            e.family[organ]=1.f;
            e.timbre=classify(analysis,e.key,e.start,e.end,e.colours,e.factory);
            e.ensemble=inContext(analysis,e.key,e.start,e.end);
            for(auto& p:e.timbre)p*=.34f;
            e.timbre[organ]+=.66f;
            constexpr int harmonics[]{0,12,19,24,28,31,34,36,38,40};
            constexpr int extra[]{-12,42,43,48,52};
            auto level=[&](int offset)
            {
                const auto k=size_t(key+offset);
                return k<c.peaks.size()?c.peaks[k]:0.f;
            };
            float scale=tiny;
            for(size_t j=0;j<e.partials.size();++j)
            {
                e.partials[j]=level(harmonics[j]);
                scale+=square(e.partials[j]);
            }
            scale=std::sqrt(scale);
            for(auto& x:e.partials)x/=scale;
            for(size_t j=0;j<e.additional.size();++j)e.additional[j]=level(extra[j])/scale;
            replacement.push_back(std::move(e));
        }
    }
    if(resolved<2 || resolved<.14*chords.size())return;
    replacement.insert(replacement.end(),notes.begin()+previous,notes.end());
    std::stable_sort(replacement.begin(),replacement.end(),[](auto& a,auto& b){return a.start<b.start;});
    notes=std::move(replacement);
}

void scoreNotes(Notes& notes)
{
    for(auto& note:notes)
    {
        for(size_t i=0;i<note.votes.size();++i)
            note.family[size_t(programFamily(int(i)))]+=.17f*note.votes[i];
        for (auto& x:note.family)
            x/=1.17f;
        // Position and articulation are weak priors only. A low piano note
        // is not a bass simply because it is on the left of the keyboard.
        if (note.key<43)
        {
            note.family[bassSynth]*=1.2f;
            note.family[bassGuitar]*=1.2f;
        }
        if (note.key>59)
        {
            note.family[bassGuitar]*=.32f;
            note.family[bassSynth]*=.30f;
        }
        if (note.end-note.start>340 && note.sustain<.56f)
        {
            note.family[piano]*=1.21f;
            note.family[guitar]*=1.12f;
        }
        const auto mass=std::accumulate(note.family.begin(),note.family.end(),0.f);
        for (auto& x:note.family)x/=std::max(mass,tiny);
    }
}

struct Groove
{
    int kicks=0, hats=0, backbeats=0;
    float regular=0, swing=0, syncopation=0, support=0;
    bool four() const {return kicks>=4 && regular>.64f;}
    bool broken(double bpm) const
    {
        return bpm>151 && kicks>=4 && hats>=kicks && regular<.51f && syncopation>.12f;
    }
};

// Use positions relative to the first kick rather than the file boundary.
// Count displaced eighths, straight beats and triplet/shuffle offbeats.
// No measured onset is snapped to this grid.
struct Stroke {int ms,key; float weight;};
Groove rhythm(std::vector<Stroke> hits,double bpm)
{
    Groove g;
    if(hits.empty() || bpm<=0)return g;
    std::sort(hits.begin(),hits.end(),[](auto& a,auto& b){return a.ms<b.ms;});
    // Close and room mics, and stacked kicks, can each have a separate
    // track. A hit counts once in the rhythm, even when both are audible.
    std::array<int,kitPieces> last{};
    last.fill(-1);
    int count=0;
    for(const auto& h:hits)
    {
        const auto kind=std::clamp(h.key,0,kitPieces-1);
        const auto previous=last[size_t(kind)];
        if(previous>=0 && h.ms-hits[size_t(previous)].ms<34)
        {
            auto& old=hits[size_t(previous)];
            old.weight=std::max(old.weight,h.weight);
            continue;
        }
        last[size_t(kind)]=count;
        hits[size_t(count++)]=h;
    }
    hits.resize(size_t(count));
    int previous=-1,off=0,swung=0,displaced=0;
    float hitSupport=0;
    std::array<float,32> phases{};
    for(const auto& e:hits)
    {
        hitSupport+=e.weight;
        if(e.key==0)
        {
            ++g.kicks;
            if(previous>=0 && std::abs((e.ms-previous)*bpm/60000.-1.)<.105)++g.regular;
            previous=e.ms;
            const int phase=int(std::lround(e.ms*(bpm/60000.)*32.))%32;
            for(int d=-3;d<=3;++d)
                phases[size_t((phase+32+d)%32)]+=(.48f+.52f*e.weight)*(1.f-.22f*std::abs(d));
        }
        if(e.key==2 || e.key==3)++g.backbeats;
        if(e.key==4 || e.key==5)++g.hats;
    }
    // Start on the most common kick phase, even in a pickup bar.
    const auto anchor=g.kicks?bestIndex(phases)/32.:hits.front().ms*bpm/60000.;
    for(const auto& e:hits)
    {
        const auto beats=e.ms*bpm/60000.-anchor;
        const auto phase=beats-std::floor(beats);
        if(e.key==0 && phase>.13 && phase<.87)++displaced;
        if((e.key==4 || e.key==5) && phase>.34 && phase<.775)
        {
            ++off;
            if(phase>.585 && phase<.738)++swung;
        }
    }
    g.regular/=float(std::max(g.kicks-1,1));
    g.syncopation=displaced/float(std::max(g.kicks,1));
    g.swing=swung/float(std::max(off,5));
    g.support=(hitSupport/float(count))*cap((g.kicks+g.hats+g.backbeats)/24.f);
    return g;
}
void strokes(std::vector<Stroke>& notes,const Line& part)
{
    if(part.drums)for(const auto& e:part.notes)notes.push_back({e.start,e.key,e.confidence});
}
Groove rhythm(const Line& drums,double bpm)
{
    std::vector<Stroke> hits;
    strokes(hits,drums);
    return rhythm(std::move(hits),bpm);
}
Groove rhythm(const Arrangement& song,double bpm)
{
    std::vector<Stroke> hits;
    for(auto& drum:song.lines)strokes(hits,drum);
    return rhythm(std::move(hits),bpm);
}

// Context can break ties between plausible voices. Keep the bias weak
// when the sound of the note itself clearly identifies its instrument.
void stylePrior(Notes& notes, const Groove& cue, double bpm)
{
    if(notes.empty() || cue.support<.12f)return;
    double electronic=0,acoustic=0;
    for(const auto& e:notes)
    {
        if(e.key<46)continue;
        const auto weight=strength(e);
        acoustic+=weight*std::accumulate(e.family.begin(),e.family.begin()+bassSynth,0.f);
        acoustic+=weight*std::accumulate(e.family.begin()+brass,e.family.end(),0.f);
        electronic+=weight*std::accumulate(e.family.begin()+bassSynth,e.family.begin()+brass,0.f);
    }
    const auto balance=float((electronic-acoustic)/(electronic+acoustic+tiny));
    const auto electronicBeat=cue.broken(bpm) ? .76f : cue.four() ? .51f : .0f;
    const auto tint=cap(.91f*balance+electronicBeat-.73f*cue.swing,-1.f,1.f);
    for(auto& e:notes)
    {
        const auto peak=*std::max_element(e.family.begin(),e.family.end());
        const auto bias=cue.support*tint*cap((.91f-peak)*1.55f);
        for(int k=0;k<pitchedFamilies;++k)
        {
            const bool bass=isBass(k);
            const float effect=bass?.45f:.21f;
            e.family[size_t(k)]*=1.f+(k>=bassSynth && k<brass?effect:-effect)*bias;
        }
        const auto mass=std::accumulate(e.family.begin(),e.family.end(),0.f);
        for(auto& x:e.family)x/=std::max(tiny,mass);
    }
}

float chordRate(const Notes& notes)
{
    int chords=0;
    for (size_t i=0;i<notes.size();)
    {
        size_t end=i+1;
        while(end<notes.size() && notes[end].start<=notes[i].start+39) ++end;
        if(end-i>=2) chords+=int(end-i);
        i=end;
    }
    return float(chords)/float(std::max(size_t(1),notes.size()));
}
Scores distribution(const Notes& notes)
{
    Scores totals{};
    float sum=0;
    for(const auto& note:notes)
    {
        const float w=strength(note);
        sum+=w;
        for(size_t k=0;k<totals.size();++k)
            totals[k]+=w*note.family[k];
    }
    for(auto& value:totals)value/=sum+tiny;
    return totals;
}
int compareFamilies(const Scores& vote, const Notes& notes)
{
    auto fit=vote;
    const auto gate=quantile(notes,[](auto& n){return n.end-n.start;});
    const auto sustain=quantile(notes,[](auto& n){return n.sustain;});
    const auto pitch=quantile(notes,[](auto& n){return n.key;});
    const auto attack=quantile(notes,[](auto& n){return n.attack;});
    const auto harmony=chordRate(notes);
    // Distinguish an articulated keyboard from a held ensemble, especially
    // on non-factory recordings. Compare the relative attack of the notes,
    // independent of the style or file name.
    if (harmony>.42f)
    {
        fit[piano]*=1.27f;
        fit[electricPiano]*=1.27f;
        fit[organ]*=1.32f;
        fit[strings]+=fit[violin]*.52f;
        fit[violin]*=.32f;
        for(auto k:{bassGuitar,uprightBass,bassSynth,lead,saxophone,reeds,flute,acid})fit[size_t(k)]*=.55f;
    }
    if (sustain<.71f && attack<51.f && pitch>47 && gate>125)
        fit[piano]*=1.38f;
    if (gate>450 && sustain>.74f && attack<51)
        fit[organ]*=1.31f;
    if (pitch<49)
    {
        fit[bassGuitar]*=1.24f;
        fit[uprightBass]*=1.24f;
        fit[bassSynth]*=1.16f;
    }
    // A steady note without a hammer decay is unlikely to come from a
    // piano. Distinguish a strong bell/reed formant from the softer attack
    // and changing spectrum of a flute or a bowed string.
    const auto confidence=*std::max_element(vote.begin(),vote.end());
    if (harmony<.18f && sustain>.86f && pitch>47 && confidence<.82f && notes.size()>=4)
    {
        const auto first=quantile(notes,[](auto& e){return e.partials[0];});
        const auto second=quantile(notes,[](auto& e){return e.partials[1];});
        const auto high=quantile(notes,[](auto& e){return e.partials[2]+e.partials[3]+e.partials[4];});
        const auto wind=quantile(notes,[](auto& e){return e.colours[8]+e.colours[10];});
        if (attack>=48.f && second>first*.66f && high<first*1.85f && wind>.32f)
            fit[flute]+=.45f;
        if (vote[piano]>.22f && sustain>.925f && gate>146 && attack<=43)
        {
            fit[piano]*=.16f;
            fit[guitar]*=.44f;
            if (high>first*1.52f)fit[saxophone]+=.41f;
            else if(high>.19f && second<first*.88f)fit[violin]+=.38f;
        }
    }
    if (harmony>.54f && vote[violin]+vote[strings]+vote[stringSynth]>.29f && sustain>.74f
        && quantile(notes,[](auto& e){return e.colours[9];},.66)>.27f)
        fit[strings]+=.39f;
    return bestIndex(fit);
}

// Aggregate independent note evidence rather than trusting any one
// velocity layer. The studio programs have their own learned detector,
// so known factory patches retain priority over broad acoustic classes.
void acousticPrior(Notes& notes, const Selection& options, bool beat)
{
    if(notes.empty())return;
    const auto primary=distribution(notes);
    const auto familiarity=*std::max_element(primary.begin(),primary.end());
    ColourEvidence sum{};
    float mass=0;
    for(const auto& e:notes)
    {
        const auto w=strength(e)*(.18f+e.clarity);
        for(size_t i=0;i<sum.size();++i)sum[i]+=w*e.colours[i];
        mass+=w;
    }
    for(auto& v:sum)v/=mass+tiny;
    const float room=cap((1.f-familiarity)*3.f,.16f,1.f);
    for(auto& e:notes)
    {
        auto& p=e.family;
        const auto alpha=(beat?.44f:1.f)*(.35f+.65f*e.clarity);
        auto vote=[&](int family,int category,float minimum,float gain)
        {
            auto support=sum[size_t(category)];
            if(support<minimum)return;
            const auto probability=(support*.77f+.23f*e.colours[size_t(category)]);
            p[size_t(family)]+=gain*probability*alpha;
        };
        vote(brass,11,.21f,1.96f);
        vote(mallets,12,.28f,1.76f);
        vote(choir,13,.38f,1.61f);
        vote(piano,0,.28f,.94f*room);
        vote(electricPiano,1,.54f,1.42f);
        vote(guitar,2,.34f,.70f*room);
        vote(organ,4,.39f,.82f*room);
        vote(flute,8,.48f,.73f*room);
        vote(flute,17,.19f,1.1f*room);
        vote(saxophone,10,.38f,.46f*room);
        vote(violin,9,.46f,.72f*room);
        if(e.key<57)
        {
            vote(uprightBass,5,.48f,1.42f);
            vote(bassGuitar,6,.61f,.72f*room);
            vote(bassSynth,7,.66f,.62f*room);
        }
        // A separated vocal may still be a sustained synth, guitar or
        // wind instrument. Require melodic evidence and avoid overpowering
        // an already well-supported instrumental part.
        if(options.stem=="vocals" && e.key>=33 && e.key<=94)
            p[choir]+=.45f*room+.52f*sum[13];
        const auto weight=std::accumulate(p.begin(),p.end(),0.f);
        for(auto& x:p)x/=std::max(tiny,weight);
    }
}

// Recognise the multi-velocity keyboard probes of the actual installed
// instruments. Pool evidence from several attacks so that a new acoustic
// recording resembling one key of a factory patch keeps its own identity.
void matchFactory(Notes& notes,bool beat)
{
    if(notes.empty())return;
    Scores family{};
    float total=0;
    for(const auto& e:notes)
    {
        const auto weight=strength(e)*(.25f+.75f*e.clarity);
        for(size_t k=0;k<family.size();++k)
            family[k]+=weight*e.factory.family[k];
        total+=weight;
    }
    for(auto& x:family)x/=total+tiny;
    const auto best=size_t(bestIndex(family));
    // The upper strings in a close-miked piano chord can match several
    // different guitar patches. A genuine program normally agrees on
    // the same sound across many keys and attack velocities.
    std::vector<float> programs(size_t(programCount()),0.f);
    for(auto& e:notes)
        for(const auto& candidate:e.factory.candidates)
            if(candidate.program>=0 && candidate.program<programCount())
                programs[size_t(candidate.program)]+=candidate.weight;
    const auto consensus=std::max_element(programs.begin(),programs.end());
    const auto consistency=*consensus/float(notes.size());
    const auto instrument=programFamily(int(consensus-programs.begin()));
    const auto original=distribution(notes);
    // Timbre and patch are separate predictions. If successive attacks
    // identify a single patch, trust the associated instrument even when
    // the coarser family head is divided between similar reeds and brass.
    if(!beat && instrument>=brass && instrument<machine && notes.size()>=3 &&
       family[size_t(instrument)]>.22f && consistency>.285f && chordRate(notes)<.32f)
    {
        const auto k=size_t(instrument);
        const float evidence=cap((consistency-.28f)*3.8f)*cap(family[k]*3.f);
        const float independent=quantile(notes,[&](auto& e){
            const auto key=e.key;
            return harmonicSimilarity(e,tone(int(consensus-programs.begin()),key));
        });
        const auto mix=.89f*evidence*cap((independent-.69f)*3.85f);
        if(mix>.18f)
        {
            for(auto& e:notes)
            {
                for(auto& value:e.family)value*=1.f-mix;
                e.family[k]+=mix;
            }
            if(mix>.45f)return;
        }
    }
    if(!beat && best==guitar && original[piano]>.18f && chordRate(notes)>.56f &&
        family[best]<.88f && consistency<.50f)return;
    if(!beat && original[best]<.19f && best<brass && consistency<.23f)return;
    const auto common=cap((family[best]-.61f)*3.12f)*std::min(1.f,float(notes.size())*.26f);
    for(auto& e:notes)
    {
        auto& f=e.factory.family;
        const auto strongest=*std::max_element(f.begin(),f.end()-1);
        const auto program=e.factory.candidates.front().weight;
        const auto local=cap((strongest-.68f)*3.25f)*cap((program-.38f)*1.92f);
        const size_t which=size_t(std::max_element(f.begin(),f.end()-1)-f.begin());
        const auto agreement=cap((family[which]-.20f)*2.4f);
        const auto fraction=(beat?.32f:.19f+.21f*agreement)*local+
                             (beat?.37f:.86f)*common*cap(f[best]*1.12f+.14f);
        const auto sum=1.f-f.back();
        if(sum<.035f || fraction<.025f)continue;
        const auto certainty=cap(fraction,0,.91f);
        for(size_t k=0;k<family.size();++k)
        {
            const auto target=.87f*f[k]/sum+.13f*((k==best?common:0.f)+(1.f-common)*f[k]/sum);
            e.family[k]+=certainty*(target-e.family[k]);
        }
    }
}

// Independent frame fit and note classification. The former can recognise
// a chord even if the first pass called an overtone a separate key. The
// latter rules out flexible patches that can approximate almost any tone.
struct Identity
{
    int family=-1, program=-1;
    float confidence=0.f;
};

Identity recognise(const Notes& notes,const Analysis& analysis,const Selection& options)
{
    if(!options.audition || options.instrument>=0 || (options.stem=="other" && !options.solo)
       || notes.size()<3)return {};
    const auto loss=comparePrograms(analysis);
    if(loss.size()!=size_t(programCount()))return {};
    const auto min=*std::min_element(loss.begin(),loss.end());
    if(min>.44f)return {};
    std::vector<float> candidates(loss.size(),0.f);
    std::array<float,pitchedFamilies+1> group{};
    float mass=0.f;
    for(const auto& note:notes)
    {
        const auto weight=.38f+.62f*note.clarity;
        for(auto v:note.factory.candidates)
            if(size_t(v.program)<loss.size())candidates[size_t(v.program)]+=weight*v.weight;
        for(size_t k=0;k<group.size();++k)
            group[k]+=weight*note.factory.family[k];
        mass+=weight;
    }
    for(auto& f:group)f/=mass;
    for(auto& p:candidates)p/=mass;
    const auto predicted=bestIndex(candidates);
    const auto type=programFamily(predicted);
    const auto familiar=candidates[size_t(predicted)];
    const auto support=type<machine ? group[size_t(type)] : 0.f;
    const float delta=loss[size_t(predicted)]-min;
    const bool recording=std::string(bank::presets[predicted].control)=="Recorded Voice";
    const auto harmony=chordRate(notes);
    const auto median=[&](auto get){return quantile(notes,get);};
    const auto hold=median([](auto& e){return e.sustain;});
    const auto attack=median([](auto& e){return e.attack;});
    const auto toneHeight=median([](auto& e){return e.key;});
    // Require the same program over independent attacks and a low
    // residual across the performance, including held and quiet notes.
    if(recording && support>.235f && familiar>.18f && delta<.036f)
    {
        const auto salience=familiar+.46f*support-2.1f*delta;
        if(salience>.319f && (harmony>.34f || familiar>.30f || delta<.006f))
            return {type,predicted,cap(.60f+.39f*salience,.60f,.95f)};
    }
    if(familiar>.46f && support>.57f && delta<.023f && min<.31f &&
       (harmony<.34f || support>.80f))
        return {type,predicted,.78f};
    if(type==harp && familiar>.16f && delta<.002f && support>.09f && min<.225f)
        return {type,predicted,.77f};
    if(familiar>.37f || (group.back()<.24f && *std::max_element(group.begin(),group.end()-1)>.48f))
        return {};

    // A new recording needn't share a microphone or a waveform with the
    // factory voices. Use the observed playing response to resolve ties.
    auto closest=[&](int family)
    {
        int best=-1;
        for(size_t j=0;j<loss.size();++j)
            if(programFamily(int(j))==family && (best<0 || loss[j]<loss[size_t(best)]))best=int(j);
        return best;
    };
    const auto high=median([](auto& e){return e.partials[2]+e.partials[3]+e.partials[4];});
    const auto low=median([](auto& e){return e.partials[0];});
    const auto even=median([](auto& e){return e.partials[1];});
    const auto stringsVote=quantile(notes,[](auto& e){return e.colours[9];},.65);
    const auto breath=median([](auto& e){return e.colours[10];});
    const auto third=median([](auto& e){return e.partials[2];});
    const auto fourth=median([](auto& e){return e.partials[3];});
    const auto upper=median([](auto& e){return e.partials[5]+e.partials[7];});
    const auto movement=median([](auto& e){return e.beating;});
    const auto decay=median([](auto& e){return e.decay;});
    const auto confidence=distribution(notes);
    const auto sustained=hold>.86f && toneHeight>47.f;
    if(toneHeight<48.f && stringsVote>.56f && group.back()>.35f)
    {
        const auto section=hold>.82f ? uprightBass : strings;
        return {section,closest(section),.73f};
    }
    // Articulation across the line disambiguates a low bowed instrument
    // from a bass oscillator and ensemble strings from a static pad.
    if(toneHeight<49.f && group.back()>.48f && hold>.89f && movement>.18f &&
       high>.66f && attack>=32.f && decay<.23f)
        return {strings,closest(strings),.67f};
    // A moving vowel has broad, strong lower formants and a soft top.
    // Straight reed ranks retain a much brighter, unusually stable comb.
    if(sustained && movement>.38f && attack>=43.f && third>.27f && even>.35f &&
       fourth<third*.33f && upper<.19f && decay<.16f)
        return {choir,closest(choir),.68f};
    if(harmony>.44f && attack>=18.f && hold>.74f && decay<.08f && movement>.10f &&
       confidence[stringSynth]+confidence[violin]+confidence[strings]>.17f &&
       (stringsVote>.08f || confidence[stringSynth]>.16f))
        return {strings,closest(strings),.64f};
    if(sustained && movement<.16f && fourth>.26f && upper>.45f && attack<=40.f &&
       decay<.23f && (harmony>.45f || even>low*.80f))
        return {organ,closest(organ),.69f};
    if(harmony>.58f && type==mallets && familiar>.14f && low>.62f && fourth>.21f &&
       third<fourth*.54f && movement<.25f)
        return {mallets,predicted,.63f};
    if(harmony<.28f && group.back()>.28f && sustained)
    {
        const auto reed=closest(reeds);
        const auto horn=closest(brass);
        if(loss[size_t(reed)]<min+.012f && ((breath>.31f && (attack<54.f || high>1.f || low<.5f)) ||
           (even<low*.28f && high>low*.60f && attack<54.f)))
            return {reeds,reed,.74f};
        if(loss[size_t(horn)]<min+.004f && high>.68f && even>low*.60f && attack<58.f && breath<.25f)
            return {brass,horn,.75f};
    }
    const auto picked=closest(harp);
    if(toneHeight>53.f && hold<.80f && attack<=40.f && loss[size_t(picked)]<=min+.002f &&
       low>.92f && fourth<.077f &&
       median([](auto& e){return e.colours[2]+e.colours[3];})>.43f)
        return {harp,picked,.68f};
    return {};
}

// Recheck strongly identified sounds with their measured attack and
// sustain over time. The decision applies only to convincing regions of
// one performance. Preserve the first pass elsewhere.
void recoverArticulation(Notes& notes,const Identity& identity,const Analysis& signal)
{
    using namespace phrasing;
    if(identity.program<0 || identity.confidence<.61f || notes.size()<4)return;
    const int family=identity.family;
    const auto& program=bank::presets[identity.program];
    const bool recorded=std::string(program.control)=="Recorded Voice";
    const bool octave=family==harp && program.index==3;
    if(!recorded && !octave)return;
    const bool held=(family==strings || family==organ) &&
                     quantile(notes,[](auto& n){return n.sustain;})>.75f;
    const bool bass=isBass(family) || (family==strings || family==brass) &&
        quantile(notes,[](auto& n){return n.key;})<51;
    const bool chord=chordRate(notes)>.26f && !bass && !octave;
    if(!chord && !bass && !octave)return;
    // A broken chord has an independent rhythm in each hand. Use the
    // dictionary to challenge overtones without imposing a common gate.
    int staggered=0;
    for(size_t i=1;i<notes.size();++i)
    {
        const int d=notes[i].start-notes[i-1].start;
        if(d>24 && d<109 && notes[i-1].end>notes[i].start+97)++staggered;
    }
    const bool rolling=chord && !held && staggered>=std::max(2,int(notes.size()/19));
    auto env=amplitude(signal);
    const auto attacks=phrasing::attacks(signal,env,held && !bass);
    if(attacks.size()<2 || attacks.size()>notes.size()*2 || attacks.size()>2400)return;
    if(held && !bass && attacks.size()*1.5f>notes.size())return;
    Decoder decoder(identity.program);
    Notes corrected;
    int applied=0;
    const int length=int(env.size());
    const auto startAt=[&](int ms){
        return std::lower_bound(notes.begin(),notes.end(),ms,[](auto& e,int t){return e.start<t;});
    };
    size_t saved=0;
    for(size_t i=0;i<attacks.size();++i)
    {
        const auto current=attacks[i].frame;
        const auto next=i+1<attacks.size()?attacks[i+1].frame:length;
        const int lag=std::min(78,(next-current)*6);
        auto begin=startAt(std::max(0,current*20-lag)),after=startAt(next*20-lag);
        if(after==notes.end() || i+1==attacks.size())after=notes.end();
        if(next-current<6 || (begin==after && !bass))continue;
        int first=current;
        if(begin<after && std::abs(begin->start-current*20)<93)first=(begin->start+10)/20;
        Fit best;
        const int pre=held || bass ? 6:3;
        const int stop=std::min(next-1,current+47);
        for(int t=std::max(0,current-pre);t<std::min(next-4,current+4);++t)
        {
            auto fit=decoder.fit(signal,t,stop,bass || octave?.42f:held?.234f:.288f,bass || octave?3:7);
            if(fit.notes.empty())continue;
            fit.cost+=.004f*std::abs(t-first)+.0009f*std::abs(t-current);
            if(fit.cost<best.cost)best=std::move(fit);
        }
        if(best.cost>(held?.286f:.205f) || best.notes.empty())continue;
        if((bass || octave) && best.notes.size()>1)
        {
            auto loud=std::max_element(best.notes.begin(),best.notes.end(),[](auto& a,auto& b){return a.level<b.level;});
            best.notes={*loud};
        }
        if(!bass && !octave && best.notes.size()==1 && after-begin>=3 && best.cost>.06f)continue;
        const size_t from=size_t(begin-notes.begin());
        const size_t to=size_t(after-notes.begin());
        if(from<saved)continue;
        // Restrict octave substitutions to plausible keys in the same register.
        if(begin!=after)
        {
            const auto near=[&](int key){
                return std::any_of(begin,after,[&](auto& n){return std::abs(n.key-key)<=15;});
            };
            if(std::any_of(best.notes.begin(),best.notes.end(),[&](auto& n){return !near(n.key);}))continue;
        }
        if(chord && !held && best.cost>.108f && std::abs(int(best.notes.size())-int(to-from))<2)continue;
        if(chord && !held && std::any_of(begin,after,[&](auto& n){
            return n.start>current*20+99 && n.confidence>.7f && n.onset>.55f;
        }))continue;

        if(rolling)
        {
            // Do not turn a previous chord's tail into a fresh attack.
            // Preserve a strong, independently played key that an
            // aligned block-chord template could not explain.
            std::erase_if(best.notes,[&](auto& sound){
                return std::none_of(begin,after,[&](auto& n){
                    return n.key==sound.key ||
                           (n.key==sound.key+12 && sound.level>.52f && n.confidence<.91f);
                });
            });
            const auto paired=[&](int key){
                return std::any_of(best.notes.begin(),best.notes.end(),[&](auto& s){return s.key==key;});
            };
            for(auto it=begin;it!=after;++it)
            {
                if(it->confidence<.78f || paired(it->key))continue;
                const bool partial=std::any_of(begin,after,[&](auto& n){
                    const auto gap=it->key-n.key;
                    return n.confidence>.70f && (gap==12 || gap==19 || gap==24 || gap==28 || gap==31)
                        && paired(n.key) && (it->confidence<n.confidence+.015f || n.key<48);
                });
                if(!partial || it->confidence>.955f)
                    best.notes.push_back({it->key,cap(it->level/std::max(.001f,best.level),.18f,.88f)});
            }
            if(best.notes.empty())continue;
        }

        corrected.insert(corrected.end(),notes.begin()+saved,notes.begin()+from);
        saved=to;
        ++applied;
        int end=next*20-8;
        const int start=best.position*20;
        const auto peak=*std::max_element(env.begin()+best.position,env.begin()+next);
        for(int j=next-2;j>best.position+(next-best.position)/2;--j)
            if(env[size_t(j)]<peak*(held?.31f:.16f))end=20*j;
        std::vector<int> gates;
        for(auto p=begin;p!=after;++p)
            if(p->end>start+86 && p->end<next*20+125)gates.push_back(p->end);
        if(!gates.empty())
        {
            auto median=int(quantile(gates,[](int e){return e;},held?.74f:.50f));
            if(median>=start+(next-best.position)*(held?11:5))end=std::min(next*20-6,median);
        }
        for(auto& sound:best.notes)
        {
            auto matched=after;
            for(auto p=begin;p!=after;++p)
                if(p->key==sound.key && std::abs(p->start-start)<114 &&
                  (matched==after || std::abs(p->start-start)<std::abs(matched->start-start)))matched=p;
            Played e;
            if(matched!=after)e=*matched;
            else if(begin!=after)e=*begin;
            else if(!notes.empty())e=notes[std::min(from,notes.size()-1)];
            if(matched==after)
            {
                e.key=sound.key;
                e.tuning=0;
                e.votes.fill(0);
                const auto& spectrum=tone(identity.program,e.key);
                for(size_t h=0;h<e.partials.size();++h)e.partials[h]=spectrum.harmonics[h]/255.f;
                e.factory={};
                e.ensemble={};
                e.factory.candidates.front()={identity.program,.8f};
                e.factory.family[size_t(family)]=.86f;
                e.additional={};
            }
            e.family.fill(0.f);e.family[size_t(family)]=identity.confidence;
            e.start=matched!=after && std::abs(e.start-start)<(rolling?112:33)?e.start:start;
            e.end=std::max(e.start+46,rolling && matched!=after?matched->end:end);
            if(!rolling || matched==after)
            {
                e.strength=cap(.50f+sound.level*.45f);
                e.level=std::max(.0005f,best.level*sound.level);
            }
            e.confidence=cap(1.f-.90f*best.cost,.57f,.98f);
            e.onset=std::max(e.onset,e.confidence);
            corrected.push_back(std::move(e));
        }
    }
    if(applied*3<int(attacks.size()) && !rolling)return;
    corrected.insert(corrected.end(),notes.begin()+saved,notes.end());
    if(corrected.size()<notes.size()/6)return;
    std::stable_sort(corrected.begin(),corrected.end(),[](auto& a,auto& b){return a.start<b.start;});
    notes=std::move(corrected);
}

// Integrate evidence from notes played over other instruments. Agreement
// across a phrase matters more than any single confident prediction. A
// second, compact concentration of attacks at a distinct pan position can
// invalidate a very persuasive single-preset explanation of the mix.
struct Ensemble
{
    struct Role
    {
        std::vector<float> points;
        float pan=0,blur=0,mass=0,trust=0,local=0;
        int attacks=0,previous=-1000;
        bool distinct=false;
    };
    std::array<Role,pitchedFamilies> voices{};
    bool spatial=false;
    explicit Ensemble(const Notes& notes)
    {
        for(const auto& e:notes)
        {
            const auto& v=e.ensemble.family;
            for(size_t k=0;k<voices.size();++k)
            {
                auto& r=voices[k];
                r.mass+=v[k]*std::sqrt(v[k]);
                if(v[k]<.34f || e.confidence<.52f)continue;
                r.points.push_back(position(e));
                r.local+=e.family[k];
                if(e.start-r.previous>83){++r.attacks;r.previous=e.start;}
            }
        }
        float peak=0;
        for(auto& r:voices)
        {
            if(r.points.size()<2)continue;
            r.pan=quantile(r.points,[](float v){return v;});
            for(auto v:r.points)r.blur+=std::abs(v-r.pan);
            r.blur/=float(r.points.size());
            r.local/=float(r.points.size());
            r.trust=cap((r.mass-.7f)/3.6f)*cap(float(r.attacks)*.29f);
            peak=std::max(peak,r.mass);
        }
        const auto coherent=[&](const Role& r){
            return r.attacks>=3 && r.mass>std::max(2.28f,peak*.106f) && r.blur<.081f;
        };
        for(auto& r:voices)
            if(coherent(r))
                for(auto& q:voices)
                    if(coherent(q) && std::abs(r.pan-q.pan)>.153f+1.16f*(r.blur+q.blur))
                        spatial=r.distinct=q.distinct=true;
        // A stereo sample may place a fundamental and a harmonic at
        // different positions. Repeated, synchronous octave pairs alone
        // are not enough to establish a second player.
        if(spatial)
        {
            int discrete=0,octaves=0;
            for(size_t j=1;j<notes.size();++j)
            {
                const auto& e=notes[j];
                bool paired=false;
                for(size_t i=j;i>0 && notes[i-1].start>=e.start-47;--i)
                {
                    const auto gap=std::abs(e.key-notes[i-1].key);
                    if(gap==12 || gap==19 || gap==24){paired=true;break;}
                }
                if(paired)++octaves;
                else if(notes[j-1].end>e.start+59)++discrete;
            }
            if(octaves>=4 && discrete*4<octaves)spatial=false;
        }
    }
    static float position(const Played& n){return .82f*n.pan+.18f*n.ensemble.pan;}
    void assign(Notes& notes,const Selection& opts,bool beat) const
    {
        const bool layered=(spatial || beat || opts.stem=="other") && !opts.solo;
        if(opts.instrument>=0 || (!layered && opts.stem.empty()))return;
        for(auto& e:notes)
        {
            const auto& obs=e.ensemble;
            const float at=position(e);
            const auto best=size_t(bestIndex(obs.family));
            if(best>=voices.size())continue;
            const auto& candidate=voices[best];
            const float certain=obs.family[best],prior=e.family[best];
            const auto amount=layered?
                cap(.24f+.46f*candidate.trust+.14f*prior)*cap(.36f+1.32f*certain):
                cap(.12f+.29f*candidate.trust)*cap((certain-.12f)*1.33f);
            if(amount<.015f)continue;
            Scores weights{};
            float total=0;
            for(size_t k=0;k<voices.size();++k)
            {
                const auto& v=voices[k];
                // Repeated chords and ghost harmonics at a single pan
                // position must not displace a separately located voice.
                const auto difference=std::abs(at-v.pan);
                const auto same=1.f/(1.f+square(difference/(.072f+v.blur)));
                const float support=layered?.35f+v.trust+.43f*v.local:1.f;
                const float stereo=v.distinct && layered?(.13f+1.1f*same):1.f;
                const float value=obs.family[k]*(.78f+.22f*e.family[k]);
                weights[k]=value*support*stereo;
                if(v.distinct && layered)
                    weights[k]+=.075f*same*v.trust*(.35f+e.family[k])*support;
                total+=weights[k];
            }
            if(total>.014f)
                for(size_t k=0;k<weights.size();++k)
                    e.family[k]+=amount*(weights[k]/total-e.family[k]);
        }
    }
};

// Use independent spectral masks as evidence, without forcing every weak
// partial into its own track. Resolve related synth families against the
// original program votes and leave strongly recognised patches alone.
void sourcePrior(Notes& notes,const Selection& options)
{
    if(!options.sources || options.sources->frames.empty() || notes.empty())return;
    const auto& map=*options.sources;
    for(auto& e:notes)
    {
        auto evidence=attribution(e,map);
        e.touch=touch::estimate(e,map);
        evidence.back()=0;
        if(options.stem=="other" && options.separateBass)
        {
            evidence[bassSynth]*=.36f;
            evidence[bassGuitar]*=.36f;
        }
        SourceBalance sums{};
        for(int k=0;k<pitchedFamilies;++k)
            sums[size_t(sourceGroup(k))]+=.022f+e.family[size_t(k)];
        float probability=0;
        const auto strongest=*std::max_element(evidence.begin(),evidence.end());
        if(strongest<.15f)continue;
        for(size_t group=0;group<evidence.size();++group)
        {
            auto& v=evidence[group];
            const float prior=cap(1.4f*map.presence[group]+.79f*std::sqrt(map.activity[group]));
            v=v*v*(.33f+.67f*prior);
            probability+=v;
        }
        const auto trust=cap((strongest-.13f)*1.48f,0.f,.66f);
        const auto certain=*std::max_element(e.family.begin(),e.family.end());
        const auto influence=trust*cap((1.f-certain)*3.6f,.14f,1.f);
        for(size_t k=0;k<e.family.size();++k)
        {
            const auto group=size_t(sourceGroup(int(k)));
            const auto fraction=(.022f+e.family[k])/sums[group];
            const auto coarse=fraction*evidence[group]/(probability+tiny);
            const auto detail=e.touch.identity[k];
            const float combined=coarse+.42f*e.touch.weight*(detail-coarse);
            e.family[k]+=influence*(combined-e.family[k]);
        }
    }
}

// Foldback in a tonewheel organ can change its octave balance sharply
// between the manuals. A held vowel also has strong, correlated formants.
// Look for the same register split over successive block chords before
// treating these peaks as contributions of a single played key.
void voiceChords(Notes& notes,int family,const Signal& sound,const Analysis& analysis)
{
    if((family!=organ && family!=choir) || notes.size()<12 || analysis.spectrum.empty())return;
    // Leave an already resolved drawbar combination alone.
    if(family==organ && quantile(notes,[](auto& n){return n.family[organ];})>.76f)return;
    if(quantile(notes,[](const auto& n){return n.sustain;})<.70f ||
       quantile(notes,[&](const auto& n){return n.factory.family[size_t(family)];})>.54f)return;
    struct Attack
    {
        int start=0,end=0;
        size_t first=0,last=0;
        registration::Peaks peaks{};
    };
    std::vector<Attack> phrases;
    std::vector<float> energy;
    for(auto& s:analysis.spectrum)energy.push_back(s.rms+.42f*s.side);
    const auto bin=[&](int ms){return size_t(std::clamp(ms/20,0,int(energy.size())-1));};
    int joint=0;
    for(size_t i=0;i<notes.size();)
    {
        size_t j=i+1;
        while(j<notes.size() && notes[j].start<notes[i].start+114)++j;
        const int start=notes[(i+j-1)/2].start;
        std::vector<int> ends;
        for(size_t n=i;n<j;++n)ends.push_back(notes[n].end);
        const int end=int(quantile(ends,[](int t){return t;},.92));
        if(j>=i+2 && end-start>256)
        {
            bool attack=true;
            if(!phrases.empty())
            {
                const auto lo=bin(start-124),centre=bin(start),hi=bin(start+140);
                const auto quiet=*std::min_element(energy.begin()+lo,energy.begin()+centre+1);
                const auto peak=*std::max_element(energy.begin()+centre,energy.begin()+hi+1);
                // Do not turn a temporary beat between close oscillators
                // or a change of vowel into another chord attack.
                auto& prev=phrases.back();
                attack=start-prev.start>=259 && (start>prev.end+65 || quiet<.41f*peak);
                if(!attack)
                {
                    prev.last=j;
                    prev.end=std::max(prev.end,end);
                }
            }
            if(attack)phrases.push_back({start,end,i,j,{}});
            joint+=int(j-i);
        }
        i=j;
    }
    if(phrases.size()<4 || phrases.size()>1400 || joint<int(.58f*notes.size()))return;
    for(size_t k=0;k<phrases.size();++k)
    {
        auto& c=phrases[k];
        const size_t limit=k+1<phrases.size()?phrases[k+1].first:notes.size();
        while(c.last<limit && notes[c.last].start<=c.end+15)
        {
            c.end=std::max(c.end,notes[c.last].end);
            ++c.last;
        }
        if(k+1<phrases.size())c.end=std::min(c.end,phrases[k+1].start-9);
        auto p=sustainedPeaks(sound,c.start+47,c.end-12);
        for(size_t j=1;j+1<p.size();++j)
            if(p[j]>.39f*std::max(p[j-1],p[j+1]))c.peaks[j]=p[j];
    }
    const int model=family==choir?11:9;
    int split=0;
    float best=1.f;
    for(int key:{48,52,55,59,62,66,70})
    {
        float sum=0;
        int n=0;
        for(size_t j=0;j<phrases.size();j+=std::max(size_t(1),phrases.size()/42))
        {
            sum+=registration::solve(phrases[j].peaks,model,key).error;
            ++n;
        }
        if(sum/n<best){best=sum/n;split=key;}
    }
    if(!split || best>(family==choir?.38f:.393f))return;
    if(family==organ)
    {
        float alternative=0;
        int count=0;
        for(size_t j=0;j<phrases.size();j+=std::max(size_t(1),phrases.size()/42))
        {
            alternative+=registration::solve(phrases[j].peaks,1).error;
            ++count;
        }
        if(alternative/count<best+.012f)return;
    }
    Notes replacement;
    size_t previous=0;
    int changed=0;
    for(auto& chord:phrases)
    {
        const auto fit=registration::solve(chord.peaks,model,split);
        if(fit.error>.56f || fit.keys.size()<2 || fit.keys.size()>8)continue;
        auto begin=notes.begin()+chord.first,last=notes.begin()+chord.last;
        const auto loud=std::max_element(begin,last,[](auto& l,auto& r){return l.level<r.level;});
        auto top=std::max_element(fit.keys.begin(),fit.keys.end(),[](auto& l,auto& r){return l.second<r.second;})->second;
        replacement.insert(replacement.end(),notes.begin()+previous,begin);
        ++changed;
        previous=chord.last;
        for(auto [key,level]:fit.keys)
        {
            auto found=std::find_if(begin,last,[&](auto& e){return e.key==key;});
            Played e=found==last?*loud:*found;
            if(found==last)
            {
                e.key=key;
                e.tuning=0;
                e.votes={};
                e.level=loud->level*cap(level/top,.34f,1.f);
                e.timbre=classify(analysis,key,chord.start,chord.end,e.colours,e.factory);
                e.ensemble=inContext(analysis,key,chord.start,chord.end);
            }
            if(found==last || std::abs(e.start-chord.start)>78)e.start=chord.start;
            if(found==last || e.end<e.start+.70f*(chord.end-chord.start))e.end=chord.end;
            e.confidence=cap(1.f-.71f*fit.error,.55f,.98f);
            replacement.push_back(e);
        }
    }
    if(changed<.72f*phrases.size())return;
    replacement.insert(replacement.end(),notes.begin()+previous,notes.end());
    std::stable_sort(replacement.begin(),replacement.end(),[](auto& a,auto& b){return a.start<b.start;});
    notes=std::move(replacement);
}

// A bassoon, horn or cello may radiate most of its power at the second
// or third harmonic. A genuine lower fundamental repeats in full only
// after its own period. Test both competing note lengths on the same
// samples before choosing the brighter one.
static bool completePeriod(const Signal& signal,int key,int upper,int start,int stop)
{
    if(stop-start<69 || key<25 || key>85)return false;
    const auto period=[](int k){return rate/440.*std::exp2((69.-k)/12.);};
    const int n=int(signal.mid.size());
    const auto longer=period(key),shorter=period(upper);
    const int first=start*16+64,last=std::min({n,stop*16,start*16+6240});
    const int end=last-int(std::ceil(1.04*longer))-2;
    if(end-first<std::max(330.,2.05*longer))return false;
    auto similarity=[&](double length)
    {
        float best=0;
        for(int k=-4;k<=4;++k)
        {
            const double lag=length*(1.+k*.0075);
            const int offset=int(lag);
            const float q=float(lag-offset);
            double aa=0,ab=0,bb=0;
            for(int j=first;j<end;++j)
            {
                const float x=signal.mid[size_t(j)];
                const auto i=size_t(j+offset);
                const float y=signal.mid[i]+q*(signal.mid[i+1]-signal.mid[i]);
                aa+=x*x;ab+=x*y;bb+=y*y;
            }
            best=std::max(best,float(ab/std::sqrt(aa*bb+1.e-14)));
        }
        return best;
    };
    const auto full=similarity(longer);
    return full>.82f && full>similarity(shorter)+.026f;
}

// Classify an ensemble jointly. A single sound can win across several
// octaves and chord inversions. Independent sections receive their own
// tracks only when there is repeated evidence for the additional voice.
std::vector<Line> allocate(Notes& notes, const Selection& options, const Line* kit, const Signal& signal,
                           const Analysis& analysis)
{
    std::vector<Line> groups;
    const bool beat=kit!=nullptr;
    if (notes.empty() || options.drumsOnly || options.instrument>=machine)
        return groups;
    scoreNotes(notes);
    const auto primary=distribution(notes);
    const auto familiarity=*std::max_element(primary.begin(),primary.end());
    for (auto& e:notes)
    {
        // The note classifier uses detail across the entire sound. Trust
        // the separation model more in a busy mix or on a familiar patch.
        const float reliability=cap(.37f+.85f*e.clarity);
        const float blend=(beat?.31f:.78f)*reliability*cap((1.f-familiarity)*3.7f,.16f,1.f)
                         *cap((1.f-e.timbre.back())*1.8f);
        const auto total=std::accumulate(e.timbre.begin(),e.timbre.end()-1,0.f);
        if (total>.025f)
            for (size_t k=0;k<detectedFamilies;++k)
                e.family[k]+=blend*(e.timbre[k]/total-e.family[k]);
    }
    acousticPrior(notes,options,beat);
    const Ensemble ensemble(notes);
    const bool spatial=ensemble.spatial && !options.solo && options.harmony && options.instrument<0;
    matchFactory(notes,beat || spatial);
    ensemble.assign(notes,options,beat);
    sourcePrior(notes,options);
    auto identity=beat || spatial?Identity{}:recognise(notes,analysis,options);
    if(options.requested.program<0 && notes.size()>=3 && !analysis.colour.empty())
    {
        for(auto& e:notes)
            if(!e.proposal)e.player=hearPlayer(analysis,e.key,e.start,e.end);
        const players::Profile heard(notes);
        if(options.instrument<0 && (identity.family<0 || identity.confidence<.78f))
        {
            auto voice=heard.candidate();
            if(options.field && heard.size>=5 && heard.known<.63f && heard.score[brass]>.49f &&
               heard.score[brass]>heard.score[strings]+heard.score[violin]+.30f)
                voice=brass;
            // A low electric guitar part can sit below the open E of a
            // six-string. Keep the measured pick and pickup response
            // when there is little evidence of an actual bass player.
            const bool lowGuitar=options.field && heard.size>=5 && heard.known<.52f &&
                heard.centre>=39.f && heard.centre<48.f && heard.polyphony<.24f &&
                heard.score[guitar]>.37f && heard.score[guitar]>heard.score[bassGuitar]+.21f &&
                heard.score[guitar]>heard.score[strings]+heard.score[violin]+.21f;
            if(lowGuitar)voice=guitar;
            // A block of chords can have the formant of a horn when the
            // separation has removed some higher partials. Simultaneous
            // key strikes and the player's response also have a vote.
            const bool keyboard=options.field && heard.size>=10 && heard.polyphony>.32f &&
                heard.known<.57f && heard.score[piano]>.156f &&
                heard.score[piano]+heard.score[electricPiano]>.28f &&
                heard.score[piano]+heard.score[electricPiano]>heard.score[brass]+.04f &&
                heard.score[organ]+heard.score[strings]<.28f &&
                quantile(notes,[](auto& n){return n.attack;})<57.f;
            if(keyboard)voice=heard.score[piano]>.82f*heard.score[electricPiano]?piano:electricPiano;
            if(!beat && voice>=0 && (options.stem.empty() || options.solo) &&
               (identity.family<0 || (voice!=identity.family && (lowGuitar || keyboard ||
               heard.score[size_t(voice)]>(options.field?.48f:.56f)))))
                identity={voice,-1,.74f};
            if(identity.family<0)players::apply(notes,heard,beat || spatial);
        }
    }
    recoverArticulation(notes,identity,analysis);
    if(identity.family>=0)
        for(auto& note:notes)
        {
            for(auto& f:note.family)f*=1.f-identity.confidence;
            note.family[size_t(identity.family)]+=identity.confidence;
        }
    if(kit)stylePrior(notes,rhythm(*kit,options.bpm),options.bpm);
    // Separation is evidence of a role, not an instrument label. In
    // particular, keys may land in "other" and a synth in "piano".
    for(auto& e:notes)
    {
        if(options.stem.empty())break;
        auto& p=e.family;
        auto boost=[&](int family,float weight){
            p[size_t(family)]+=weight*(.02f+p[size_t(family)]);
        };
        if(options.stem=="bass" && e.key<60)
        {
            boost(bassGuitar,2.6f);
            boost(uprightBass,2.6f-2.25f*options.dance);
            boost(bassSynth,2.6f+3.1f*options.dance);
            boost(acid,1.65f+1.6f*options.dance);
        }
        else if(options.stem=="piano")
        {
            boost(piano,.63f);
            boost(electricPiano,.63f);
        }
        else if(options.stem=="guitar")boost(guitar,1.12f);
        else if(options.stem=="vocals")
        {
            boost(lead,.85f);
            boost(virus,1.f);
            boost(flute,.46f);
        }
        const auto sum=std::accumulate(p.begin(),p.end(),0.f);
        for(auto& x:p)x/=sum+tiny;
    }
    const auto totals=distribution(notes);
    int first=options.instrument>=0 ? options.instrument :
              identity.family>=0 ? identity.family : compareFamilies(totals,notes);
    if(options.stem=="bass" && options.instrument<0 &&
       quantile(notes,[](auto& n){return n.key;},.45)<57)
    {
        first=totals[bassGuitar]>=totals[bassSynth] ? bassGuitar : bassSynth;
        if(totals[uprightBass]>totals[size_t(first)])first=uprightBass;
        if(totals[acid]>totals[size_t(first)])first=acid;
    }
    const float harmony=chordRate(notes);
    const float span=quantile(notes,[](auto& e){return e.pan;},.91)-quantile(notes,[](auto& e){return e.pan;},.09);
    Scores distinct{};
    std::array<int,pitchedFamilies> strong{};
    std::array<float,pitchedFamilies> meanKey{},meanPan{},meanDuration{};
    for(const auto& e:notes)
    {
        const auto best=size_t(bestIndex(e.family));
        const auto prob=e.family[best];
        if (prob>.36f && e.confidence>.54f)
        {
            strong[best]++;
            distinct[best]+=prob;
            meanKey[best]+=prob*float(e.key);
            meanPan[best]+=prob*e.pan;
            meanDuration[best]+=prob*float(e.end-e.start);
        }
    }
    for(size_t k=0;k<strong.size();++k)
    {
        meanKey[k]/=distinct[k]+tiny;
        meanPan[k]/=distinct[k]+tiny;
        meanDuration[k]/=distinct[k]+tiny;
    }
    std::vector<int> selected{first};
    const auto dominant=size_t(first);
    size_t overlaps=0;
    int until=0;
    for(const auto& e:notes)
    {
        if (until>e.start+73)++overlaps;
        until=std::max(until,e.end);
    }
    const bool oneVoice=!beat && overlaps<=notes.size()/10 && span<.18f && harmony<.12f;
    // A reverberant piano has a broad, lingering high register. Require
    // a separate attack signature before creating a string section.
    const auto rise=quantile(notes,[](auto& e){return e.attack;},.68);
    const auto held=quantile(notes,[](auto& e){return e.sustain;},.63);
    // A bass part can be divided between electric and upright timbres,
    // even when the lower register as a whole is unambiguous. Let the
    // stereo estimate corroborate each independently sounding register.
    std::array<int,maskGroups> player{};
    player.fill(-1);
    int present=0;
    if(options.sources && !beat && !options.solo && options.instrument<0 && notes.size()>=10)
    {
        const auto& scene=*options.sources;
        const auto colour=touch::context(scene);
        for(size_t role=0;role<maskGroups-1;++role)
        {
            if(scene.power[role]<.034f || scene.activity[role]<.038f || scene.presence[role]<.19f)continue;
            if(colour[role]<.057f && scene.presence[role]<.31f)continue;
            int strikes=0;
            float best=0;
            for(size_t voice=0;voice<totals.size();++voice)
            {
                if(size_t(sourceGroup(int(voice)))!=role)continue;
                strikes+=strong[voice];
                const float rating=totals[voice]+distinct[voice]/float(notes.size());
                if(rating>best){best=rating;player[role]=int(voice);}
            }
            if(strikes<3)player[role]=-1;
            if(player[role]>=0)++present;
        }
    }
    const bool struckKeys=!beat && (first==piano || first==electricPiano) && rise<43.f && held<.69f &&
                           totals[strings]<.30f && totals[violin]<.18f &&
                           totals[bassGuitar]+totals[bassSynth]+totals[uprightBass]<.13f;
    const bool simple=options.solo || options.instrument>=0 || oneVoice || (struckKeys && !spatial && present<2) ||
                      notes.size()<4 || identity.family>=0;
    if (!simple)
    {
        std::array<int,pitchedFamilies> order{};
        std::iota(order.begin(),order.end(),0);
        std::stable_sort(order.begin(),order.end(),[&](int a,int b){
            return totals[size_t(a)]>totals[size_t(b)];
        });
        for(int id:order)
        {
            const auto k=size_t(id);
            const bool audible=present>=2 && player[size_t(sourceGroup(id))]==id && sourceGroup(id)!=sourceGroup(first);
            if(id==first || strong[k]<std::max(2,int(notes.size()/85)))continue;
            const float separation=std::abs(meanPan[k]-meanPan[dominant]);
            const float pitch=std::abs(meanKey[k]-meanKey[dominant]);
            const auto duration=std::abs(std::log2((meanDuration[k]+60.f)/(meanDuration[dominant]+60.f)));
            const bool independent=separation>.155f || pitch>13.f || duration>1.26f;
            const bool located=(spatial && ensemble.voices[k].distinct) || (audible && (independent || span>.14f));
            const bool convincing=(distinct[k]>.48f*strong[k] && independent) || located;
            const float share=distinct[k]/float(notes.size());
            if (!beat && harmony>.69f && span<.20f && !convincing)continue;
            if (!beat && totals[dominant]>.56f && !convincing && share<.19f)continue;
            if (!located && share<(beat ? .016f : (convincing ? .043f : .129f)) && totals[k]<(beat?.095f:.19f))continue;
            if (!beat && !independent && !located && share<.18f)continue;
            if (totals[k]<(beat?.037f:.064f) && !convincing)continue;
            selected.push_back(id);
            if (selected.size()>=8)break;
        }
    }
    groups.resize(selected.size());
    for(size_t j=0;j<groups.size();++j)groups[j].family=selected[j];
    for(auto& note:notes)
    {
        size_t chosen=0;
        float best=-1.e4f;
        for(size_t j=0;j<selected.size();++j)
        {
            const auto k=size_t(selected[j]);
            float value=std::log(.014f+note.family[k])+.24f*std::log(.025f+totals[k]);
            if (spatial && ensemble.voices[k].distinct)
            {
                const auto& r=ensemble.voices[k];
                const float delta=std::abs(Ensemble::position(note)-r.pan);
                value+=1.25f-std::min(3.2f,delta/(.064f+r.blur));
            }
            if (strong[k]>1)
            {
                value-=std::min(1.3f,std::abs(float(note.key)-meanKey[k])*.059f);
                value-=std::min(.92f,std::abs(note.pan-meanPan[k])*3.5f);
                value-=std::min(.77f,.38f*std::abs(std::log2((float(note.end-note.start)+80.f)/(meanDuration[k]+80.f))));
            }
            if (!groups[j].notes.empty())
            {
                const auto& prev=groups[j].notes.back();
                const int gap=note.start-prev.end;
                if (gap>=-44 && gap<240 && std::abs(note.key-prev.key)<8) value+=.31f;
                if (std::abs(note.start-prev.start)<28 && std::abs(note.end-prev.end)<92) value+=.31f;
            }
            if (value>best)
            {
                best=value;
                chosen=j;
            }
        }
        groups[chosen].notes.push_back(std::move(note));
    }
    std::erase_if(groups,[](auto& g){return g.notes.empty();});
    for(auto& group:groups)
    {
        auto& line=group.notes;
        // Suppress simultaneous partials in a substantially monophonic
        // phrase, without discarding independent held notes in a chord.
        const auto poly=chordRate(line);
        const bool mono=group.family==flute || group.family==saxophone || group.family==reeds ||
                        group.family==bassGuitar || group.family==uprightBass
                        || group.family==acid || group.family==violin || group.family==lead;
        if (poly<.35f || mono || !options.harmony)
        {
            Notes sequence;
            for(auto& e:line)
            {
                if(!sequence.empty())
                {
                    auto& prev=sequence.back();
                    const int lag=e.start-prev.start;
                    const auto diff=std::abs(prev.key-e.key);
                    if (e.start<prev.end-24 && (lag<52 || e.end<=prev.end+35)
                        && (!options.harmony || diff==12 || diff==19 || diff==24 || (mono && diff<3)))
                    {
                        if(!beat && (mono || (poly<.28f && (group.family==brass || group.family==strings))) &&
                           (diff==12 || diff==19 || diff==24) && std::abs(prev.pan-e.pan)<.16f &&
                           completePeriod(signal,std::min(prev.key,e.key),std::max(prev.key,e.key),
                                          prev.start,std::min(std::max(prev.end,e.end),e.end+125)))
                        {
                            const auto start=prev.start,end=std::max(prev.end,e.end);
                            if(prev.key>e.key)prev=std::move(e);
                            prev.start=start;
                            prev.end=end;
                        }
                        else if (strength(e)>strength(prev)*1.07f) prev=std::move(e);
                        continue;
                    }
                    if (lag>=48 && e.start<prev.end && (mono || !options.harmony || poly<.12f))
                        prev.end=e.start-2;
                }
                sequence.push_back(std::move(e));
            }
            line=std::move(sequence);
        }
        if(!beat && groups.size()==1 && options.harmony)voiceChords(line,group.family,signal,analysis);
        choose(group,options,&signal);
        if(identity.program>=0 && group.family==identity.family)
        {
            for(auto& choice:group.choices)
                if(choice.program==identity.program)choice.score+=.22f*identity.confidence;
            std::stable_sort(group.choices.begin(),group.choices.end(),
                [](auto& a,auto& b){return a.score>b.score;});
            group.program=group.fingerprint.program=group.choices.front().program;
        }
    }
    std::stable_sort(groups.begin(),groups.end(),[](auto& a,auto& b) {
        auto pitch=[](auto& line){return quantile(line.notes,[](auto& n){return n.key;});};
        return pitch(a)<pitch(b);
    });
    return groups;
}

// A breakbeat can have its strongest autocorrelation at a dotted beat or
// half the musical tempo. Check the candidate against the independent kit
// voices. Same-voice intervals are robust to leading silence, swing, slight
// flams and offset between kick and snare transients.
void kitTempo(Arrangement& arrangement, const Selection& options)
{
    const auto& drums=arrangement.lines.front();
    if(!drums.drums || options.tempoLocked || drums.notes.size()<12)return;
    std::array<std::vector<int>,4> groups;
    for(const auto& e:drums.notes)
    {
        auto group=e.key==0?0:e.key<=3?1:e.key<=5?2:e.key==10?3:-1;
        if(group<0)continue;
        auto& positions=groups[size_t(group)];
        if(positions.empty() || e.start>positions.back()+52)positions.push_back(e.start);
    }
    const auto support=std::count_if(groups.begin(),groups.end(),
                                    [](const auto& g){return g.size()>=4;});
    if(support<2)
    {
        // A clave, conga or frame drum ensemble may contain no backbeat.
        // Compare pulse subdivisions across the players in short phrases.
        // A single repeating triplet pulse is also a plausible faster
        // quarter note. Require corroboration at a second subdivision.
        const auto hands=std::count_if(drums.notes.begin(),drums.notes.end(),
                                  [](const auto& n){return n.key>=6 && n.key!=9 && n.key!=10 && n.key!=16;});
        if(size_t(hands)*3<drums.notes.size()*2 || hands<18)return;
        auto pulse=[&](double tempo)
        {
            std::array<std::complex<double>,4> phase{};
            int count=0;
            double sum=0,mass=0;
            auto collect=[&]
            {
                if(count<10)return;
                const auto straight=.24*std::abs(phase[1])+.58*std::abs(phase[3]);
                const auto swing=.62*std::abs(phase[2])+.17*std::abs(phase[0]);
                sum+=std::max(straight,swing)+.18*std::abs(phase[0]);
                mass+=count;
                phase={};
                count=0;
            };
            for(const auto& note:drums.notes)
            {
                auto step=std::polar(1.,note.start*tempo*(2.*std::numbers::pi/60000.));
                auto q=step;
                for(auto& v:phase){v+=q;q*=step;}
                if(++count==64)collect();
            }
            collect();
            return sum/std::max(1.,mass)-.17*std::abs(std::log2(tempo/109.));
        };
        double best=pulse(options.bpm)+.109;
        for(auto multiple:{2.,1.5,4./3.,2./3.,.5})
        {
            const auto tempo=options.bpm*multiple;
            if(tempo<63 || tempo>202)continue;
            const auto rating=pulse(tempo);
            if(rating>best && rating>.48)
            {
                arrangement.tempo=std::round(tempo*100.)/100.;
                arrangement.beatSupport=std::min(.92,std::max(options.beatSupport*.82,rating));
                best=rating;
            }
        }
        return;
    }
    auto score=[&](double tempo)
    {
        double weighted=0,mass=0;
        for(size_t g=0;g<groups.size();++g)
        {
            const auto& times=groups[g];
            if(times.size()<3)continue;
            double count=0,binary=0,triplet=0,steps=0,regular=0;
            constexpr double interval[]{1.,2.,.5,1.};
            constexpr double weight[]{.37,.52,.18,.30};
            for(size_t j=1;j<times.size();j+=std::max(size_t(1),times.size()/960))
                for(size_t i=j;i>0 && j-i<8;--i)
                {
                    const auto delta=times[j]-times[i-1];
                    if(delta>3500)break;
                    if(delta<53)continue;
                    const auto beats=delta*tempo/60000.;
                    auto agree=[](double difference,double tolerance)
                    {
                        const double x=difference/tolerance;
                        return 1./(1.+x*x);
                    };
                    auto fits=[&](int divisions)
                    {
                        return agree(beats-std::round(beats*divisions)/divisions,.047);
                    };
                    binary+=.08*fits(1)+.096*fits(2)+.42*fits(4);
                    triplet+=.17*fits(1)+.42*fits(3);
                    ++count;
                    if(i==j)
                    {
                        regular+=agree(beats-interval[g],.067);
                        ++steps;
                    }
                }
            const auto relevance=std::min(1.,times.size()/9.);
            // A swinging ride pattern can place its short note at the last
            // third of a beat. Select one grid per part, never per stroke.
            const auto grid=std::max(binary,triplet);
            weighted+=relevance*(grid/std::max(1.,count)+weight[g]*regular/std::max(1.,steps));
            mass+=relevance;
        }
        return weighted/std::max(.1,mass)-.058*std::abs(std::log2(tempo/122.));
    };
    const auto initial=score(options.bpm);
    double best=initial;
    for(auto multiple:{2.,1.5,4./3.,2./3.,.5})
    {
        const auto rateBpm=options.bpm*multiple;
        if(rateBpm<63 || rateBpm>202)continue;
        const auto rating=score(rateBpm);
        const auto margin=multiple==2. && options.bpm<82 ? .047 : .093;
        if(rating>best && rating>initial+margin && rating>.325)
        {
            arrangement.tempo=std::round(rateBpm*100.)/100.;
            best=rating;
            arrangement.beatSupport=std::min(.96,std::max(options.beatSupport*.86,best*1.34));
        }
    }
}

// A bass change with a new chord is often a more useful downbeat than
// the loudest note. Compare alternative metres on the intervening notes.
// Block chords alone cannot tell us how many beats make a bar.
bool phraseMeter(Arrangement& song,const Selection& options)
{
    struct Event { int time,key; };
    std::vector<Event> events;
    for(const auto& line:song.lines)
        for(const auto& e:line.notes)
            if(e.confidence>.52f && e.onset>.35f)
                events.push_back({e.start,e.key});
    if(events.size()<16)return false;
    std::sort(events.begin(),events.end(),[](Event a,Event b){return a.time<b.time;});
    const auto bass=quantile(events,[](Event v){return v.key;},.24);
    std::vector<int> down,inside;
    for(size_t i=0;i<events.size();)
    {
        size_t j=i+1;
        int low=events[i].key,high=low;
        while(j<events.size() && events[j].time-events[i].time<103)
        {
            low=std::min(low,events[j].key);
            high=std::max(high,events[j].key);
            ++j;
        }
        if(j>=i+2 && low<=bass+2 && (high-low>=13 || (j>=i+3 && high-low>=9)) &&
            (down.empty() || events[i].time-down.back()>680))
            down.push_back(events[i].time);
        else inside.push_back(events[(i+j-1)/2].time);
        i=j;
    }
    if(down.size()<4 || inside.size()<down.size()*2)return false;
    std::vector<int> gaps;
    for(size_t i=1;i<down.size();++i)gaps.push_back(down[i]-down[i-1]);
    const auto cycle=quantile(gaps,[](int t){return t;});
    if(cycle<940 || cycle>4250)return false;
    // Estimate the bar length over several cycles without requiring
    // a recording to start on the grid, or the player to use a click.
    std::vector<double> spans;
    std::vector<double> phases;
    std::vector<double> gapsInBar;
    for(size_t i=1;i<down.size();++i)
    {
        const int span=down[i]-down[i-1];
        if(std::abs(span-cycle)>.072*cycle)continue;
        size_t first=i-1;
        while(first>0 && first+16>i && std::abs((down[first]-down[first-1])-cycle)<.072*cycle)
            --first;
        spans.push_back(double(down[i]-down[first])/(i-first));
        auto it=std::lower_bound(inside.begin(),inside.end(),down[i-1]+111);
        int last=-1;
        for(;it!=inside.end() && *it<down[i]-95;++it)
        {
            phases.push_back(double(*it-down[i-1])/span);
            if(last>=0)gapsInBar.push_back(double(*it-last)/span);
            last=*it;
        }
    }
    if(spans.size()<.68*gaps.size() || phases.size()<std::max<size_t>(7,spans.size()*2))return false;
    const auto period=quantile(spans,[](double t){return t;});
    int winner=0;
    double first=-1,second=-1;
    for(int beats:{2,3,4,5,6})
    {
        const double bpm=beats*60000./period;
        if(bpm<57. || bpm>194.)continue;
        double score=0.;
        for(double t:phases)
        {
            const double pos=t*beats;
            auto fit=[&](double n,double width){
                const auto delta=(pos-std::round(n*pos)/n)/width;
                return 1./(1.+delta*delta);
            };
            score+=.78*fit(2,.104)+.22*fit(1,.142);
        }
        score/=phases.size();
        // Expressive offsets against the bass tend to affect successive
        // upper notes together. Check their mutual spacing as well.
        if(gapsInBar.size()>=4)
        {
            double regular=0;
            for(double dt:gapsInBar)
            {
                const auto scaled=dt*beats;
                const auto err=(scaled-std::max(.5,std::round(scaled*2)*.5))/.09;
                regular+=1./(1.+err*err);
            }
            score=.64*score+.36*regular/gapsInBar.size();
        }
        score-=.05*std::abs(std::log2(bpm/111.))+(beats>4?.075:0.);
        if(std::abs(bpm-options.bpm)<.024*bpm && options.beatSupport>.25)score+=.017;
        if(score>first){second=first;first=score;winner=beats;}
        else second=std::max(second,score);
    }
    if(first<.48 || first-second<.054 || second<0)return false;
    song.tempo=std::round(winner*6000000./period)*.01;
    song.beatsPerBar=winner==2?4:winner;
    song.beatSupport=std::min(.94,first);
    return true;
}

// Weak transient grids are common on held chords. Score intervals between
// independent attacks, merging the notes of each chord for this estimate
// only. This never quantises the actual performance or rewrites a locked BPM.
void followChanges(Arrangement& arrangement, const Selection& options)
{
    arrangement.tempo=options.bpm;
    if (options.tempoLocked)return;
    if (arrangement.lines.front().drums)
    {
        kitTempo(arrangement,options);
        return;
    }
    if (phraseMeter(arrangement, options))return;
    if (options.beatSupport>.39 && (options.bpm<162 || arrangement.lines.size()!=1))return;
    std::vector<int> times;
    for (const auto& line:arrangement.lines)
        for (const auto& e:line.notes)
            if (e.confidence>.60f && e.onset>.59f) times.push_back(e.start);
    std::sort(times.begin(),times.end());
    std::vector<int> accents,gaps;
    int chords=0;
    for (size_t i=0;i<times.size();)
    {
        size_t end=i+1;
        while(end<times.size() && times[end]-times[i]<=50) ++end;
        const int t=times[(i+end-1)/2];
        if(!accents.empty()) gaps.push_back(t-accents.back());
        accents.push_back(t);
        if(end>i+1)++chords;
        i=end;
    }
    if (accents.size()<4)return;
    const auto spacing=quantile(gaps,[](int g){return g;});
    const bool blocks=chords>.64*accents.size() && spacing>1170;
    if (options.beatSupport>.39 && !blocks)return;
    std::vector<double> spans;
    for (size_t i=0;i<accents.size();i+=std::max(size_t(1),accents.size()/192))
        for (size_t j=i+1;j<std::min(i+9,accents.size());++j)
        {
            const int gap=accents[j]-accents[i];
            if (gap>165 && gap<5600)spans.push_back(gap/60000.);
        }
    if (spans.size()<3)return;
    double best=-1,fit=0,speed=options.bpm;
    auto evaluate=[&](double bpm)
    {
        double sum=0;
        for (const auto t:spans)
        {
            const double beats=t*bpm;
            auto support=[beats](int subdivision,double tolerance)
            {
                const double x=(beats-std::round(beats*subdivision)/subdivision)/tolerance;
                return 1./(1.+x*x);
            };
            sum+=.37*support(1,.08)+.46*support(2,.063)+.17*support(4,.046);
        }
        const double evidence=sum/spans.size();
        auto score=evidence-.02*std::abs(std::log2(bpm/117.))
            -.17*options.beatSupport*std::min(.5,std::abs(std::log2(bpm/options.bpm)));
        // Long static chords alone cannot resolve half and double time.
        // Choose a moderate grid, preserving every original note time.
        if (blocks)score-=.31*std::min(1.,std::abs(std::log2(spacing*bpm/(spacing<1580?120000.:240000.))));
        if(score>best){best=score;fit=evidence;speed=bpm;}
    };
    for(int i=550;i<=1980;i+=2) evaluate(i*.1);
    const double centre=speed;
    for(int i=-19;i<=19;++i) evaluate(centre+i*.01);
    if(fit<.63 && !(options.beatSupport<.12 && fit>.43 && std::abs(speed-options.bpm)>.22*options.bpm))
        return;
    // A run of long, equally spaced notes gives equally plausible quarter
    // and half notes. Prefer a moderate pulse on a weak, beatless grid and
    // report the ambiguity. Start and release times remain in milliseconds.
    if(speed<73. && options.beatSupport<.26 && arrangement.lines.size()==1 &&
       chords==0 && gaps.size()>=5 && spacing>810 && spacing<1290 &&
       std::count_if(gaps.begin(),gaps.end(),[&](int gap){
           return std::abs(gap*speed/60000.-1.)<.064;
       })*5>=int(gaps.size())*4)
    {
        speed*=2.;
        fit=std::min(fit,.52);
    }
    arrangement.tempo=std::round(speed*100.)*.01;
    arrangement.beatSupport=std::min(.88,fit*std::min(1.,accents.size()/8.));
}

void describeStyle(Arrangement& arrangement,double tempo)
{
    const bool beat=std::any_of(arrangement.lines.begin(),arrangement.lines.end(),
                                [](auto& part){return part.drums && !part.notes.empty();});
    int low=0,keysPresent=0,acoustic=0,synth=0,wind=0,ensemble=0;
    const auto groove=rhythm(arrangement,tempo);
    int notes=0,shortNotes=0,held=0;
    float families=0;
    for (const auto& line:arrangement.lines)
    {
        if(line.drums)continue;
        families+=cap(line.confidence);
        const auto id=line.family;
        low+=isBass(id);
        keysPresent+=isKeyboard(id);
        wind+=isWind(id);
        ensemble+=id==strings||id==violin||id==choir;
        acoustic+=id<=strings||id>=brass;
        synth+=id>strings&&id<brass;
        for(const auto& n:line.notes)
        {
            ++notes;
            shortNotes+=n.end-n.start<205;
            held+=n.end-n.start>540;
        }
    }
    if (!beat && arrangement.lines.size()==1)
    {
        arrangement.style="Solo instrument";
        const int id=arrangement.lines.front().family;
        if(isKeyboard(id))arrangement.genre="Solo keyboard";
        else if (id==guitar||id==bassGuitar||id==harp||id==uprightBass)arrangement.genre="Plucked strings";
        else if (wind||ensemble||id==mallets)arrangement.genre="Acoustic solo";
        else arrangement.genre=held>shortNotes?"Sustained synth":"Electronic sequence";
        arrangement.genreSupport=arrangement.lines.front().confidence;
        return;
    }
    if (beat && !notes)
    {
        arrangement.style="Drum performance";
        arrangement.genre=groove.broken(tempo) ? "Fast breakbeat" : groove.four() ? "Four-on-the-floor" :
            groove.swing>.52f ? "Shuffle" : "Percussion";
        arrangement.genreSupport=groove.support;
        return;
    }
    arrangement.style="Layered arrangement";
    const auto reliability=families/std::max(1,acoustic+synth);
    arrangement.genreSupport=cap((beat?.57f*reliability+.43f*groove.support:reliability)
                                  *cap(.32f+notes*.023f));
    if (beat && groove.broken(tempo) && (synth || tempo>=163 || !acoustic))
        arrangement.genre="Drum and bass / breakbeat";
    else if (beat && groove.four())
        arrangement.genre=tempo>148 ? "Fast electronic dance" :
            (tempo>128 && synth>=2 && shortNotes>notes*.46f && held>0) ?
                "Trance / electronic sequence" : "Four-on-the-floor";
    else if (beat && groove.swing>.53f && acoustic>=synth)
        arrangement.genre="Swing / shuffle";
    else if (beat && low && keysPresent && (wind || groove.syncopation>.23f) && acoustic>synth)
        arrangement.genre="Jazz / funk";
    else if (beat && low && acoustic>=synth)
        arrangement.genre="Rhythm section";
    else if (beat && synth>0)
        arrangement.genre="Electronic / pop";
    else if (!beat && ensemble && acoustic>synth)
        arrangement.genre="Chamber / orchestral";
    else if (!beat && held>shortNotes && synth)
        arrangement.genre="Ambient / sustained";
    else
    {
        arrangement.genre="Mixed instrumentation";
        arrangement.genreSupport*=.36f;
    }
}
} // namespace

int velocityFor(const Played& e, int program, double trim)
{
    if (programFamily(program)>=machine)
        return int(std::lround(cap(e.velocity,1.f,127.f)));
    const float measured=std::max(.004f,tone(program,e.key).amplitude/65535.f);
    const auto relative=e.level/(measured*float(trim)+tiny);
    const float w=.33f+.53f*e.clarity;
    const auto v=w*std::pow(cap(relative,.07f,1.52f),.79f)+(1-w)*(.37f+.81f*e.strength);
    return int(std::lround(cap(101.f*v,15.f,125.f)));
}

void removeDrumBleed(Line& part,const Analysis& a)
{
    if(a.spectrum.empty() || part.notes.empty())return;
    // A separator can leave a very quiet, rhythmically structured
    // copy of the lead before the band enters. Normalising that
    // passage on its own otherwise creates entire bars of false hits.
    float loud=0;
    for(auto& f:a.spectrum)loud=std::max(loud,std::max(f.rms,f.side));
    std::erase_if(part.notes,[&](const Played& note){
        const int at=note.start/20;
        for(int t=std::max(0,at-3);t<std::min(int(a.spectrum.size()),at+4);++t)
        {
            const auto& f=a.spectrum[size_t(t)];
            if(std::max(f.rms,f.side)>=.005f*loud)return false;
        }
        return true;
    });
}

void describeArrangement(Arrangement& song, double tempo)
{
    if (!song.lines.empty()) describeStyle(song,tempo);
}

// A loop exported from a sequencer often lasts a whole number of bars to
// within one audio sample. Treat that as another observation, never as a
// reason on its own to stretch an excerpt, or to move a performed note.
void checkLoopTempo(Arrangement& song, const Selection& options, double seconds, bool sustainedAtEnd)
{
    if (options.tempoLocked || song.lines.empty() || seconds < 2.5 || seconds > 64.) return;
    const double current = song.beatSupport > 0. ? song.tempo : options.bpm;
    const double confidence = song.beatSupport > 0. ? song.beatSupport : options.beatSupport;
    if (current <= 0. || song.beatsPerBar < 1) return;

    std::vector<int> attacks;
    int last = 0;
    bool drums = false;
    for (const auto& line : song.lines)
    {
        drums |= line.drums;
        for (const auto& e : line.notes)
        {
            attacks.push_back(e.start);
            last = std::max(last, e.end);
        }
    }
    std::sort(attacks.begin(), attacks.end());
    if (attacks.empty() || attacks.front() > 550 || last < seconds * 760.) return;

    // One vote per attack, including rolled chords. Local gaps remain
    // informative when an expressive player drifts against the click.
    std::vector<int> times, gaps;
    size_t chords = 0;
    for (size_t i = 0; i < attacks.size();)
    {
        size_t j = i + 1;
        while (j < attacks.size() && attacks[j] - attacks[i] <= 55) ++j;
        const int t = (attacks[(i+j-1)/2] + attacks[(i+j)/2]) / 2;
        if (!times.empty()) gaps.push_back(t - times.back());
        times.push_back(t);
        if (j > i+1) ++chords;
        i = j;
    }
    if (times.size() < 4 || times.back() - times.front() < seconds * 550.) return;
    const auto spacing = quantile(gaps, [](int g){ return g; });
    const bool sustained = !drums && chords * 2 >= times.size() && spacing > 1100;

    auto support = [&](double bpm)
    {
        double sum = 0.;
        for (size_t step = 1; step <= 3; ++step)
        {
            double straight = 0., swing = 0.;
            for (size_t i = step; i < times.size(); ++i)
            {
                const auto beats = (times[i] - times[i-step]) * bpm / 60000.;
                auto fit = [&](int n)
                {
                    const double distance = beats - std::max(1., std::round(beats*n)) / n;
                    const double error = distance / (.057 + .011 * step);
                    return 1. / (1. + error * error);
                };
                const auto quarters = fit(1);
                straight += .11*quarters + .54*fit(2) + .35*fit(4);
                swing += .19*quarters + .81*fit(3);
            }
            sum += (step == 1 ? .62 : step == 2 ? .24 : .14) *
                   std::max(straight, swing) / (times.size() - step);
        }
        return sum;
    };
    const double prior = support(current);
    double score = -1., winner = current, evidence = 0.;
    for (int bars = 1; bars <= 48; ++bars)
    {
        const auto span = 60. * bars * song.beatsPerBar;
        const auto exact = span / seconds;
        if (exact > 212.) break;
        if (exact < 48.) continue;
        const double whole = std::round(exact), tenth = std::round(exact*10.)*.1;
        // Allow one 8 kHz sample of length rounding. An arbitrary truncation
        // must not drag a solid rhythm to the nearest bar.
        const bool integral = std::abs(seconds - span / whole) < .00014;
        const bool decimal = std::abs(seconds - span / tenth) < .00014;
        if (!decimal) continue;
        const double bpm = integral ? whole : tenth;
        const auto delta = std::abs(std::log2(bpm / current));
        if ((drums || sustainedAtEnd) && delta > .006) continue;
        if (!integral && delta > (confidence < .32 ? .07 : .006)) continue;
        if (delta > .11 && !(sustained || (confidence < .34 && times.size() >= 8))) continue;
        if (delta > .006 && !sustained && times.size() < 7) continue;
        if (sustained && delta > .11 && (bpm < 66. || bpm > 145.)) continue;
        const double fit = support(bpm);
        if (delta <= .006)
        {
            if (fit < prior - .03 || fit < .31) continue;
            // A whole BPM with both the measured pulse and the recorded
            // duration in agreement outranks any alternative bar count.
            if (integral)
            {
                score = fit;
                winner = bpm;
                evidence = fit;
                break;
            }
        }
        else if (fit < .37 || fit < prior - (sustained ? .13 : integral ? .08 : -.02)) continue;
        const double weight = sustained ? .05 : .3*(.19 + confidence);
        const double merit = fit + (integral ? .14 : 0.) - weight*std::min(delta,.6)
                            - (sustained ? .24 : .04)*std::abs(std::log2(bpm / 106.));
        if (merit > score)
        {
            score = merit;
            winner = bpm;
            evidence = fit;
        }
    }
    if (score < 0. || std::abs(winner-current) < .0001) return;
    const bool ambiguous = std::abs(std::log2(winner/current)) > .11;
    song.tempo = winner;
    song.beatSupport = ambiguous ? std::min(.22, evidence)
        : std::max(confidence, std::min(.86, evidence));
    describeArrangement(song, winner);
}

float dancePulse(const Arrangement& song,double tempo)
{
    const auto cue=rhythm(song,tempo);
    const float straight=cap((cue.regular-.48f)*2.15f);
    const float breaks=cue.broken(tempo) ? cap(float(tempo-142.)/30.f) : 0.f;
    return cap((.43f+.74f*cue.support)*std::max(straight,breaks)*
               cap(float(tempo-92.)/41.f)*cap(cue.kicks/9.f)*(1.f-.83f*cue.swing));
}

int relatedVoice(const std::vector<Played>& notes,int family)
{
    // The tracing masks describe roles such as plucked notes or keys.
    // Resolve the actual player from this group's separated attacks.
    if(family<0 || family>=machine || notes.size()<3)return family;
    const int role=sourceGroup(family);
    Scores votes{},programs{};
    std::array<int,pitchedFamilies> support{};
    float mass=0;
    for(auto& note:notes)
    {
        if(note.proposal || note.confidence<.38f)continue;
        const auto w=.34f+.66f*note.confidence;
        for(size_t j=0;j<votes.size();++j)
        {
            if(sourceGroup(int(j))!=role)continue;
            const auto q=note.ensemble.family[j];
            const auto f=note.factory.family[j];
            const float context=note.touch.weight*note.touch.identity[j];
            votes[j]+=w*(.55f*q+.21f*f+.24f*note.family[j]+.44f*context);
            if(q>.24f || f>.47f || note.family[j]>.51f || context>.38f)++support[j];
        }
        for(const auto& x:note.ensemble.candidates)
            if(x.weight>.07f && x.program>=0 && x.program<programCount() && programFamily(x.program)<machine)
                programs[size_t(programFamily(x.program))]+=w*x.weight;
        mass+=w;
    }
    if(mass<1.5f)return family;
    for(size_t k=0;k<votes.size();++k)
    {
        if(sourceGroup(int(k))!=role)continue;
        votes[k]=(votes[k]+.38f*programs[k])/mass;
    }
    const int next=bestIndex(votes);
    if(next!=family && support[size_t(next)]>=2 && votes[size_t(next)]>.159f &&
       votes[size_t(next)]>.067f+1.25f*votes[size_t(family)])return next;
    return family;
}

void selectVoice(Line& part, int family, const Selection& options)
{
    if(part.drums || part.notes.empty() || family<0 || family>=machine)return;
    Line replacement;
    replacement.notes=std::move(part.notes);
    replacement.family=family;
    replacement.stem=part.stem;
    replacement.traced=part.traced;
    replacement.chords=part.chords;
    replacement.fingerprint.modes=part.fingerprint.modes;
    choose(replacement,options,nullptr);
    part=std::move(replacement);
}

void auditionChoices(Line& line,const Selection& options,size_t limit)
{
    auto& choices=line.choices;
    // A family decision is provisional until the actual instruments have
    // played this performance. Keep the best candidates of the leading
    // family. Only audition a neighbouring family with independent support.
    if(choices.size()>limit)
    {
        // Include the recorded articulation as well as the best steady
        // state match. Its attack can sound different despite similar
        // harmonic scores, particularly on struck metal and wind solos.
        auto recorded=choices.end();
        if(!line.drums && line.characterTrust>.26f && options.requested.program<0)
        {
            float strongest=.39f;
            for(auto it=choices.begin();it!=choices.end();++it)
            {
                const auto support=players::affinity(line.character,it->program);
                if(support>strongest && programControls(it->program).count("Recorded Voice"))
                {
                    recorded=it;
                    strongest=support;
                }
            }
        }
        if(recorded!=choices.end() && size_t(recorded-choices.begin())>=limit)
        {
            choices[limit]=*recorded;
            ++limit;
        }
        choices.resize(limit);
    }
    if(line.drums || line.family>=machine || line.notes.size()<2 || choices.empty() || options.instrument>=0 ||
       options.requested.program>=0 || line.fingerprint.custom || line.confidence>.82f)return;
    Scores evidence{},consistent{};
    float weight=0;
    for(auto& note:line.notes)
    {
        if(note.proposal)continue;
        const auto w=.4f+.6f*note.confidence;
        for(size_t j=0;j<evidence.size();++j)
        {
            const auto vote=.51f*note.ensemble.family[j]+.20f*note.factory.family[j]+.29f*note.family[j];
            evidence[j]+=w*vote;
            if(vote>.17f)consistent[j]+=w;
        }
        weight+=w;
    }
    if(weight<1.2f)return;
    const auto primary=line.family;
    const auto parent=sourceGroup(primary);
    const auto player=players::roles(line.character);
    std::vector<int> also;
    for(int family=0;family<pitchedFamilies;++family)
    {
        if(family==primary || (isBass(primary)!=isBass(family)))continue;
        const auto k=size_t(family);
        const auto same=parent==sourceGroup(family);
        if(options.field && line.characterTrust>.19f && player[size_t(primary)]>.205f &&
           player[k]+.065f<player[size_t(primary)] && (!same || isWind(primary)))continue;
        if(options.solo && line.stem.empty())
        {
            // A registration, bow, reed or mallet may have much the same
            // steady-state energy as a different instrument. A spectral
            // fit alone cannot overturn the identity of the whole phrase.
            if(evidence[k]<weight*.38f || consistent[k]<weight*.55f ||
               evidence[k]<evidence[size_t(primary)]*1.65f || line.confidence>.48f)continue;
        }
        // A native mask contains some energy belonging to its neighbours.
        // Preserve the mix's instrumental role unless both observations
        // support a neighbouring type of wind at these same onsets.
        if(options.guided && !same &&
           !(isWind(primary) && isWind(family) && evidence[k]>.23f*weight &&
             evidence[k]>evidence[size_t(primary)]*1.15f))continue;
        const auto near=same || (isWind(primary) && isWind(family)) ||
            (isKeyboard(primary) && isKeyboard(family)) ||
            (isStruck(primary) && isStruck(family)) ||
            ((primary==strings || primary==violin || primary==stringSynth || primary==pad) &&
             (family==strings || family==violin || family==stringSynth || family==pad));
        const float support=evidence[k]/weight;
        if(line.stem=="bass" && options.dance>.21f && family==bassSynth &&
           (support>.028f || player[k]>.06f || line.confidence<.3f))also.push_back(family);
        else if(same && line.confidence<.46f && (support>.043f || consistent[k]>1))also.push_back(family);
        else if(near && support>.087f && consistent[k]>weight*.092f)also.push_back(family);
        else if(!line.traced && support>.17f && support>evidence[size_t(primary)]/weight*.69f &&
                consistent[k]>weight*.19f && line.confidence<.48f)also.push_back(family);
    }
    std::stable_sort(also.begin(),also.end(),[&](int a,int b){return evidence[size_t(a)]>evidence[size_t(b)];});
    if(also.size()>2)also.resize(2);
    for(int family:also)
    {
        Line other;
        other.notes=line.notes;
        other.family=family;
        choose(other,options,nullptr);
        for(size_t j=0;j<std::min<size_t>(2,other.choices.size());++j)
        {
            const auto item=other.choices[j];
            choices.push_back({item.program,std::min(item.score,choices.front().score)});
        }
    }
}

bool traceParts(Arrangement& song,const SourceMap& sources,const Selection& options)
{
    const auto traced=tracing::makeGuide(song,sources,options);
    return tracing::focusParts(song,sources,options) || traced;
}

// A high note in a separated stem may be an overtone from the seat
// next to it. Require evidence at this seat in the unmasked stereo
// signal. Allow either a clear attack or sustained independent energy.
static void verifyPosition(Notes& notes,const Selection& options)
{
    if(!options.field || (!options.wideSource && options.position>=options.field->size()) || notes.empty())return;
    const auto& field=*options.field;
    if(field.size()<2 || field.front().frames.empty())return;
    auto score=[](const SpatialEvidence& part,const Played& n)
    {
        const int length=int(part.frames.size());
        const int t=(n.start+10)/20;
        const int stop=std::min(length,std::clamp(t+(n.end-n.start+10)/20-1,t+3,t+30));
        const auto k=size_t(n.key-12);
        float sum=0,peak=0,attack=0;
        int mass=0;
        for(int j=std::max(0,t-4);j<std::min(length,std::max(t+4,stop));++j)
        {
            const auto& v=part.frames[size_t(j)][k];
            if(j<t+4)attack=std::max(attack,float(v.attack));
            if(j<t-1 || j>=stop)continue;
            sum+=v.held;
            ++mass;
            peak=std::max(peak,float(v.held));
        }
        return (.26f*peak+.31f*sum/std::max(1,mass)+.43f*attack)/255.f;
    };
    const auto close=!options.wideSource && std::any_of(field.begin(),field.end(),[&](auto& v){
        return &v!=&field[options.position] && std::abs(field[options.position].pan-v.pan)<.065f;
    });
    std::erase_if(notes,[&](const Played& n)
    {
        if(n.key<12 || n.key>=120)return false;
        if(options.wideSource)
        {
            // Residual accompaniment contains a little of every
            // directional source. Guard against its loudest fundamentals
            // and octaves turning into extra short, uncertain notes.
            float exact=0,partial=0;
            Played lower;
            lower.start=n.start;
            lower.end=n.end;
            for(auto& voice:field)
            {
                exact=std::max(exact,score(voice,n));
                for(auto gap:{12,19,24})
                {
                    lower.key=n.key-gap;
                    if(lower.key>=12)partial=std::max(partial,score(voice,lower));
                }
            }
            const auto evidence=.53f*n.confidence+.27f*n.clarity+.20f*n.onset;
            return (exact>.58f && evidence<.69f) || (partial>.65f && evidence<.48f);
        }
        const auto own=score(field[options.position],n);
        if(own>.48f)return false;
        float best=own;
        for(size_t i=0;i<field.size();++i)
            if(i!=options.position)best=std::max(best,score(field[i],n));
        const auto evidence=own*std::sqrt((own+.012f)/(best+.012f));
        // Preserve quiet, isolated gestures if even the strongest
        // neighbour is uncertain. Require more for a contested attack.
        const auto threshold=.255f-.086f*cap(n.confidence*n.clarity)-.112f*cap((.39f-best)*3.5f);
        return evidence<threshold*(close?.77f:1.f);
    });
}

Arrangement match(const Signal& signal, const Analysis& a, const Selection& options)
{
    Arrangement result;
    const int length=int((signal.mid.size()+15)/16);
    if (!length || a.spectrum.empty())return result;
    Attacks attacks(signal);
    auto drums=percussion(a,attacks,length,options);
    auto notes=trackPitches(a,attacks,length);
    const float seconds=length*.001f;
    const bool pitchedOnly=options.solo || (options.instrument>=0 && options.instrument<machine);
    const bool forceDrums=options.drumsOnly || options.instrument>=machine;
    const auto beatSupport=quantile(drums.notes,[](const Played& n){return n.confidence;});
    double active=0;
    int longNotes=0;
    for (const auto& row:a.series)
        for (const auto& obs:row)
            if (obs.activity>.58f)
                active+=obs.activity*.02;
    for (const auto& e:notes)
        if (e.end-e.start>144 && e.confidence>.64f)++longNotes;
    const bool rhythmic = !drums.notes.empty() && !pitchedOnly &&
        (forceDrums || notes.empty() || (drums.notes.size()>=std::max(3,int(seconds*.38f)) &&
         beatSupport>.57f && !instrumentalAttacks(a,drums,notes)));
    if (rhythmic)
    {
        result.lines.push_back(std::move(drums));
        if (forceDrums || (active<seconds*.16 && longNotes<seconds*.31f) ||
            ringingKit(result.lines.front(),notes,seconds))
            notes.clear();
    }
    removeGhosts(notes,length,rhythmic);
    removeSubOscillator(notes);
    if(!rhythmic)
    {
        connectSustain(notes,attacks);
        rejectResonances(notes,&a);
        if(options.audition && options.stem.empty())restrike::recover(notes,signal,a);
        if(options.audition)pitch::connect(notes,signal);
    }
    if(!rhythmic && (options.instrument<0 || options.instrument==organ))
        resolveRegistration(notes,signal,a);
    if(!rhythmic)verifyPosition(notes,options);
    if (!notes.empty())
    {
        const auto pure=quantile(notes,[](const auto& e){return e.partials[0];},.20);
        const auto steady=quantile(notes,[](const auto& e){return e.sustain;},.20);
        const auto pan=quantile(notes,[](const auto& e){return e.pan;},.9)
                     - quantile(notes,[](const auto& e){return e.pan;},.1);
        const auto width=quantile(notes,[](const auto& e){return e.width;},.80);
        // Use oscillator reconstruction only for genuinely simple signals.
        // A soft piano often has almost all its energy in the fundamental.
        result.pureTone=!rhythmic && width<.04f && steady>.97f &&
            ((pure>.9996f && chordRate(notes)<.15f) || (pan>.45f && pure>.90f));
    }
    auto groups=allocate(notes,options,rhythmic ? &result.lines.front() : nullptr,signal,a);
    result.layered=groups.size()>1;
    for (auto& line:groups)result.lines.push_back(std::move(line));
    if(!result.lines.empty())
    {
        followChanges(result,options);
        auto& first=result.lines.front();
        if(first.drums && options.audition && (options.stem.empty() || options.stem=="drums"))
        {
            const auto pulse=recurrence::findPulse(signal.mid,first,result.tempo);
            if(pulse.count>0 && !options.tempoLocked)
            {
                result.tempo=pulse.bpm;
                result.beatSupport=std::max(result.beatSupport,pulse.support);
            }
        }
        describeStyle(result,result.tempo);
    }
    return result;
}
#include "SoloPerformance.h"
} // namespace aims::rebuild::performance
