#pragma once
#include "PresetMatch.h"
#include <juce_dsp/juce_dsp.h>
#include <memory>
#include <numeric>
#include <numbers>
#include <set>

// An independent candidate for an isolated low instrument. Closely spaced
// notes and pitch sweeps need different treatment. Follow the fundamental
// even when the first overtone is louder, then check for level valleys and
// step changes between stable pitches. All positions refer to decoded time.
namespace aims::rebuild::performance::low
{
struct Frame
{
    float pitch=0,volume=0,power=0;
};
struct Tracker
{
    std::vector<Frame> frames;
    float top=0;
    int length=0;
    static constexpr int order=11,size=1<<order;
    static constexpr float step=4000.f/size;
    explicit Tracker(const Signal& signal,const Report& report)
    {
        length=int((signal.mid.size()+15)/16);
        const auto count=int(signal.mid.size()/4);
        constexpr int span=488;
        std::vector<float> low(size_t(count)+span);
        for(int j=0;j<count;++j)
        {
            const auto* p=signal.mid.data()+4*j;
            low[size_t(j+span/2)]=(p[0]+p[1]+p[2]+p[3])*.25f;
        }
        auto window=[](int n)
        {
            std::vector<float> w(size_t(n),0.f);
            for(int j=0;j<n;++j)w[size_t(j)]=float(.5-.5*std::cos(2.*std::numbers::pi*j/(n-1)));
            return w;
        };
        const auto slow=window(span),fast=window(168);
        juce::dsp::FFT fft(order);
        std::array<float,2*size> spectrum;
        for(int t=0;t<count;t+=40)
        {
            if(report && t%(40*512)==0)report(double(t)/count);
            auto fill=[&](const auto& w)
            {
                spectrum.fill(0);
                const auto* start=low.data()+t+(span-int(w.size()))/2;
                for(size_t j=0;j<w.size();++j)spectrum[j]=start[j]*w[j];
                fft.performFrequencyOnlyForwardTransform(spectrum.data(),true);
            };
            fill(fast);
            double rms=0;
            for(size_t j=9;j<159;++j)rms+=spectrum[j]*spectrum[j];
            auto& z=frames.emplace_back();
            z.volume=float(std::sqrt(rms));
            top=std::max(top,z.volume);
            if(z.volume<1.e-7f)continue;
            fill(slow);
            std::fill_n(spectrum.begin(),int(22/step),0.f);
            auto peak=[&](int a,int b){
                return int(std::max_element(spectrum.begin()+std::max(1,a),spectrum.begin()+b)-spectrum.begin());
            };
            const auto k=peak(1,int(300/step+.5f));
            auto centre=[&](int i){
                const auto v=std::log(spectrum[size_t(i)]+1.e-7f),l=std::log(spectrum[size_t(i-1)]+1.e-7f),
                           r=std::log(spectrum[size_t(i+1)]+1.e-7f);
                return i+std::clamp(.5f*(r-l)/std::max(1.e-5f,2*v-l-r),-.5f,.5f);
            };
            auto nearPeak=[&](float p){
                const auto i=int(std::round(p));
                return peak(i-3,i+4);
            };
            const auto u=centre(k);
            const int sub=nearPeak(u*.5f),third=nearPeak(u*1.5f),second=nearPeak(u*2.f);
            z.power=spectrum[size_t(k)];
            const float v=z.power+1.e-8f;
            const float a=spectrum[size_t(sub)]/v,b=spectrum[size_t(third)]/v,c=spectrum[size_t(second)]/v;
            const bool lower=u*step>55 && a>.16f && (a>.31f || b>.148f) &&
                             std::abs(centre(sub)/(u*.5f)-1)<.069f;
            const bool pair=c>.265f && std::abs(centre(second)/(2*u)-1)<.046f;
            float frequency=lower?(u*.5f+a*centre(sub))/(1+a):pair?(u+c*centre(second)*.5f)/(1+c):u;
            z.pitch=69.f+12.f*std::log2(std::max(.00001f,step*frequency)/440.f);
        }
        if(top<1.e-7f)return;
        for(auto& f:frames)f.volume/=top;
        Frame last;
        for(size_t i=0;i<frames.size();++i)
        {
            auto& f=frames[i];
            if(!i)last=f;
            const auto& next=frames[std::min(i+1,frames.size()-1)];
            auto raw=f;
            f.pitch=std::clamp(raw.pitch,std::min(last.pitch,next.pitch),std::max(last.pitch,next.pitch));
            f.volume=(last.volume+raw.volume+next.volume)/3.f;
            last=raw;
        }
    }

    struct Note
    {
        int start=0,end=0;
        float pitch=0,volume=0;
        bool continuous=false;
    };
    float peak(int a,int b) const
    {
        float v=0;
        for(int i=a;i<b;++i)v=std::max(v,frames[size_t(i)].volume);
        return v;
    }
    // The initial/final part of a bass note can be dominated by a weak
    // octave or by the release of its neighbour. Vote with the body.
    Note note(int a,int b) const
    {
        Note out;
        if(b-a<5)return out;
        float maximum=0;
        for(int i=a+1;i<b-1;++i)maximum=std::max(maximum,frames[size_t(i)].power);
        out.volume=peak(a+1,b-1);
        std::vector<float> candidates;
        for(int i=a+1;i<b-1;++i)
        {
            auto& f=frames[size_t(i)];
            if(f.volume>out.volume*.38f && f.power>maximum*.34f)candidates.push_back(f.pitch);
        }
        if(candidates.size()<2)return out;
        std::sort(candidates.begin(),candidates.end());
        const auto n=candidates.size();
        out.pitch=(candidates[(n-1)/2]+candidates[n/2])*.5f;
        out.start=a;
        out.end=b;
        if(b-a>=38 && candidates[(n*9)/10]-candidates[n/10]>.84f)
            out.continuous=continuous(a,b);
        return out;
    }
    bool continuous(int a,int b) const
    {
        if(b-a<38)return false;
        int changed=0;
        for(int j=a+5;j<b-4;++j)
        {
            const float diff=std::abs(frames[size_t(j)].pitch-frames[size_t(j-1)].pitch);
            if(diff>.765f)return false;
            if(diff>.40f)++changed;
        }
        return changed<.075f*(b-a-8);
    }
    std::vector<Note> split(int limit=8) const
    {
        std::vector<Note> notes;
        if(top<1.e-7f)return notes;
        const int n=int(frames.size());
        int start=-1;
        for(int e=0;e<=n;++e)
        {
            if(e<n)
            {
                const auto& here=frames[size_t(e)];
                const auto high=peak(std::max(0,e-100),std::min(n,e+101));
                if(here.volume>std::max(.021f*(high+1),.052f*high) && here.pitch>=21 && here.pitch<=61)
                {
                    if(start<0)start=e;
                    continue;
                }
            }
            if(start<0)continue;
            const auto a=start,b=e;
            start=-1;
            if(b-a<5)continue;
            std::vector<std::pair<float,int>> candidates;
            auto region=[&](int lo,int hi)
            {
                float x[8]{};
                int m=hi-lo;
                float sum=0,squares=0;
                for(int j=0;j<m;++j)
                {
                    const auto v=frames[size_t(lo+j)].pitch;
                    x[j]=v;sum+=v;squares+=v*v;
                }
                std::sort(x,x+m);
                return std::pair{(x[(m-1)/2]+x[m/2])*.5f,
                                 std::sqrt(std::max(0.f,squares/m-sum*sum/(m*m)))};
            };
            if(!continuous(a,b))for(int t=a+4;t<b-4;++t)
            {
                const int l=std::max(a,t-7),r=std::min(b,t+7);
                auto back=region(l,t-1),front=region(t+1,r);
                const float change=std::abs(back.first-front.first);
                const float slope=std::abs(frames[size_t(t+1)].pitch-frames[size_t(t-2)].pitch);
                const auto drift=std::max(back.second,front.second);
                const auto jump=std::min(1.f,change*.72f)*std::min(1.f,slope*.76f)/(1.f+.66f*drift);
                const auto level=frames[size_t(t)].volume;
                const auto trough=level/std::max(.0001f,std::min(peak(l,t),peak(t,r)));
                const bool low=level<=std::min(frames[size_t(t-1)].volume,frames[size_t(t+1)].volume);
                if((jump>.26f && change>.63f && slope>.51f) || (low && trough<.52f))
                    candidates.emplace_back(jump+(1-std::min(1.f,trough))*(low?1.6f:.5f),t);
            }
            std::sort(candidates.rbegin(),candidates.rend());
            std::set<int> edges{a,b};
            for(auto [strength,i]:candidates)
            {
                auto hi=edges.lower_bound(i);
                if(*hi-i>=limit && i-*std::prev(hi)>=limit)edges.insert(i);
            }
            for(auto i=std::next(edges.begin());i!=edges.end();++i)
            {
                auto event=note(*std::prev(i),*i);
                if(event.pitch>0)notes.push_back(event);
            }
        }
        return notes;
    }
};

inline float pitchBias(const presets::Recipe* recipe)
{
    if(!recipe)return 0;
    const auto at=recipe->settings.find("Pitch Offset");
    return at==recipe->settings.end()?0.f:(at->second-50.f)*.24f;
}

inline std::vector<presets::ResponseMatch> patches(const Selection& selection,const Line& part,
                                                  const std::vector<Tracker::Note>& notes,
                                                  presets::ResponseMatch match,presets::ResponseMatch learned)
{
    std::vector<presets::ResponseMatch> proposals;
    auto add=[&](presets::ResponseMatch p)
    {
        if(p.program<0 || (p.recipe && !selection.autoInserts))return;
        for(auto& q:proposals)if(p.program==q.program && p.recipe==q.recipe)return;
        if(selection.instrument>=0 && programFamily(p.program)!=selection.instrument)return;
        proposals.push_back(p);
    };
    add(match);
    if(learned.recipe)add(learned);
    for(size_t j=0;j<std::min<size_t>(2,part.choices.size());++j)
        add({part.choices[j].program,0,0,0.f,0.f,nullptr});
    // A dense sequence can lose its upper partials in separation.
    // Audition the oscillator alternatives on the tracked fundamentals
    // even when the initial transcription voted only for acoustic bass.
    if(selection.stem=="bass" && selection.instrument<0 && selection.library.empty() &&
       !selection.guided && !part.fingerprint.custom && isBass(part.family) &&
       part.family!=bassSynth && notes.size()>=10 &&
       notes.back().start-notes.front().start<24*int(notes.size()) &&
       std::count_if(notes.begin(),notes.end(),[](const auto& e){
           return e.pitch<49.5f && e.end-e.start<=19;
       })>=.63*notes.size())
    {
        for(int i=0;i<programCount();++i)
            if(programFamily(i)==bassSynth && programIndex(i)<3)
                add({i,0,0,0.f,0.f,nullptr});
    }
    if(!selection.survey)return proposals;
    std::vector<std::pair<float,const presets::Patch*>> scored;
    for(auto& patch:selection.survey->patches)
    {
        const auto& p=patch.match;
        const auto family=programFamily(p.program);
        if(!isBass(family) && family!=virus && family!=sampler && family!=lead)continue;
        if(p.support<.39f || patch.evidence<.58f)continue;
        const auto bias=pitchBias(p.recipe);
        float weight=0;
        int hit=0;
        for(auto& e:notes)
        {
            const int at=e.start*160;
            float best=0;
            auto found=std::lower_bound(patch.notes.begin(),patch.notes.end(),at-1568,
                                        [](auto& h,int t){return h.sample<t;});
            for(;found!=patch.notes.end() && found->sample<=at+1344;++found)
            {
                const float error=std::abs(found->key+bias-e.pitch);
                if(error>(e.continuous?2.5f:1.32f))continue;
                best=std::max(best,found->support/(1.f+.92f*error+.0004f*std::abs(at-found->sample)));
            }
            weight+=best;
            if(best>.13f)++hit;
        }
        if(hit>=3 && weight>.75f)scored.emplace_back(weight,&patch);
    }
    std::stable_sort(scored.begin(),scored.end(),[](auto& a,auto& b){return a.first>b.first;});
    for(size_t j=0;j<std::min<size_t>(3,scored.size());++j)add(scored[j].second->match);
    return proposals;
}

inline std::shared_ptr<Line> arrange(const Tracker& tracker,const std::vector<Tracker::Note>& notes,
                                    const Line& source,presets::ResponseMatch patch)
{
    const auto bias=pitchBias(patch.recipe);
    auto part=std::make_shared<Line>();
    part->pan=source.pan;
    part->program=patch.program;
    part->family=programFamily(patch.program);
    part->stem=source.stem;
    part->confidence=source.confidence;
    for(auto& q:notes)
    {
        const int key=int(std::round(q.pitch-bias));
        if(key<firstKey || key>=firstKey+keys)continue;
        const int ms=q.start*10;
        auto at=std::lower_bound(source.notes.begin(),source.notes.end(),ms-42,
                                 [](auto& e,int t){return e.start<t;});
        const Played* near=nullptr;
        float close=0;
        for(;at!=source.notes.end() && at->start<=ms+46;++at)
        {
            const auto value=1.15f+.6f*at->confidence-.012f*std::abs(ms-at->start)
                -.12f*std::min(4,std::abs(key-at->key));
            if(value>close){close=value;near=&*at;}
        }
        auto start=near?near->start:ms+(ms>0?10:0);
        auto end=std::min(tracker.length,q.end*10-7);
        if(near && !q.continuous && std::abs(near->end-end)<32)end=std::min(tracker.length,near->end);
        if(!part->notes.empty())
        {
            auto& prev=part->notes.back();
            if(start<prev.start+43)continue;
            prev.end=std::min(prev.end,start-1);
            if(prev.slide)
            {
                while(!part->bends.empty() && part->bends.back().first>=prev.end)part->bends.pop_back();
                part->bends.emplace_back(prev.end,50.f+bias*100.f/24.f);
            }
        }
        if(end<start+28)continue;
        auto& e=part->notes.emplace_back();
        if(near)e=*near;
        e.start=start;e.end=end;e.key=key;
        e.pan=part->pan;
        e.slide=q.continuous;
        e.confidence=std::max(e.confidence,.54f+.27f*q.volume);
        const float level=std::sqrt(q.volume);
        e.strength=level;e.onset=std::max(e.onset,.64f);
        e.velocity=std::round(near?.6f*near->velocity+.4f*(46+68*level):46+68*level);
        if(!near || std::abs(near->key-key)>=1)++part->recovered;
        else ++part->aligned;
        // Bends stay in the editable pitch-offset lane. Do not distort
        // the attack or drag the pitch across the silence between notes.
        if(q.continuous)
        {
            auto position=[&](int index)
            {
                index=std::clamp(index,q.start+3,q.end-5);
                const float value=tracker.frames[size_t(index)].pitch-key;
                return std::clamp(50.f+value*(100.f/24.f),0.f,100.f);
            };
            if(start>0 && (part->bends.empty() || part->bends.back().first<start-1))
                part->bends.emplace_back(start-1,50.f+bias*100.f/24.f);
            part->bends.emplace_back(start,position(q.start));
            for(int i=(start+20)/20;i*20<end-20;++i)
                part->bends.emplace_back(i*20,position(2*i));
            part->bends.emplace_back(end-1,position(q.end));
            part->bends.emplace_back(end,50.f+bias*100.f/24.f);
        }
    }
    if(part->notes.size()<2)return {};
    part->excluded=std::max(0,int(source.notes.size())-part->aligned);
    return part;
}

// Keep one sample per millisecond of the kit. A quieter copy of the
// same waveform is leakage, even if the kick tail holds a steady pitch.
inline std::vector<float> guide(const Signal& pcm)
{
    constexpr int stride=rate/1000;
    std::vector<float> result(pcm.mid.size()/stride);
    for(size_t i=0;i<result.size();++i)
    {
        const auto* p=pcm.mid.data()+i*stride;
        result[i]=std::accumulate(p,p+stride,0.f)/stride;
    }
    return result;
}

inline bool kitCopy(const std::vector<float>& bass,const std::vector<float>& kit,const Tracker::Note& n)
{
    const size_t end=std::min({bass.size(),kit.size(),size_t(n.end)*10});
    double xx=0,xy=0,yy=0;
    for(size_t i=size_t(n.start)*10;i<end;++i)
    {
        xx+=bass[i]*bass[i];
        xy+=bass[i]*kit[i];
        yy+=kit[i]*kit[i];
    }
    return yy>4*xx && xy*xy>.81*xx*yy;
}

// A long, sparse bass stem can be rejected by the family classifier
// even when its fundamental is clear. Reconsider only that unused stem.
// Require a steady note body rather than lowering the threshold for every
// candidate in the mix. All times below are on the tracker's 10 ms clock.
inline bool recover(const Signal& pcm,const std::vector<float>& kit,const Selection& options,const Arrangement& backing,
                    Arrangement& local,const Report& report)
{
    if(!local.lines.empty() || options.stem!="bass" || options.drumsOnly ||
       options.instrument>=0 || options.requested.custom || options.requested.program>=0 ||
       !options.library.empty() || pcm.mid.empty())return false;
    const Tracker tracker(pcm,report);
    const auto bass=guide(pcm);
    std::vector<int> kicks;
    for(const auto& line:backing.lines)if(line.drums)
        for(const auto& n:line.notes)if(n.key==0 && n.velocity>=55)kicks.push_back(n.start);
    std::sort(kicks.begin(),kicks.end());
    std::vector<Tracker::Note> accepted;
    std::vector<float> tuning;
    int sustained=0;
    for(auto note:tracker.split())
    {
        const int span=note.end-note.start;
        if(note.pitch<firstKey || note.pitch>53 || note.volume<.075f || span<8)continue;
        if(kitCopy(bass,kit,note))continue;
        const int ms=note.start*10;
        const auto hit=std::lower_bound(kicks.begin(),kicks.end(),ms-54);
        const bool onKick=hit!=kicks.end() && *hit<=ms+54;
        int first=note.end,last=note.start,stable=0,run=0,longest=0;
        float weight=0,pitch=0;
        for(int j=note.start;j<note.end;++j)
        {
            const auto& frame=tracker.frames[size_t(j)];
            if(frame.volume<.32f*note.volume || std::abs(frame.pitch-note.pitch)>.62f)
            {
                run=0;
                continue;
            }
            ++stable;
            longest=std::max(longest,++run);
            first=std::min(first,j);
            last=j;
            weight+=frame.volume;
            pitch+=frame.pitch*frame.volume;
        }
        // A pitched kick tail often survives separation. Demand a longer
        // plateau when a strong kick coincides with the proposed attack.
        const int required=onKick?11:6;
        if(longest<required || stable*5<span*2 || weight<=0)continue;
        note.pitch=pitch/weight;
        note.start=std::max(note.start,first-2);
        note.end=std::min(note.end,last+3);
        if(!onKick || longest>=17)++sustained;
        accepted.push_back(note);
        tuning.push_back(note.pitch-std::round(note.pitch));
    }
    if(accepted.size()<2 || sustained<2)return false;
    // Preserve the tuning of the bass oscillator. A shared fractional
    // offset also prevents nearly identical notes alternating semitones.
    auto middle=tuning.begin()+tuning.size()/2;
    std::nth_element(tuning.begin(),middle,tuning.end());
    const float bias=std::clamp(*middle,-.45f,.45f);
    Line seed;
    seed.stem="bass";
    seed.confidence=.65f;
    for(int i=0;i<programCount();++i)
        if(programFamily(i)==bassSynth)seed.choices.push_back({i,programIndex(i)==0?.82f:.69f});
    if(seed.choices.empty())return false;
    const int program=seed.choices.front().program;
    presets::Recipe tuningPatch;
    tuningPatch.settings["Pitch Offset"]=50.f+bias*100.f/24.f;
    presets::ResponseMatch match;
    match.program=program;
    match.recipe=&tuningPatch;
    auto part=arrange(tracker,accepted,seed,match);
    if(!part)return false;
    part->choices=std::move(seed.choices);
    part->voicing=tuningPatch.settings;
    part->voicing["Amp Attack"]=.045f;
    part->voicing["Amp Release"]=.32f;
    part->parameters=part->voicing;
    part->variant="Bass";
    part->trim=std::clamp(tracker.top/65.f,.02f,1.8f);
    for(auto& n:part->notes)
    {
        n.level=n.strength*n.strength*tracker.top/200.f;
        n.family[bassSynth]=part->confidence;
    }
    part->fingerprint=measured(program,part->notes[part->notes.size()/2].key);
    part->fingerprint.examples=int(part->notes.size());
    local.lines.push_back(std::move(*part));
    return true;
}

// A separator returns a frequency range, which can contain a tuned
// sampler in one passage and a different bass in the next. Fit a change
// of player only when each has repeated, independent attacks in the mix
// and the isolated fundamental supports its tuning.
inline Arrangement divide(const Tracker& tracker,const std::vector<Tracker::Note>& notes,
                          const Selection& options,const Line& source)
{
    if(!options.survey || !options.harmony || options.instrument>=0 || notes.size()<12)return {};
    struct Player
    {
        const presets::Patch* patch=nullptr;
        std::vector<float> score;
        std::vector<const presets::Attack*> onsets;
        float strength=0;
    };
    std::vector<Player> players;
    for(auto& patch:options.survey->patches)
    {
        const auto& response=patch.match;
        const auto family=programFamily(response.program);
        if(!isBass(family) && family!=virus && family!=sampler && family!=acid)continue;
        if(response.support<.53f || (response.recipe && !options.autoInserts))continue;
        const auto bias=pitchBias(response.recipe);
        Player test;
        test.patch=&patch;
        int reliable=0;
        for(auto& e:notes)
        {
            const int at=e.start*160,key=int(std::round(e.pitch-bias));
            const float error=std::abs(e.pitch-bias-key);
            const presets::Attack* best=nullptr;
            float match=0;
            auto it=std::lower_bound(patch.notes.begin(),patch.notes.end(),at-800,
                                     [](auto& h,int t){return h.sample<t;});
            for(;it!=patch.notes.end() && it->sample<=at+896;++it)
            {
                if(it->key!=key)continue;
                const float value=it->support/(1.f+std::abs(it->sample-at)*.00065f);
                if(value>match){match=value;best=&*it;}
            }
            if(match>.18f && error<.24f)++reliable;
            test.strength+=match*match;
            test.score.push_back(2.2f*match+(e.continuous?0.f:std::max(-.21f,.35f-1.56f*error)));
            test.onsets.push_back(match>.18f?best:nullptr);
        }
        if(reliable>=4 && test.strength>.61f)players.push_back(std::move(test));
    }
    if(players.size()<2)return {};
    std::stable_sort(players.begin(),players.end(),[](auto& a,auto& b){return a.strength>b.strength;});
    if(players.size()>6)players.resize(6);
    const auto size=players.size();
    using Scores=std::array<float,6>;
    std::vector<std::array<int,6>> previous(notes.size());
    Scores sequence{},fixed{};
    for(size_t i=0;i<notes.size();++i)
    {
        Scores next{};
        for(size_t p=0;p<size;++p)
        {
            const float here=players[p].score[i];
            next[p]=fixed[p]=i?fixed[p]+here:here;
            if(!i)continue;
            next[p]=sequence[p]+here;
            previous[i][p]=int(p);
            const float change=notes[i].start-notes[i-1].end>80?.93f:1.52f;
            for(size_t q=0;q<size;++q)
            {
                const auto cost=sequence[q]-change+here;
                if(cost>next[p]){next[p]=cost;previous[i][p]=int(q);}
            }
        }
        sequence=next;
    }
    const size_t first=size_t(std::max_element(sequence.begin(),sequence.begin()+size)-sequence.begin());
    if(sequence[first]<*std::max_element(fixed.begin(),fixed.begin()+size)+2.42f)return {};
    std::vector<std::vector<Tracker::Note>> split(size);
    auto picked=first;
    for(size_t i=notes.size();i-->0;)
    {
        split[picked].push_back(notes[i]);
        picked=size_t(previous[i][picked]);
    }
    Arrangement result;
    for(size_t p=0;p<size;++p)
    {
        auto& group=split[p];
        if(group.empty())continue;
        if(group.size()<4 || result.lines.size()>=3)return {};
        std::reverse(group.begin(),group.end());
        const auto& player=players[p];
        const auto& response=player.patch->match;
        auto part=arrange(tracker,group,source,response);
        if(!part || !part->bends.empty())return {};
        part->recovered=part->aligned=part->excluded=0;
        auto at=notes.begin();
        for(auto& e:part->notes)
        {
            while(std::next(at)!=notes.end() && (std::next(at)->start*10<e.start-43 ||
                std::abs(std::next(at)->start*10-e.start)<std::abs(at->start*10-e.start)))++at;
            const auto* anchor=player.onsets[size_t(at-notes.begin())];
            if(!anchor || anchor->key!=e.key || std::abs(anchor->sample/16-e.start)>52){++part->recovered;continue;}
            const auto t=std::max(0,(anchor->sample+8)/16);
            if(t>e.end-25)continue;
            e.start=t;
            ++part->aligned;
        }
        if(part->aligned<3)return {};
        for(size_t i=1;i<part->notes.size();++i)
        {
            auto& e=part->notes[i-1];
            e.end=std::min(e.end,part->notes[i].start-1);
            if(e.end-e.start<12)return {};
        }
        if(auto recipe=response.recipe)
        {
            part->voicing=recipe->settings;
            part->variant=recipe->name;
            part->presetInserts=recipe->effects;
        }
        else
        {
            part->voicing=programControls(part->program);
            // Pin the factory program even when there are no overrides.
            if(part->voicing.empty())part->voicing["Pitch Offset"]=50.f;
        }
        part->responseSupport=response.support;
        part->responseVotes=part->aligned;
        part->confidence=std::max(source.confidence,response.support);
        part->choices.push_back({part->program,part->confidence});
        result.lines.push_back(std::move(*part));
    }
    return result.lines.size()>=2?std::move(result):Arrangement{};
}

} // namespace aims::rebuild::performance::low
