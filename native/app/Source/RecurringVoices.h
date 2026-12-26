#pragma once
#include "PresetMatch.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <numeric>

// Recover a repeated figure even where the separator combined two synths,
// or the melody and its backing occupy the same register. Nothing from a
// song (notes, sample data, file name or tempo map) is in the probe bank.
namespace aims::rebuild::performance::repetition
{
using presets::Attack;
using presets::Patch;
using Histogram=std::array<float,128>;
inline float clip(float x){return std::clamp(x,0.f,1.f);}
inline double wrap(double v){return v-std::round(v);}

struct Clock
{
    double step,phase=0,regularity=0;
    explicit Clock(double bpm):step(rate*15./std::clamp(bpm,40.,300.)){}
    int slot(int sample) const{return int(std::round(sample/step-phase));}
    double at(int index) const{return (index+phase)*step;}
    double difference(int sample) const{return wrap(sample/step-phase);}
    void fit(const std::vector<const Attack*>& votes)
    {
        constexpr double circle=6.283185307179586;
        double x=0,y=0,total=0;
        for(auto* h:votes)
        {
            const auto angle=circle*h->sample/step;
            const auto weight=h->support*h->support*std::sqrt(h->support);
            x+=weight*std::cos(angle);
            y+=weight*std::sin(angle);
            total+=weight;
        }
        phase=std::atan2(y,x)/circle;
        regularity=std::hypot(x,y)/std::max(1.e-7,total);
    }
};

// Count simultaneous evidence only once in the pitch prior. A single
// percussive attack can resemble several neighbouring notes at once.
inline std::vector<const Attack*> leaders(const std::vector<Attack>& hits)
{
    std::vector<const Attack*> result;
    for(auto& h:hits)
    {
        if(h.support<.012f)continue;
        if(result.empty() || h.sample-result.back()->sample>636)result.push_back(&h);
        else if(h.support>result.back()->support)result.back()=&h;
    }
    return result;
}

inline bool played(const Line& part,int time,int key)
{
    const auto found=std::lower_bound(part.notes.begin(),part.notes.end(),time-55,
        [](auto& n,int ms){return n.start<ms;});
    for(auto i=found;i!=part.notes.end() && i->start<time+55;++i)
        if(i->key==key)return true;
    return false;
}
struct Plan
{
    const Patch* patch=nullptr;
    std::vector<int> pitches;
    Clock clock;
    Histogram mass{};
    int count=0;
    float importance=0;
    Plan(const Patch& entry,double tempo):patch(&entry),clock(tempo)
    {
        auto heard=leaders(entry.notes);
        count=int(heard.size());
        clock.fit(heard);
        Histogram evidence{};
        for(auto& hit:entry.notes)evidence[size_t(hit.key)]+=hit.support*hit.support;
        for(auto* h:heard)mass[size_t(h->key)]+=h->support*h->support;
        const auto best=*std::max_element(mass.begin(),mass.end());
        // Probe adjacent settings for nearby notes that fell below the
        // initial threshold. Include chord partners before distant keys.
        Histogram priority=evidence;
        for(int i=firstKey;i<firstKey+keys;++i)
        {
            if(mass[size_t(i)]<best*.048f)continue;
            for(int d=-8;d<=8;++d)
            {
                const auto x=mass[size_t(i)]*(d==0 ? 1.f:std::abs(d)==7 ? .115f:.08f/(1+.13f*std::abs(d)));
                priority[size_t(i+d)]+=x;
            }
        }
        for(int i=firstKey;i<firstKey+keys;++i)
            if(priority[size_t(i)]>std::max(.028f,.046f*best))pitches.push_back(i);
        std::sort(pitches.begin(),pitches.end(),[&](int a,int b){
            return priority[size_t(a)]!=priority[size_t(b)] ? priority[size_t(a)]>priority[size_t(b)]:a<b;
        });
        if(pitches.size()>18)pitches.resize(18);
        std::sort(pitches.begin(),pitches.end());
        importance=entry.evidence*float(.63+.44*clock.regularity)*(entry.match.recipe?1.1f:1.f);
    }

    bool covered(const Arrangement& song) const
    {
        auto primary=leaders(patch->notes);
        for(auto& part:song.lines)
        {
            if(part.drums || part.notes.empty())continue;
            int common=0;
            for(auto h:primary)if(played(part,(h->sample+8)/16,h->key))++common;
            if(common>.78f*count && int(part.notes.size())<count*3+5)return true;
        }
        return false;
    }

    Line probes() const
    {
        Line out;
        out.program=patch->match.program;
        out.family=programFamily(out.program);
        if(auto* recipe=patch->match.recipe)out.parameters=recipe->settings;
        int start=48;
        for(auto [gate,velocity]:{std::pair{61,109},std::pair{122,79},std::pair{192,119}})
            for(int key:pitches)
            {
                Played e;
                e.start=start;
                e.end=start+gate;
                e.velocity=float(velocity);
                e.key=key;
                out.notes.push_back(std::move(e));
                start+=438;
            }
        return out;
    }
};

inline std::vector<Plan> listenFor(const Selection& rules,const Arrangement& song)
{
    std::vector<Plan> plans;
    if(!rules.survey || !rules.original || !rules.harmony || rules.solo || rules.drumsOnly ||
       rules.instrument>=0 || rules.requested.program>=0 || rules.original->mid.size()<4*rate)return plans;
    for(const auto& patch:rules.survey->phrases)
    {
        auto family=programFamily(patch.match.program);
        if(family<bassSynth || family>virus || (patch.match.recipe && !rules.autoInserts))continue;
        if(patch.match.support<.414f || patch.evidence<.45f || patch.notes.size()<9)continue;
        Plan item(patch,song.tempo>0 ? song.tempo:rules.bpm);
        if(item.count<9 || item.pitches.empty())continue;
        if(item.clock.regularity<.63 && (item.count<17 || patch.match.support<.72f))continue;
        if(item.covered(song))continue;
        plans.push_back(std::move(item));
    }
    std::stable_sort(plans.begin(),plans.end(),[](auto& a,auto& b){return a.importance>b.importance;});
    // Suppress near-identical responses to the same pitch and attack.
    std::vector<Plan> result;
    auto dot=[](const Histogram& a,const Histogram& b){
        return std::inner_product(a.begin(),a.end(),b.begin(),0.);
    };
    for(auto& item:plans)
    {
        bool duplicate=false;
        for(auto& known:result)
        {
            if(std::abs(wrap(item.clock.phase-known.clock.phase))>.138)continue;
            const auto similarity=dot(item.mass,known.mass)/
                std::sqrt(1.e-9+dot(item.mass,item.mass)*dot(known.mass,known.mass));
            if(similarity>.87 && (known.patch->match.recipe || !item.patch->match.recipe))duplicate=true;
        }
        if(!duplicate)result.push_back(std::move(item));
        if(result.size()==7)break;
    }
    return result;
}

// A picked figure can share nearly every key with the piano. Require a
// repeating attack response in the recording, then probe the missing
// pitches independently. Do not infer a player from a clock alone.
inline std::vector<Plan> picking(const Selection& rules,const Arrangement& song)
{
    std::vector<Plan> plans;
    if(!rules.survey || !rules.original || !rules.harmony || rules.solo || rules.drumsOnly ||
       rules.instrument>=0 || rules.requested.program>=0 || rules.requested.custom || song.lines.size()<3 ||
       rules.original->mid.size()<4*rate || rules.original->side.empty())return plans;
    for(const auto& patch:rules.survey->phrases)
    {
        if(programFamily(patch.match.program)!=guitar || patch.match.recipe ||
           patch.match.support<.41f || patch.evidence<.54f || patch.notes.size()<9)continue;
        Plan item(patch,song.tempo>0?song.tempo:rules.bpm);
        if(item.count<9 || item.clock.regularity<.72 || item.pitches.empty())continue;
        if(!plans.empty() && plans.front().importance>=item.importance)continue;
        // Skip the full stereo search for an already identified part.
        const auto primary=leaders(patch.notes);
        if(std::any_of(song.lines.begin(),song.lines.end(),[&](const auto& line){
            if(line.program!=patch.match.program || line.responseSupport<.7f)return false;
            return std::count_if(primary.begin(),primary.end(),[&](const auto* h){
                return played(line,(h->sample+8)/16,h->key);
            })>.8*primary.size();
        }))continue;
        // The quieter notes of a broken chord often only survive in
        // another player's transcription. This supplies a search range,
        // never the notes or timing of the new part.
        Histogram pitchCounts{};
        for(const auto& line:song.lines)if(!line.drums)
            for(const auto& n:line.notes)
                if(n.key>=40 && n.key<=88)pitchCounts[size_t(n.key)]+=1;
        for(auto pitch:item.pitches)pitchCounts[size_t(pitch)]=0;
        while(item.pitches.size()<32)
        {
            auto next=std::max_element(pitchCounts.begin(),pitchCounts.end());
            if(!*next)break;
            item.pitches.push_back(int(next-pitchCounts.begin()));
            *next=0;
        }
        plans.clear();
        plans.push_back(std::move(item));
    }
    return plans;
}

struct Cue
{
    int key=0;
    const Attack* hit=nullptr;
    float level=0,score=0;
};

// Estimate position from the early part of the measured waveform.
// Power in the loudest channel alone would locate the whole band. The
// signed projection isolates just the partials arriving with this voice.
inline float direction(const Signal& input,const std::vector<Attack>& hits,
                       const Line& probes,const std::vector<float>& sound)
{
    if(input.side.size()!=input.mid.size() || sound.empty())return 0;
    std::array<std::array<int,128>,3> starts{};
    for(auto& e:probes.notes)
        starts[e.velocity==109?0:e.velocity==79?1:2][size_t(e.key)]=e.start*16;
    double sum=0,mass=0;
    for(auto* h:leaders(hits))
    {
        if(h->support<.165f || h->agreement<.04f || h->phase<.08f)continue;
        const auto start=starts[h->velocity==109?0:h->velocity==79?1:2][size_t(h->key)];
        if(start<=0 || start+1100>=int(sound.size()) || h->sample<0 ||
           h->sample+1100>=int(input.mid.size()))continue;
        double x=0,y=0,xx=0,zz=0;
        for(int j=1;j<1088;++j)
        {
            const auto a=size_t(start+j),b=size_t(h->sample+j);
            const auto z=sound[a]-.88f*sound[a-1];
            const auto mid=input.mid[b]-.88f*input.mid[b-1];
            const auto side=input.side[b]-.88f*input.side[b-1];
            x+=z*mid;y+=z*side;xx+=mid*mid;zz+=z*z;
        }
        if(x<=1.e-10)continue;
        const auto weight=h->support*h->support*clip(float(6.*x/std::sqrt(xx*zz+1.e-19)));
        mass+=weight;
        sum+=weight*std::clamp(y/x,-1.,1.);
    }
    return mass<.26?0.f:float(sum/mass);
}

inline void reinforce(std::vector<Attack>& hits,const Plan& plan,const Signal& pcm,const Line& probes,
                      const std::vector<float>& sound,float position,const Report& report)
{
    const float minimum=probes.family==guitar?.10f:.16f;
    if(std::abs(position)<minimum || plan.clock.regularity<.64 || plan.patch->match.support<.45f)return;
    Signal lateral(0,rate,false);
    lateral.mid=pcm.side;
    if(position<0)for(auto& x:lateral.mid)x=-x;
    auto more=presets::follow(lateral,*plan.patch,probes.notes,sound,report);
    auto distinct=leaders(more);
    Clock clock=plan.clock;
    clock.fit(distinct);
    if(clock.regularity<.63 || std::abs(wrap(clock.phase-plan.clock.phase))>.074 ||
       std::count_if(distinct.begin(),distinct.end(),[](auto h){return h->support>.268f;})<8)return;
    const auto initial=hits.size();
    hits.reserve(hits.size()+more.size());
    for(auto& h:more)
        if(std::abs(clock.difference(h.sample))<.26)hits.push_back(h);
    std::inplace_merge(hits.begin(),hits.begin()+initial,hits.end(),
                       [](auto& a,auto& b){return a.sample<b.sample;});
}

struct Cell
{
    std::vector<Cue> notes;
    Cue best;
    const Cue* find(int key)const
    {
        for(const auto& item:notes)if(item.key==key)return &item;
        return nullptr;
    }
    void add(Cue c)
    {
        auto i=std::find_if(notes.begin(),notes.end(),[&](auto& item){return item.key==c.key;});
        if(i==notes.end())notes.push_back(c);
        else if(c.level>i->level)*i=c;
        if(c.score>best.score)best=c;
    }
};

struct Phrase
{
    Clock clock;
    std::vector<Cell> frames;
    Histogram winner{},total{};
    float energy=0,peak=0;
    int events=0,first=0,interval=0,cycle=0;
    bool measured=false;

    explicit Phrase(const Plan& plan,const std::vector<Attack>& hits):clock(plan.clock)
    {
        auto main=leaders(hits);
        if(main.size()<9)return;
        clock.fit(main);
        for(auto* a:main)
        {
            const auto amount=a->support*a->support;
            winner[size_t(a->key)]+=amount;
            energy+=amount;
            if(a->support>.27f)++events;
        }
        peak=*std::max_element(winner.begin(),winner.end());
        if(events<8 || energy<3.f || peak<1.05f)return;
        const auto tight=clock.regularity>.65;
        // A freely played part needs more direct evidence. Never force a
        // swung, rubato or loosely timed performance onto this subdivision.
        if(!tight && (events<16 || peak<2.4f || plan.patch->match.support<.69f))return;
        if(tight)
        {
            first=clock.slot(hits.front().sample);
            frames.resize(size_t(clock.slot(hits.back().sample)-first+1));
        }
        int centre=-3000;
        float maximum=0;
        for(auto& h:hits)
        {
            if(h.agreement<.04f || h.phase<=0.f)continue;
            float timing=1.f;
            if(tight)
            {
                const auto delta=clock.difference(h.sample)/.103;
                timing=float(.042+.958*std::exp(-.5*delta*delta));
            }
            const auto key=size_t(h.key);
            const float quality=std::pow(h.support,.73f)*std::pow(clip(2*(h.agreement+.03f)),.41f)*
                std::pow(clip(1.9f*h.phase),.44f)*timing;
            if(quality<.0035f)continue;
            const auto weight=.038f+.962f*winner[key]/(winner[key]+peak*.063f+.094f);
            if(!tight)
            {
                if(h.sample-centre>1056)
                {
                    frames.emplace_back();
                    centre=h.sample;
                    maximum=0;
                }
                if(quality>maximum){centre=h.sample;maximum=quality;}
            }
            auto& cell=tight ? frames[size_t(clock.slot(h.sample)-first)] : frames.back();
            cell.add({h.key,&h,quality,quality*weight});
        }
        if(frames.empty())return;
        for(auto& f:frames)for(auto& c:f.notes)
            total[size_t(c.key)]+=c.hit->support*c.hit->support;
        measured=true;
        if(tight)
        {
            if(programFamily(plan.patch->match.program)==guitar)
            {
                selectPicked();
                return;
            }
            interval=harmony();
            select();
            cycle=period();
        }
    }

    // In a broken chord a passing note can occur only once. Prefer
    // the local attack, with a small bonus for independent repeats.
    // Do not generate chord partners or fill rests from a repeated bar.
    void selectPicked()
    {
        float strength[2]{};
        for(size_t i=0;i<frames.size();++i)
        {
            auto& cell=frames[i];
            cell.best={};
            for(const auto& c:cell.notes)
            {
                if(c.hit->support<.08f || c.hit->phase<.22f || c.hit->agreement<.085f)continue;
                const float score=c.level*(.65f+.35f*clip(3.f*winner[size_t(c.key)]));
                if(score>cell.best.score)cell.best={c.key,c.hit,c.level,score};
            }
            strength[i%2]+=cell.best.score*cell.best.score;
        }
        // With overwhelming evidence for every other subdivision,
        // require a clear attack to count an intervening echo as a pick.
        for(size_t i=0;i<frames.size();++i)
        {
            auto& cue=frames[i].best;
            if(cue.hit && cue.hit->support<.28f && strength[i%2]*19<strength[1-i%2])cue={};
        }
    }

    int harmony() const
    {
        // Test whether two independently measured pitches repeatedly
        // move in parallel. Reject stationary overtone stacks and the
        // common octave errors of monophonic pitch tracking.
        int result=0;
        float best=.55f;
        for(int gap=3;gap<=11;++gap)
        {
            Histogram roots{};
            float mass=0,shared=0;
            int pairs=0;
            for(auto& f:frames)
            {
                if(f.best.score<.025f)continue;
                const auto firstScore=clip(f.best.score/.088f);
                mass+=firstScore;
                const auto* down=f.find(f.best.key-gap);
                const auto* up=f.find(f.best.key+gap);
                const auto* partner=down && (!up || up->level<down->level) ? down:up;
                if(!partner || partner->level<.015f)continue;
                const auto strength=std::min(firstScore,clip(partner->level/.053f));
                shared+=strength;
                if(strength>.37f)++pairs;
                roots[size_t(std::min(f.best.key,partner->key))]+=strength;
            }
            if(mass<8.f || pairs<8 || std::count_if(roots.begin(),roots.end(),[](float r){return r>=1.65f;})<3)
                continue;
            if(shared/mass>best){best=shared/mass;result=gap;}
        }
        return result;
    }

    void select()
    {
        const auto strongest=*std::max_element(total.begin(),total.end());
        Histogram groups{};
        for(size_t k=0;k+size_t(interval)<total.size();++k)
        {
            if(interval)
            {
                const auto x=total[k],y=total[k+size_t(interval)];
                if(std::min(x,y)>.026f*strongest)groups[k]=std::sqrt(x*y);
            }
            else if(winner[k]>=std::max(.215f,.098f*peak))groups[k]=winner[k];
        }
        const auto top=*std::max_element(groups.begin(),groups.end());
        if(top<=0){measured=false;return;}
        for(auto& cell:frames)
        {
            Cue choice;
            for(auto& c:cell.notes)
                for(int shift:{0,interval})
                {
                    const auto k=c.key-shift;
                    if(k<firstKey || !groups[size_t(k)])continue;
                    const auto* pair=interval ? cell.find(shift?k:k+interval):nullptr;
                    const auto score=c.level*(groups[size_t(k)]/(groups[size_t(k)]+.086f*top+.061f));
                    const float joint=score+(pair?.56f*std::min(pair->level,c.level):0.f);
                    if(joint>choice.score)choice={k,c.hit,c.level,joint};
                    if(interval==0)break;
                }
            cell.best=choice;
        }
    }

    int period() const
    {
        // Estimate a repeat length from local pitch agreement rather
        // than assuming a particular number of bars or beats.
        int period=0;
        float best=.51f;
        for(int lag:{3,4,6,8,12,16,24,32,36,48,64,96,128})
        {
            if(2*lag>int(frames.size()))break;
            float common=0,mass=0;
            for(size_t i=size_t(lag);i<frames.size();++i)
            {
                const auto& a=frames[i].best;
                const auto& b=frames[i-lag].best;
                const float x=clip((a.score-.024f)/.098f),y=clip((b.score-.024f)/.098f);
                mass+=.5f*(x+y);
                if(a.key==b.key)common+=std::min(x,y);
            }
            if(mass<9.f)continue;
            const auto value=common/mass-.032f*lag/float(frames.size());
            if(value>best){best=value;period=lag;}
        }
        return period;
    }

    Cue at(size_t i) const
    {
        const auto& f=frames[i];
        auto best=f.best;
        if(clock.regularity<=.65)return best.score>=.142f ? best:Cue{};
        if(!cycle)return best.score>.067f ? best:Cue{};
        const auto start=int(i)%cycle;
        float sum=0;
        Histogram pattern{};
        for(int j=std::max(start,int(i)-5*cycle);j<int(frames.size()) && j<=int(i)+5*cycle;j+=cycle)
        {
            if(j==int(i))continue;
            const auto& c=frames[size_t(j)].best;
            const auto w=1.f/(1.f+.21f*std::abs(j-int(i))/cycle);
            sum+=w;
            pattern[size_t(c.key)]+=w*clip((c.score-.003f)/.067f);
        }
        const auto lead=int(std::max_element(pattern.begin(),pattern.end())-pattern.begin());
        const auto support=pattern[size_t(lead)]/std::max(.001f,sum);
        if(lead && support>.43f)
        {
            const auto* cue=f.find(lead);
            if(interval)
                if(auto* h=f.find(lead+interval);h && (!cue || h->level>cue->level))cue=h;
            if(cue && cue->level>.020f-.012f*support &&
               (best.key==lead || best.score<.11f*support || best.score<cue->level*1.55f))
                return {lead,cue->hit,cue->level,std::max(best.score,support*.09f)};
        }
        return best.score>.128f || (best.score>.056f && pattern[size_t(best.key)]>.153f*sum)
                   ? best:Cue{};
    }
};

// Compare the observed gates with alternative lengths through the actual
// plugin. Preserve local timing and level differences on accents.
inline std::shared_ptr<Line> transcribe(const Plan& plan,const Phrase& phrase,int length)
{
    if(!phrase.measured)return {};
    const auto& match=plan.patch->match;
    const auto& clock=phrase.clock;
    auto line=std::make_shared<Line>();
    line->program=match.program;
    line->family=programFamily(match.program);
    line->parameters=programControls(match.program);
    if(match.recipe)
    {
        for(auto& [k,v]:match.recipe->settings)line->parameters[k]=v;
        line->variant=match.recipe->name;
        line->presetInserts=match.recipe->effects;
    }
    line->confidence=clip(.54f*match.support+.46f*clip(phrase.energy/12));
    line->responseSupport=match.support;
    line->responseVotes=phrase.events;
    line->choices.push_back({line->program,line->confidence});
    line->chords=phrase.interval>0;
    line->stem="mix";
    const auto step=float(clock.step/16.);
    float sum=0,shortWeight=0;
    for(auto& f:phrase.frames)
        if(f.best.hit)
        {
            const float weight=f.best.score*f.best.score;
            sum+=weight;
            if(f.best.hit->gate==61)shortWeight+=weight;
        }
    const bool transient=line->parameters.count("Amp Sustain") && line->parameters.at("Amp Sustain")<13.f &&
                         line->parameters.count("Amp Decay") && line->parameters.at("Amp Decay")<2.f;
    const bool shortHits=shortWeight>.43f*sum || transient;
    float support=0;
    int count=0;
    for(size_t i=0;i<phrase.frames.size();++i)
    {
        const auto cue=phrase.at(i);
        if(!cue.hit)continue;
        const auto& hit=*cue.hit;
        const float intensity=clip((hit.agreement-.086f)*4.f);
        auto begin=double(hit.sample);
        if(clock.regularity>.65)
        {
            const double ideal=clock.at(phrase.first+int(i));
            const auto stay=std::min(.98,.43+1.5*hit.support);
            begin=ideal+stay*(begin-ideal);
        }
        const auto start=std::max(0,int(std::round(begin/16.)));
        if(start>=length-16 || (!line->notes.empty() && start-line->notes.back().start<42))continue;
        const int d=hit.gate ? hit.gate:212;
        const float base=transient?.54f*step:shortHits ? .62f*step : .44f*d+.56f*(phrase.interval?1.48f:1.18f)*step;
        const int duration=int(std::clamp(base,37.f,265.f));
        if(!line->notes.empty())
        {
            for(auto it=line->notes.rbegin();it!=line->notes.rend() && it->end>start;++it)
                it->end=start-2;
        }
        for(int note=0;note<1+int(line->chords);++note)
        {
            Played e;
            e.key=cue.key+note*phrase.interval;
            if(e.key<firstKey || e.key>=firstKey+keys)continue;
            e.start=start;
            e.end=std::min(start+duration,length);
            e.strength=.47f+.43f*intensity;
            e.velocity=std::round(73.f+26.f*intensity+.22f*hit.velocity-8.f);
            e.confidence=clip(.38f+.43f*hit.support+.16f*match.support);
            e.onset=cue.score;
            line->notes.push_back(std::move(e));
        }
        ++count;
        support+=hit.support;
    }
    if(count<9 || support<3.2f || (support/count<.127f && !phrase.cycle))return {};
    line->recovered=int(line->notes.size());
    return line;
}

inline float common(const Line& a,const Line& b)
{
    int n=0;
    for(auto& e:a.notes)if(played(b,e.start,e.key))++n;
    return float(n)/std::max(1.f,float(a.notes.size()));
}
} // namespace aims::rebuild::performance::repetition
