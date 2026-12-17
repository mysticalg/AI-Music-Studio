#pragma once

#include "InstrumentMatch.h"
#include <algorithm>
#include <cmath>
#include <numeric>

// Source-specific note proposals. Two instruments may occupy the same
// pitch at different times, or play a short note on top of a held one.
// Keep the two clocks independent, including at a unison.
namespace aims::rebuild::performance::tracing
{
constexpr size_t roles = maskGroups-1;
struct Span
{
    int start=0,stop=0,key=0;
    float score=0,onset=0,activity=0,share=0,rival=0;
};

struct Part
{
    int family=-1;
    float certainty=0;
    int confirmed=0;
    int separate=0;
    int strikes=0;
    float mass=0;
    std::vector<Span> spans;
    std::vector<Played> original;
    Line guide;
    bool available=false;
};

using Parts=std::array<Part,roles>;
inline bool heldPart(int group)
{
    return group==organ || group==strings || group==pad || group==sourceGroup(choir);
}
inline int familyFor(int group)
{
    return group>=12 ? group+4 : group;
}

struct Point
{
    float activity=0,onset=0,share=0,rival=0,other=0;
};
inline void events(Parts& parts,const SourceMap& map)
{
    const auto length=int(map.frames.size());
    if(length<4)return;
    std::vector<Point> samples(size_t(length)+12);
    std::vector<unsigned char> active(size_t(length)+12);
    for(int pitch=firstKey;pitch<firstKey+keys;++pitch)
    {
        const auto bin=size_t(pitch-12);
        std::array<int,roles> count{};
        for(const auto& frame:map.frames)
            for(auto candidate:frame.notes[bin])
                if(candidate.group<roles && candidate.activity>=40)count[candidate.group]++;
        for(size_t group=0;group<roles;++group)
        {
            if(count[group]<3 || map.presence[group]<.014f)continue;
            const bool held=heldPart(int(group));
            auto* a=samples.data()+6;
            auto* sounding=active.data()+6;
            for(int i=0;i<length;++i)
            {
                const auto& frame=map.frames[size_t(i)];
                Point p{};
                for(auto& n:frame.notes[bin])
                {
                    if(n.group==group){p.onset=n.onset/255.f;p.activity=n.activity/255.f;}
                    else {p.rival=n.onset/255.f;p.other=n.activity/255.f;}
                }
                p.share=frame.shares[bin][group]/255.f;
                a[i]=p;
            }
            for(int i=0;i<length;++i)
            {
                float level=(a[i-1].activity+a[i].activity+a[i+1].activity)/3.f;
                const auto q=level*.78f+a[i].share*.22f;
                sounding[i]=(q>.237f && level>.15f) || (level>.115f && a[i].onset>.28f);
            }
            auto emit=[&](int first,int last)
            {
                if(last-first<3)return;
                int start=first;
                float peak=0,on=0,rival=0,mean=0,share=0,other=0;
                for(int t=std::max(0,first-3);t<std::min(first+5,last);++t)
                {
                    if(a[t].onset>on){on=a[t].onset;start=t;}
                    rival=std::max(rival,a[t].rival);
                }
                if(on<.086f)start=first;
                for(int t=first;t<last;++t)
                {
                    const auto p=a[t];
                    peak=std::max(peak,p.activity);
                    mean+=p.activity;share+=p.share;other+=p.other;
                }
                const float scale=1.f/float(last-first);
                mean*=scale;share*=scale;other*=scale;
                const auto independent=std::min(1.f,1.11f*(on+mean+.1f)/(rival+other+.1f)+.23f);
                const float q=(.27f*on+.39f*mean+.18f*peak+.16f*share)*independent;
                if((on<.08f && last-first<6) || q<.195f || last-start<2)return;
                auto& part=parts[group];
                auto& list=part.spans;
                if(!list.empty() && list.back().key==pitch && start*20-list.back().stop<=92
                   && on<(held?.39f:.17f))
                {
                    auto& span=list.back();
                    span.stop=last*20;
                    span.score=std::max(span.score,q);
                    return;
                }
                list.push_back({start*20,last*20,pitch,q,on,mean,share,rival});
            };
            auto present=[&](int i)
            {
                int n=0;
                for(int j=-2;j<=2;++j)n+=sounding[i+j];
                return n>=2;
            };
            for(int i=0;i<length;)
            {
                if(!present(i)){++i;continue;}
                int start=i;
                while(++i<length && present(i))
                {
                    const float h=a[i].onset;
                    if(i-start<5 || h<.30f || !present(i+1) || !present(i+2))continue;
                    if(h<=a[i-1].onset || h<a[i+1].onset || h<=a[i-2].onset || h<a[i+2].onset)continue;
                    const float previous=(a[i-3].activity+a[i-2].activity+a[i-1].activity)/3.f;
                    if(h>(held?.55f:.45f) || (previous<.42f && h>(held?.36f:.30f)) || h>previous*.97f)
                    {
                        emit(start,i);
                        start=i;
                    }
                }
                emit(start,i);
            }
        }
    }
    for(auto& part:parts)
        std::sort(part.spans.begin(),part.spans.end(),[](const auto& a,const auto& b){return a.start<b.start;});
}

template<class It> inline auto near(It first,It end,int ms)
{
    return std::lower_bound(first,end,ms,[](auto& e,int t){return e.start<t;});
}

inline void qualify(Parts& parts,const SourceMap& map,bool other)
{
    const auto colour=touch::context(map);
    const auto support=std::max_element(parts.begin(),parts.end(),[](const auto& a,const auto& b){
        return a.certainty<b.certainty;
    })->certainty;
    for(size_t k=0;k<roles;++k)
    {
        auto& part=parts[k];
        if(!part.original.empty())part.available=true;
        const auto probable=.78f*map.presence[k]+.22f*colour[k];
        const bool low=k==bassGuitar || k==bassSynth;
        const bool held=heldPart(int(k));
        if(other && low && !part.available)continue;
        if(!part.available && (probable<.026f || part.spans.size()<3))continue;
        for(auto& s:part.spans)
        {
            if(s.score<.25f)continue;
            ++part.confirmed;
            if(s.onset>.145f && s.onset>=s.rival*.84f)++part.strikes;
            part.mass+=s.score*s.score;
            if(s.onset<s.rival*.85f && s.stop-s.start<410)continue;
            bool independent=true;
            for(size_t j=0;j<roles && independent;++j)
            {
                if(j==k || map.activity[j]<map.activity[k]*.77f)continue;
                auto& list=parts[j].spans;
                for(auto it=near(list.begin(),list.end(),s.start-88);it!=list.end() && it->start<s.start+88;++it)
                    if(it->key==s.key && it->score>s.score*.88f &&
                       std::abs(it->stop-s.stop)<std::max(136,(s.stop-s.start)/3))independent=false;
            }
            if(independent && (s.share>.12f || s.onset>.18f))++part.separate;
        }
        const bool significant=probable>.109f && (map.activity[k]>.008f || map.power[k]>.02f);
        const bool clear=probable>.31f && (map.activity[k]>.022f || map.power[k]>.026f);
        const bool quiet=probable>.026f && part.strikes>=3 && part.separate>=3 && part.mass>.27f &&
                         part.strikes*2>=part.confirmed && k==guitar;
        // On an unfamiliar instrument, several groups can vote for the
        // very same notes. A weak consensus needs stronger corroboration.
        const auto strong=map.power[k]+map.activity[k];
        if(support<.55f && (!clear || strong<.14f))continue;
        if(!clear && !quiet && strong<.074f && part.strikes<4)continue;
        if(!part.available && part.confirmed>=3 && (part.separate>=3 || (held && part.separate>=2))
           && (significant || quiet) && (clear || part.strikes>=2 || (held && part.mass>1.3f)))
        {
            part.family=familyFor(int(k));
            part.available=true;
        }
    }
}
} // namespace aims::rebuild::performance::tracing

namespace aims::rebuild::performance::tracing
{
inline float association(const Played& note,const Span& span)
{
    if(span.key!=note.key)return 0.f;
    const auto error=std::abs(note.start-span.start);
    if(error>106)return 0.f;
    const auto ratio=float(std::min(note.end-note.start,span.stop-span.start))/
                     std::max(1,std::max(note.end-note.start,span.stop-span.start));
    return span.score*(1.f-error*.0054f)*(.67f+.33f*ratio);
}

// Find chord changes on the held part's own clock. A keyboard can strike
// a note several times while the same pitch is sustained underneath it.
// Integrate ownership before and after a boundary so those strikes do not
// get copied into every string or pad part.
struct Bed
{
    using Row=std::array<float,keys>;
    std::vector<Row> level;
    std::vector<float> attack;
    explicit Bed(const SourceMap& map,size_t group)
    {
        level.resize(map.frames.size());
        attack.resize(map.frames.size());
        for(size_t i=0;i<level.size();++i)
        {
            auto& frame=map.frames[i];
            float amount=0;
            for(size_t j=0;j<keys;++j)
            {
                const auto bin=j+firstKey-12;
                for(auto& n:frame.notes[bin])
                    if(n.group==group)
                    {
                        level[i][j]=n.activity/255.f*(.74f+.26f*frame.shares[bin][group]/255.f);
                        const float h=n.onset/255.f;
                        amount+=h*h;
                    }
            }
            attack[i]=std::sqrt(amount);
        }
    }
    std::vector<int> changes() const
    {
        int n=int(level.size());
        constexpr int window=21;
        if(n<window*3)return {};
        Row previous{},next{};
        std::vector<float> novelty(size_t(n),0.f);
        auto add=[&](Row& total,int index,float scale)
        {
            if(index<0 || index>=n)return;
            auto& data=level[size_t(index)];
            for(size_t i=0;i<data.size();++i)total[i]+=scale*data[i]/float(window);
        };
        for(int i=0;i<window;++i)add(next,i,1);
        float peak=0;
        for(int j=0;j<n-14;++j)
        {
            float a=0,b=0,c=0,rise=0;
            for(size_t k=0;k<keys;++k)
            {
                a+=previous[k]*previous[k];
                b+=next[k]*next[k];
                c+=previous[k]*next[k];
                const auto delta=std::max(0.f,next[k]-previous[k]);
                rise+=delta*delta;
            }
            a=std::sqrt(a);b=std::sqrt(b);
            const auto gap=1.f-c/(a*b+1.e-6f);
            const auto gain=std::clamp(1.f-a/(b+.0001f),0.f,1.f);
            const auto present=std::min(1.f,b/.28f);
            const auto score=present*(.75f*gap+.54f*gain+.28f*std::sqrt(rise)+.25f*attack[size_t(j)]);
            novelty[size_t(j)]=score;
            if(j>16)peak=std::max(peak,score);
            add(previous,j-window,-1);add(previous,j,1);
            add(next,j,-1);add(next,j+window,1);
        }
        auto threshold=std::max(.365f,.43f*peak);
        std::vector<int> events;
        for(int i=0;i<n-14;++i)
        {
            const auto v=novelty[size_t(i)];
            if(v<threshold || (i && v<=novelty[size_t(i-1)]) || v<novelty[size_t(i+1)])continue;
            if(!events.empty() && i-events.back()<25)
            {
                if(v<=novelty[size_t(events.back())])continue;
                events.pop_back();
            }
            events.push_back(i);
        }
        return events;
    }
};

inline bool chordGuide(Parts& parts,size_t role,const SourceMap& map)
{
    auto& part=parts[role];
    if(!part.available || !heldPart(int(role)) || map.presence[role]<.29f ||
       map.activity[role]<.10f)return false;
    Bed bed(map,role);
    auto starts=bed.changes();
    if(starts.size()<2 || starts.size()>bed.level.size()/32)return false;
    const bool electronic=role==pad;
    std::vector<Played> replacement;
    int regions=0,accepted=0;
    for(size_t segment=0;segment<starts.size();++segment)
    {
        int t=starts[segment];
        int end=segment+1==starts.size()?int(bed.level.size()):starts[segment+1];
        if(t<8 && segment==0)t=0;
        const int from=t+3,to=end-3;
        if(to-from<20)continue;
        Bed::Row votes{},coverage{};
        for(int i=from;i<to;++i)
            for(size_t k=0;k<votes.size();++k)
            {
                const auto y=bed.level[size_t(i)][k];
                votes[k]+=y;
                coverage[k]+=float(y>.14f);
            }
        // Corroborate each proposed pitch with the original attacks.
        std::array<const Played*,keys> nearNote{};
        std::array<float,keys> support{};
        std::array<float,21> anchors{};
        for(auto& original:parts)
        {
            auto& line=original.original;
            for(auto e=near(line.begin(),line.end(),t*20-215);e!=line.end() && e->start<=t*20+208;++e)
            {
                if(e->key<firstKey || e->key>=firstKey+keys)continue;
                const auto key=size_t(e->key-firstKey);
                float value=(.25f+.75f*e->onset)*e->confidence;
                if(isBass(original.family) && original.family!=part.family)value*=.18f;
                if(value>support[key]){support[key]=value;nearNote[key]=&*e;}
                for(int j=0;j<int(anchors.size());++j)
                {
                    const auto lag=std::abs(e->start-(t+j-10)*20);
                    if(lag<65)
                    {
                        const float q=1.f-lag/65.f;
                        anchors[size_t(j)]+=q*q*value*(votes[key]>.078f*(to-from)?.90f:.34f);
                    }
                }
            }
        }
        for(size_t k=0;k<votes.size();++k)
        {
            const auto span=float(to-from);
            votes[k]=votes[k]/span*(.60f+.40f*coverage[k]/span);
            if(support[k]>.26f)votes[k]*=1.14f;
            if(k+firstKey<39 && (parts[bassSynth].available || parts[bassGuitar].available))votes[k]*=.36f;
        }
        float best=-100.f;
        int index=t;
        for(int j=0;j<21;++j)
        {
            const int proposed=t+j-10;
            if(proposed<0 || proposed>=end)continue;
            const auto score=.78f*anchors[size_t(j)]+bed.attack[size_t(proposed)]-.068f*std::abs(j-10);
            if(score>best){best=score;index=proposed;}
        }
        std::array<int,keys> order{};
        std::iota(order.begin(),order.end(),0);
        std::partial_sort(order.begin(),order.begin()+7,order.end(),[&](int a,int b){
            return votes[size_t(a)]>votes[size_t(b)];
        });
        const auto peak=votes[size_t(order[0])];
        if(peak<.20f)continue;
        ++regions;
        std::vector<int> pitches;
        float prior=peak;
        for(size_t j=0;j<7;++j)
        {
            const auto k=size_t(order[j]);
            const bool owned=support[k]>.22f;
            const auto minimum=electronic && !owned?.465f:owned?.248f:.355f;
            if(votes[k]<std::max(.111f,minimum*peak))continue;
            if(j>=3 && !owned && votes[k]<prior*.62f && votes[k]<.47f*peak)break;
            bool clash=false;
            for(int other:pitches)
                if(std::abs(other-int(k))<2 && votes[k]<votes[size_t(other)]*.58f && !owned)clash=true;
            if(clash)continue;
            prior=votes[k];
            pitches.push_back(int(k));
        }
        if(pitches.size()<2 || pitches.size()>6)continue;
        ++accepted;
        int stop=end;
        float maxEnergy=0;
        for(int j=from;j<to;++j)
        {
            float total=0;
            for(int k:pitches)total+=bed.level[size_t(j)][size_t(k)];
            maxEnergy=std::max(maxEnergy,total);
            if(total>maxEnergy*.41f)stop=j+1;
        }
        stop=std::clamp(stop,index+4,end);
        for(auto pitch:pitches)
        {
            auto k=size_t(pitch);
            Played e{};
            if(nearNote[k])e=*nearNote[k];
            else
            {
                e.partials[0]=.79f;e.partials[1]=.41f;e.partials[2]=.21f;
                e.width=.15f;e.strength=.65f;
            }
            e.key=firstKey+pitch;
            e.start=nearNote[k] && std::abs(e.start-index*20)<32?e.start:index*20;
            e.end=std::max(e.start+110,stop*20);
            e.confidence=std::min(.97f,.6f+votes[k]*.54f);
            e.sustain=.87f;
            e.level=std::max(.004f,e.level)*.54f+votes[k]*.024f;
            e.family.fill(0.f);
            e.family[size_t(part.family)]=std::clamp(.40f+votes[k],.52f,.98f);
            e.proposal=!nearNote[k] && votes[k]<.29f;
            replacement.push_back(e);
        }
    }
    if(accepted<2 || accepted*4<regions*3 || replacement.size()<5)return false;
    if(!part.original.empty() && (replacement.size()>part.original.size()*4 ||
       replacement.size()*6<part.original.size()))return false;
    std::stable_sort(replacement.begin(),replacement.end(),[](auto& a,auto& b){return a.start<b.start;});
    part.guide.notes=std::move(replacement);
    part.guide.chords=true;
    return true;
}

// Avoid dividing the keys of a chord among several players. Compare
// both gates and stereo placement. True doubles generally have a different
// gate or an independently supported tone. Wind melodies can instead be
// fragmented between two similar voices, with almost no overlap.
inline void reconcile(std::vector<Line>& lines,const Selection& options)
{
    using Votes=std::array<float,pitchedFamilies>;
    const auto summary=[](const auto& notes){
        Votes support{};
        float weight=0;
        std::vector<float> location;
        for(auto& e:notes)
        {
            if(e.proposal)continue;
            for(size_t k=0;k<support.size();++k)
                support[k]+=.70f*e.ensemble.family[k]+.30f*e.factory.family[k];
            location.push_back(e.pan);
            ++weight;
        }
        for(auto& p:support)p/=std::max(1.f,weight);
        float position=0;
        if(!location.empty())
        {
            auto centre=location.begin()+location.size()/2;
            std::nth_element(location.begin(),centre,location.end());
            position=*centre;
        }
        return std::pair{support,position};
    };
    for(auto& extra:lines)
    {
        if(extra.drums || extra.chords || extra.notes.empty() || isBass(extra.family))continue;
        const auto [own,at]=summary(extra.notes);
        for(auto& line:lines)
        {
            if(line.drums || line.chords || isBass(line.family) || &line==&extra ||
               extra.notes.size()*2>line.notes.size() || line.notes.size()<6)continue;
            const auto [main,centre]=summary(line.notes);
            const auto k=size_t(line.family),j=size_t(extra.family);
            const bool winds=isWind(line.family) && isWind(extra.family);
            if(std::abs(centre-at)>(winds?.14f:.089f))continue;
            int together=0,paired=0;
            for(auto& e:extra.notes)
            {
                bool hit=false,similar=false;
                for(auto p=near(line.notes.begin(),line.notes.end(),e.start-56);
                    p!=line.notes.end() && p->start<=e.start+56;++p)
                {
                    hit=true;
                    if(std::abs(e.end-p->end)<155 && std::abs(e.pan-p->pan)<.14f)similar=true;
                }
                if(hit)++together;
                if(similar)++paired;
            }
            const bool sameChord=together>=extra.notes.size()*.86 && paired>=extra.notes.size()*.53 &&
                own[k]>.12f && own[k]>own[j]*.90f && main[k]>main[j]*1.24f;
            const bool brokenLine=winds && extra.notes.size()<=line.notes.size()*.46 &&
                together<=extra.notes.size()*.46 && own[k]>.12f && own[k]>.72f*own[j] && main[k]>.27f &&
                main[j]<.44f*main[k];
            if(!sameChord && !brokenLine)continue;
            std::vector<Played> additions;
            for(auto& e:extra.notes)
            {
                bool shared=false;
                for(auto p=near(line.notes.begin(),line.notes.end(),e.start-82);
                    p!=line.notes.end() && p->start<=e.start+82;++p)
                    if(p->key==e.key || (brokenLine && std::abs(p->start-e.start)<43))
                    {shared=true;break;}
                if(!shared)additions.push_back(e);
            }
            line.notes.insert(line.notes.end(),additions.begin(),additions.end());
            std::stable_sort(line.notes.begin(),line.notes.end(),[](auto& a,auto& b){return a.start<b.start;});
            selectVoice(line,line.family,options);
            extra.notes.clear();
            break;
        }
    }
    std::erase_if(lines,[](auto& l){return l.notes.empty();});
}

inline bool makeGuide(Arrangement& mix,const SourceMap& map,const Selection& opts)
{
    if(map.frames.empty() || opts.solo || opts.instrument>=0 || !opts.harmony)return false;
    Parts parts{};
    size_t count=0,voiced=0;
    for(auto& line:mix.lines)
    {
        if(line.drums)continue;
        ++voiced;
        auto& part=parts[size_t(sourceGroup(line.family))];
        // Preserve independently matched sounds within a family.
        if(part.family>=0)return false;
        part.family=line.family;
        part.certainty=line.confidence;
        part.original=line.notes;
        count+=line.notes.size();
    }
    if(!voiced || count<6)return false;
    const bool uncertain=voiced==1 && !mix.lines.front().drums && opts.stem!="other";
    if(uncertain && mix.lines.front().confidence>.48f)return false;
    events(parts,map);
    qualify(parts,map,opts.stem=="other" && opts.separateBass);
    if(uncertain)
    {
        int heard=0;
        for(size_t k=0;k<roles;++k)
            if(parts[k].available && map.presence[k]>.22f && parts[k].separate>=4 && map.activity[k]>.05f)++heard;
        if(heard<2)return false;
    }
    // Arpeggiated and struck synth attacks can also resemble piano and
    // mallet attacks. Require an independent set of strikes on the keys.
    if(parts[pluck].available && parts[piano].original.empty() && map.presence[piano]<.25f
       && map.activity[piano]<map.activity[pluck]*.56f)parts[piano].available=false;
    if(std::count_if(parts.begin(),parts.end(),[](const auto& p){return p.available;})<2)return false;
    int changes=0;
    for(size_t k=0;k<roles;++k)
        if(chordGuide(parts,k,map))++changes;
    for(size_t original=0;original<roles;++original)
    {
        auto& initial=parts[original];
        for(auto& note:initial.original)
        {
            bool inBed=false;
            if(initial.guide.chords)
            {
                auto& held=initial.guide.notes;
                for(auto e=near(held.begin(),held.end(),note.start-9000);
                    e!=held.end() && e->start<=note.start+165;++e)
                    if(e->key==note.key && e->end>=note.start-160){inBed=true;break;}
                if(inBed)continue;
            }
            const auto estimates=attribution(note,map);
            float strongest=0;
            auto winner=original;
            for(size_t j=0;j<roles;++j)
            {
                const auto& part=parts[j];
                if(!part.available || part.guide.chords)continue;
                auto& spans=part.spans;
                float hit=0;
                for(auto it=near(spans.begin(),spans.end(),note.start-106);
                    it!=spans.end() && it->start<=note.start+106;++it)
                    hit=std::max(hit,association(note,*it));
                const bool solo=initial.guide.chords && !isBass(part.family) && (part.family==guitar ||
                    isWind(part.family) || part.family==violin || part.family==lead);
                if(j!=original && hit<.127f && estimates[j]<.35f && !solo)continue;
                float confidence=note.family[size_t(part.family)];
                float colour=0;
                for(size_t id=0;id<note.touch.identity.size();++id)
                    if(size_t(sourceGroup(int(id)))==j)colour+=note.touch.identity[id];
                float value=estimates[j]*.48f+hit*.63f+.36f*confidence+.20f*note.touch.weight*colour;
                if(solo && note.onset>.23f && note.end-note.start>=94)
                    value+=.28f+.16f*note.sustain;
                if(j==original)value+=.076f+.085f*initial.certainty;
                if(j==original && (j==bassSynth || j==bassGuitar) && note.key<50)value+=.24f;
                if(j!=original && j==bassGuitar && note.key>57)value-=.25f;
                if(value>strongest){strongest=value;winner=j;}
            }
            if(initial.guide.chords && (winner==original || strongest<.30f))continue;
            if(winner!=original)++changes;
            parts[winner].guide.notes.push_back(note);
        }
    }

    for(size_t k=0;k<roles;++k)
    {
        auto& part=parts[k];
        if(!part.available)continue;
        auto& guide=part.guide;
        auto& placed=guide.notes;
        if(guide.chords)
        {
            part.family=relatedVoice(placed,part.family);
            guide.traced=true;
            selectVoice(guide,part.family,opts);
            continue;
        }
        auto earlier=[](auto& a,auto& b){return a.start<b.start;};
        std::stable_sort(placed.begin(),placed.end(),earlier);
        const bool held=heldPart(int(k));
        const bool newLayer=part.original.empty();
        std::vector<Played> additions;
        for(auto& s:part.spans)
        {
            if(s.score<(newLayer?.235f:.35f))continue;
            const int duration=s.stop-s.start;
            if(held && duration<236 && s.onset<.37f)continue;
            if(s.onset<s.rival*.67f && duration<300)continue;
            if(s.onset<.106f && (!held || duration<350))continue;
            Played* anchor=nullptr;
            for(auto e=near(placed.begin(),placed.end(),s.start-92);e!=placed.end() && e->start<=s.start+92;++e)
                if(e->key==s.key && (!anchor || std::abs(e->start-s.start)<std::abs(anchor->start-s.start)))anchor=&*e;
            if(anchor)
            {
                if(held && duration>475 && s.activity>.45f && anchor->end+145<s.stop)
                    anchor->end=s.stop;
                continue;
            }
            // A candidate can support a simultaneous, differently gated
            // instrument. Avoid cloning the same transient across tracks.
            const Played* match=nullptr;
            for(auto& p:parts)
            {
                auto& original=p.original;
                for(auto e=near(original.begin(),original.end(),s.start-98);
                    e!=original.end() && e->start<=s.start+98;++e)
                    if(e->key==s.key && (!match || std::abs(e->start-s.start)<std::abs(match->start-s.start)))match=&*e;
            }
            if(match && std::abs(match->end-s.stop)<std::max(130,duration/3))continue;
            if(!newLayer && !match && (s.score<.41f || s.onset<.34f))continue;
            if(!match && s.onset<.15f && duration<359)continue;
            Played e;
            if(match)e=*match;
            else
            {
                e.key=s.key;
                e.start=s.start;
                e.pan=placed.empty()?0.f:placed[placed.size()/2].pan;
                e.partials[0]=.88f;e.partials[1]=.34f;e.partials[2]=.16f;
                e.strength=.6f;
                e.velocity=78;
                e.level=.038f;
            }
            e.end=std::max(s.stop,e.start+38);
            if(!match)
            {
                e.touch=touch::estimate(e,map);
                if(e.touch.weight>.67f && std::abs(e.touch.pan-e.pan)<.12f)
                    e.pan+=.35f*(e.touch.pan-e.pan);
            }
            e.confidence=std::clamp(.46f+.42f*s.score,.47f,.78f);
            e.onset=s.onset;
            e.family[size_t(part.family)]=std::clamp(s.score+.24f,.35f,.91f);
            e.clarity=0;
            e.proposal=true;
            additions.push_back(std::move(e));
        }
        if(newLayer && additions.size()+placed.size()<3)
        {
            if(!placed.empty())return false;
            part.available=false;
            continue;
        }
        if(newLayer)changes+=int(additions.size());
        placed.insert(placed.end(),additions.begin(),additions.end());
        std::stable_sort(placed.begin(),placed.end(),earlier);
        if(placed.empty())continue;
        std::array<int,128> previous{};
        for(size_t j=0;j<placed.size();++j)
        {
            auto& e=placed[j];
            auto& before=previous[size_t(e.key)];
            if(before)
            {
                auto& prior=placed[size_t(before-1)];
                prior.end=std::min(prior.end,e.start-1);
            }
            before=int(j)+1;
        }
        std::erase_if(placed,[](auto& e){return e.end-e.start<22;});
        if(placed.empty())continue;
        part.family=relatedVoice(placed,part.family);
        guide.traced=true;
        selectVoice(guide,part.family,opts);
        guide.confidence=std::max(guide.confidence,part.certainty);
    }
    if(!changes)return false;
    for(auto& p:parts)
        if(!p.original.empty() && p.guide.notes.empty())return false;
    std::vector<Line> result;
    for(auto& line:mix.lines)
        if(line.drums)result.push_back(line);
    auto start=result.size();
    for(auto& p:parts)
        if(p.available && !p.guide.notes.empty())result.push_back(std::move(p.guide));
    reconcile(result,opts);
    if(result.size()-start<2)return false;
    std::stable_sort(result.begin()+start,result.end(),[](auto& a,auto& b){
        return isBass(a.family) && !isBass(b.family);
    });
    mix.lines=std::move(result);
    mix.layered=true;
    return true;
}
} // namespace aims::rebuild::performance::tracing
