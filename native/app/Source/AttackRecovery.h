#pragma once
#include "PresetMatch.h"
#include <algorithm>
#include <cmath>
#include <memory>

// Compare *attacks* on the original mix with the pitched material that
// survived separation. A proposal must win a render comparison against
// the unmodified performance before any changes reach the MIDI track.
namespace aims::rebuild::performance::presets
{
inline int milliseconds(const Attack& a){return (a.sample+8)/16;}
struct Links
{
    std::vector<int> attack;
    std::vector<int> played;
    float strength=0;
    int count=0;
};
inline Links pair(const std::vector<Played>& line,const Patch& patch)
{
    struct Edge{size_t a,b;float grade;};
    std::vector<Edge> edges;
    const auto& hits=patch.notes;
    for(size_t i=0;i<hits.size();++i)
    {
        const auto& hit=hits[i];
        const int at=milliseconds(hit);
        auto next=std::lower_bound(line.begin(),line.end(),at-78,
            [](const Played& e,int t){return e.start<t;});
        for(;next!=line.end() && next->start<=at+78;++next)
        {
            if(next->key!=hit.key)continue;
            const auto d=float(next->start-at)/40.f;
            edges.push_back({i,size_t(next-line.begin()),hit.support/(1.f+.42f*d*d)});
        }
    }
    std::sort(edges.begin(),edges.end(),[](auto& a,auto& b){return a.grade>b.grade;});
    Links links;
    links.attack.resize(line.size(),-1);
    links.played.resize(hits.size(),-1);
    for(const auto& e:edges)
    {
        if(links.attack[e.b]>=0 || links.played[e.a]>=0)continue;
        links.attack[e.b]=int(e.a);
        links.played[e.a]=int(e.b);
        if(hits[e.a].support>.245f)
        {
            ++links.count;
            links.strength+=e.grade*std::sqrt(e.grade);
        }
    }
    return links;
}

inline const Patch* plausible(const Line& line,const Selection& options,const ResponseMatch& prior,Links& links)
{
    if(!options.survey || line.drums || line.notes.size()<3 || options.requested.program>=0 ||
       !line.voicing.empty() || line.fingerprint.custom || line.stem=="vocals" ||
       std::any_of(line.notes.begin(),line.notes.end(),[](auto& e){return e.slide;}))return nullptr;
    const Patch* result=nullptr;
    float best=0;
    const bool layered=!options.solo && line.stem!="bass" && !line.stem.empty();
    for(const auto& patch:layered?options.survey->phrases:options.survey->patches)
    {
        const auto& match=patch.match;
        const auto family=programFamily(match.program);
        if(patch.evidence<.65f || match.support<.43f || (match.recipe && !options.autoInserts) ||
           (options.instrument>=0 && family!=options.instrument))continue;
        const auto same=family==line.family;
        const auto similar=same || (isWind(family) && isWind(line.family)) ||
            (isBass(family) && isBass(line.family)) || sourceGroup(family)==sourceGroup(line.family);
        const bool direct=match.program==prior.program && prior.recipe==match.recipe;
        // Do not bypass the soloist checks in recognise() when the
        // whole-recording survey happens to suggest the same attacks.
        if(options.solo && line.stem.empty() && !direct && (!same || match.recipe))continue;
        if(!similar && !direct && !match.recipe)continue;
        if(!similar && !direct && (line.chords || match.support<.58f || patch.evidence<2.f))continue;
        auto found=pair(line.notes,patch);
        if(found.count<3 || found.strength<.85f)continue;
        // An isolated metal bar may line up perfectly with the sustained
        // pitch of a different bar. Verify the phrase, not just the few
        // notes for which a similar probe happens to be available.
        if(options.solo && line.family==mallets && line.fingerprint.partials[1]>.93f &&
           found.count*2<int(line.notes.size()) && !direct)continue;
        const auto coverage=float(found.count)/std::max(1.f,float(std::min(line.notes.size(),patch.notes.size())));
        if(coverage<(direct?.16f:similar?.28f:.54f))continue;
        const float score=found.strength*(.61f+.45f*coverage)*
            (direct?1.76f:same?1.22f:similar?1.f:.78f);
        if(score<=best)continue;
        best=score;
        result=&patch;
        links=std::move(found);
    }
    return result;
}

inline float localLevel(const Analysis& a,int ms)
{
    const auto start=std::max(0,ms/20);
    float rms=0;
    for(int k=start;k<start+6 && k<int(a.spectrum.size());++k)
        rms=std::max(rms,a.spectrum[size_t(k)].rms);
    return rms;
}

inline bool fill(const Attack& hit,Played& e,const Line& original,const Analysis& a,
                 const std::vector<const Played*>& anchors,bool mono,int length)
{
    const int time=milliseconds(hit);
    if(time>length-40 || anchors.empty())return false;
    const Played* donor=nullptr;
    float distance=1.e6f;
    for(auto candidate:anchors)
    {
        const auto d=.80f*std::abs(candidate->key-hit.key)+std::abs(candidate->start-time)/830.f;
        if(d<distance){donor=candidate;distance=d;}
    }
    if(!donor)return false;
    const auto lo=std::min_element(anchors.begin(),anchors.end(),[](auto p,auto q){return p->key<q->key;});
    const auto hi=std::max_element(anchors.begin(),anchors.end(),[](auto p,auto q){return p->key<q->key;});
    const auto margin=hit.support>.73f?12:5;
    if(hit.key<(*lo)->key-margin || hit.key>(*hi)->key+margin)return false;
    int end=length;
    auto from=std::lower_bound(original.notes.begin(),original.notes.end(),time-85,
        [](const Played& n,int t){return n.start<t;});
    for(auto it=from;it!=original.notes.end();++it)
    {
        const int dt=it->start-time;
        if(dt>1600)break;
        if(std::abs(dt)<65 && (it->key==hit.key || mono))return false;
        if(dt>=65 && (mono || it->key==hit.key)){end=it->start-3;break;}
    }
    const auto& row=a.series[size_t(hit.key-firstKey)];
    auto first=std::lower_bound(row.begin(),row.end(),time/20-1,
        [](auto& x,int k){return x.frame<k;});
    float audible=0,strength=0,pan=0,mass=0,onset=0;
    int stop=time;
    for(auto it=first;it!=row.end() && it->frame*20<end;++it)
    {
        const auto at=it->frame*20;
        if(at>stop+72 || at-time>3600)break;
        if(at>time+95 && it->onset>.62f)break;
        if(at<time+120)onset=std::max(onset,it->onset);
        if(it->activity>.25f || it->onset>.32f)stop=at+20;
        if(at-time<240)
        {
            audible=std::max(audible,it->activity);
            strength+=it->strength*it->activity;
            pan+=it->pan*it->activity;
            mass+=it->activity;
        }
    }
    const auto local=localLevel(a,time);
    const auto reference=localLevel(a,donor->start);
    if(local<reference*.043f || local<1.e-7f)return false;
    // A newly proposed note needs original phase support and plausible
    // energy on this stem. Negative evidence matters on dense layers.
    if(!row.empty() && audible<.15f && onset<.12f && hit.support<.55f &&
       !original.stem.empty() && !isWind(original.family))return false;
    e=*donor;
    e.proposal=true;
    e.start=time;
    e.key=hit.key;
    int duration=donor->end-donor->start;
    if(stop-time>61 && audible>.31f)
        duration=std::clamp(stop-time,35,std::max(240,duration*2));
    else if(mono)duration=std::min(duration,520);
    e.end=std::min(end,time+std::max(duration,42));
    if(e.end<=time+26)return false;
    e.level*=std::clamp(std::sqrt(local/std::max(reference,1.e-8f)),.65f,1.4f);
    if(mass>.45f)
    {
        e.strength=.58f*e.strength+.42f*strength/mass;
        e.pan=.56f*e.pan+.44f*pan/mass;
    }
    e.confidence=std::clamp(.36f+.53f*hit.support+.10f*audible,.5f,.98f);
    const auto measured=velocityFor(e,original.program,original.trim);
    e.velocity=std::clamp(std::round(.56f*e.velocity+.44f*measured),15.f,124.f);
    e.onset=std::max(onset,hit.support);
    e.tuning=0;
    return true;
}


inline std::shared_ptr<Line> recover(const Analysis& input,const Line& line,
                                     const Patch& patch,const Links& links,bool prune)
{
    const auto family=programFamily(patch.match.program);
    const bool mono=isWind(family) || family==violin || family==uprightBass;
    std::vector<const Played*> anchors;
    const int length=int(input.spectrum.size()*20);
    for(size_t j=0;j<line.notes.size();++j)
        if(links.attack[j]>=0)anchors.push_back(&line.notes[j]);
    if(anchors.size()<3 || (prune && (anchors.size()<5 || anchors.size()*4<line.notes.size() ||
        line.notes.size()==anchors.size() || patch.match.support<.67f)))return {};
    auto result=std::make_shared<Line>(line);
    auto& out=result->notes;
    out.clear();
    for(size_t j=0;j<line.notes.size();++j)
    {
        auto e=line.notes[j];
        if(links.attack[j]>=0)
        {
            const auto& pick=patch.notes[size_t(links.attack[j])];
            const auto t=milliseconds(pick);
            const auto shift=t-e.start;
            if(pick.support>.32f && std::abs(shift)<62 && t<length-21)
            {
                e.start=t;
                e.end=std::min(length,std::max(t+22,e.end+shift/2));
                if(shift)++result->aligned;
            }
        }
        else if(prune && (mono || e.proposal || e.confidence<.60f || e.end-e.start<85))
        {
            ++result->excluded;
            continue;
        }
        out.push_back(std::move(e));
    }
    const auto threshold=patch.match.support>.85f && links.strength>2.4f?.332f:.49f;
    for(size_t j=0;j<patch.notes.size();++j)
    {
        const auto& hit=patch.notes[j];
        if(links.played[j]>=0 || hit.support<threshold)continue;
        if(result->recovered>=std::max(5,2*links.count))break;
        Played e;
        if(!fill(hit,e,line,input,anchors,mono,length))continue;
        if(mono && !out.empty() && out.back().proposal && std::abs(out.back().start-e.start)<70)continue;
        out.push_back(std::move(e));
        ++result->recovered;
    }
    if(prune && !result->excluded)return {};
    if(!result->aligned && !result->recovered && !result->excluded && family==line.family &&
       !patch.match.recipe && patch.match.program==line.program)return {};
    std::stable_sort(out.begin(),out.end(),[](auto& a,auto& b){return a.start<b.start;});
    // Clip only overlapping voices of the same key or a single soloist.
    std::array<int,128> previous{};
    previous.fill(-1);
    for(size_t j=0;j<out.size();++j)
    {
        auto& at=previous[mono?0:size_t(out[j].key)];
        if(at>=0)
        {
            auto& old=out[size_t(at)];
            if(out[j].start-old.start>31)old.end=std::min(old.end,out[j].start-2);
        }
        at=int(j);
    }
    return result;
}
} // namespace aims::rebuild::performance::presets
