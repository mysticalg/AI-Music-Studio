#pragma once
#include "RecurringVoices.h"

// A quieter layer can have gaps where a simultaneous brighter instrument
// masks its attack. Infer a transposition from *independent* matches, then
// check for the quiet instrument again at the other player's onsets. This
// only proposes a competing take. The full mix decides whether to keep it.
namespace aims::rebuild::performance::repetition
{
struct Part
{
    size_t slot=0;
    std::shared_ptr<Line> line;
    std::vector<Attack> hits;
    std::vector<const Played*> roots;
    int gap=0;

    Part(size_t index,const std::shared_ptr<Line>& take,std::vector<Attack>&& measured)
        :slot(index),line(take),hits(std::move(measured))
    {
        for(auto& n:take->notes)
        {
            if(roots.empty() || n.start!=roots.back()->start)roots.push_back(&n);
            else gap=n.key-roots.back()->key;
        }
    }
    // Early agreement in pitch, time and phase. Pick the best probe at
    // this position irrespective of gate, velocity or microphone angle.
    float weight(int start,int key) const
    {
        const int centre=start*16;
        auto it=std::lower_bound(hits.begin(),hits.end(),centre-448,
            [](const Attack& h,int t){return h.sample<t;});
        float best=0;
        for(;it!=hits.end() && it->sample<=centre+448;++it)
        {
            if(it->key!=key || it->phase<=0 || it->agreement<=0)continue;
            const auto distance=(it->sample-centre)/224.f;
            const auto score=std::pow(it->support*it->support*it->agreement*it->phase,.4f);
            best=std::max(best,score*std::exp(-.5f*distance*distance));
        }
        return best;
    }
};

struct Link
{
    const Part* guide=nullptr;
    int shift=0,delay=0;
    float reliability=0;
};

inline Link companion(const Part& source,const std::vector<Part>& parts)
{
    Link best;
    if(source.roots.size()<12 || source.line->responseSupport<.45f)return best;
    for(auto& guide:parts)
    {
        if(&guide==&source || guide.slot==source.slot || guide.roots.size()<24 ||
           guide.line->responseVotes<17 || guide.line->responseSupport<.49f ||
           guide.roots.size()*5<source.roots.size()*4)continue;
        constexpr int range=48;
        std::array<int,range*2+1> count{};
        std::vector<std::pair<const Played*,const Played*>> pairs;
        size_t from=0;
        for(auto* n:source.roots)
        {
            while(from<guide.roots.size() && guide.roots[from]->start<n->start-22)++from;
            if(from>=guide.roots.size())break;
            auto* g=guide.roots[from];
            if(g->start>n->start+22 || std::abs(n->key-g->key)>range)continue;
            ++count[size_t(n->key-g->key+range)];
            pairs.emplace_back(n,g);
        }
        auto found=std::max_element(count.begin(),count.end());
        const int shift=int(found-count.begin())-range;
        if(*found<11 || *found<.72f*source.roots.size())continue;
        std::array<int,128> positions{};
        std::vector<int> delays;
        float strength=0;
        for(auto [n,g]:pairs)
        {
            if(n->key-g->key!=shift)continue;
            ++positions[size_t(n->key)];
            delays.push_back(n->start-g->start);
            strength+=clip(source.weight(n->start,n->key)/.062f);
        }
        if(std::count_if(positions.begin(),positions.end(),[](int n){return n>=3;})<2 ||
           strength<.32f*delays.size())continue;
        std::sort(delays.begin(),delays.end());
        const auto middle=delays.size()/2;
        if(delays[delays.size()*3/4]-delays[delays.size()/4]>13)continue;
        const auto fraction=float(*found)/source.roots.size();
        const auto trust=fraction*(.45f+.55f*guide.line->responseSupport)*
            (.75f+.25f*clip(guide.line->responseVotes/60.f));
        if(trust>best.reliability)best={&guide,shift,delays[middle],trust};
    }
    return best;
}

inline std::shared_ptr<Line> together(const Part& target,const Link& link,int length)
{
    if(!link.guide)return {};
    auto& roots=link.guide->roots;
    struct Match
    {
        const Played* played=nullptr;
        float score=0;
        int time=0,key=0;
    };
    std::vector<Match> match(roots.size());
    std::array<int,128> witnessed{};
    int lo=length,hi=0,common=0;
    size_t pos=0;
    std::vector<int> gates;
    for(size_t j=0;j<roots.size();++j)
    {
        auto* g=roots[j];
        auto& event=match[j];
        event.key=g->key+link.shift;
        event.time=g->start+link.delay;
        if(event.key<firstKey || event.key+target.gap>=firstKey+keys)continue;
        while(pos<target.roots.size() && target.roots[pos]->start<event.time-25)++pos;
        if(pos<target.roots.size() && target.roots[pos]->start<=event.time+25)
        {
            auto* n=target.roots[pos];
            if(n->key==event.key)
            {
                event.played=n;
                gates.push_back(n->end-n->start);
                ++common;
            }
        }
        event.score=target.weight(event.time,event.key);
        if(target.gap)event.score=std::max(event.score,target.weight(event.time,event.key+target.gap));
        if(event.played || event.score>.007f)
        {
            ++witnessed[size_t(event.key)];
            lo=std::min(lo,event.time);
            hi=std::max(hi,event.time);
        }
    }
    if(common<10 || std::count_if(witnessed.begin(),witnessed.end(),[](int n){return n>=3;})<3)return {};
    std::sort(gates.begin(),gates.end());
    const int gate=gates[gates.size()/2];
    auto out=std::make_shared<Line>(*target.line);
    out->notes.clear();
    int added=0;
    auto add=[&](Played n)
    {
        n.start=std::max(0,n.start);
        if(n.start+18>=length)return;
        n.end=std::clamp(n.end,n.start+18,length);
        for(auto i=out->notes.rbegin();i!=out->notes.rend() && i->end>=n.start;++i)i->end=n.start-2;
        out->notes.push_back(n);
        if(target.gap)
        {
            n.key+=target.gap;
            out->notes.push_back(n);
        }
    };
    pos=0;
    for(size_t i=0;i<match.size();++i)
    {
        auto& event=match[i];
        while(pos<target.roots.size() && target.roots[pos]->start<event.time-30)
            add(*target.roots[pos++]);
        if(event.key<firstKey || event.key+target.gap>=firstKey+keys)continue;
        if(event.played)
        {
            add(*event.played);
            if(pos<target.roots.size() && target.roots[pos]==event.played)++pos;
            continue;
        }
        if(event.time<lo-320 || event.time>hi+320 || witnessed[size_t(event.key)]<3)continue;
        // A gap where the second part drops out is different from a
        // quiet articulation surrounded by confirmed notes.
        int nearby=0;
        for(size_t j=i>4?i-4:0;j<std::min(match.size(),i+5);++j)
        {
            if(j==i || std::abs(match[j].time-event.time)>980)continue;
            if(match[j].played || match[j].score>.005f)++nearby;
        }
        if(nearby<2 || (event.score<.0028f && (nearby<4 || event.score<.00035f)))continue;
        if(pos<target.roots.size() && target.roots[pos]->start<=event.time+30)
        {
            if(event.score<.031f && target.roots[pos]->onset>.088f)continue;
            ++pos;
        }
        Played n=*roots[i];
        n.key=event.key;
        n.start=event.time;
        n.end=n.start+gate;
        n.confidence=clip(.38f+.34f*link.reliability+event.score);
        n.onset=event.score;
        add(n);
        ++added;
    }
    while(pos<target.roots.size())add(*target.roots[pos++]);
    if(added<3)return {};
    out->aligned=common;
    out->recovered=int(out->notes.size());
    return out;
}
} // namespace aims::rebuild::performance::repetition
