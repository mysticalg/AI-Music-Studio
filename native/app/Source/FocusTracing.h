#pragma once

// Independent readings of the accompaniment. The spatial prompt is inferred
// from phase-consistent partials in the recording. The role prompt is supplied
// by the first-pass source estimates. Require agreement on *which* notes were
// played before treating a new prediction as an additional instrument.
namespace aims::rebuild::performance::tracing
{
struct Passage
{
    std::vector<Played> notes;
    std::array<float,pitchedFamilies> family{};
    float pan=0,weight=0,support=0,power=0;
    int agree=0,attacks=0;
};
using Passages=std::array<Passage,roles>;
inline void readPassage(Passages& parts,const Reading& r,const SourceMap& map)
{
    const int n=int(r.frames.size());
    if(n<4 || r.role<0 || r.role>=int(roles) || r.mass<.011f)return;
    const auto group=size_t(r.role);
    const auto family=familyFor(r.role);
    auto& part=parts[group];
    const bool chord=heldPart(r.role);
    std::vector<const Reading*> directions;
    auto it=std::lower_bound(map.readings.begin(),map.readings.end(),r.first,
        [](const auto& item,int t){return item.first<t;});
    for(;it!=map.readings.end() && it->first==r.first;++it)
        if(it->role<0 && it->frames.size()==r.frames.size())directions.push_back(&*it);
    std::array<float,pitchedFamilies> id{};
    float strength=0;
    for(auto& frame:r.frames)
    {
        strength+=frame.identity[group];
        for(size_t j=0;j<id.size();++j)id[j]+=frame.identity[j+maskGroups];
    }
    strength/=255.f*n;
    if(strength<.071f)return;
    for(size_t j=0;j<id.size();++j)part.family[j]+=id[j];
    part.support+=n*strength;
    part.power+=n*r.mass;
    for(size_t k=0;k<keys;++k)
    {
        const auto data=[&](int t)->const FocusFrame::Key&{
            return r.frames[size_t(std::clamp(t,0,n-1))].pitches[k];
        };
        auto active=[&](int t){return (data(t-1).held+data(t).held+data(t+1).held)/765.f;};
        const auto pitch=int(k)+firstKey;
        int previous=-12;
        for(int i=0;i<n-1;++i)
        {
            if(data(i).onset<(chord?49:57) || i-previous<3)continue;
            int peak=0;
            bool best=true;
            for(int j=std::max(i-3,0);j<=std::min(i+6,n-1);++j)
            {
                if(j<=i+3 && data(j).onset>data(i).onset)best=false;
                if(j>=i)peak=std::max(peak,int(data(j).held));
            }
            if(!best || (peak<87 && data(i).onset<133))continue;
            int end=i+2;
            for(;end<n && active(end)>.26f;++end)
            {
                if(end>=i+3 && data(end).onset>=68 && data(end).onset>=data(end-1).onset &&
                   data(end).onset>=data(end+1).onset)break;
                if(data(end).release>126 && active(end+2)<.37f)break;
            }
            if(end-i<3 && peak<133)continue;
            previous=i;
            const auto length=end-i;
            const auto onset=data(i).onset/255.f;
            const auto held=peak/255.f;
            float identity=0,share=0,vel=0;
            for(int t=i;t<end;++t)
            {
                identity+=r.frames[size_t(t)].identity[group]/255.f;
                share+=data(t).share/255.f;
                vel+=data(t).velocity*.5f;
            }
            identity/=length;
            share/=length;
            if(identity<.10f || (held<.48f && share<.10f))continue;
            float bestAngle=0,pan=0;
            for(auto angle:directions)
            {
                const auto& z=angle->frames;
                int gate=0,hit=0;
                float match=0;
                for(int t=std::max(0,i-2);t<std::min(i+7,n);++t)
                {
                    if(t<=i+2)hit=std::max(hit,int(z[size_t(t)].pitches[k].onset));
                    if(t>=i)gate=std::max(gate,int(z[size_t(t)].pitches[k].held));
                    match=std::max(match,z[size_t(t)].identity[group]/255.f);
                }
                const float score=(.48f*gate+.52f*hit)/255.f*(.59f+.41f*std::min(1.f,match*3.f));
                if(score>bestAngle){bestAngle=score;pan=angle->pan;}
            }
            const bool paired=bestAngle>.184f;
            const auto score=.36f*held+.28f*onset+.16f*identity+.12f*share+.18f*bestAngle;
            if(score<(chord?.31f:.32f))continue;
            Played note;
            note.key=pitch;
            note.start=(r.first+i)*20;
            note.end=(r.first+end)*20;
            note.onset=onset;
            note.strength=held;
            note.sustain=std::min(1.f,held*1.21f);
            note.confidence=std::min(.91f,.28f+.77f*score);
            note.level=.014f+.038f*share;
            note.velocity=std::clamp(vel/length,28.f,117.f);
            note.partials[0]=.89f;note.partials[1]=.34f;note.partials[2]=.19f;
            note.family[size_t(family)]=identity;
            note.touch=touch::estimate(note,map);
            note.pan=paired?pan:note.touch.pan;
            note.width=std::abs(note.pan);
            note.proposal=true;
            if(paired)
            {
                ++part.agree;
                part.pan+=bestAngle*pan;
                part.weight+=bestAngle;
            }
            if(onset>.32f && held>.47f)++part.attacks;
            part.notes.push_back(note);
        }
    }
}

inline bool focusParts(Arrangement& mix,const SourceMap& map,const Selection& opts)
{
    if(map.readings.empty() || !opts.harmony || opts.solo || opts.instrument>=0)return false;
    Passages parts{};
    for(auto& r:map.readings)readPassage(parts,r,map);
    bool changed=false;
    for(size_t group=0;group<parts.size();++group)
    {
        auto& part=parts[group];
        const int size=int(part.notes.size());
        if(size<4)continue;
        const float strength=part.support/float(map.frames.size());
        const float mass=part.power/float(map.frames.size());
        int family=familyFor(int(group));
        if(isBass(family) && opts.separateBass)continue;
        const auto index=std::max_element(part.family.begin(),part.family.end());
        const int guess=int(index-part.family.begin());
        if(sourceGroup(guess)==int(group))family=guess;
        auto& lines=mix.lines;
        const bool exists=std::any_of(lines.begin(),lines.end(),[&](auto& l){
            return sourceGroup(l.family)==int(group) || (isWind(l.family) && isWind(family)) ||
                (isBass(l.family) && isBass(family));
        });
        if(exists || lines.size()>=7)continue;
        std::stable_sort(part.notes.begin(),part.notes.end(),[](auto& a,auto& b){return a.start<b.start;});
        int disjoint=0,independent=0;
        for(auto& e:part.notes)
        {
            bool same=false,shared=false;
            for(auto& l:lines)
            {
                if(l.drums)continue;
                for(auto it=near(l.notes.begin(),l.notes.end(),e.start-81);
                    it!=l.notes.end() && it->start<=e.start+81;++it)
                {
                    if(it->key!=e.key)continue;
                    shared=true;
                    if(std::abs(e.end-it->end)<std::max(145,(e.end-e.start)/3))same=true;
                }
            }
            if(!shared)++disjoint;
            if(!same)++independent;
        }
        const bool local=part.agree>=3 && part.agree*3>=size;
        const bool distinct=disjoint>=3 && 5*disjoint>=size && 2*independent>=size;
        const bool active=mass>.021f && strength>.16f && part.attacks*3>=size;
        const bool certain=strength>.36f && mass>.036f && part.attacks>=3;
        if(!distinct || !active || (!local && !certain))continue;
        Line l;
        l.notes=std::move(part.notes);
        l.traced=true;
        selectVoice(l,family,opts);
        if(part.weight>0 && local)
        {
            const float position=1.27324f*std::atan(part.pan/part.weight);
            l.pan=std::clamp(position,-.9f,.9f);
            l.width=std::abs(part.pan/part.weight);
        }
        l.confidence=std::min(.75f,.24f+.68f*strength);
        lines.push_back(std::move(l));
        changed=true;
    }
    return changed;
}
} // namespace aims::rebuild::performance::tracing
