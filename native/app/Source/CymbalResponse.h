#pragma once

// A short, bright stroke may be routed to several pads by independent
// drum and room estimates. Look at the high end before resampling and
// test a single performance against all those layers. The model has no
// beat grid. A swung stroke and a rest keep their original times.
namespace closedMetal
{
struct Hit
{
    int ms;
    float power,colour,pan,drop;
};

inline float centre(const std::vector<Hit>& hits,float Hit::*member)
{
    std::vector<float> values;
    for(const auto& h:hits)values.push_back(h.*member);
    return keyboardParts::median(std::move(values));
}

inline std::vector<Hit> attacks(const Signal& source)
{
    const auto& high=source.treble;
    const int end=int(high.size());
    if(end<500)return {};
    std::vector<float> smooth(high.size());
    float peak=0;
    for(int i=1;i<end-1;++i)
    {
        smooth[i]=.25f*(high[i-1].level+high[i+1].level)+.50f*high[i].level;
        peak=std::max(peak,smooth[i]);
    }
    if(peak<1.e-6f)return {};
    std::vector<Hit> hits;
    for(int i=1;i+26<end;++i)
    {
        if(smooth[i]<.065f*peak || smooth[i]<=smooth[i-1] || smooth[i]<smooth[i+1] ||
           high[i].brightness<.57f)continue;
        const auto first=smooth.begin()+std::max(0,i-22);
        if(smooth[i]<*std::max_element(first,smooth.begin()+i+23))continue;
        float before=0,late=0,early=0;
        for(int j=std::max(0,i-10);j<i-4;++j)before+=smooth[j];
        for(int j=i+14;j<i+26;++j)late+=high[j].level;
        for(int j=i;j<i+3;++j)early+=high[j].level;
        const auto drop=std::min(100.f,4.f*early/(late+1.e-12f));
        if(drop<2.35f || smooth[i]<.30f*before)continue;
        // A simultaneous snare can become the peak a few ms after
        // contact. Walk back only to the beginning of this attack.
        int start=i;
        while(start>0 && start>i-7 && high[start-1].level>.17f*smooth[i])--start;
        const auto& edge=high[std::min(start+1,i)];
        if(!hits.empty() && 2*start-hits.back().ms<38)continue;
        hits.push_back({2*start,smooth[i],edge.brightness,edge.position,drop});
    }
    return hits;
}

// A bank of layered rack presets can recognise the same impact many
// times. Before replacing that many parts, require two different, stable
// bass and skin responses as well as the short metal attacks. A sustained
// low note or an isolated tom should not qualify as an electronic kit.
inline Line lowImpacts(const Signal& pcm,bool skin)
{
    Line part;
    auto filtered=pcm.mid;
    if(skin)recurrence::filter(filtered,140.,true);
    recurrence::filter(filtered,skin?360.:115.,false);
    const int frames=int(filtered.size()/32);
    if(frames<500)return {};
    std::vector<float> level(size_t(frames),0.f),body=level;
    for(int i=0;i<frames;++i)
    {
        const auto* chunk=filtered.data()+i*32;
        level[i]=std::sqrt(std::max(0.f,recurrence::inner(chunk,chunk,32)/32.f));
    }
    float peak=0;
    for(int t=0;t<frames;++t)
    {
        for(int j=std::max(0,t-6);j<std::min(frames,t+6);++j)body[t]+=square(level[j]);
        peak=std::max(peak,body[t]);
    }
    if(peak<1.e-10f)return {};
    part.drums=true;
    part.family=pads;
    part.confidence=.82f;
    for(int i=1;i+6<frames;++i)
    {
        if(body[i]<.045f*peak || body[i]<=body[i-1] || body[i]<body[i+1])continue;
        if(body[i]<*std::max_element(body.begin()+std::max(0,i-38),body.begin()+std::min(frames,i+39)))continue;
        if(i+40<frames && body[i+40]>.23f*body[i])return {};
        int start=i;
        while(start>0 && start>i-20 && level[start]>.09f*std::sqrt(body[i]/12.f))--start;
        auto& n=part.notes.emplace_back();
        n.key=skin?2:0;
        n.start=start*2;
        n.end=std::min(n.start+(skin?154:218),frames*2);
        n.strength=std::sqrt(body[i]/peak);
        n.velocity=std::round(106.f*std::sqrt(n.strength));
        n.confidence=n.onset=.80f;
    }
    return part;
}

inline bool compact(const Signal& original,const Signal& drums,const Arrangement& song,Arrangement& alternative)
{
    const auto hits=attacks(original);
    if(hits.size()<12 || centre(hits,&Hit::drop)<6.f || centre(hits,&Hit::colour)<.73f)return false;
    std::vector<int> times;
    for(const auto& h:hits)times.push_back(h.ms);
    size_t total=0,nearby=0;
    int library=-1;
    for(const auto& l:song.lines)
    {
        if(!l.drums || l.waveformFit>.72f)return false;
        if(programFamily(l.program)==pads)library=l.program;
        for(const auto& n:l.notes)
        {
            ++total;
            const auto it=std::lower_bound(times.begin(),times.end(),n.start-42);
            if(it!=times.end() && *it<=n.start+42)++nearby;
        }
    }
    if(library<0 || total<3*hits.size() || nearby<.80*total)return false;
    auto kick=lowImpacts(drums,false),skin=lowImpacts(drums,true);
    if(kick.notes.size()<4 || skin.notes.size()<4)return false;
    // The start of a pitch dive also crosses the snare band.
    std::erase_if(skin.notes,[&](const Played& stroke){
        auto it=std::lower_bound(kick.notes.begin(),kick.notes.end(),stroke.start-28,
                                 [](const Played& n,int t){return n.start<t;});
        return it!=kick.notes.end() && it->start<stroke.start+28;
    });
    if(skin.notes.size()<4 || !sweep::analyse(drums,kick))return false;
    for(auto* part:{&kick,&skin})
    {
        part->stem=song.lines.front().stem;
        part->program=library;
        for(const auto& n:part->notes)
        {
            auto it=std::lower_bound(times.begin(),times.end(),n.start-35);
            if(it==times.end() || *it>n.start+35)return false;
        }
    }
    alternative.lines.push_back(std::move(kick));
    alternative.lines.push_back(std::move(skin));
    return true;
}

inline bool pattern(const Signal& source,const Arrangement& song,Line& hats,Parameters& shape,
                    const Arrangement* crowded=nullptr)
{
    const auto hits=attacks(source);
    if(hits.size()<12)return false;
    const float pan=centre(hits,&Hit::pan);
    const float brightness=centre(hits,&Hit::colour);
    const float decay=centre(hits,&Hit::drop);
    const float volume=centre(hits,&Hit::power);
    if(decay<5.6f || brightness<.695f || volume<1.e-7f)return false;
    std::vector<int> pulse,metal;
    for(const auto& part:song.lines)
    {
        if(!part.drums || part.family!=pads || part.waveformFit>.72f)return false;
        for(const auto& hit:part.notes)
        {
            const int k=triggerKey(hit,part.program,true);
            if(k==36 || k==38)pulse.push_back(hit.start);
            else if(k==42 || k==46 || k==47)metal.push_back(hit.start);
            else return false; // retain open hats, toms, fills and alternate kit pieces
        }
    }
    if(crowded)
        for(const auto& part:crowded->lines)
            for(const auto& n:part.notes)
                if(n.key!=0 && n.key!=2)metal.push_back(n.start);
    if(pulse.size()<6 || metal.size()<6)return false;
    std::sort(pulse.begin(),pulse.end());
    std::sort(metal.begin(),metal.end());
    auto near=[](const auto& list,int t,int radius)
    {
        const auto where=std::lower_bound(list.begin(),list.end(),t-radius);
        return where!=list.end() && *where<=t+radius;
    };
    int coherent=0,supported=0,independent=0;
    std::vector<int> times;
    for(const auto& hit:hits)
    {
        const bool same=std::abs(hit.pan-pan)<.066f && std::abs(hit.colour-brightness)<.083f;
        const bool overlay=near(pulse,hit.ms,22);
        if(!same && !overlay)continue;
        if(same)++coherent;
        if(same && !overlay)++independent;
        if(near(metal,hit.ms,37))++supported;
        times.push_back(hit.ms);
        auto& n=hats.notes.emplace_back();
        n.start=hit.ms;
        n.end=std::min(hit.ms+85,int(source.mid.size()/16));
        n.key=4;
        n.padKey=42;
        n.pan=pan;
        n.onset=n.confidence=same?.93f:.76f;
        n.strength=cap(hit.power/volume,.12f,1.57f);
        n.velocity=std::round(cap(84.f*std::pow(n.strength,.88f),31.f,124.f));
    }
    if(coherent<.60*hits.size() || independent<.21*hits.size() || supported<.33*hits.size())return false;
    // A second regular offbeat line is evidence for a real percussionist.
    // Do not erase it just because another kit can fit the mix.
    const auto agreed=std::count_if(metal.begin(),metal.end(),[&](int t){return near(times,t,42);});
    if(agreed<.74*metal.size())return false;
    hats.drums=true;
    hats.family=pads;
    hats.pan=cap(float(std::atan(pan)*1.27323954),-.94f,.94f);
    hats.stem=song.lines.front().stem;
    hats.confidence=cap(float(coherent)/hits.size());
    hats.recovered=std::max(0,int(times.size())-supported);
    const auto hz=cap(6400.f+20500.f*(brightness-.53f),7400.f,16000.f);
    const auto ms=cap(169.f/std::log(decay),33.f,163.f);
    const float settings[]={100,1200,0,38,hz,74,ms};
    for(size_t i=0;i<std::size(settings);++i)
    {
        const auto& c=mutagen::percussion::controls[i];
        shape["Closed HH "+std::string(c.suffix)]=c.normalised(settings[i]);
    }
    return true;
}
} // namespace closedMetal

bool matchCymbals(const Signal& original,const Signal& drums,const Analysis& a,
                  const Selection& options,Arrangement& song,const Report& report)
{
    if(!options.audition || !options.autoInserts || options.requested.custom ||
       options.requested.program>=0 || options.instrument>=0 || !options.library.empty() ||
       song.lines.empty() || a.availableBands<mixBands ||
       !std::all_of(song.lines.begin(),song.lines.end(),[](auto& l){return l.drums;}))return false;
    Arrangement split;
    Line hats;
    Parameters shape;
    Arrangement compact;
    const bool crowded=song.lines.size()>5;
    if(crowded && !closedMetal::compact(original,drums,song,compact))return false;
    const auto& kit=crowded?compact:song;
    if(!closedMetal::pattern(original,kit,hats,shape,crowded?&song:nullptr))return false;
    for(int key:{36,38})
        for(const auto& source:kit.lines)
        {
            Line layer=source;
            std::erase_if(layer.notes,[&](auto& n){return triggerKey(n,source.program,true)!=key;});
            if(layer.notes.empty())continue;
            layer.referencePower.clear();
            layer.contour.clear();
            layer.recovered=0;
            if(key==38 && layer.variant=="Swept kick")layer.variant.clear();
            split.lines.push_back(std::move(layer));
        }
    if(split.lines.empty() || split.lines.size()>3)return false;
    const int program=split.lines.front().program;
    hats.program=program;
    split.lines.push_back(std::move(hats));
    auto& metal=split.lines.back();
    const auto regions=selectSegments(a,song);
    Objective target(a,regions,1,true);
    if(target.norm<1.e-9)return false;
    Comparisons batch;
    for(auto& old:song.lines)batch.add(old,old.program,old.parameters,&old.presetInserts);
    std::vector<size_t> lanes;
    for(size_t i=0;i+1<split.lines.size();++i)
    {
        auto& voice=split.lines[i];
        auto add=[&](Parameters edits){
            batch.add(voice,voice.program,edits,&voice.presetInserts);
            lanes.push_back(i);
        };
        auto clean=voice.parameters;
        const bool bass=triggerKey(voice.notes.front(),voice.program,true)==36;
        if(!bass)std::erase_if(clean,[](const auto& v){return v.first.starts_with("Kick ");});
        add(clean);
        if(bass)
        {
            if(auto model=sweep::analyse(drums,voice))
            {
                auto settings=model.parameters();
                for(float blend:{100.f,72.f})
                {
                    settings["Kick Synth Mix"]=blend;
                    add(settings);
                }
            }
        }
        else
        {
            auto patch=spectral::percussionPatch(a,voice,{{"Snare D Synth Mix",100.f}},false,100.f);
            if(!patch.empty())
            {
                add(patch);
                patch["Snare D Synth Mix"]=75.f;
                add(patch);
            }
        }
    }
    auto strike=[&](const Parameters& params){
        batch.add(metal,program,params);
        lanes.push_back(split.lines.size()-1);
    };
    strike({});
    for(float mix:{100.f,68.f})
    {
        shape["Closed HH Synth Mix"]=mix;
        strike(shape);
    }
    auto renders=batch.listen(regions,report);
    Trials baseline(song.lines.size()),parts(split.lines.size());
    for(size_t j=0;j<renders.size();++j)
    {
        auto& trial=renders[j];
        target.evaluate(trial);
        if(j<baseline.size())
        {
            if(trial.power<1.e-12)return false;
            baseline[j].push_back(std::move(trial));
        }
        else if(trial.power>1.e-12)parts[lanes[j-baseline.size()]].push_back(std::move(trial));
    }
    if(std::any_of(parts.begin(),parts.end(),[](auto& lane){return lane.empty();}))return false;
    const auto before=compare(target,baseline);
    const auto best=compare(target,parts);
    if(best.error+.0015>=before.error)return false;
    for(size_t i=0;i<parts.size();++i)
    {
        auto& part=split.lines[i];
        auto& take=parts[i][best.indices[i]];
        if(square(best.gain[i])*take.power<.00014*target.norm)return false;
        part.previews+=int(parts[i].size());
        trackMix(part,take,residual(target,parts,best,i),best.gain[i],best.error);
        addControls(part);
    }
    metal.variant="Closed hats";
    song.lines=std::move(split.lines);
    song.similarity=cap(float(1.-best.error));
    song.layered=true;
    return true;
}
