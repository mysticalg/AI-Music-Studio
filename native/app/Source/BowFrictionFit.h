#pragma once

// This file is included inside spectral. Reuse the same listening windows
// as the preset comparison. The sound comes only from the plug-in's bow.
namespace friction
{
inline bool eligible(const Line& part,const Parameters& controls)
{
    if((part.family!=violin && part.family!=strings) || !pitch::expressive(part) ||
       part.chords || part.stem=="vocals" || !part.motion.count("Match Partial 1") ||
       !controls.count("Bow Friction") || controls.at("Bow Friction")>0.f)return false;
    const auto& a=part.character;
    using players::at;
    const float bowed=at(a,Player::violin)+at(a,Player::viola)+at(a,Player::cello)+at(a,Player::section);
    return bowed>.34f && bowed>2.4f*at(a,Player::pizzicato);
}

// Re-centre around the actual player on each frame. A bent or slightly
// detuned note must not be interpreted as a noisy bow.
inline float ratio(const float* spectrum,int key)
{
    constexpr int stop=int(.448f*longSize);
    const float nominal=440.f*longSize/rate*std::exp2((key-69)/12.f);
    if(nominal<9.f || nominal>stop/4.f)return -1.f;
    float unit=nominal,best=0;
    for(int cents=-66;cents<=66;cents+=2)
    {
        const float f=nominal*std::exp2(cents/1200.f);
        float support=0;
        for(int h=1;h<=10 && h*f<stop-2;++h)
        {
            const int k=int(h*f+.5f);
            const float d=h*f-k;
            const float v=spectrum[k]+.5f*d*(spectrum[k+1]-spectrum[k-1]+
                            d*(spectrum[k+1]+spectrum[k-1]-2.f*spectrum[k]));
            support+=std::max(0.f,v)/(1.f+.15f*h);
        }
        if(support>best){best=support;unit=f;}
    }
    float whole=0,between=0;
    for(int k=int(.5f*unit);k<stop;++k)
    {
        const float v=square(spectrum[k]);
        whole+=v;
        const auto h=k/unit;
        // Leave room for vibrato sidebands, the main lobe of the Hann
        // window, and the increasing width of the upper harmonics.
        const auto gap=std::max(2.9f/unit,std::min(.33f,.15f+.005f*h));
        if(h>1.5f && std::abs(h-std::round(h))>gap)between+=v;
    }
    return whole>1.e-10f?between/whole:-1.f;
}

struct Reading
{
    int ms;
    float fraction,power;
};

// Calibrate with this particular patch, note, velocity and filter.
// Approximate independent noise power as proportional to squared gain.
// A final VST render below checks the approximation and the entire tone.
inline Line::Curve estimate(const Line& part,const std::vector<Segment>& regions,
                            const Spectrum& target,const Spectrum& dry,const Spectrum& full)
{
    if(target.empty() || target.size()!=dry.size() || dry.size()!=full.size())return {};
    Line::Curve line;
    int before=0;
    for(auto r:regions)
    {
        for(auto& note:part.notes)
        {
            const int begin=std::max(r.start+(r.start?10:3),(note.start+99)/20);
            const int end=std::min(r.start+r.frames-3,(note.end-54)/20);
            if(begin>=end)continue;
            std::vector<Reading> values;
            for(int t=begin;t<end;t+=2)
            {
                const size_t index=size_t(before+t-r.start)*bandsPerFrame+shortSize;
                const auto x=ratio(&target[index],note.key);
                const auto y=ratio(&dry[index],note.key);
                const auto z=ratio(&full[index],note.key);
                if(x<0 || y<0 || z<0 || x>.037f || z-y<.000016f)continue;
                values.push_back({t*20+10,std::min(.02f,x)-y,z-y});
            }
            if(values.empty())continue;
            Line::Curve few;
            for(auto& v:values)
            {
                float deficit=0,response=0;
                for(auto& u:values)
                {
                    const auto distance=std::abs(u.ms-v.ms);
                    if(distance>85)continue;
                    const float w=1.f-distance*.008f;
                    deficit+=w*u.fraction;
                    response+=w*u.power;
                }
                few.emplace_back(v.ms,100.f*std::sqrt(cap(deficit/(response+.00003f))));
            }
            const int last=line.empty()?-1:line.back().first;
            const int from=std::max({last+1,note.start,r.start*20});
            if(from<few.front().first)line.emplace_back(from,few.front().second);
            for(auto p:few)if(line.empty() || p.first>line.back().first)line.push_back(p);
            const int to=std::min(note.end-18,(r.start+r.frames)*20-1);
            if(to>line.back().first)line.emplace_back(to,line.back().second);
        }
        before+=r.frames;
    }
    if(line.size()<3)return {};
    // Do not interpolate an unobserved crescendo across minutes of music.
    // Use the median calibrated friction between the auditioned passages.
    std::vector<float> levels;
    for(auto v:line)levels.push_back(v.second);
    if(*std::max_element(levels.begin(),levels.end())<6.f)return {};
    auto median=levels.begin()+levels.size()/2;
    std::nth_element(levels.begin(),median,levels.end());
    Line::Curve curve;
    if(line.front().first>1500)curve.emplace_back(0,*median);
    for(auto v:line)
    {
        if(!curve.empty() && v.first-curve.back().first>1400)
        {
            curve.emplace_back(curve.back().first+200,*median);
            curve.emplace_back(v.first-200,*median);
        }
        curve.push_back(v);
    }
    if(curve.back().first+1500<part.notes.back().end)curve.emplace_back(curve.back().first+200,*median);
    partials::thin(curve,4.f);
    return curve;
}

inline void match(Line& part,const Parameters& controls,const Spectrum& target,const Spectrum& baseline,
                  const std::vector<Segment>& regions,const MeasurePreview& measurePreview,bool updated)
{
    if(!eligible(part,controls))return;
    Parameters wet=part.parameters;
    wet["Bow Friction"]=100.f;
    if((!controls.count("Adagio Blend") || controls.at("Adagio Blend")==0.f) &&
       (!controls.count("Solo Bow Blend") || controls.at("Solo Bow Blend")==0.f))
    {
        wet["Bow Rise"]=.8f;
        wet["Connected Bows"]=72.f;
        wet[part.family==violin?"Solo Width":"Section Width"]=14.f;
    }
    Comparisons batch;
    batch.add(part,part.program,wet,&part.presetInserts);
    if(updated)batch.add(part,part.program,part.parameters,&part.presetInserts);
    auto trials=batch.listen(regions,{},measurePreview);
    part.previews+=int(trials.size());
    part.spectralTrials+=int(trials.size());
    const auto& dry=updated?trials.back().magnitudes:baseline;
    const auto lane=estimate(part,regions,target,dry,trials.front().magnitudes);
    if(lane.empty())return;
    Comparisons audition;
    std::array<Line,2> options{part,part};
    for(size_t i=0;i<options.size();++i)
    {
        auto& candidate=options[i];
        auto& curve=candidate.motion["Bow Friction"];
        curve=lane;
        if(i==1)for(auto& p:curve)p.second*=.55f;
        candidate.parameters=wet;
        candidate.parameters["Bow Friction"]=curve.front().second;
        audition.add(candidate,candidate.program,candidate.parameters,&candidate.presetInserts);
    }
    auto actual=audition.listen(regions,{},measurePreview);
    part.previews+=int(actual.size());
    part.spectralTrials+=int(actual.size());
    Fit best(target,dry);
    for(size_t i=0;i<actual.size();++i)
    {
        const Fit score(target,actual[i].magnitudes);
        if(score.total+.000035>=best.total || score.even>best.even+.0008 ||
           score.odd>best.odd+.0008)continue;
        best=score;
        part.motion["Bow Friction"]=std::move(options[i].motion["Bow Friction"]);
        part.parameters=std::move(options[i].parameters);
        part.spectralAfter=float(best.total);
    }
}
} // namespace friction
