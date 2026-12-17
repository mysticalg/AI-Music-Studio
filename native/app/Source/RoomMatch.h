// Included inside RenderMatch.cpp. Use the actual instrument and the same
// insert instances as the offline renderer. A wet or panned factory voice
// can already account for much of a stereo recording.
namespace ambience
{
struct Shape
{
    std::vector<float> level,image;
    double width=0;
    explicit Shape(const std::vector<Response>& frames)
    {
        double energy=1.e-14,difference=0;
        for(auto& frame:frames)
        {
            energy+=square(frame.rms)+square(frame.side);
            difference+=square(frame.side);
        }
        width=std::sqrt(difference/energy);
        const auto scale=float(std::sqrt(frames.size()/energy));
        level.reserve(frames.size());
        image.reserve(frames.size());
        for(size_t i=0;i<frames.size();++i)
        {
            // Average 100 ms of output before comparing diffuse returns.
            // Small phase differences around one piano partial should not
            // look like a completely different room.
            float sum=0,side=0;
            const auto start=i<2?0:i-2;
            const auto end=std::min(frames.size(),i+3);
            for(auto j=start;j<end;++j)
            {
                const auto& f=frames[j];
                side+=square(f.side);
                sum+=square(f.rms);
            }
            level.push_back(scale*std::sqrt((sum+side)/(end-start)));
            image.push_back(scale*std::sqrt(side/(end-start)));
        }
    }
    double difference(const Shape& output) const
    {
        double envelope=0,sides=0;
        for(size_t i=0;i<level.size();++i)
        {
            const auto a=level[i],b=output.level[i];
            envelope+=square(std::log((a+.074f)/(b+.074f)))+.28*square(a-b);
            sides+=square(image[i]-output.image[i])/(a+b+.36f);
        }
        const auto delta=width-output.width;
        return (envelope+.72*sides)/level.size()+1.16*delta*delta;
    }
};
inline Insert room(float mix,float time,float circuit,float damp)
{
    return {"AI Reverb",{{"FX Mix",mix},{"FX Circuit",circuit},{"Reverb Time",time},
                         {"Reverb Damping",damp},{"FX Spread",97.f}}};
}
inline Insert ensemble(float mix)
{
    return {"AI Chorus",{{"FX Mix",mix},{"FX Circuit",100.f},{"FX Rate",2.f},
                         {"FX Colour",55.f},{"FX Spread",96.f},{"FX Intensity",40.f}}};
}
inline double diffuse(const Signal& pcm,const std::vector<Segment>& segments)
{
    if(pcm.side.empty())return 0.;
    double centre=1.e-15,side=0,cross=0;
    for(auto section:segments)
    {
        const auto begin=size_t(section.start)*hop;
        const auto end=std::min(pcm.side.size(),size_t(section.start+section.frames)*hop);
        for(auto i=begin;i<end;i+=2)
        {
            centre+=square(pcm.mid[i]);
            side+=square(pcm.side[i]);
            cross+=pcm.side[i]*pcm.mid[i];
        }
    }
    // Discard width explained by a static pan.
    return std::sqrt(std::max(0.,(side-cross*cross/centre)/(centre+side)));
}
using Chain=std::vector<Insert>;
inline bool contains(const Chain& chain,const char* name)
{
    return std::any_of(chain.begin(),chain.end(),[&](auto& fx){return fx.id==name;});
}
inline void match(const Signal& pcm,const Analysis& a,Arrangement& song,
                  bool space,bool modulation,const Report& report)
{
    if(song.lines.size()!=1 || a.spectrum.size()<58 || (!space && !modulation))return;
    auto& part=song.lines.front();
    if(part.stem=="vocals" || part.notes.empty() || part.presetInserts.size()>5)return;
    const auto sections=selectSegments(a,song);
    const auto spread=diffuse(pcm,sections);
    const auto isolated=!part.stem.empty();
    // Avoid placing a hall on residual stereo noise from source separation.
    if(spread<(isolated?.215:.075))return;
    if((part.drums || isBass(part.family)) && spread<.31)return;
    const auto& existing=part.presetInserts;
    space=space && !contains(existing,"AI Reverb") && !contains(existing,"AI Gated Room");
    modulation=modulation && !part.drums && !contains(existing,"AI Chorus") &&
        !contains(existing,"AI Phaser") && !contains(existing,"AI Flanger") && spread>.18;
    if(!space && !modulation)return;
    const Objective objective(a,sections,1,true);
    const Shape target(objective.target);
    Chain winner;
    std::vector<Chain> candidates{existing};
    auto add=[&](Chain extra)
    {
        auto chain=existing;
        chain.insert(chain.end(),extra.begin(),extra.end());
        candidates.push_back(std::move(chain));
    };
    const auto wet=cap(float(spread)*80.f,17.f,63.f);
    if(space)
    {
        add({room(wet,8,75,45)});
        add({room(wet,32,25,30)});
        add({room(wet,45,50,38)});
        add({room(wet,83,50,24)});
        add({room(wet,78,0,35)});
        if(modulation && spread>.40)add({ensemble(34),room(wet,72,50,29)});
    }
    if(modulation)add({ensemble(44)});
    double best=std::numeric_limits<double>::infinity();
    auto compare=[&](double start,double length)
    {
        Comparisons batch;
        for(auto& rack:candidates)batch.add(part,part.program,part.parameters,&rack);
        auto heard=batch.listen(sections,[&](double fraction){if(report)report(start+length*fraction);});
        part.previews+=int(heard.size());
        for(size_t i=0;i<heard.size();++i)
        {
            auto& output=heard[i];
            objective.evaluate(output);
            if(output.power<1.e-11 || output.features.empty())continue;
            auto similarity=std::inner_product(output.features.begin(),output.features.end(),
                objective.source.begin(),0.)/std::sqrt(objective.norm*output.power);
            const auto added=candidates[i].size()-existing.size();
            double penalty=0;
            if(added)
            {
                const auto blend=candidates[i].back().controls.at("FX Mix")*.01f;
                penalty=(isolated?.018:.0038)*added+.028*square(blend);
            }
            const auto loss=target.difference(Shape(output.frames))+.87*(1.-similarity)+penalty;
            if(loss<best)
            {
                best=loss;
                winner=candidates[i];
            }
        }
    };
    compare(0,.74);
    if(winner.size()<=existing.size())return;
    candidates.clear();
    for(const auto amount:{.53f,.78f,1.24f})
    {
        auto variation=winner;
        auto& blend=variation.back().controls["FX Mix"];
        blend=cap(blend*amount,6.f,76.f);
        candidates.push_back(std::move(variation));
    }
    compare(.74,.26);
    part.presetInserts=std::move(winner);
}
} // namespace ambience
