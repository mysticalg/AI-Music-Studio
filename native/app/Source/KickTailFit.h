#pragma once

// A bright kick sample can have the right attack and the wrong note
// underneath. Compare the source and the rendered pad on the same hits,
// after the click. Look for a repeated falling ridge with a stable tail.
namespace kickTail
{
struct Peak {float hz,amplitude;};
inline Peak peak(const Spectrum& s,size_t row)
{
    const float* p=s.data()+row*bandsPerFrame+shortSize;
    const auto j=std::max_element(p+4,p+23)-p;
    const auto curve=2*p[j]-p[j-1]-p[j+1];
    const auto shift=curve>1.e-9f?cap(.5f*(p[j+1]-p[j-1])/curve,-.5f,.5f):0.f;
    return {(j+shift)*float(rate)/longSize,p[j]};
}

inline std::vector<Parameters> candidates(const Line& kit,const Parameters& dials,
    const std::vector<Segment>& regions,const Spectrum& source,const Spectrum& take)
{
    if(!kit.drums || kit.family!=pads || kit.waveformFit>0.f || !kit.voicing.empty() ||
       !dials.count("Bassdrum C Tune") || !dials.count("Bassdrum C Level") ||
       !dials.count("Kick Synth Mix") || dials.at("Kick Synth Mix")>0 ||
       kit.motion.count("Kick Synth Mix") || kit.motion.count("Bassdrum C Tune") ||
       source.size()!=take.size())return {};
    struct Hit { Peak head,body,tail,end,pad; };
    std::vector<Hit> hits;
    std::vector<float> levels;
    size_t offset=0;
    for(const auto& region:regions)
    {
        for(const auto& note:kit.notes)
        {
            if(triggerKey(note,kit.program,true)!=36)continue;
            const int frame=note.start/20-region.start;
            if(frame<(region.start?10:0) || frame+12>=region.frames)continue;
            // Centres at about 50, 90, 130 and 190 ms. The second window
            // sees the fall, the third measures the resonant body.
            const size_t i=offset+frame;
            hits.push_back({peak(source,i+2),peak(source,i+4),peak(source,i+6),
                            peak(source,i+9),peak(take,i+6)});
            levels.push_back(hits.back().head.amplitude);
        }
        offset+=region.frames;
    }
    if(hits.size()<6)return {};
    const auto minLevel=std::max(1.e-6f,.58f*striking::quantile(levels,.82f));
    int strong=0;
    std::vector<float> head,body,tail,end,played,sustain,decays;
    for(const auto& h:hits)
    {
        if(h.head.amplitude<minLevel)continue;
        ++strong;
        if(h.head.hz<h.tail.hz+14 || h.head.hz<h.body.hz+5 ||
           h.body.hz<h.tail.hz-4 || h.body.hz>h.tail.hz+24 ||
           h.tail.hz<34 || h.tail.hz>108 || h.tail.amplitude<h.head.amplitude*.32f)continue;
        head.push_back(h.head.hz);
        body.push_back(h.body.hz);
        tail.push_back(h.tail.hz);
        if(std::abs(h.end.hz-h.tail.hz)<7 && h.end.amplitude>h.tail.amplitude*.27f)
            end.push_back(h.end.hz);
        if(h.pad.amplitude>1.e-6f)played.push_back(h.pad.hz);
        sustain.push_back(h.end.amplitude/h.tail.amplitude);
        decays.push_back(decibels(h.head.amplitude/h.tail.amplitude)/.080f);
    }
    if(tail.size()<4 || tail.size()<.48*strong || played.size()<4)return {};
    auto median=[](std::vector<float>& values){return striking::quantile(values,.5f);};
    const float last=median(tail),heard=median(played);
    const auto agree=std::count_if(tail.begin(),tail.end(),[&](float f){return std::abs(f-last)<.085f*last;});
    if(agree<.72*tail.size() || heard<32 || std::abs(heard-last)<1.7f)return {};
    const float tune=dials.at("Bassdrum C Tune");
    const float correction=cap(50.f*std::log2(last/heard),-14.f,14.f);
    const float partial=cap(tune+.55f*correction,0.f,100.f);
    std::vector<Parameters> result{{{"Bassdrum C Tune",partial}},
                                    {{"Bassdrum C Tune",cap(tune+correction,0.f,100.f)}}};
    // Infer an exponential pitch sweep from the observed slope and
    // plateau. Compensate the oscillator for the shared sample tuning.
    const auto root=end.size()*2>=tail.size()?std::min(last,median(end)):last-1.f;
    const auto f=median(head);
    const float ratio=cap((median(body)-root)/(f-root),.11f,.48f);
    const float fall=-.04f/std::log(ratio);
    const float transposition=std::exp2((partial-50.f)/50.f);
    sweep::Body layer;
    layer.root=root/transposition;
    layer.fall=fall;
    layer.drop=cap((f-root)*std::exp(.05f/fall),40.f,490.f)/transposition;
    layer.decay=cap(median(decays),7.f,68.f);
    layer.hold=cap(.115f+.085f*median(sustain),.125f,.20f);
    layer.release=.082;
    layer.edge=3400;
    for(float blend:{38.f,66.f})
    {
        auto values=layer.parameters();
        values.erase("Log Envelope");
        values["Kick Synth Mix"]=blend;
        values["Bassdrum C Tune"]=partial;
        values["Bassdrum C Level"]=dials.at("Bassdrum C Level")*(1.f-.002f*blend);
        result.push_back(std::move(values));
    }
    return result;
}
} // namespace kickTail
