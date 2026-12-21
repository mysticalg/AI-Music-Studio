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

// A 128 ms spectrum centred on the attack mostly sees the much
// louder plateau. Measure the initial pitch drop in shorter windows
// at the MIDI strike, then check that it reaches the same tail.
inline void attackCandidates(const Signal& pcm,const Line& kit,float tail,float tune,float level,
                             std::vector<Parameters>& result)
{
    constexpr int n=2048,width=48*rate/1000;
    juce::dsp::FFT fft(11);
    std::array<float,2*n> data{};
    std::array<float,width> window{};
    for(int i=0;i<width;++i)
        window[i]=float(1.-std::cos(2.*std::numbers::pi*i/width));
    auto measure=[&](int ms)
    {
        const int start=ms*(rate/1000)-width/2;
        data.fill(0);
        for(int j=0;j<width;++j)data[j]=window[j]*pcm.mid[start+j];
        fft.performFrequencyOnlyForwardTransform(data.data(),true);
        const int bin=int(std::max_element(data.begin()+4,data.begin()+42)-data.begin());
        const float curve=2*data[bin]-data[bin-1]-data[bin+1];
        const float delta=curve>1.e-9f?.5f*(data[bin+1]-data[bin-1])/curve:0;
        return Peak{(bin+delta)*float(rate)/n,data[bin]};
    };
    std::vector<int> starts;
    for(const auto& note:kit.notes)
        if(triggerKey(note,kit.program,true)==36 && note.start>=0 &&
           note.start+185<=int(pcm.mid.size()/(rate/1000)) &&
           (starts.empty() || note.start>starts.back()+165))starts.push_back(note.start);
    const size_t count=std::min<size_t>(96,starts.size());
    std::vector<float> roots,sweeps,falls,decays;
    for(size_t i=0;i<count;++i)
    {
        const int t=starts[i*starts.size()/count];
        const auto a=measure(t+26),b=measure(t+50),c=measure(t+74);
        // The body can wobble against a second drum in the loop. Use
        // two overlapping windows for the plateau rather than one peak.
        const auto early=measure(t+130),late=measure(t+160);
        if(std::abs(early.hz-late.hz)>.18f*tail)continue;
        const Peak d{.5f*(early.hz+late.hz),.5f*(early.amplitude+late.amplitude)};
        if(d.amplitude<1.e-5f || d.amplitude<.30f*b.amplitude ||
           std::abs(d.hz-tail)>.16f*tail || c.hz<d.hz+6 || b.hz<c.hz+5 || a.hz<b.hz+12)continue;
        const float fall=.048f/std::log((a.hz-d.hz)/(c.hz-d.hz));
        if(fall<.014f || fall>.070f)continue;
        const float drop=(a.hz-d.hz)*std::exp(.026f/fall);
        if(std::abs(d.hz+drop*std::exp(-.05f/fall)-b.hz)>9.f)continue;
        roots.push_back(d.hz);
        sweeps.push_back(drop);
        falls.push_back(fall);
        decays.push_back(decibels(b.amplitude/d.amplitude)/.095f);
    }
    if(roots.size()<6 || roots.size()<.30f*count)return;
    const float ratio=std::exp2((tune-50.f)/50.f);
    sweep::Body layer;
    layer.root=striking::quantile(roots,.5f)/ratio;
    layer.drop=striking::quantile(sweeps,.5f)/ratio;
    layer.fall=striking::quantile(falls,.5f);
    layer.decay=cap(striking::quantile(decays,.5f),7.f,60.f);
    layer.hold=.19;
    layer.release=.10;
    layer.edge=2900;
    // Compare a sample-led attack and a more exposed oscillator sweep.
    for(const float drop:{.96f,1.04f})
    {
        auto attack=layer;
        attack.drop*=drop;
        for(const float blend:{64.f,84.f,96.f})
        {
            attack.click=blend<70?24.:0.;
            auto values=attack.parameters();
            values.erase("Log Envelope");
            values["Kick Synth Mix"]=blend;
            values["Bassdrum C Tune"]=tune;
            values["Bassdrum C Level"]=level*(1.f-.0023f*blend);
            result.push_back(std::move(values));
        }
    }
}

inline std::vector<Parameters> candidates(const Signal& pcm,const Line& kit,const Parameters& dials,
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
    attackCandidates(pcm,kit,last,cap(tune+.83f*correction,0.f,100.f),
                     dials.at("Bassdrum C Level"),result);
    return result;
}
} // namespace kickTail
