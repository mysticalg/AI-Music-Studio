#pragma once

// A burst of wires can land on the kick or just after it. Look for its
// own attack in the mids, even where the first pass heard only a hat.
// Audition a spare snare articulation before changing the performance.
namespace backbeat
{
struct Strike {int ms;float peak,hz,tail;};

inline std::vector<Strike> detect(const Signal& input)
{
    constexpr int step=rate/200,n=256;
    const int frames=int(input.mid.size()/step);
    if(frames<400)return {};
    struct Slice {float body=0,air=0,centre=0,peak=0;};
    std::vector<Slice> track(static_cast<size_t>(frames));
    juce::dsp::FFT fft(8);
    std::array<float,n> window{};
    for(int j=0;j<n;++j)window[j]=float((1.-std::cos(2.*std::numbers::pi*j/n))/n);
    std::array<float,2*n> data{};
    for(int i=0;i<frames;++i)
    {
        const int offset=i*step-n/2;
        data.fill(0.f);
        for(int j=std::max(0,-offset);j<std::min(n,int(input.mid.size())-offset);++j)
            data[j]=input.mid[offset+j]*window[j];
        fft.performFrequencyOnlyForwardTransform(data.data(),true);
        auto& frame=track[i];
        // 810 Hz to 4.1 kHz. A pitched stab with just one loud partial
        // in this range is poor evidence of a second percussion hit.
        float maximum=0;
        for(int k=13;k<66;++k)
        {
            const float power=square(data[k]);
            frame.body+=power;
            frame.centre+=k*power;
            maximum=std::max(maximum,power);
        }
        if(maximum>.36f*frame.body)frame.body=frame.centre=0;
        for(int k=66;k<n/2;++k)frame.air+=square(data[k]);
    }
    std::vector<float> peaks;
    for(int i=3;i+3<frames;++i)
    {
        float sum=0;
        for(int j=i-3;j<=i+3;++j)sum+=track[j].body;
        track[i].peak=std::sqrt(sum/7);
        peaks.push_back(track[i].peak);
    }
    const float threshold=std::max(.0001f,.5f*striking::quantile(peaks,.99f));
    std::vector<Strike> strikes;
    for(int i=16;i+18<frames;++i)
    {
        const float peak=track[i].peak;
        if(peak<threshold)continue;
        bool top=true;
        for(int j=i-16;j<=i+16;++j)
            if(track[j].peak>peak || (j<i && track[j].peak==peak)){top=false;break;}
        if(!top)continue;
        float floor=0,air=0,centre=0,tail=0;
        for(int j=i-16;j<i-8;++j)floor+=track[j].body;
        for(int j=i-3;j<=i+3;++j)
        {
            air+=track[j].air;
            centre+=track[j].centre;
            tail+=track[j+15].body;
        }
        if(peak*peak<.35f*floor || peak*peak<.055f*air || tail>5.f*peak*peak)continue;
        int at=i;
        while(at>i-10 && track[at-1].body>.23f*peak*peak)--at;
        if(at==i-10)continue;
        strikes.push_back({5*at,peak,centre*(float(rate)/n)/(7*peak*peak),
                           std::sqrt(tail/7)/peak});
    }
    return strikes;
}

// Score attack and decay in separate frequency bands and 10 ms slices.
// Normalise by kit energy so a louder master cannot win by itself.
inline double error(const Spectrum& target,const Spectrum& rendered)
{
    double a=0,b=0,xy=0,xx=0,yy=0;
    for(size_t t=0;t<target.size();t+=bandsPerFrame)
    {
        for(int k=0;k<shortSize;++k)
        {
            a+=square(target[t+k]);
            b+=square(rendered[t+k]);
        }
        constexpr int edges[]{13,22,36,51,66};
        for(int i:{0,128})
            for(int j=1;j<5;++j)
            {
                double x=0,y=0;
                for(int k=edges[j-1];k<edges[j];++k)
                {
                    x+=square(target[t+i+k]);
                    y+=square(rendered[t+i+k]);
                }
                xx+=x;
                yy+=y;
                xy+=std::sqrt(x*y);
            }
    }
    if(a<1.e-10 || b<1.e-10)return 1.;
    return (xx/a+yy/b-2*xy/std::sqrt(a*b))/(xx/a+1.e-10);
}

inline void refine(const Signal& pcm,Line& kit,const Parameters& dials,
                   const Spectrum& target,const std::vector<Segment>& regions,
                   const MeasurePreview& measurePreview)
{
    if(!kit.drums || kit.family!=pads || kit.waveformFit>0.f || !kit.voicing.empty() ||
       kit.notes.size()<30 || !dials.count("Snare D# Synth Mix") ||
       !dials.count("Snare D# Level") || kit.fingerprint.custom)return;
    for(const auto& [key,curve]:kit.motion)
        if(key.starts_with("Snare D# "))return;
    std::vector<int> backbeats;
    for(const auto& note:kit.notes)
    {
        const int key=triggerKey(note,kit.program,true);
        if(key==39)return;
        if(key==38 || key==40)backbeats.push_back(note.start);
    }
    if(backbeats.size()<6)return;
    const auto strikes=detect(pcm);
    if(strikes.size()<6)return;
    std::vector<float> peaks,centres,tails;
    size_t confirmed=0;
    for(const auto& s:strikes)
    {
        auto p=std::lower_bound(backbeats.begin(),backbeats.end(),s.ms-39);
        if(p!=backbeats.end() && *p<=s.ms+39)++confirmed;
        peaks.push_back(s.peak);
        centres.push_back(s.hz);
        tails.push_back(s.tail);
    }
    // Require independent MIDI evidence for the sound. Quiet ghosts
    // and strokes between accents keep the original articulation.
    if(confirmed<5 || confirmed<.55*strikes.size())return;
    const float scale=striking::quantile(peaks,.90f);
    const float centre=striking::quantile(centres,.50f);
    const float decay=cap(-3000.f/decibels(cap(striking::quantile(tails,.5f),.025f,.76f)),140.f,535.f);
    // Keep the accent on the bright, recurring sound. A softer and
    // darker flam next to it should still play mostly the original pad.
    std::vector<float> weights;
    for(const auto& s:strikes)
    {
        const float distance=std::abs(std::log2(s.hz/centre));
        const float accent=std::min(1.f,s.peak/scale);
        weights.push_back(cap(1.12f-distance,.4f,1.f)*std::sqrt(accent));
    }
    auto revised=kit;
    for(auto& note:revised.notes)
    {
        const int key=triggerKey(note,kit.program,true);
        if(key!=38 && key!=40)continue;
        const auto p=std::lower_bound(strikes.begin(),strikes.end(),note.start-40,
                                      [](const auto& s,int ms){return s.ms<ms;});
        if(p!=strikes.end() && p->ms<=note.start+40)
            note.velocity=std::max(1.f,note.velocity*(1.f-.48f*weights[p-strikes.begin()]));
    }
    for(size_t i=0;i<strikes.size();++i)
    {
        const auto& s=strikes[i];
        Played hit;
        hit.key=2;
        hit.padKey=39;
        hit.start=s.ms;
        hit.end=std::min(s.ms+165,int(pcm.mid.size()/(rate/1000)));
        hit.velocity=cap(119.f*weights[i]*s.peak/scale,25.f,125.f);
        hit.strength=hit.velocity/127.f;
        hit.confidence=.82f;
        hit.level=s.peak;
        revised.notes.push_back(hit);
    }
    std::stable_sort(revised.notes.begin(),revised.notes.end(),[](auto& a,auto& b){return a.start<b.start;});

    Comparisons tests;
    tests.add(kit,kit.program,kit.parameters,&kit.presetInserts);
    for(float width:{30.f,48.f})
        for(float level:{74.f,100.f})
        {
            auto values=kit.parameters;
            const float shape[]{100.f,220.f,2.f,140.f,centre,width,decay};
            static_assert(std::size(shape)==std::size(mutagen::percussion::controls));
            for(size_t k=0;k<std::size(shape);++k)
            {
                const auto& control=mutagen::percussion::controls[k];
                values[std::string("Snare D# ")+control.suffix]=control.normalised(shape[k]);
            }
            values["Snare D# Tune"]=50.f;
            values["Snare D# Level"]=level;
            tests.add(revised,kit.program,values,&kit.presetInserts);
        }
    // Also try a shorter shell under a wider burst of wires. Keep
    // some of the kit's original attack. Taper the quiet layer instead
    // of making every flam equally bright.
    auto layered=revised;
    for(auto& note:layered.notes)
    {
        const int key=triggerKey(note,kit.program,true);
        if(key==39)
        {
            note.velocity*=.88f+.12f*std::pow(std::min(1.f,note.velocity/100.f),1.6f);
            note.strength=note.velocity/127.f;
        }
        if(key!=38 && key!=40)continue;
        const auto p=std::lower_bound(strikes.begin(),strikes.end(),note.start-40,
                                      [](const auto& s,int ms){return s.ms<ms;});
        if(p==strikes.end() || p->ms>note.start+40)continue;
        const float weight=weights[p-strikes.begin()];
        note.velocity=std::min(127.f,note.velocity*(1.f-.33f*weight)/(1.f-.48f*weight));
    }
    const auto split=tests.takes.size();
    for(float mix:{87.f,100.f})
    {
        auto values=kit.parameters;
        const float shape[]{mix,cap(.195f*centre,220.f,540.f),mix<100?5.f:8.f,
                            cap(.28f*decay,65.f,140.f),.94f*centre,63.f,1.05f*decay};
        for(size_t k=0;k<std::size(shape);++k)
        {
            const auto& control=mutagen::percussion::controls[k];
            values[std::string("Snare D# ")+control.suffix]=control.normalised(shape[k]);
        }
        values["Snare D# Tune"]=50.f;
        values["Snare D# Level"]=100.f;
        tests.add(layered,kit.program,values,&kit.presetInserts);
    }
    const auto trials=tests.listen(regions,{},measurePreview);
    kit.previews+=int(trials.size());
    kit.spectralTrials+=int(trials.size());
    if(trials.empty() || trials.front().magnitudes.size()!=target.size())return;
    double limit=0;
    size_t pick=0;
    const Fit base(target,trials.front().magnitudes);
    for(size_t j=0;j<trials.size();++j)
    {
        const auto& take=trials[j].magnitudes;
        if(take.size()!=target.size())continue;
        const double loss=error(target,take);
        if(!j){limit=.92*loss;continue;}
        const Fit fit(target,take);
        if(loss>=limit || fit.total>base.total || fit.even>base.even+.002 || fit.odd>base.odd+.002)continue;
        limit=loss;
        pick=j;
    }
    if(!pick)return;
    kit.notes=pick>=split?std::move(layered.notes):std::move(revised.notes);
    kit.backbeatLayer=true;
    kit.recovered+=int(strikes.size());
    kit.parameters=tests.takes[pick].edits;
    kit.spectralAfter=float(Fit(target,trials[pick].magnitudes).total);
}
} // namespace backbeat
