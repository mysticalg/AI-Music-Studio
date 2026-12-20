#pragma once

// A candidate for busy electronic accompaniment. Follow coherent groups
// of harmonics as playable notes. Pitch, expression, stereo position and
// spectrum are separate controls. Unresolved attacks/sweeps can excite
// a filtered noise oscillator without creating a cloud of spurious notes.
// Included by RenderMatch.cpp alongside the other audition helpers.
namespace texture
{
constexpr int step = hop / 2; // 10 ms
constexpr int bandCount = 16;
constexpr int peakCount = 32;
constexpr int first = 36, last = 100;
constexpr int pitches = last - first + 1;
constexpr int centres[] {100,141,200,283,400,566,800,1130,1600,2260,3200,4530,6400,9050,12800,18100};
using Colour = std::array<float,bandCount>;

struct Band
{
    int band;
    float fraction;
    explicit Band(float hz)
    {
        const auto index = cap(2.f*std::log2(std::max(1.f,hz*.01f)),0.f,14.9999f);
        band = int(index);
        fraction = index-band;
    }
    void add(Colour& dest,float power) const
    {
        dest[band] += (1.f-fraction)*power;
        dest[band+1] += fraction*power;
    }
};

struct Peak
{
    float hz=0, level=0, pan=0;
    int key=0;
};
struct Frame
{
    std::array<Peak,peakCount> peaks;
    Colour residual{};
    int count=0;
    float level=0, focus=0;
};
struct Slice
{
    Colour shape{};
    float level=0, bend=0, pan=0;
};
struct Voice
{
    struct Note { int first,end,key; };
    std::vector<Note> notes;
    std::vector<Slice> curve;
    float peak=0;
    bool noise=false;
};

inline std::vector<Frame> analyse(const Signal& audio,const Report& progress)
{
    constexpr int size=4096, length=960;
    constexpr float hz=float(rate)/size;
    constexpr float weight=float(length)/(1.5f*size);
    juce::dsp::FFT fft(12);
    std::vector<float> window(length),left(2*size),right(2*size),power(size/2);
    for(int j=0;j<length;++j)
        window[j]=float(2.*(1.-std::cos(2.*std::numbers::pi*j/length))/length);
    std::vector<Band> bins;
    for(int j=0;j<size/2;++j)bins.emplace_back(hz*j);
    const int samples=int(audio.mid.size());
    std::vector<Frame> result(size_t((samples+step-1)/step));
    std::vector<int> peaks;
    for(int t=0;t<int(result.size());++t)
    {
        if(progress && !(t%128))progress(double(t)/result.size());
        const int start=t*step-length/2;
        std::fill_n(left.begin(),size,0.f);
        std::fill_n(right.begin(),size,0.f);
        for(int j=std::max(0,-start);j<std::min(length,samples-start);++j)
        {
            const auto m=audio.mid[start+j],s=audio.side.empty()?0.f:audio.side[start+j];
            left[j]=window[j]*(m+s);
            right[j]=window[j]*(m-s);
        }
        fft.performFrequencyOnlyForwardTransform(left.data(),true);
        fft.performFrequencyOnlyForwardTransform(right.data(),true);
        auto& frame=result[t];
        float energy=0;
        for(int j=0;j<size/2;++j)
        {
            power[j]=.5f*(square(left[j])+square(right[j]));
            if(j<11)continue;
            energy+=power[j]*weight;
            bins[j].add(frame.residual,power[j]*weight);
        }
        const auto& top=audio.fullBand[t/2];
        frame.residual[13]+=1.72f*square(top[2]);
        frame.residual[14]+=1.76f*square(top[3]);
        frame.residual[15]+=.32f*square(top[3]);
        if(energy<1.e-13f)continue;
        frame.level=std::sqrt(energy);
        peaks.clear();
        for(int j=16;j<size/2-2;++j)
            if(power[j]>energy*.00003f && power[j]>power[j-1] && power[j]>=power[j+1])
                peaks.push_back(j);
        frame.count=std::min(peakCount,int(peaks.size()));
        std::partial_sort(peaks.begin(),peaks.begin()+frame.count,peaks.end(),
                          [&](int a,int b){return power[a]>power[b];});
        for(int i=0;i<frame.count;++i)
        {
            const int j=peaks[i];
            auto& peak=frame.peaks[i];
            const auto l=std::log(power[j-1]+1.e-19f), r=std::log(power[j+1]+1.e-19f);
            const float off=.5f*(l-r)/std::min(-1.e-5f,l+r-2.f*std::log(power[j]+1.e-19f));
            peak.hz=(j+cap(off,-.5f,.5f))*hz;
            peak.key=int(std::lround(69.f+12.f*std::log2(peak.hz/440.f)));
            peak.level=std::sqrt(power[j]);
            peak.pan=1.27323954f*std::atan2(right[j],left[j])-1.f;
            if(i<5)frame.focus+=power[j]/energy;
        }
    }
    return result;
}

// Once a note is chosen, account for only its own resolved partials.
// A tone can be sustained through a short gap but not across a rest.
inline int nearby(const Frame& frame,float hz)
{
    if(hz>=7900.f)return -1;
    const auto tolerance=cap(.005f*hz,10.f,23.f);
    for(int j=0;j<frame.count;++j)
        if(frame.peaks[j].level>0 && std::abs(frame.peaks[j].hz-hz)<tolerance)return j;
    return -1;
}
inline std::vector<int> path(const std::vector<Frame>& frames,float floor)
{
    struct Back { std::array<signed char,pitches> peak{}; std::array<unsigned char,pitches> before{}; };
    std::vector<Back> history(frames.size());
    std::array<float,pitches> scores{};
    constexpr float penalty=1.45f;
    std::array<float,std::size(partials::numbers)> weights{};
    for(size_t h=0;h<weights.size();++h)weights[h]=std::pow(float(partials::numbers[h]),-.55f);
    for(size_t t=0;t<frames.size();++t)
    {
        const auto& f=frames[t];
        auto& trace=history[t];
        trace.peak.fill(-1);
        std::array<float,pitches> emission{};
        float top=0;
        for(int i=0;i<f.count;++i)
        {
            const auto& p=f.peaks[i];
            top=std::max(top,p.level);
            if(p.level<=std::max(top*.11f,floor*.22f) || p.key<first || p.key>last)continue;
            float coverage=square(p.level);
            for(size_t h=1;h<weights.size();++h)
            {
                const auto frequency=p.hz*partials::numbers[h];
                if(frequency>=7900.f)break;
                const int j=nearby(f,frequency);
                if(j>=0)coverage+=weights[h]*square(f.peaks[j].level);
            }
            const auto value=(.56f*p.level+.44f*std::sqrt(coverage))/(top+floor);
            if(value>emission[p.key-first])
            {
                emission[p.key-first]=value;
                trace.peak[p.key-first]=static_cast<signed char>(i);
            }
        }
        const int best=int(std::max_element(scores.begin(),scores.end())-scores.begin());
        const auto cost=scores[best]-penalty;
        for(int j=0;j<pitches;++j)
        {
            trace.before[j]=static_cast<unsigned char>(scores[j]>=cost?j:best);
            scores[j]=emission[j]+std::max(cost,scores[j])-cost;
        }
    }
    std::vector<int> track(frames.size());
    int index=int(std::max_element(scores.begin(),scores.end())-scores.begin());
    for(int t=int(frames.size());t-->0;)
    {
        track[t]=history[t].peak[index];
        index=history[t].before[index];
    }
    return track;
}

inline Voice melody(std::vector<Frame>& frames,float floor)
{
    const auto selected=path(frames,floor);
    const int n=int(frames.size());
    std::vector<int> active;
    std::vector<float> pitch(frames.size());
    for(int t=0;t<n;++t)
    {
        if(selected[t]<0)continue;
        const auto& f=frames[t];
        const auto& peak=f.peaks[selected[t]];
        if(peak.level<.015f*f.level)continue;
        pitch[t]=69.f+12.f*std::log2(peak.hz/440.f);
        active.push_back(t);
    }
    Voice voice;
    voice.curve.resize(frames.size());
    for(int i=0;i<int(active.size());)
    {
        const int start=active[i];
        const int key=frames[start].peaks[selected[start]].key;
        int j=i+1;
        for(;j<int(active.size());++j)
        {
            const auto k=active[j],prev=active[j-1];
            if(k-prev>4)break;
            if(frames[k].peaks[selected[k]].key!=key &&
               (std::abs(pitch[k]-pitch[prev])>.70f || std::abs(pitch[k]-key)>3.5f))break;
        }
        if(j-i>=3)
        {
            const int end=active[j-1]+1;
            if(!voice.notes.empty() && start-voice.notes.back().end<=2)
                voice.notes.back().end=start;
            voice.notes.push_back({start,end,key});
            for(int v=i;v<j;++v)
            {
                const auto t=active[v];
                auto& f=frames[t];
                auto& out=voice.curve[t];
                out.bend=pitch[t]-key;
                const auto root=f.peaks[selected[t]];
                // Let a broad, moving resonance feed the noise oscillator.
                // It should never acquire the strength of a clean sine.
                std::array<int,std::size(partials::numbers)> found;
                float energy=0,position=0;
                for(size_t h=0;h<found.size();++h)
                {
                    const auto index=h==0?selected[t]:nearby(f,root.hz*partials::numbers[h]);
                    found[h]=index;
                    if(index<0)continue;
                    const auto& partial=f.peaks[index];
                    energy+=square(partial.level);
                    position+=partial.pan*square(partial.level);
                }
                const auto local=(frames[std::max(0,t-1)].focus+2.f*f.focus+frames[std::min(n-1,t+1)].focus)*.25f;
                const auto tonal=cap((local-.06f)/.42f,.28f,1.f)*
                    cap(std::sqrt(energy)/(.29f*f.level+1.e-12f),.21f,1.f);
                out.level=std::sqrt(energy)*tonal;
                out.pan=position/(energy+1.e-15f);
                voice.peak=std::max(voice.peak,out.level);
                for(size_t h=0;h<found.size();++h)
                {
                    if(found[h]<0)continue;
                    auto& partial=f.peaks[found[h]];
                    out.shape[h]=partial.level*(1.f+.55f*cap((partial.hz-1250.f)/2800.f));
                    if(partial.level<root.level*.105f)continue;
                    Band(partial.hz).add(f.residual,-.98f*square(partial.level*tonal));
                    partial.level=0;
                }
                if(v==i)continue;
                const auto prev=active[v-1];
                for(int u=prev+1;u<t;++u)
                {
                    auto& gap=voice.curve[u];
                    const float w=float(u-prev)/float(t-prev);
                    const auto& a=voice.curve[prev];
                    gap.bend=std::lerp(a.bend,out.bend,w);
                    gap.pan=std::lerp(a.pan,out.pan,w);
                    gap.level=.45f*std::lerp(a.level,out.level,w);
                    for(size_t h=0;h<found.size();++h)
                        gap.shape[h]=std::lerp(a.shape[h],out.shape[h],w);
                }
            }
        }
        i=j;
    }
    return voice;
}

inline Voice diffuse(const std::vector<Frame>& frames)
{
    Voice layer;
    layer.noise=true;
    layer.curve.resize(frames.size());
    for(size_t t=0;t<frames.size();++t)
    {
        auto& step=layer.curve[t];
        float sum=0;
        for(int j=0;j<bandCount;++j)
        {
            const float gain=j<6?.94f:j<10?1.f:j<12?1.37f:j<13?1.6f:1.1f;
            step.shape[j]=gain*std::sqrt(std::max(0.f,frames[t].residual[j]));
            sum+=square(step.shape[j]);
        }
        step.level=.72f*std::sqrt(sum);
        layer.peak=std::max(layer.peak,step.level);
    }
    // One retrigger per burst, with a new attack on a clear repeat or
    // envelope valley. The noise centres do not depend on the MIDI key
    // until the player turns up key tracking.
    const float gate=std::max(1.e-6f,layer.peak*.012f);
    int start=-1,previous=-1;
    auto close=[&] {
        if(start<0 || previous-start<2)return;
        if(!layer.notes.empty() && start-layer.notes.back().end<5)layer.notes.back().end=start;
        layer.notes.push_back({start,previous+1,60});
    };
    for(int t=0;t<int(frames.size());++t)
    {
        const auto level=layer.curve[t].level;
        if(level<gate)continue;
        if(start<0 || t-previous>8 ||
           (t-start>13 && level>layer.peak*.12f && level>1.58f*layer.curve[t-2].level) ||
           (t-start>125 && level<layer.peak*.24f))
        {
            close();
            start=t;
        }
        previous=t;
    }
    close();
    return layer;
}

inline float stereo(const Signal& pcm,const std::vector<Voice>& voices)
{
    double mid=0,side=0,level=0,panned=0;
    for(const auto& frame:pcm.fullBand){mid+=square(frame[0]);side+=square(frame[1]);}
    for(auto& v:voices)
        for(auto& step:v.curve)
        {
            level+=square(step.level);
            panned+=square(step.level*std::sin(.78539816f*step.pan));
        }
    return cap(float(std::sqrt(std::max(0.,side/(mid+1.e-12)-panned/(level+1.e-12)))));
}

inline Line instrument(const Voice& voice,int number,int program,float width)
{
    Line part;
    part.program=program;
    part.family=lead;
    part.stem="other";
    part.variant=voice.noise?"Swept noise":number==0?"Lead":"Overtones "+std::to_string(number+1);
    part.confidence=.81f;
    part.previews=1;
    auto& params=part.parameters;
    params={{"Match Blend",voice.noise?0.f:100.f},{"Match Sub",0.f},{"Match Stretch",0.f},{"Match Beating",0.f},
            {"Match Air",0.f},{"Match Touch",0.f},{"Match Damping",0.f},{"Match Strike",0.f},{"Match Decay",0.f},
            {"Match Key Tilt",50.f},{"Amp Attack",.02f},{"Amp Decay",1.f},{"Amp Sustain",100.f},
            {"Amp Release",.07f},{"FX Mix",0.f},{"Delay Send",0.f},{"Reverb Mix",0.f},{"Filter Env Amount",0.f},
            {"Cutoff",88.f},{"Resonance",0.f},{"Harmonic EQ Mix",0.f},{"LFO1 -> Pitch",0.f},
            {"Texture Blend",voice.noise?100.f:0.f},{"Texture Focus",64.f},{"Texture Width",100.f*width},
            {"Match Phase",voice.noise?50.f:50.f+50.f*width}};
    const int n=int(voice.curve.size());
    const int count=voice.noise?bandCount:int(std::size(partials::numbers));
    std::array<Line::Curve,bandCount> colour;
    Line::Curve pan,expression;
    double energy=0;
    std::array<double,bandCount> mean{};
    auto point=[](Line::Curve& curve,int ms,float value)
    {
        if(!curve.empty() && curve.back().first==ms)curve.pop_back();
        curve.emplace_back(ms,value);
    };
    for(auto note:voice.notes)
    {
        float high=0;
        for(int t=note.first;t<note.end;++t)high=std::max(high,voice.curve[t].level);
        if(high<.018f*voice.peak || high<1.e-7f)continue;
        Played played;
        played.start=10*note.first;
        played.end=10*note.end;
        played.key=note.key;
        played.strength=high/voice.peak;
        played.level=high;
        played.confidence=part.confidence;
        played.velocity=std::round(cap(117.f*std::sqrt(played.strength),55.f,125.f));
        if(played.start>0 && (part.notes.empty() || part.notes.back().end<played.start))
            point(expression,played.start-10,0);
        part.notes.push_back(played);
        for(int t=note.first;t<note.end;++t)
        {
            const int ms=t*10;
            const auto& a=voice.curve[std::max(0,t-1)];
            const auto& b=voice.curve[t];
            const auto& c=voice.curve[std::min(n-1,t+1)];
            const auto amp=.21f*a.level+.58f*b.level+.21f*c.level;
            point(expression,ms,100.f*cap(amp/voice.peak*115.f/played.velocity));
            if(!voice.noise)
            {
                point(pan,ms,50.f+50.f*cap((a.pan+2.f*b.pan+c.pan)*.25f,-.96f,.96f));
                point(part.bends,std::max(0,ms-2),50.f+(100.f/24.f)*b.bend);
            }
            Colour smooth{};
            float max=1.e-8f;
            for(int h=0;h<count;++h)
            {
                smooth[h]=.21f*a.shape[h]+.58f*b.shape[h]+.21f*c.shape[h];
                max=std::max(max,smooth[h]);
            }
            energy+=square(amp);
            for(int h=0;h<count;++h)
            {
                const auto unit=smooth[h]/max;
                mean[h]+=unit*square(amp);
                point(colour[h],ms,unit*100.f);
            }
        }
        point(expression,played.end,0);
    }
    if(part.notes.empty())return {};
    part.fingerprint=measured(program,part.notes[part.notes.size()/2].key);
    part.fingerprint.program=program;
    part.fingerprint.name=part.variant;
    part.fingerprint.examples=int(part.notes.size());
    auto lane=[&](const std::string& name,Line::Curve& values,float tolerance)
    {
        if(values.empty())return;
        params[name]=values.front().second;
        const auto [lo,hi]=std::minmax_element(values.begin(),values.end(),
                                  [](auto a,auto b){return a.second<b.second;});
        if(hi->second-lo->second<=tolerance)return;
        partials::thin(values,tolerance);
        part.motion[name]=std::move(values);
    };
    if(!part.bends.empty())
    {
        partials::thin(part.bends,.065f);
        params["Pitch Offset"]=part.bends.front().second;
    }
    lane("Lead Expression",expression,1.4f);
    lane("Lead Pan",pan,2.8f);
    for(int j=0;j<count;++j)
    {
        if(voice.noise)
            lane("Texture "+std::to_string(centres[j])+" Hz",colour[j],6.5f);
        else
        {
            part.fingerprint.partials[j+1]=float(mean[j]/std::max(1.e-14,energy));
            lane("Match Partial "+std::to_string(partials::numbers[j]),colour[j],j<4?3.8f:6.5f);
        }
    }
    return part;
}

inline std::vector<Line> make(const Signal& pcm,const Report& report)
{
    int program=-1;
    for(int i=0;i<programCount();++i)
        if(programFamily(i)==lead && std::string_view(programName(i))=="Saw Lead"){program=i;break;}
    if(program<0)return {};
    auto frames=analyse(pcm,[&](double p){if(report)report(.53*p);});
    float peak=0;
    double power=0;
    for(const auto& f:frames)
    {
        peak=std::max(peak,f.peaks[0].level);
        power+=square(f.level);
    }
    if(peak<1.e-6f)return {};
    std::vector<Voice> voices;
    for(int i=0;i<3;++i)
    {
        if(report)report(.53+.11*i);
        auto v=melody(frames,.005f*peak);
        if(v.notes.empty() || v.peak<.015f*peak)break;
        voices.push_back(std::move(v));
    }
    if(voices.empty())return {};
    voices.push_back(diffuse(frames));
    const float width=stereo(pcm,voices);
    std::vector<Line> parts;
    for(const auto& v:voices)
    {
        double sum=0;
        for(const auto& item:v.curve)sum+=square(item.level);
        if(sum<.001*power || v.notes.empty())continue;
        auto line=instrument(v,int(parts.size()),program,width);
        if(!line.notes.empty())parts.push_back(std::move(line));
    }
    return parts;
}

inline bool partOfLead(const Line& part)
{
    if(part.drums || part.stem=="bass" || part.stem=="vocals")return false;
    return part.stem=="other" || part.stem.starts_with("other / ") ||
        ((part.stem=="mix" || part.stem.empty()) && !isBass(part.family));
}

// Compare the original orchestration and the synthesised alternative on
// the same cuts, using the actual installed instruments, including motion
// and inserts. Both halves of the recording must support the change.
inline bool choose(const Signal& pcm,Arrangement& song,const Report& progress)
{
    const int length=int(pcm.fullBand.size());
    if(progress)progress(.0);
    if(length<150 || length>90000)return false;
    std::vector<const Line*> prior;
    int drums=0;
    for(const auto& line:song.lines)
    {
        if(line.drums)drums+=int(line.notes.size());
        if(!partOfLead(line))continue;
        if(line.family==choir && line.stem=="other")return false;
        prior.push_back(&line);
    }
    if(prior.empty() || prior.size()>14 || drums<length/30)return false;
    std::vector<Line> layers=make(pcm,[&](double p){if(progress)progress(.41*p);});
    if(layers.size()<2)return false;
    Analysis analysis;
    analysis.availableBands=mixBands;
    analysis.spectrum=measure(pcm);
    const auto regions=selectSegments(analysis,song);
    const auto source=spectral::spectrum(pcm,regions,false);
    const Objective target(analysis,regions,1,true);
    if(target.norm<1.e-9)return false;
    Comparisons batch;
    for(auto* p:prior)batch.add(*p,p->program,p->parameters,&p->inserts);
    for(auto& layer:layers)batch.add(layer,layer.program,layer.parameters);
    auto rendered=batch.listen(regions,[&](double p){if(progress)progress(.41+.57*p);},
        [&](const Signal& audio,Trial& trial){trial.magnitudes=spectral::spectrum(audio,regions,true);});
    Trials original,candidate;
    for(size_t i=0;i<rendered.size();++i)
    {
        auto& trial=rendered[i];
        if(i>=prior.size() && (!trial.controls.count("Lead Expression") || !trial.controls.count("Texture Blend")))
            return false;
        if(trial.magnitudes.size()!=source.size() || trial.frames.size()!=target.target.size())continue;
        target.evaluate(trial);
        if(trial.power<1.e-12)continue;
        auto& group=i<prior.size()?original:candidate;
        group.emplace_back().push_back(std::move(trial));
    }
    if(original.empty() || candidate.empty())return false;
    auto score=[&](const Trials& tracks)
    {
        const auto mix=compare(target,tracks);
        spectral::Spectrum sum(source.size());
        for(size_t i=0;i<tracks.size();++i)
            for(size_t bin=0;bin<sum.size();++bin)
                sum[bin]+=square(float(mix.gain[i])*tracks[i].front().magnitudes[bin]);
        for(auto& x:sum)x=std::sqrt(x);
        return spectral::Fit(source,sum);
    };
    const auto before=score(original), after=score(candidate);
    if(!after.beats(before) || after.total+.022>=before.total || after.total>.34)return false;
    const auto selected=1.f-float(after.total);
    std::erase_if(song.lines,partOfLead);
    for(auto& part:layers)
    {
        part.choices.push_back({part.program,selected,selected});
        part.similarity=selected;
        part.spectralBefore=float(before.total);
        part.spectralAfter=float(after.total);
        part.spectralTrials=1;
        song.lines.push_back(std::move(part));
    }
    if(progress)progress(1.);
    return true;
}
} // namespace texture
