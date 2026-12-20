// Included in RenderMatch.cpp after SpectralSearch.h. Durations are in ms.
// A MIDI note stops driving an envelope before its audible end. Find
// a change of slope in the measured level, then audition the proposed
// note-off and the release control independently. Keep recorded echoes
// outside the direct fall. Never write a reference contour to the patch.
namespace keyRelease
{
struct Edge
{
    int gate=0;
    float release=0, quality=0;
};
inline float median(std::vector<float> observations)
{
    if(observations.empty())return 0;
    auto m=observations.begin()+observations.size()/2;
    std::nth_element(observations.begin(),m,observations.end());
    return *m;
}
// The knob spans 1 ms to 10 seconds. Estimate its full duration from
// the time between two levels, allowing for the actual envelope law.
struct Law
{
    float exponent, floor, scale;
    explicit Law(const Parameters& controls)
    {
        auto get=[&](const char* k,float fallback){
            const auto it=controls.find(k);
            return it==controls.end()?fallback:it->second;
        };
        exponent=get("Log Envelope",100.f)>.5f ? 4.f+3.f*(get("Envelope Curve",50.f)*.02f-1.f) : 0.f;
        floor=std::exp(-exponent);
        scale=exponent>0 ? 1.f/(1.f-floor) : 1.f;
    }
    float time(float y)const
    {
        return exponent>0 ? -std::log(floor+(1.f-floor)*y)/exponent : 1.f-y;
    }
    float amplitude(float t)const
    {
        if(t>=1.f)return 0.f;
        if(t<=0.f)return 1.f;
        return exponent>0 ? (std::exp(-t*exponent)-floor)*scale : 1.f-t;
    }
};

inline Edge locate(const float* x,int n,int expected,const Law& law)
{
    if(n<55 || expected<22)return {};
    const int head=std::min(n-15,std::clamp(expected+20,58,420));
    const int top=int(std::max_element(x,x+head)-x);
    const float peak=x[top];
    if(peak<1.e-6f)return {};
    // Require a real, sustained dip. A slow beat in a detuned unison or
    // the gap between a pick and its body is not an amplitude release.
    int quiet=0,end=0;
    for(int i=top+1;i<n;++i)
    {
        quiet=x[i]<.103f*peak ? quiet+1 : 0;
        if(quiet>=12){end=i-11;break;}
    }
    if(!end || end<33)return {};
    for(int t=end+12;t<std::min({n,end+52,expected-15});t+=4)
        if(x[t]>.47f*peak)return {};
    // At the knee the recent body must be steadier than the slope
    // following it. This avoids calling a pluck's entire decay release.
    Edge found;
    float best=1.e6f;
    for(int g=std::max(23,top-5);g<end;g+=2)
    {
        float body=0.f,older=0.f;
        for(int j=0;j<8;++j){body+=x[g-j];older+=x[g-12-j];}
        body*=.125f;
        older*=.125f;
        if(body<.205f*peak || older>body*1.56f || older<.35f*body)continue;
        // First estimate from the middle slope. The smoothed RMS
        // floor is less dependable than the 25-75 percent range.
        int knee=g;
        while(knee<end && x[knee]>.40f*body)++knee;
        if(knee>=end || knee<=g+1)continue;
        const float decay=(knee-g)/law.time(.4f);
        if(decay<4.f || decay>2500.f)continue;
        const float relative=(older-body)/body;
        float error=.14f*relative*relative;
        int count=0;
        float residual=0;
        const int step=std::max(1,(end-g)/30);
        for(int t=g;t<=end;t+=step)
        {
            const float d=x[t]/body-law.amplitude((t-g)/decay);
            residual+=std::min(d*d,.25f);
            ++count;
        }
        const float anchor=float(std::abs(g-expected))/std::max(65,expected);
        error+=residual/count+.004f*std::min(1.f,anchor*anchor)+.00045f*peak/body;
        if(error<best)
        {
            best=error;
            found={g,decay,cap(1.f-error*26.f)*cap(2.75f*body/peak)};
        }
    }
    return found;
}

inline std::vector<float> smooth(const std::vector<float>& x)
{
    auto y=x;
    for(size_t i=4;i+4<x.size();++i)
        y[i]=std::accumulate(x.begin()+i-4,x.begin()+i+5,0.f)/9.f;
    return y;
}
inline bool applies(const Line& part)
{
    if(part.drums || part.fingerprint.custom || part.notes.size()<3 ||
       part.motion.count("Amp Release") || part.motion.count("Amp Attack"))return false;
    const auto id=programFamily(part.program);
    return id==lead || id==virus || id==pad || id==pluck || id==bassSynth || id==stringSynth;
}
struct Window
{
    size_t index;
    int count,start,offset,duration;
    Edge edge;
};
struct Study
{
    std::vector<Window> events;
    std::vector<float> curve;
    float knob=0,peak=0;
    int support=0,clearGaps=0;
    Study(const Line& part,const std::vector<float>& y,const std::vector<Segment>& regions,
          const Parameters& controls,bool keepCurve=true)
    {
        if(y.empty())return;
        const Law law(controls);
        std::vector<float> falls;
        const int n=int(y.size());
        for(auto region:regions)
        {
            const int origin=region.start*20,stop=origin+region.frames*20;
            const int offset=int(curve.size())-origin;
            for(int j=origin;j<stop;++j)
            {
                const auto level=j<n?y[j]:0.f;
                if(keepCurve)curve.push_back(level);
                peak=std::max(peak,level);
            }
            auto& keys=part.notes;
            for(size_t j=0;j<keys.size();++j)
            {
                const auto& e=keys[j];
                if(e.start>=stop)break;
                if(e.slide || e.start<origin+(origin>0?200:0) || e.end-e.start<25 ||
                   (j && keys[j-1].start+11>=e.start))continue;
                size_t k=j+1;
                while(k<keys.size() && keys[k].start<=e.start+11)++k;
                const int end=std::min({stop-4,n,e.end+1470,e.start+2800,k<keys.size()?keys[k].start-4:n});
                const int span=end-e.start;
                if(span<56 || e.end>end+135)continue;
                auto* v=y.data()+e.start;
                const float height=*std::max_element(v,v+std::min(262,span));
                if(height<std::max(1.e-6f,.05f*peak))continue;
                auto edge=locate(v,span,e.end-e.start,law);
                if(edge.quality>.57f)
                {
                    // Account for the short RMS window when the decay
                    // is of comparable duration to its analysis window.
                    edge.release=std::max(6.f,edge.release-std::max(0.f,24.f-.28f*edge.release));
                    falls.push_back(edge.release);
                }
                if(span>e.end-e.start+65)
                {
                    // At least 40 consecutive ms of a true floor after
                    // the gate, before a new onset. This is evidence for
                    // auditioning less built-in delay and reverb.
                    const int begin=e.end-e.start+20;
                    if(*std::max_element(v+span-40,v+span)<.023f*height &&
                       *std::min_element(v+begin,v+span)<.009f*height)++clearGaps;
                }
                events.push_back({j,int(k-j),e.start,offset+e.start,span,edge});
            }
        }
        knob=median(falls);
        for(const auto t:falls)if(std::abs(t-knob)<std::max(16.f,knob*.56f))++support;
        if(support<std::max(3,int(falls.size()+1)/2))knob=0;
    }
    // Penalise excess level in genuine gaps and the loss of audible
    // tails symmetrically. Score the same windows for every candidate.
    double loss(const Trial& x)const
    {
        if(curve.empty() || x.envelope.size()<curve.size())return 1.;
        const auto rendered=smooth(x.envelope);
        double score=0,mass=0;
        for(const auto& e:events)
        {
            int n=e.duration;
            const auto* a=curve.data()+e.offset;
            const auto* b=rendered.data()+e.offset;
            const int head=std::min(n,std::max(48,std::min(350,e.edge.gate)));
            const float pin=*std::max_element(a,a+head);
            const float out=*std::max_element(b,b+head);
            if(pin<1.e-6f)continue;
            const float gain=out>1.e-8f ? pin/out : 0.f;
            double sum=0,weight=0;
            for(int j=0;j<n;j+=3)
            {
                const float u=cap(a[j]/pin,0.f,1.6f);
                const float v=cap(b[j]*gain/pin,0.f,1.6f);
                const float w=1.f+(std::max(u,v)<.085f?.0f:1.4f)*(u<.3f || v<.3f);
                sum+=w*square(u-v);
                weight+=w;
            }
            const double confidence=std::sqrt(pin/(peak+floorLevel));
            score+=confidence*(sum/weight);
            mass+=confidence;
        }
        return score/(mass+1.e-9);
    }
    int retime(Line& line,const Law& law)const
    {
        int changed=0;
        for(const auto& e:events)
        {
            if(e.edge.quality<.57f || std::abs(e.edge.release-knob)>std::max(25.f,.72f*knob))continue;
            const int next=e.start+e.duration-1;
            const int end=std::min(next,e.start+std::max(22,int(std::lround(e.edge.gate+
                law.time(.4f)*(e.edge.release-knob)))));
            const int previous=line.notes[e.index].end;
            for(int j=0;j<e.count;++j)
            {
                auto& note=line.notes[e.index+size_t(j)];
                if(note.slide || std::abs(note.end-previous)>125 || end<note.start+20 ||
                   end-note.start>2*(note.end-note.start)+75 || std::abs(end-note.end)<5)continue;
                note.end=end;
                ++changed;
            }
        }
        return changed;
    }
};

// A slow detuned pad sometimes produces a second pitch detection on a
// level ripple. Only join adjacent identical pitches whose level remains
// continuous. An attack or a short rest keeps two distinct key presses.
inline bool joined(Line& legato,const Line& src,const std::vector<float>& y)
{
    if(y.empty() || src.notes.size()<6 || !src.motion.empty() || !src.voicing.empty())return false;
    std::vector<Played> notes;
    int joins=0;
    for(const auto& e:src.notes)
    {
        if(!notes.empty() && notes.back().key==e.key && !notes.back().slide && !e.slide &&
           e.start>=notes.back().start+105 && e.start>=notes.back().end-15 &&
           e.start<=notes.back().end+65 && e.start>=76 && e.start+75<int(y.size()))
        {
            const auto at=y.data()+e.start;
            const auto [low,high]=std::minmax_element(at-41,at+42);
            const float body=std::max(*std::max_element(at-76,at-40),*std::max_element(at+42,at+74));
            if(*low>std::max(*high,body)*.48f && *high>1.e-6f)
            {
                notes.back().end=e.end;
                ++joins;
                continue;
            }
        }
        notes.push_back(e);
    }
    if(joins<3 || notes.size()<3 || joins<.15*src.notes.size())return false;
    legato=src;
    legato.notes=std::move(notes);
    return true;
}

inline void refine(const Signal& pcm,const Analysis& analysis,const Selection& options,
                   Arrangement& song,const Report& report)
{
    if(!options.audition || options.requested.custom || options.requested.program>=0 ||
       !options.library.empty() || song.lines.empty() || song.lines.size()>10 ||
       analysis.spectrum.size()<16 || std::none_of(song.lines.begin(),song.lines.end(),applies))return;
    const auto count=song.lines.size();
    const bool single=count==1;
    auto regions=selectSegments(analysis,song);
    if(regions.empty())return;
    const Objective target(analysis,regions);
    if(target.peak<1.e-7f)return;
    const auto source=spectral::spectrum(pcm,regions,false);
    const MeasurePreview metric=[&](const Signal& audio,Trial& t){
        t.magnitudes=spectral::spectrum(audio,regions,true);
    };
    Comparisons baseline;
    for(const auto& part:song.lines)baseline.add(part,part.program,part.parameters,&part.presetInserts);
    auto takes=baseline.listen(regions,[&](double p){if(report)report(.15*p);},metric);
    Trials original(count);
    for(size_t i=0;i<count;++i)
    {
        target.evaluate(takes[i]);
        if(takes[i].power<1.e-11 || takes[i].magnitudes.size()!=source.size())return;
        original[i].push_back(std::move(takes[i]));
    }
    const auto mix=compare(target,original);
    std::vector<float> y;
    if(single)y=smooth(energyCurve(pcm));
    for(size_t index=0;index<count;++index)
    {
        auto& part=song.lines[index];
        const auto& first=original[index].front();
        if(!applies(part) || !first.controls.count("Amp Release"))continue;
        ++part.previews;
        const auto mask=spectral::component(source,original,mix,index);
        auto assess=[&](const Trial& t){return spectral::Fit(mask,t.magnitudes);};
        auto best=assess(first);
        if(best.total<.0006 || best.total>.66)continue;
        const auto& dials=first.controls;
        const float current=1.f+99.99f*dials.at("Amp Release");
        const Study study(part,y,regions,dials);
        // Multiple layers sharing the same source need a per-pitch
        // target instead of a broadband envelope from the whole stem.
        const envelope::Listening keys(part,target,regions);
        if(single?study.events.size()<3:keys.regions.size()<4)continue;
        auto loss=[&](const Trial& t){return single?study.loss(t):keys.loss(t);};
        const double initial=loss(first);
        if(initial<.00065)continue;
        Line edited;
        bool gate=false;
        if(single && study.knob>0)
        {
            edited=part;
            gate=study.retime(edited,Law(dials))>=2;
        }
        Comparisons batch;
        std::vector<bool> moved;
        auto add=[&](float ms,bool adjusted)
        {
            ms=cap(ms,4.f,2600.f);
            if(!adjusted && std::abs(ms-current)<std::max(1.5f,current*.045f))return;
            auto edits=part.parameters;
            edits["Amp Release"]=(ms-1.f)/99.99f;
            for(size_t k=0;k<batch.takes.size();++k)
                if(moved[k]==adjusted && std::abs(batch.takes[k].edits.at("Amp Release")-
                   edits["Amp Release"])<.025f)return;
            batch.add(adjusted?edited:part,part.program,edits,&part.presetInserts);
            moved.push_back(adjusted);
        };
        const float fit=study.knob;
        if(fit>0)
        {
            add(fit,false);
            if(gate)
            {
                add(fit,true);
                add(current,true);
                add(.69f*fit,true);
                add(1.36f*fit,true);
            }
        }
        // Never assume a lead should be dry or a pad should linger.
        // Keep independent shorter and longer proposals in the search.
        add(std::min(52.f,current*.31f),false);
        add(std::max(88.f,current*2.35f),false);
        if(!fit || !gate)
        {
            add(.65f*current,false);
            add(std::max(290.f,current*1.46f),false);
        }
        const bool dryGaps=study.clearGaps>=3 && study.clearGaps>=.35*study.events.size();
        if(dryGaps && options.autoInserts)
        {
            auto drier=[&](Parameters controls,bool move)
            {
                int disabled=0;
                for(auto name:{"Delay Send","Reverb Mix"})
                    if(dials.count(name) && dials.at(name)>.10f && !part.motion.count(name))
                    {
                        controls[name]=0;
                        ++disabled;
                    }
                if(!disabled)return;
                batch.add(move?edited:part,part.program,controls,&part.presetInserts);
                moved.push_back(move);
            };
            drier(part.parameters,false);
            if(fit>0)
            {
                auto dry=part.parameters;
                dry["Amp Release"]=(fit-1.f)/99.99f;
                drier(dry,gate);
            }
        }
        const auto heldStart=batch.takes.size();
        Line legato;
        if(single && joined(legato,part,y))
        {
            Study held(legato,y,{{0,int(analysis.spectrum.size())}},dials,false);
            std::vector<float> attack;
            for(const auto& e:held.events)
            {
                const auto* start=y.data()+e.start;
                const int left=std::min(330,e.duration);
                const float top=*std::max_element(start,start+left);
                const auto begin=std::find_if(start,start+left,[&](float v){return v>.80f*top;});
                attack.push_back(float(begin-start));
            }
            const auto rise=median(attack);
            if(held.knob>80 && rise>18.f && held.support>=3)
            {
                const Law law(dials);
                const float tail=held.knob;
                held.retime(legato,law);
                for(auto& e:legato.notes)
                {
                    // When the new note obscures the decay, preserve the
                    // attack and let the measured release cross the join.
                    if(e.end-e.start>tail*.95f && tail>400.f)
                        e.end=std::min(e.end,std::max(e.start+int(2*rise),e.end-int(.34f*tail)));
                }
                for(auto amount:{.78f,1.f,1.22f})
                {
                    auto controls=part.parameters;
                    controls["Amp Attack"]=(cap(1.72f*rise,8.f,650.f)-1.f)/99.99f;
                    controls["Amp Release"]=(cap(tail*amount,18.f,2900.f)-1.f)/99.99f;
                    batch.add(legato,part.program,controls,&part.presetInserts);
                }
                auto preset=part.parameters;
                for(auto name:{"Amp Attack","Amp Decay","Amp Sustain","Amp Release","Match Blend"})
                    preset.erase(name);
                batch.add(legato,part.program,preset,&part.presetInserts);
            }
        }
        auto heard=batch.listen(regions,[&](double p){
            if(report)report(.15+.85*(index+p)/count);
        },metric);
        part.previews+=int(heard.size());
        const double weight=single?.42:.13;
        double cost=best.total+weight*initial;
        const auto prior=best;
        size_t win=heard.size();
        for(size_t j=0;j<heard.size();++j)
        {
            const auto& t=heard[j];
            if(t.frames.size()!=target.target.size() || t.magnitudes.size()!=mask.size() ||
               t.envelope.empty())continue;
            const auto test=assess(t);
            const auto error=loss(t);
            const double score=test.total+weight*error;
            if(single && !fit && j<heldStart && study.clearGaps<2 && !dryGaps &&
               test.total+.0018>=prior.total)continue;
            if(score+.00028<cost && error<initial+.00001 &&
               test.total<=prior.total+(single && fit>0?.00030:-.00018) &&
               test.even<prior.even+.0023 && test.odd<prior.odd+.0023)
            {
                cost=score;
                win=j;
            }
        }
        if(win==heard.size())continue;
        part.parameters=std::move(heard[win].adjustments);
        if(win>=heldStart)part.notes=std::move(legato.notes);
        else if(moved[win])
        {
            if(regions.size()==1 && regions.front().start==0 &&
               size_t(regions.front().frames)==analysis.spectrum.size())
                part.notes=std::move(edited.notes);
            else
            {
                Study all(part,y,{{0,int(analysis.spectrum.size())}},dials,false);
                all.knob=study.knob;
                all.retime(part,Law(dials));
            }
        }
    }
}
} // namespace keyRelease