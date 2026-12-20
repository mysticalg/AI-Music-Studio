#pragma once

// Short-time spectra for comparing the articulation of several instruments
// at once. The centre of each window is on the original audio clock.
namespace phrases
{
constexpr int hopMs=5, hopSize=rate*hopMs/1000;
constexpr int frameSize=640, fftSize=1024, bins=288;
constexpr float spacing=float(rate)/fftSize;

inline float pitchHz(float key){return 440.f*std::exp2((key-69.f)/12.f);}

struct Spectrum
{
    std::array<float,bins> amp{};
    float power=0;
    float at(float bin) const
    {
        const int k=int(bin);
        if(k<0 || k>=bins-1)return 0;
        return amp[k]+(bin-k)*(amp[k+1]-amp[k]);
    }
    float peak(float centre, float radius=1.f) const
    {
        float value=0;
        for(int k=std::max(1,int(std::ceil(centre-radius)));k<=std::min(bins-1,int(centre+radius));++k)
            value=std::max(value,amp[k]);
        return value;
    }
    float centre(float bin,float radius=1.5f) const
    {
        int k0=0;
        for(int k=std::max(1,int(std::ceil(bin-radius)));k<=std::min(bins-2,int(bin+radius));++k)
            if(amp[k]>amp[k0])k0=k;
        if(!k0)return bin;
        const float a=amp[k0-1], b=amp[k0], c=amp[k0+1];
        return float(k0)+cap(.5f*(c-a)/std::max(1.e-8f,2*b-a-c),-.5f,.5f);
    }
};

struct Windows
{
    juce::dsp::FFT transform{10};
    std::array<float,fftSize*2> data{};
    std::array<float,frameSize> window{};
    Windows()
    {
        for(int i=0;i<frameSize;++i)
            window[i]=(2.f-2.f*std::cos(float(2.*std::numbers::pi*i/frameSize)))/frameSize;
    }
    Spectrum get(const std::vector<float>& samples,int frame)
    {
        Spectrum result;
        const int start=frame*hopSize-frameSize/2;
        const int first=std::max(0,-start), last=std::min(frameSize,int(samples.size())-start);
        if(last<=first)return result;
        std::fill(data.begin(),data.end(),0.f);
        for(int i=first;i<last;++i)data[i]=samples[start+i]*window[i];
        transform.performFrequencyOnlyForwardTransform(data.data(),true);
        for(int k=2;k<bins;++k)
        {
            result.amp[k]=data[k];
            result.power+=square(data[k]);
        }
        result.power*=frameSize/(1.5f*fftSize);
        return result;
    }
};

struct Frames
{
    std::vector<Spectrum> binsAt;
    int origin=0;
    void read(Windows& windows,const std::vector<float>& samples,int first,int end)
    {
        origin=first;
        binsAt.resize(size_t(end-first));
        for(int j=first;j<end;++j)binsAt[size_t(j-first)]=windows.get(samples,j);
    }
    const Spectrum& operator[](int frame) const
    {
        return binsAt[size_t(std::clamp(frame-origin,0,int(binsAt.size())-1))];
    }
};

// Compare a resonant low-pass strike in pitch-relative coordinates. The
// oscillator stays in tune as the peak crosses successively lower partials.
// Each row is a snapshot of the expected distribution, 20 ms apart.
struct Stroke
{
    int frame=0, key=0;
    float score=0, level=0, fall=0, tune=0, brightness=0;
    int gate=0;
};
constexpr float sweep[][9]={
    {.56f,.33f,.29f,.25f,.19f,.20f,.15f,.38f,.31f},
    {.55f,.30f,.30f,.26f,.41f,.27f,.25f,.32f,.18f},
    {.46f,.28f,.25f,.35f,.72f,.24f,.18f,.10f,.07f},
    {.30f,.25f,.27f,.72f,.42f,.31f,.09f,.08f,.06f},
    {.20f,.31f,.48f,.92f,.15f,.13f,.07f,.04f,.04f},
    {.18f,.31f,.88f,.36f,.12f,.08f,.04f,.02f,.02f},
    {.16f,.31f,.88f,.22f,.11f,.06f,.02f,.02f,.02f},
};
struct Comb
{
    static constexpr int teeth=9;
    std::array<float,teeth> band{};
    float power=0, attack=0, rms=0;
    void measure(const Spectrum& a,float root)
    {
        power=0;
        for(int k=0;k<teeth;++k)
        {
            band[k]=a.at((k+1)*root);
            power+=square(band[k]);
        }
        rms=std::sqrt(a.power);
        attack=band[4]+band[6]+band[7]+band[8];
    }
};
inline Stroke strike(const Comb* c,int frame,int key,int step)
{
    // A stationary, bright chord can light up all these bands. Require
    // contrast in both directions, including a delayed lower resonance.
    const auto& front=c[step];
    const auto& tail=c[step*5];
    const float rising=tail.band[2]+c[step*6].band[2]-front.band[2]-c[step*2].band[2];
    const float falling=front.attack+c[0].attack-c[step*5].attack-c[step*6].attack;
    const float tip=c[2*step].band[4]+c[3*step].band[3]+c[4*step].band[3];
    const float motion=tip-front.band[3]-tail.band[4]-c[step*6].band[3];
    const float down=falling+.5f*rising+motion;
    if(falling<=.045f*front.rms || motion<0 || down<.25f*front.rms)return {};
    float dot=0, ref=0, sum=0, total=0, edge=0;
    for(int t=0;t<7;++t)
    {
        const auto& input=c[step*t];
        for(int k=0;k<Comb::teeth;++k)
        {
            dot+=sweep[t][k]*input.band[k];
            ref+=square(sweep[t][k]);
            if(k>=6)edge+=square(input.band[k]);
        }
        sum+=input.power;
        total+=square(input.rms);
    }
    const float a=dot/std::sqrt(ref*(sum+1.e-10f));
    const float b=cap(std::sqrt(sum/(total+1.e-10f)));
    const float energy=std::sqrt(sum/7.f+1.e-10f);
    const float contrast=cap(down/(energy*4.5f));
    const float score=a*(.47f+.35f*b+.18f*contrast);
    return {frame,key,score,energy,contrast,0.f,std::sqrt(edge/(sum+.000001f)),step*7};
}
inline std::vector<Stroke> scan(const Frames& data,int begin,int end,float threshold=.58f)
{
    std::vector<Stroke> out;
    std::vector<Comb> comb(size_t(end-begin+44));
    std::vector<Stroke> best(comb.size());
    for(int key=36;key<=58;++key)
    {
        const float root=pitchHz(key-.09f)/spacing;
        for(int i=0;i<int(comb.size());++i)comb[i].measure(data[begin+i],root);
        for(int i=0;i<end-begin;++i)
        {
            if(comb[i].rms<.00001f)continue;
            for(int dt:{4,3,5,6})
            {
                const auto hit=strike(comb.data()+i,begin+i,key,dt);
                if(hit.score>best[i].score)best[i]=hit;
            }
        }
    }
    for(int i=0;i<end-begin;++i)
    {
        auto h=best[i];
        if(h.score<threshold)continue;
        const auto value=[](const auto& x){return x.score*std::sqrt(x.level);};
        int nearby=0;
        for(int j=std::max(0,i-11);j<std::min(end-begin,i+12);++j)
            if(value(best[j])>value(h))++nearby;
        if(nearby)continue;
        out.push_back(h);
    }
    return out;
}


// A fast repeated strike may stop before its filter reaches the lowest
// harmonics. Compare that opening separately and check for a real release.
inline Stroke shortNote(const Comb* p,int frame,int key)
{
    float dot=0,sum=0,total=0,shape=0,high=0;
    for(int j=0;j<=8;j+=2)
    {
        const auto& hit=p[j];
        const float weight=1.f-.026f*float(j);
        for(int k=0;k<Comb::teeth;++k)
        {
            const float model=sweep[std::min(1,j/6)][k]*weight;
            dot+=hit.band[k]*model;
            shape+=square(model);
            if(k>=6)high+=square(hit.band[k]);
        }
        sum+=hit.power;
        total+=square(hit.rms);
    }
    if(total<1.e-8f || sum<1.e-8f)return {};
    const float purity=cap(std::sqrt(sum/total));
    const float strength=std::sqrt(sum*.2f);
    const float edge=std::sqrt(high/sum);
    const float cut=cap(1.f-std::sqrt(.5f*(p[12].power+p[14].power))/strength);
    const float onset=cap(1.f-std::sqrt(.5f*(p[-5].power+p[-4].power))/strength);
    if(edge<.153f || cut<.31f || onset<.06f)return {};
    const float score=dot/std::sqrt(shape*sum)*(.4f+.32f*purity+.11f*onset+.17f*cut);
    return {frame,key,score,strength,cut,0,edge,6};
}

inline float pitchError(const Frames& data,const Stroke& h)
{
    const float root=pitchHz(float(h.key))/spacing;
    float sum=0, weight=0;
    for(int j=0;j<h.gate;j+=3)
    {
        const auto& frame=data[h.frame+j];
        for(int k=2;k<=9;++k)
        {
            const float bin=k*root;
            const float pitch=frame.centre(bin,std::max(1.3f,bin*.023f));
            const float error=12.f*std::log2(pitch/bin);
            const float w=square(frame.at(bin))*std::min(1.f,k*.21f);
            if(std::abs(error)<.55f){sum+=error*w;weight+=w;}
        }
    }
    return sum/(weight+1.e-12f);
}
inline std::vector<Stroke> pick(const Frames& data,int begin,int end)
{
    const auto seeds=scan(data,begin-120,end+120,.595f);
    std::array<float,128> support{};
    for(const auto& hit:seeds)
        support[hit.key]+=cap((hit.score-.62f)*11.f);
    const int key=int(std::max_element(support.begin(),support.end())-support.begin());
    if(support[key]<3.4f)return {};
    // Only admit a pattern that recurs in the same region. Ignore an
    // isolated filter movement or a single resonant chord.
    std::vector<int> active;
    std::vector<float> powers;
    for(auto& item:seeds)
    {
        if(item.key!=key || item.score<.625f)continue;
        float trust=0;
        int neighbours=0;
        for(auto& other:seeds)
            if(std::abs(other.frame-item.frame)<459 && other.key==key)
            {
                trust+=cap(10.f*(other.score-.603f));
                ++neighbours;
            }
        if(neighbours>=6 && trust>4.9f)
        {
            active.push_back(item.frame);
            powers.push_back(item.level);
        }
    }
    if(active.empty())return {};
    auto mid=powers.begin()+powers.size()/2;
    std::nth_element(powers.begin(),mid,powers.end());
    const float typical=*mid;
    const int origin=begin-96;
    std::vector<Comb> comb(size_t(end-origin+120));
    const float root=pitchHz(float(key)-.09f)/spacing;
    for(int i=0;i<int(comb.size());++i)comb[i].measure(data[i+origin],root);
    std::vector<Stroke> proposals;
    for(int t=begin-66;t<end+60;++t)
    {
        auto it=std::lower_bound(active.begin(),active.end(),t-422);
        if(it==active.end() || *it>t+422)continue;
        auto* c=comb.data()+t-origin;
        if(c->rms<.15f*typical)continue;
        auto h=shortNote(c,t,key);
        if(h.score>=.58f && h.level>.34f*typical)proposals.push_back(h);
        for(int dt:{4,3,5,6})
        {
            auto hit=strike(c,t,key,dt);
            if(hit.score>=.522f && hit.level>=.32f*typical)
                proposals.push_back(hit);
        }
    }
    auto strength=[&](const Stroke& q)
    {
        const float level=cap(q.level/typical,.41f,1.3f);
        const auto* c=comb.data()+q.frame-origin;
        const float rise=cap((q.level-std::sqrt(c[-6].power)) / q.level);
        const float length=q.gate<10?.864f:q.gate==28?1.f:.966f;
        return q.score*length*(.78f+.17f*level+.05f*rise);
    };
    std::sort(proposals.begin(),proposals.end(),[&](const Stroke& a,const Stroke& b){
        return strength(a)>strength(b);
    });
    std::vector<Stroke> found;
    for(auto& h:proposals)
    {
        if(std::any_of(found.begin(),found.end(),[&](const Stroke& q){
            const auto& first=h.frame<q.frame?h:q;
            return std::abs(q.frame-h.frame)<(first.gate<10?15:std::max(31,first.gate));
        }))continue;
        h.tune=pitchError(data,h);
        // Estimate the offset of the first resonance peak from the gate.
        // Use the attack, never the distance to a tempo subdivision.
        const auto* c=comb.data()+h.frame-origin;
        int start=h.gate<10?-3:-6;
        float best=0;
        for(int k=(h.gate<10?-6:-11);k<=1;++k)
        {
            const float score=std::sqrt(c[k+3].power)-std::sqrt(c[k-2].power)
                             +.23f*(c[k+3].attack-c[k-2].attack);
            if(score>best){best=score;start=k;}
        }
        h.frame+=std::clamp(start,h.gate<10?-5:-10,h.gate<10?0:-2)-2;
        found.push_back(h);
    }
    std::sort(found.begin(),found.end(),[](auto& a,auto& b){return a.frame<b.frame;});
    std::vector<Stroke> out;
    for(size_t i=0;i<found.size();++i)
    {
        const auto& h=found[i];
        if(h.frame<begin || h.frame>=end)continue;
        if(h.gate<10 && h.score<.72f)
        {
            bool group=false;
            for(auto& neighbour:found)
                if(neighbour.gate<10 && std::abs(neighbour.frame-h.frame)<=30 &&
                    std::abs(neighbour.frame-h.frame)>11)group=true;
            if(!group)continue;
        }
        out.push_back(h);
    }
    return out;
}

inline float median(std::vector<float> values,float fallback=0)
{
    if(values.empty())return fallback;
    auto middle=values.begin()+values.size()/2;
    std::nth_element(values.begin(),middle,values.end());
    return *middle;
}

inline float envTime(float ms){return cap((ms-1.f)/99.99f,0,100);}
inline float finePitch(float semitones){return cap(50.f+semitones*(100.f/24.f),0,100);}
inline void envelopes(Line& part,float cutoff,float q,float depth,float fa,float fd,float fs,float fr,
                      float a,float d,float s,float r)
{
    auto& p=part.parameters;
    p["Cutoff"]=cap((cutoff-20.f)/199.8f,0,100);
    p["Resonance"]=cap((q-.1f)/.099f,0,100);
    p["Filter Env Amount"]=cap(depth*.01f,0,100);
    p["Filter Attack"]=envTime(fa);
    p["Filter Decay"]=envTime(fd);
    p["Filter Sustain"]=fs;
    p["Filter Release"]=envTime(fr);
    p["Amp Attack"]=envTime(a);
    p["Amp Decay"]=envTime(d);
    p["Amp Sustain"]=s;
    p["Amp Release"]=envTime(r);
}
inline Line channel(const char* name,int family,float gain,float tune)
{
    Line p;
    p.variant=name;
    p.stem="other";
    p.family=family;
    p.gain=gain;
    p.program=-1;
    for(int i=0;i<programCount();++i)
        if(programFamily(i)==family && programIndex(i)==0){p.program=i;break;}
    p.parameters={{"Delay Send",0},{"Reverb Mix",0},{"Pitch Offset",finePitch(tune)},
                  {"LFO1 -> Pitch",0},{"FX Mix",0}};
    if(family==virus)
        p.parameters.insert({{"Osc 3 Enabled",0},{"Filter 2 Enabled",0},{"Filter Balance",0},
                             {"Keyfollow",0},{"Mono Enabled",0},{"LFO1 Enabled",0},{"LFO2 Enabled",0},
                             {"LFO3 Enabled",0},{"LFO1 Amount",50},{"LFO2 Amount",50},{"LFO3 Amount",50},
                             {"Sub Osc Level",0},{"Noise Level",0},{"Vocal Enabled",0},{"Unison",0},
                             {"Match Blend",0},{"Master Level",42},{"FX Intensity",0},
                             {"Ring Mod Enabled",100},{"Sync Enabled",100},{"FM Enabled",100}});
    return p;
}
inline Insert distortion(float drive,float mix,float tone,float spread=43,float type=2.f)
{
    return {"AI Distortion",{{"Drive",drive},{"FX Mix",mix},{"Tone",tone},
                             {"FX Spread",spread},{"Saturation Type",type*(100.f/3.f)}}};
}

inline void append(Line& p,int start,int gate,int key,float velocity,float level,float confidence)
{
    if(key<0 || key>127 || start+gate<=0)return;
    Played n;
    n.start=std::max(0,start);
    n.end=std::max(n.start+2,start+gate);
    n.key=key;
    n.velocity=cap(std::round(velocity),1,127);
    n.strength=cap(n.velocity/118.f);
    n.level=level;
    n.confidence=cap(confidence);
    p.notes.push_back(n);
}

inline void add(std::vector<Line>& voices,Line& part,int length)
{
    if(part.program<0)return;
    std::erase_if(part.notes,[&](auto& n){return n.start>=length;});
    if(part.notes.empty())return;
    std::stable_sort(part.notes.begin(),part.notes.end(),[](auto& a,auto& b){return a.start<b.start;});
    float sum=0;
    for(auto& n:part.notes)
    {
        n.end=std::min(n.end,length);
        sum+=n.confidence;
    }
    part.confidence=sum/float(part.notes.size());
    part.choices.push_back({part.program,part.confidence,part.confidence});
    part.fingerprint=measured(part.program,part.notes[part.notes.size()/2].key);
    part.fingerprint.program=part.program;
    part.fingerprint.name=part.variant;
    part.fingerprint.examples=int(part.notes.size());
    voices.push_back(std::move(part));
}


// The Virus matrix maps 75 to velocity and 95 to filter envelope depth.
// Split wide sweeps over two rows to stay within the bipolar depth range.
inline void velocityToFilter(Line& part,float amount)
{
    auto& p=part.parameters;
    const float depth=p["Filter Env Amount"]*amount;
    p["Filter Env Amount"]-=depth;
    const int rows=depth>40?2:1;
    for(int row=1;row<=rows;++row)
    {
        const auto id="Matrix "+std::to_string(row);
        p[id+" Source"]=75;
        p[id+" Target 1 Destination"]=95;
        p[id+" Target 1 Amount"]=50.f+1.25f*depth/rows;
    }
}
inline Line resonant(int key,float tune,float level,float sweepTime,bool effects)
{
    auto p=channel("Resonant riff",virus,4.35f*level,tune);
    const float root=pitchHz(key+tune);
    p.parameters.insert({{"Osc Type",100.f/9},{"Osc 2 Type",0},{"Osc 2 Mix",22.7f},
        {"Osc 2 Semitone",50},{"Osc 2 Detune",54.4f},{"Osc Brightness",97},{"Ring Mod",0},
        {"FM Amount",24.7f},{"Sync",7.45f},{"Voice Stack",12.5f},{"Detune",0},
        {"Portamento",0},{"Glide Mode",0},{"Filter Slope",0},
        {"Saturation Type",100.f/3},{"Envelope Curve",55.8f}});
    p.parameters["Mono Enabled"]=100;
    envelopes(p,root*2.56f,5.35f,root*9.52f,11,sweepTime,0,.93f*sweepTime,38,.77f*sweepTime,59,.43f*sweepTime);
    velocityToFilter(p,.32f);
    if(effects)p.presetInserts.push_back(distortion(6,54,84));
    return p;
}
inline Line overtone(float tune,float gain,bool slow)
{
    auto p=channel(slow?"Slow sweep":"Water drop",virus,gain,tune);
    p.parameters.insert({{"Osc Type",100.f/9},{"Osc 2 Mix",0},{"Osc Brightness",100},
        {"Detune",0},{"Voice Stack",12.5f},{"Stack Phase",0},{"FM Amount",0},{"Sync",0},
        {"Ring Mod",0},{"Vibrato Depth",0},{"Portamento",0},{"Glide Mode",0},{"LFO2 -> Filter",0},
        {"Filter Type",100.f/3},{"Filter Slope",100},{"Log Envelope",0},
        {"Envelope Curve",slow?53.f:54.8f}});
    if(slow)envelopes(p,2080,9.5f,1900,9,147,0,79,7,204,53,32);
    else envelopes(p,470,9.9f,5500,9,77,0,44,6,101,18,29);
    velocityToFilter(p,slow?.90f:.92f);
    return p;
}

inline Line soft(int key,float tune,float gain)
{
    auto p=channel("Octave pulse",pluck,gain,tune);
    p.parameters.insert({{"Osc Type",0},{"Detune",1.1f},{"Voice Stack",25},{"Portamento",0},
        {"Glide Mode",0},{"Match Blend",0},{"Osc 2 Type",0},
        {"Osc 2 Semitone",75},{"Osc 2 Mix",37},{"Osc 2 Detune",51.25f},{"FM Amount",0},
        {"Sync",0},{"Envelope Curve",55}});
    const float root=pitchHz(key+tune);
    envelopes(p,8.1f*root,1.1f,root*4,20,266,51,84,65,322,85,167);
    return p;
}

struct Octave
{
    int ms=0;
    float ratio=0, first=0, second=0, energy=0;
};
inline void pulseNotes(const Frames& data,const std::vector<int>& kicks,int left,int right,
                       int begin,int end,int beat,int key,float root,Line& pulse)
{
    // The syncopated filter and the softer pulse can share a fundamental.
    // Find *alternating* energy at its two octaves around actual drum
    // attacks. Never impose a global clock on either part.
    std::vector<Octave> candidates;
    for(auto it=std::lower_bound(kicks.begin(),kicks.end(),left-beat/3);
        it!=kicks.end() && *it<=right;++it)
    {
        Octave hit;
        hit.ms=*it;
        int samples=0;
        for(int ms=hit.ms+beat/13;ms<hit.ms+beat*3/5;ms+=2*hopMs)
        {
            const auto& f=data[ms/hopMs];
            hit.first+=f.at(root);
            hit.second+=f.at(root*2);
            hit.energy+=std::sqrt(f.power);
            ++samples;
        }
        hit.first/=samples;
        hit.second/=samples;
        hit.energy/=samples;
        hit.ratio=std::log((hit.first+1.e-5f)/(hit.second+1.e-5f));
        if(hit.first+hit.second>.21f*hit.energy)candidates.push_back(hit);
    }
    for(auto& h:candidates)
    {
        if(h.ms<begin*hopMs || h.ms>=end*hopMs)continue;
        std::vector<float> even,odd;
        for(const auto& q:candidates)
        {
            const int distance=std::abs(q.ms-h.ms);
            const int count=(distance+beat/2)/beat;
            if(count>9 || std::abs(count*beat-distance)>beat/8)continue;
            (count%2?odd:even).push_back(q.ratio);
        }
        if(odd.size()<3 || even.size()<3)continue;
        const float a=median(even), b=median(odd);
        if(std::abs(a-b)<.49f || std::min(a,b)>-.38f || std::max(a,b)<-.82f)continue;
        const bool high=a<b;
        if((high?h.second:h.first)<.095f*h.energy)continue;
        int gate=beat*2/3;
        const float level=high?h.second:h.first;
        for(int elapsed=beat/3;elapsed<beat*4/5;elapsed+=10)
        {
            const auto& x=data[(h.ms+elapsed)/hopMs];
            if(x.at(high?2*root:root)>.50f*level)gate=elapsed;
        }
        const auto velocity=(high?87.f:67.f)*std::pow(cap((h.first+h.second)/(h.energy+.00001f),.3f,1.35f),.20f);
        append(pulse,h.ms,gate,key+(high?12:0),velocity,level,cap(.48f+.32f*std::abs(a-b)));
    }
}


// The same sawtooth excites the resonance once per oscillator period.
// Look for a moving narrow peak in the original mix: a separator can
// put the very short, bright front of the sweep into the cymbals.
struct SweepHit
{
    float score=0, ratio=0, offset=0, tail=0;
    int shape=-1;
    bool valid() const
    {
        if(shape==1)return score>=.31f && tail>=.31f;
        if(shape==0)return score>=(ratio<.87f?.405f:.302f);
        return shape==2 && score>=(ratio>.87f?.40f:.302f);
    }
};

struct SweepProbe
{
    // 3.7 ms window, 0.25 ms step, 62.5 Hz bins. Only evaluate at
    // likely note onsets. Work space does not grow with song length.
    static constexpr int n=59, size=256, step=4, columns=size/2;
    static constexpr int origin=80, rows=664;
    using Row=std::array<float,columns>;
    juce::dsp::FFT fft{8};
    std::array<float,n> window{};
    std::vector<Row> binsAt{size_t(rows)}, peaks{size_t(rows)};
    SweepProbe()
    {
        for(int i=0;i<n;++i)
            window[i]=float(2.-2.*std::cos(2.*std::numbers::pi*i/(n-1)))/n;
    }
    SweepHit detect(const std::vector<float>& mix,int ms,float hz,float level)
    {
        const float period=1000.f/hz;
        const int end=origin+int((11+period*8)*4)+20;
        if(end>=rows || level<.0001f)return {};
        const float scale=cap(.168f/level,.25f,12.f);
        std::array<float,size*2> buf{};
        for(int j=0;j<end;++j)
        {
            const int start=ms*(rate/1000)+(j-origin)*step-n/2;
            buf.fill(0);
            for(int k=std::max(0,-start);k<n && start+k<int(mix.size());++k)
                buf[k]=mix[start+k]*window[k]*scale;
            fft.performFrequencyOnlyForwardTransform(buf.data(),true);
            std::copy_n(buf.begin(),columns,binsAt[j].begin());
        }
        // Reject stationary harmonics, steady hiss and broadband hits.
        // Normalize the local peaks against their neighbours in both axes.
        Row sum{};
        for(int j=0;j<end;++j)
        {
            const auto& row=binsAt[j];
            for(int k=0;k<columns;++k)
                sum[k]+=row[k]-(j>=36?binsAt[j-36][k]:0.f);
            if(j<35)continue;
            const auto& centre=binsAt[j-17];
            auto& out=peaks[j-17];
            float wide=std::accumulate(centre.begin(),centre.begin()+14,0.f);
            for(int k=7;k<columns-7;++k)
            {
                const float avg=std::max(0.f,sum[k]/36.f);
                const float v=centre[k], contrast=v-.78f*avg-.27f*wide/14.f;
                out[k]=contrast>0?std::sqrt(contrast*std::pow(v,.22f)/(std::pow(avg,.56f)+.013f)):0.f;
                wide+=centre[k+7]-centre[k-7];
            }
        }

        // Cutoff contours in Hz at successive excitations. Compare a
        // short decay, slower closing filter and a wide, fast envelope.
        static constexpr float profile[][9]={
            {4670,3930,3180,2480,1870,1350},
            {3760,3620,3490,3360,3230,3110,2990,2880,2780},
            {7350,5850,4440,3260,2330,1650}
        };
        SweepHit best;
        for(int shape=0;shape<3;++shape)
        {
            const int count=shape==1?9:6;
            for(int extent=0;extent<14;++extent)
            {
                const float ratio=.78f+.04f*extent;
                std::array<std::array<float,9>,45> powers{};
                for(int i=0;i<count;++i)
                {
                    const float f=profile[shape][i]*ratio;
                    const float width=125.f+.034f*f;
                    const int lo=std::max(7,int((f-2.7f*width)/62.5f));
                    const int hi=std::min(columns-8,int((f+2.7f*width)/62.5f));
                    const int ix=origin-48+int(std::round(4*i*period));
                    for(int k=lo;k<=hi;++k)
                    {
                        const float weight=std::exp(-.25f*square((62.5f*k-f)/width));
                        for(int j=0;j<45;++j)
                            powers[j][i]=std::max(powers[j][i],peaks[ix+2*j][k]*weight);
                    }
                }
                for(int j=0;j<45;++j)
                {
                    auto& power=powers[j];
                    const float front=power[0]+power[1]+power[2];
                    const float late=std::accumulate(power.begin()+count-4,power.begin()+count,0.f)*.25f;
                    const float average=std::accumulate(power.begin(),power.begin()+count,0.f)/count;
                    std::sort(power.begin(),power.begin()+count);
                    const float low=shape==1?.2f*power[2]+.8f*power[3]:.25f*power[1]+.75f*power[2];
                    float score=.55f*low+.45f*average;
                    if(shape!=1)score*=.72f+.28f*cap(front/.87f);
                    if(score>best.score)best={score,ratio,.5f*j-12.f,late,shape};
                }
            }
        }
        return best;
    }
};

inline std::vector<Line> lowParts(const Signal& pcm,const Signal& original,const std::vector<int>& kicks,
                                  int beat,bool effects,const Report& progress)
{
    const int len=int(pcm.mid.size())/hopSize;
    Windows windows;
    Frames data;
    std::vector<Line> parts;
    std::map<int,std::vector<Stroke>> groups;
    for(int base=0;base<len;base+=4800)
    {
        if(progress)progress(.68*base/len);
        const int end=std::min(len,base+4800);
        data.read(windows,pcm.mid,base-210,end+230);
        for(auto h:pick(data,base,end))groups[h.key].push_back(h);
    }
    SweepProbe probe;
    size_t total=0,done=0;
    for(auto& entry:groups)total+=entry.second.size();
    for(const auto& [key,list]:groups)
    {
        std::vector<float> tuning,levels,times;
        for(auto& h:list)
        {
            if(h.gate<10 || h.score<.598f)continue;
            tuning.push_back(h.tune);
            levels.push_back(h.level);
            times.push_back(h.gate*hopMs*1.44f);
        }
        if(levels.size()<6)continue;
        const float level=median(levels), tune=median(tuning);
        const float root=pitchHz(key+tune);
        std::vector<SweepHit> highs;
        for(auto& h:list)
        {
            if(progress && done%20==0)progress(.68+.32*done/total);
            ++done;
            highs.push_back(probe.detect(original.mid,h.frame*hopMs,pitchHz(key+.7f*tune),level));
        }
        // Require several related sweeps in a short neighbourhood. A
        // single cymbal or a different section cannot authorise a patch.
        auto riff=resonant(key,tune,level,median(times),effects);
        auto pulse=soft(key,tune+.045f,level*1.42f);
        auto fast=overtone(.7f*tune,level*.47f,false);
        auto slow=overtone(.7f*tune,level*.244f,true);
        int left=-1,right=-1;
        auto finish=[&]{
            if(left<0)return;
            data.read(windows,pcm.mid,left/hopMs-220,right/hopMs+240);
            pulseNotes(data,kicks,left,right,0,len,beat,key,root/spacing,pulse);
            left=-1;
        };
        size_t first=0,last=0;
        int confirmed=0;
        for(size_t i=0;i<list.size();++i)
        {
            const auto& h=list[i];
            const int ms=h.frame*hopMs;
            while(list[first].frame<h.frame-440)++first;
            while(last<list.size() && list[last].frame<=h.frame+440)++last;
            int moving=0, fall=0;
            for(size_t j=first;j<last;++j)
            {
                if(highs[j].valid() && highs[j].score>.33f)++moving;
                if(list[j].fall>.39f && list[j].score>.65f)++fall;
            }
            if(moving<3 || 5*moving<int(last-first) || fall<4 || 3*fall<int(last-first))continue;
            const int following=i+1<list.size()?(list[i+1].frame-h.frame)*hopMs:2000;
            const bool shortGate=h.gate<10;
            const int length=shortGate?26:std::clamp(h.gate*hopMs-5,102,178);
            const int gate=std::min(following-12,length);
            if(gate<10)continue;
            if(left>=0 && (ms-right>beat || ms-left>15000))finish();
            if(left<0)left=ms;
            right=ms+std::min(beat/2,following);
            const auto& peak=highs[i];
            const float strength=cap((h.brightness-.08f)*5.f);
            const float velocity=(86.f+24.f*strength+9.f*cap(peak.score*2.5f))*std::pow(cap(h.level/level,.53f,1.4f),.18f);
            append(riff,ms,gate,key,velocity,h.level,h.score);
            if(!peak.valid())
            {
                // An abbreviated repeat may close before a complete
                // trajectory. Keep only a quiet attack if energy supports it.
                if(shortGate && h.brightness>.24f && peak.score>.12f)
                    append(fast,ms+3,29,key,38+13*strength,h.level,peak.score);
                continue;
            }
            ++confirmed;
            const int start=ms+int(std::round(peak.offset))-11;
            if(peak.shape==1)
                append(slow,start,106,key,cap(96+(peak.ratio-.90f)*130,75,121),h.level,peak.score);
            else
            {
                const float depth=peak.ratio*(peak.shape==2?1.42f:.95f);
                append(fast,start,shortGate?48:53,key,cap(96+(depth-.86f)*99,67,120),h.level,peak.score);
            }
        }
        finish();
        if(riff.program<0 || riff.notes.size()<6 || confirmed<4)continue;
        add(parts,riff,len*hopMs);
        if(pulse.notes.size()>=5)add(parts,pulse,len*hopMs);
        if(!fast.notes.empty())add(parts,fast,len*hopMs);
        if(!slow.notes.empty())add(parts,slow,len*hopMs);
    }
    if(progress)progress(1.);
    return parts;
}

// Remove only competing fragments of the same moving harmonic stack.
// Bass, vocal parts, percussion and sustained accompaniment stay intact.
inline bool apply(const Signal& other,const Signal& original,Arrangement& song,bool effects,const Report& progress)
{
    if(song.tempo<40 || song.tempo>320 || other.mid.size()<rate || original.mid.empty())return false;
    std::vector<int> kicks;
    for(const auto& part:song.lines)
        if(part.drums)
            for(auto& n:part.notes)
                if(n.key==0 && n.velocity>=75)kicks.push_back(n.start);
    std::sort(kicks.begin(),kicks.end());
    kicks.erase(std::unique(kicks.begin(),kicks.end()),kicks.end());
    const int beat=int(std::round(60000./song.tempo));
    auto layers=lowParts(other,original,kicks,beat,effects,progress);
    if(layers.empty())return false;
    for(auto& part:song.lines)
    {
        if(part.drums || part.stem=="bass" || part.stem=="vocals" ||
           !(part.stem=="other" || part.stem.starts_with("other / ")))continue;
        const auto it=part.parameters.find("Texture Blend");
        const bool textureLayer=it!=part.parameters.end() && part.motion.count("Lead Expression");
        if(!textureLayer && part.family!=lead && part.family!=virus && part.family!=pluck &&
           part.family!=acid && part.family!=bassSynth)continue;
        const bool noise=textureLayer && it->second>50.f;
        for(const auto& layer:layers)
        {
            if(layer.family!=virus || layer.parameters.at("Mono Enabled")<50)continue;
            const auto& notes=layer.notes;
            std::erase_if(part.notes,[&](const Played& n){
                if(n.end-n.start>(noise?beat:std::min(260,beat)))return false;
                auto next=std::lower_bound(notes.begin(),notes.end(),n.start-245,
                    [](const auto& note,int ms){return note.start<ms;});
                for(;next!=notes.end() && next->start<=n.start+55;++next)
                {
                    if(next->end+100<n.start)continue;
                    if(noise)return true;
                    const float ratio=std::exp2((n.key-next->key)/12.f);
                    const float detune=std::abs(12.f*std::log2(ratio/std::max(1.f,std::round(ratio))));
                    if(detune<1.15f || (textureLayer && n.key>=next->key-1 && n.end-n.start<=115))
                        return true;
                }
                return false;
            });
        }
    }
    std::erase_if(song.lines,[](const Line& p){return p.notes.empty();});
    for(auto& p:layers)
    {
        p.resonantPhrase=true;
        song.lines.push_back(std::move(p));
    }
    return true;
}

} // namespace phrases
