#pragma once

// Find a short polyphonic attack even when the individual pitches are
// scattered across the texture voices. Work on the separated accompaniment.
namespace stabs
{
constexpr int low=61,count=26,n=2048;
using Keys=std::array<int,3>;
struct Tone
{
    std::array<float,4> power{};
    float detune=0,weight=0;
};
using Frame=std::array<Tone,count>;
struct Probe
{
    juce::dsp::FFT fft{11};
    std::array<float,1280> window{};
    std::array<float,2*n> data{};
    struct Bin {int left,right;float centre;};
    std::array<std::array<Bin,4>,count> bands{};
    Probe()
    {
        for(size_t i=0;i<window.size();++i)
            window[i]=float((2.-2.*std::cos(2.*std::numbers::pi*i/window.size()))/window.size());
        for(int i=0;i<count;++i)
            for(int j=0;j<4;++j)
            {
                const auto f=phrases::pitchHz(float(low+i))*(j+1)*n/rate;
                const auto radius=std::max(1.5f,.018f*f);
                bands[i][j]={int(std::round(f-radius)),int(std::round(f+radius)),f};
            }
    }
    Frame measure(const std::vector<float>& x,int centre)
    {
        data.fill(0);
        const int start=centre-int(window.size()/2);
        for(int j=std::max(0,-start);j<std::min(int(window.size()),int(x.size())-start);++j)
            data[j]=x[j+start]*window[j];
        fft.performFrequencyOnlyForwardTransform(data.data(),true);
        Frame frame{};
        for(int i=0;i<count;++i)
            for(int j=0;j<4;++j)
            {
                auto [left,right,f]=bands[i][j];
                auto& tone=frame[i];
                for(int b=left;b<=right;++b)
                {
                    const auto power=square(data[b]);
                    tone.power[j]+=power;
                    // A broad unison peak can have two equally good
                    // maxima. Its centre of energy is the tuning cue.
                    tone.detune+=17.31234f*power*(b-f)/f;
                    tone.weight+=power;
                }
            }
        return frame;
    }
};

using Weights=std::array<float,3>;

// The fundamental and its partials need not have the same balance.
// Compare the first 180 ms so a later glide cannot brighten a short chord.
struct Body
{
    Weights full{},root{};
    void add(const Frame& frame,const Keys& keys)
    {
        for(size_t i=0;i<keys.size();++i)
        {
            full[i]+=frame[keys[i]].weight;
            root[i]+=frame[keys[i]].power[0];
        }
    }
    float relativeDb(size_t i)const
    {
        auto ratio=[i](const auto& x){
            return 10.f*std::log10((x[i]+1.e-12f)/(x[0]+1.e-12f));
        };
        return .65f*ratio(full)+.35f*ratio(root);
    }
};

struct Hit
{
    int start,end;
    float level,tune;
    Weights balance;
    Keys keys;
    float confidence,sustain;
    Body body;
};
struct Evidence
{
    std::array<float,count> score{},balance{};
    float strength=0;
    Keys shape{};
};
inline Evidence scan(const std::vector<Frame>& frames,int t)
{
    Evidence row;
    for(int i=0;i<count;++i)
    {
        std::array<float,4> a{};
        for(int j=0;j<4;++j)
        {
            float sum=0;
            for(int k=t-3;k<=t+4;++k)
                sum+=frames[k][i].power[j]-1.4f*frames[k-9][i].power[j];
            a[j]=std::sqrt(std::max(0.f,sum*.125f));
        }
        row.score[i]=std::cbrt(a[0]*a[1]*std::sqrt(.5f*(square(a[2])+square(a[3]))));
        row.balance[i]=*std::min_element(a.begin(),a.end());
    }
    // A compact voicing needs three independent fundamentals, each
    // rising with its own partials. Do not count octave duplicates.
    for(int hi=4;hi<count;++hi)
    {
        Keys k{-1,-1,-1};
        for(int i=std::max(0,hi-10);i<=hi;++i)
        {
            int candidate=i;
            for(int& slot:k)
            {
                if(slot<0 || row.score[candidate]>row.score[slot])std::swap(slot,candidate);
                if(candidate<0)break;
            }
        }
        float peak=row.score[k[0]],value=row.score[k[2]];
        if(value<=row.strength)continue;
        std::sort(k.begin(),k.end());
        if(k[1]-k[0]<2 || k[2]-k[1]<2)continue;
        float floor=0;
        for(int i:k)
        {
            if(row.balance[i]<.137f*peak){floor=0;break;}
            floor+=row.balance[i];
        }
        if(floor>1.035f*peak){row.shape=k;row.strength=value;}
    }
    return row;
}

inline std::vector<Hit> strikes(const std::vector<Frame>& frames,const std::vector<Evidence>& rows,
                                float peak,const Keys& keys)
{
    const int size=int(frames.size());
    std::vector<float> evidence(size),power(size);
    for(int t=0;t<size;++t)
    {
        float strength=peak;
        for(int i:keys)
        {
            strength=std::min(strength,rows[t].score[i]);
            power[t]+=frames[t][i].weight;
        }
        evidence[t]=strength;
    }
    std::vector<Hit> hits;
    for(int t=12;t+10<size;++t)
    {
        if(evidence[t]<.46f*peak || (!hits.empty() && hits.back().end+100>t*20))continue;
        if(std::max_element(evidence.begin()+t-9,evidence.begin()+t+10)!=evidence.begin()+t)continue;
        const float high=*std::max_element(power.begin()+t-3,power.begin()+t+7);
        const float quiet=*std::min_element(power.begin()+t-11,power.begin()+t-5);
        if(high<1.e-9f || quiet>.23f*high)continue;
        int first=t,last=t;
        while(first>t-10 && power[first-1]>.067f*high)--first;
        while(last<std::min(size,t+24) && power[last]>.13f*high)++last;
        if(last-first<6 || last>=t+24 || first<=t-10)continue;
        std::vector<float> tuning;
        std::array<float,3> balance{},fundamental{};
        float total=0;
        for(size_t k=0;k<keys.size();++k)
        {
            const int i=keys[k];
            float energy=0,offset=0;
            for(int j=first;j<last;++j)
            {
                fundamental[k]+=frames[j][i].power[0];
                energy+=frames[j][i].weight;
                offset+=frames[j][i].detune;
            }
            balance[k]=energy;
            total+=energy;
            tuning.push_back(offset/(energy+1.e-12f));
        }
        // An upper partial of a distorted voice can look like a separate
        // key. Require three audible fundamentals within 10 dB of one
        // another, with a tuning a single polyphonic patch can reproduce.
        const auto [weak,strong]=std::minmax_element(fundamental.begin(),fundamental.end());
        const auto [flat,sharp]=std::minmax_element(tuning.begin(),tuning.end());
        if(*weak < .10f * (*strong) || *sharp - *flat > .18f)continue;
        const float tune=phrases::median(tuning);
        for(auto& v:balance)v=cap(std::sqrt(3.f*v/total),.68f,1.28f);
        Body body;
        for(int j=first+1;j<last && j<=first+9;++j)body.add(frames[j],keys);
        float tail=0;
        const int countTail=std::max(2,(last-first)/3);
        for(int j=last-countTail;j<last;++j)tail+=power[j];
        const float sustain=std::sqrt(tail/(countTail*high));
        float partial=peak;
        for(int i:keys)partial=std::min(partial,rows[t].balance[i]);
        hits.push_back({first*20,last*20-15,std::sqrt(high),tune,balance,keys,
                        .7f*evidence[t]+.3f*partial,sustain,body});
    }
    return hits;
}

inline std::vector<Hit> detect(const std::vector<float>& audio,Keys& keys)
{
    const int size=int(audio.size()/hop);
    if(size<60)return {};
    Probe probe;
    std::vector<Frame> frames;
    frames.reserve(size);
    for(int t=0;t<size;++t)frames.push_back(probe.measure(audio,t*hop));
    std::vector<Evidence> rows(static_cast<size_t>(size));
    float peak=0;
    for(int t=12;t+5<size;++t)
    {
        rows[t]=scan(frames,t);
        peak=std::max(peak,rows[t].strength);
    }
    if(peak<.0001f)return {};
    // Discover the recurring shape first. During a busy repeat a louder
    // unrelated note can displace one member from the top three.
    std::map<Keys,std::vector<int>> votes;
    for(int t=12;t+10<size;++t)
    {
        const auto& row=rows[t];
        if(row.strength<peak*.48f)continue;
        bool best=true;
        for(int s=t-10;s<=t+10;++s)
            if(rows[s].strength>row.strength){best=false;break;}
        if(!best)continue;
        auto& times=votes[row.shape];
        if(times.empty() || times.back()+10<t)times.push_back(t);
    }
    size_t most=0;
    for(const auto& [chord,times]:votes)most=std::max(most,times.size());
    // A loud passage in another key must not transpose quieter sections.
    // Compare the recurring voicings locally at each attack. The weakest
    // partial helps break ties when two shapes share notes.
    std::vector<Hit> candidates,hits;
    for(const auto& [chord,times]:votes)
    {
        if(times.size()<3 || 3*times.size()<most || times.back()-times.front()<40)continue;
        const auto group=strikes(frames,rows,peak,chord);
        if(group.size()>=3)candidates.insert(candidates.end(),group.begin(),group.end());
    }
    std::stable_sort(candidates.begin(),candidates.end(),
                     [](const Hit& a,const Hit& b){return a.start<b.start;});
    for(const auto& h:candidates)
    {
        if(hits.empty() || h.start>=hits.back().end)hits.push_back(h);
        else if(h.confidence>hits.back().confidence)hits.back()=h;
    }
    // Use the most frequent surviving chord to calibrate the common patch.
    std::map<Keys,int> occurrences;
    int top=0;
    for(const auto& h:hits)
    {
        const int countForShape=++occurrences[h.keys];
        if(countForShape>top){top=countForShape;keys=h.keys;}
    }
    return hits;
}

inline bool apply(const Signal& other,Arrangement& song)
{
    // Only replace the synthetic texture fallback. Do not overwrite
    // identified instruments, the separate riff or the singer.
    auto texture=[](const Line& line){
        return line.stem=="other" && line.parameters.count("Texture Blend") &&
               line.motion.count("Lead Expression") && !line.resonantPhrase;
    };
    if(std::none_of(song.lines.begin(),song.lines.end(),texture))return false;
    Keys keys{};
    const auto hits=detect(other.mid,keys);
    if(hits.size()<3)return false;
    std::vector<float> levels,tunings,gates,tails;
    for(const auto& h:hits)
    {
        levels.push_back(h.level);
        tunings.push_back(h.tune);
        tails.push_back(h.sustain);
        gates.push_back(float(h.end-h.start));
    }
    const float level=phrases::median(levels);
    const float gate=phrases::median(gates);
    const float tune=cap(phrases::median(tunings),-.39f,.39f);
    auto part=phrases::channel("Chord stab",virus,1.f,tune);
    if(part.program<0)return false;
    part.parameters.insert({{"Osc Type",100.f/9},{"Osc 2 Type",100.f/9},{"Osc 2 Mix",21.f},
        {"Osc 2 Semitone",25},{"Osc 2 Detune",52},{"Osc Brightness",100},{"Ring Mod",45},
        {"FM Amount",2.5f},{"Sync",0},{"Voice Stack",50},{"Detune",10},{"Stack Phase",40},
        {"Vibrato Depth",0},{"Portamento",0},{"Glide Mode",0},{"Envelope Curve",50},
        {"Filter Type",0},{"Saturation Type",100}});
    part.parameters["FX Intensity"]=84;
    const float root=phrases::pitchHz(float(low+keys[1])+tune);
    const float tail=cap(phrases::median(tails));
    phrases::envelopes(part,2.65f*root,1.35f,2.5f*root,6,.3f*gate,32+40*tail,65,
                       10,.39f*gate,64+32*tail,.16f*gate);

    // Equal MIDI velocities do not mean equal acoustic levels. Measure
    // each recurring voicing through the synth at the chosen cutoff.
    // Reuse the response across hits and retain their own dynamics.
    std::map<Keys,Body> responses;
    for(const auto& h:hits)responses.try_emplace(h.keys);
    auto probe=part;
    int offset=0;
    for(const auto& [shape,body]:responses)
    {
        for(int k:shape)phrases::append(probe,offset,int(gate),low+k,90,level,.9f);
        offset+=640;
    }
    std::vector<float> samples;
    audition(probe,probe.program,{{0,offset/20}},probe.parameters,false,1,{},nullptr,&samples);
    if(samples.empty())return false;
    Probe spectrum;
    float rendered=0;
    offset=0;
    for(auto& [shape,body]:responses)
    {
        for(int i=1;i<gate/20;i++)
        {
            const auto frame=spectrum.measure(samples,(offset+i)*hop);
            if(i<=9)body.add(frame,shape);
            if(shape!=keys || i<2)continue;
            float power=0;
            for(int k:shape)power+=frame[k].weight;
            rendered=std::max(rendered,std::sqrt(power));
        }
        offset+=32;
    }
    if(rendered<.0001f)return false;
    part.gain=cap(.68f*level/rendered,.025f,6.f);
    part.resonantPhrase=true;
    for(const auto& h:hits)
    {
        const auto& response=responses.at(h.keys);
        for(size_t k=0;k<keys.size();++k)
        {
            const float planned=decibels(h.balance[k]/h.balance[0]);
            const float error=h.body.relativeDb(k)-response.relativeDb(k)-planned;
            const float trim=cap(.95f*error,-5.f,1.2f);
            const auto velocity=90.f*h.balance[k]*std::sqrt(h.level/level)*std::pow(10.f,trim/20.f);
            phrases::append(part,h.start,h.end-h.start,low+h.keys[k],cap(velocity,36,117),h.level,.9f);
        }
    }
    for(auto& line:song.lines)
    {
        if(!texture(line))continue;
        // Suppress the old approximation for the duration of the strike.
        // Retain the leading edge and tail of any overlapping long notes.
        auto& expression=line.motion.at("Lead Expression");
        auto note=hits.begin();
        for(auto& [time,value]:expression)
        {
            while(note!=hits.end() && time>note->end+35)++note;
            if(note==hits.end())break;
            const int margin=std::min(time-note->start,note->end-time);
            if(margin>=-35)value*=1.f-.88f*cap((margin+35.f)/45.f);
        }
    }
    phrases::add(song.lines,part,int(other.mid.size()/(rate/1000)));
    return true;
}
} // namespace stabs
