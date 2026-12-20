#pragma once

// Estimate the body of repeated acoustic hits. The movement of each mode
// can follow the individual strike, while its pitch and decay are shared
// across the pad. Compare this layer through the instrument and its real
// rack before adopting it. Only controls travel with the project.
namespace striking
{
namespace ring=mutagen::modes;
using Values=std::vector<float>;
inline float quantile(Values& a,float q)
{
    if(a.empty())return 0.f;
    const auto index=a.begin()+int(q*float(a.size()-1));
    std::nth_element(a.begin(),index,a.end());
    return *index;
}
struct Mode
{
    float hz,amplitude,ms;
    int bin;
};
struct Bank
{
    int slot=0;
    bool low=false,metal=false;
    float gain=0,amount=0;
    std::vector<int> pads;
    std::vector<Mode> modes;
    std::map<std::string,Line::Curve> movement;
    Line::Curve relativeGain;
    void apply(Parameters& values,float strength,float level,float time) const
    {
        for(int pad:pads)
        {
            const std::string label=personal::controls[pad];
            values[label+" Ring"]=(slot+1)*(100.f/ring::banks);
            values[label+" Tune"]=50.f;
            if(metal || mutagen::percussion::supported(pad))
                values[label+" Synth Mix"]=0.f;
        }
        auto set=[&](int i,float v)
        {
            const auto knob=ring::control(slot,i);
            values[knob.name]=knob.normalised(v);
        };
        set(0,amount*strength);
        set(1,gain*level);
        set(2,low?6.f:metal?1.6f:.55f);
        set(3,50.f-25.f*std::log2(time));
        for(int j=0;j<ring::count;++j)
        {
            const int i=ring::knobs+3*j;
            if(j>=int(modes.size())){set(i+1,0.f);continue;}
            const auto& mode=modes[size_t(j)];
            set(i,mode.hz);
            set(i+1,100.f*mode.amplitude);
            set(i+2,mode.ms);
        }
    }
};

struct AnalysisWindow
{
    static constexpr int order=12,n=1<<order,bins=n/2;
    static constexpr float hz=float(rate)/n;
    juce::dsp::FFT fft{order};
    Values buffer=Values(2*n);
    const Signal& signal;
    explicit AnalysisWindow(const Signal& pcm):signal(pcm) {}
    Values measure(int start,int duration,bool side)
    {
        const int from=start*(rate/1000),length=duration*(rate/1000);
        const auto& channel=side?signal.side:signal.mid;
        std::fill_n(buffer.begin(),n,0.f);
        for(int i=std::max(0,-from);i<std::min(length,int(channel.size())-from);++i)
        {
            const float w=float(.5-.5*std::cos(2.*std::numbers::pi*i/(length-1)));
            buffer[i]=w*channel[size_t(from+i)];
        }
        fft.performFrequencyOnlyForwardTransform(buffer.data(),true);
        Values spectrum(bins);
        const auto gain=16.f/(3.f*(length-1)*n);
        for(int b=0;b<bins;++b)spectrum[b]=gain*square(buffer[b]);
        return spectrum;
    }
    Values typical(const std::vector<const Played*>& notes,int offset,int duration,bool side)
    {
        std::vector<Values> rows;
        const int step=(int(notes.size())+23)/24;
        for(int j=0;j<int(notes.size());j+=step)
            rows.push_back(measure(notes[size_t(j)]->start+offset,duration,side));
        Values result(bins),column(rows.size());
        for(int i=0;i<bins;++i)
        {
            for(size_t j=0;j<rows.size();++j)column[j]=rows[j][i];
            result[i]=quantile(column,.42f);
        }
        return result;
    }
    static float local(const Values& s,int i)
    {
        return s[i-2]+s[i-1]+s[i]+s[i+1]+s[i+2];
    }

    void follow(Bank& bank,const std::vector<const Played*>& notes,bool side)
    {
        // Estimate changing mode strength from individual attacks. The
        // preceding sound is often still ringing when a player strikes
        // the cymbal again. Subtract its decaying power, then normalise
        // independently of the existing MIDI velocity and track level.
        if(notes.size()>900 || bank.modes.empty())return;
        const auto width=bank.low?168:bank.metal?95:58;
        std::vector<Values> strikes;
        Values dynamics;
        for(auto* hit:notes)
        {
            auto touch=measure(hit->start,width,side);
            auto prior=measure(hit->start-width,width,side);
            Values amplitudes;
            float total=0;
            for(const auto& m:bank.modes)
            {
                const auto amount=local(touch,m.bin);
                const auto tail=local(prior,m.bin)*std::exp(-9.21f*width/m.ms);
                const float power=std::max(.12f*amount,amount-tail);
                amplitudes.push_back(std::sqrt(power));
                total+=power;
            }
            // A drum voice already multiplies by the incoming velocity.
            // Only learn variation that is still missing after that.
            dynamics.push_back(std::sqrt(total)/std::max(14.f,float(hit->velocity)));
            for(auto& v:amplitudes)v/=std::sqrt(total+1.e-12f);
            strikes.push_back(std::move(amplitudes));
        }
        Values levels=dynamics;
        const auto median=quantile(levels,.50f);
        auto beforeHit=[](Line::Curve& lane,int ms,float value)
        {
            // The VST latches these controls on note-on. Finish any
            // transition before that note, preserving the previous strike.
            const auto start=std::max(0,ms-12);
            if(!lane.empty() && start<=lane.back().first)return;
            if(!lane.empty() && lane.back().first+32<start)
                lane.emplace_back(start-12,lane.back().second);
            lane.emplace_back(start,value);
        };
        if(median>1.e-8f)
            for(size_t i=0;i<notes.size();++i)
                beforeHit(bank.relativeGain,notes[i]->start,
                          std::pow(cap(dynamics[i]/median,.34f,1.97f),.77f));
        if(bank.modes.size()<2)return;
        Values centre(bank.modes.size()),column(notes.size());
        for(size_t j=0;j<centre.size();++j)
        {
            for(size_t i=0;i<notes.size();++i)column[i]=strikes[i][j];
            centre[j]=quantile(column,.5f);
        }
        for(size_t i=0;i<notes.size();++i)
        {
            float peak=.05f;
            for(size_t j=0;j<centre.size();++j)
            {
                const auto ratio=(strikes[i][j]+.03f)/(centre[j]+.03f);
                strikes[i][j]=bank.modes[j].amplitude*std::pow(cap(ratio,.18f,3.f),.84f);
                peak=std::max(peak,strikes[i][j]);
            }
            for(size_t j=0;j<centre.size();++j)
            {
                const auto knob=ring::control(bank.slot,ring::knobs+3*int(j)+1);
                beforeHit(bank.movement[knob.name],notes[i]->start,100.f*strikes[i][j]/peak);
            }
        }
    }
    Bank fit(std::vector<int> pads,const Line& part,bool kick,bool cymbal,int slot)
    {
        Bank bank;
        std::vector<const Played*> hits,clear;
        for(const auto& note:part.notes)
        {
            const int pad=triggerKey(note,part.program,true)-36;
            if(std::find(pads.begin(),pads.end(),pad)!=pads.end())hits.push_back(&note);
        }
        if(hits.size()<4)return bank;
        const bool side=cymbal && !signal.side.empty();
        const int width=kick?180:cymbal?108:76;
        for(size_t j=0;j<hits.size();++j)
        {
            const int until=j+1<hits.size()?hits[j+1]->start:int(signal.mid.size()/(rate/1000));
            if(until-hits[j]->start>=width+2)clear.push_back(hits[j]);
        }
        if(clear.size()<4)clear=hits;
        const auto early=typical(clear,0,width,side);
        const auto late=typical(clear,kick?92:80,kick?230:cymbal?132:84,side);
        const auto prior=typical(clear,-145,128,side);
        // Keep the bass drum out of a snare fit and the neighbouring
        // frame drum out of the wooden clave. Learn only their own bands.
        const bool wood=pads.front()==20;
        const int start=kick?7:cymbal?76:wood?265:pads.front()==2?35:16;
        const int end=kick?81:cymbal?1856:880;
        Values score(bins);
        float power=0;
        for(int i=start-1;i<=end;++i)
        {
            float mass=early[i]+.68f*late[i];
            power+=mass;
            score[i]=std::max(.15f*mass,mass-.82f*prior[i]);
        }
        std::vector<int> peaks;
        for(int i=start;i<end;++i)
            if(score[i]>score[i-1] && score[i]>=score[i+1] && score[i]>1.e-12f)peaks.push_back(i);
        std::sort(peaks.begin(),peaks.end(),[&](int a,int b){return score[a]>score[b];});
        if(peaks.empty() || power<1.e-10f)return bank;
        const int root=peaks.front();
        if(score[root]<(kick?.085f:cymbal?.008f:.042f)*power)return bank;
        if(kick && root*hz>139.f)return bank;
        float maximum=0;
        for(int i:peaks)
        {
            if(bank.modes.size()==ring::count || score[i]<.003f*score[root])break;
            if(std::any_of(bank.modes.begin(),bank.modes.end(),[&](auto& m){
                return std::abs(m.bin-i)<(kick?4:6);}))continue;
            auto log=[&](int b){return std::log(std::max(1.e-18f,score[b]));};
            const float l=log(i-1),c=log(i),r=log(i+1);
            const float frequency=hz*(i+.5f*(l-r)/std::min(-1.e-6f,l-2*c+r));
            const float a=local(early,i),b=local(late,i);
            const float drop=10.f*std::log10((a+1.e-15f)/(b+1.e-15f));
            const float dt=kick?117.f:cymbal?92.f:84.f;
            const float ms=cap(40.f*dt/std::max(2.f,drop),kick?175.f:85.f,kick?1750.f:cymbal?1500.f:730.f);
            const float amplitude=std::sqrt((a+.35f*b)*(1.f+(kick?280.f:175.f)/ms));
            if(amplitude<1.e-8f)continue;
            maximum=std::max(maximum,amplitude);
            bank.modes.push_back({frequency,amplitude,ms,i});
        }
        if(bank.modes.empty())return bank;
        for(auto& mode:bank.modes)mode.amplitude/=maximum;
        bank.low=kick;
        bank.metal=cymbal;
        bank.slot=slot;
        bank.amount=kick?89.f:cymbal?75.f:72.f;
        bank.gain=kick?112.f:cymbal?35.f:84.f;
        bank.pads=std::move(pads);
        follow(bank,hits,side);
        return bank;
    }
};

inline std::vector<Bank> analyse(const Signal& pcm,const Line& part,const Parameters& controls)
{
    std::vector<Bank> result;
    if(!part.drums || part.family!=pads || !controls.count("Ring A Mix") || part.notes.size()<6 ||
       part.program!=275 || !part.voicing.empty())return result;
    AnalysisWindow analyser(pcm);
    auto add=[&](std::vector<int> ids,bool kick,bool cymbal,int slot)
    {
        auto bank=analyser.fit(std::move(ids),part,kick,cymbal,slot);
        if(!bank.modes.empty())result.push_back(std::move(bank));
    };
    add({0,1},true,false,0);
    add({8},false,true,1);
    add({2,3},false,false,2);
    // On the concert kit, the right side of the keyboard holds the
    // frame drums, congas and claves. Reuse unassigned banks.
    for(int key:{20,16,19,17,18})
    {
        int slot=0;
        while(slot<ring::banks && std::any_of(result.begin(),result.end(),
              [slot](auto& b){return b.slot==slot;}))++slot;
        if(slot>=ring::banks)break;
        add({key},false,false,slot);
    }
    return result;
}
} // namespace striking
