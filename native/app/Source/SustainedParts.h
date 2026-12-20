#pragma once

#include "InstrumentMatch.h"
#include <juce_dsp/juce_dsp.h>
#include <algorithm>
#include <cmath>
#include <numbers>
#include <numeric>

// A sustained register can have several strong octaves, independently
// moving chord tones and a much shorter bright attack. Separate them
// before trying patches. All observations come from decoded audio.
namespace aims::rebuild::performance::sustained
{
using Peaks=std::array<float,108>;
using Frames=std::vector<Peaks>;

inline float percentile(std::vector<float> values,float q)
{
    if(values.empty())return 0;
    auto at=values.begin()+int(float(values.size()-1)*q);
    std::nth_element(values.begin(),at,values.end());
    return *at;
}

inline Frames smooth(const Frames& source,int radius)
{
    const int n=int(source.size());
    Frames result(source.size());
    std::array<double,108> sum{};
    for(int i=-radius;i<n;++i)
    {
        const int next=i+radius,previous=i-radius-1;
        const float scale=1.f/float(std::min(n,next+1)-std::max(0,previous+1));
        for(int k=24;k<96;++k)
        {
            if(next<n)sum[k]+=source[next][k];
            if(previous>=0)sum[k]-=source[previous][k];
            if(i>=0)result[i][k]=std::max(0.f,float(sum[k])*scale);
        }
    }
    return result;
}

struct Spectrum
{
    Frames peaks;
    std::vector<float> maximum,level;
    float reference=0;

    // Resolve low fundamentals more finely than the attack detector. Use
    // interpolated peaks so a single low sinusoid cannot fill several keys.
    bool analyse(const Signal& in,const Report& report)
    {
        constexpr int order=13,size=1<<order,width=size/2,bins=size/4;
        juce::dsp::FFT fft(order);
        std::array<float,width> window;
        for(int j=0;j<width;++j)
            window[j]=float(.5-.5*std::cos(2.*std::numbers::pi*j/(width-1)));
        std::vector<float> data(2*size);
        const auto& pcm=in.mid;
        const int n=int(in.fullBand.size());
        peaks.resize(n);
        maximum.resize(n);
        level.resize(n);
        for(int t=0;t<n;++t)
        {
            if(report && t%256==0)report(.68*t/n);
            int start=t*hop-width/2;
            std::fill_n(data.begin(),size,0.f);
            for(int j=std::max(0,-start);j<std::min(width,int(pcm.size())-start);++j)
                data[j]=window[j]*pcm[start+j];
            fft.performFrequencyOnlyForwardTransform(data.data(),true);
            const float floor=.016f * *std::max_element(data.begin()+1,data.begin()+bins);
            auto& row=peaks[t];
            for(int j=14;j<bins;++j)
            {
                const float y=data[j],l=data[j-1],r=data[j+1];
                if(y<=floor || y<=l || y<=r)continue;
                const double hz=(j+.5*(r-l)/(2.*y-r-l+1.e-15))*rate/size;
                const int key=int(std::lround(69.+12.*std::log2(hz/440.)));
                if(key<24 || key>=96)continue;
                row[key]=std::max(row[key],4.f*y/width);
                maximum[t]=std::max(maximum[t],row[key]);
            }
        }
        reference=percentile(maximum,.94f);
        if(reference<1.e-6f)return false;
        // Follow slow changes of orchestration without following compression
        // within a beat or raising the noise floor in a rest.
        constexpr int span=200;
        std::vector<float> scales;
        for(int t=0;t<n;t+=span)
        {
            auto lo=maximum.begin()+std::max(0,t-span);
            auto hi=maximum.begin()+std::min(n,t+span);
            scales.push_back(std::max(.18f*reference,percentile({lo,hi},.92f)));
        }
        scales.push_back(scales.back());
        for(int t=0;t<n;++t)
            level[t]=std::lerp(scales[t/span],scales[t/span+1],float(t%span)/span);
        return true;
    }
};

enum Part { foundation,doubling,voices,section,articulation,count };
struct Layers
{
    std::array<Line,count> parts;
    std::array<float,12> strike{};
    float decay=0,attack=0;
    int duration=0;
    void note(Part index,int begin,int end,int key,float level,float velocity,float attackMs)
    {
        if(end<=begin || begin>=duration)return;
        auto& e=parts[index].notes.emplace_back();
        e.start=std::max(0,begin);
        e.end=std::min(duration,end);
        e.key=key;
        e.level=e.strength=level;
        e.attack=attackMs;
        e.velocity=std::clamp(velocity,23.f,122.f);
        e.confidence=e.clarity=.81f;
        e.sustain=index==articulation?.34f:.94f;
    }
    void held(Part index,int lo,int hi,int key,const Frames& s,const Spectrum& spectrum)
    {
        std::vector<float> values;
        for(int i=lo;i<hi;++i)values.push_back(s[i][key]);
        const float power=percentile(values,.7f);
        const float relative=power/spectrum.reference;
        const auto attack=std::find_if(values.begin(),values.end(),[&](float v){return v>=power*.75f;});
        const auto rise=float(attack-values.begin())*20.f;
        const int lead=index==section?28:index==voices?16:0;
        note(index,std::max(0,lo*20-lead),hi*20,key,power,99.f*std::pow(relative/.45f,.57f),
             std::clamp(rise+lead,12.f,185.f));
        auto& curve=parts[index].referencePower;
        if(curve.empty())curve.resize(s.size());
        for(int t=lo;t<hi;++t)curve[t]+=s[t][key]*s[t][key];
    }
};

// Find one continuous path through co-moving low octaves. A new bass
// position has to explain several frames. The thirteenth state is a rest.
inline bool bass(const Spectrum& source,const Frames& s,Layers& result,std::vector<int>& pedal)
{
    const int n=int(s.size());
    std::vector<std::array<unsigned char,13>> trace(n);
    std::array<float,13> prev{},score{};
    for(int t=0;t<n;++t)
    {
        const int best=int(std::max_element(prev.begin(),prev.end())-prev.begin());
        for(int i=0;i<=12;++i)
        {
            float support=.37f;
            if(i<12)
            {
                const int key=24+i;
                float total=0,root=0;
                const int l=std::max(0,t-6),r=std::min(n,t+7);
                for(int j=l;j<r;++j)
                {
                    const auto& p=source.peaks[j];
                    const float w=1.f/(source.maximum[j]+.065f*source.level[j]);
                    root+=w*p[key];
                    total+=w*(p[key]+1.14f*p[key+12]+.28f*p[key+19]+.32f*p[key+24]);
                }
                support=total/(r-l)+(root>.13f*(r-l)?.16f:0.f);
            }
            const int parent=prev[i]+5.5f>=prev[best]?i:best;
            trace[t][i]=static_cast<unsigned char>(parent);
            score[i]=prev[parent]+support-prev[best];
        }
        prev=score;
    }
    int state=int(std::max_element(prev.begin(),prev.end())-prev.begin());
    std::vector<int> path(n);
    for(int t=n-1;t>=0;--t)
    {
        path[t]=state;
        state=trace[t][state];
    }
    int sustained=0,active=0;
    for(int i=0;i<n;)
    {
        int j=i+1;
        while(j<n && path[i]==path[j])++j;
        if(path[i]!=12 && j-i>=8)
        {
            const int k=path[i]+24;
            float root=0,octave=0,upper=0;
            for(int t=i;t<j;++t)
            {
                root+=s[t][k]/source.level[t];
                octave+=s[t][k+12]/source.level[t];
                upper+=s[t][k+24]/source.level[t];
            }
            const int p=root>.08f*(j-i) && root>.21f*octave?k:k+12;
            std::fill(pedal.begin()+i,pedal.begin()+j,p);
            result.held(foundation,i,j,p,s,source);
            if(p==k && octave>.104f*(j-i))result.held(doubling,i,j,k+12,s,source);
            else if(upper>.113f*(j-i))result.held(doubling,i,j,k+24,s,source);
            active+=j-i;
            if(j-i>72)sustained+=j-i;
        }
        i=j;
    }
    return active>.66f*n && sustained>.73f*active && result.parts[foundation].notes.size()>=2;
}

inline bool followsLower(const Frames& s,int key,int start,int end)
{
    const double n=end-start;
    for(int delta:{12,19,24})
    {
        double a=0,b=0,aa=0,ab=0,bb=0;
        for(int i=start;i<end;++i)
        {
            const double x=s[i][key],y=s[i][key-delta];
            a+=x;b+=y;aa+=x*x;ab+=x*y;bb+=y*y;
        }
        if(b<.95*a)continue;
        // A true chord member may be a fifth above the bass. Only reject
        // a likely partial when its envelope also follows the lower note.
        const double corr=(ab-a*b/n)/std::sqrt(1.e-21+std::max(0.,aa-a*a/n)*std::max(0.,bb-b*b/n));
        if(corr>.57 || (b>1.73*a && corr>.25))return true;
    }
    return false;
}

inline bool upper(const Spectrum& source,const Frames& s,const std::vector<int>& pedal,Layers& result)
{
    const int n=int(s.size());
    std::vector<float> gate(n);
    Frames salience(n);
    for(int t=0;t<n;++t)
    {
        const auto left=std::max(0,t-12),right=std::min(n,t+13);
        const float peak=std::accumulate(source.maximum.begin()+left,source.maximum.begin()+right,0.f)/(right-left);
        const float scale=.53f*source.level[t]+.47f*peak;
        const auto& row=s[t];
        for(int k=48;k<89;++k)
        {
            float weight=1;
            if(pedal[t])for(int d:{0,12,19,24,28,31,34,36,38,40,42,43})
                if(k==pedal[t]+d)weight*=.83f;
            for(int d:{12,19,24})
            {
                const float ratio=d==12?.36f:d==19?.30f:.23f;
                weight*=1.f-ratio*std::min(1.f,row[k-d]/(row[k]+.12f*scale));
            }
            salience[t][k]=weight*row[k]/scale;
            gate[t]=std::max(gate[t],.14f*salience[t][k]);
        }
    }
    int occupancy=0,steady=0;
    std::vector<float> attacks;
    for(int k=48;k<89;++k)
    {
        const auto open=[&](int t){return salience[t][k]>std::max(k<84?.077f:.097f,gate[t]);};
        int previous=0;
        for(int t=0;t<n;)
        {
            if(!open(t)){++t;continue;}
            int l=t,r=t+1;
            for(++t;t<n && t<r+10;++t)if(open(t))r=t+1;
            if(r-l<26)continue;
            std::vector<float> level,relative;
            for(int j=l;j<r;++j)
            {
                level.push_back(salience[j][k]);
                relative.push_back(s[j][k]/source.level[j]);
            }
            const float peak=percentile(level,.72f),strength=percentile(relative,.72f);
            if(peak<(k<84?.162f:.188f) || strength<.085f ||
               std::accumulate(level.begin(),level.end(),0.f)<.122f*level.size() ||
               followsLower(s,k,l,r))continue;
            while(l<r && salience[l][k]<.51f*peak)++l;
            while(r>l && salience[r-1][k]<.51f*peak)--r;
            l=std::max(previous,l-2);
            r=std::min(n,r+1);
            if(r-l<26)continue;
            previous=r;
            result.held(voices,l,r,k,s,source);
            const auto& note=result.parts[voices].notes.back();
            attacks.push_back(note.attack);
            if(k>=67 || strength>.31f)result.held(section,l,r,k,s,source);
            occupancy+=r-l;
            if(r-l>55)steady+=r-l;
        }
    }
    result.attack=percentile(attacks,.45f);
    return occupancy>1.45f*n && steady>.43f*occupancy && attacks.size()>=7;
}

// Isolate the edge of each strike in the two full-rate high bands. Listen
// to the newly arriving harmonics under that edge, subtracting the chord
// that was already sounding. This also works on a repeated chord.
inline void accents(const Signal& pcm,Layers& result,const Report& report)
{
    constexpr int order=11,size=1<<order,width=1280,bins=size/2;
    juce::dsp::FFT fft(order);
    std::array<float,width> window;
    for(int j=0;j<width;++j)
        window[j]=float(.5-.5*std::cos(2.*std::numbers::pi*j/(width-1)));
    const int n=int(pcm.fullBand.size());
    std::vector<float> high(n),rise(n);
    for(int i=0;i<n;++i)high[i]=std::hypot(pcm.fullBand[i][2],pcm.fullBand[i][3]);
    const float peak=percentile(high,.98f);
    if(peak<1.e-6f)return;
    for(int i=6;i<n-9;++i)
    {
        const float tail=.2f*std::accumulate(high.begin()+i-6,high.begin()+i-1,0.f);
        rise[i]=(high[i]-tail)/(.35f*peak+tail);
    }
    std::vector<int> hits;
    for(int i=6;i<n-9;++i)
        if(rise[i]>.22f && std::max_element(rise.begin()+i-5,rise.begin()+i+6)==rise.begin()+i)
            hits.push_back(i);
    // A continuous stream of high-band attacks is more likely to be a
    // cymbal or a beat than an independent harmonic registration.
    if(hits.size()*100>size_t(n)*9)return;
    using Band=std::array<float,bins>;
    std::vector<float> data(2*size);
    auto observe=[&](int center,Band& sum,float scale)
    {
        const int start=center*hop-width/2;
        for(int j=0;j<width;++j)
            data[j]=start+j>=0 && start+j<int(pcm.mid.size())?pcm.mid[start+j]*window[j]:0.f;
        std::fill(data.begin()+width,data.begin()+size,0.f);
        fft.performFrequencyOnlyForwardTransform(data.data(),true);
        for(int j=0;j<bins;++j)sum[j]+=scale*data[j];
    };
    std::array<std::array<int,12>,90> index{};
    std::array<std::array<float,12>,90> tilt{};
    for(int k=55;k<90;++k)
        for(int j=0;j<12;++j)
        {
            const float f=440.f*std::exp2((k-69.f)/12.f)*(j+1);
            index[k][j]=int(std::lround(f*size/rate));
            tilt[k][j]=std::clamp(std::pow(f/1200.f,1.04f),.08f,2.8f);
        }
    std::vector<float> tails;
    auto& line=result.parts[articulation];
    std::array<int,90> last{};
    last.fill(-1);
    for(size_t h=0;h<hits.size();++h)
    {
        if(report && h%20==0)report(.72+.28*h/hits.size());
        const int i=hits[h];
        const int next=h+1<hits.size()?hits[h+1]:n;
        const int span=std::clamp(next-i-1,5,20);
        Band diff{};
        for(int j=-6;j<=-2;++j)observe(i+j,diff,-1.14f/5.f);
        for(int j=1;j<=6;++j)observe(i+j,diff,1.f/6.f);
        for(auto& x:diff)x=std::max(0.f,x);
        const auto floor=.036f * *std::max_element(diff.begin(),diff.end())+1.e-7f;
        float first=0;
        for(int voice=0;voice<2;++voice)
        {
            int key=0;
            float best=0;
            std::array<float,12> harmonics{};
            for(int k=55;k<90;++k)
            {
                float score=0,presence=0;
                std::array<float,12> partials{};
                int strong=0;
                for(int j=0;j<12;++j)
                {
                    const int bin=index[k][j];
                    if(bin>911)break;
                    const float value=*std::max_element(diff.begin()+bin-2,diff.begin()+bin+3);
                    const float amount=value*tilt[k][j];
                    if(amount>floor)++strong;
                    partials[j]=value;
                    score+=std::pow(amount,.65f)*std::pow(j+1.f,-.38f);
                    if(j<5)presence+=std::min(1.f,amount/floor)*(j<3?1.f:.55f);
                }
                score*=std::sqrt(std::clamp(presence/1.8f,.1f,1.f));
                if(strong>=3 && score>best){key=k;best=score;harmonics=partials;}
            }
            if(!key || (voice && best<.55f*first))break;
            if(!voice)first=best;
            const float strength=std::clamp(.38f*std::sqrt(rise[i])*std::pow(best/first,.7f),.055f,.54f);
            const int start=i*20;
            if(last[key]>=0)line.notes[last[key]].end=std::min(line.notes[last[key]].end,start);
            last[key]=int(line.notes.size());
            result.note(articulation,start,start+span*20,key,high[i],99.f*std::pow(strength/.45f,.57f),4.f);
            for(int j=0;j<12;++j)
            {
                result.strike[j]+=harmonics[j];
                const auto bin=index[key][j];
                if(bin>=bins)break;
                const auto radius=std::max(5,int(bin*.018f));
                for(int p=bin-radius;p<=std::min(bins-1,bin+radius);++p)diff[p]*=.07f;
            }
        }
        if(first>0)tails.push_back(std::min(1.f,high[i+std::min(6,span)]/high[i]));
    }
    result.decay=percentile(tails,.5f);
    if(line.notes.size()<3)line.notes.clear();
}

inline bool analyse(const Signal& pcm,Layers& result,const Report& report)
{
    if(pcm.fullBand.size()<180 || pcm.mid.empty())return false;
    result.duration=int(std::ceil(1000.*pcm.mid.size()/rate));
    Spectrum source;
    if(!source.analyse(pcm,report))return false;
    const auto s=smooth(source.peaks,4);
    std::vector<int> pedal(s.size());
    if(!bass(source,s,result,pedal) || !upper(source,s,pedal,result))return false;
    accents(pcm,result,report);
    for(auto& line:result.parts)
    {
        std::stable_sort(line.notes.begin(),line.notes.end(),[](auto& a,auto& b){
            return a.start<b.start;
        });
        line.confidence=.8f;
        line.chords=&line==&result.parts[voices] || &line==&result.parts[section];
        line.stem=(&line==&result.parts[foundation] || &line==&result.parts[doubling])?"bass":"other";
    }
    return true;
}
} // namespace aims::rebuild::performance::sustained
