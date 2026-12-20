#pragma once

#include "SustainedParts.h"

// A sustained melody, a changing chord and a struck bar can all occupy
// the same separated track. Follow the overtones before interpreting
// isolated spectral maxima as new attacks.
namespace aims::rebuild::performance::ensemble
{
using sustained::percentile;
constexpr int bins=134;
using Row=std::array<float,bins>;
inline float power(float v){return v*v;}
inline float frequency(int k){return 440.f*std::exp2((k-69)/12.f);}
inline int partial(int k,float ratio){return k+int(std::lround(12.f*std::log2(ratio)));}

struct Spectrum
{
    struct Frame {Row level{},hz{};};
    std::vector<Frame> frames;
    float scale=0.f;
    int size()const{return int(frames.size());}
    const Row& operator[](int i)const{return frames[i].level;}

    bool measure(const Signal& pcm,const Report& report)
    {
        // A shorter window than the low-register estimator resolves
        // individual bell strikes and changes of bow direction.
        constexpr int length=1856,order=12,n=1<<order;
        juce::dsp::FFT fft(order);
        std::array<float,length> window;
        for(int j=0;j<length;++j)
            window[j]=float((2.-2.*std::cos(2.*std::numbers::pi*j/(length-1)))/length);
        std::vector<float> spectrum(2*n),side(2*n),maxima;
        frames.resize(pcm.fullBand.size());
        for(int i=0;i<size();++i)
        {
            if(report && i%256==0)report(double(i)/size());
            const int start=i*hop-length/2;
            std::fill_n(spectrum.begin(),n,0.f);
            for(int j=std::max(0,-start);j<std::min(length,int(pcm.mid.size())-start);++j)
                spectrum[j]=window[j]*pcm.mid[start+j];
            fft.performFrequencyOnlyForwardTransform(spectrum.data(),true);
            if(!pcm.side.empty())
            {
                // A phased keyboard or wide string section can cancel
                // almost completely in mono on individual notes.
                std::fill_n(side.begin(),n,0.f);
                for(int j=std::max(0,-start);j<std::min(length,int(pcm.side.size())-start);++j)
                    side[j]=window[j]*pcm.side[start+j];
                fft.performFrequencyOnlyForwardTransform(side.data(),true);
                for(int j=0;j<=n/2;++j)
                    spectrum[j]=std::sqrt(power(spectrum[j])+power(side[j]));
            }
            const float floor=.007f * *std::max_element(spectrum.begin(),spectrum.begin()+n/2);
            auto& row=frames[i];
            float peak=0.f;
            for(int j=12;j<n/2;++j)
            {
                const float y=spectrum[j],l=spectrum[j-1],r=spectrum[j+1];
                if(y<=floor || y<=l || y<=r)continue;
                const float hz=float((j+.5*(r-l)/(2.*y-r-l+1.e-15))*rate/n);
                const int k=int(std::lround(69.+12.*std::log2(hz/440.)));
                if(k<0 || k>=bins || y<=row.level[k])continue;
                row.hz[k]=hz;
                row.level[k]=y;
                peak=std::max(peak,y);
            }
            maxima.push_back(peak);
        }
        scale=percentile(maxima,.986f);
        return scale>1.e-6f;
    }
};

struct Span {int first,last,key;};
struct Parts
{
    Line bowed,bed,chimes;
    float barRatio=0,ring=0,motion=0;
    std::vector<Span> spans;
    std::array<double,9> harmonics{};
    float chordDecay=0;
    float pulseFrames=0,phaseFrames=0;
    int pulse(int t)const
    {
        if(pulseFrames<=0 || t<=0)return t;
        const float near=phaseFrames+std::round((t-phaseFrames)/pulseFrames)*pulseFrames;
        return std::abs(near-t)<.39f*pulseFrames ? std::max(0,int(std::round(near))) : t;
    }
    int duration=0;
    void note(Line& line,int first,int last,int key,float level,float velocity,float attack)
    {
        const int start=std::max(0,first),stop=std::min(duration,last);
        if(stop<=start)return;
        auto& n=line.notes.emplace_back();
        n.start=start;
        n.end=stop;
        n.key=key;
        n.strength=n.level=level;
        n.velocity=std::clamp(velocity,27.f,119.f);
        n.attack=attack;
        n.confidence=n.clarity=.82f;
        n.sustain=&line==&chimes?.37f:.94f;
    }
};

// The state represents a fundamental, or a rest. Switching has a cost
// so a compressor pulling down the bow on a kick doesn't retrigger it.
inline bool melody(const Spectrum& s,Parts& out)
{
    constexpr int bottom=56,rest=31;
    using Scores=std::array<float,rest+1>;
    using Path=std::array<unsigned char,rest+1>;
    std::array<std::array<int,9>,rest> keys{};
    std::array<float,rest> roots{};
    for(int m=0;m<rest;++m)
    {
        roots[m]=frequency(m+bottom);
        for(int j=0;j<9;++j)keys[m][j]=partial(m+bottom,float(j+1));
    }
    const int n=s.size();
    std::vector<Scores> score(n);
    std::vector<float> strength(n);
    for(int i=0;i<n;++i)
    {
        for(int m=0;m<rest;++m)
        {
            float peak=0,upper=0,high=0,odd=0,even=0;
            for(int j=0;j<9;++j)
            {
                const float v=s[i][keys[m][j]];
                peak=std::max(peak,v);
                if(j>=2)upper+=power(v);
                if(roots[m]*(j+1)>1720)high+=power(v);
                if(j%2)even=std::max(even,v);
                else if(j)odd=std::max(odd,v);
            }
            if(peak<s.scale*.024f)continue;
            float support=0;
            for(int k:keys[m])support+=std::min(1.f,s[i][k]/(.15f*peak+1.e-6f));
            const float base=s[i][bottom+m];
            const float root=std::min(1.f,base/(.35f*peak));
            const float harmonic=std::sqrt(upper);
            const float amount=std::min(1.f,.2f*support);
            const float value=(.52f*std::sqrt(high)+.28f*harmonic+.20f*std::sqrt(base*harmonic))*
                amount*std::sqrt(amount)*(.45f+.55f*root)*std::min(1.f,.12f+odd/(.31f*even+1.e-6f));
            score[i][m]=support>=3.5f && root>.28f?value:.32f*value;
            strength[i]=std::max(strength[i],score[i][m]);
        }
    }
    const float ref=percentile(strength,.96f);
    if(ref<.065f*s.scale)return false;
    std::vector<Path> trace(n);
    Scores previous{};
    for(int i=0;i<n;++i)
    {
        auto best=std::max_element(previous.begin(),previous.end());
        const int winner=int(best-previous.begin());
        for(int m=0;m<=rest;++m)
        {
            const int from=previous[m]+3.5f>=*best?m:winner;
            trace[i][m]=static_cast<unsigned char>(from);
            const float weight=m==rest?.365f:score[i][m]/(.22f*ref+strength[i]);
            score[i][m]=weight+previous[from]-*best;
        }
        previous=score[i];
    }
    std::vector<int> path(n);
    path.back()=int(std::max_element(previous.begin(),previous.end())-previous.begin());
    for(int i=n-1;i>0;--i)path[i-1]=trace[i][path[i]];

    // Require a pitched upper register with coherent motion of several
    // partials, and independent evidence below it for the supporting part.
    int held=0;
    std::array<bool,rest> distinct{};
    for(int a=0,b=0;a<n;a=b)
    {
        const int m=path[a],key=m+bottom;
        for(b=a+1;b<n && path[b]==m;++b){}
        if(m==rest || b-a<33)continue;
        std::array<double,9> modes{};
        double lower=0,all=0,upper=0,focus=0,high=0,energy=0;
        double sum=0,spread=0,weights=0;
        int resonant=0;
        for(int i=a;i<b;++i)
        {
            double hz=0,mass=0,w=0,body=0;
            for(int j=0;j<9;++j)
            {
                const int k=keys[m][j];
                const float p=power(s[i][k]);
                modes[j]+=p;
                if(j>=3 && j<=6)body+=p;
                energy+=p;
                if(k>=70)focus+=p;
                if(k>=89)high+=p;
                mass+=p;
                hz+=p*s.frames[i].hz[k]/(j+1);
                w+=p*p;
            }
            if(body>power(.078f*s.scale))++resonant;
            if(mass>0)
            {
                const double cents=1200.*std::log2(hz/(mass*roots[m]));
                sum+=w*cents;
                spread+=w*cents*cents;
                weights+=w;
            }
            for(int k=46;k<key-3;++k)lower+=power(s[i][k]);
            for(int k=70;k<bins;++k)all+=power(s[i][k]);
            for(int k=89;k<bins;++k)upper+=power(s[i][k]);
        }
        if(resonant<.47*(b-a) || weights<1.e-24 || high<.54*upper || focus<.45*all ||
           high<power(.096f*s.scale)*(b-a) || lower<.044*energy || lower>4.5*energy ||
           modes[1]>1.25*modes[0] ||
           *std::max_element(modes.begin()+2,modes.end())<.017*modes[0])continue;
        const double variance=spread/weights-(sum/weights)*(sum/weights);
        if(variance<5.5 || variance>400.)continue;
        for(int j=0;j<9;++j)out.harmonics[j]+=modes[j];
        distinct[m]=true;
        held+=b-a;
        out.spans.push_back({a,b,key});
    }
    if(out.spans.size()<4 || std::count(distinct.begin(),distinct.end(),true)<3 ||
       held<std::max(180,int(.14f*n)))return false;
    auto& line=out.bowed;
    line.referencePower.resize(n);
    for(auto& span:out.spans)
    {
        const int key=span.key;
        int& a=span.first;
        const int end=span.last;
        // A transient can mask the first few cycles. Recover only the
        // onset for which the same upper partials are already present.
        int gap=0;
        const int earliest=std::max(0,a-22);
        for(int t=a-1;t>=earliest;--t)
        {
            if(!line.notes.empty() && t*20<line.notes.back().end)break;
            float high=0;
            for(int j=3;j<=8;++j)high+=power(s[t][keys[key-bottom][j-1]]);
            if(high>power(.075f*s.scale) && s[t][key]>.032f*s.scale){a=t;gap=0;}
            else if(++gap>8)break;
        }
        double value=0;
        for(int i=a;i<end;++i)
        {
            float p=0;
            for(int k:keys[key-bottom])p+=power(s[i][k]);
            line.referencePower[i]=p;
            value+=p;
        }
        const float rms=float(std::sqrt(value/(end-a)));
        out.note(line,a*20-28,end*20-31,key,rms,89.f*std::pow(rms/(s.scale*.46f),.34f),32.f);
    }
    return true;
}


// Compare level-normalised pitch vectors on either side of each boundary.
// A periodic level dip alone cannot split a chord.
inline bool harmony(const Spectrum& s,Parts& out)
{
    std::vector<float> registerKeys;
    for(const auto& span:out.spans)registerKeys.push_back(float(span.key));
    constexpr int low=43;
    const int n=s.size(),high=std::min(75,int(percentile(registerKeys,.5f))-2);
    if(high-low<12)return false;
    using Chord=std::array<float,32>;
    std::vector<Chord> strength(n),average(n);
    for(int i=0;i<n;++i)
        for(int k=low;k<high;++k)strength[i][k-low]=std::min(1.f,s[i][k]/(.13f*s.scale));
    for(const auto& [a,b,k]:out.spans)
        for(int j=k;j<high;j+=12)
            for(int i=std::max(0,a-14);i<std::min(n,b+5);++i)strength[i][j-low]=0.f;
    std::vector<float> weight(n),change(n);
    for(int i=0;i<n;++i)
    {
        auto& v=average[i];
        for(int j=std::max(0,i-10);j<std::min(n,i+11);++j)
            for(int k=0;k<high-low;++k)v[k]+=strength[j][k];
        const float norm=std::sqrt(std::inner_product(v.begin(),v.end(),v.begin(),1.e-9f));
        weight[i]=std::min(1.f,*std::max_element(v.begin(),v.end())/5.88f);
        for(float& p:v)p/=norm;
    }
    for(int i=11;i<n-11;++i)
    {
        const auto& a=average[i-11];
        const auto& b=average[i+11];
        const float diff=1.f-std::inner_product(a.begin(),a.end(),b.begin(),0.f);
        for(int j=i-2;j<=i+2;++j)change[j]+=.2f*diff*weight[i-11]*weight[i+11];
    }
    std::vector<int> edges{0};
    for(int i=16;i<n-16;++i)
    {
        if(change[i]<.4f || change[i]<change[i-1] || change[i]<=change[i+1])continue;
        if(i-edges.back()>=27)edges.push_back(i);
        else if(edges.size()>1 && change[i]>change[edges.back()])edges.back()=i;
    }
    edges.push_back(n);
    std::vector<float> lengths;
    for(size_t j=1;j<edges.size();++j)lengths.push_back(float(edges[j]-edges[j-1]));
    const float typical=percentile(lengths,.5f);
    if(lengths.size()<4 || typical<38)return false;
    // Look again at long passages if regular changes have been observed.
    // A weak change still needs its own spectral evidence.
    std::vector<int> bounds{0};
    for(size_t j=1;j<edges.size();++j)
    {
        const int length=edges[j]-edges[j-1];
        const int parts=int(std::round(length/typical));
        if(parts>1 && parts<7 && std::abs(length/typical-parts)<.29f)
            for(int p=1;p<parts;++p)
            {
                const int centre=edges[j-1]+length*p/parts,radius=int(typical*.16f);
                const auto best=std::max_element(change.begin()+centre-radius,change.begin()+centre+radius);
                if(*best>.17f)bounds.push_back(int(best-change.begin()));
            }
        bounds.push_back(edges[j]);
    }
    // Only align regular chord changes corroborated by the drum pulse.
    // Leave syncopated or freely played entries at their measured times.
    if(out.pulseFrames>0 && typical>out.pulseFrames*1.45f &&
       std::abs(typical/out.pulseFrames-std::round(typical/out.pulseFrames))<.22f)
        for(size_t j=1;j+1<bounds.size();++j)
        {
            const int snap=out.pulse(bounds[j]);
            if(snap>bounds[j-1]+12 && snap<bounds[j+1]-12)bounds[j]=snap;
        }
    auto& line=out.bed;
    line.referencePower.resize(n);
    line.chords=true;
    int supported=0;
    std::vector<float> modulation,decays;
    for(size_t j=1;j<bounds.size();++j)
    {
        const int a=bounds[j-1],b=bounds[j];
        if(b-a<18)continue;
        Chord shape{};
        for(int t=a;t<b;++t)
            for(int k=0;k<high-low;++k)shape[k]+=std::pow(strength[t][k],1.4f)/(b-a);
        const float peak=*std::max_element(shape.begin(),shape.end());
        std::vector<int> keys;
        for(int k=0;k<high-low;++k)
        {
            if(shape[k]<std::max(.105f,.28f*peak) ||
               (k && shape[k-1]>=shape[k]) || (k+1<high-low && shape[k+1]>shape[k]))continue;
            if(k>=12 && shape[k-12]>.4f*shape[k] &&
               std::find(keys.begin(),keys.end(),k-12)!=keys.end())continue;
            keys.push_back(k);
        }
        if(keys.size()<2)continue;
        // Faint bass bleed can supply an apparently missing root an
        // octave below the keyboard. Check how the pair actually starts.
        for(int& k:keys)
        {
            if(k+12>=high-low || shape[k+12]<.30f*peak ||
               std::find(keys.begin(),keys.end(),k+12)!=keys.end())continue;
            float root=0,upper=0;
            for(int i=a+(b-a)/10;i<a+(b-a)/2;++i)
            {
                root+=s[i][low+k];
                upper+=s[i][low+k+12];
            }
            if(root<.53f*upper && shape[k+12]>1.2f*shape[k])k+=12;
        }
        std::stable_sort(keys.begin(),keys.end(),[&](int x,int y){return shape[x]>shape[y];});
        if(keys.size()>5)keys.resize(5);
        supported+=b-a;
        std::vector<float> tilt;
        for(int t=a;t<b;++t)
        {
            // A ringing note coinciding with one of the chord tones
            // must not make the whole pad swell. Estimate a common level.
            std::array<float,5> levels{};
            float base=0,top=0;
            for(size_t m=0;m<keys.size();++m)
            {
                const int k=low+keys[m];
                levels[m]=s[t][k]+.52f*s[t][k+12];
                base+=s[t][k];
                top+=s[t][k+12]+.55f*s[t][k+19];
            }
            std::sort(levels.begin(),levels.begin()+keys.size());
            line.referencePower[t]=power(levels[(keys.size()-1)/2]);
            if(base>s.scale*.13f)tilt.push_back(top/(base+.1f*s.scale));
        }
        auto at=[&](float fraction){return line.referencePower.begin()+a+int((b-a)*fraction);};
        const float sustained=percentile({at(.65f),at(.97f)},.73f);
        const float struck=percentile({at(.035f),at(.46f)},.73f);
        if(struck>power(s.scale*.02f))decays.push_back(1.f-std::sqrt(sustained/struck));
        if(tilt.size()>=14)modulation.push_back(percentile(tilt,.85f)-percentile(tilt,.15f));
        for(int k:keys)
            out.note(line,20*a,20*b-std::min(112,b-a),low+k,shape[k]*s.scale,59.f+33.f*shape[k]/peak,28.f);
    }
    out.chordDecay=std::clamp(percentile(decays,.5f),0.f,1.f);
    out.motion=std::clamp(percentile(modulation,.5f),0.f,1.f);
    if(out.pulseFrames>0)
        for(auto& note:out.bowed.notes)
        {
            const int first=out.pulse((note.start+10)/20)*20;
            const int last=out.pulse((note.end+10)/20)*20;
            if(last>first+260)
            {
                note.start=std::max(0,first-18);
                note.end=std::min(last-18,out.duration);
            }
        }
    return supported>.55f*n && line.notes.size()>=10;
}

// The upper modes of struck bars decay well before the fundamental.
// Require a corresponding root and a second resonance, and reject
// sustained upper harmonics of the moving melody.
inline void resonances(const Spectrum& s,Parts& out)
{
    const int n=s.size();
    std::vector<bool> masked(n);
    for(const auto& span:out.spans)
        std::fill(masked.begin()+std::max(0,span.first-15),masked.begin()+std::min(n,span.last+4),true);
    struct Strike {int frame,key;float score,ratio;};
    std::vector<Strike> hits;
    std::vector<float> top(n);
    for(int t=0;t<n;++t)
    {
        for(int k=89;k<116;++k)top[t]+=power(s[t][k]);
        top[t]=std::sqrt(top[t]);
    }
    for(int k=47;k<=80;++k)
    {
        const float root=frequency(k);
        std::vector<float> levels(n),ratios(n),score(n);
        for(int t=0;t<n;++t)
            for(int j=partial(k,10.15f);j<=partial(k,11.22f);++j)
            {
                if(s[t][j]<=levels[t])continue;
                const float ratio=s.frames[t].hz[j]/root;
                if(ratio<10.17f || ratio>11.18f)continue;
                levels[t]=s[t][j];
                ratios[t]=ratio;
            }
        for(int t=3;t<n-10;++t)
        {
            if(masked[t] || levels[t]<s.scale*.013f)continue;
            const float previous=*std::max_element(levels.begin()+std::max(0,t-11),levels.begin()+t-2);
            const float attack=(levels[t]-previous)/(.05f*s.scale+levels[t]);
            if(attack<.13f)continue;
            float sustain=0,harmonic=0,peak=0;
            for(int u=t;u<t+10;++u)
            {
                sustain+=s[u][k]*.1f;
                peak=std::max(peak,s[u][k]);
                harmonic=std::max(harmonic,s[u][k+24]);
            }
            if(sustain<.066f*s.scale || peak<.135f*s.scale || harmonic<.017f*s.scale)continue;
            const float support=std::min(1.f,(s[t][k]+sustain)/(.3f*s.scale));
            const float purity=std::clamp(1.f-top[t]/(.44f*s.scale),.04f,1.f);
            score[t]=attack*support*purity;
        }
        for(int t=3;t<n-10;++t)
            if(score[t]>.13f && std::max_element(score.begin()+std::max(0,t-8),score.begin()+t+9)==score.begin()+t)
                hits.push_back({t,k,score[t],ratios[t]});
    }
    // A non-integer resonance recurs across pitches. Demand independent
    // strikes before interpreting weak harmonic neighbours as bars too.
    std::vector<float> ratios;
    for(auto& h:hits)if(h.score>.235f && h.ratio<10.78f)ratios.push_back(h.ratio);
    if(ratios.size()<2)return;
    out.barRatio=percentile(ratios,.5f);
    // A strong beat can suppress the short upper mode. Search next to
    // corroborated strikes for a rising fourth partial that settles
    // accurately on the same pitch as an independently ringing root.
    std::vector<Strike> quietHits;
    for(int k=47;k<=80;++k)
    {
        const auto hz=frequency(k);
        std::vector<float> proof(n);
        for(int t=4;t+12<n;++t)
        {
            if(masked[t] || s[t][k+24]<.014f*s.scale)continue;
            const float before=std::max(s[t-4][k+24],s[t-3][k+24]);
            float fourth=0,higher=0,fundamental=0,detached=0;
            for(int j=t;j<t+8;++j)
            {
                const auto& f=s.frames[j];
                if(std::abs(f.hz[k+24]/hz-4.f)<.018f)fourth+=f.level[k+24]*.125f;
                higher+=f.level[k+12]*.125f;
                fundamental+=f.level[k]*.125f;
                for(int u=partial(k,10.15f);u<=partial(k,11.18f);++u)
                    if(std::abs(f.hz[u]/hz-10.97f)<.03f || std::abs(f.hz[u]/hz-out.barRatio)<.05f)
                        detached+=f.level[u]*.125f;
            }
            if(fourth<.029f*s.scale || fourth<before*1.55f || fundamental<.12f*s.scale ||
               (detached<.012f*s.scale && higher>.34f*fundamental))continue;
            proof[t]=(fourth-before)*std::min(fundamental,.36f*s.scale);
        }
        for(int t=4;t+12<n;++t)
        {
            if(proof[t]<=0 || std::max_element(proof.begin()+std::max(0,t-9),proof.begin()+t+10)!=proof.begin()+t)
                continue;
            bool adjacent=false,duplicate=false;
            for(const auto& hit:hits)
            {
                const int gap=std::abs(hit.frame-t);
                if(gap<7 || (hit.key==k && gap<43))duplicate=true;
                if(gap<24 && hit.score>.23f)adjacent=true;
            }
            if(adjacent && !duplicate)quietHits.push_back({t,k,.14f,out.barRatio});
        }
    }
    hits.insert(hits.end(),quietHits.begin(),quietHits.end());
    std::stable_sort(hits.begin(),hits.end(),[](auto& x,auto& y){return x.frame<y.frame;});
    auto& line=out.chimes;
    line.referencePower.resize(n);
    std::vector<float> rings;
    std::array<int,128> previous{};
    for(auto& h:hits)
    {
        const int t=h.frame,k=h.key;
        if(std::abs(h.ratio-out.barRatio)>.17f && std::abs(h.ratio-11.f)>.11f)continue;
        if(h.score<.28f && std::none_of(hits.begin(),hits.end(),[&](const auto& other){
            return other.score>.23f && std::abs(other.frame-t)<56 && std::abs(other.frame-t)>3;
        }))continue;
        if(previous[k] && t-previous[k]<10)continue;
        int end=std::min(n,t+85);
        float peak=0;
        for(int j=t;j<std::min(t+14,n);++j)peak=std::max(peak,s[j][k]);
        int quiet=0;
        for(int j=t+6;j<end;++j)
        {
            if(s[j][k]<.17f*peak && s[j][k+24]<.043f*peak)++quiet;
            else quiet=0;
            if(quiet>=9 || masked[j]){end=std::max(t+7,j-quiet+1);break;}
        }
        for(int j=t;j<end;++j)
            line.referencePower[j]+=power(s[j][k])+power(s[j][k+24]);
        rings.push_back(.02f*(end-t));
        // Don't mistake the next chord sharing a partial for continued
        // key pressure. Let the instrument supply the release itself.
        int stop=(t+std::max(6,int(.92f*(end-t))))*20;
        auto next=std::upper_bound(out.bed.notes.begin(),out.bed.notes.end(),t*20+145,
            [](int ms,const Played& p){return ms<p.start;});
        if(next!=out.bed.notes.end())stop=std::min(stop,next->start-55);
        out.note(line,t*20-20,stop,k,peak,65.f+38.f*std::sqrt(peak/s.scale),5.f);
        previous[k]=t;
    }
    std::array<int,128> nextStart{};
    for(auto it=line.notes.rbegin();it!=line.notes.rend();++it)
    {
        int& start=nextStart[it->key];
        if(start>0)it->end=std::min(it->end,start-1);
        start=it->start;
    }
    if(line.notes.size()<3)line.notes.clear();
    out.ring=percentile(rings,.5f);
}
} // namespace aims::rebuild::performance::ensemble
