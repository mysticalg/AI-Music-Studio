#pragma once
// Extra observations of an acoustic kit. A hat or ride can completely
// obscure the snare under it. A repeated *coherent* direction provides
// two independent ways to hear that pair without a trained source mask.
// Included in the note detector's private namespace.
namespace drumImage
{
struct Axis
{
    double mid=0,side=0,cross=0;
    void add(float x,float y)
    {
        mid+=x*x;
        side+=y*y;
        cross+=x*y;
    }
    float pan()const{return float(cross/(mid+1.e-17));}
    float coherence()const{return float(std::abs(cross)/std::sqrt(mid*side+1.e-26));}
    float reverse()const{return std::abs(cross)>1.e-13?float(side/cross):0.f;}
};

// Look for direction in the attack, independently from low frequency
// energy from the kick. A stereo reverb has no persistent sharp peak.
inline float findAxis(const Signal& pcm)
{
    if(pcm.side.empty())return 0;
    constexpr size_t stride=192;
    std::array<float,401> hist{};
    float total=0;
    size_t coherent=0;
    for(size_t i=1;i+stride<=pcm.mid.size();i+=stride)
    {
        Axis a;
        for(size_t j=i;j<i+stride;++j)
            a.add(pcm.mid[j]-pcm.mid[j-1],pcm.side[j-1]-pcm.side[j]);
        if(a.side<1.e-9 || a.mid<1.e-9)continue;
        const auto weight=float(std::sqrt(std::sqrt(a.side)));
        total+=weight;
        const float p=a.reverse();
        if(a.coherence()<.81f || std::abs(p)<.095f || std::abs(p)>1.007f)continue;
        ++coherent;
        const auto bin=200+std::clamp(int(std::round(p*200.f)),-200,200);
        for(int j=std::max(0,bin-4);j<=std::min(400,bin+4);++j)
            hist[size_t(j)]+=weight*(1.f-.2f*std::abs(j-bin));
    }
    const auto peak=std::max_element(hist.begin(),hist.end());
    if(coherent<16 || *peak<.12f*total || *peak<.002f)return 0;
    return float(peak-hist.begin()-200)/200.f;
}

inline Axis body(const Signal& pcm,int ms)
{
    Axis axis;
    float m=0,s=0;
    for(int i=std::max(0,16*(ms-12));i<std::min(int(pcm.mid.size()),16*(ms+58));++i)
    {
        m=.955f*m+pcm.mid[size_t(i)];
        s=.955f*s-pcm.side[size_t(i)];
        if(i>=ms*16)axis.add(m,s);
    }
    return axis;
}

// The attack of a closed hi-hat is very similar to an open one. Compare
// the decay of the off-axis sound and its direction over short windows.
// When the player repeats a figure, other performances of the same
// figure provide supporting evidence. Never add events from a pattern.
inline void articulations(Notes& notes,const Signal& pcm,float axis)
{
    std::vector<Played*> hats;
    for(auto& e:notes)
        if((e.key==4 || e.key==5) && (e.start+78)*16<int(pcm.mid.size()))hats.push_back(&e);
    const auto n=int(hats.size());
    if(n<10)return;
    std::sort(hats.begin(),hats.end(),[](auto* a,auto* b){return a->start<b->start;});
    std::vector<float> scores;
    scores.reserve(hats.size());
    float sum=0;
    for(auto* e:hats)
    {
        auto measure=[&](int offset,int ms)
        {
            Axis a;
            const auto start=(e->start+offset)*16;
            for(int i=std::max(1,start);i<start+ms*16;++i)
            {
                const auto j=size_t(i);
                a.add(pcm.mid[j]-pcm.mid[j-1],pcm.side[j-1]-pcm.side[j]);
            }
            return a;
        };
        const auto onset=measure(0,30);
        const float decay=float(std::sqrt(measure(48,26).side*30./(onset.side*26.+1.e-18)));
        std::array<std::pair<float,float>,14> parts{};
        for(size_t i=0;i<parts.size();++i)
        {
            const auto cue=measure(4*int(i),9);
            parts[i]={-cue.coherence(),std::abs(cue.reverse())};
        }
        std::partial_sort(parts.begin(),parts.begin()+6,parts.end());
        std::array<float,6> direction{};
        for(size_t i=0;i<direction.size();++i)direction[i]=parts[i].second;
        std::sort(direction.begin(),direction.end());
        const auto displaced=cap((.5f*(direction[2]+direction[3])-std::abs(axis)-.013f)*24.f);
        const float score=.70f*cap((decay-.68f)*3.75f)+.30f*displaced;
        scores.push_back(score);
        sum+=score;
    }
    const float mean=sum/n;
    int period=0;
    float best=.30f;
    for(int step=2;step<=std::min(24,n/3);++step)
    {
        float ab=0,aa=0,bb=0,span=0;
        for(int i=step;i<n;++i)
        {
            const auto a=scores[size_t(i)]-mean,b=scores[size_t(i-step)]-mean;
            aa+=a*a;bb+=b*b;ab+=a*b;
            span+=hats[size_t(i)]->start-hats[size_t(i-step)]->start;
        }
        const auto cycle=span/(n-step);
        int aligned=0;
        for(int i=step;i<n;++i)
            if(std::abs(hats[size_t(i)]->start-hats[size_t(i-step)]->start-cycle)<cycle*.08f)++aligned;
        const auto r=ab/std::sqrt(aa*bb+1.e-10f);
        if(r>best && aligned>.77f*(n-step) && cycle>142)
        {
            best=r;
            period=step;
        }
    }
    if(!period)return;
    for(int i=0;i<n;++i)
    {
        auto& e=*hats[size_t(i)];
        float other=0,weight=0;
        for(int j=std::max(i-period*4,i%period);j<std::min(n,i+period*4+1);j+=period)
            if(i!=j){other+=scores[size_t(j)];++weight;}
        if(!weight)continue;
        const auto local=scores[size_t(i)];
        const auto probability=.41f*local+.59f*other/weight;
        const int key=probability>.525f && local>.29f?5:
                      probability<.447f && (local<.82f || other/weight<.16f)?4:e.key;
        if(key==e.key)continue;
        e.key=key;
        e.end=std::min(int(pcm.mid.size()/16),e.start+(key==5?184:100));
        e.padKey=-1;
    }
}

inline void listen(Notes& notes,const Attacks& attacks,const StrikeEvidence& together,int length)
{
    const auto& pcm=attacks.signal;
    const auto p=findAxis(pcm);
    if(!p)return;
    // Project the stereo recording onto the null of the dominant
    // off-centre attack, and the null of the centre, respectively.
    Analysis centre,side;
    {
        Signal view(0,rate,false);
        view.mid.resize(pcm.mid.size());
        for(size_t i=0;i<view.mid.size();++i)view.mid[i]=pcm.mid[i]+pcm.side[i]/p;
        centre.strikes=detectStrikes(view,{});
        for(size_t i=0;i<view.mid.size();++i)view.mid[i]=pcm.side[i]/p;
        side.strikes=detectStrikes(view,{});
    }
    const StrikeEvidence direct(centre,attacks),lateral(side,attacks);
    if(direct.candidate!=275 || direct.confidence<.51f)return;
    std::array<int,kitPieces> counts{};
    for(auto& n:notes)++counts[size_t(n.key)];
    const bool sticks=counts[12]>=3 && counts[7]+counts[8]+counts[15]>=7;
    const bool hats=counts[4]+counts[5]>=7 && counts[4]+counts[5]>counts[10];
    const bool ride=counts[10]>=5 && !hats;
    const bool rolls=counts[16]>=2;
    if(!sticks && !hats && !ride && !rolls)return;
    auto evidence=[](const StrikeEvidence& test,int key,int start,int radius=35) {
        auto* hit=test.nearest(key,start,radius);
        return hit?hit->score:0.f;
    };
    // Confirm the relationship across several independent attacks.
    int in=0,out=0;
    for(auto& n:notes)
    {
        if((n.key==0 || n.key==2 || n.key==16 || (sticks && (n.key==8 || n.key==15))) &&
           evidence(direct,n.key,n.start)>.48f)++in;
        if(((hats && (n.key==4 || n.key==5)) || (ride && n.key==10) || (sticks && n.key==12) ||
            (rolls && (n.key==9 || n.key==10))) && evidence(lateral,n.key,n.start)>.32f)++out;
    }
    if(in<3 || (out<4 && !(rolls && out>=2)))return;
    if(rolls)
    {
        // A crash over a sustained snare roll has an independent attack.
        // The bell and edge can share a resonance. A lone strike with a
        // long decay favours the edge, a repeated rhythm favours the bell.
        std::erase_if(notes,[&](const auto& n){
            return ((n.key==9 || n.key==10) &&
                   std::max(evidence(lateral,9,n.start),evidence(lateral,10,n.start))>.305f) ||
                (n.key==2 && n.confidence<.875f && evidence(direct,2,n.start)<.8f);
        });
    }
    else if(hats || ride)
    {
        std::erase_if(notes,[&](const auto& n){
            auto separate=evidence(direct,n.key,n.start);
            if(n.key==0 || n.key==2)
                return n.confidence<.80f && separate<.49f && evidence(direct,1,n.start)<.58f;
            if(n.key==1 && counts[1]<3)return separate<.47f && n.confidence<.75f;
            if(hats && (n.key==10 || n.key==13 || n.key==14) && counts[size_t(n.key)]<3)
                return separate<.52f && n.confidence<.79f && (evidence(lateral,4,n.start)>.28f ||
                       evidence(lateral,5,n.start)>.28f || evidence(lateral,n.key,n.start)<.27f);
            if(hats && n.key==9 && separate<.74f && n.confidence<.91f)
                return evidence(together,4,n.start)>.51f;
            return false;
        });
    }
    if(sticks)
    {
        std::erase_if(notes,[&](const auto& n){
            return n.key==14 && evidence(lateral,12,n.start)>.72f && counts[14]<3;
        });
        // Group the low heads by their stable low-frequency direction
        // even when a simultaneous stick dominates the high end.
        std::array<std::vector<float>,kitPieces> positions;
        for(auto& e:direct.peaks)
        {
            if((e.key!=7 && e.key!=8 && e.key!=15) || e.score<.74f)continue;
            const auto tone=body(pcm,e.start);
            if(tone.coherence()>.8f || std::abs(tone.pan())<.045f)
                positions[size_t(e.key)].push_back(tone.pan());
        }
        for(auto& n:notes)
        {
            if(n.key!=7 && n.key!=8 && n.key!=15)continue;
            const auto pan=body(pcm,n.start).pan();
            int key=n.key;
            float highest=.53f;
            for(int k:{7,8,15})
            {
                auto& series=positions[size_t(k)];
                if(series.size()<3)continue;
                const auto angle=quantile(series,[](float x){return x;});
                const auto probability=evidence(direct,k,n.start,47);
                const auto score=probability-.98f*std::min(.33f,std::abs(pan-angle))+(k==n.key?.019f:0.f);
                if(score>highest){key=k;highest=score;}
            }
            if(n.key==key)continue;
            n.key=key;
            n.padKey=-1;
            if(const auto* e=direct.nearest(key,n.start,47))direct.express(n,*e);
            n.pan=cap(pan,-.94f,.94f);
        }
    }
    std::stable_sort(notes.begin(),notes.end(),[](auto& a,auto& b){return a.start<b.start;});
    const auto existing=notes.size();
    std::array<int,kitPieces> previous{};
    previous.fill(-1000);
    auto offer=[&](const StrikeEvidence& test,const StrikeEvidence::Peak& h,int key,float pan)
    {
        const bool hat=key==4 || key==5;
        if(h.start<previous[size_t(key)]+51 || (hat && h.start<previous[size_t(9-key)]+48))return;
        auto end=notes.begin()+std::ptrdiff_t(existing);
        auto pos=std::lower_bound(notes.begin(),end,h.start-43,[](auto& n,int ms){return n.start<ms;});
        for(;pos!=end && pos->start<=h.start+43;++pos)
        {
            if(pos->key==key || (hat && (pos->key==4 || pos->key==5)) ||
               ((key==1 || key==2) && (pos->key==1 || pos->key==2)) ||
               (sticks && (pos->key==7 || pos->key==8 || pos->key==15)))return;
        }
        Played note;
        note.key=key;
        note.start=h.start;
        note.end=std::min(length,h.start+(key==9 || key==10?342:key==5?184:key==0?154:100));
        note.level=attacks.amplitude(note.start,key==0?70:33,key);
        if(note.level<1.e-6f || note.start>=note.end)return;
        test.express(note,h);
        note.pan=pan;
        note.strength=note.confidence=h.score;
        previous[size_t(key)]=h.start;
        notes.push_back(std::move(note));
    };
    for(auto& h:direct.peaks)
    {
        if(!rolls && !sticks)
        {
            if(h.key==0 && h.score>.62f && (evidence(together,0,h.start)>.27f ||
               (evidence(direct,1,h.start)<.58f && (ride || h.score>.67f))))
                offer(direct,h,0,0);
            if(h.key==1 && h.score>.79f && counts[1]>=2)offer(direct,h,1,0);
            if(h.key==2 && h.score>.8f && evidence(direct,1,h.start)<.63f)offer(direct,h,2,0);
            if(hats && h.key==9 && h.score>.78f)offer(direct,h,9,0);
        }
        if(sticks && (h.key==7 || h.key==8 || h.key==15) && h.score>.72f)
            offer(direct,h,h.key,cap(body(pcm,h.start).pan(),-.9f,.9f));
    }
    for(auto& h:lateral.peaks)
    {
        if(rolls && (h.key==9 || h.key==10) && h.score>.305f)
            offer(lateral,h,ride?10:9,p);
        if(ride && !rolls && h.key==10 && h.score>.37f)offer(lateral,h,10,p);
        if(hats && (h.key==4 || h.key==5) && h.score>.305f)
        {
            auto* closed=lateral.nearest(4,h.start);
            auto* open=lateral.nearest(5,h.start);
            if(!closed && (!open || open->score<.67f))continue;
            const bool longTail=attacks.amplitude(h.start+54,22,4)>.77f*attacks.amplitude(h.start,36,4);
            int key=longTail && open && open->score>.42f?5:4;
            offer(lateral,h,key,p);
        }
    }
    if(hats)articulations(notes,pcm,p);
}
} // namespace drumImage
