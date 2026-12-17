#pragma once

#include "InstrumentMatch.h"
#include "../../../plugins/AdvancedVSTi/Source/KickModel.h"
#include <algorithm>
#include <cmath>
#include <numbers>

// Recover a descending sine body from repeated bass-drum attacks.
// Keep these measurements separate from the program choice: an actual
// kit sample can still win when it matches the beater and room better.
namespace aims::rebuild::performance::sweep
{
constexpr double tau=2*std::numbers::pi;
struct Body
{
    double root=0,drop=0,fall=0,decay=0,hold=0,release=0,click=0,edge=0,error=1;
    int hits=0;
    double cycles(double t) const {return t*root+drop*fall*(1.-std::exp(-t/fall));}
    explicit operator bool()const{return hits>0;}
    std::map<std::string,float> parameters()const
    {
        std::map<std::string,float> values;
        const double measured[]{100.,root,drop,fall*1000.,decay,click,edge};
        static_assert(std::size(measured)==std::size(mutagen::kick::controls));
        for(size_t i=0;i<std::size(measured);++i)
        {
            const auto& c=mutagen::kick::controls[i];
            values[c.name]=c.normalised(float(measured[i]));
        }
        values["Bassdrum C Sustain"]=100.f*std::pow(float(hold/120.),.35f);
        values["Bassdrum C Release"]=100.f*std::pow(float(release/12.),.4f);
        values["Bassdrum C Level"]=100.f*(1.f/1.5f);
        values["Log Envelope"]=0;
        return values;
    }
};

// Successive zero crossings are half a cycle apart. Fit integrated
// frequency (phase) rather than differentiating a noisy pitch trace.
// For each fall time the root frequency, sweep and phase are linear.
inline Body inspect(const Signal& pcm,int at,int frames)
{
    constexpr int hz=rate/4;
    const int n=std::min({hz/2,frames/4,(int(pcm.mid.size())-at)/4});
    if(n<400 || at<0)return {};
    std::array<float,hz/2> raw{},low{};
    for(int k=0;k<n;++k)
    {
        const auto* s=pcm.mid.data()+at+k*4;
        low[size_t(k)]=raw[size_t(k)]=.25f*(s[0]+s[1]+s[2]+s[3]);
    }
    for(int pass=0;pass<2;++pass)
    {
        float z=0;
        for(int k=0;k<n;++k)z=low[k]=.432f*low[k]+.568f*z;
        z=0;
        for(int k=n-1;k>=0;--k)z=low[k]=.432f*low[k]+.568f*z;
    }
    float peak=0;
    for(int i=0;i<360;++i)peak=std::max(peak,std::abs(low[i]));
    if(peak<1.e-5f)return {};
    std::array<double,64> crossings{};
    int previous=0,count=0;
    for(int j=7;j<std::min(n-1,1400) && count<int(crossings.size());++j)
    {
        const auto a=low[j],b=low[j+1];
        if((a>0)==(b>0))continue;
        if(count)
        {
            float amplitude=0;
            for(int i=previous+1;i<=j;++i)amplitude=std::max(amplitude,std::abs(low[i]));
            const auto gap=j-previous;
            const auto prior=count>1?previous-crossings[count-2]:gap;
            if(amplitude<peak*.127f || gap>91 || gap<3 ||
               (count>3 && (gap<.6*prior || gap>1.75*prior)))
            {
                if(count>=10)break;
                count=0;
            }
        }
        crossings[count++]=j+a/(a-b);
        previous=j;
    }
    if(count<10)return {};
    Body best;
    double phase=0,limit=0,loss=1;
    for(int skip:{0,2,5})for(int tail:{0,3,7})
    {
        const int len=count-skip-tail;
        if(len<10 || crossings[skip]>hz*.030 || crossings[skip+len-1]-crossings[skip]<hz*.067)continue;
        double a=0,aa=0,ac=0,cc=0;
        for(int i=0;i<len;++i)
        {
            const auto t=crossings[skip+i]/hz,c=.5*i-.25*(len-1);
            a+=t;aa+=t*t;ac+=t*c;cc+=c*c;
        }
        aa-=a*a/len;
        const auto evaluate=[&](double fall)
        {
            double b=0,bb=0,ab=0,bc=0;
            for(int i=0;i<len;++i)
            {
                const double t=crossings[skip+i]/hz;
                const auto u=fall*(1.-std::exp(-t/fall));
                b+=u;bb+=u*u;ab+=t*u;bc+=u*(.5*i-.25*(len-1));
            }
            bb-=b*b/len;
            ab-=a*b/len;
            const auto det=aa*bb-ab*ab;
            if(det<1.e-13)return;
            const auto root=(ac*bb-ab*bc)/det;
            const auto drop=(aa*bc-ac*ab)/det;
            if(root<20. || root>150. || drop<22. || drop>690. || drop*fall<.72)return;
            const auto error=std::sqrt(std::max(0.,(cc-ac*root-bc*drop)/len));
            const auto cost=error+.003*skip+.002*tail;
            if(cost>=loss)return;
            loss=cost;
            best.root=root;best.drop=drop;best.fall=fall;best.error=error;
            const bool rising=low[int(crossings[skip])]<=0;
            phase=.25*(len-1)-(a*root+b*drop)/len+(rising?0.:.5);
            limit=crossings[skip+len-1]/hz;
        };
        for(double t=.003;t<=.36;t*=1.038)evaluate(t);
        const auto centre=best.fall;
        if(centre>0)for(int i=-10;i<=10;++i)evaluate(centre*(1.+i*.0019));
    }
    if(loss>.044 || limit<.073)return {};
    // Demodulate the unfiltered input at the fitted pitch. This also
    // works when a short bass note or a hat overlaps part of the kick.
    std::array<double,250> envelope{},power{};
    for(int i=0;i<n;++i)
    {
        const auto s=std::sin(tau*(best.cycles(double(i)/hz)+phase));
        envelope[i/8]+=s*raw[i];
        power[i/8]+=s*s;
    }
    const int steps=n/8;
    std::array<double,250> magnitude{};
    for(int k=0;k<steps;++k)
    {
        double sum=0,mass=0;
        for(int i=std::max(0,k-6);i<=std::min(steps-1,k+6);++i)
        {
            const double w=7-std::abs(k-i);
            sum+=w*envelope[i];mass+=w*power[i];
        }
        magnitude[k]=std::max(0.,sum/std::max(.00001,mass));
    }
    // Reject phase fits that only describe the very end of a note.
    const double amp=*std::max_element(magnitude.begin()+2,magnitude.begin()+20);
    if(amp<.48*peak)return {};
    const int end=std::clamp(int(limit*330),21,52);
    double early=0,late=0;
    for(int i=0;i<8;++i){early+=magnitude[i+3];late+=magnitude[end-i];}
    if(late<early*.08 || late>early*1.53)return {};
    best.decay=std::clamp(20.*std::log10(std::max(.00001,early)/late)/(.002*(end-10)),0.,220.);
    if(best.decay<2.)best.decay=0;
    const auto reference=early*.125*std::pow(10.,best.decay*.014/20.);
    int first=0,last=0;
    for(int i=16;i<steps-2;++i)
    {
        const auto level=reference*std::pow(10.,-best.decay*(.002*i+.001)/20.);
        if(!first && (magnitude[i]<level*.88 || level<amp*.035))first=i;
        if(first && ((magnitude[i]+magnitude[i+1]+magnitude[i+2])<level*.48 || level<amp*.024))
        {last=i;break;}
    }
    if(!last)last=std::min(steps,int(limit*500)+12);
    if(!first || first>last)first=std::max(0,last-14);
    best.release=std::clamp(.002*(last-first)/.72,.018,.16);
    best.hold=std::clamp(.002*last-.82*best.release,.027,.46);
    best.edge=3700;
    // Only add a narrow beater transient that dies away immediately.
    // A sustained upper note belongs to a different part.
    double maximum=0,total=0;
    for(int k=22;k<=120;++k)
    {
        const auto angle=tau*k/256.;
        const auto x=std::cos(angle),y=std::sin(angle);
        double c=1,s=0,u=0,v=0,w=0,z=0,mass=0;
        for(int i=0;i<192;++i)
        {
            const auto window=std::min({1.,i*.0625,(192.-i)/40.});
            const auto a=window*pcm.mid[size_t(at+i)],b=window*pcm.mid[size_t(at+i+416)];
            u+=a*c;v+=a*s;w+=b*c;z+=b*s;
            const auto next=x*c-y*s;
            s=s*x+c*y;c=next;
            mass+=window*std::exp(-149.*i/rate);
        }
        const auto powerHere=u*u+v*v;
        total+=powerHere;
        if(powerHere>maximum && powerHere>9.*(w*w+z*z))
        {
            maximum=powerHere;
            best.click=std::min(75.,395.*std::sqrt(powerHere)/(mass*reference));
            best.edge=double(k)*rate/256.;
        }
    }
    if(maximum<.18*total || best.click<1.5)best.click=0;
    best.hits=1;
    return best;
}

// A rapid pitch fall can look like a tom at the very first downbeat.
// Accept a second simultaneous hit unless several isolated kicks have
// the same waveform, including the transient and the stereo difference.
inline void checkUnisons(const Signal& pcm,Line& drums)
{
    if(drums.notes.size()<5)return;
    std::vector<int> single,unison;
    int other=-200;
    for(size_t i=0;i<drums.notes.size();++i)
    {
        const auto& hit=drums.notes[i];
        if(hit.key!=0){other=hit.start;continue;}
        const auto next=i+1<drums.notes.size()?drums.notes[i+1].start:hit.start+999;
        if(hit.start-other>100 && next-hit.start>159)
        {
            if(single.size()<12)single.push_back(hit.start*16);
        }
        else if(hit.start-other<=16 || next-hit.start<=16)unison.push_back(hit.start);
    }
    if(single.size()<3 || unison.empty() || unison.size()*3>drums.notes.size())return;
    constexpr int segment=16*153;
    auto same=[&](int a,int b)
    {
        if(a<0 || b<48 || std::max(a,b+48)+segment>int(pcm.mid.size()))return false;
        double best=0;
        int offset=b;
        for(int j=b-48;j<=b+48;++j)
        {
            double ab=0,bb=0;
            for(int s=1;s<segment;s+=6)
            {
                const float x=pcm.mid[size_t(a+s)],y=pcm.mid[size_t(j+s)];
                ab+=x*y;
                bb+=y*y;
            }
            if(ab<=0)continue;
            const auto score=ab*ab/(bb+1.e-12);
            if(score>best){offset=j;best=score;}
        }
        double aa=0,ab=0,bb=0;
        for(auto* audio:{&pcm.mid,&pcm.side})
        {
            if(audio->empty())continue;
            for(int s=0;s<segment;++s)
            {
                const auto x=(*audio)[size_t(a+s)],y=(*audio)[size_t(offset+s)];
                aa+=x*x;ab+=x*y;bb+=y*y;
            }
        }
        return aa>.0001 && ab>0 && ab*ab>.9975*aa*bb;
    };
    std::erase_if(unison,[&](int at){
        int matches=0;
        for(auto candidate:single)
            if(same(at*16,candidate) && ++matches==3)return false;
        return true;
    });
    if(unison.empty())return;
    drums.excluded+=int(std::erase_if(drums.notes,[&](const Played& e){
        if(e.key==0)return false;
        const auto i=std::lower_bound(unison.begin(),unison.end(),e.start-16);
        return i!=unison.end() && *i<=e.start+16;
    }));
}

inline Body analyse(const Signal& pcm,const Line& drums)
{
    if(!drums.drums || drums.notes.empty())return {};
    std::vector<int> starts;
    for(auto& e:drums.notes)
        if(e.key==0 && (starts.empty() || e.start>starts.back()+96))starts.push_back(e.start);
    if(starts.empty())return {};
    const auto n=std::min<size_t>(16,starts.size());
    std::vector<Body> candidates;
    for(size_t j=0;j<n;++j)
    {
        const auto i=j*starts.size()/n;
        const int ms=i+1<starts.size()?starts[i+1]-starts[i]:550;
        auto result=inspect(pcm,starts[i]*16,ms*16);
        if(result)candidates.push_back(result);
    }
    if(candidates.empty() || candidates.size()<.47*n)return {};
    auto median=[&](auto member)
    {
        std::vector<double> v;
        for(auto& b:candidates)v.push_back(b.*member);
        std::sort(v.begin(),v.end());
        return .5*(v[v.size()/2]+v[(v.size()-1)/2]);
    };
    const auto root=median(&Body::root),drop=median(&Body::drop),fall=median(&Body::fall);
    std::erase_if(candidates,[&](auto& b){
        return std::abs(b.root-root)>std::max(4.,.145*root) || std::abs(b.drop-drop)>.31*drop ||
               std::abs(b.fall-fall)>.35*fall;
    });
    if(candidates.empty() || candidates.size()<.42*n)return {};
    auto result=candidates.front();
    result.root=median(&Body::root);result.drop=median(&Body::drop);result.fall=median(&Body::fall);
    result.hold=median(&Body::hold);result.release=median(&Body::release);
    result.decay=median(&Body::decay);result.error=median(&Body::error);
    result.click=median(&Body::click);result.edge=median(&Body::edge);
    result.hits=int(candidates.size());
    if((n<3 && result.error>.009) || result.error>.032)return {};
    return result;
}
} // namespace aims::rebuild::performance::sweep
