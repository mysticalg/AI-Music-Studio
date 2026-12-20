#pragma once

#include "InstrumentMatch.h"
#include <algorithm>
#include <cmath>
#include <numbers>
#include <vector>

namespace aims::rebuild::performance::pitch
{
struct Reading
{
    int key=0;
    float offset=0,reliability=0;
};

// A single pitch lane affects every live key. Limit it to monophonic
// passages. A bass slide or a bent wind note must not retune a chord.
inline bool expressive(const Line& line)
{
    if(line.drums || line.notes.empty())return false;
    if(!(isBass(line.family) || isWind(line.family) || line.family==lead || line.family==violin ||
         line.family==strings || line.family==mallets || line.family==guitar ||
         line.family==virus || line.family==choir || line.stem=="vocals"))return false;
    size_t collisions=0;
    int stop=0;
    for(auto& note:line.notes)
    {
        if(note.start+48<stop)++collisions;
        stop=std::max(stop,note.end);
    }
    return collisions*12<=line.notes.size();
}

// Instantaneous frequency by the time derivative of a Hann window.
// Estimate a small deviation around a known key, with a phase-coherent
// second and third partial to follow a weak or missing fundamental.
template<int N>
inline Reading harmonicPitch(const Signal& pcm,int at,int key)
{
    const double hz=440.*std::exp2((key-69)/12.);
    // With several coherent harmonics the high notes permit shorter
    // frames, resolving the first breath or bow motion instead of
    // averaging it into the sustained part.
    const int half=N==3 ? std::clamp(int(5.5*rate/hz),348,1536)
                        : std::clamp(int(4.35*rate/hz),204,1356);
    const auto first=std::max(-half,-at);
    const auto last=std::min(half,int(pcm.mid.size())-at-1);
    if(last-first<half)return {};
    constexpr double tau=std::numbers::pi*2;
    const auto delta=std::numbers::pi/half;
    const auto dw=std::cos(delta),sw=std::sin(delta);
    const auto omega=hz*tau/rate;
    const auto step=std::cos(omega),phase=std::sin(omega);
    double u=std::cos(delta*first),v=std::sin(delta*first);
    double x=1,y=0;
    struct Sum {double c=0,s=0,dc=0,ds=0;};
    Sum harmonics[N]{};
    double energy=0,total=0;
    for(int i=first;i<=last;++i)
    {
        const auto sample=pcm.mid[size_t(at+i)];
        const double weight=(1.+u)*.5;
        const double amplitude=sample*weight;
        const double derivative=-sample*v*.5*delta;
        total+=weight;
        energy+=amplitude*sample;
        double a=x,b=y;
        for(auto& h:harmonics)
        {
            h.c+=a*amplitude;h.s+=b*amplitude;
            h.dc+=a*derivative;h.ds+=b*derivative;
            const auto q=a*x-b*y;
            b=a*y+b*x;a=q;
        }
        const auto xx=x*step-y*phase;
        y=x*phase+y*step;x=xx;
        const auto uu=u*dw-v*sw;
        v=u*sw+v*dw;u=uu;
    }
    if(energy/total<1.e-10)return {};
    float scores[N]{},shifts[N]{};
    for(int i=0;i<N && (i+1)*hz<rate*.445;++i)
    {
        const auto h=harmonics[i];
        const auto magnitude=h.c*h.c+h.s*h.s;
        const auto confidence=2.*magnitude/(energy*total);
        if(confidence<.018)continue;
        // We accumulate +sin here, so a rising frequency gives positive
        // derivative quadrature (the opposite of the -sin FFT convention).
        const auto ratio=1.+(h.c*h.ds-h.s*h.dc)/(magnitude*(i+1)*omega);
        if(ratio<.925 || ratio>1.081)continue;
        shifts[i]=float(12.*std::log2(ratio));
        scores[i]=float(confidence/(1.+.15*i));
    }
    const auto best=int(std::max_element(scores,scores+N)-scores);
    float sum=0,mass=0;
    for(int j=0;j<N;++j)
    {
        const auto d=shifts[best]-shifts[j];
        const auto w=scores[j]/(1.f+(N==3?42.f:370.f)*d*d);
        mass+=w;sum+=shifts[j]*w;
    }
    return {key,sum/(mass+1.e-9f),std::clamp(mass,0.f,1.f)};
}

inline Reading measure(const Signal& pcm,int at,int key)
{
    return harmonicPitch<3>(pcm,at,key);
}

// Around a long pitch bend the true fundamental can cross several MIDI
// keys. Follow it without moving to a stronger partial in another octave.
inline Reading follow(const Signal& pcm,int sample,int root,int middle,int width)
{
    Reading best{};
    for(int i=middle-width;i<=middle+width;++i)
    {
        const auto p=measure(pcm,sample,i);
        if(p.reliability>best.reliability)
            best={root,p.offset+(i-root),p.reliability};
    }
    return best;
}

inline bool slides(const Signal& pcm,const Played& a,const Played& b)
{
    const float delta=float(b.key-a.key);
    if(delta==0 || std::abs(delta)>3 || b.start>a.end+147 || b.start<a.end-130 ||
       b.start<a.start+36 || b.end-b.start<33)return false;
    // Two clean, overlapping hammer attacks can produce a continuous
    // pitch trace where their resonances cross. Keep the second trigger.
    if(b.onset>.82f && b.confidence>.90f && a.confidence>.88f &&
       b.start<a.end+10 && b.end>b.start+110 && !a.slide &&
       std::max(a.family[piano]+a.family[electricPiano],b.family[piano]+b.family[electricPiano])>.32f)
        return false;
    const int join=(b.start+a.end)/2;
    const int centre=(a.key+b.key)/2;
    constexpr int n=27;
    float curve[n]{};
    bool known[n]{};
    float low=1.e9f,high=0;
    for(int i=0;i<n;++i)
    {
        const int time=join+8*(i-n/2);
        if(time<a.start+13 || time>=b.end-13)continue;
        const int t=time*16;
        const auto reading=follow(pcm,t,a.key,centre,std::abs(delta)>1?2:1);
        if(reading.reliability>=.13f)
        {
            known[i]=true;
            curve[i]=reading.offset/delta;
        }
        float level=0;
        for(int j=std::max(0,t-176);j<std::min(t+176,int(pcm.mid.size()));++j)
            level+=pcm.mid[size_t(j)]*pcm.mid[size_t(j)];
        if(std::abs(i-n/2)<=8)
        {
            high=std::max(high,level);
            low=std::min(low,level);
        }
    }
    float far=0,nearby=0,inside=0,span=0;
    float past=0,step=0,best=0,minValue=1.e9f;
    int previous=-1,count=0;
    for(int i=0;i<n;++i)
    {
        if(!known[i])continue;
        auto y=curve[i];
        if(i && i+1<n && known[i-1] && known[i+1])
            y=std::clamp(y,std::min(curve[i-1],curve[i+1]),std::max(curve[i-1],curve[i+1]));
        if(previous>=0)
        {
            if(previous+1==i)step=std::max(step,std::abs(y-past));
            span+=std::abs(y-past);
        }
        ++count;
        past=y;previous=i;
        if(y>.18f && y<.82f)inside+=1.f;
        if(y<.52f && i<n/2)far+=1.f;
        if(y>.41f && i>n/2)nearby+=1.f;
        best=std::max(best,y-minValue);
        minValue=std::min(y,minValue);
    }
    // A new attack has an amplitude discontinuity, gap or abrupt jump in
    // pitch. Leave separate semitone runs and repeated notes editable.
    return count>=7 && far>=1 && low>.065f*high && span<3.15f && best>.148f &&
        ((nearby>=1 && inside>=3 && step<.313f) ||
         (nearby>=1 && inside>=4 && step<.43f) ||
         (nearby>=1 && inside>=7 && step<.69f && best>1.25f) ||
         (inside>=8 && step<.141f && span<1.2f) ||
         (nearby>=4 && inside>=5 && best>1.21f && step<.78f && a.slide));
}

// If the detector temporarily locked on a bright string harmonic during
// a bend, the lower partial still has to be present through the gap.
inline bool continuous(const Signal& pcm,const Played& a,const Played& b)
{
    if(a.key!=b.key || b.start-a.end>490 || b.start-a.end<24)return false;
    int good=0,total=0;
    for(int i=a.end;i<=b.start;i+=14)
    {
        const auto r=measure(pcm,i*16,a.key);
        if(r.reliability>.126f && std::abs(r.offset)<.78f)++good;
        ++total;
    }
    return good*5>=total*4;
}

inline void connect(std::vector<Played>& notes,const Signal& pcm)
{
    if(notes.size()<2)return;
    size_t overlaps=0;
    int stop=0,key=0;
    for(const auto& e:notes)
    {
        if(e.start<stop-75 && std::abs(e.key-key)>1)++overlaps;
        if(e.end>stop){stop=e.end;key=e.key;}
    }
    if(overlaps*10>notes.size())return;
    size_t pos=0;
    int previousKey=notes.front().key;
    const auto retain=[](Played& root,const Played& note)
    {
        const auto append=[&](const Played& e){
            root.crossings.push_back({e.key,e.start,e.end,e.onset,e.confidence,e.clarity});
        };
        if(root.crossings.empty())append(root);
        append(note);
    };
    for(size_t j=1;j<notes.size();++j)
    {
        auto& head=notes[pos];
        auto next=notes[j];
        // On a bend, a brief detection of the nearest semitone may lie
        // wholly inside the longer note. Never collapse a different
        // stereo position or a clearly articulated second attack.
        if(std::abs(next.key-previousKey)==1 && next.end<=head.end+22 &&
           next.start<head.end-85 && next.end-next.start<head.end-head.start &&
           std::abs(next.pan-head.pan)<.16f && (head.slide || next.onset<.70f) &&
           (next.start>head.start+65 || next.end+68<head.end))
            continue;
        if(j+1<notes.size())
        {
            auto last=head;
            last.key=previousKey;
            const auto& after=notes[j+1];
            if(next.key>=previousKey+18 && continuous(pcm,last,after))
            {
                retain(head,after);
                ++j;
                head.slide=true;
                head.end=after.end;
                continue;
            }
            if(next.end-next.start<=92 && std::abs(next.key-previousKey)==1 &&
               next.key-previousKey==after.key-next.key && after.start-next.end<=40)
            {
                auto across=after;
                across.start=(next.start+after.start)/2;
                if(slides(pcm,last,across))
                {
                    retain(head,next);
                    retain(head,after);
                    head.end=after.end;
                    head.slide=true;
                    previousKey=after.key;
                    ++j;
                    continue;
                }
            }
        }
        bool glide=false;
        if(std::abs(next.key-head.key)<=3 && previousKey!=next.key)
        {
            auto last=head;
            last.key=previousKey;
            glide=slides(pcm,last,next);
        }
        previousKey=next.key;
        if(glide)
        {
            retain(head,next);
            head.slide=true;
            head.end=std::max(head.end,next.end);
            head.confidence=std::max(head.confidence,next.confidence);
        }
        else
        {
            ++pos;
            if(pos!=j)notes[pos]=next;
        }
    }
    notes.resize(pos+1);
}

inline void collect(std::vector<Reading>& out,const Signal& audio,const Line& part,
                    int base,int start,int count,bool source=false)
{
    size_t next=0;
    while(next<part.notes.size() && part.notes[next].end<=start*20)++next;
    for(int i=0;i<count;++i)
    {
        const int t=(i+start)*20;
        while(next<part.notes.size() && t>=part.notes[next].end)++next;
        if(next>=part.notes.size() || part.notes[next].start>t)continue;
        const auto& n=part.notes[next];
        if(n.confidence<.49f || n.end-n.start<99 || t-n.start<23 || n.end-t<22)continue;
        if(next+1<part.notes.size() && part.notes[next+1].start<t+16)continue;
        int expected=n.key;
        if(source && n.slide)
            for(const auto& p:n.crossings)
            {
                if(p.start>t)break;
                expected=p.key;
            }
        out[size_t(base+i)]=source && n.slide?follow(audio,(base+i)*hop,n.key,expected,2):measure(audio,(base+i)*hop,n.key);
    }
}

inline float median(std::vector<float>& values)
{
    if(values.empty())return 0.f;
    const auto middle=values.begin()+values.size()/2;
    std::nth_element(values.begin(),middle,values.end());
    return *middle;
}

// A wind or string player may approach the note from just a few cents below it.
// A threshold for wheel bends would turn those inflections into
// level, equal-tempered notes. Follow one clearly exposed performance
// with its own finer pitch contour. Keep chords and slides on the
// existing path, which understands keys crossed during a wide bend.
inline std::vector<float> inflections(const Signal& pcm,const Line& part)
{
    if(!expressive(part) ||
       !(isWind(part.family) || part.family==violin || part.family==strings))return {};
    int stop=0;
    for(const auto& note:part.notes)
    {
        if(note.slide || note.start+48<stop)return {};
        stop=note.end;
    }
    const int size=int((pcm.mid.size()+hop-1)/hop);
    std::vector<float> result(size_t(size)*2);
    int potential=0,sure=0,expressed=0;
    struct Point { int at; float move,weight; };
    std::vector<Point> curve;
    for(size_t i=0;i<part.notes.size();++i)
    {
        const auto& n=part.notes[i];
        const int a=std::clamp((n.start+5)/10,0,2*size);
        const int next=i+1<part.notes.size()?part.notes[i+1].start:n.end;
        const int b=std::clamp((std::min(n.end,next)+5)/10,a,2*size);
        if(b-a<8)continue;
        potential+=b-a;
        if(n.confidence<.42f)continue;
        curve.clear();
        for(int k=a;k<b-1;++k)
        {
            auto s=harmonicPitch<7>(pcm,k*(hop/2),n.key);
            if(s.reliability<.16f || std::abs(s.offset)>.68f)continue;
            curve.push_back({k,s.offset,s.reliability});
        }
        // A noisy consonant or the previous note's tail can briefly
        // pull the first or last estimate towards a different partial.
        if(curve.size()>3)
        {
            auto limit=[](Point& head,const Point& body,const Point& after)
            {
                const auto width=.055f+1.5f*std::abs(body.move-after.move);
                head.move=std::clamp(head.move,body.move-width,body.move+width);
            };
            limit(curve[0],curve[1],curve[2]);
            limit(curve.back(),curve[curve.size()-2],curve[curve.size()-3]);
        }
        if(curve.size()<4 || int(curve.size())*2<b-a)continue;
        sure+=int(curve.size());
        int last=a-1;
        float former=0;
        for(size_t j=0;j<curve.size();++j)
        {
            const auto& p=curve[j];
            auto v=p.move;
            float sum=0,mass=0;
            if(j && j+1<curve.size())
            {
                const auto l=curve[j-1].move,r=curve[j+1].move;
                v=std::clamp(v,std::min(l,r)-.020f,std::max(l,r)+.020f);
            }
            for(size_t h=j?j-1:0;h<=j+1 && h<curve.size();++h)
            {
                if(std::abs(curve[h].at-p.at)>2)continue;
                const auto w=curve[h].weight*(j==h?5.f:1.f);
                sum+=w*(j==h?v:curve[h].move);mass+=w;
            }
            v=sum/mass;
            if(!j)
            {
                former=v;
                if(a>0 && (!i || part.notes[i-1].end<=a*10-16))
                    result[size_t(a-1)]=v;
            }
            if(std::abs(v)>.014f)++expressed;
            for(int k=last+1;k<=p.at;++k)
                result[size_t(k)]=former+(v-former)*float(k-last)/(p.at-last);
            former=v;
            last=p.at;
        }
        for(int k=last+1;k<b;++k)result[size_t(k)]=former;
    }
    if(sure<12 || sure*3<potential*2 || expressed<std::max(4,sure/18))return {};
    return result;
}

template<class Segments>
std::vector<float> correction(const Signal& pcm,const Line& part,
                              const std::vector<Reading>& trial,const Segments& selection)
{
    if(trial.empty())return {};
    const int size=int((pcm.mid.size()+hop-1)/hop);
    std::vector<Reading> source(static_cast<size_t>(size)),rendered(static_cast<size_t>(size));
    collect(source,pcm,part,0,0,size,true);
    size_t from=0;
    std::array<std::vector<float>,128> perKey;
    for(auto region:selection)
    {
        for(int j=0;j<region.frames;++j)
        {
            auto& out=rendered[size_t(region.start+j)];
            out=trial[from++];
            if(out.reliability>.22f)perKey[size_t(out.key)].push_back(out.offset);
        }
    }
    std::array<float,128> bias{};
    for(size_t i=0;i<bias.size();++i)
        if(perKey[i].size()>=4)bias[i]=std::clamp(median(perKey[i]),-.35f,.35f);
    std::vector<float> points(source.size());
    int count=0,changed=0;
    for(auto& note:part.notes)
    {
        const int a=std::clamp((note.start+10)/20,0,size);
        const int b=std::clamp(note.end/20,a,size);
        if(b-a<5 || note.end-note.start<100)continue;
        float energy=0;
        int first=b,last=-1;
        for(int k=a;k<b;++k)
        {
            auto z=source[size_t(k)];
            if(z.key!=note.key || z.reliability<.13f)continue;
            float sum=0,mass=0;
            for(int j=std::max(a,k-1);j<=std::min(b-1,k+1);++j)
            {
                const auto s=source[size_t(j)],t=rendered[size_t(j)];
                if(s.key!=note.key || s.reliability<.12f)continue;
                const float w=s.reliability*(k==j?2.f:1.f);
                const auto previous=t.key==s.key && t.reliability>.12f?t.offset:bias[size_t(s.key)];
                sum+=w*(s.offset-previous);mass+=w;
            }
            const float limit=note.slide?3.42f:1.22f;
            const float value=std::clamp(sum/std::max(1.e-6f,mass),-limit,limit);
            if(last>=0 && k-last<=3 && std::abs(value-points[size_t(last)])>.73f)continue;
            if(last>=0)
                for(int j=last+1;j<k;++j)
                    points[size_t(j)]=points[size_t(last)]+(value-points[size_t(last)])*float(j-last)/(k-last);
            points[size_t(k)]=value;
            first=std::min(first,k);last=k;
            energy+=value*value;
            ++count;
            if(std::abs(value)>.07f)++changed;
        }
        if(last-first<2 || energy<.0028f*(last-first+1))
        {
            std::fill(points.begin()+a,points.begin()+b,0.f);
            continue;
        }
        for(int j=a;j<first;++j)points[size_t(j)]=points[size_t(first)];
        for(int j=last+1;j<b;++j)points[size_t(j)]=points[size_t(last)];
    }
    if(count<5 || changed<std::max(3,count/20))return {};
    return points;
}
// A long synth sweep can pass through several base notes. Test for a
// shared slow modulation by fitting only the motion *within* notes.
// Each note has its own unknown integer offset, eliminated by centring
// each trial sinusoid separately. Require agreement across many notes.
template<class Edges>
inline std::vector<int> modulation(const Edges& edges,const std::vector<float>& points)
{
    constexpr double tau=std::numbers::pi*2;
    const double span=.02*(edges.back().b-edges.front().a);
    if(edges.size()<6 || span<3. || span>50.)return {};
    int audible=0;
    double ss=0;
    for(const auto& z:edges)
        if(z.reliable)
            for(int i=z.a;i<z.b;++i)
            {
                const double e=points[size_t(i)]-z.mean;
                ss+=e*e;
                ++audible;
            }
    if(audible<125 || ss<.013*audible)return {};
    double best=0;
    std::vector<int> shifts;
    std::vector<double> means(edges.size());
    for(double f=std::max(.076,.85/span);f<1.38;f+=.047/span)
    {
        const double w=tau*f*.02;
        const double c=std::cos(w),s=std::sin(w);
        double xx=0,xy=0,yy=0,xv=0,yv=0;
        for(const auto& z:edges)
        {
            if(!z.reliable)continue;
            double x=std::cos(w*z.a),y=std::sin(w*z.a),mx=0,my=0;
            for(int i=z.a;i<z.b;++i)
            {
                const double v=points[size_t(i)]-z.mean;
                xx+=x*x;xy+=x*y;yy+=y*y;
                xv+=x*v;yv+=y*v;
                mx+=x;my+=y;
                const double a=x*c-y*s;
                y=x*s+y*c;x=a;
            }
            xx-=mx*mx/(z.b-z.a);xy-=mx*my/(z.b-z.a);yy-=my*my/(z.b-z.a);
        }
        const double det=xx*yy-xy*xy;
        if(det<1.e-6)continue;
        const double u=(yy*xv-xy*yv)/det,v=(xx*yv-xy*xv)/det;
        const double fit=(xv*u+yv*v)/ss;
        if(fit<.36 || u*u+v*v<.44 || u*u+v*v>8.5)continue;
        double cost=0;
        for(size_t i=0;i<edges.size();++i)
        {
            const auto& z=edges[i];
            if(!z.reliable)continue;
            const auto phase=w*.5*(z.a+z.b-1);
            const auto scale=std::sin(.5*w*(z.b-z.a))/((z.b-z.a)*std::sin(.5*w));
            const auto d=(u*std::cos(phase)+v*std::sin(phase))*scale-z.mean;
            means[i]=d;
            const auto e=d-std::clamp(std::round(d),-2.,2.);
            cost+=e*e*(z.b-z.a);
        }
        const double score=fit-4.*cost/audible;
        if(cost<.042*audible && score>best)
        {
            shifts.resize(edges.size());
            for(size_t i=0;i<edges.size();++i)shifts[i]=std::clamp(int(std::round(means[i])),-2,2);
            best=score;
        }
    }
    return shifts;
}

// The nearest semitone may alternate as a continuous wheel movement
// crosses key boundaries. Assign a base key and an equal opposite bend
// together. Evaluate adjacent note ends as a continuous pitch controller,
// allowing it to restart at rests. This preserves the sounding pitch.
inline void centreKeys(Line& part,std::vector<float>& points)
{
    if(part.notes.size()<3 || points.empty() || !expressive(part))return;
    // Let the wheel carry a player's tuning and vibrato. Moving the
    // underlying MIDI to centre a synthesizer's continuous LFO is not
    // appropriate for separate acoustic articulations.
    if((part.family==uprightBass || isWind(part.family) || part.family==violin ||
        part.family==strings || part.family==mallets || part.family==choir) &&
       std::none_of(part.notes.begin(),part.notes.end(),[](auto& e){return e.slide;}))return;
    const int size=int(points.size());
    struct Edge
    {
        int a=0,b=0;
        float first=0,last=0,rise=0,fall=0,mean=0;
        bool reliable=false;
        std::array<int,5> previous{};
    };
    std::vector<Edge> edges(part.notes.size());
    int crossings=0;
    for(size_t k=0;k<edges.size();++k)
    {
        const auto& e=part.notes[k];
        auto& z=edges[k];
        z.a=std::clamp((e.start+10)/20,0,size);
        z.b=std::clamp(e.end/20,z.a,size);
        const int n=z.b-z.a;
        if(n<5 || e.key<3 || e.key>124 || (k && edges[k-1].b>z.a) ||
           (k+1<edges.size() && part.notes[k+1].start<e.end-12))continue;
        for(int i=z.a;i<z.b;++i)z.mean+=points[size_t(i)]/n;
        const int span=std::min(n-1,8);
        z.first=points[size_t(z.a)];
        z.last=points[size_t(z.b-1)];
        z.rise=(points[size_t(z.a+span)]-z.first)/std::max(2,span-2);
        z.fall=(z.last-points[size_t(z.b-1-span)])/std::max(2,span-2);
        z.reliable=e.confidence>=.49f;
        if(k && z.reliable && edges[k-1].reliable && z.a-edges[k-1].b<=12 &&
           std::abs(z.first-edges[k-1].last)>.61f)++crossings;
    }
    if(crossings<2)return;
    const auto lfo=modulation(edges,points);
    // A sustained player typically returns to concert pitch at the next
    // attack. Do not carry the end of a long bend into a new wind or
    // string articulation unless a common modulation was measured.
    if(lfo.empty() && std::count_if(part.notes.begin(),part.notes.end(),[](const Played& e){
        return e.slide && e.end-e.start>500;
    })*2>=int(part.notes.size()))return;
    auto square=[](float x){return x*x;};
    std::array<float,5> cost{};
    for(size_t k=0;k<edges.size();++k)
    {
        auto& z=edges[k];
        std::array<float,5> next{};
        for(int i=0;i<5;++i)
        {
            const int shift=i-2;
            const bool anchor=!k || !edges[k-1].reliable || z.a-edges[k-1].b>13;
            const float prior=(lfo.empty()?0.f:1.2f*square(float(shift-lfo[k])))+
                .019f*square(z.mean+shift)+.006f*square(float(shift))
                +(anchor?.46f*square(z.first+shift):0.f);
            next[i]=1.e20f;
            if(!z.reliable && shift)continue;
            // Repeated low notes can have opposite deviations at the
            // attack and release. Do not accumulate these as a wheel
            // sweep across fresh attacks when the note body is centred.
            if(shift && lfo.empty() && isBass(part.family) && !part.notes[k].slide &&
               z.b-z.a<21 && std::abs(z.mean)<.53f)continue;
            for(int j=0;j<5;++j)
            {
                float penalty=0;
                if(!anchor && z.reliable)
                {
                    const auto& p=edges[k-1];
                    const auto gap=float(z.a-p.b+4);
                    const auto slope=std::clamp((z.rise+p.fall)*.5f,-.085f,.085f);
                    const auto error=z.first-p.last+float(i-j)-std::clamp(gap*slope,-.74f,.74f);
                    penalty=std::min(.65f,square(error))*(1.f-.032f*gap);
                }
                if(cost[j]+prior+penalty<next[i])
                {
                    next[i]=cost[j]+prior+penalty;
                    z.previous[i]=j;
                }
            }
        }
        cost=next;
    }
    int choice=int(std::min_element(cost.begin(),cost.end())-cost.begin());
    for(size_t k=edges.size();k-->0;)
    {
        const auto& z=edges[k];
        const auto shift=choice-2;
        part.notes[k].key-=shift;
        if(shift)
            for(int i=z.a;i<z.b;++i)points[size_t(i)]+=float(shift);
        choice=z.previous[choice];
    }
    for(size_t k=1;k<edges.size();++k)
    {
        const auto& p=edges[k-1];
        const auto& z=edges[k];
        if(!p.reliable || !z.reliable || z.a-p.b>9)continue;
        const auto x=points[size_t(p.b-1)],y=points[size_t(z.a)];
        for(int i=p.b;i<z.a;++i)
            points[size_t(i)]=x+(y-x)*float(i-p.b+1)/(z.a-p.b+1);
    }
}

} // namespace aims::rebuild::performance::pitch
