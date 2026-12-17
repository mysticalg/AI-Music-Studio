#pragma once

#include "PerformanceAnalysis.h"
#include "AnalysisKernels.h"
#include "SeatWeights.h"
#include <algorithm>
#include <cmath>

// A narrow-band stereo mask can leave an overtone in a neighbour's
// signal. Decode attack and hold evidence in the unmasked field as well.
// Predict each position independently so a unison can belong to both.
namespace aims::rebuild::performance::seats
{
using kernels::Layer;
namespace w=seatWeights;
struct Band
{
    float level=0,pan=0,phase=0;
};
struct View
{
    std::array<Band,108> notes{};
    float peak=0;
};
using Scene=std::array<View,2>;
using Sample=std::array<float,16>;
using Unit=std::array<float,48>;
using Row=std::array<Unit,108>;

inline Sample features(const Scene& scene,const std::array<float,2>& top,size_t key,float pan)
{
    Sample x;
    for(size_t d=0;d<2;++d)
    {
        const auto& v=scene[d].notes[key];
        const auto y=std::log1p(v.level*160.f/(top[d]+1.e-7f))*.197f;
        const auto dx=v.pan-pan;
        const auto distance=std::sqrt(dx*dx+v.phase*v.phase);
        const auto support=1.f/(1.f+distance*16.f);
        auto* a=x.data()+7*d;
        a[0]=y;
        a[1]=dx/(.04f+distance);
        a[2]=v.phase/(.04f+distance);
        a[3]=support;
        a[4]=1.f/(1.f+distance*155.f);
        a[5]=y*support;
        a[6]=y/(1.f+distance*190.f);
    }
    x[14]=float(key)/107.f;
    x[15]=pan;
    return x;
}

inline void add(Unit& sum,const Unit& value)
{
    for(size_t i=0;i<sum.size();++i)sum[i]+=value[i];
}
using Chord=std::array<std::array<float,8>,108>;
template<size_t N,size_t L>
void feed(std::array<float,N>& x,const Unit& local,const Chord& others,int key,const int(&offset)[L])
{
    static_assert(N>=48+8*L);
    std::copy(local.begin(),local.end(),x.begin());
    for(size_t j=0;j<L;++j)
    {
        const auto k=size_t(key+offset[j]);
        if(k<others.size())std::copy(others[k].begin(),others[k].end(),x.begin()+48+8*j);
    }
}

inline void run(const std::vector<Scene>& input,int from,int until,int begin,
                AnalysisWorkers& workers,SpatialEvidence& part)
{
    static const Layer pulse(w::pulse,w::pulseUnit);
    static const Layer retain(w::retain,w::retainUnit);
    static const Layer octaves(w::octaves,w::octavesUnit);
    static const Layer quick(w::quick,w::quickUnit);
    static const Layer strike(w::strike,w::strikeUnit);
    static const Layer chord(w::chord,w::chordUnit);
    static const Layer room(w::room,w::roomUnit);
    static const Layer agree(w::agree,w::agreeUnit);
    static const Layer hold(w::hold,w::holdUnit);
    static const Layer gate(w::gate,w::gateUnit);
    static const Layer compare(w::compare,w::compareUnit);
    static const Layer pitch(w::pitch,w::pitchUnit);
    static const Layer beat(w::beat,w::beatUnit);
    static const Layer flow(w::flow,w::flowUnit);
    static const Layer finish(w::prediction,w::predictionUnit);
    static constexpr int wide[]{-36,-31,-28,-24,-19,-12,-7,-1,0,1,7,12,19,24,28,31,36,40,43,48};
    static constexpr int narrow[]{-24,-19,-12,-7,-1,1,7,12,19,24};
    const int n=int(input.size());
    std::vector<Row> a(input.size()),b(input.size());
    workers.each(n,[&](int t)
    {
        std::array<float,2> top{1.e-8f,1.e-8f};
        for(int k=std::max(0,t-4);k<=std::min(t+4,n-1);++k)
            for(size_t j=0;j<2;++j)top[j]=std::max(top[j],input[size_t(k)][j].peak);
        std::array<Sample,112> padded{};
        for(int k=0;k<108;++k)padded[size_t(k)+2]=features(input[size_t(t)],top,size_t(k),part.pan);
        auto& row=a[size_t(t)];
        Chord summary;
        for(size_t k=0;k<108;++k)
        {
            std::array<float,80> x;
            for(size_t j=0;j<5;++j)
                std::copy_n(padded[k+j].data(),16,x.data()+16*j);
            row[k]=pulse(x);
            summary[k]=retain(row[k]);
        }
        for(size_t k=0;k<108;++k)
        {
            std::array<float,208> x{};
            feed(x,row[k],summary,int(k),wide);
            row[k]=octaves(x);
        }
    });
    auto time=[&](int d,const auto& layer)
    {
        workers.each(n,[&](int t)
        {
            for(size_t k=0;k<108;++k)
            {
                std::array<float,144> x{};
                if(t>=d)std::copy_n(a[size_t(t-d)][k].data(),48,x.data());
                std::copy_n(a[size_t(t)][k].data(),48,x.data()+48);
                if(t+d<n)std::copy_n(a[size_t(t+d)][k].data(),48,x.data()+96);
                auto& y=b[size_t(t)][k];
                y=a[size_t(t)][k];
                add(y,layer(x));
            }
        });
        a.swap(b);
    };
    time(1,quick);
    time(2,strike);
    workers.each(n,[&](int t)
    {
        auto& row=a[size_t(t)];
        Chord summary;
        std::array<float,32> q{};
        for(size_t k=0;k<108;++k)
        {
            summary[k]=chord(row[k]);
            const auto r=room(row[k]);
            for(size_t i=0;i<16;++i)
            {
                q[i]+=r[i];
                q[i+16]=std::max(q[i+16],r[i]);
            }
        }
        for(size_t i=0;i<16;++i)q[i]/=108.f;
        for(size_t k=0;k<108;++k)
        {
            std::array<float,160> x{};
            feed(x,row[k],summary,int(k),narrow);
            std::copy(q.begin(),q.end(),x.begin()+128);
            add(row[k],agree(x));
        }
    });
    time(4,hold);
    time(7,gate);
    workers.each(n,[&](int t)
    {
        auto& row=a[size_t(t)];
        Chord summary;
        for(size_t k=0;k<108;++k)summary[k]=compare(row[k]);
        for(size_t k=0;k<108;++k)
        {
            std::array<float,208> x{};
            feed(x,row[k],summary,int(k),wide);
            add(row[k],pitch(x));
        }
    });
    time(1,beat);
    time(12,flow);
    workers.each(until-from,[&](int j)
    {
        const auto prob=[](float v)
        {
            return std::uint8_t(.5f+255.f/(1.f+std::exp(std::clamp(-v,-22.f,22.f))));
        };
        for(size_t k=0;k<108;++k)
        {
            const auto logits=finish(a[size_t(j+from-begin)][k],true);
            part.frames[size_t(j+from)][k]={prob(logits[0]),prob(logits[1]),prob(logits[2]),prob(logits[3])};
        }
    });
}
} // namespace aims::rebuild::performance::seats
