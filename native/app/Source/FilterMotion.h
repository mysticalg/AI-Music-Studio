// Estimate a moving resonant low pass from an exposed synth. Compare
// amplitudes at equal harmonic numbers so the same cutoff can stay in place
// while the MIDI pitch changes. Every proposed curve is subsequently
// auditioned through the real instrument in RenderMatch.
#pragma once
#include "HarmonicFit.h"
#include "PartialContours.h"

namespace aims::rebuild::performance::sweepFit
{
struct Shape
{
    static constexpr int bins=26;
    std::array<float,bins> level{};
    int count=0;
    float norm=0;
    explicit Shape(const Response& frame,float pitch)
    {
        const int available=std::min(bins,int(std::exp2((94.8f-pitch)/12.f)));
        const float rms=overtones::rms(frame);
        for(int i=0;i<available;++i)
        {
            const auto n=float(i+1);
            const auto p=pitch+12.f*std::log2(n);
            const auto v=std::sqrt(overtones::energy(frame,p));
            // The low end may have a separate sub oscillator. The higher
            // partials carry more information about resonant movement.
            const auto weight=std::min(2.8f,std::sqrt(n))*(i?.96f:.72f);
            const float amp=weight*std::max(0.f,v-.008f*rms);
            level[size_t(i)]=std::sqrt(amp);
            norm+=amp;
        }
        count=available;
        norm=std::sqrt(norm);
    }
};
struct Model
{
    static constexpr int frequencies=40;
    struct ResponseShape
    {
        std::array<float,Shape::bins> level{},norm{};
        float ratio=1,q=1;
    };
    std::array<std::array<ResponseShape,4>,frequencies> states{};
    explicit Model(float rolloff)
    {
        for(size_t f=0;f<states.size();++f)
        {
            size_t j=0;
            for(float q:{.87f,1.88f,3.86f,6.9f})
            {
                auto& model=states[f][j++];
                model.ratio=1.26f*std::exp2(float(f)/7.5f);
                model.q=q;
                float sum=0;
                for(int k=0;k<Shape::bins;++k)
                {
                    const float n=float(k+1);
                    const float r=n/model.ratio,a=1.f-r*r;
                    const auto weight=std::min(2.8f,std::sqrt(n))*(k?.96f:.72f);
                    const auto v=weight*std::pow(n,-rolloff)/std::sqrt(a*a+r*r/(q*q));
                    sum+=v;
                    model.level[size_t(k)]=std::sqrt(v);
                    model.norm[size_t(k)]=1.f/std::sqrt(sum);
                }
            }
        }
    }
    struct Point {int ms;float cutoff,q;};
    Point solve(const Response& frame,int key,int ms,const Point* previous) const
    {
        const auto hz=440.f*std::exp2((key-69)/12.f);
        Shape input(frame,12.f*std::log2(hz/31.25f));
        Point found{ms,0,0};
        if(input.count<6 || input.norm<1.e-6f)return found;
        float best=0;
        for(auto& row:states)
        {
            const auto cutoff=row.front().ratio*hz;
            if(cutoff>7100.f)break;
            const auto cost=previous?.009f*std::min(2.5f,std::abs(std::log2(cutoff/previous->cutoff))):0.f;
            for(auto& model:row)
            {
                float cross=0;
                for(int i=0;i<input.count;++i)cross+=model.level[size_t(i)]*input.level[size_t(i)];
                const auto agreement=cross*model.norm[size_t(input.count-1)]/input.norm;
                const auto score=agreement-cost-.00045f*model.q-
                    (previous?.00058f*std::abs(model.q-previous->q):0.f);
                if(score>best)
                {
                    best=score;
                    found={ms,cutoff,model.q};
                }
            }
        }
        if(best<.71f)return {ms,0,0};
        return found;
    }
};

inline overtones::Fit infer(const Line& line,const Analysis& a,float rolloff)
{
    overtones::Fit result;
    if(line.notes.size()<4 || line.notes.size()>3900 || !line.motion.empty() ||
       a.spectrum.empty() || !pitch::expressive(line))return result;
    const Model bank(rolloff);
    const auto stride=std::max(1,int(a.spectrum.size()/9000));
    Line::Curve cutoff,resonance;
    size_t covered=0;
    for(const auto& n:line.notes)
    {
        if(n.key>75 || n.end<n.start+51 || n.slide)continue;
        const auto first=(n.start+23)/20;
        const auto end=std::min((n.end+6)/20,int(a.spectrum.size()));
        std::vector<Model::Point> trace;
        for(int t=first;t<end;t+=stride)
        {
            const auto& f=a.spectrum[size_t(t)];
            if(overtones::rms(f)<n.level*.097f)continue;
            auto value=bank.solve(f,n.key,t*20,trace.empty()?nullptr:&trace.back());
            if(value.cutoff>0)trace.push_back(value);
        }
        if(trace.empty())continue;
        ++covered;
        const auto emit=[&](int ms,float hz,float q)
        {
            if(!cutoff.empty() && ms<=cutoff.back().first)return;
            cutoff.emplace_back(ms,std::clamp((hz-20.f)/199.8f,.15f,95.f));
            resonance.emplace_back(ms,std::clamp((q-.1f)/.099f,.01f,88.f));
        };
        if(!cutoff.empty() && cutoff.back().first<n.start-24)
        {
            cutoff.emplace_back(n.start-24,cutoff.back().second);
            resonance.emplace_back(n.start-24,resonance.back().second);
        }
        emit(std::max(0,n.start-4),trace.front().cutoff,trace.front().q);
        for(size_t j=0;j<trace.size();++j)
        {
            auto& p=trace[j];
            auto& prev=trace[j?j-1:0];
            auto& next=trace[std::min(trace.size()-1,j+1)];
            emit(p.ms,.74f*p.cutoff+.13f*(prev.cutoff+next.cutoff),
                 .58f*p.q+.21f*(prev.q+next.q));
        }
    }
    if(covered<4 || covered*2<line.notes.size() || cutoff.size()<8)return result;
    partials::thin(cutoff,.127f);
    partials::thin(resonance,2.4f);
    result.params={{"Filter Balance",0.f},{"Filter Type",0.f},{"Filter Env Amount",0.f},
                   {"Cutoff",cutoff.front().second},{"Resonance",resonance.front().second}};
    result.motion["Cutoff"]=std::move(cutoff);
    result.motion["Resonance"]=std::move(resonance);
    return result;
}

template<class Target>
double distance(const Target& ref,const std::vector<Response>& frames)
{
    if(frames.size()!=ref.target.size())return 1;
    double error=0,total=0;
    auto centre=[](const Response& frame)
    {
        double mass=0,frequency=0,upper=0;
        for(int i=2;i<bands;++i)
        {
            const auto amp=frame.energy[size_t(i)];
            const auto power=amp*amp;
            frequency+=power*i;
            if(i>=7)upper+=power;
            mass+=power;
        }
        return std::pair{frequency/(mass+1.e-14),std::sqrt(upper/(mass+1.e-14))};
    };
    for(size_t i=0;i<frames.size();++i)
    {
        const auto weight=ref.weights[i]*overtones::rms(ref.target[i]);
        const auto [f,h]=centre(ref.target[i]);
        const auto [g,k]=centre(frames[i]);
        error+=weight*(std::min(3.5,std::abs(f-g))*.16+std::abs(h-k));
        total+=weight;
    }
    return error/(total+1.e-12);
}

// Compare the attack, body and release of each hit after factoring out
// per-note velocity. A smooth envelope can match the average note level
// while missing almost all of the articulation in a bass sequence.
template<class Segments>
double articulation(const Line& part,const Segments& segments,
                    const std::vector<float>& source,const std::vector<float>& heard)
{
    if(source.empty() || heard.empty())return 0;
    int offset=0;
    double loss=0,weight=0;
    for(auto& segment:segments)
    {
        const int start=segment.start*20,stop=start+segment.frames*20;
        for(size_t j=0;j<part.notes.size();++j)
        {
            const auto& e=part.notes[j];
            const int next=j+1<part.notes.size()?part.notes[j+1].start:e.end+48;
            const auto end=std::min({next,e.start+290,stop,int(source.size())});
            if(e.start<start || end-e.start<56)continue;
            double a=1.e-12,b=1.e-12,cross=0;
            for(int t=e.start;t<end;t+=5)
            {
                const int q=t-start+offset;
                if(q>=int(heard.size()))break;
                const double x=source[size_t(t)],y=heard[size_t(q)];
                a+=x*x;b+=y*y;cross+=x*y;
            }
            const auto importance=std::sqrt(a);
            loss+=importance*(1.-cross/std::sqrt(a*b));
            weight+=importance;
        }
        offset+=20*segment.frames;
    }
    return loss/(weight+1.e-10);
}

} // namespace aims::rebuild::performance::sweepFit
