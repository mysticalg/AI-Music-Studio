#pragma once
#include <juce_core/juce_core.h>
#include <algorithm>
#include <cmath>
#include <vector>

// Stored MIDI ticks stay straight. Warping a complete pair of subdivisions
// fixes both boundaries, so late offbeats never move the next downbeat.
struct PerformanceMap
{
    struct Point { int tick; double value; double seconds = 0; bool operator==(const Point&) const = default; };
    using Lane = std::vector<Point>;
    Lane tempo, swing;
    double amount = 0, reference = 0;
    int step = 240;
    bool operator==(const PerformanceMap&) const = default;
    bool active() const { return !tempo.empty() || (step > 0 && (amount > 0 || !swing.empty())); }
    static double constantSeconds(double ticks, double bpm) { return ticks*.125/bpm; }
    static double elapsed(double ticks, double bpm, double slope)
    {
        const double relativeChange = ticks*slope/bpm;
        if (relativeChange == 0 || std::abs(slope) < 1.e-12) return constantSeconds(ticks,bpm);
        return constantSeconds(ticks,bpm)*(std::log1p(relativeChange)/relativeChange);
    }
    static void normalise(Lane& lane, double lo, double hi)
    {
        std::stable_sort(lane.begin(),lane.end(),[](auto& a,auto& b){return a.tick<b.tick;});
        size_t count=0;
        for (auto p:lane)
        {
            if (!std::isfinite(p.value)) continue;
            p.tick=std::max(0,p.tick); p.value=std::clamp(p.value,lo,hi); p.seconds=0;
            if(count && lane[count-1].tick==p.tick) --count;
            lane[count++]=p;
        }
        lane.resize(count);
    }
    void prepare()
    {
        normalise(tempo,20,300); normalise(swing,0,100);
        if (tempo.empty()) return;
        tempo.front().seconds=constantSeconds(tempo.front().tick,tempo.front().value);
        for(size_t i=1;i<tempo.size();++i)
        {
            auto& b=tempo[i]; auto& a=tempo[i-1];
            const double len=b.tick-a.tick;
            b.seconds=a.seconds+elapsed(len,a.value,(b.value-a.value)/len);
        }
    }
    static double at(const Lane& lane, double x, double fallback)
    {
        if(lane.empty()) return fallback;
        auto b=std::upper_bound(lane.begin(),lane.end(),x,[](double t,const Point& p){return t<p.tick;});
        if(b==lane.begin()) return b->value;
        auto& a=*(b-1);
        return b==lane.end()?a.value:a.value+(b->value-a.value)*(x-a.tick)/(b->tick-a.tick);
    }
    double swingAt(double tick) const { return std::clamp(amount+at(swing,tick,reference)-reference,0.,100.); }
    double warp(double tick,bool inverse=false) const
    {
        if (step<=0 || (amount==0 && swing.empty()) || tick<=0) return tick;
        const auto pair=2.*step, origin=pair*std::floor(tick/pair);
        const auto offset=tick-origin, mid=step*(1.+swingAt(origin+step)/300.);
        const double a=inverse?mid:step, b=inverse?step:mid;
        return origin+(offset<=a?offset*b/a:b+(offset-a)*(pair-b)/(pair-a));
    }
    double seconds(double tick,double bpm) const
    {
        auto x=warp(tick);
        if(tempo.empty()) return constantSeconds(x,bpm);
        auto b=std::upper_bound(tempo.begin(),tempo.end(),x,[](double t,const Point& p){return t<p.tick;});
        if(b==tempo.begin())return constantSeconds(x,b->value);
        auto& a=*(b-1);
        if (b==tempo.end()) return a.seconds+constantSeconds(x-a.tick,a.value);
        return a.seconds+elapsed(x-a.tick,a.value,(b->value-a.value)/(b->tick-a.tick));
    }
    double ticks(double sec,double bpm) const
    {
        if(tempo.empty()) return warp(sec*8*bpm,true);
        auto b=std::upper_bound(tempo.begin(),tempo.end(),sec,[](double t,const Point& p){return t<p.seconds;});
        if(b==tempo.begin())return warp(sec*8*b->value,true);
        auto& a=*(b-1);
        const double slope=b==tempo.end()?0:(b->value-a.value)/(b->tick-a.tick), delta=(sec-a.seconds)*8;
        return warp(a.tick+a.value*(std::abs(slope)<1.e-12?delta:std::expm1(delta*slope)/slope),true);
    }
    juce::var save() const
    {
        auto* obj=new juce::DynamicObject;
        auto points=[](const Lane& lane){
            juce::Array<juce::var> v;
            for(auto p:lane){v.add(p.tick);v.add(p.value);}
            return juce::var(v);
        };
        obj->setProperty("amount",amount); obj->setProperty("reference",reference);
        obj->setProperty("step",step); obj->setProperty("tempo",points(tempo));obj->setProperty("swing",points(swing));
        return juce::var(obj);
    }
    static PerformanceMap read(const juce::var& spec)
    {
        PerformanceMap m;
        if (!spec.isObject()) return m;
        m.amount=std::clamp(double(spec["amount"]),0.,100.);
        m.reference=std::clamp(double(spec["reference"]),0.,100.);
        m.step=std::clamp(int(spec["step"]),0,1920);
        auto decode=[](const juce::var& v,Lane& l){
            if(auto* a=v.getArray())
                for(int i=1;i<a->size();i+=2) l.push_back({int((*a)[i-1]),double((*a)[i])});
        };
        decode(spec["tempo"],m.tempo);decode(spec["swing"],m.swing);m.prepare();return m;
    }
};

