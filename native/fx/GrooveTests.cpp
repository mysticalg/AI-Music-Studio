#include <juce_audio_processors/juce_audio_processors.h>
#include "../analysis/GrooveClock.h"
#include "../PerformanceMap.h"
#include <iostream>
#include <stdexcept>

juce::AudioProcessor* createStudioEffect(int, const char*);

namespace
{
using namespace juce;
using mutagen::grid::Clock;
void require(bool pass, const String& why)
{
    if (!pass) throw std::runtime_error(why.toStdString());
}

struct Test
{
    PerformanceMap timing;
    Clock clock;
    int rate;
    std::unique_ptr<AudioProcessor> fx;
    Test(int id, int hz) : rate(hz),fx(createStudioEffect(id,"Timing check"))
    {
        void* out = nullptr;
        auto* link = fx->getVST3ClientExtensions();
        require(link && link->queryIAudioProcessor(mutagen::grid::id,&out)==Steinberg::kResultOk && out,"Clock link");
        auto* c = static_cast<mutagen::grid::Connection*>(out);
        c->bind(&clock);
        c->release();
        fx->setRateAndBufferSizeDetails(rate,197);
        fx->prepareToPlay(rate,197);
        set("Timing Mode",1);
        set("Timing Division",11);
        set("FX Mix",1);
    }
    void set (String name,float v)
    {
        for (auto* p : fx->getParameters())
            if (p->getName(64)==name)
            {
                auto& param = *static_cast<RangedAudioParameter*>(p);
                param.setValueNotifyingHost(param.convertTo0to1(v));
                return;
            }
        throw std::runtime_error("Missing "+name.toStdString());
    }
    double time(double tick) const { return timing.seconds(tick,120)*rate; }

    enum Input { impulse,level,tone };
    AudioBuffer<float> render(Input in,int count,int block=503,int seek=0,int loop=0)
    {
        timing.prepare();
        fx->reset();
        AudioBuffer<float> x(2,count);
        x.clear();
        for (int i=0;i<count;++i)
        {
            auto sample = in==level ? 1.f : in==impulse ? float(i==0)*.5f : .3f*std::sin(1970.f*i/rate);
            for (int ch=0;ch<2;++ch) x.setSample(ch,i,sample);
        }
        MidiBuffer midi;
        const int end = roundToInt(time(loop));
        for(int pos=0;pos<count;)
        {
            const int now = end ? (pos+seek)%end : pos+seek;
            const int n = jmin(count-pos,block,end ? end-now : block);
            clock.start(timing,now,rate,120,480,true,0.,loop/480.,end);
            AudioBuffer<float> sub(x.getArrayOfWritePointers(),2,pos,n);
            fx->processBlock(sub,midi);
            pos += n;
        }
        return x;
    }
};

void impulses(int hz)
{
    Test t(100,hz);
    t.set("Delay Left Filter",0);
    t.set("Delay Right Filter",0);
    t.set("Delay Feedback",.5f);
    t.set("Delay Right Feedback",.5f);
    t.set("Delay Right Division",10);
    auto checks = [&](bool stagger, int seekTick=0, int loop=0, int step=240)
    {
        t.set("Delay Pattern",float(stagger));
        t.set("Timing Division",step==240?11.f:step==120?14.f:12.f);
        t.timing.prepare();
        auto start = roundToInt(t.time(seekTick));
        auto x=t.render(Test::impulse,roundToInt(t.time(seekTick+1500))-start,503,start,loop);
        for (int ch=0;ch<2;++ch)
        {
            const int first = ch ? 360 : step;
            const int next = ch || stagger ? 360 : step;
            for(int i=0;i<x.getNumSamples();++i)
                if (std::abs(x.getSample(ch,i))>.0001f)
                {
                    const double tick=t.timing.ticks((start+i)/double(hz),120);
                    const int which=roundToInt((tick-seekTick-first)/next);
                    require(which>=0 && std::abs(t.time(seekTick+first+which*next)-start-i)<14,
                            "Spurious delay echo "+String(i)+" at "+String(t.timing.amount)+"% channel "+String(ch));
                }
            for (int k=0;first+next*k<1450;++k)
            {
                const double target=t.time(seekTick+first+next*k)-t.time(seekTick);
                double sum=0,centre=0;
                for (int i=roundToInt(target)-12;i<=roundToInt(target)+12;++i)
                {
                    sum+=x.getSample(ch,i);
                    centre+=i*x.getSample(ch,i);
                }
                require(std::abs(sum-std::pow(.5,k+1))<.0005 && std::abs(centre/sum-target)<.12,
                        "Echo "+String(k+1)+" at "+String(t.timing.amount)+"% ch "+String(ch)
                        +" expected frame "+String(target)+" got "+String(centre/sum)+" energy "+String(sum));
            }
        }
    };
    for(auto percent:{0,25,50,75,100})
    {
        t.timing.amount=percent;
        checks(false);
        checks(true,240);
    }
    t.timing.step=120;
    checks(false,120,0,120);
    checks(false,0,0,160);
    t.timing.step=240;
    checks(false,720,960);
    t.timing.amount=0;
    t.timing.swing={{0,20},{480,100},{1340,0}};
    t.timing.tempo={{0,106},{740,136},{1920,92}};
    checks(false);
    checks(true);
    t.set("Timing Mode",0);
    t.set("Delay Time",.11f);
    const auto a=t.render(Test::impulse,hz,97);
    t.timing={};
    const auto b=t.render(Test::impulse,hz,521);
    for(int c=0;c<2;++c)
        for(int i=0;i<hz;++i) require(a.getSample(c,i)==b.getSample(c,i),"Free mode changed");
}

void astral(int hz)
{
    Test t(100,hz);
    t.set("Delay Taps",1);
    t.set("Delay Left Filter",0);
    t.set("Delay Right Filter",0);
    t.set("Delay Feedback",0);
    t.set("Delay Right Feedback",0);
    t.set("Timing Division",10);
    t.set("Delay Right Division",7);
    t.timing.step=120;
    t.timing.tempo={{0,121.},{960,137.}};
    for(int swing:{0,40,80})
    {
        t.timing.amount=swing;
        auto data=t.render(Test::impulse,hz);
        for(int ch=0;ch<2;++ch)
        {
            auto checkTap=[&](int ticks,float expected){
                double time=t.time(ticks),sum=0,centroid=0;
                for(int j=roundToInt(time)-6;j<=roundToInt(time)+6;++j)
                {
                    sum+=data.getSample(ch,j);
                    centroid+=j*data.getSample(ch,j);
                }
                require(std::abs(sum-expected)<.0006 && std::abs(centroid/sum-time)<.12,
                        "Astral tap "+String(ticks)+" swing "+String(swing)+" level "+String(sum));
            };
            checkTap(ch?240:120,.105f);
            checkTap(ch?720:360,.385f);
            checkTap(ch?600:480,.06f);
        }
    }
}


void gates(int hz)
{
    Test t(110,hz);
    t.set("Rhythm Gate Depth",1);
    t.set("Gate Floor",0);
    t.set("FX Spread",0);
    t.set("LFO3 Shape",4);
    for(int percent:{0,25,50,100})
    {
        t.timing.amount=percent;
        const auto x=t.render(Test::level,hz,367);
        for(int tick:{240,480,720})
        {
            const auto at=roundToInt(t.time(tick));
            const int latency=roundToInt(hz*.00027);
            require(x.getSample(0,at-1)<.001f && x.getSample(0,at)>.01f && x.getSample(0,at+latency)>.45f,
                    "Gate opening at "+String(percent)+"% "+String(tick));
        }
    }
    Test r(113,hz);
    r.set("Pre Delay",0);
    r.set("Gate Release",4);
    r.set("Room Decay",2);
    r.timing.amount=100;
    for (int tick:{0,240})
    {
        auto x=r.render(Test::impulse,hz/2,443,roundToInt(r.time(tick)));
        auto at=roundToInt(r.time(tick+240)-r.time(tick));
        require(x.getMagnitude(0,at-hz/80,hz/80)>1.e-6f && x.getMagnitude(0,at+hz/160,hz/10)==0.f,
                "Gated Room hold "+String(tick));
    }
}

void modulation()
{
    for (int id:{101,102,103,104,110})
    {
        const int hz=48000;
        // A fresh reverb has different smoothing history than a warmed one.
        Test a(id,hz), b(id,hz), c(id,hz);
        a.timing.amount=b.timing.amount=100;
        auto x=a.render(Test::tone,hz,97);
        auto y=b.render(Test::tone,hz,723);
        auto z=c.render(Test::tone,hz);
        float difference=0, variation=0;
        for(int i=0;i<hz;++i)
        {
            difference=std::max(difference,std::abs(x.getSample(0,i)-y.getSample(0,i)));
            variation=std::max(variation,std::abs(x.getSample(0,i)-z.getSample(0,i)));
            require(std::isfinite(x.getSample(0,i)),"Invalid result");
        }
        require(difference<.0001f && variation>.0001f,"Sync variation "+String(id)+" block "+String(difference)+" swing "+String(variation));
    }
}
}

void checkGroove()
{
    for (int rate:{44100,48000,96000})
    {
        impulses(rate);
        astral(rate);
        gates(rate);
    }
    modulation();
    std::cout<<"PASS - seven synced effects: groove, tempo, repeat positions, gate edges, loops, seeks, free timing and buffer boundaries"<<std::endl;
}
