#pragma once

// For a pitched source a single continuously sliding delay head would turn
// every swung eighth into a pitch bend. Use two normal-speed taps, anchored
// on the musical grid. Crossfade between attacks, including feedback repeats.
class RhythmicTap
{
public:
    RhythmicTap(const mutagen::grid::Clock* source, double duration, float ms, double repeat = 0.)
        : clock(source), beatsBack(duration)
    {
        if (!clock) return;
        fine = ms * clock->rate * .001;
        // In staggered mode, every feedback repeat becomes a new input
        // for the other head, so both divisions must be grid anchors.
        const int divisionTicks = std::gcd(std::max(1, int(std::lround(duration*clock->ppq))),
                                          int(std::lround(repeat*clock->ppq)));
        const auto quantum = clock->swingStep > 0 ? std::gcd(clock->swingStep, divisionTicks)
                                                 : std::gcd(divisionTicks, int(clock->ppq));
        step = std::max(1,quantum)/clock->ppq;
    }

    template <typename Read>
    float sample(int offset, Read&& read) noexcept
    {
        const double now = clock->frame + offset;
        if (now >= end)
        {
            const auto b = clock->beatAt(offset);
            const auto left = step*std::floor(b/step + 1.e-10);
            const auto right = left+step;
            from = clock->sampleAt(left);
            end = clock->sampleAt(right);
            const auto sourceStart = clock->sampleAt(left-beatsBack);
            const auto sourceEnd = clock->sampleAt(right-beatsBack);
            first = from-sourceStart+fine;
            last = end-sourceEnd+fine;
            const auto span = std::max(1.,end-from);
            inverseSpan = 1./span;
            // At extreme swing a long destination cell may last twice as
            // long as the source. Keep the fading heads inside that source
            // cell so no transient can be read twice.
            guard = std::max(0.,span-1.2*(sourceEnd-sourceStart));
        }
        if (std::abs(first-last)<1.e-7) return read(float(first));
        const auto x = std::clamp((now-from)*inverseSpan,0.,1.);
        if (x<=.25) return read(float(first));
        if (x>=.75) return read(float(last));
        const auto a = float(first + guard*(x-.25));
        const auto b = float(last  - guard*(.75-x));
        if (x<=.4) return read(a);
        if (x>=.6) return read(b);
        const auto mix = float((x-.4)*5.);
        return juce::jmap(mix*mix*(3.f-2.f*mix),read(a),read(b));
    }
private:
    const mutagen::grid::Clock* clock;
    const double beatsBack;
    double step=0, fine=0, from=0, end=-1, first=1, last=1, inverseSpan=0, guard=0;
};

// Synced modulation uses an absolute beat phase rather than accumulating
// a nominal BPM, so starting at a locator, tempo ramps and loops all agree.
struct SyncedModulation
{
    struct Lane
    {
        std::vector<float> ring;
        int write=0;
        float memory=0, stages[6]{}, coefficient=0;
    } channels[2];

    void prepare(double rate, bool allPass)
    {
        if (!allPass)
            for(auto& c:channels) c.ring.resize(size_t(std::ceil(rate*.04))+4);
        reset();
    }
    void reset() noexcept
    {
        for(auto& c:channels)
        {
            std::fill(c.ring.begin(),c.ring.end(),0.f);
            for(auto& y:c.stages) y=0;
            c.write=0;
            c.memory=c.coefficient=0;
        }
    }
    void render(AudioBuffer<float>& wet,Effect type,const mutagen::grid::Clock& clock,
                double length, int offset, int n,float colour,float width,float depth,double& lastPhase) noexcept
    {
        const auto rate=float(clock.rate);
        const auto high=std::min(20000.f,rate*.475f);
        const auto span=std::log(high/20.f);
        const bool isPhaser=type==phaser, wide=type==chorus;
        struct Control {float centre, range, feedback;};
        Control params[2];
        for (int k=0;k<2;++k)
        {
            if (isPhaser)
            {
                const float freq=(180.f+colour*2400.f)*(k?1.04f+width*.08f:1.f);
                params[k]={std::log(freq/20.f)/span,(k?.21f+depth*.66f:.18f+depth*.70f)*.5f,
                           jlimit(-.55f,.78f,k?width*.92f-.10f:width*.95f-.12f)};
            }
            else if (wide)
                params[k]={(k?5.7f+width*1.8f:5.f)+colour*12.f,(k?.20f+depth*.68f:.18f+depth*.72f)*10.f,
                           k?-.02f+width*.38f:-.04f+width*.40f};
            else
                params[k]={k?.95f+colour*4.4f+width:.70f+colour*4.8f,(k?.25f+depth*.70f:.22f+depth*.74f)*10.f,
                           k?width*1.30f-.62f:width*1.35f-.65f};
        }
        auto* l=wet.getWritePointer(0);
        auto* r=wet.getWritePointer(1);
        for(int i=0;i<n;++i)
        {
            const auto cycles=clock.beatAt(offset+i)/length;
            lastPhase=cycles-std::floor(cycles);
            const auto lfo=-std::sin(MathConstants<float>::twoPi*float(lastPhase));
            for(int k=0;k<2;++k)
            {
                auto& c=channels[k];
                const auto& p=params[k];
                auto& dry=(k?r:l)[i];
                float v=dry-c.memory;
                if (isPhaser)
                {
                    if ((int64_t(clock.frame+offset+i)&3)==0 || c.coefficient==0)
                    {
                        const auto hz=20.f*std::exp(span*std::clamp(p.centre+lfo*p.range,0.f,1.f));
                        const auto g=std::tan(MathConstants<float>::pi*hz/rate);
                        c.coefficient=g/(1.f+g);
                    }
                    for(auto& z:c.stages)
                    {
                        const float y=(v-z)*c.coefficient;
                        const float low=y+z;
                        z=low+y;
                        v=2.f*low-v;
                    }
                }
                else
                {
                    const auto delayMs=std::max(1.f,p.centre+lfo*p.range);
                    const auto lag=delayMs*rate*.001f;
                    const auto size=int(c.ring.size());
                    c.ring[(size_t)c.write]=v;
                    int j=c.write-int(lag);
                    if(j<0)j+=size;
                    v=jmap(lag-float(int(lag)),c.ring[(size_t)j],c.ring[(size_t)(j?j-1:size-1)]);
                    if(++c.write==size)c.write=0;
                }
                c.memory=v*p.feedback;
                dry=.5f*(dry+v);
            }
        }
    }
};
