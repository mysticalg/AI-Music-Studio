#pragma once

#include <juce_audio_basics/juce_audio_basics.h>
#include <array>
#include <cmath>
#include <vector>

// Short room with an input-keyed return. Delay memory lives only in this
// insert, is sized at prepareToPlay and is invalidated in constant time.
class GatedRoom final
{
    struct Line
    {
        std::vector<float> samples;
        int pos = 0, valid = 0;
        float low = 0;
        void reset() noexcept { pos = valid = 0; low = 0; }
        void prepare(int length)
        {
            samples.resize(static_cast<size_t>(juce::jmax(4, length)));
            reset();
        }
        float peek() const noexcept
        {
            return valid < int(samples.size()) ? 0.f : samples[size_t(pos)];
        }
        void write(float x) noexcept
        {
            samples[size_t(pos)] = x;
            if (++pos == int(samples.size())) pos = 0;
            if (valid < int(samples.size())) ++valid;
        }
        float diffuse(float x, float g) noexcept
        {
            const float out = peek() - g*x;
            write(x + g*out);
            return out;
        }
        float delay(float x, float distance) noexcept
        {
            write(x);
            const int i = int(distance);
            int p = pos - i - 1;
            if (p < 0) p += int(samples.size());
            const float a = valid > i ? samples[size_t(p)] : 0.f;
            if (--p < 0) p += int(samples.size());
            const float b = valid > i + 1 ? samples[size_t(p)] : 0.f;
            return a + (b-a)*(distance-float(i));
        }
    };
    struct Channel
    {
        Line pre, scatter[3];
        float low = 0.f;
        void reset() noexcept
        {
            low = 0;
            pre.reset();
            for (auto& s : scatter) s.reset();
        }
        float process(float x, float lag, float hp, float g) noexcept
        {
            low += hp*(x-low);
            float s = pre.delay(x-low,lag);
            for (auto& f : scatter) s = f.diffuse(s,g);
            return s;
        }
    };
    std::array<Line,8> body;
    Channel ch[2];
    double rate = 48000.;
    float level = 0.f, attackStep = 0.f;
    int open = 0, age = 0;
    bool first = true;
    juce::SmoothedValue<float> pre, early, width, edge, swell, cutoff;
public:
    struct Settings
    {
        float threshold, holdMs, releaseMs, preMs, bloom, rt60, diffusion, lowCut, damping, spread;
        const mutagen::grid::Clock* clock = nullptr;
        double length = 0;
        int offset = 0;
    };
    void prepare(double sr)
    {
        rate = juce::jmax(1.,sr);
        auto samples = [&](double ms){ return juce::roundToInt(rate * ms * .001); };
        constexpr double paths[] {8.31,10.23,13.79,16.87,19.73,23.59,26.81,31.37};
        for (size_t i=0;i<body.size();++i) body[i].prepare(samples(paths[i])|1);
        constexpr double scatterMs[2][3] {{1.07,2.31,4.71},{1.29,1.97,4.13}};
        for(int c=0;c<2;++c)
        {
            ch[c].pre.prepare(samples(100.)+3);
            for (int i=0;i<3;++i) ch[c].scatter[i].prepare(samples(scatterMs[c][i])|1);
        }
        attackStep = 1.f / juce::jmax(1,samples(1.4));
        for (auto* v : { &pre, &early, &width, &edge, &swell, &cutoff }) v->reset(rate,.013);
        reset();
    }
    void reset() noexcept
    {
        for (auto& line : body) line.reset();
        for (auto& c : ch) c.reset();
        level = 0.f;
        open = age = 0;
        first = true;
    }
    void render(float* l, float* r, int n, const Settings& s) noexcept
    {
        const auto set = [this](juce::SmoothedValue<float>& dest,float target) {
            if (first) dest.setCurrentAndTargetValue(target);
            else dest.setTargetValue(target);
        };
        const auto onePole = [this](float hz) {
            return 1.f-std::exp(-juce::MathConstants<float>::twoPi * hz / float(rate));
        };
        set(pre, float(rate*.001)*s.preMs);
        set(early, .27f+.48f*s.diffusion);
        set(width, s.spread);
        set(edge, onePole(16000.f*std::exp(-2.86f*s.damping)));
        set(cutoff, onePole(s.lowCut));
        set(swell, s.bloom);
        first = false;

        const auto threshold = juce::Decibels::decibelsToGain(s.threshold);
        const auto duration = juce::jmax(1,juce::roundToInt(rate*(s.preMs+s.holdMs)*.001));
        const float release = 1.f/juce::jmax(1.f,float(rate*.001)*s.releaseMs);
        const float invDuration = 1.f/float(duration);
        const float exponent = -6.90775528f/(s.rt60*float(rate));
        float loop[8];
        for (size_t k=0;k<body.size();++k)
            loop[k] = std::exp(exponent*float(body[k].samples.size()));

        for (int i=0;i<n;++i)
        {
            if (juce::jmax(std::abs(l[i]),std::abs(r[i])) >= threshold)
            {
                if (open == 0 && level < .001f) age = 0;
                open = duration;
                if (s.clock)
                {
                    // The detector still follows the input. Each trigger holds
                    // one musical division from the hit, even across an offbeat.
                    const auto now = s.offset+i;
                    const auto end = s.clock->sampleAt(s.clock->beatAt(now)+s.length);
                    open = juce::jmax(1,juce::roundToInt(end-s.clock->frame-now+rate*s.preMs*.001));
                }
            }
            if (open > 0)
            {
                --open;
                level = juce::jmin(1.f,level+attackStep);
                if (age < duration) ++age;
            }
            else level = juce::jmax(0.f,level-release);

            const float lag = pre.getNextValue(), hp = cutoff.getNextValue();
            const float g = early.getNextValue(), damp = edge.getNextValue();
            const float a = ch[0].process(l[i],lag,hp,g);
            const float b = ch[1].process(r[i],lag,hp,g);
            float y[8], sum=0.f;
            for(size_t k=0;k<body.size();++k)
            {
                auto& f=body[k];
                f.low += damp*(f.peek()-f.low);
                y[k] = f.low;
                sum += y[k];
            }
            // Orthogonal eight-line Householder reflection. Individual feedback
            // multipliers compensate for the different propagation times.
            const float drive[8] {a,b,-a,b,-a,-b,a,-b};
            for(size_t k=0;k<body.size();++k)
                body[k].write(.5f * drive[k] + (y[k]-.25f*sum)*loop[k]);

            const float mid = (y[0]+y[2]-y[4]-y[6]+y[1]-y[3]-y[5]+y[7])*.25f;
            const float side = (y[0]-y[2]+y[4]-y[6]-y[1]+y[3]-y[5]+y[7])*.25f*width.getNextValue();
            const float rise = juce::jmin(1.f,float(age)*invDuration);
            const float gain = level*level*(3.f-2.f*level)*(1.f+swell.getNextValue()*(3.f*rise-.65f));
            l[i] = (mid+side)*gain;
            r[i] = (mid-side)*gain;
        }
    }
};
