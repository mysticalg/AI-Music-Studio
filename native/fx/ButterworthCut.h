#pragma once

#include <algorithm>
#include <array>
#include <cmath>

// A cascade of state-variable Butterworth sections. The integrator coefficient
// ramps during a sweep. Crossfading at the Off position avoids a boundary click.
// Each instance belongs to one stereo insert and needs no audio-thread allocation.
template <int Pairs, bool HighPass>
struct ButterworthCut
{
    struct Section
    {
        float damping = 0.f;
        float s1[2]{}, s2[2]{};
    };
    std::array<Section, Pairs> stages {};
    float last = -1.f, g = 0.f, target = 0.f, step = 0.f, mix = 0.f;
    int left = 0;

    ButterworthCut()
    {
        constexpr double pi = 3.141592653589793;
        for (int i = 0; i < Pairs; ++i)
            stages[i].damping = (float)(2. * std::cos(pi * (2*i + 1) / (4*Pairs)));
    }

    void reset()
    {
        last = -1.f;
        g = target = step = mix = 0.f;
        left = 0;
        clear();
    }

    void clear()
    {
        for (auto& s : stages)
            s.s1[0] = s.s1[1] = s.s2[0] = s.s2[1] = 0.f;
    }

    // Nonpositive frequency disables the stage. Snap only on initialisation.
    void process(float* l, float* r, int n, float hz, double sampleRate)
    {
        if (n <= 0) return;
        const bool on = hz > 0.f;
        const int ramp = std::max(1, (int)(sampleRate * .005));
        if (hz != last)
        {
            if (last < 0.f) mix = on ? 1.f : 0.f;
            last = hz;
            if (on)
            {
                const auto f = std::min(.475, std::max(10., (double)hz) / sampleRate);
                target = (float)std::tan(3.141592653589793 * f);
                if (mix == 0.f || g == 0.f) g = target;
                step = (target - g) / ramp;
                left = step != 0.f ? ramp : 0;
            }
        }
        if (!on && mix <= 0.f) return;
        const float delta = (on ? 1.f : -1.f) / ramp;
        for (int i = 0; i < n; ++i)
        {
            if (left > 0)
            {
                g += step;
                if (--left == 0) g = target;
            }
            mix = std::clamp(mix + delta, 0.f, 1.f);
            if (!on && mix == 0.f) { clear(); return; }
            float x[2] {l[i],r[i]};
            for (auto& s : stages)
            {
                const float inv = 1.f / (1.f + g * (g + s.damping));
                for (int c = 0; c < 2; ++c)
                {
                    const auto v1 = (s.s1[c] + g * (x[c] - s.s2[c])) * inv;
                    const auto v2 = s.s2[c] + g * v1;
                    s.s1[c] = 2.f * v1 - s.s1[c];
                    s.s2[c] = 2.f * v2 - s.s2[c];
                    x[c] = HighPass ? x[c] - s.damping * v1 - v2 : v2;
                }
            }
            l[i] += mix * (x[0] - l[i]);
            r[i] += mix * (x[1] - r[i]);
        }
    }
};
