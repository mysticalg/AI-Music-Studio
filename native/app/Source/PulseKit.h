#pragma once
#include "KitModel.h"
namespace aims::rebuild::pulse
{
inline var kitParameters()
{
    return object({{"Drum Kit", 90},
                   {"Drum Master Level", 66.67},
                   {"Bassdrum C Library", 73.089133},
                   {"Bassdrum C Level", 69.},
                   {"Bassdrum C Tune", 50},
                   {"Bassdrum C Sustain", 11.34},
                   {"Bassdrum C Release", 9.9},
                   {"Bassdrum C Attack", 0},
                   {"Log Envelope", 100},
                   {"Open HH Library", 17.094017},
                   {"Open HH Level", 61},
                   {"Open HH Tune", 44.79},
                   {"Open HH Sustain", 10.75},
                   {"Open HH Release", 13.68},
                   {"Closed HH Library", 22.026862},
                   {"Closed HH Level", 36},
                   {"Closed HH Tune", 65.625},
                   {"Closed HH Sustain", 6.4198},
                   {"Closed HH Release", 8.855},
                   {"Snare D Library", 29.76801},
                   {"Snare D Level", 34},
                   {"Snare D Tune", 65.625},
                   {"Snare D Sustain", 8.94},
                   {"Snare D Release", 12.99},
                   {"Clap E Library", 36.043956},
                   {"Clap E Tune", 60.42},
                   {"Clap E Level", 55},
                   {"Clap E Sustain", 9.2392},
                   {"Clap E Release", 15.3},
                   {"Crash Library", 3.053435},
                   {"Crash Tune", 34.375},
                   {"Crash Level", 36.0},
                   {"Crash Sustain", 16.645},
                   {"Crash Release", 27.36}});
}

// Classify overlapping percussion from short windows around each attack.
// Inputs are level-normalised air, mid-channel and side-channel envelopes.
inline void percussion(Part &drums, const std::vector<Slice> &frames, const Clock &clock, double tps, int length)
{
    int n = (int)clock.ms.size();
    if (n == 0 || drums.notes.empty())
        return;
    std::array<double, 3> scale{};
    for (auto field : {&Slice::air, &Slice::energy, &Slice::side})
    {
        std::vector<double> v;
        for (auto &a : frames)
            v.push_back(a.*field);
        scale[field == &Slice::air ? 0 : field == &Slice::energy ? 1 : 2] = std::max(.000001, percentile(v, .96));
    }
    auto at = [&](int i, int delta) {
        const auto &a = frames[std::clamp((int)std::round(clock.ms[std::clamp(i, 0, n - 1)] * .1) + delta, 0,
                                          (int)frames.size() - 1)];
        return std::array<double, 3>{std::log2(.008 + a.air / scale[0]), std::log2(.008 + a.energy / scale[1]),
                                     std::log2(.008 + a.side / scale[2])};
    };
    std::vector<int> kick(n, -1);
    for (auto &q : drums.notes)
        if (q.key == 36)
        {
            int i = (int)std::round((q.start * 1000 / tps - clock.ms.front()) / clock.step);
            if (i >= 0 && i < n && std::abs(q.start * 1000 / tps - clock.ms[i]) < .33 * clock.step)
                kick[i] = q.start;
        }
    std::complex<double> quarter{};
    for (int i = 0; i < n; ++i)
        if (kick[i] >= 0)
            quarter += std::polar(1., i * pi * .5);
    bool regular = std::abs(quarter) > .20 * std::count_if(kick.begin(), kick.end(), [](int t) { return t >= 0; });
    constexpr int pitches[] = {36, 38, 40, 42, 43, 45};
    constexpr double duration[] = {.235, .095, .125, .066, .148, .525};
    constexpr double threshold[] = {.52, .54, .44, .38, .42, .57};
    Part result;
    int lastCrash = -100;
    for (int i = 0; i < n; ++i)
    {
        std::array<double, 84> x;
        size_t pos = 0;
        auto push = [&](double v) {
            x[pos] = limit((v - kit::center[pos]) * kit::inv[pos], -5, 5);
            ++pos;
        };
        for (int d : {-6, -3, -2, -1, 0, 1, 2, 3, 4, 5, 7, 9, 12, 15, 20, 24})
            for (double v : at(i, d))
                push(v);
        for (int d : {1, 2, 4, 8, 16, 32})
            for (int j : {i - d, i + d})
            {
                auto a = at(j, 1), b = at(j, 3);
                for (int k = 0; k < 3; ++k)
                    push((a[k] + b[k]) * .5);
            }
        jassert(pos == x.size());
        auto a = dense(x, kit::weight0, kit::bias0);
        auto b = dense(a, kit::weight1, kit::bias1);
        auto c = dense(b, kit::weight2, kit::bias2, false);
        for (int k = 0; k < 6; ++k)
        {
            double p = 1 / (1 + std::exp(-c[k]));
            bool repeat = k == 0 && kick[i] >= 0;
            if (repeat && regular && std::cos(i * pi * .5 - std::arg(quarter)) < .5)
                repeat = false;
            if (!repeat && p < threshold[k])
                continue;
            if (k == 5)
            {
                if (i - lastCrash < 7)
                    continue;
                lastCrash = i;
            }
            if (k == 3 && c[4] > c[3])
                continue;
            int start = std::max(0, (int)std::round((clock.ms[i] - (k == 0 ? 1 : 4)) * tps * .001));
            if (k == 0 && kick[i] >= 0)
                start = kick[i];
            if (start >= length)
                continue;
            int velocity = (int)limit(std::round(100 * c[k + 6]), k == 0 ? 92 : 42, k == 0 ? 114 : 122);
            result.notes.push_back(
                {start, std::min(length - start, (int)(duration[k] * tps)), pitches[k], velocity});
        }
    }
    if (result.notes.size() < drums.notes.size() / 4)
        return;
    std::stable_sort(result.notes.begin(), result.notes.end(), [](auto &a, auto &b) { return a.start < b.start; });
    drums = std::move(result);
}
} // namespace aims::rebuild::pulse
