#pragma once

namespace aims::rebuild::groove
{
// Secondary transient pass for dense breakbeats. The four time bins are
// independent so that rolls may contain more than one stroke per analysis frame.
class Percussion
{
    enum
    {
        bins = 4,
        stride = 8,
        period = 32
    };
    std::vector<Vec<64>> output;
    double at(int time, int slot) const
    {
        if (time < 0 || time >= int(output.size()) * bins)
            return 0.;
        return output[size_t(time / bins)][stride * (time % bins) + slot];
    }

  public:
    enum Lane
    {
        hat,
        ride,
        bit,
        kick,
        snare,
        slam,
        ghost,
        smash
    };
    explicit Percussion(const Scan &scan)
    {
        std::vector<Vec<44>> latent(scan.size());
        for (int i = 0; i < scan.size(); ++i)
            latent[size_t(i)] = dense(inputs(scan.at(i)), fine::micro0);
        output.resize(scan.size());
        for (int i = 0; i < scan.size(); ++i)
        {
            Vec<44 * std::size(fine::offsets)> window;
            auto where = window.begin();
            for (auto offset : fine::offsets)
            {
                auto &x = latent[size_t(std::clamp(i + offset, 0, scan.size() - 1))];
                where = std::copy(x.begin(), x.end(), where);
            }
            auto &row = output[size_t(i)];
            row = dense(dense(dense(window, fine::micro1), fine::micro2), fine::micro3, false, true);
            for (int k = 0; k < period; ++k)
                row[size_t(k)] = 1.f / (1.f + std::exp(-std::clamp(row[size_t(k)], -32.f, 32.f)));
        }
    }
    void apply(Line &line, Lane slot, int pitch, int ms, double minimum, int spacing,
               const std::vector<Hit> &backup, double confidence, int base) const
    {
        std::vector<double> times;
        for (int i = 0; i < int(output.size()) * bins; ++i)
        {
            const double peak = at(i, slot);
            if (peak < minimum)
                continue;
            bool best = true;
            for (int j = i - spacing + 1; j < i + spacing; ++j)
                if (at(j, slot) > peak || (j < i && at(j, slot) == peak))
                {
                    best = false;
                    break;
                }
            if (!best)
                continue;
            const double left = at(i - 1, slot), right = at(i + 1, slot);
            const double offset = limit(.5 * (left - right) / (left + right - 2 * peak - 1.e-7), -.5, .5);
            const double time = std::max(0., .005 * (i + offset));
            const double velocity = 80. + 40. * at(i, period + slot);
            const int start = line.tick(time), duration = std::max(1, int(std::round(line.tps * ms * .001)));
            const int strength = std::clamp(int(std::round(.85 * velocity + .15 * base)), 24, 124);
            line.notes.push_back({start, std::min(line.length - start, duration), pitch, strength});
            times.push_back(time);
        }
        for (auto &h : backup)
        {
            if (h.probability < confidence)
                continue;
            auto it = std::lower_bound(times.begin(), times.end(), h.time - .035);
            if (it == times.end() || *it > h.time + .035)
                line.event(h, pitch, base);
        }
    }
};
} // namespace aims::rebuild::groove
