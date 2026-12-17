#pragma once
#include "PulseModel.h"
#include "Unison.h"
#include "ContextModel.h"
#include "PulseBalance.h"
namespace aims::rebuild::pulse
{
template <size_t N, size_t M>
inline std::array<double, M> dense(const std::array<double, N> &x, const double (&weights)[N * M],
                                   const double (&bias)[M], bool rectify = true)
{
    std::array<double, M> result{};
    for (size_t j = 0; j < M; ++j)
    {
        double y = bias[j];
        for (size_t k = 0; k < N; ++k)
            y += x[k] * weights[j * N + k];
        result[j] = rectify ? std::max(0., y) : y;
    }
    return result;
}
template <size_t N> inline void normalize(std::array<double, N> &scores, size_t count)
{
    double m = *std::max_element(scores.begin(), scores.begin() + count);
    double sum = 0;
    for (size_t k = 0; k < count; ++k)
        sum += scores[k] = std::exp(scores[k] - m);
    for (size_t k = 0; k < count; ++k)
        scores[k] /= sum;
}
inline auto classify(const Features &f)
{
    std::array<double, 48> x;
    for (int k = 0; k < 48; ++k)
        x[k] = limit((f.x[k] - model::center[k]) * model::inv[k], -5, 5);
    auto a = dense(x, model::weight0, model::bias0);
    auto b = dense(a, model::weight1, model::bias1);
    auto c = dense(b, model::weight2, model::bias2, false);
    normalize(c, 3);
    return c;
}
using Tone = std::array<double, 72>;
inline Tone timbre(std::array<double, 88> x)
{
    for (size_t k = 0; k < x.size(); ++k)
        x[k] = limit((x[k] - colour::center[k]) * colour::inv[k], -5, 5);
    auto a = dense(x, colour::weight0, colour::bias0);
    auto b = dense(a, colour::weight1, colour::bias1);
    auto c = dense(b, colour::weight2, colour::bias2, false);
    for (int i = 0; i < 18; ++i)
        c[i] = 1. / (1. + std::exp(-c[i]));
    return c;
}
struct Prediction
{
    float start = 0, hold = 0;
};
// A second pass evaluates competing fundamentals and local repetition.
// The input window follows the detected pulse and contains no song position.
using Chord = std::array<Prediction, keys>;
inline void refine(std::map<int, Tone> &programs, std::vector<Chord> &pred, const std::vector<Row> &rows,
                   const std::array<double, keys> &level, double rms, const Progress &fn)
{
    int n = (int)pred.size();
    std::vector<Chord> out(n);
    for (int i = 0; i < n; ++i)
    {
        if (i % 200 == 0)
            progress(fn, .828 + .010 * i / n, "Checking echoes and overlapping notes");
        std::array<double, 3> peak{}, power{-5, -5, -5};
        double mean = 0;
        for (int j = 0; j < keys; ++j)
        {
            double value = limit(std::log2((rows[i].note[j].power + .004 * rms) / (1.004 * rms)), -5, 5);
            peak[j / 27] = std::max<double>(peak[j / 27], pred[i][j].start);
            power[j / 27] = std::max(power[j / 27], value);
            mean += value / keys;
        }
        for (int j = 0; j < keys; ++j)
        {
            auto p = pred[i][j];
            if (p.start < .035 && p.hold < .08)
                continue;
            auto f = measure(rows, i, j, rms, level[j]);
            std::array<double, 88> x{}, raw{};
            size_t pos = 0;
            auto add = [&](double v) {
                raw[pos] = v;
                x[pos] = limit((v - context::center[pos]) * context::inv[pos], -5, 5);
                ++pos;
            };
            for (auto v : f.x)
                add(v);
            add(p.start);
            add(p.hold);
            for (int d : {1, 2, 3, 4, 8, 16, 32, 64})
            {
                add(pred[std::max(0, i - d)][j].start);
                add(pred[std::min(n - 1, i + d)][j].start);
            }
            for (int d : {-24, -19, -12, -7, -2, -1, 1, 2, 7, 12, 19, 24})
            {
                auto q = pred[i][std::clamp(j + d, 0, keys - 1)];
                add(q.start + q.hold * .55);
            }
            for (int h = 0; h < 3; ++h)
            {
                add(peak[h]);
                add(power[h]);
            }
            for (int w : {4, 20, 64})
            {
                double sum = 0;
                for (int k = std::max(0, i - w + 1); k <= std::min(n - 1, i + w); ++k)
                    sum += pred[k][j].start;
                add(sum / (2 * w));
            }
            add(mean);
            jassert(pos == x.size());
            auto a = dense(x, context::weight0, context::bias0);
            auto b = dense(a, context::weight1, context::bias1);
            auto c = dense(b, context::weight2, context::bias2, false);
            normalize(c, 3);
            if ((p.start >= .035 && c[1] > .14) || c[2] > .66)
                programs.emplace(i * keys + j, timbre(raw));
            out[i][j] = {(float)(p.start < .035 ? 0. : c[1]), (float)c[2]};
        }
    }
    pred.swap(out);
}

// Repeated motifs can correlate with the kick itself. Check for a clear
// melodic peak before pulse subtraction. Use it only when the learned
// decoder misses most of a sparse, unambiguous sequence.
inline std::vector<Event> isolated(const Audio &pcm, const Clock &clock, double rms)
{
    Spectrum mid, side;
    side.a.fill({});
    std::vector<Event> result;
    int changes = 0;
    for (int ms : clock.ms)
    {
        Row r;
        spectrum(r, mid, side, pcm, ms + int(.37 * clock.step));
        int j = 30;
        for (int k = 31; k < keys - 1; ++k)
            if (r.note[k].power > r.note[j].power)
                j = k;
        auto &a = r.note[j];
        if (a.power < .105 * rms || std::abs(a.tune) > .36 || a.neighbor > .62 * a.power)
            continue;
        bool clean = true;
        for (int k = 26; k < keys; ++k)
        {
            if (std::abs(j - k) <= 1 || r.note[k].power < a.power * .53)
                continue;
            double ratio = frequency(first + k) / frequency(first + j);
            if (ratio < .5 || std::abs(ratio - std::round(ratio)) > .045)
            {
                clean = false;
                break;
            }
        }
        if (!clean)
            continue;
        Event e;
        e.key = first + j;
        e.amp = a.power;
        e.pan = a.pan;
        e.tuning = a.tune;
        e.attack = 4;
        e.sustain = .8;
        e.tail = .05;
        double power = 0;
        for (int h = 0; h < 10; ++h)
        {
            e.h[h] = amplitude(r, frequency(e.key) * nfft / fs * (h + 1));
            power += e.h[h] * e.h[h];
        }
        for (auto &v : e.h)
            v /= std::sqrt(power + 1.e-12);
        e.first = std::max(0, ms - 2);
        e.last = e.first + (int)std::round(.75 * clock.step);
        if (!result.empty() && result.back().key != e.key)
            ++changes;
        result.push_back(e);
    }
    if (changes < .53 * result.size())
        return {};
    return result;
}
inline std::vector<Event> sequence(const Audio &pcm, const Clock &clock, double rms, const Progress &fn,
                                   const std::vector<Event> &clear)
{
    auto rows = analyse(pcm, clock, fn);
    auto level = levels(rows);
    int n = (int)rows.size();
    std::vector<std::array<Prediction, keys>> pred(n);
    for (int i = 0; i < n; ++i)
    {
        if (i % 200 == 0)
            progress(fn, .817 + .011 * i / n, "Reading harmonics and gates");
        for (int j = 0; j < keys; ++j)
        {
            if (rows[i].note[j].power < .036 * rms)
                continue;
            auto f = measure(rows, i, j, rms, level[j]);
            auto c = classify(f);
            pred[i][j] = {(float)c[1], (float)c[2]};
        }
    }
    std::map<int, Tone> programs;
    refine(programs, pred, rows, level, rms, fn);
    std::vector<Event> out;
    std::array<int, keys> previousAttack{};
    previousAttack.fill(-100);
    for (int i = 0; i < n; ++i)
    {
        std::vector<std::pair<double, int>> order;
        for (int j = 0; j < keys; ++j)
        {
            double p = pred[i][j].start;
            bool pad = pred[i][j].hold > .67 && i + 3 < n && pred[i + 3][j].hold > .54 &&
                       (i == 0 || (pred[i - 1][j].hold < .43 && pred[i - 1][j].start < .20));
            if (pad)
                p = .44;
            if (p < .15)
                continue;
            double support = 0, weight = 0;
            for (int k : {-64, -32, -16, 16, 32, 64})
                if (i + k >= 0 && i + k < n)
                {
                    double w = std::abs(k) == 16 ? .6 : 1.;
                    support += w * pred[i + k][j].start;
                    weight += w;
                }
            double strength = p + .14 * (support / std::max(1., weight) - .22);
            if (strength > (j >= 27 ? .305 : .226))
                order.emplace_back(strength, j);
        }
        std::sort(order.rbegin(), order.rend());
        for (int z = 0; z < (int)order.size() && z < 5; ++z)
        {
            int j = order[z].second;
            auto f = measure(rows, i, j, rms, level[j]);
            auto it = programs.find(i * keys + j);
            if (it == programs.end())
                continue;
            auto &tone = it->second;
            int k = (int)(std::max_element(tone.begin(), tone.begin() + 18) - tone.begin());
            const auto &a = rows[i].note[j];
            int lag = i - previousAttack[j];
            if ((lag == 3 || lag == 6) && order[z].first < .54 && j >= 27)
            {
                auto &original = rows[i - lag].note[j];
                bool lateral = std::abs(a.pan - original.pan) > .24 || a.side > .83 * a.mid;
                if (lateral && a.power < original.power * (lag == 3 ? .63 : .45) &&
                    rows[i - 1].note[j].power > .29 * a.power)
                    continue;
            }
            previousAttack[j] = i;
            Event e;
            e.key = j + first;
            e.profile = k;
            e.certainty = tone[k];
            e.confidence = limit(order[z].first);
            e.amp = limit(a.power / std::max(.01 * rms, f.harmonics[0]), .044 * rms, 1.48 * rms);
            e.pan = a.pan;
            e.width = limit(a.side / (a.power + .00001) - std::abs(a.pan));
            e.tuning = limit(a.tune, -.35, .35);
            e.h = f.harmonics;
            if (i + 3 < n && pred[i + 3][j].start < .34)
            {
                auto &repeat = rows[i + 3].note[j];
                e.echo = limit((repeat.power + .62 * repeat.side) / (.025 * rms + a.power));
            }
            e.attack = 3;
            e.sustain = .78;
            e.tail = .08;
            e.first = std::max(0, clock.ms[i] - 4);
            int last = i;
            while (last + 1 < n && last - i < 64 && pred[last + 1][j].hold > .41 && pred[last + 1][j].start < .215)
                ++last;
            double gate = limit(tone[36 + k], .52, 2.0);
            double hold = last == i ? limit(.18 + .70 * gate, .54, .91) : .86;
            if (last == i + 1 && gate < .93 && pred[last][j].hold < .69)
            {
                last = i;
                hold = .74;
            }
            e.last = clock.ms[last] + (int)std::round(clock.step * hold);
            e.accent = limit(tone[18 + k], .48, 1.16);
            e.colour = limit(tone[54 + k], -1.4, 1.4);
            if (last > i + 2)
            {
                e.sustain = .93;
                e.tail = .19;
                e.attack = 23;
                e.sweep = limit(std::log2((rows[i].top + .01 * rms) / (rows[last].top + .01 * rms)) * .22, -.7, .7);
            }
            if (e.last - e.first < 24)
                continue;
            out.push_back(e);
            // Independent membership scores allow a bass and a bright attack
            // to share a fundamental without merging their gates or velocities.
            if (e.confidence < .29 || last > i + 1)
                continue;
            int other = -1;
            for (int h = 0; h < 18; ++h)
                if (h != k && tone[h] > .45 && (other < 0 || tone[h] > tone[other]))
                    other = h;
            if (other < 0)
                continue;
            e.profile = other;
            e.certainty = tone[other];
            e.layer = true;
            e.accent = limit(tone[18 + other], .49, 1.10);
            e.colour = limit(tone[54 + other], -1.4, 1.4);
            e.last = e.first + (int)std::round(clock.step * limit(tone[36 + other], .53, 1.87));
            out.push_back(e);
        }
    }
    if (out.size() * 3 < rows.size() * 2)
    {
        if (clear.size() > .64 * rows.size() && clear.size() > 1.35 * out.size())
            return clear;
        if (out.size() < .58 * rows.size())
            return {};
    }
    return out;
}
// Associate repeated phrases with a stable patch instead of changing oscillator
// settings on every note. Merge sparsely supported patch classes by register.
inline std::vector<Voice> phraseGroups(std::vector<Event> &events, bool harmony)
{
    if (!events.empty() && events.front().profile < 0)
    {
        Voice line;
        line.events = std::move(events);
        return {std::move(line)};
    }
    std::array<int, 18> counts{};
    std::array<double, 18> center{};
    for (auto &e : events)
    {
        counts[e.profile]++;
        center[e.profile] += e.key;
    }
    std::vector<int> chosen;
    for (int j = 0; j < 18; ++j)
        if (counts[j] >= std::max(5, (int)events.size() / 190))
        {
            center[j] /= counts[j];
            chosen.push_back(j);
        }
    std::sort(chosen.begin(), chosen.end(), [&](int a, int b) { return counts[a] > counts[b]; });
    if (chosen.size() > 10)
        chosen.resize(10);
    if (chosen.empty() || !harmony)
        return {};
    std::vector<Voice> voices(chosen.size());
    for (int j = 0; j < (int)chosen.size(); ++j)
        voices[j].seed = chosen[j];
    for (auto e : events)
    {
        if (e.layer && std::find(chosen.begin(), chosen.end(), e.profile) == chosen.end())
            continue;
        int dest = 0;
        double nearest = 1.e8;
        for (int j = 0; j < (int)chosen.size(); ++j)
        {
            auto k = chosen[j];
            double cost = std::abs(center[k] - e.key);
            if (k == e.profile)
                cost -= e.layer ? 100 : 12 + 16 * e.certainty;
            if (!voices[j].events.empty())
            {
                auto &prev = voices[j].events.back();
                if (std::abs(e.key - prev.key) < 5 && e.first - prev.last < 330)
                    cost -= 3;
                if (e.first == prev.first && std::abs(e.key - prev.key) < 2)
                    cost += 12;
            }
            if (cost < nearest)
            {
                nearest = cost;
                dest = j;
            }
        }
        voices[dest].events.push_back(e);
    }
    for (auto &v : voices)
    {
        std::array<int, 128> prev;
        prev.fill(-1);
        int j = 0;
        for (auto &e : v.events)
        {
            int &idx = prev[e.key];
            if (idx >= 0)
            {
                auto &last = v.events[idx];
                last.last = std::min(last.last, e.first - 7);
            }
            idx = j++;
        }
        std::erase_if(v.events, [](const auto &e) { return e.last - e.first < 20; });
    }
    std::erase_if(voices, [](auto &v) { return v.events.empty(); });
    return voices;
}
} // namespace aims::rebuild::pulse
