#pragma once
#include "GrooveFeatures.h"

namespace aims::rebuild::groove
{
using fingerprint::Role;

struct Hit
{
    int frame;
    double time, length, probability, level;
};

// Sub-frame interpolation removes the coarse 20 ms grid from the estimate.
// The tempo is used only when converting seconds to ticks.
inline std::vector<Hit> attacks(const Scan &scan, int ch, double threshold, int gap, int duration, int tail = 0,
                                double adjustMs = 0)
{
    std::vector<Hit> hits;
    for (int i = 0; i < scan.size(); ++i)
    {
        const float b = scan.p(i, ch);
        if (b < threshold)
            continue;
        bool best = true;
        for (int j = std::max(0, i - gap + 1); j < std::min(scan.size(), i + gap); ++j)
            if (scan.p(j, ch) > b || (j < i && b == scan.p(j, ch)))
            {
                best = false;
                break;
            }
        if (!best)
            continue;
        double a = scan.p(i - 1, ch), c = scan.p(i + 1, ch);
        double shift = i == 0 || i + 1 == scan.size() ? 0 : limit(.5 * (a - c) / (a + c - 2. * b - 1.e-7), -.5, .5);
        double onset = std::max(0., .020 * (i + shift) + adjustMs * .001);
        double length = .001 * duration;
        if (tail > 0)
        {
            int last = i, stop = std::min(scan.size(), i + tail);
            for (int j = i + 1; j < stop; ++j)
            {
                if (scan.p(j, ch + 1) > .42)
                    last = j;
                else if (j > last + 3 && j > i + 4)
                    break;
            }
            if (last > i + 1)
                length = limit(.02 * (last - i + .7), .052, tail * .020);
        }
        double level = 0;
        for (int j = i; j < i + 4; ++j)
            level = std::max(level, double(scan.at(j).trans[0] * scan.at(j).scale));
        hits.push_back({i, onset, length, b, level});
    }
    for (size_t j = 1; j < hits.size(); ++j)
    {
        auto &prev = hits[j - 1];
        prev.length = std::min(prev.length, std::max(.014, hits[j].time - prev.time - .005));
    }
    return hits;
}

inline std::vector<Hit> accents(const Scan &scan, art::Channel ch, double threshold, int gap, int duration,
                                int tail = 0)
{
    return attacks(scan, model::count + int(ch), threshold, gap, duration, tail);
}
// An excerpt can begin in the middle of a chord. Only reconstruct the
// missing attack if the hold detector is already active near the first
// audible frame. Stop at the next onset or the measured end of the hold.
inline std::vector<Hit> withSustain(const Scan &scan, int hold, std::vector<Hit> hits)
{
    if (scan.size() < 20 || (!hits.empty() && hits.front().time < .32))
        return hits;
    int start = 0;
    while (start < 6 && scan.at(start).trans[0] * scan.at(start).scale < .04f)
        ++start;
    if (start >= 6)
        return hits;
    double confidence = 0., level = 0.;
    // Give the spectral windows time to fill after the edge of the file.
    for (int i = start + 3; i < start + 13; ++i)
    {
        confidence += scan.p(i, hold) * .1;
        level = std::max(level, double(scan.at(i).trans[0] * scan.at(i).scale));
    }
    if (confidence < .82 || level < .09)
        return hits;
    int end = start + 3;
    const int stop = std::min(scan.size(), start + 350);
    for (int i = start; i < stop && i <= end + 4; ++i)
        if (scan.p(i, hold) > .46)
            end = i;
    const double onset = .020 * start;
    double length = .020 * (end + 1) - onset;
    if (!hits.empty())
        length = std::min(length, hits.front().time - .007 - onset);
    if (length > .28)
        hits.insert(hits.begin(), Hit{start + 2, onset, length, confidence, level});
    return hits;
}
// Follow individual peaks rather than pitch-shifting a recorded window.
// Estimate their frequencies and fit a continuous path through crossings.
struct Bend
{
    double midi, level;
    std::array<double, 4> formants{};
};
struct Tracker
{
    const Audio &pcm;
    Spectrum centre, side;
    std::array<float, nfft / 2> energy{};
    void read(int frame, bool sub)
    {
        int pos = nfft / 2 + int(std::round(frame * fs / 50.)) - 661;
        centre.analyse(pcm.mono.data() + pos);
        if (!sub && !pcm.side.empty())
            side.analyse(pcm.side.data() + pos);
        for (int i = 0; i < int(energy.size()); ++i)
            energy[i] = std::abs(centre.a[i]) + (sub || pcm.side.empty() ? 0.f : .52f * std::abs(side.a[i]));
    }
    double sample(double hz) const
    {
        double x = limit(hz * nfft / fs, 0., nfft / 2 - 2);
        auto i = int(x);
        return energy[i] + (x - i) * (energy[i + 1] - energy[i]);
    }
    std::vector<Bend> trace(const Hit &hit, int low, int high, double root, bool sub, bool speech = false)
    {
        struct Candidate
        {
            Bend bend;
            double gain;
            int parent;
        };
        std::vector<std::vector<Candidate>> path;
        int end =
            std::min(int((pcm.mono.size() - 2 * nfft) * 50 / fs), hit.frame + int(std::ceil(hit.length * 50)));
        int lo = std::max(2, int(frequency(low) * nfft / fs)), hi = int(std::ceil(frequency(high) * nfft / fs));
        for (int i = hit.frame; i <= end; ++i)
        {
            read(i, sub);
            std::vector<Candidate> peaks;
            auto add = [&](double midi, double weight) {
                const double hz = 440 * std::exp2((midi - 69) / 12.);
                double score = 0, sum = 0;
                std::array<double, 4> bands{};
                for (int h = 1; h <= (sub ? 3 : 16) && h * hz < 5200; ++h)
                {
                    double raw = sample(h * hz), scale = h == 1 ? 1.
                                                         : sub  ? .16
                                                                : (speech ? .72 : .49) / std::sqrt(h);
                    sum += raw * scale;
                    score += scale * std::log1p(raw * 118.);
                    int region = h * hz < 950 ? 0 : h * hz < 1960 ? 1 : h * hz < 3180 ? 2 : 3;
                    bands[region] += raw * raw;
                }
                score += weight - (speech ? .026 : .046) * std::abs(midi - root);
                double best = -1.e30;
                int prev = 0;
                if (path.empty())
                    best = 0;
                else
                    for (int j = 0; j < int(path.back().size()); ++j)
                    {
                        auto &c = path.back()[size_t(j)];
                        double delta = std::abs(c.bend.midi - midi);
                        double v = c.gain - std::min(2.6, (speech ? .29 : .53) * delta);
                        if (v > best)
                        {
                            best = v;
                            prev = j;
                        }
                    }
                peaks.push_back({{midi, sum, bands}, best + score, prev});
            };
            for (int k = lo; k <= hi; ++k)
            {
                if (energy[k] < energy[k - 1] || energy[k] <= energy[k + 1] || energy[k] < 1.e-6f)
                    continue;
                double a = std::log(energy[k - 1] + 1.e-7), b = std::log(energy[k] + 1.e-7),
                       c = std::log(energy[k + 1] + 1.e-7);
                double x = k + limit(.5 * (a - c) / (a + c - 2 * b - 1.e-9), -.5, .5);
                double midi = 69 + 12 * std::log2(x * fs / (nfft * 440.));
                if (midi >= low && midi <= high)
                    add(midi, 0);
            }
            if (peaks.empty() || speech)
                add(root, -.34);
            path.push_back(std::move(peaks));
        }
        std::vector<Bend> out(path.size());
        if (path.empty())
            return out;
        int best = int(std::max_element(path.back().begin(), path.back().end(),
                                        [](auto &a, auto &b) { return a.gain < b.gain; }) -
                       path.back().begin());
        for (int j = int(path.size()); --j >= 0;)
        {
            const auto &point = path[size_t(j)][size_t(best)];
            out[size_t(j)] = point.bend;
            best = point.parent;
        }
        return out;
    }
};

struct Line : Part
{
    var patch;
    Role role;
    double tps;
    int length;
    double volume;
    std::map<String, std::map<int, double>> envelopes;
    Line(const char *seed, Role kind, double ticksPerSec, int end, double trim)
        : patch(juce::JSON::parse(String::fromUTF8(seed))), role(kind), tps(ticksPerSec), length(end),
          volume(double(patch["volume"]) * trim)
    {
    }
    int tick(double seconds) const
    {
        return std::clamp(int(std::round(seconds * tps)), 0, length - 1);
    }
    void event(const Hit &h, int key, double velocity, double timeRatio = 1, double delay = 0)
    {
        int start = tick(h.time + delay),
            stop = std::min(length, start + std::max(1, int(std::round(h.length * tps * timeRatio))));
        double accent = limit(.84 + .11 * h.probability + .088 * (h.level - .4), .76, 1.08);
        notes.push_back({start, stop - start, key, std::clamp(int(std::round(velocity * accent)), 12, 126)});
    }
    void point(String name, double time, double value)
    {
        bool level = name == "volume", pan = name == "pan";
        envelopes[(level || pan) ? name : "vsti_parameter:" + name][tick(time)] = limit(value, pan ? -1. : 0.,
                                                                                        pan     ? 1.
                                                                                        : level ? 1.5
                                                                                                : 100.);
    }
    void clean()
    {
        std::sort(notes.begin(), notes.end(),
                  [](auto &a, auto &b) { return a.start == b.start ? a.key < b.key : a.start < b.start; });
        size_t count = 0;
        std::array<int, 128> prev;
        prev.fill(-1);
        for (auto note : notes)
        {
            int old = prev[size_t(note.key)];
            if (old >= 0)
            {
                auto &before = notes[size_t(old)];
                if (before.start == note.start)
                {
                    before.velocity = std::max(before.velocity, note.velocity);
                    continue;
                }
                before.duration = std::min(before.duration, note.start - before.start);
            }
            prev[size_t(note.key)] = int(count);
            notes[count++] = note;
        }
        notes.resize(count);
    }
};

struct Parts
{
    const Scan &scan;
    double tps;
    int length;
    bool drums;
    std::vector<Line> lines;
    explicit Parts(const Scan &input, const Estimate &e, bool kit)
        : scan(input), tps(e.bpm * 8), length(int(std::round(tps * e.seconds))), drums(kit)
    {
        lines.reserve(48);
    }
    Line &line(const char *preset, Role role, double gain = 1.)
    {
        return lines.emplace_back(preset, role, tps, length, gain);
    }
    void percussion(Line &line, int ch, double threshold, int key, int vel, int duration, int gap = 3)
    {
        for (auto &h : attacks(scan, ch, threshold, gap, duration))
            line.event(h, key, vel);
    }
    // Quantise only to the semitone selected by harmonic and spatial evidence.
    // Chord candidates must survive a relative as well as an absolute cut.
    std::vector<int> notes(int frame, int role, int limitCount, int floor = 1) const
    {
        constexpr int lo[] = {28, 53, 46, 48, 51, 54, 67, 66, 64}, hi[] = {48, 85, 80, 70, 76, 88, 86, 84, 96};
        constexpr float threshold[] = {.1f, .45f, .41f, .75f, .45f, .35f, .39f, .45f, .47f};
        std::vector<std::pair<float, int>> ranked;
        for (int key = lo[role]; key <= hi[role]; ++key)
            ranked.emplace_back(scan.score(frame, key, role), key);
        std::sort(ranked.rbegin(), ranked.rend());
        std::vector<int> result;
        for (auto [score, key] : ranked)
        {
            if (int(result.size()) >= limitCount)
                break;
            if (int(result.size()) >= floor && (score < threshold[role] || score < .28f * ranked.front().first))
                break;
            if (std::none_of(result.begin(), result.end(), [=](int k) { return std::abs(key - k) <= 1; }))
                result.push_back(key);
        }
        return result;
    }
    void details();
    void funkParts(bool rhythmOnly=false);
    void breaksParts(const Audio &pcm,bool rhythmOnly=false);
};
} // namespace aims::rebuild::groove
