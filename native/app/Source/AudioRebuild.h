#pragma once
#include <juce_audio_formats/juce_audio_formats.h>
#include <array>
#include <map>
#include <complex>
#include <numeric>
#include <vector>
#include <functional>
#include <algorithm>
#include <cmath>
#include <stdexcept>

// Offline transcription. All times are measured from the first decoded frame.
// No source path, samples, model downloads or third-party instruments in a project.
namespace aims::rebuild
{
using juce::Array;
using juce::String;
using juce::var;
using Progress = std::function<bool(double, const String &)>;
struct Settings
{
    double bpm = 0;
    bool drums = true, harmony = true;
};
struct Estimate
{
    Array<var> operations;
    int tracks = 0, notes = 0;
    double bpm = 120, seconds = 0, confidence = 0;
};
inline void expect(bool ok, const char *msg)
{
    if (!ok)
        throw std::runtime_error(msg);
}
inline void progress(const Progress &fn, double p, const String &text)
{
    if (fn && !fn(p, text))
        throw std::runtime_error("Cancelled");
}
inline double limit(double x, double a = 0, double b = 1)
{
    return std::max(a, std::min(b, x));
}
inline var object(std::initializer_list<std::pair<juce::Identifier, var>> fields)
{
    var v(new juce::DynamicObject());
    for (auto &f : fields)
        v.getDynamicObject()->setProperty(f.first, f.second);
    return v;
}
inline var array(std::initializer_list<var> fields)
{
    Array<var> a;
    for (auto &x : fields)
        a.add(x);
    return var(a);
}
inline double db(double x)
{
    return 20 * std::log10(std::max(1.e-9, x));
}
inline double percentile(std::vector<double> a, double q)
{
    if (a.empty())
        return 0;
    auto it = a.begin() + (int)((a.size() - 1) * q);
    std::nth_element(a.begin(), it, a.end());
    return *it;
}
constexpr double pi = 3.141592653589793, fs = 11025.0;
constexpr int nfft = 2048;
struct Spectrum
{
    using Z = std::complex<float>;
    std::array<Z, nfft> a;
    std::array<Z, nfft / 2> roots;
    std::array<float, 1323> win;
    std::array<int, nfft> rev{};
    Spectrum()
    {
        for (int i = 0; i < nfft / 2; ++i)
            roots[i] = std::polar(1.f, (float)(-2 * pi * i / nfft));
        for (int i = 0; i < nfft; ++i)
            rev[i] = (rev[i >> 1] >> 1) + (i & 1) * (nfft / 2);
        for (int i = 0; i < (int)win.size(); ++i)
            win[i] = (float)((1 - std::cos(2 * pi * i / (win.size() - 1))) * 2 / win.size());
    }
    void analyse(const float *src)
    {
        for (int i = 0; i < nfft; ++i)
            a[rev[i]] = i < (int)win.size() ? Z(src[i] * win[i], 0) : Z{};
        for (int n = 1; n < nfft; n *= 2)
            for (int i = 0; i < nfft; i += n * 2)
                for (int k = 0; k < n; ++k)
                {
                    auto tmp = a[i + n + k] * roots[k * nfft / (2 * n)];
                    a[i + n + k] = a[i + k] - tmp;
                    a[i + k] += tmp;
                }
    }
};
struct Slice
{
    double bass = 0, mid = 0, air = 0, energy = 0, side = 0, edge = 0, pulse = 0, snap = 0, tick = 0;
    std::array<float, 105> mag{};
    double brightness = 0, flux = 0;
};
inline double frequency(int k)
{
    return 440 * std::exp2((k - 69) / 12.);
}
inline std::vector<Slice> scan(juce::AudioFormatReader &reader, double seconds, const Progress &fn,
                               std::vector<float> &pulseAudio)
{
    int count = (int)std::ceil(seconds * 100);
    std::vector<Slice> frames((size_t)count);
    Spectrum spec;
    std::array<float, 960> before{};
    const auto rate = reader.sampleRate;
    // Fixed-memory input blocks with overlap for the 120 ms analysis window.
    for (int start = 0; start < count; start += 800)
    {
        progress(fn, .02 + .61 * start / count, "Analysing attacks and harmonics");
        int len = std::min(count - start, 800);
        juce::int64 origin = (juce::int64)std::llround(start * rate / 100.);
        int margin = (int)std::ceil(rate * .085);
        int size = (int)std::ceil(len * rate / 100.) + margin * 2 + 32;
        juce::AudioBuffer<float> data(2, size);
        data.clear();
        int left = (int)std::max<juce::int64>(0, margin - origin);
        int available = (int)std::min<juce::int64>(size - left, reader.lengthInSamples - origin + margin - left);
        expect(available > 0 && reader.read(&data, left, available, origin - margin + left, true, true),
               "Cannot decode this audio file.");
        const auto *l = data.getReadPointer(0);
        const auto *r = reader.numChannels == 1 ? l : data.getReadPointer(1);
        std::vector<float> y((size_t)(std::ceil(len * fs / 100.) + 1700));
        for (int j = 0; j < (int)y.size(); ++j)
        {
            int lo = margin + (int)std::floor((j - 797) * rate / fs),
                hi = margin + (int)std::floor((j - 796) * rate / fs);
            float sum = 0;
            for (int h = lo; h < std::max(lo + 1, hi); ++h)
                sum += l[h] + r[h];
            y[(size_t)j] = .5f * sum / std::max(1, hi - lo);
        }
        for (int j = 0; j < len * 10; ++j)
        {
            int a = margin + (int)std::round(j * rate / 1000.);
            int b = margin + (int)std::round((j + 1) * rate / 1000.);
            float sum = 0;
            for (int k = a; k < b; ++k)
                sum += l[k] + r[k];
            pulseAudio.push_back(.5f * sum / (b - a));
        }
        for (int j = 0; j < len; ++j)
        {
            int idx = start + j;
            auto &u = frames[(size_t)idx];
            int off = margin + (int)std::round(j * rate / 100.);
            int width = (int)std::round(rate / 100.);
            double en = 0, sd = 0, hf = 0;
            for (int h = off; h < off + width; ++h)
            {
                double m = .5 * (l[h] + r[h]), s = .5 * (l[h] - r[h]);
                double hpass = m - (l[h - 1] + r[h - 1]) + .5 * (l[h - 2] + r[h - 2]);
                en += m * m;
                sd += s * s;
                hf += hpass * hpass;
            }
            u.energy = std::sqrt(en / width);
            u.side = std::sqrt(sd / width);
            u.air = std::sqrt(hf / width);
            if (idx % 2 == 0)
            {
                spec.analyse(y.data() + (int)std::round(j * fs / 100.) + 136);
                double total = 1e-12, bright = 0;
                for (int k = 5; k < 960; ++k)
                {
                    float a = std::abs(spec.a[k]);
                    double hz = k * fs / nfft;
                    if (hz < 117)
                        u.bass += a * a;
                    if (hz > 135 && hz < 1400)
                        u.mid += a * a;
                    if (hz > 150)
                    {
                        bright += hz * a;
                        total += a;
                    }
                    u.flux += std::max(0.f, a - before[k]);
                    before[k] = a;
                }
                u.bass = std::sqrt(u.bass);
                u.mid = std::sqrt(u.mid);
                u.brightness = bright / total;
                for (int k = 26; k <= 103; ++k)
                {
                    double b = frequency(k) * nfft / fs;
                    int h = (int)b;
                    u.mag[k] = (float)(before[h] + (before[h + 1] - before[h]) * (b - h));
                }
            }
            else
            {
                auto &a = frames[(size_t)idx - 1];
                u.mag = a.mag;
                u.brightness = a.brightness;
                u.bass = a.bass;
                u.mid = a.mid;
            }
        }
    }
    for (int i = 0; i < count; ++i)
    {
        auto &u = frames[(size_t)i];
        Slice zero;
        auto &pre = i < 3 ? zero : frames[(size_t)i - 3];
        auto &post = frames[(size_t)std::min(count - 1, i + 3)];
        double attack = std::max(0., u.energy - pre.energy * .83);
        u.pulse = std::max(0., post.bass - pre.bass) * (.28 + std::min(1., attack / (u.energy + .0001)));
        u.snap = std::max(0., post.mid - pre.mid) * std::sqrt(u.air + .00001) + attack * u.air;
        u.tick = std::max(0., u.air - .76 * pre.air);
    }
    return frames;
}
struct Grid
{
    double bpm, confidence;
};
inline Grid grid(std::vector<Slice> &frames, double overrideBpm)
{
    int n = (int)frames.size();
    std::vector<double> pulse, snap, tick, flux, x;
    for (auto &a : frames)
    {
        pulse.push_back(a.pulse);
        snap.push_back(a.snap);
        tick.push_back(a.tick);
        flux.push_back(a.flux);
    }
    const auto pk = percentile(pulse, .975) + 1.e-7, sn = percentile(snap, .98) + 1.e-7,
               ht = percentile(tick, .975) + 1.e-7, fl = percentile(flux, .96) + 1.e-7;
    double mean = 0;
    for (auto &a : frames)
    {
        a.pulse /= pk;
        a.snap /= sn;
        a.tick /= ht;
        a.edge = std::min(3., a.pulse) * 1.6 + std::min(2., a.snap) * .45 + std::min(2., a.tick) * .56 +
                 std::min(2., a.flux / fl) * .65;
        mean += a.edge;
    }
    mean /= n;
    for (int i = 0; i < n; ++i)
        x.push_back((frames[std::max(0, i - 1)].edge + 2 * frames[i].edge + frames[std::min(n - 1, i + 1)].edge) *
                        .25 -
                    mean);
    std::array<double, 721> ac{};
    for (int lag = 1; lag < (int)ac.size() && lag < n / 2; ++lag)
    {
        double a = 0, b = 1e-8, c = 1e-8;
        for (int j = lag; j < n; ++j)
        {
            a += x[j] * x[j - lag];
            b += x[j] * x[j];
            c += x[j - lag] * x[j - lag];
        }
        ac[lag] = a / std::sqrt(b * c);
    }
    auto corr = [&](double t) {
        int k = (int)t;
        return ac[k] + (t - k) * (ac[k + 1] - ac[k]);
    };
    double best = -1, tempo = 120;
    if (n >= 250)
        for (int i = 650; i <= 1940; ++i)
        {
            double bpm = i * .1, t = 6000 / bpm;
            double score = corr(t) + .52 * corr(2 * t) + .32 * corr(3 * t) + .39 * corr(4 * t) +
                           .11 * corr(.5 * t) - .21 * std::abs(std::log2(bpm / 122.));
            if (score > best)
            {
                best = score;
                tempo = bpm;
            }
        }
    if (best > .15)
    {
        double sum = 0, w = 0;
        for (int k = 1; k <= 7; ++k)
        {
            int h = (int)std::round(6000 * k / tempo);
            if (h > n / 2 - 5)
                break;
            int j = h;
            for (int i = h - 3; i <= h + 3; ++i)
                if (ac[i] > ac[j])
                    j = i;
            if (ac[j] < .15)
                continue;
            double den = 2 * ac[j] - ac[j - 1] - ac[j + 1];
            double lag = j + limit(.5 * (ac[j + 1] - ac[j - 1]) / (den + 1e-7), -.5, .5);
            double weight = ac[j] * ac[j] * k;
            sum += 6000 * k / lag * weight;
            w += weight;
        }
        if (w > 0)
            tempo = sum / w;
    }
    if (best < .14)
        tempo = 120;
    return {overrideBpm > 0 ? overrideBpm : std::round(tempo * 100) / 100, limit(best / 2.)};
}

struct Note
{
    int start, duration, key, velocity;
};
struct Part
{
    std::vector<Note> notes;
    std::vector<double> overtones, width;
    void add(int start, int end, int key, double strength, bool reattack = false)
    {
        if (end <= start)
            return;
        int velocity = (int)std::round(38 + 79 * std::sqrt(limit(strength)));
        if (!notes.empty() && !reattack)
        {
            auto &last = notes.back();
            if (last.key == key && start - last.start - last.duration <= 45)
            {
                last.duration = end - last.start;
                last.velocity = std::max(last.velocity, velocity);
                return;
            }
        }
        notes.push_back({start, end - start, key, velocity});
    }
};
inline bool overtone(int k, int base)
{
    if (base == 0 || k <= base)
        return false;
    double ratio = frequency(k) / frequency(base);
    return ratio >= 1.91 && ratio < 10.2 && std::abs(ratio - std::round(ratio)) < ratio * .036;
}
// A descending electronic kick can reach the low band long after its attack.
// Find a clean falling transient and look for repeated waveforms at 1 ms steps.
// Keep only hit positions. Never store or reuse the analysis waveform as a sound.
inline std::vector<int> recurringKicks(const std::vector<float> &pcm, int initialCount, const Progress &fn)
{
    constexpr int span = 170;
    int size = (int)pcm.size();
    if (initialCount < 12 || size < 6000)
        return {};
    std::vector<float> y(size);
    std::vector<double> energy(size + 1);
    for (int i = 1; i < size - 1; ++i)
    {
        y[i] = .25f * (pcm[i - 1] + 2 * pcm[i] + pcm[i + 1]);
        energy[i + 1] = energy[i] + y[i] * y[i];
    }
    energy[size] = energy[size - 1];
    auto power = [&](int i, int n) { return (energy[i + n] - energy[i]) / n; };
    auto crossings = [&](int i, int n) {
        int c = 0;
        for (int j = i + 1; j < i + n; ++j)
            c += std::signbit(y[j]) != std::signbit(y[j - 1]);
        return c;
    };
    std::vector<double> levels;
    for (int i = 0; i + 60 < size; i += 20)
        levels.push_back(power(i, 60));
    auto loud = percentile(levels, .94);
    if (loud < 1.e-8)
        return {};
    double best = 0;
    int anchor = 0;
    for (int i = 80; i < size - span; i += 2)
    {
        double attack = power(i, 32), tail = power(i + 112, 56);
        if (tail < .48 * loud || attack < .11 * loud || power(i - 52, 50) > .65 * attack)
            continue;
        int start = crossings(i, 56), mid = crossings(i + 56, 56), end = crossings(i + 112, 56);
        if (start < end + 5 || start > 31 || end > 12 || end < 3 || mid < end + 2 || mid > start + 2)
            continue;
        double score = limit(tail / loud, .2, 1.35) * limit(attack / loud, .2, .75) *
                       limit((start - end) * .095, .2, 1.) /
                       (.15 * loud + power(i - 52, 50) + power(i - 6, 6) * .65);
        if (score > best)
        {
            best = score;
            anchor = i;
        }
    }
    if (!anchor)
        return {};
    std::vector<int> matches;
    double e = power(anchor, span) * span, previous = 0;
    for (int i = 0; i < size - span; ++i)
    {
        if (i % 100000 == 0)
            progress(fn, .69 + .03 * i / size, "Aligning repeated kick attacks");
        double en = power(i, span) * span;
        if (en < .23 * e || power(i + 112, 56) < .20 * loud)
            continue;
        float sum = 0;
        for (int k = 0; k < span; ++k)
            sum += y[i + k] * y[anchor + k];
        if (sum < .59 * std::sqrt(e * en))
            continue;
        double score = sum / std::sqrt(e * en);
        if (matches.empty() || i - matches.back() > 165)
            matches.push_back(i);
        else if (score > previous)
            matches.back() = i;
        else
            continue;
        previous = score;
    }
    if (matches.size() < (size_t)std::max(12, initialCount * 48 / 100) || matches.size() > 1.65 * initialCount)
        return {};
    // An average across repetitions attenuates unrelated notes. Find where the
    // fast attack begins relative to the bass peak and recover quieter hits.
    std::array<double, 120> change{};
    constexpr int pre = 90;
    std::array<float, span + pre + 20> average{};
    int used = 0;
    for (int hit : matches)
    {
        if (hit < pre || hit + span + 20 >= size)
            continue;
        ++used;
        for (int i = 0; i < (int)average.size(); ++i)
            average[i] += y[hit - pre + i];
        for (int i = 0; i < 120; ++i)
        {
            double delta = pcm[hit - pre + i + 1] - pcm[hit - pre + i];
            change[i] += delta * delta;
        }
    }
    if (used < 10)
        return matches;
    int onset = pre;
    double contrast = 1.9;
    for (int i = 20; i <= 105; ++i)
    {
        double before = std::accumulate(change.begin() + i - 20, change.begin() + i, 0.) / 20;
        double after = std::accumulate(change.begin() + i, change.begin() + i + 12, 0.) / 12;
        double ratio = after / (before + .000001);
        if (ratio > contrast)
        {
            contrast = ratio;
            onset = i;
        }
    }
    auto *pattern = average.data() + onset;
    double norm = 0;
    for (int k = 0; k < span; ++k)
    {
        pattern[k] /= used;
        norm += pattern[k] * pattern[k];
    }
    if (norm < e * .09)
        return matches;
    std::vector<int> refined;
    previous = 0;
    for (int i = 0; i < size - span; ++i)
    {
        double en = power(i, span) * span;
        if (en < .16 * norm)
            continue;
        float sum = 0;
        for (int k = 0; k < span; ++k)
            sum += y[i + k] * pattern[k];
        if (sum < .54 * std::sqrt(norm * en))
            continue;
        double score = sum / std::sqrt(norm * en);
        if (refined.empty() || i - refined.back() > 165)
            refined.push_back(i);
        else if (score > previous)
            refined.back() = i;
        else
            continue;
        previous = score;
    }
    return refined.size() >= matches.size() * .85 && refined.size() <= initialCount * 1.45 ? refined : matches;
}

inline Estimate analyse(const juce::File &in, Settings settings = {}, Progress fn = {})
{
    expect(in.existsAsFile(), "Cannot open the input file.");
    expect(settings.bpm == 0 || (settings.bpm >= 40 && settings.bpm <= 240),
           "Choose a tempo between 40 and 240 BPM.");
    juce::AudioFormatManager formats;
    formats.registerBasicFormats();
    std::unique_ptr<juce::AudioFormatReader> reader(formats.createReaderFor(in));
    expect(reader != nullptr, "Unable to decode the file. Try a PCM WAV or MP3.");
    expect(reader->sampleRate >= 8000 && reader->sampleRate <= 192000 && reader->numChannels >= 1 &&
               reader->numChannels <= 2,
           "Use a mono or stereo recording at 8 to 192 kHz.");
    Estimate result;
    result.seconds = reader->lengthInSamples / reader->sampleRate;
    expect(result.seconds >= .5 && result.seconds <= 1800,
           "Choose a recording from half a second to 30 minutes long.");
    std::vector<float> pulseAudio;
    auto frames = scan(*reader, result.seconds, fn, pulseAudio);
    reader.reset();
    int n = (int)frames.size();
    std::vector<double> energy, bottom, air, mid;
    for (auto &u : frames)
    {
        expect(std::isfinite(u.energy + u.side + u.bass + u.air), "Invalid audio data.");
        energy.push_back(u.energy);
        bottom.push_back(u.bass);
        air.push_back(u.air);
        mid.push_back(u.mid);
    }
    auto reference = [](const auto &a) {
        return std::max(percentile(a, .96), .17 * *std::max_element(a.begin(), a.end()));
    };
    double rms = reference(energy), lo = reference(bottom), hi = reference(air), body = reference(mid);
    expect(rms > 1.e-5, "No usable signal in the recording.");
    progress(fn, .65, "Estimating tempo");
    auto tempo = grid(frames, settings.bpm);
    result.bpm = tempo.bpm;
    result.confidence = tempo.confidence;
    double tps = result.bpm * 8, step = 12000 / tps;
    int length = (int)std::round(result.seconds * tps);
    auto tick = [&](double pos) { return (int)limit(std::round(pos * tps / 100), 0, length); };
    Part drums, bass, lead, pad;
    auto peak = [&](int i, int range, double Slice::*member) {
        for (int j = std::max(0, i - range); j < std::min(n, i + range + 1); ++j)
            if (frames[j].*member > frames[i].*member || (j < i && frames[j].*member == frames[i].*member))
                return false;
        return true;
    };
    // Keep the measured attack times. Only pitched voices use the inferred grid.
    std::complex<double> phase{};
    std::vector<int> kicks;
    int kick = -100, snare = -100, hat = -100;
    for (int i = 0; i < n; ++i)
    {
        auto &u = frames[i];
        auto &next = frames[std::min(n - 1, i + 4)];
        phase += std::polar(std::pow(u.edge, 2.), 2 * pi * i / step);
        if (!settings.drums)
            continue;
        int at = tick(i), end = std::min(length, at + 85);
        bool transient = u.air > std::max(.00001, .023 * hi) && u.air > .013 * u.energy;
        if (i - kick >= 16 && u.pulse > .64 && next.bass > std::max(.38 * lo, .35 * rms) &&
            peak(i, 7, &Slice::pulse) &&
            (transient || (u.pulse > 1.12 && next.bass > next.mid * 1.55 && hi > .014 * rms)))
        {
            drums.add(at, end, 36, .4 + .47 * u.pulse, true);
            kick = i;
            kicks.push_back(i);
        }
        if (!transient || hi < .012 * rms)
            continue;
        if (i - snare >= 13 && i - kick > 3 && u.snap > 1.16 && next.mid > body * .34 && u.air > .18 * hi &&
            peak(i, 6, &Slice::snap) && next.mid > .54 * next.bass)
        {
            drums.add(at, end, 38, .1 + .28 * u.snap, true);
            snare = i;
        }
        else if (i - hat >= 6 && i - snare > 2 && u.tick > .31 && u.air > .13 * hi && peak(i, 3, &Slice::tick))
        {
            bool open = frames[std::min(n - 1, i + 5)].air > u.air * .34;
            drums.add(at, end, open ? 43 : 42, .12 + .39 * u.tick, true);
            hat = i;
        }
    }
    auto repeated = recurringKicks(pulseAudio, (int)kicks.size(), fn);
    if (!repeated.empty())
    {
        kicks.clear();
        std::erase_if(drums.notes, [&](const Note &note) {
            if (note.key == 36)
                return true;
            int sample = (int)std::round(note.start * 1000 / tps);
            auto it = std::lower_bound(repeated.begin(), repeated.end(), sample - 40);
            return note.key == 38 && it != repeated.end() && *it <= sample + 40;
        });
        for (int sample : repeated)
        {
            kicks.push_back(sample / 10);
            int start = tick(sample * .1);
            double accent = frames[sample / 10 + 8].energy / rms;
            drums.add(start, std::min(length, start + 85), 36, .45 + .54 * accent, true);
        }
        std::stable_sort(drums.notes.begin(), drums.notes.end(),
                         [](auto &a, auto &b) { return a.start < b.start; });
    }
    double offset = std::arg(phase) * step / (2 * pi);
    for (double pos = offset - step; pos < n; pos += step)
    {
        if (pos + step < 1)
            continue;
        int a = std::max(0, (int)std::round(pos)), b = std::min(n, (int)std::round(pos + step));
        if (b - a < 3)
            continue;
        if ((a % 400) < step)
            progress(fn, .72 + .14 * a / n, "Tracing pitch, dynamics and tone");
        std::array<double, 105> mag{};
        double level = 0, side = 0, onset = 0;
        for (int j = a; j < b; ++j)
        {
            auto &u = frames[j];
            level += u.energy;
            side += u.side;
            if (j < a + 3)
                onset = std::max(onset, u.edge);
            for (int k = 26; k <= 103; ++k)
                mag[k] += u.mag[k] / (b - a);
        }
        if (level < .024 * rms * (b - a))
            continue;
        auto it = std::lower_bound(kicks.begin(), kicks.end(), a - 5);
        bool thump = it != kicks.end() && *it < a + 5;
        int root = 0, melody = 0;
        for (int part = 0; part < (settings.harmony ? 3 : 2); ++part)
        {
            int key = 0;
            double best = 0, cut = std::max(.018 * rms, part == 0 ? lo * (thump ? .26 : .072)
                                                                  : body * (part == 1 ? .061 : .092));
            for (int k = part ? 51 : 28; k <= (part ? 92 : 50); ++k)
            {
                if (mag[k] < cut || mag[k] < mag[k - 1] || mag[k] <= mag[k + 1])
                    continue;
                if (overtone(k, root) || overtone(k, melody) || (melody && std::abs(k - melody) < 3))
                    continue;
                double score = mag[k] + .46 * std::min(mag[k], mag[k + 12]);
                if (k <= 84)
                    score += .22 * std::min(mag[k], mag[k + 19]);
                if (part == 0)
                {
                    if (thump && mag[k + 12] < .2 * mag[k])
                        continue;
                    if (k > 39 && mag[k - 12] > .33 * mag[k])
                        score *= .58;
                }
                if (score > best)
                {
                    key = k;
                    best = score;
                }
            }
            if (!key)
                continue;
            auto &line = part == 0 ? bass : part == 1 ? lead : pad;
            if (part == 0)
                root = key;
            if (part == 1)
                melody = key;
            if (part == 0 && key < 41 && !thump)
            {
                // Refine the low register by parabolic interpolation in log magnitude.
                double l = db(mag[key - 1]), m = db(mag[key]), r = db(mag[key + 1]);
                double delta = limit(.5 * (r - l) / (2 * m - r - l + 1.e-8), -.5, .5);
                if (!line.notes.empty() && std::abs(line.notes.back().key - key - delta) < .85)
                    key = line.notes.back().key;
            }
            double power = mag[key] / std::max(.01 * rms, part ? body * .41 : lo * .54);
            line.overtones.push_back(mag[key + 12] / mag[key]);
            line.width.push_back(side / level);
            line.add(tick(a), tick(b) - int(part == 0 ? 21 : 8), key, power,
                     (part == 0 ? onset > 1.95 : part == 1 && onset > 4.3));
        }
    }
    std::erase_if(pad.notes, [](const Note &x) { return x.duration < 200; });
    if (pad.notes.size() < 2 && result.seconds > 6)
        pad.notes.clear();
    auto &ops = result.operations;
    ops.add(object({{"op", "tempo"},
                    {"bpm", (int)std::round(result.bpm)},
                    {"points", array({array({0, result.bpm}), array({length, result.bpm})})}}));
    bool music = false;
    for (auto *line : {&drums, &bass, &lead, &pad})
    {
        if (line->notes.empty())
            continue;
        bool kit = line == &drums, low = line == &bass, wide = line == &pad;
        int idx = result.tracks++;
        String folder = kit ? "beats" : "music";
        if (kit || !music)
            ops.add(object({{"op", "folder"}, {"id", folder}, {"name", kit ? "Rhythm" : "Instruments"}}));
        if (!kit)
            music = true;
        ops.add(object({{"op", "track"},
                        {"name", kit    ? "Drum kit"
                                 : low  ? "Bass"
                                 : wide ? "Harmony"
                                        : "Melody"},
                        {"instrument", kit ? "AI VEC1 Drum Pads" : "Virus Synth"}}));
        double overt = limit(percentile(line->overtones, .58)), stereo = limit(percentile(line->width, .6));
        double bright = limit(hi / rms * 1.9);
        std::vector<double> lengths;
        for (auto &note : line->notes)
            lengths.push_back(note.duration / tps);
        double held = limit(percentile(lengths, .6) * 2.3);
        double tone = low ? 1.8 + overt * 11 : 7 + overt * 28 + bright * 16;
        var params = kit ? object({{"Drum Kit", bright > .42 ? 20 : 10},
                                   {"Drum Master Level", 61},
                                   {"Snare D Level", 29},
                                   {"Closed HH Level", 52},
                                   {"Open HH Level", 44},
                                   {"Bassdrum C Level", 78}})
                         : object({{"Osc Type", overt < .105 ? 0. : 100. / 9},
                                   {"Osc 2 Type", overt > .38 ? 200. / 9 : 100. / 9},
                                   {"Osc 2 Mix", overt < .055 ? 1. : 11 + overt * 19},
                                   {"Osc 2 Detune", 50 + (low ? .2 : 4 * stereo)},
                                   {"Voice Stack", wide ? 25 : 12.5},
                                   {"Unison", wide ? 100 : 0},
                                   {"Detune", wide ? 14 + 23 * stereo : 0.},
                                   {"Amp Attack", wide  ? .55
                                                  : low ? .01
                                                        : .016 + held * .067},
                                   {"Amp Decay", .71 + held * 2.2},
                                   {"Amp Sustain", 46 + held * 45},
                                   {"Amp Release", low    ? .08
                                                   : wide ? 2.7
                                                          : .22 + .7 * held},
                                   {"Osc Brightness", 44 + bright * 49},
                                   {"Osc Full Note", 100},
                                   {"Filter 1 Enabled", 100},
                                   {"Cutoff", tone},
                                   {"Resonance", 5.9},
                                   {"Filter Env Amount", overt * 9},
                                   {"Filter Decay", 1.15},
                                   {"LFO1 Enabled", 0},
                                   {"LFO2 Enabled", 0},
                                   {"LFO3 Enabled", 0},
                                   {"Reverb Mix", 0},
                                   {"Delay Send", 0},
                                   {"FX Mix", 0},
                                   {"Master Level", 58}});
        ops.add(object({{"op", "params"}, {"track", idx}, {"values", params}}));
        ops.add(object({{"op", "mix"},
                        {"track", idx},
                        {"volume", kit    ? .78
                                   : low  ? .66
                                   : wide ? .31
                                          : .51},
                        {"pan", wide ? -.16 : 0.},
                        {"folder", folder}}));
        int section = 0;
        for (size_t i = 0; i < line->notes.size();)
        {
            int start = line->notes[i].start, stop = std::min(length, (start / 7680 + 1) * 7680);
            Array<var> notes;
            do
            {
                auto &q = line->notes[i++];
                notes.add(array({q.start - start, q.duration, q.key, q.velocity}));
                stop = std::max(stop, q.start + q.duration);
            } while (i < line->notes.size() && line->notes[i].start < stop);
            result.notes += notes.size();
            ops.add(object({{"op", "pattern"},
                            {"track", idx},
                            {"id", "import-" + String(idx) + "-" + String(++section)},
                            {"start", start},
                            {"length", stop - start},
                            {"notes", var(notes)}}));
        }
        if (!kit)
        {
            Array<var> points;
            for (double pos = 0; pos < n; pos += step * 4)
            {
                double weighted = 0, total = 1.e-8;
                for (int j = (int)pos; j < std::min(n, (int)(pos + step * 4)); ++j)
                {
                    weighted += frames[j].energy * frames[j].brightness;
                    total += frames[j].energy;
                }
                points.add(array({tick(pos), tone * limit(.45 + weighted / total / 2180, .56, 1.58)}));
            }
            if (points.size() > 1)
                ops.add(object({{"op", "automation"},
                                {"track", idx},
                                {"target", "vsti_parameter:Cutoff"},
                                {"points", var(points)}}));
        }
        Array<var> chain;
        auto fx = [&](String name, var values) { chain.add(object({{"id", name}, {"values", values}})); };
        fx("AI Parametric EQ", object({{"Param EQ Freq 1", 100 * std::pow(((low   ? 210
                                                                            : kit ? 340
                                                                                  : 2800) -
                                                                           20) /
                                                                              19980.,
                                                                          .28)},
                                       {"Param EQ Gain 1", low   ? 46.
                                                           : kit ? 44.
                                                                 : 50 + 6 * (1 - bright)},
                                       {"Param EQ Q 1", 6}}));
        double contrast = limit(db(rms / (percentile(energy, .4) + 1.e-7)) / 22);
        fx("AI Compressor", object({{"Threshold", 68 - 13 * contrast},
                                    {"Ratio", 4 + 8 * contrast},
                                    {"Comp Attack", kit ? 9 : 5},
                                    {"Comp Release", limit(15000 / result.bpm / 500) * 100},
                                    {"Makeup Gain", 3}}));
        if (!kit && !low)
        {
            auto delay = [&](double beats) { return 100 * limit((60 / result.bpm * beats - .05) / 1.15); };
            if (!wide)
                fx("AI Delay", object({{"FX Mix", 4 + 11 * stereo},
                                       {"Delay Time", delay(.5)},
                                       {"Delay Right Time", delay(.75)},
                                       {"Delay Feedback", 22}}));
            fx("AI Reverb", object({{"FX Mix", (wide ? 13. : 5.) + stereo * 12},
                                    {"Reverb Time", 35 + 27 * held},
                                    {"Reverb Damping", 42},
                                    {"FX Spread", 78}}));
        }
        ops.add(object({{"op", "fx"}, {"track", idx}, {"chain", var(chain)}}));
    }
    expect(result.notes > 0, "No clear notes or drum hits detected.");
    ops.add(object({{"op", "master"}, {"volume", .94}, {"ceiling_db", -1.25}}));
    ops.add(object({{"op", "range"}, {"start", 0}, {"end", length}}));
    progress(fn, .9, "Building editable tracks");
    return result;
}

inline Estimate write(const juce::File &in, const juce::File &out, const juce::File &cli, Settings settings = {},
                      Progress fn = {})
{
    expect(cli.existsAsFile(), "Mutagen CLI is missing. Install Mutagen Music Studio first.");
    expect(out.hasFileExtension("aims") && !out.exists(),
           "Use a new .aims destination. Existing files are protected.");
    auto result = analyse(in, settings, fn);
    juce::TemporaryFile file(".json");
    expect(file.getFile().replaceWithText(juce::JSON::toString(var(result.operations), true)),
           "Cannot write temporary arrangement.");
    progress(fn, .94, "Saving with Mutagen");
    juce::ChildProcess child;
    expect(child.start(juce::StringArray{cli.getFullPathName(), "--json", "create", "--ops",
                                         file.getFile().getFullPathName(), "--out", out.getFullPathName()}),
           "Could not launch the Mutagen project writer.");
    auto message = child.readAllProcessOutput();
    child.waitForProcessToFinish(-1);
    if (child.getExitCode() != 0 || !out.existsAsFile())
        throw std::runtime_error(
            ("Mutagen could not create the project.\n" + message.substring(0, 650)).toStdString());
    return result;
}
inline String summary(const Estimate &e)
{
    return String(e.tracks) + " tracks, " + String(e.notes) + " notes, " + String(e.bpm, 2) + " BPM\n" +
           (e.confidence < .23 ? "Weak beat detected. Check the tempo and timing.\n" : "") +
           "Review the estimated notes and sounds before mixing.";
}
} // namespace aims::rebuild
