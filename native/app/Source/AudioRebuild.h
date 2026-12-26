#pragma once
#include "VirusProfiles.h"
#include <juce_audio_formats/juce_audio_formats.h>
#include <array>
#include <map>
#include <complex>
#include <numeric>
#include <optional>
#include <vector>
#include <functional>
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include "Fingerprint.h"
#include "ImportTiming.h"
#include "InstrumentMatch.h"
#include "MixFeedback.h"
#include "KickResponse.h"
#include "PresetMatch.h"
#include "StemSeparation.h"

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
    // 0 auto, 1 solo, 2 drums, 3+ an explicitly selected instrument.
    int source = 0;
    stems::Mode separation = stems::Mode::automatic;
    juce::File stemFolder;
    performance::Fingerprint tone;
    std::vector<performance::Fingerprint> library;
    bool audition = true;
    bool skipVocals = false;
    bool drums = true, harmony = true, ghost = true;
    bool circuits = true, detectors = true, masterWidth = true;
    int dynamics = fingerprint::automatic;
    int flanger = fingerprint::automatic, phaser = fingerprint::automatic;
    int delay = fingerprint::automatic, chorus = fingerprint::automatic, space = fingerprint::automatic;
};
struct Estimate
{
    Array<var> operations, matches, dynamics, instruments;
    Array<var> stemInfo;
    var feedback;
    String separation = "direct", separationNote;
    String style = "General";
    String genre = "Unclassified";
    double genreSupport = 0, similarity = 0;
    double sweepMatch = 0, tailMatch = 0;
    int tracks = 0, notes = 0, kitFallbacks = 0;
    int beatsPerBar = 4;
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
    double flux = 0, sideAir = 0;
};
inline double frequency(int k)
{
    return 440 * std::exp2((k - 69) / 12.);
}
struct Note
{
    int start, duration, key, velocity;
};
struct Part
{
    std::vector<Note> notes;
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

} // namespace aims::rebuild
#include "VoiceAnalysis.h"
#include "PulseEffects.h"
#include "MatchEffects.h"
#include "IdentifyFX.h"
#include "PadMap.h"
#include "GrooveArrange.h"
#include "ToneLibrary.h"
#include "InstrumentArrange.h"
namespace aims::rebuild
{
inline std::vector<Slice> scan(juce::AudioFormatReader &reader, const ImportTiming &timing, double seconds,
                               const Progress &fn, std::vector<float> &pulseAudio, Audio &pcm, performance::Signal& signal)
{
    int count = (int)std::ceil(seconds * 100);
    std::vector<Slice> frames((size_t)count);
    Spectrum spec;
    std::array<float, 960> before{};
    const auto rate = reader.sampleRate;
    juce::AudioBuffer<float> carry;
    juce::int64 nextSample = 0;
    // Fixed-memory input blocks with overlap for the 120 ms analysis window.
    for (int start = 0; start < count; start += 800)
    {
        progress(fn, .02 + .23 * start / count, "Analysing attacks and harmonics");
        int len = std::min(count - start, 800);
        juce::int64 origin = (juce::int64)std::llround(start * rate / 100.);
        int margin = (int)std::ceil(rate * .085);
        int size = (int)std::ceil(len * rate / 100.) + margin * 2 + 32;
        juce::AudioBuffer<float> data(2, size);
        data.clear();
        expect(importRead(reader, data, origin - margin, timing.start, timing.length, carry, nextSample,
                          2 * margin + 32), "Cannot decode this audio file.");
        const auto *l = data.getReadPointer(0);
        const auto *r = reader.numChannels == 1 ? l : data.getReadPointer(1);
        signal.append(l+margin, r+margin, start*160, len*160);
        std::vector<float> y((size_t)(std::ceil(len * fs / 100.) + 1700));
        for (int j = 0; j < (int)y.size(); ++j)
        {
            int lo = margin + (int)std::floor((j - 797) * rate / fs),
                hi = margin + (int)std::floor((j - 796) * rate / fs);
            float sum = 0, side = 0;
            for (int h = lo; h < std::max(lo + 1, hi); ++h)
            {
                sum += l[h] + r[h];
                side += l[h] - r[h];
            }
            y[(size_t)j] = .5f * sum / std::max(1, hi - lo);
            int local = j - 797;
            int at = nfft / 2 + (int)std::round(start * fs / 100) + local;
            if (local >= 0 && local < (int)std::round(len * fs / 100) && at < (int)pcm.mono.size())
            {
                pcm.mono[at] = y[(size_t)j];
                if (!pcm.side.empty())
                    pcm.side[at] = .5f * side / std::max(1, hi - lo);
            }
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
            double en = 0, sd = 0, hf = 0, shf = 0;
            for (int h = off; h < off + width; ++h)
            {
                double m = .5 * (l[h] + r[h]), s = .5 * (l[h] - r[h]);
                double hpass = m - (l[h - 1] + r[h - 1]) + .5 * (l[h - 2] + r[h - 2]);
                en += m * m;
                sd += s * s;
                hf += hpass * hpass;
                double highSide = s - (l[h - 1] - r[h - 1]) + .5 * (l[h - 2] - r[h - 2]);
                shf += highSide * highSide;
            }
            u.energy = std::sqrt(en / width);
            u.side = std::sqrt(sd / width);
            u.air = std::sqrt(hf / width);
            u.sideAir = std::sqrt(shf / width);
            if (idx % 2 == 0)
            {
                spec.analyse(y.data() + (int)std::round(j * fs / 100.) + 136);

                for (int k = 5; k < 960; ++k)
                {
                    float a = std::abs(spec.a[k]);
                    double hz = k * fs / nfft;
                    if (hz < 117)
                        u.bass += a * a;
                    if (hz > 135 && hz < 1400)
                        u.mid += a * a;

                    u.flux += std::max(0.f, a - before[k]);
                    before[k] = a;
                }
                u.bass = std::sqrt(u.bass);
                u.mid = std::sqrt(u.mid);
            }
            else
            {
                auto &a = frames[(size_t)idx - 1];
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

} // namespace aims::rebuild
#include "StemArrangement.h"
#include "KitSettings.h"
namespace aims::rebuild
{
inline Estimate analyse(const juce::File &in, Settings settings = {}, Progress fn = {})
{
    // A newly discovered layer can introduce an extra pass while the
    // progress window is open. Preserve cancellation on every callback.
    if(fn)fn=[callback=fn,furthest=0.,mix=needsMixCheck(settings)](double p,const String& stage)mutable{
        if(mix)
        {
            // Leave 24% of the bar for listening to the reconstructed mix.
            if(p<=mixCheckStart)p=.70*p/mixCheckStart;
            else if(p<=mixCheckEnd)p=.70+.24*(p-mixCheckStart)/(mixCheckEnd-mixCheckStart);
            else p=.94+.06*(p-mixCheckEnd)/(1.-mixCheckEnd);
        }
        furthest=std::max(furthest,limit(p));
        return callback(furthest,stage);
    };
    expect(in.existsAsFile(), "Cannot open the input file.");
    expect(settings.delay >= -2 && settings.delay < int(std::size(mutagenFX::delays)) && settings.chorus >= -2 &&
               settings.chorus < int(std::size(mutagenFX::choruses)) && settings.space >= -2 &&
               settings.space < int(std::size(mutagenFX::spaces)) && settings.flanger >= -2 &&
               settings.flanger < int(std::size(mutagenFX::flangers)) && settings.dynamics >= -2 &&
               settings.dynamics < int(std::size(mutagenFX::dynamics)) && settings.phaser >= -2 &&
               settings.phaser < int(std::size(mutagenFX::phasers)),
           "Invalid FX selection.");
    expect(settings.bpm == 0 || (settings.bpm >= 40 && settings.bpm <= 240),
           "Choose a tempo between 40 and 240 BPM.");
    expect(settings.source>=0 && settings.source<performance::pitchedFamilies+6, "Invalid source mode.");
    expect(settings.drums || (settings.source!=2 && settings.source<3+performance::machine),
           "A drums-only source cannot be combined with no drums.");
    const auto requested=settings;
    performance::AuditionSession session;
    juce::AudioFormatManager formats;
    formats.registerBasicFormats();
    std::unique_ptr<juce::AudioFormatReader> reader(formats.createReaderFor(in));
    expect(reader != nullptr, "Unable to decode the file. Try a PCM WAV, FLAC, AIFF or MP3.");
    expect(reader->sampleRate >= 8000 && reader->sampleRate <= 192000 && reader->numChannels >= 1 &&
               reader->numChannels <= 2,
           "Use a mono or stereo recording at 8 to 192 kHz.");
    Estimate result;
    const auto timing = importTiming(in, *reader);
    result.seconds = timing.length / reader->sampleRate;
    expect(result.seconds >= .5 && result.seconds <= 1800,
           "Choose a recording from half a second to 30 minutes long.");
    std::vector<float> pulseAudio;
    Audio pcm;
    pcm.init(result.seconds, reader->numChannels == 2);
    performance::Signal signal(result.seconds,reader->sampleRate,reader->numChannels==2,settings.audition);
    auto frames = scan(*reader, timing, result.seconds, [&](double p,const String& text){
        progress(fn,.36*p,text);
        return true;
    }, pulseAudio, pcm, signal);
    reader.reset();
    int n = (int)frames.size();
    std::vector<double> energy, bottom, air, mid;
    for (auto &u : frames)
    {
        expect(std::isfinite(u.energy + u.side + u.bass + u.air), "Invalid audio data.");
        energy.push_back(std::max(u.energy,.32*u.side));
        bottom.push_back(u.bass);
        air.push_back(u.air);
        mid.push_back(u.mid);
    }
    auto reference = [](const auto &a) {
        return std::max(percentile(a, .96), .17 * *std::max_element(a.begin(), a.end()));
    };
    double rms = reference(energy), lo = reference(bottom), hi = reference(air), body = reference(mid);
    expect(rms > 1.e-5, "No usable signal in the recording.");
    progress(fn, .095, "Estimating tempo and stereo effects");
    auto tempo = grid(frames, settings.bpm);
    result.bpm = tempo.bpm;
    result.confidence = tempo.confidence;
    auto framesFX = fingerprint::envelopes(pcm);
    auto scene = fingerprint::measure(framesFX, nullptr, result.bpm * 8);
    fingerprint::reflections(pcm, scene);
    fingerprint::identify(pcm, scene);
    identifyEffects(settings,scene);
    result.sweepMatch = scene.motionScore;
    result.tailMatch = scene.spaceScore;
    // Two clear, alternating dotted taps can disambiguate a half-speed grid
    // when the kick drops out. Keep a user-supplied tempo authoritative.
    if (settings.bpm == 0 && result.bpm < 90 && scene.measured && std::min(scene.positive, scene.negative) > .13 &&
        std::abs(scene.left * result.bpm / 60000. - .375) < .016 &&
        std::abs(scene.right * result.bpm / 60000. - .75) < .03)
        result.bpm *= 2;
    {
        auto selected=sourceSelection(settings,result.bpm);
        selected.localRacks=&localDrumSettings;
        selected.beatSupport=result.confidence;
        selected.original=&signal;
        auto observations=performance::detect(signal,[&](double p){
            progress(fn,.105+.16*p,"Finding notes, chords and drum hits");
        });
        if(selected.drums && !selected.solo)
            observations.strikes=performance::detectStrikes(signal,[&](double p){
                progress(fn,.265+.014*p,"Listening for layered drum hits");
            });
        auto arrangement=performance::match(signal,observations,selected);
        if(settings.stemFolder==juce::File() &&
           (settings.separation==stems::Mode::automatic || settings.separation==stems::Mode::direct) &&
           performance::adagio::arrange(signal,selected,arrangement,[&](double p){
               progress(fn,.279+.38*p,"Following bowed parts, concert tuning and phrasing");
           }))
        {
            if(!selected.tempoLocked && arrangement.beatSupport>0. && arrangement.tempo>=20.)
            {
                result.bpm=arrangement.tempo;
                result.confidence=arrangement.beatSupport;
            }
            observations.timbre={};
            observations.series={};
            observations.image={};
            writeArrangement(result,arrangement,settings,requested,scene,framesFX,observations,&signal,
                             fn,.66,"Matching the string section to the original dynamics");
            progress(fn,.90,"Building editable string parts");
            return result;
        }
        if(settings.stemFolder==juce::File() && (settings.separation==stems::Mode::automatic ||
           settings.separation==stems::Mode::direct))
            performance::checkIndividual(signal,observations,selected,arrangement,[&](double p){
                progress(fn,.279+.011*p,"Checking individual instrument attacks and decays");
            });
        performance::SourceMap sources;
        const bool uncertain=stems::ambiguous(settings,arrangement,observations);
        if(settings.audition && (stems::wanted(settings,arrangement) || uncertain) && result.seconds>.32)
        {
            sources=performance::identifySources(signal,[&](double p){
                progress(fn,.29+.015*p,"Tracing overlapping instruments in the stereo spectrum");
            });
            selected.sources=&sources;
            auto reviewed=performance::match(signal,observations,selected);
            const auto bass=performance::bassGuitar,sub=performance::bassSynth;
            const auto low=sources.power[bass]+sources.power[sub];
            const auto activity=sources.activity[bass]+sources.activity[sub];
            const bool bassLine=low>.112f && low<.90f && activity>.063f &&
                std::max(sources.presence[bass],sources.presence[sub])>.21f;
            if(reviewed.lines.size()>=2 && (!uncertain || bassLine || observations.positions.size()>=2))
                arrangement=std::move(reviewed);
        }
        // Keep only the target spectra during the stem and audition passes.
        observations.timbre={};
        observations.timbre.shrink_to_fit();
        const auto seats=observations.positions.size();
        const bool compareKeys=settings.audition && seats>=2 && seats<=6 && !observations.stereoAccompaniment;
        if(!compareKeys && (arrangement.lines.empty() || !arrangement.lines.front().drums))
        {
            observations.image={};
            observations.image.shrink_to_fit();
        }
        observations.series={};
        observations.drums={};
        observations.drums.shrink_to_fit();
        observations.strikes={};
        observations.strikes.shrink_to_fit();
        performance::presets::Survey survey;
        const bool passages=settings.audition && selected.requested.program<0 && !selected.requested.custom &&
            !arrangement.pureTone && result.seconds>1.6 &&
            (arrangement.lines.size()>1 || std::any_of(arrangement.lines.begin(),arrangement.lines.end(),
                [](const auto& part){
                    return !part.drums && part.notes.size()>=10 &&
                        (performance::isKeyboard(part.family) || part.family==performance::harp ||
                         part.family==performance::mallets);
                }));
        if(passages)
        {
            survey=performance::presets::listen(signal,[&](double p){
                progress(fn,.305+.015*p,"Checking instrument attacks in the original mix");
            });
            selected.survey=&survey;
        }
        const bool sustainedAtEnd = energy[n-2] + energy[n-3] + energy[n-4] > 1.68*rms;
        performance::checkLoopTempo(arrangement, selected, result.seconds, sustainedAtEnd);
        if (!selected.tempoLocked && arrangement.beatSupport>0.)
        {
            result.bpm=selected.bpm=arrangement.tempo;
            result.confidence=arrangement.beatSupport;
        }
        if(stems::wanted(settings,arrangement) || (uncertain && observations.positions.size()>=2))
        {
            if(stems::rebuild(result,in,timing,settings,requested,pcm,frames,pulseAudio,rms,scene,framesFX,
                              selected,observations,arrangement,fn))
                return result;
        }
        const bool beat=!arrangement.lines.empty() && arrangement.lines.front().drums;
        // Preserve the specialist models on convincing multi-part mixes.
        // Do not send a solo, a kit or a pair of voices through them.
        if (!settings.source && beat && arrangement.layered &&
            groove::arrange(result, settings, pcm, frames, scene, framesFX, fn))
        {
            return result;
        }
        if (settings.source || (!arrangement.lines.empty() && !arrangement.pureTone
            && (!preferPulse(arrangement, result) ||
                (settings.audition && performance::sweep::analyse(signal,arrangement.lines.front())))))
        {
            expect(!arrangement.lines.empty(), "No clear notes or hits for this source. Try Auto.");
            const auto melody=performance::melody::compareSustain(signal,observations,selected,arrangement,
                [&](double p){progress(fn,.32+.43*p,"Comparing the melody with its overtones");});
            if(!melody.compared)
                performance::refine(signal, observations, selected, arrangement, [&](double p) {
                    progress(fn,.363+.387*p,"Comparing bundled instruments, presets and dynamics");
                });
            performance::matchCymbals(signal,signal,observations,selected,arrangement,[&](double p){
                progress(fn,.75+.006*p,"Checking short cymbal attacks against the recording");
            });
            if(settings.audition)
                performance::refineAmbience(signal,observations,sourceSelection(requested,result.bpm),arrangement,
                    settings.space==fingerprint::automatic,settings.chorus==fingerprint::automatic,
                    [&](double p){progress(fn,.756+.054*p,p<.55?"Comparing stereo width and note tails":
                                                "Matching synth controls to the spectrogram");});
            performance::matchSustains(signal,observations,selected,arrangement,[&](double p){
                progress(fn,.81+.03*p,"Checking held chords and short attacks against the recording");
            });
            performance::recheck(observations,selected,arrangement,[&](double p){
                progress(fn,.84+.01*p,"Checking picked notes against the original mix");
            },nullptr,true);
            writeArrangement(result,arrangement,settings,requested,scene,framesFX,observations,&signal,
                             fn,.85,"Matching the rendered mix and expression");
            if(melody.compared && result.feedback.getDynamicObject())
                result.feedback.getDynamicObject()->setProperty("sustained_melody",object({
                    {"before",melody.original},{"trial",melody.revised},{"pitch_fit",melody.pitch},
                    {"accepted",melody.selected}}));
            progress(fn,.90,"Building editable tracks");
            return result;
        }
    }
    double tps = result.bpm * 8;
    int length = (int)std::round(result.seconds * tps);
    auto tick = [&](double pos) { return (int)limit(std::round(pos * tps / 100), 0, length); };
    Part drums;
    auto peak = [&](int i, int range, double Slice::*member) {
        for (int j = std::max(0, i - range); j < std::min(n, i + range + 1); ++j)
            if (frames[j].*member > frames[i].*member || (j < i && frames[j].*member == frames[i].*member))
                return false;
        return true;
    };
    // Keep the measured attack times independent of the tempo grid.

    int kickCount = 0;
    int kick = -100, snare = -100, hat = -100;
    for (int i = 0; i < n; ++i)
    {
        auto &u = frames[i];
        auto &next = frames[std::min(n - 1, i + 4)];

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
            ++kickCount;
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
    auto repeated = recurringKicks(pulseAudio, kickCount, fn);
    if (!repeated.empty())
    {
        // Alternating accents can push autocorrelation to half speed.
        // Override only with a consistent series of measured half-beat kicks.
        if (settings.bpm == 0 && result.bpm <= 96 && repeated.size() >= 24)
        {
            int straight = 0;
            for (size_t j = 1; j < repeated.size(); ++j)
                if (std::abs((repeated[j] - repeated[j - 1]) * result.bpm / 30000. - 1) < .065)
                    ++straight;
            if (straight > .72 * (repeated.size() - 1))
            {
                result.bpm *= 2;
                tps = result.bpm * 8;
                length = (int)std::round(result.seconds * tps);
                for (auto &hit : drums.notes)
                {
                    hit.start = std::min(length - 1, hit.start * 2);
                    hit.duration = std::min(85, length - hit.start);
                }
            }
        }
        std::erase_if(drums.notes, [&](const Note &note) {
            if (note.key == 36)
                return true;
            int sample = (int)std::round(note.start * 1000 / tps);
            auto it = std::lower_bound(repeated.begin(), repeated.end(), sample - 40);
            return note.key == 38 && it != repeated.end() && *it <= sample + 40;
        });
        for (int sample : repeated)
        {

            int start = tick(sample * .1);
            double accent = frames[sample / 10 + 8].energy / rms;
            drums.add(start, std::min(length, start + 85), 36, .45 + .54 * accent, true);
        }
        std::stable_sort(drums.notes.begin(), drums.notes.end(),
                         [](auto &a, auto &b) { return a.start < b.start; });
    }
    auto voices = transcribe(pcm, repeated, rms, settings.harmony, tps, length, fn);
    auto &ops = result.operations;
    ops.add(object({{"op", "tempo"},
                    {"bpm", (int)std::round(result.bpm)},
                    {"points", array({array({0, result.bpm}), array({length, result.bpm})})}}));
    // Match section dynamics over two beats. Keep short-time dynamics in
    // note velocities so that transients do not make the faders pump.
    std::vector<std::pair<int, double>> contour;
    std::vector<double> levels;
    int beat = std::max(1, (int)std::round(6000 / result.bpm));
    for (int i = 0; i < n; i += beat)
    {
        int start = std::max(0, i - beat), end = std::min(n, i + beat);
        double total = std::inner_product(energy.begin() + start, energy.begin() + end, energy.begin() + start, 0.);
        double value = std::sqrt(total / (end - start));
        contour.emplace_back(tick(i), value);
        levels.push_back(value);
    }
    double anchor = std::max(percentile(levels, .87), .08 * rms);
    bool electronic = !voices.empty() && voices.front().seed >= 0;
    if (electronic && settings.drums)
        pulse::percussion(drums, frames, pulse::Clock(tps, repeated, result.seconds), tps, length);
    // Count sustained layers once per beat. Short arpeggios and the
    // separate ambience parts should not duck the bass drum or one another.
    std::vector<double> beds(contour.size() + 1);
    if (electronic)
        for (const auto &voice : voices)
            if (voice.seed >= 0)
            {
                for (const auto &note : voice.notes)
                {
                    if (note.duration < tps * .38)
                        continue;
                    double strength = limit((note.duration / tps - .28) / .62);
                    auto bin = [&](int tick) { return std::min(contour.size(), (size_t)((tick + 240) / 480)); };
                    beds[bin(note.start)] += strength;
                    beds[bin(note.start + note.duration)] -= strength;
                }
            }
    std::partial_sum(beds.begin(), beds.end(), beds.begin());
    // Sustained, bright mixes without a locked drum grid tend to lose
    // level when split into short gated lines. Limit recovery to 3 dB.
    double lift = electronic ? 0. : limit((scene.colour - .34) * 5) * limit((scene.decay - .4) * 5) * 3;
    bool music = false;
    for (int v = -1; v < (int)voices.size(); ++v)
    {
        bool kit = v < 0;
        Voice *voice = kit ? nullptr : &voices[v];
        Part *line = kit ? &drums : static_cast<Part *>(voice);
        if (line->notes.empty())
            continue;
        bool low = !kit && voice->label.contains("Bass /");
        bool wide = !kit && voice->held > .84;
        int idx = result.tracks++;
        String folder = kit ? "beats" : "music";
        if (kit || !music)
            ops.add(object({{"op", "folder"}, {"id", folder}, {"name", kit ? "Rhythm" : "Instruments"}}));
        if (!kit)
            music = true;
        ops.add(object({{"op", "track"},
                        {"name", kit ? String("Drum kit") : voice->label},
                        {"instrument", kit ? "AI VEC1 Drum Pads" : "Virus Synth"}}));
        double stereo = kit ? 0. : voice->stereo, held = kit ? 0. : voice->held;
        double bright = kit ? limit(hi / rms * 1.9) : limit(voice->brightness);
        var params = kit ? object({{"Drum Kit", bright > .42 ? 20 : 10},
                                   {"Drum Master Level", 61},
                                   {"Snare D Level", 29},
                                   {"Closed HH Level", 36},
                                   {"Open HH Level", 29},
                                   {"Bassdrum C Level", 88}})
                         : voice->patch;
        if (kit && electronic)
            params = pulse::kitParameters();
        if (kit && electronic)
            PadMap().resolve(params, result);
        ops.add(object({{"op", "params"}, {"track", idx}, {"values", params}}));
        ops.add(object({{"op", "mix"},
                        {"track", idx},
                        {"volume", kit ? .73 : voice->gain},
                        {"gain_db", electronic && !kit ? (low                                   ? 0.
                                                          : voice->seed >= 0 && voice->seed < 7 ? 2.9
                                                                                                : .8)
                                                       : (kit ? lift * .45 : lift)},
                        {"pan", kit ? 0. : voice->pan},
                        {"folder", folder}}));
        if (contour.size() > 8)
        {
            Array<var> points;
            double fader = kit ? (electronic ? .85 : .83) : voice->gain;
            double scale = electronic ? 1. : kit ? 1.16 : low ? 1.18 : 1.;
            for (auto [at, level] : contour)
            {
                double compensation = std::pow(limit(level / anchor, .17, 1.26), electronic ? .21 : .76);
                if (electronic && !kit && voice->seed >= 0)
                {
                    auto k = (size_t)points.size();
                    double density = (beds[k] * 2 + beds[k + 1] + beds[k ? k - 1 : k]) * .25;
                    double tail = limit((density - .65) * .31);
                    compensation *= std::pow(limit(level / anchor, .16, 1.0), .17 + .35 * tail) / (1 + .57 * tail);
                }
                points.add(array({at, limit(fader * scale * compensation, 0., 1.5)}));
            }
            ops.add(object({{"op", "automation"}, {"track", idx}, {"target", "volume"}, {"points", var(points)}}));
        }
        groove::patterns(result, *line, idx, length);
        if (!kit)
        {
            if (voice->rates.size() > 1)
            {
                auto automate = [&](String param, const Array<var> &points) {
                    ops.add(object({{"op", "automation"},
                                    {"track", idx},
                                    {"target", "vsti_parameter:" + param},
                                    {"points", var(points)}}));
                };
                automate("LFO1 Rate", voice->rates);
                automate("LFO1 Amount", voice->depths);
                if ((double)params["FX Mix"] > .1)
                {
                    automate("FX Mix", voice->wet);
                    automate("FX Intensity", voice->texture);
                }
            }
            if (voice->bends.size() > 1)
                ops.add(object({{"op", "automation"},
                                {"track", idx},
                                {"target", "vsti_parameter:Pitch Offset"},
                                {"points", var(voice->bends)}}));
            if (voice->filter.size() > 1)
                ops.add(object({{"op", "automation"},
                                {"track", idx},
                                {"target", "vsti_parameter:Cutoff"},
                                {"points", var(voice->filter)}}));
        }
        Array<var> chain;
        auto fx = [&](String name, var values) { chain.add(object({{"id", name}, {"values", values}})); };
        if (!kit && voice->seed >= 0)
            pulse::design(fx, *voice, result.bpm);
        else
        {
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
            fx("AI Compressor", object({{"Threshold", electronic ? 85 : 68 - 13 * contrast},
                                        {"Ratio", 4 + 8 * contrast},
                                        {"Comp Attack", kit ? 9 : 5},
                                        {"Comp Release", limit(15000 / result.bpm / 500) * 100},
                                        {"Makeup Gain", 3}}));
            if (!kit && !low)
            {
                auto delay = [&](double beats) { return 100 * limit((60 / result.bpm * beats - .05) / 1.15); };
                if (!wide)
                    fx("AI Delay", object({{"FX Mix", (electronic ? 11 : 4) + 11 * stereo},
                                           {"Delay Time", delay(.5)},
                                           {"Delay Right Time", delay(.75)},
                                           {"Delay Feedback", electronic ? 29 : 22}}));
                fx("AI Reverb", object({{"FX Mix", (wide         ? 13.
                                                    : electronic ? 11.
                                                                 : 5.) +
                                                       stereo * 12},
                                        {"Reverb Time", 35 + 27 * held},
                                        {"Reverb Damping", 42},
                                        {"FX Spread", 78}}));
            }
        }
        if (!kit && (!low || (voice->seed >= 0 && pulse::inserts[voice->seed].mix > 10)))
            result.matches.add(fingerprint::apply(chain, settings, scene,
                                                  fingerprint::measure(framesFX, voice, tps), *voice, idx));
        else if (low && settings.delay == fingerprint::off)
        {
            for (int i = chain.size(); --i >= 0;)
                if (chain[i]["id"].toString() == "AI Delay")
                    chain.remove(i);
        }
        fingerprint::compress(chain, settings, result, idx, fingerprint::measure(framesFX, line, tps),
                              kit    ? fingerprint::Role::drums
                              : low  ? fingerprint::Role::bass
                              : wide ? fingerprint::Role::pad
                                     : fingerprint::Role::melody);
        ops.add(object({{"op", "fx"}, {"track", idx}, {"chain", var(chain)}}));
    }
    expect(result.notes > 0, "No clear notes or drum hits detected.");
    ops.add(object({{"op", "master"}, {"volume", electronic ? 1.12 : 1.29}, {"ceiling_db", -1.25}}));
    ops.add(object({{"op", "range"}, {"start", 0}, {"end", length}}));
    progress(fn, .90, "Building editable tracks");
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
    juce::StringArray effects;
    for (auto &m : e.matches)
        for (auto key : {"delay", "chorus", "flanger", "phaser", "reverb"})
            if (m[key].toString() != "Off")
                effects.addIfNotAlreadyThere(m[key].toString());
    for (auto &m : e.dynamics)
        if (m["model"].toString() != "Off")
            effects.addIfNotAlreadyThere(m["model"].toString());
    return e.style + "  /  " + String(e.tracks) + " tracks, " + String(e.notes) + " notes, " + String(e.bpm, 2) + " BPM\n" +
           (e.separation!="direct" ? e.separation+" / "+e.genre+"\n" : String()) +
           (e.confidence < .23 ? "Weak beat detected. Check the tempo and timing.\n" : "") +
           (e.kitFallbacks > 0 ? "Some local pads were unavailable. The bundled kit is used instead.\n" : "") +
           (effects.isEmpty() ? String() : effects.joinIntoString(", ") + "\n") +
           "Review the editable notes and instrument settings before mixing.";
}
} // namespace aims::rebuild
