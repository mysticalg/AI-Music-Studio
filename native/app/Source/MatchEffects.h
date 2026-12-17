#pragma once
namespace aims::rebuild::fingerprint
{
// Cross-correlate the differentiated centre and side signals. A positive
// peak suggests a left reflection, a negative peak suggests a right one.
// Sample a bounded number of windows, with zero padding to avoid wraparound.
inline void reflections(const Audio &pcm, Fingerprint &p)
{
    constexpr int N = 65536, block = N / 2;
    using Z = std::complex<float>;
    int size = int(pcm.mono.size()) - 2 * nfft;
    if (pcm.side.empty() || size < fs * .48 || p.width < .035)
        return;
    std::vector<Z> roots(N / 2), buffer(N), cross(N);
    for (int i = 0; i < N / 2; i++)
        roots[i] = std::polar(1.f, float(-2 * pi * i / N));
    auto fft = [&](std::vector<Z> &x) {
        for (int i = 1, j = 0; i < N; i++)
        {
            int k = N / 2;
            for (; j & k; k /= 2)
                j ^= k;
            j ^= k;
            if (i < j)
                std::swap(x[i], x[j]);
        }
        for (int h = 1; h < N; h *= 2)
            for (int i = 0; i < N; i += 2 * h)
                for (int k = 0; k < h; k++)
                {
                    Z z = x[i + h + k] * roots[k * (N / (2 * h))];
                    x[i + h + k] = x[i + k] - z;
                    x[i + k] += z;
                }
    };
    int count = std::min(14, (size + block - 1) / block), len = std::min(block, size);
    double mm = 0, ss = 0;
    for (int c = 0; c < count; c++)
    {
        int pos = nfft / 2 + c * (size - len) / std::max(1, count - 1);
        for (int i = 0; i < len; i++)
        {
            int k = i + pos;
            float m = pcm.mono[k] - pcm.mono[k - 1], s = pcm.side[k] - pcm.side[k - 1];
            mm += m * m;
            ss += s * s;
            buffer[i] = {m, s};
        }
        std::fill(buffer.begin() + len, buffer.end(), Z{});
        fft(buffer);
        for (int i = 0; i < N; i++)
        {
            Z z = buffer[i], mirror = std::conj(buffer[(N - i) % N]);
            cross[i] += (z + mirror) * std::conj((z - mirror) * Z(0, -.25f));
        }
    }
    if (ss < .0001 * mm || mm < 1e-10)
        return;
    fft(cross);
    double scale = 1. / (N * std::sqrt(mm * ss));
    for (int i = int(.045 * fs); i < std::min(int(fs * 1.15), len / 2); i++)
    {
        double r = cross[i].real() * scale;
        if (r > p.positive)
        {
            p.positive = r;
            p.left = i * 1000. / fs;
        }
        if (-r > p.negative)
        {
            p.negative = -r;
            p.right = i * 1000. / fs;
        }
    }
    // A differentiated signal often has an opposite-signed lobe a sample
    // away. Search outside that transient before accepting the second tap.
    if (std::abs(p.left - p.right) < 3)
    {
        bool keepLeft = p.positive >= p.negative;
        double anchor = keepLeft ? p.left : p.right;
        auto &level = keepLeft ? p.negative : p.positive;
        auto &time = keepLeft ? p.right : p.left;
        level = 0;
        for (int i = int(.045 * fs); i < std::min(int(fs * 1.15), len / 2); i++)
        {
            double ms = i * 1000. / fs, r = (keepLeft ? -1. : 1.) * cross[i].real() * scale;
            if (std::abs(ms - anchor) > 4 && r > level)
            {
                time = ms;
                level = r;
            }
        }
    }
    // Reject the opposite lobe of the same transient and weak accidental peaks.
    if (std::abs(p.left - p.right) < 3 || std::min(p.positive, p.negative) < .045 || p.positive + p.negative < .17)
        return;
    p.measured = true;
    double best = 1e9;
    for (int i = 0; i < int(std::size(delays)); i++)
    {
        const auto &d = delays[i];
        double error = std::abs(std::log(p.left / d.leftMs)) + std::abs(std::log(p.right / d.rightMs));
        if (error < best)
        {
            p.echo = i;
            best = error;
        }
    }
}
// Short high-band envelopes encode stereo movement and post-attack decay.
// Reference points describe mixes, they are not artist or hardware IDs.
struct Frame
{
    double width, level, colour, rms, peak;
};
inline std::vector<Frame> envelopes(const Audio &pcm)
{
    std::vector<Frame> a;
    for (size_t i = nfft / 2; i + 110 < pcm.mono.size() - nfft * 3 / 2; i += 110)
    {
        double mm = 0, ss = 0, dm = 0, ds = 0, peak = 0;
        for (size_t j = i; j < i + 110; j++)
        {
            double m = pcm.mono[j], s = pcm.side.empty() ? 0. : pcm.side[j];
            double x = m - pcm.mono[j - 1], y = pcm.side.empty() ? 0. : s - pcm.side[j - 1];
            peak = std::max(peak, std::abs(m) + std::abs(s));
            mm += m * m;
            ss += s * s;
            dm += x * x;
            ds += y * y;
        }
        double level = std::sqrt(dm) + std::sqrt(ds);
        a.push_back({std::sqrt(ds) / (level + 1e-9), level, level / (std::sqrt(mm) + std::sqrt(ss) + 1e-9),
                     std::sqrt((mm + ss) / 110.), peak});
    }
    return a;
}
enum class Role
{
    drums,
    bass,
    pad,
    melody,
    voice,
    guitar,
    keys,
    sound
};
} // namespace aims::rebuild::fingerprint
#include "DynamicsFit.h"
namespace aims::rebuild::fingerprint
{
inline Fingerprint measure(const std::vector<Frame> &a, const Part *voice, double tps)
{
    Fingerprint f;
    std::vector<double> width, colour, level, decay;
    std::vector<double> peaks, levels, attacks;
    double motion = 0;
    std::vector<bool> active(a.size(), voice == nullptr);
    if (voice)
        for (auto &note : voice->notes)
        {
            int i = int(note.start * fs / (110 * tps)),
                end = i + std::clamp(int(note.duration * fs / (110 * tps)), 6, 38);
            for (; i < end && i < int(active.size()); i++)
                if (i >= 0)
                    active[i] = true;
        }
    for (size_t i = 3; i + 16 < a.size(); i++)
    {
        if (!active[i] || a[i].level < 1e-5)
            continue;
        width.push_back(a[i].width);
        levels.push_back(a[i].rms);
        peaks.push_back(a[i].peak);
        if (i > 5 && a[i].peak > a[i - 1].peak && a[i].peak > a[i + 1].peak)
            attacks.push_back(db(a[i].rms / (a[i - 5].rms + 1.e-8)));
        colour.push_back(a[i].colour);
        level.push_back(a[i].level);
        motion += std::abs(a[i].width - a[i - 3].width);
    }
    if (width.size() < 24)
        return f;
    f.width = percentile(width, .5);
    if (voice)
        phrasing(f, *voice, tps, a);
    f.crest = db(percentile(peaks, .98) / (percentile(levels, .63) + 1.e-8));
    f.range = db(percentile(levels, .95) / (percentile(levels, .18) + 1.e-8));
    f.attack = percentile(attacks, .86);
    f.colour = percentile(colour, .5);
    f.movement = motion / width.size();
    double top = percentile(level, .74);
    for (size_t i = 3; i + 16 < a.size(); i++)
    {
        double peak = a[i].level;
        if (!active[i] || peak < top || peak < a[i - 1].level || peak < a[i + 1].level)
            continue;
        decay.push_back(.5 * (a[i + 8].level + a[i + 16].level) / peak);
        i += 12;
    }
    f.decay = limit(percentile(decay, .5));
    return f;
}
inline int closest(const Fingerprint &f, bool space)
{
    if (f.width < .075)
        return off;
    constexpr double points[][4] = {
        {.386, .059, .41, .276}, {.306, .074, .57, .297}, {.454, .041, .4, .593}, {.286, .043, .67, .596}};
    double best = 12;
    int match = off;
    for (int i = 0; i < 4; i++)
    {
        const auto &q = points[i];
        auto sq = [](double x) { return x * x; };
        double score = sq((f.width - q[0]) / .094) + sq((f.movement - q[1]) / .025) +
                       (space ? 1.6 : .43) * sq((f.decay - q[2]) / .22) + sq((f.colour - q[3]) / .245);
        if (score < best)
        {
            match = i;
            best = score;
        }
    }
    return match;
}
} // namespace aims::rebuild::fingerprint
namespace aims::rebuild::fingerprint
{
// The same plain-unit presets drive plug-in recall and project creation.
// Older writers do not expose Circuit, so use their effective free LFO rate.
inline var modulation(const Motion &q, double mix, int count, double classicRatio, bool circuits)
{
    double hz = q.hz;
    if (!circuits && q.circuit != 0)
        hz /= classicRatio;
    auto values = object({{"FX Mix", mix},
                          {"FX Rate", 100 * limit((hz - .02) / 11.98)},
                          {"FX Intensity", 100. * q.depth},
                          {"FX Colour", 100. * q.colour},
                          {"FX Spread", 100. * q.spread}});
    if (circuits && q.circuit != 0)
        values.getDynamicObject()->setProperty("FX Circuit", 100. * q.circuit / count);
    return values;
}
inline var spaceValues(const Space &q, double mix, bool circuits)
{
    double size = q.size;
    if (!circuits && q.circuit != 0)
        size = limit((.30 * (1. - 1. / mutagenFX::decaySeconds(q.size))) + .48, .1, .93);
    auto values = object({{"FX Mix", mix},
                          {"Reverb Time", 100 * (size - .1) / .9},
                          {"Reverb Damping", 100. * q.damp},
                          {"FX Spread", 100. * q.spread}});
    if (circuits && q.circuit != 0)
        values.getDynamicObject()->setProperty("FX Circuit", 100. * q.circuit / roomCircuits);
    return values;
}
inline var apply(Array<var> &chain, const Settings &settings, const Fingerprint &global, Fingerprint local,
                 const Voice &voice, int track)
{
    if (local.width == 0 && global.width > 0 && local.colour == 0)
        local = global;
    int style = closest(local, false);
    int d = settings.delay, c = settings.chorus, r = settings.space;
    bool seeded = voice.seed >= 0;
    bool broad = voice.held > .84;
    auto original = [&](String id) {
        for (auto &fx : chain)
            if (fx["id"].toString() == id)
                return fx["values"];
        return var{};
    };
    var oldDelay = original("AI Delay"), oldChorus = original("AI Chorus"), oldRoom = original("AI Reverb");
    if (d == automatic)
    {
        d = global.measured ? global.echo : (style == 2 || style == 3 ? style : off);
        if (!global.measured && ((broad && local.width < .36) || local.width < .17))
            d = off;
    }
    if (c == automatic)
    {
        c = style;
        if (local.width < .18 || (seeded && oldChorus.isVoid() && local.width < .37))
            c = off;
    }
    if (r == automatic)
        r = closest(local, true);
    Array<var> next;
    auto add = [&](String name, var values) { next.add(object({{"id", name}, {"values", values}})); };
    for (auto &item : chain)
    {
        auto id = item["id"].toString();
        if (id == "AI Parametric EQ" || id == "AI Compressor")
            next.add(item);
    }
    if (c >= 0)
    {
        auto &q = choruses[c];
        double mix = q.mix * 100;
        if (settings.chorus == automatic)
        {
            mix *= limit(.34 + 1.35 * local.width, .45, 1.05);
            if (!oldChorus.isVoid())
                mix = .52 * mix + .48 * double(oldChorus["FX Mix"]);
            else if (seeded)
                mix *= global.measured ? .52 : .84;
            if (!global.measured && !seeded)
                mix *= 1.4;
        }
        add("AI Chorus", modulation(q, mix, chorusCircuits, 1., settings.circuits));
    }
    auto motion = [&](String id, int which, const auto &bank, int count, double ratio) -> String {
        if (which == automatic)
        {
            auto saved = original(id);
            if (saved.isVoid())
                return "Off";
            add(id, saved);
            return "Studio " + id.substring(3);
        }
        if (which == off)
            return "Off";
        const auto &profile = bank[which];
        add(id, modulation(profile, 100. * profile.mix, count, ratio, settings.circuits));
        return profile.label;
    };
    String flange = motion("AI Flanger", settings.flanger, flangers, flangerCircuits, .59);
    String phaseName = motion("AI Phaser", settings.phaser, phasers, phaserCircuits, .75);
    double left = 0, right = 0;
    // Do not replace an established stereo rhythm with an unconfirmed slap.
    bool keep = d >= 0 && settings.delay == automatic && !global.measured && seeded && !oldDelay.isVoid();
    if (keep)
    {
        add("AI Delay", oldDelay);
        left = 50 + 11.5 * double(oldDelay["Delay Time"]);
        right = 50 + 11.5 * double(oldDelay["Delay Right Time"]);
    }
    else if (d >= 0)
    {
        auto &q = delays[d];
        left = q.leftMs;
        right = q.rightMs;
        double mix = q.mix * 100, regen = q.leftRegen;
        if (settings.delay == automatic)
        {
            if (global.measured)
            {
                left = global.left;
                right = global.right;
                if (seeded && !oldDelay.isVoid())
                {
                    mix = double(oldDelay["FX Mix"]);
                    regen = .01 * .92 * double(oldDelay["Delay Feedback"]);
                }
                else
                    mix *= limit(.28 + global.positive + global.negative, .32, .87);
            }
            else
            {
                // A short reflection can be subtle even on a very wide mix.
                // Retain enough of the existing stereo return on wide synth layers.
                double width = limit((local.width - .21) / .23);
                mix *= .78 + width * .4;
                if (!oldDelay.isVoid())
                    mix += width * (limit(double(oldDelay["FX Mix"]) * 1.13, 15, 54) - mix);
            }
        }
        auto coarse = [](double ms) { return limit(std::round(ms / 10) * 10, 50, 1200); };
        auto cutoff = [](double hz) { return 100 * std::pow((hz - 80) / 17920., .35); };
        auto values = object({{"FX Mix", mix},
                              {"Delay Time", 100 * (coarse(left) - 50) / 1150},
                              {"Delay Right Time", 100 * (coarse(right) - 50) / 1150},
                              {"Delay Left Fine", limit(50 + 10 * (left - coarse(left)), 0, 100)},
                              {"Delay Right Fine", limit(50 + 10 * (right - coarse(right)), 0, 100)},
                              {"Delay Feedback", 100 * regen / .92},
                              {"Delay Right Feedback", 100 * regen * q.rightRegen / q.leftRegen / .92},
                              {"Delay Pattern", q.stagger ? 100 : 0},
                              {"Delay Left Cutoff", cutoff(q.leftHz)},
                              {"Delay Right Cutoff", cutoff(q.rightHz)}});
        const bool automaticTaps = settings.delay == automatic && global.measured && d == 0 &&
                                   std::abs(left / q.leftMs - 1.) < .12 && std::abs(right / q.rightMs - 1.) < .12;
        if (settings.ghost && (settings.delay == 0 || automaticTaps))
            values.getDynamicObject()->setProperty("Delay Taps", 100);
        add("AI Delay", values);
    }
    for (auto &item : chain)
        if (item["id"].toString() == "AI Overdrive")
            next.add(item);
    if (r >= 0)
    {
        auto &q = spaces[r];
        double mix = 100. * q.mix;
        if (settings.space == automatic)
        {
            mix *= limit(.58 + .62 * local.decay + .16 * voice.held, .55, 1.16);
            if (!oldRoom.isVoid())
                mix = .38 * mix + .62 * double(oldRoom["FX Mix"]);
        }
        add("AI Reverb", spaceValues(q, mix, settings.circuits));
    }
    chain.swapWith(next);
    return object({{"track", track},
                   {"part", voice.label},
                   {"delay", keep    ? "Tempo delay"
                             : d < 0 ? "Off"
                                     : delays[d].label},
                   {"left_ms", left},
                   {"right_ms", right},
                   {"timing", keep                          ? "tempo"
                              : d < 0                       ? "off"
                              : settings.delay != automatic ? "selected"
                              : global.measured             ? "measured"
                                                            : "estimated"},
                   {"chorus", c < 0 ? "Off" : choruses[c].label},
                   {"flanger", flange},
                   {"phaser", phaseName},
                   {"reverb", r < 0 ? "Off" : spaces[r].label}});
}
} // namespace aims::rebuild::fingerprint

namespace aims::rebuild::fingerprint
{

// These are observations of the mix around note starts, never the isolated
// source track. Use a conservative amount and leave unsupported parts dry.
inline int selectDynamics(const Fingerprint &f, Role role)
{
    if (f.crest <= 0)
        return off;
    if (role == Role::voice)
        return f.attack > 8 && f.decay < .63 ? 0 : 1;
    if (role == Role::drums)
    {
        if (f.colour > .62 && f.attack > 6.8)
            return 8;
        if (f.crest > 14 && f.decay < .41)
            return 0;
        if (f.width < .22 && f.decay < .61)
            return 3;
        return f.crest < 6.5 ? 5 : 4;
    }
    if (role == Role::bass)
    {
        if (f.attack > 8. && f.crest > 13.)
            return 10;
        return f.range > 10 || f.decay < .57 ? 3 : 6;
    }
    if (role == Role::keys)
        return f.range > 9. ? 9 : 5;
    if (role == Role::melody && f.range > 14. && f.colour > .54 && f.width > .25)
        return 11;
    if (role == Role::pad)
        return f.range > 12 ? 1 : f.colour < .35 ? 2 : 5;
    if (role == Role::guitar)
        return f.attack > 6 ? 0 : 3;
    if (f.crest > 15 && f.range > 14)
        return 7;
    if (f.attack > 6 && f.decay < .52)
        return 0;
    if (f.range < 6)
        return 5;
    return f.decay > .76 ? 1 : 6;
}

inline void compress(Array<var> &chain, const Settings &settings, Estimate &result, int track,
                     const Fingerprint &local, Role role)
{
    int id = settings.dynamics;
    int index = -1;
    for (int i = 0; i < chain.size(); ++i)
        if (chain[i]["id"].toString() == "AI Compressor")
        {
            index = i;
            break;
        }
    const bool infer = id == automatic;
    if (infer)
    {
        id = fitDynamics(local, role, selectDynamics(local, role));
        if (index < 0 && (role == Role::sound || (role != Role::voice && local.crest < 12. && local.range < 12.)))
            id = off;
    }
    if (id < 0)
    {
        if (index >= 0 && !infer)
            chain.remove(index);
        result.dynamics.add(object({{"track", track}, {"model", infer && index >= 0 ? "Classic" : "Off"}}));
        return;
    }
    const auto &d = dynamics[id];
    double threshold = d.threshold, mix = d.mix, makeup = d.makeup, release = d.release;
    if (infer)
    {
        // Respect the hand-tuned insert gain and threshold when present.
        // Trim wet gain for additional parallel compression on a new part.
        auto former = index >= 0 ? chain[index]["values"] : var();
        auto value = [&](const char *key, double fallback) {
            return former.hasProperty(key) ? double(former[key]) : fallback;
        };
        if (local.gapMs > 0.)
        {
            const double rate = recoveryTarget(local, role) / estimatedRecovery(responses[id], local);
            release = limit(d.release * limit(std::sqrt(rate), .67, 1.43), 5., 500.);
        }
        double amount = limit((local.range + local.crest - 10.) / 20.);
        auto seed = -48. + .48 * value("Threshold", 67.);
        threshold = id == 7 ? d.threshold : .73 * seed + .27 * d.threshold + (1. - amount) * 1.5;
        makeup = index >= 0 ? .24 * value("Makeup Gain", 5.) : .45 * makeup;
        mix = index >= 0 ? value("FX Mix", 100.) * .01 * (.68 + .28 * amount) : .25 + .18 * amount;
    }
    auto values = object({{"Threshold", 100. * limit((threshold + 48.) / 48.)},
                          {"Ratio", 100. * (d.ratio - 1) / 19.},
                          {"Comp Attack", 100. * limit((d.attack - .1) / 199.9)},
                          {"Comp Release", 100. * limit((release - 5.) / 495.)},
                          {"Makeup Gain", 100. * limit(makeup / 24.)},
                          {"FX Mix", 100. * mix}});
    if (settings.detectors)
        values.getDynamicObject()->setProperty("Dynamics Model", 100. * d.model / std::size(dynamics));
    if (index >= 0)
        chain.getReference(index).getDynamicObject()->setProperty("values", values);
    else
    {
        const bool eqFirst = chain.size() > 0 && chain[0]["id"].toString() == "AI Parametric EQ";
        chain.insert(eqFirst ? 1 : 0, object({{"id", "AI Compressor"}, {"values", values}}));
    }
    result.dynamics.add(object({{"track", track},
                                {"model", d.label},
                                {"mode", infer ? "estimated" : "selected"},
                                {"detector", settings.detectors ? "profile" : "classic"},
                                {"release_ms", release},
                                {"median_spacing_ms", local.gapMs},
                                {"note_ms", local.noteMs},
                                {"early_drop_db", local.dropDb},
                                {"crest_db", local.crest},
                                {"range_db", local.range},
                                {"attack_db", local.attack}}));
}
} // namespace aims::rebuild::fingerprint
