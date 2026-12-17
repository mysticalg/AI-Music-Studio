#pragma once
#include "GrooveModel.h"
#include "GroovePatches.h"
#include "GrooveArt.h"
#include "GrooveFine.h"
namespace aims::rebuild::groove
{
// 20 ms acoustic frames. Pitch evidence is expressed relative to a candidate,
// so e.g. the guitar detector can score notes outside its training phrases.
using namespace model;
template <size_t N> using Vec = std::array<float, N>;
template <size_t I, size_t O>
inline Vec<O> dense(const Vec<I> &x, const short (&w)[I + 1][O], bool output = false, bool linear = false)
{
    Vec<O> y{};
    for (size_t j = 0; j < O; ++j)
        y[j] = float(w[I][j]);
    for (size_t k = 0; k < I; ++k)
    {
        if (x[k] == 0)
            continue;
        for (size_t j = 0; j < O; ++j)
            y[j] += float(w[k][j]) * x[k];
    }
    for (auto &v : y)
    {
        v *= 1.f / 8192;
        if (linear)
            continue;
        v = output ? 1.f / (1.f + std::exp(-std::clamp(v, -32.f, 32.f))) : std::max(0.f, v);
    }
    return y;
}
struct Observation
{
    Vec<84> mid{}, side{}, pan{};
    Vec<8> trans{};
    Vec<model::count> likelihood{};
    float scale = 1;
};
struct Band
{
    int lo, hi, k;
    float fraction;
};
inline std::array<Band, 84> grid()
{
    std::array<Band, 84> bands;
    for (int j = 0; j < 84; ++j)
    {
        double f = frequency(24 + j) * nfft / fs;
        int lo = int(std::round(f * std::exp2(-1. / 24)));
        bands[j] = {lo, std::max(lo + 1, int(std::round(f * std::exp2(1. / 24)))), int(f),
                    float(f - std::floor(f))};
    }
    return bands;
}
inline void spectrum(Observation &o, const Spectrum &a, const Spectrum &b)
{
    static const auto bands = grid();
    for (int i = 0; i < 84; ++i)
    {
        auto [lo, hi, k, frac] = bands[i];
        if (k >= 32)
        {
            float best = -1;
            for (int j = lo; j < hi; ++j)
            {
                float score = std::norm(a.a[j]) + std::norm(b.a[j]);
                if (score > best)
                {
                    k = j;
                    best = score;
                }
            }
            frac = 0;
        }
        auto accumulate = [&](int j, float scale) {
            float m = std::abs(a.a[j]), s = std::abs(b.a[j]);
            float l = std::abs(a.a[j] + b.a[j]), r = std::abs(a.a[j] - b.a[j]);
            o.mid[i] += scale * .5f * m;
            o.side[i] += scale * .5f * s;
            o.pan[i] += scale * (l - r) / (l + r + 2.e-7f);
        };
        accumulate(k, 1 - frac);
        if (frac > 0)
            accumulate(k + 1, frac);
    }
}
inline Vec<260> inputs(const Observation &o)
{
    Vec<260> x;
    auto log = [&](float value) { return std::log2(1 + value * o.scale * 256); };
    for (int i = 0; i < 84; ++i)
    {
        x[i] = (log(o.mid[i]) - 3) * .43f;
        x[i + 84] = (log(o.side[i]) - 2) * .43f;
        x[i + 168] = o.pan[i] * std::min(2.7f, log(o.mid[i] + o.side[i]) * .66f);
    }
    for (int j = 0; j < 8; ++j)
        x[252 + j] = (log(o.trans[j]) - 6) * .55f;
    return x;
}
struct Scan
{
    std::vector<Observation> frames;
    std::vector<Vec<art::count>> articulation;
    int genre = -1;
    double confidence = 0;
    int size() const
    {
        return int(frames.size());
    }
    const Observation &at(int i) const
    {
        return frames[size_t(std::clamp(i, 0, size() - 1))];
    }
    float p(int i, int j) const
    {
        if (j >= model::count)
            return articulation[size_t(std::clamp(i, 0, size() - 1))][size_t(j - model::count)];
        return at(i).likelihood[size_t(j)];
    }
    float extra(int i, art::Channel role) const
    {
        return p(i, model::count + int(role));
    }
    void accents(const Progress &fn)
    {
        articulation.resize(frames.size());
        std::vector<Vec<40>> latent(frames.size());
        for (int i = 0; i < size(); ++i)
            latent[size_t(i)] = dense(inputs(at(i)), art::art0);
        for (int i = 0; i < size(); ++i)
        {
            if ((i & 1023) == 0)
                progress(fn, .684 + .004 * i / size(), "Checking drum variations and accents");
            Vec<40 * std::size(history)> x;
            auto out = x.begin();
            for (int offset : history)
            {
                auto &h = latent[size_t(std::clamp(i + offset, 0, size() - 1))];
                out = std::copy(h.begin(), h.end(), out);
            }
            articulation[size_t(i)] = dense(dense(dense(x, art::art1), art::art2), art::art3, true);
        }
    }
    void analyse(const Audio &pcm, const std::vector<Slice> &raw, const Progress &fn)
    {
        frames.resize(raw.size() / 2);
        Spectrum mid, side;
        side.a.fill({});
        std::vector<Vec<56>> compressed(frames.size());
        for (int block = 0; block < size(); block += 1500)
        {
            const int stop = std::min(size(), block + 1500);
            std::vector<double> powers;
            for (int i = block; i < stop; ++i)
                for (int j = 0; j < 2; ++j)
                    powers.push_back(raw[size_t(2 * i + j)].energy);
            float scale = 1.f / float(std::max(1.e-5, percentile(powers, .9)));
            for (int i = block; i < stop; ++i)
            {
                if ((i & 511) == 0)
                    progress(fn, .656 + .014 * i / size(), "Listening for bass, chords and percussion");
                Observation &o = frames[size_t(i)];
                o.scale = scale;
                for (int j = 0; j < 2; ++j)
                {
                    const auto &u = raw[size_t(2 * i + j)];
                    o.trans[j * 4] = float(u.energy);
                    o.trans[j * 4 + 1] = float(u.side);
                    o.trans[j * 4 + 2] = float(u.air);
                    o.trans[j * 4 + 3] = float(u.sideAir);
                }
                int pos = nfft / 2 + int(std::round(i * fs / 50.)) - 661;
                mid.analyse(pcm.mono.data() + pos);
                if (!pcm.side.empty())
                    side.analyse(pcm.side.data() + pos);
                spectrum(o, mid, side);
                compressed[size_t(i)] = dense(inputs(o), beat0);
            }
        }
        int active = 0;
        double probability[2]{};
        for (int i = 0; i < size(); ++i)
        {
            if ((i & 1023) == 0)
                progress(fn, .670 + .014 * i / size(), "Separating overlapping attacks");
            Vec<56 * std::size(history)> x;
            auto dest = x.begin();
            for (int k : history)
            {
                const auto &h = compressed[size_t(std::clamp(i + k, 0, size() - 1))];
                dest = std::copy(h.begin(), h.end(), dest);
            }
            auto &o = frames[size_t(i)];
            o.likelihood = dense(dense(dense(x, beat1), beat2), beat3, true);
            if (o.trans[0] * o.scale > .08f)
            {
                ++active;
                for (int j = 0; j < 2; ++j)
                    probability[j] += o.likelihood[j];
            }
        }
        if (active < 120)
            return;
        auto selected = probability[1] > probability[0] ? 1 : 0;
        confidence = probability[selected] / active;
        if (confidence > .82 && probability[1 - selected] < active * .1)
            genre = selected;
    }
    // MIDI intervals relative to the note. Contrast peaks at onset with
    // nearby frames before and after, retaining the two stereo cues.
    float score(int i, int key, int role) const
    {
        Vec<208> x{};
        for (int j = 0; j < int(std::size(interval)); ++j)
        {
            int k = key + interval[j] - 24;
            if (k < 0 || k >= 84)
            {
                x[j * 3] = -1.35f;
                continue;
            }
            float e[5]{}, s = 0, pan = 0;
            for (int t = 0; t < 5; ++t)
            {
                auto &frame = at(i + context[t]);
                float a = frame.mid[k], b = frame.side[k];
                float v = std::log2(1 + std::sqrt(a * a + b * b) * 650 * frame.scale);
                e[t] = (v - 3) * .45f;
                if (t > 0 && t < 4)
                {
                    float w = std::min(1.f, v * .25f);
                    s += (b / (a + b + 1.e-6f) - .29f) * w;
                    pan += std::clamp(frame.pan[k] * w, -2.f / 3, 2.f / 3);
                }
            }
            x[3 * j] = (e[1] + e[2] + e[3]) / 3;
            x[3 * j + 1] = s;
            x[3 * j + 2] = pan;
            if (j >= 9 && j < 41)
            {
                x[144 + j - 9] = e[1] - e[0];
                x[176 + j - 9] = e[4] - x[3 * j];
            }
        }
        if (role >= 5)
            return dense(dense(dense(x, fine::high0), fine::high1), fine::high2, true)[size_t(role - 5)];
        return dense(dense(dense(x, pitch0), pitch1), pitch2, true)[size_t(role)];
    }
};
} // namespace aims::rebuild::groove
