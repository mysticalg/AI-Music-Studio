#pragma once
#include "FxSignatures.h"

namespace aims::rebuild::fingerprint
{
// Offline, windowed mid-to-side transfer measurement. An FFT of the cross
// spectrum estimates signed delay lags with less dependence on source timbre.
struct Correlator
{
    using Z = std::complex<float>;
    int size;
    std::vector<float> window, power;
    std::vector<Z> roots, mid, side, cross;
    std::vector<int> order;
    explicit Correlator(int n) : size(n), window(n), power(n), roots(n / 2), mid(n), side(n), cross(n), order(n)
    {
        for (int i = 0; i < n; ++i)
        {
            if (i < n / 2)
                roots[i] = std::polar(1.f, float(-2 * pi * i / n));
            order[i] = (order[i / 2] / 2) + (i % 2) * n / 2;
            window[i] = float(.5 - .5 * std::cos(2 * pi * i / (n - 1)));
        }
    }
    void fft(std::vector<Z> &x) const
    {
        for (int i = 1; i < size; ++i)
            if (i < order[i])
                std::swap(x[i], x[order[i]]);
        for (int h = 1; h < size; h *= 2)
            for (int i = 0; i < size; i += 2 * h)
                for (int j = 0; j < h; ++j)
                {
                    Z v = x[i + j + h] * roots[j * size / (2 * h)];
                    x[i + j + h] = x[i + j] - v;
                    x[i + j] += v;
                }
    }
    float read(const Audio &pcm, int pos, bool sum)
    {
        for (int i = 0; i < size; ++i)
        {
            mid[i] = pcm.mono[size_t(pos + i)] * window[i];
            side[i] = pcm.side[size_t(pos + i)] * window[i];
        }
        fft(mid);
        fft(side);
        float total = 0;
        for (int i = 0; i < size; ++i)
        {
            auto m = std::norm(mid[i]);
            total += m;
            float d = m + std::norm(side[i]);
            auto c = side[i] * std::conj(mid[i]);
            if (sum)
            {
                cross[i] += c;
                power[i] += d;
            }
            else
            {
                cross[i] = c;
                power[i] = d;
            }
        }
        return total / size;
    }
    void response(float regulariser)
    {
        for (int i = 0; i < size; ++i)
            cross[i] = std::conj(cross[i]) / (power[i] + regulariser + 1.e-9f);
        fft(cross);
    }
    float inverseNorm(int first, int end) const
    {
        float sum = 0;
        for (int i = first; i < end; ++i)
            sum += cross[i].real() * cross[i].real();
        return sum > 1.e-12f ? 1.f / std::sqrt(sum) : 0.f;
    }
};

inline std::array<float, 4> spacesAt(const Audio &pcm, int start, int length)
{
    Correlator c(4096);
    float sum = 0;
    for (int pos = 0; pos + c.size <= length; pos += 1024)
        sum += c.read(pcm, start + pos, true);
    c.response(.002f * sum);
    float norm = c.inverseNorm(120, 1750) / 1024.f;
    std::array<float, 4> scores{};
    for (int i = 120; i < 1750; ++i)
        for (int j = 0; j < 4; ++j)
            scores[j] += norm * c.cross[i].real() * signature::room[j][i - 120];
    return scores;
}

inline std::array<float, 10> motionAt(const Audio &pcm, int start, int length)
{
    Correlator c(512);
    constexpr int hop = 220, phases = signature::phases;
    using Row = std::array<float, 224>;
    struct Frame
    {
        Row lags;
        float level;
    };
    std::vector<Frame> frames;
    std::vector<double> levels;
    for (int pos = 0; pos + c.size <= length; pos += hop)
    {
        auto &frame = frames.emplace_back();
        frame.level = c.read(pcm, start + pos, false);
        levels.push_back(frame.level);
        c.response(.005f * frame.level);
        float norm = c.inverseNorm(1, 224);
        for (int i = 1; i < 224; ++i)
            frame.lags[size_t(i)] = c.cross[i].real() * norm;
    }
    const auto gate = std::max(1.e-7, percentile(levels, .83) * .0025);
    std::array<float, 10> scores{};
    // Fold short responses by each candidate's LFO rate. Search all starting
    // phases. Silence is skipped without closing the elapsed time gap.
    std::vector<Row> bank(phases);
    for (int k = 0; k < 10; ++k)
    {
        double rate = k < 4 ? choruses[k + 4].hz : k < 7 ? flangers[k - 4].hz : phasers[k - 7].hz;
        std::fill(bank.begin(), bank.end(), Row{});
        int active = 0;
        for (int i = 0; i < int(frames.size()); ++i)
        {
            if (frames[i].level < gate)
                continue;
            ++active;
            int phase = int((i * hop + 256) * rate * phases / fs + .5) % phases;
            auto &row = bank[size_t(phase)];
            for (int j = 1; j < 224; ++j)
                row[size_t(j)] += frames[i].lags[size_t(j)];
        }
        if (active < 24)
            continue;
        float best = 0;
        for (int offset = 0; offset < phases; ++offset)
        {
            float score = 0;
            for (int i = 0; i < phases; ++i)
            {
                const auto &row = bank[size_t(i)];
                for (auto tap : signature::motion[k][(i + offset) % phases])
                    score += row[tap.lag] * tap.gain;
            }
            best = std::max(best, score);
        }
        scores[k] = best / (127.f * active);
    }
    return scores;
}

inline void identify(const Audio &pcm, Fingerprint &result)
{
    int samples = int(pcm.mono.size()) - 2 * nfft;
    if (samples < fs * 2.4 || pcm.side.empty())
        return;
    const int length = std::min(int(fs * 6), samples);
    int count = std::min(3, samples / length);
    std::array<float, 10> moving{};
    std::array<float, 4> tails{};
    for (int i = 0; i < count; ++i)
    {
        int start = nfft / 2 + i * (samples - length) / std::max(1, count - 1);
        auto a = spacesAt(pcm, start, length);
        auto b = motionAt(pcm, start, length);
        for (int j = 0; j < 4; ++j)
            tails[j] = std::max(tails[j], a[j]);
        for (int j = 0; j < 10; ++j)
            moving[j] = std::max(moving[j], b[j]);
    }
    auto room = std::max_element(tails.begin(), tails.end());
    if (*room > .31f)
    {
        result.spaceScore = *room;
        result.spaceProfile = 4 + int(room - tails.begin());
    }
    auto top = std::max_element(moving.begin(), moving.end());
    float strength = *top;
    int best = int(top - moving.begin());
    *top = 0;
    const auto second = *std::max_element(moving.begin(), moving.end());
    // A weak or ambiguous signature must leave the current recipe alone.
    if (strength < (best == 3 ? .135f : .205f) || strength < 1.24f * second + .015f)
        return;
    result.motionScore = strength;
    if (best < 4)
        result.chorusProfile = 4 + best;
    else if (best < 7)
        result.flangeProfile = best - 4;
    else
        result.phaseProfile = best - 7;
}
} // namespace aims::rebuild::fingerprint
