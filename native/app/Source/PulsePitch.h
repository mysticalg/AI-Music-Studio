#pragma once
namespace aims::rebuild::pulse
{
constexpr int first = 24, keys = 80, spectrumSize = 986;
struct Clock
{
    double step = 0, strength = 0;
    std::vector<int> ms;
    Clock(double tps, const std::vector<int> &hits, double seconds)
    {
        if (hits.size() < 32 || seconds < 24)
            return;
        step = 120000 / tps;
        std::complex<double> center{}, half{};
        for (auto x : hits)
        {
            center += std::polar(1., 2 * pi * x / step);
            half += std::polar(1., pi * x / step);
        }
        strength = std::min(std::abs(center), std::abs(half)) / hits.size();
        if (strength < .43)
            return;
        double start = std::arg(center) * step / (2 * pi);
        double drift = 0;
        for (double pos = start; pos < seconds * 1000.; pos += step)
        {
            double sum = 0, mass = 0;
            for (auto it = std::lower_bound(hits.begin(), hits.end(), pos - 9200);
                 it != hits.end() && *it < pos + 9200; ++it)
            {
                double shift = std::remainder(*it - pos, step);
                if (std::abs(shift - drift) > .33 * step)
                    continue;
                double weight = 1 - std::abs(*it - pos) / 9300;
                sum += weight * shift;
                mass += weight;
            }
            if (mass > 1.3)
                drift = .76 * drift + .24 * sum / mass;
            ms.push_back((int)std::round(pos + drift));
        }
    }
};
struct Bin
{
    float power = 0, mid = 0, side = 0, neighbor = 0, tune = 0, pan = 0;
};
struct Row
{
    std::array<Bin, keys> note{};
    std::array<float, spectrumSize> power{};
    double low = 0, body = 0, top = 0;
};
inline void spectrum(Row &r, Spectrum &mid, Spectrum &side, const Audio &pcm, int ms)
{
    int index = nfft / 2 + (int)std::round(ms * fs / 1000) - 661;
    index = std::clamp(index, 0, (int)pcm.mono.size() - 1323);
    mid.analyse(pcm.mono.data() + index);
    if (!pcm.side.empty())
        side.analyse(pcm.side.data() + index);
    for (int b = 3; b < spectrumSize; ++b)
    {
        double sq = std::norm(mid.a[b]) + .75 * std::norm(side.a[b]);
        r.power[b] = (float)std::sqrt(sq);
        (b < 25 ? r.low : b < 102 ? r.body : r.top) += sq;
    }
    r.low = std::sqrt(r.low);
    r.body = std::sqrt(r.body);
    r.top = std::sqrt(r.top);
    for (int j = 0; j < keys; ++j)
    {
        double f = frequency(j + first) * nfft / fs;
        auto &x = r.note[j];
        int b = (int)std::round(f), range = (int)std::floor(.022 * f + .65);
        for (int h = b - range; h <= b + range; ++h)
            if (r.power[h] > x.power)
            {
                x.power = r.power[h];
                x.mid = std::abs(mid.a[h]);
                x.side = std::abs(side.a[h]);
                double a = std::abs(mid.a[h] + side.a[h]), c = std::abs(mid.a[h] - side.a[h]);
                x.pan = (float)((c - a) / (c + a + .000001));
                double l = db(r.power[h - 1]), m = db(x.power), rr = db(r.power[h + 1]);
                double peak = h + limit(.5 * (rr - l) / (2 * m - rr - l + 1.e-8), -.5, .5);
                x.tune = (float)limit(12 * std::log2(peak / f), -1, 1);
            }
        int delta = std::max(3, (int)(f * .048));
        x.neighbor = (r.power[b - delta] + r.power[b + delta]) * .5f;
    }
}
inline double amplitude(const Row &row, double bin)
{
    if (bin < 3 || bin >= spectrumSize - 2)
        return 0;
    int b = (int)std::round(bin);
    int w = (int)limit(bin * .013 + 1, 1, 11);
    double a = 0;
    for (int h = std::max(3, b - w); h <= std::min(spectrumSize - 1, b + w); ++h)
        a = std::max(a, row.power[h] * (1. - .28 * std::abs(h - bin) / (w + .5)));
    return a;
}
struct Features
{
    std::array<float, 48> x{};
    std::array<double, 10> harmonics{};
};
inline Features measure(const std::vector<Row> &rows, int i, int j, double rms, double typical)
{
    auto &r = rows[i];
    auto &a = r.note[j];
    auto at = [&](int step) -> const Bin & { return rows[std::clamp(i + step, 0, (int)rows.size() - 1)].note[j]; };
    Features f;
    int index = 0;
    auto push = [&](double v) { f.x[index++] = (float)limit(v, -5., 5.); };
    auto logRatio = [&](double x, double y) { return std::log2((x + .004 * rms) / (y + .004 * rms)); };
    auto ratio = [&](double x) { push(logRatio(x, a.power)); };
    double hz = frequency(j + first), bin = hz * nfft / fs;
    push(limit(std::log2(hz / 200.) * .55, -1.1, 1.75));
    push(logRatio(a.power, rms));
    ratio(a.neighbor);
    ratio(a.mid);
    ratio(a.side);
    push(std::abs(a.tune));
    push(std::abs(a.pan));
    ratio(r.low);
    ratio(r.body);
    ratio(r.top);
    ratio(typical);
    for (int k : {-2, -1, 1, 2})
        ratio(r.note[std::clamp(j + k, 0, keys - 1)].power);
    for (int k : {-4, -3, -2, -1, 1, 2, 3, 4})
        ratio(at(k).power);
    double ref = 0;
    for (int k : {8, 16, 32, 64})
    {
        double sum = 0, w = 0;
        for (int p : {-k, k})
            if (i + p >= 0 && i + p < (int)rows.size())
            {
                sum += at(p).power;
                w++;
            }
        double value = w > 0 ? sum / w : a.power;
        push(logRatio(value, rms));
        ref += value;
    }
    ratio(ref * .25);
    double total = 0;
    for (int h = 1; h <= 10; ++h)
    {
        auto v = h == 1 ? a.power : amplitude(r, bin * h);
        if (h <= 7 && h > 1)
            ratio(v);
        f.harmonics[h - 1] = std::min(v, a.power * 1.7);
        total += f.harmonics[h - 1] * f.harmonics[h - 1];
    }
    for (double &h : f.harmonics)
        h /= std::sqrt(total + 1.e-12);
    for (int h : {2, 3, 4})
        ratio(amplitude(r, bin / h));
    for (int k : {-1, 1})
        for (int h : {2, 3, 4})
            ratio(amplitude(rows[std::clamp(i + k, 0, (int)rows.size() - 1)], bin * h));
    for (int k : {-1, 1})
        push(std::abs(at(k).tune));
    double peak = 0;
    for (int k = -5; k <= 5; ++k)
        peak = std::max<double>(peak, at(k).power);
    ratio(peak);
    push(logRatio(r.body, rms));
    push(logRatio(r.top, rms));
    jassert(index == 48);
    return f;
}
inline std::vector<Row> analyse(const Audio &pcm, const Clock &clock, const Progress &fn)
{
    std::vector<Row> rows(clock.ms.size());
    Spectrum mid, side;
    side.a.fill({});
    for (int i = 0; i < (int)rows.size(); ++i)
    {
        if (i % 300 == 0)
            progress(fn, .802 + .013 * i / rows.size(), "Following repeated phrases");
        spectrum(rows[i], mid, side, pcm, clock.ms[i] + (int)(clock.step * .37));
    }
    return rows;
}
inline std::array<double, keys> levels(const std::vector<Row> &rows)
{
    std::array<double, keys> levels{};
    for (auto &row : rows)
        for (int j = 0; j < keys; ++j)
            levels[j] += row.note[j].power / rows.size();
    return levels;
}
} // namespace aims::rebuild::pulse
