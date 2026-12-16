#pragma once
// Included after the shared spectral analysis primitives.
namespace aims::rebuild
{
struct Partial
{
    double midi = 0, amp = 0, pan = 0, width = 0, clarity = 0;
    std::array<double, 10> h{};
};
struct Event
{
    int key = 0, first = 0, last = 0;
    double tuning = 0, amp = 0, pan = 0, width = 0, attack = 0, sustain = 0, tail = 0;
    std::array<double, 10> h{};
    double sweep = 0, glide = 0;
};
struct Voice : Part
{
    std::vector<Event> events;
    var patch;
    String label;
    double gain = 0, pan = 0, stereo = 0, brightness = 0, held = 0, cutoff = 0;
    Array<var> filter, bends;
};
struct Audio
{
    std::vector<float> mono, side;
    void init(double seconds, bool stereo)
    {
        mono.resize((size_t)std::ceil(fs * seconds) + 2 * nfft);
        if (stereo)
            side.resize(mono.size());
    }
    // Reduce coherent kick bleed for the pitch detector only.
    void removePulse(const std::vector<int> &hits)
    {
        if (hits.size() < 10)
            return;
        constexpr int len = 2160;
        std::array<double, len> pulse{};
        for (int ms : hits)
        {
            auto start = nfft / 2 + (int)std::round(ms * fs / 1000);
            for (int j = 0; j < len; ++j)
                pulse[j] += mono[start + j] / (double)hits.size();
        }
        double den = 1.e-9;
        for (int j = 0; j < len; ++j)
        {
            pulse[j] *= limit((len - j) / 260.);
            den += pulse[j] * pulse[j];
        }
        for (int ms : hits)
        {
            auto start = nfft / 2 + (int)std::round(ms * fs / 1000);
            double dot = 0;
            for (int j = 0; j < len; ++j)
                dot += mono[start + j] * pulse[j];
            double scale = limit(dot / den, 0, 1.35);
            for (int j = 0; j < len; ++j)
                mono[start + j] -= (float)(scale * pulse[j]);
        }
    }
};
using PitchFrame = std::vector<Partial>;
struct Peak
{
    double hz, amp, clarity, pan, width;
};
inline double pitch(double hz)
{
    return 69 + 12 * std::log2(hz / 440.);
}
inline PitchFrame partials(const Spectrum &mono, const Spectrum &side, bool stereo, double floor)
{
    constexpr int bins = 1000;
    std::array<double, bins> power{};
    for (int j = 0; j < bins; ++j)
        power[j] = std::sqrt(std::norm(mono.a[j]) + (stereo ? .70 * std::norm(side.a[j]) : 0.));
    std::vector<Peak> peaks;
    for (int b = 6; b < bins - 5; ++b)
    {
        double v = power[b];
        if (v < floor * .11 || v < power[b - 1] || v <= power[b + 1])
            continue;
        double l = db(power[b - 1]), m = db(v), r = db(power[b + 1]);
        double z = limit(.5 * (r - l) / (2 * m - r - l + 1.e-8), -.5, .5);
        double freq = (b + z) * fs / nfft;
        double left = std::abs(mono.a[b] + side.a[b]), right = std::abs(mono.a[b] - side.a[b]);
        double pan = stereo ? (right - left) / (right + left + 1.e-8) : 0;
        double width = stereo ? limit(std::abs(side.a[b]) / (v + 1.e-9) - std::abs(pan)) : 0.;
        double clarity =
            limit(1. - .5 * (std::min(power[b - 4], power[b - 3]) + std::min(power[b + 4], power[b + 3])) / v);
        peaks.push_back({freq, v, clarity, pan, width});
    }
    PitchFrame cand;
    for (auto &base : peaks)
    {
        if (base.hz > 3100)
            break;
        if (base.amp < floor * .56 || base.clarity < .12)
            continue;
        Partial a;
        a.midi = pitch(base.hz);
        a.pan = base.pan;
        a.width = base.width;
        a.h[0] = base.amp;
        a.clarity = base.clarity;
        double energy = base.amp * base.amp, weight = base.amp, center = base.amp * a.midi;
        for (int h = 2; h <= 10; ++h)
        {
            double hz = base.hz * h;
            if (hz >= 5250)
                break;
            double tolerance = std::max(6., std::min(.35 * base.hz, hz * .019 + (base.hz < 125 ? h * .95 : 0.)));
            auto j = std::lower_bound(peaks.begin(), peaks.end(), hz - tolerance,
                                      [](const Peak &p, double f) { return p.hz < f; });
            const Peak *hit = nullptr;
            for (; j != peaks.end() && j->hz <= hz + tolerance; ++j)
                if (!hit || j->amp > hit->amp)
                    hit = &*j;
            if (!hit)
                continue;
            double amp = hit->amp * limit(1.24 - 2.8 * std::abs(hit->pan - a.pan), .04, 1.);
            a.h[h - 1] = std::min(amp, base.amp * 1.6);
            energy += a.h[h - 1] * a.h[h - 1];
            double w = std::min(amp, base.amp) * hit->clarity;
            center += w * pitch(hit->hz / h);
            weight += w;
        }
        a.midi = center / weight;
        a.amp = std::sqrt(energy);
        if (a.amp < floor || a.midi < 24 || a.midi > 103)
            continue;
        for (double &x : a.h)
            x /= a.amp;
        cand.push_back(a);
    }
    // Assign harmonics to their likely fundamentals. A simultaneous octave
    // survives when it has independent energy, position or a different attack.
    std::vector<double> scores;
    for (auto &c : cand)
    {
        double score = c.amp * (.47 + .53 * c.clarity) * (.78 + .22 * c.h[0]);
        for (size_t j = 0; j < scores.size(); ++j)
        {
            auto &b = cand[j];
            double ratio = std::exp2((c.midi - b.midi) / 12.);
            int multiple = (int)std::round(ratio);
            if (multiple < 2 || multiple > 12 || std::abs(ratio / multiple - 1) > .036)
                continue;
            double relation = limit(1.32 - std::abs(b.pan - c.pan) * 3.3);
            if (scores[j] > .48 * score && b.h[0] * b.amp > .48 * c.amp)
                score *= 1. - relation * limit(1.23 - .6 * c.amp / b.amp, .25, .98);
        }
        scores.push_back(score);
    }
    PitchFrame found;
    for (int k = 0; k < 5 && !scores.empty(); ++k)
    {
        auto j = std::max_element(scores.begin(), scores.end());
        auto &a = cand[j - scores.begin()];
        double threshold = std::max(floor * (k ? .97 : .77),
                                    found.empty() ? 0.
                                                  : found.front().amp *
                                                        (k == 1   ? .13
                                                         : k == 2 ? .18
                                                                  : .23) *
                                                        (std::abs(found.front().pan - a.pan) > .30 ? .56 : 1.));
        if (*j < threshold)
            break;
        found.push_back(a);
        *j = 0;
    }
    return found;
}
inline std::vector<Event> trace(Audio &pcm, const std::vector<int> &pulse, double rms, bool harmony,
                                const Progress &fn)
{
    pcm.removePulse(pulse);
    int count = (int)((pcm.mono.size() - 2 * nfft) * 50 / fs) + 1;
    std::vector<PitchFrame> frames(count);
    Spectrum mono, side;
    side.a.fill({});
    std::complex<double> tuning{};
    for (int i = 0; i < count; ++i)
    {
        if (i % 250 == 0)
            progress(fn, .718 + .112 * i / count, "Separating pitched voices");
        int offset = nfft / 2 + (int)std::round(i * fs / 50) - 661;
        mono.analyse(pcm.mono.data() + offset);
        if (!pcm.side.empty())
            side.analyse(pcm.side.data() + offset);
        frames[i] = partials(mono, side, !pcm.side.empty(), rms * .058);
        for (auto &a : frames[i])
            tuning += std::polar(a.amp * a.clarity, a.midi * 2 * pi);
    }
    double reference = limit(std::arg(tuning) / (2 * pi), -.43, .43);
    // A brief bass pulse often covers less than five periods. Let stable
    // observations in the same recording resolve semitone ambiguities.
    std::array<double, 105> histogram{};
    for (auto &frame : frames)
        for (auto &a : frame)
        {
            int k = (int)std::round(a.midi - reference);
            histogram[k] += a.amp * a.clarity * (1.1 - std::abs(a.midi - reference - k));
        }
    std::array<std::vector<std::pair<int, Partial>>, 105> series;
    for (int i = 0; i < count; ++i)
    {
        bool low = false, high = false;
        for (auto a : frames[i])
        {
            auto key = (int)std::round(a.midi - reference);
            int original = key;
            double cost = 1.e8;
            for (int j = std::max(24, original - 1); j <= std::min(103, original + 1); ++j)
            {
                double offset = std::abs(a.midi - reference - j);
                double local = offset * offset - (original < 45 ? .30 : .14) * std::log(histogram[j] + 1.2 * rms);
                if (local < cost)
                {
                    cost = local;
                    key = j;
                }
            }
            double cents = a.midi - key - reference;
            if (key == original && std::abs(cents) > .34)
            {
                int neighbor = key + (cents > 0 ? 1 : -1);
                if (!series[neighbor].empty() && series[neighbor].back().first == i - 1 &&
                    (series[key].empty() || series[key].back().first < i - 1))
                    key = neighbor;
            }
            if (!harmony && ((key < 51 && low) || (key >= 51 && high)))
                continue;
            if (key < 51)
                low = true;
            else
                high = true;
            auto &v = series[key];
            if (v.empty() || v.back().first != i)
                v.emplace_back(i, a);
        }
    }
    std::vector<Event> events;
    for (int k = 24; k <= 103; ++k)
    {
        auto &s = series[k];
        for (int i = 0; i < (int)s.size();)
        {
            int end = i + 1;
            double top = s[i].second.amp;
            while (end < (int)s.size())
            {
                auto &here = s[end];
                auto &prev = s[end - 1];
                int gap = here.first - prev.first;
                if (gap > (k < 51 ? 1 : 3) || (gap > 1 && end - i >= 3 && here.second.amp > prev.second.amp * 1.52))
                    break;
                if (end - i >= 3 && prev.second.amp < top * .53 && here.second.amp > prev.second.amp * 1.42 &&
                    end + 1 < (int)s.size() && s[end + 1].second.amp > prev.second.amp * 1.45)
                    break;
                top = std::max(top, here.second.amp);
                ++end;
            }
            if (end - i >= 3 || (end - i == 2 && top > .49 * rms))
            {
                Event e;
                e.key = k;
                e.amp = top;
                int left = i, right = end - 1;
                while (left < right && s[left].second.amp < top * .25)
                    ++left;
                while (right > left && s[right].second.amp < top * .24)
                    --right;
                e.first = std::max(0, s[left].first * 20 - 8);
                e.last = s[right].first * 20 + 10;
                double sum = 0, clear = 0;
                for (int j = left; j <= right; ++j)
                {
                    auto &a = s[j].second;
                    double w = a.amp * a.amp;
                    sum += w;
                    clear += a.clarity * w;
                    e.tuning += limit(a.midi - k, -.65, .65) * w;
                    e.pan += a.pan * w;
                    e.width += a.width * w;
                    for (int h = 0; h < 10; ++h)
                        e.h[h] += a.h[h] * w;
                    if (a.amp > .80 * top && e.attack == 0)
                        e.attack = (j - left) * 20 + 2;
                }
                auto tone = [](const Partial &partial) {
                    double weight = 0;
                    for (int h = 1; h < 10; ++h)
                        weight += partial.h[h] * partial.h[h] * std::sqrt(h);
                    return std::sqrt(weight);
                };
                if (right - left >= 3)
                    e.sweep = tone(s[left + 1].second) - tone(s[right - 1].second);
                if (k >= 48 && right - left >= 6)
                {
                    double start = 0, finish = 0;
                    for (int u = 1; u <= 3; ++u)
                    {
                        start += s[left + u].second.midi / 3;
                        finish += s[right - u].second.midi / 3;
                    }
                    e.glide = limit(finish - start, -.55, .55);
                }
                e.tuning /= sum;
                e.pan /= sum;
                e.width /= sum;
                for (double &h : e.h)
                    h /= sum;
                e.sustain = s[left + (right - left) * 3 / 4].second.amp / top;
                e.tail = limit((end - right - 1) * .12 + s[right].second.amp / top * .13);
                if (clear / sum > .34 && e.last - e.first >= 37 && top > rms * .087)
                    events.push_back(e);
            }
            i = end;
        }
    }
    std::sort(events.begin(), events.end(), [](auto &a, auto &b) { return a.first < b.first; });
    std::vector<Event> keep;
    for (size_t i = 0; i < events.size(); ++i)
    {
        auto e = events[i];
        int duration = e.last - e.first;
        if (duration < 81 && std::abs(e.tuning - reference) > .36 &&
            histogram[e.key] < histogram[e.key - 1] * .23 + histogram[e.key + 1] * .23)
            continue;
        bool weak = false;
        for (size_t j = i; j > 0;)
        {
            auto &b = events[--j];
            if (b.first < e.first - 300)
                break;
            if (b.last < e.first + 15)
                continue;
            if (std::abs(b.key - e.key) <= 1 && b.amp > e.amp * 1.4 && duration < 86)
                weak = true;
            double ratio = std::exp2((e.key - b.key) / 12.);
            if (ratio > 1.9 && ratio < 9.1 && std::abs(std::round(ratio) - ratio) < .07 && b.amp > e.amp * 2.6 &&
                std::abs(b.pan - e.pan) < .15 && duration < 110 && e.last <= b.last + 40)
                weak = true;
        }
        if (weak)
            continue;
        if (e.key > 50 && duration < 78 && e.amp < rms * .17 && std::abs(e.pan) > .56)
            continue;

        keep.push_back(e);
    }
    return keep;
}

using Colour = std::array<double, 16>;
inline Colour describe(const Event &e)
{
    Colour x{};
    for (int i = 0; i < 10; ++i)
        x[i] = 1.35 * std::sqrt(e.h[i]);
    x[10] = 1.45 * e.pan;
    x[11] = 1.05 * e.width;
    x[12] = .86 * limit(std::log2((e.last - e.first) / 70.) / 2.8);
    x[13] = .47 * limit(e.attack / 100);
    x[14] = e.key / 19.;
    x[15] = .4 * e.sustain;
    return x;
}
inline double distance(const Colour &a, const Colour &b)
{
    double d = 0;
    for (size_t k = 0; k < a.size(); ++k)
        d += (a[k] - b[k]) * (a[k] - b[k]);
    return d;
}
inline std::vector<Voice> separate(const std::vector<Event> &events, int capacity)
{
    if (events.empty())
        return {};
    std::vector<Colour> x, centers;
    for (auto &e : events)
        x.push_back(describe(e));
    int n = (int)x.size();
    std::vector<int> labels(n, 0), sizes;
    centers.push_back(x.front());
    for (int split = 1;; ++split)
    {
        for (int it = 0; it < 12; ++it)
        {
            std::vector<Colour> sum(split);
            std::vector<double> mass(split);
            sizes.assign(split, 0);
            for (int i = 0; i < n; ++i)
            {
                int best = 0;
                double cost = 1.e9;
                for (int j = 0; j < split; ++j)
                {
                    auto d = distance(x[i], centers[j]);
                    if (d < cost)
                    {
                        best = j;
                        cost = d;
                    }
                }
                labels[i] = best;
                double w = std::sqrt(events[i].amp);
                ++sizes[best];
                mass[best] += w;
                for (size_t k = 0; k < x[i].size(); ++k)
                    sum[best][k] += w * x[i][k];
            }
            for (int j = 0; j < split; ++j)
                if (mass[j] > 0)
                    for (size_t k = 0; k < x[0].size(); ++k)
                        centers[j][k] = sum[j][k] / mass[j];
        }
        if (split >= capacity || n < split * 6)
            break;
        int seed = -1;
        double best = 0;
        for (int i = 0; i < n; ++i)
        {
            double d = distance(x[i], centers[labels[i]]);
            if (d < .40 || sizes[labels[i]] < 6)
                continue;
            double score = std::min(d, 3.) * std::sqrt(events[i].amp) * std::sqrt(sizes[labels[i]]);
            if (score > best)
            {
                best = score;
                seed = i;
            }
        }
        if (seed < 0)
            break;
        centers.push_back(x[seed]);
    }
    // Keep continuous phrases together when their harmonic measurements are ambiguous.
    std::vector<Voice> groups(centers.size());
    for (int i = 0; i < n; ++i)
    {
        double best = 1.e9;
        int chosen = labels[i];
        for (int j = 0; j < (int)centers.size(); ++j)
        {
            if (sizes[j] < std::max(4, n / 90) && n > 6 && sizes[j] < *std::max_element(sizes.begin(), sizes.end()))
                continue;
            double cost = distance(x[i], centers[j]);
            if (!groups[j].events.empty())
            {
                auto &prev = groups[j].events.back();
                int gap = events[i].first - prev.last;
                if (gap >= -30 && gap <= 320 && std::abs(events[i].key - prev.key) <= 8)
                    cost -= .23;
                if (gap < -40 && std::abs(events[i].first - prev.first) > 42)
                    cost += .21;
            }
            if (cost < best)
            {
                best = cost;
                chosen = j;
            }
        }
        groups[chosen].events.push_back(events[i]);
    }
    std::erase_if(groups, [](auto &v) { return v.events.empty(); });
    return groups;
}
inline double brightness(const Event &e)
{
    double sum = 0;
    for (int k = 1; k < 10; ++k)
        sum += e.h[k] * e.h[k] * std::sqrt(k);
    return std::sqrt(sum);
}
inline void fit(Voice &line, double tps, int length, double rms, int id)
{
    auto &events = line.events;
    auto quant = [&](auto field, double p = .5) {
        std::vector<double> x;
        for (auto &e : events)
            x.push_back(field(e));
        return percentile(x, p);
    };
    double key = quant([](auto &e) { return e.key; });
    double gate = quant([](auto &e) { return e.last - e.first; }, .58);
    double level = quant([](auto &e) { return e.amp; }, .83);
    double attack = quant([](auto &e) { return e.attack; }, .33);
    double hold = quant([](auto &e) { return e.sustain; });
    double tail = quant([](auto &e) { return e.tail; });
    double width = quant([](auto &e) { return e.width; });
    double tilt = quant([](auto &e) { return brightness(e); });
    double tune = quant([](auto &e) { return e.tuning; });
    bool low = key < 51;
    line.held = limit(gate / 340);
    line.stereo = width;
    line.brightness = tilt;
    line.pan = limit(quant([](auto &e) { return e.pan; }) * 1.27, -.78, .78);
    // Compare note-normalised spectra to measurements of the actual plug-in.
    // Search filter tilt jointly with oscillator choice and envelope timing.
    double best = 1.e9, adjust = 0, measured = .1;
    const atlas::Patch *winner = nullptr;
    for (auto &patch : atlas::patches)
    {
        for (double slope : {-.55, -.25, 0., .24, .48})
        {
            double error = 0, mass = 0, power = 0;
            for (size_t j = 0; j < events.size(); j += std::max<size_t>(1, events.size() / 96))
            {
                auto &e = events[j];
                auto &sample = patch.samples[(int)limit(std::round((e.key - 34) / 16.), 0, 3)];
                if (sample.level < .001)
                    continue;
                int harmonics = (int)limit(std::floor(5180 / frequency(e.key)), 1, 10);
                double dot = 0, aa = 1.e-8, bb = 1.e-8;
                for (int h = 0; h < harmonics; ++h)
                {
                    double a = e.h[h], b = sample.partial[h] * std::pow(h + 1., slope);
                    dot += a * b;
                    aa += a * a;
                    bb += b * b;
                }
                double w = limit(e.amp / level, .15, 1.);
                double cost = 1. - dot / std::sqrt(aa * bb);
                // Penalise seeds with a weak fundamental or a heavily resonant
                // response outside their useful register.
                if (sample.partial[0] < .36)
                    cost += .065;
                if (sample.level < .025)
                    cost += .045;
                cost += .038 * std::abs(std::log2((sample.attack + 28) / (attack + 28)));
                cost += .075 * std::abs(sample.sustain - hold) + .085 * std::abs(sample.tail - tail);
                cost += .068 * std::abs(sample.width - width) + .041 * std::abs(slope);
                error += w * cost;
                mass += w;
                power += w * sample.level;
            }
            if (mass > 0 && error / mass < best)
            {
                best = error / mass;
                winner = &patch;
                adjust = slope;
                measured = power / mass;
            }
        }
    }
    expect(winner != nullptr, "No usable synth profile.");
    if (tilt < .036)
    {
        winner = &atlas::patches[0];
        measured = winner->samples[1].level;
        adjust = 0;
    }
    line.label = String(id + 1) + "  " +
                 (low          ? "Bass"
                  : gate > 310 ? "Sustain"
                  : gate < 152 ? "Sequence"
                               : "Lead") +
                 " / " + winner->name;
    auto params = object({});
    auto set = [&](const char *name, double val) {
        params.getDynamicObject()->setProperty(name, limit(val, 0, 100));
    };
    for (size_t i = 0; i < std::size(atlas::controls); ++i)
        if (winner->controls[i] >= 0)
            set(atlas::controls[i], winner->controls[i]);
    auto get = [&](const char *name) { return (double)params[name]; };
    line.cutoff = limit(get("Cutoff") * std::exp2(adjust * 1.95), .25, 96);
    set("Cutoff", line.cutoff);
    set("Osc Brightness", get("Osc Brightness") + adjust * 19);
    set("Pitch Offset", 50 + tune * 100 / 24);
    set("Amp Attack", limit(.39 * get("Amp Attack") + .61 * std::max(0., attack - 20) * .01, 0, gate * .002));
    set("Amp Decay", limit(.45 * get("Amp Decay") + .55 * gate * .007, .28, 14));
    set("Amp Sustain", .45 * get("Amp Sustain") + 55 * hold);
    set("Amp Release", limit(.45 * get("Amp Release") + .55 * gate * tail * .006, .045, low ? .20 : gate * .007));
    set("Filter Decay", limit(.66 * get("Filter Decay") + .34 * gate * .007, .14, 20));
    set("Osc 2 Detune", 50 + (get("Osc 2 Detune") - 50) * limit(.86 + width, .8, 1.7));
    if (get("Unison") > 0)
        set("Detune", .66 * get("Detune") + width * 25);
    double sweep = quant([](auto &e) { return e.sweep; });
    set("Filter Env Amount", limit(get("Filter Env Amount") * .78 + std::max(0., sweep) * 11, 0, 65));
    if (get("Osc 2 Mix") > 0)
        set("Osc 2 Mix", get("Osc 2 Mix") * limit(1. + adjust * .38, .7, 1.3));
    if (std::abs(get("Osc Type") - 200. / 9) < .05)
    {
        double even = quant([](auto &e) { return e.h[1] + e.h[3] * .6; });
        set("Osc 1 Pulse Width", get("Osc 1 Pulse Width") * .74 + limit(50 - even * 31, 12, 50) * .26);
    }
    line.patch = params;
    line.gain =
        limit(.55 * level / (std::max(measured, .054) * 1.3) * limit(.23 / rms, .72, 3.), .09, low ? .68 : .66);
    auto tick = [&](int ms) { return (int)limit(std::round(ms * tps / 1000.), 0, length); };
    // Pitch automation is shared by the plug-in. Apply it only to an
    // isolated note, and return to the base tuning before the next attack.
    int point = -1, pitchPoint = -1, busyUntil = -1;
    int next = 0;
    for (auto &e : events)
    {
        int at = tick(e.first);
        int end = tick(e.last);
        if (end <= at)
            continue;
        int velocity = (int)std::round(30 + 80 * std::pow(limit(e.amp / level, .05, 1.15), .67));
        if (!line.notes.empty() && line.notes.back().key == e.key)
            line.notes.back().duration =
                std::min(line.notes.back().duration, std::max(1, at - line.notes.back().start - 4));
        line.notes.push_back({at, end - at, e.key, velocity});
        ++next;
        if (at > busyUntil && (next >= (int)events.size() || tick(events[next].first) > end) &&
            std::abs(e.glide) > .115 && end - at >= 48)
        {
            auto bend = [&](int tick, double shift) {
                if (tick <= pitchPoint)
                    return;
                line.bends.add(array({tick, 50 + limit(shift, -.72, .72) * 100 / 24}));
                pitchPoint = tick;
            };
            if (at > 2)
                bend(at - 2, tune);
            bend(at, e.tuning - e.glide * .5);
            bend(end - 3, e.tuning + e.glide * .5);
            bend(end, tune);
        }
        busyUntil = std::max(busyUntil, end);
        if (at - point > 24 || point < 0)
        {
            double filter =
                limit(line.cutoff * std::exp2(limit((brightness(e) - tilt) * 1.42, -.95, .94)), .14, 100);
            line.filter.add(array({at, filter}));
            point = at;
            if (end - at > 106 && std::abs(e.sweep) > .085 &&
                (next >= (int)events.size() || tick(events[next].first) > end))
            {
                point = at + (end - at) * 3 / 4;
                line.filter.add(array({point, limit(filter * std::exp2(-e.sweep * 1.3), .14, 100)}));
            }
        }
    }
}
// A diffuse stereo tail can be louder than the next attack. Learn the stable
// pan locations in neighbouring pitches before treating side peaks as echoes.
inline void cleanEvents(std::vector<Event> &events, double rms, double tps, const std::vector<int> &hits)
{
    std::array<int, 105> count{};
    std::array<std::vector<double>, 105> positions;
    for (auto &e : events)
    {
        ++count[e.key];
        for (int k = std::max(24, e.key - 4); k <= std::min(103, e.key + 4); ++k)
            positions[k].push_back(e.pan);
    }
    std::array<bool, 105> scattered{};
    for (int k = 24; k <= 103; ++k)
    {
        auto &p = positions[k];
        if (p.size() < 45)
            continue;
        int centered = (int)std::count_if(p.begin(), p.end(), [](double x) { return std::abs(x) < .17; });
        scattered[k] = centered > p.size() * .19 && percentile(p, .86) - percentile(p, .14) > .82;
    }
    double step = 120000. / tps;
    std::complex<double> pulse{};
    for (int t : hits)
        pulse += std::polar(1., t * 2 * pi / step);
    bool regular = hits.size() > 20 && std::abs(pulse) > .58 * hits.size();
    double origin = std::arg(pulse) * step / (2 * pi);
    std::array<int, 105> previous{};
    previous.fill(-1);
    std::vector<Event> out;
    for (auto e : events)
    {
        double level = e.amp / rms;
        int key = e.key, duration = e.last - e.first;
        int idx = previous[key];
        double distance = std::abs(e.pan);
        double offset = std::remainder(e.first - origin, step);
        bool lateral = scattered[key] && distance > .31;
        if (idx >= 0)
        {
            auto &prev = out[idx];
            int lag = e.first - prev.first;
            if (duration < 72 && e.first - prev.last <= 62 && e.first >= prev.last && e.amp < prev.amp * .91 &&
                lag < 205 && !regular)
            {
                prev.last = e.last;
                continue;
            }
            if (scattered[key] && lag > 60 && lag < 800 && std::abs(e.pan - prev.pan) > .27 &&
                distance > std::abs(prev.pan) + .16 && e.amp < prev.amp * .93 && duration < 260)
                continue;
        }
        if (lateral && duration < 290 && level < .22 + distance * .58)
            continue;
        if (regular && duration < 98)
        {
            bool poorlyAligned = std::abs(offset) > .32 * step;
            if (key < 51 && poorlyAligned && level < .58)
                continue;
            if (duration <= 40 && key < 51 && level < .46)
                continue;
            if (key >= 51 && level < (poorlyAligned ? .23 : .165))
                continue;
        }
        if (duration < 115 && count[key] < .13 * std::max(count[key - 1], count[key + 1]) && level < .57 &&
            std::abs(e.tuning) > .13)
            continue;
        if (regular && key < 51 && duration < 330 && std::abs(offset) < .41 * step)
        {
            int shifted = std::max(0, (int)std::round(e.first - .81 * offset));
            if (shifted < e.last - 22)
                e.first = shifted;
        }
        if (duration > 120 && duration < 800)
            e.last -= std::min(18, duration / 9);
        previous[key] = (int)out.size();
        out.push_back(e);
    }
    std::stable_sort(out.begin(), out.end(), [](auto &a, auto &b) { return a.first < b.first; });
    events = std::move(out);
}

inline std::vector<Voice> transcribe(Audio &pcm, const std::vector<int> &hits, double rms, bool harmony, double tps,
                                     int length, const Progress &fn)
{
    auto events = trace(pcm, hits, rms, harmony, fn);
    cleanEvents(events, rms, tps, hits);
    std::vector<Event> low, upper;
    for (auto &e : events)
        (e.key < 51 ? low : upper).push_back(e);
    auto lines = separate(low, harmony ? 3 : 1);
    for (auto &v : separate(upper, harmony ? 5 : 1))
        lines.push_back(std::move(v));
    for (int i = 0; i < (int)lines.size(); ++i)
    {
        progress(fn, .84 + .05 * i / lines.size(), "Matching Virus Synth patches");
        fit(lines[i], tps, length, rms, i);
    }
    return lines;
}
} // namespace aims::rebuild
