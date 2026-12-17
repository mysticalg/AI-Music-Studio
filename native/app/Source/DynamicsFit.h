#pragma once
namespace aims::rebuild::fingerprint
{
inline constexpr auto& responses = mutagenFX::measuredDynamics;
static_assert(std::size(responses) == std::size(dynamics));

inline void phrasing(Fingerprint &f, const Part &part, double tps, const std::vector<Frame> &audio)
{
    std::vector<double> gaps, lengths, falls;
    int last = -100000;
    // Ignore the remaining voices of a chord and near-simultaneous layers.
    for (const auto &note : part.notes)
    {
        const int first = int(note.start * fs / (tps * 110));
        if (first - last < 4 || first < 0 || first + 8 >= int(audio.size()))
            continue;
        if (first - last < 180)
            gaps.push_back((first - last) * 110000. / fs);
        last = first;
        lengths.push_back(note.duration * 1000. / tps);
        double peak = 0., after = 0.;
        for (int j = 0; j < 3; ++j)
            peak = std::max(peak, audio[size_t(first + j)].peak);
        for (int j = 4; j <= 8; ++j)
            after = std::max(after, audio[size_t(first + j)].peak);
        if (peak > 1.e-4 && after > 1.e-5)
            falls.push_back(db(peak / after));
    }
    if (gaps.size() < 4 || lengths.size() < 5)
        return;
    f.gapMs = percentile(gaps, .5);
    f.noteMs = percentile(lengths, .5);
    f.dropDb = limit(percentile(falls, .5), -12., 24.);
}
inline double estimatedRecovery(const DynamicsResponse &s, const Fingerprint &f)
{
    const double sustain = limit((f.noteMs - 75.) / 510.);
    return s.short50 + (s.long50 - s.short50) * sustain;
}
inline double recoveryTarget(const Fingerprint &f, Role role)
{
    // Recover between repeated hits. Sustained notes can share a smoother
    // envelope, so ask for a longer recovery when they nearly touch.
    const double density = limit(f.noteMs / std::max(1., f.gapMs));
    return limit(f.gapMs * (role == Role::drums ? .32 : .39 + .24 * density), 40., 360.);
}

inline int fitDynamics(const Fingerprint &f, Role role, int preferred)
{
    if (preferred < 0 || f.gapMs <= 0)
        return preferred;
    // Match the desired behaviour, not a manufacturer. A heavily overlapping
    // mix never tells us the original detector or the dry input level.
    const bool drums = role == Role::drums, bass = role == Role::bass;
    const double fall = limit((f.dropDb + 1.) / 10.);
    const double impact = limit(.58 * fall + .42 * limit((f.crest - 6.) / 11.));
    const auto &prior = responses[preferred];
    const double reference = recoveryTarget(f, role);
    const double keep = drums ? 1.9 + 2. * impact : bass ? 2.4 * impact - .65 : prior.bassCrest;
    const double onset = drums ? std::exp2(-1.6 + 6. * impact) : bass ? 2.5 + 9. * impact : prior.attack63;
    const auto distance = [&](int i) {
        const auto &s = responses[i];
        const auto square = [](double x) { return x * x; };
        double fit = .43 * square(std::log2(estimatedRecovery(s, f) / reference));
        fit += .073 * square(std::log2((s.attack63 + 1.) / (onset + 1.)));
        fit += .21 * square((drums ? s.snareCrest : s.bassCrest) - keep);
        fit += .15 * square(std::max(0., std::log2(s.long90 / (f.gapMs * 2.7))));
        return fit + (i == preferred ? 0. : .48);
    };
    int best = preferred;
    const auto compare = [&](std::initializer_list<int> ids) {
        for (int i : ids)
            if (distance(i) < distance(best))
                best = i;
    };
    if (drums)
        compare({0, 3, 4, 8, 10});
    else if (bass)
        compare({0, 3, 6, 9, 10, 11});
    else if (role == Role::voice)
        compare({0, 1, 9});
    else if (role == Role::guitar)
        compare({0, 3, 8, 10});
    else if (role == Role::keys)
        compare({5, 6, 9});
    else if (role == Role::pad)
        compare({1, 2, 5});
    else if (role == Role::melody)
        compare({1, 5, 6, 11});
    return best;
}
} // namespace aims::rebuild::fingerprint
