#pragma once
#include "ProjectModel.h"
#include "GrooveLines.h"
#include "GroovePercussion.h"
#include "ControlCurves.h"
#include "GrooveDetails.h"

namespace aims::rebuild::groove
{
inline void Parts::funkParts(bool rhythmOnly)
{
    if (drums)
    {
        auto &kick = line(fn0, Role::drums);
        for (auto &h : attacks(scan, f_kick, .47, 3, 87))
        {
            bool soft = scan.extra(h.frame, art::f_softKick) > .5;
            kick.event(h, soft ? 37 : 36, soft ? 104 : 118);
        }
        auto &snare = line(fn1, Role::drums);
        auto &air = line(fn35, Role::drums);
        auto &clap = line(fn2, Role::drums);
        for (auto &h : attacks(scan, f_snare, .47, 4, 87))
        {
            snare.event(h, 38, 116);
            air.event(h, 38, 98, 1., .0106);
        }
        for (auto &h : attacks(scan, f_clap, .55, 4, 87))
        {
            clap.event(h, 40, 106);
            air.event(h, 40, 96, 1., .0106);
        }
        auto &hat = line(fn3, Role::drums);
        auto &shimmer = line(fn34, Role::drums);
        for (auto &h : attacks(scan, f_hat, .49, 3, 86))
        {
            hat.event(h, 42, 89);
        }
        for (auto &h : accents(scan, art::f_silver, .44, 3, 102))
            shimmer.event(h, 42, 86);
        for (auto &h : accents(scan, art::f_tick, .46, 3, 87))
        {
            hat.event(h, 43, 96);
            shimmer.event(h, 43, 94, 1.09, .005);
        }
        percussion(shimmer, f_ride, .46, 47, 98, 112);
        auto &open = line(fn4, Role::drums);
        percussion(open, f_open, .84, 43, 83, 92);
        percussion(open, f_wash, .52, 45, 92, 390);
        auto &skin = line(fn5, Role::drums);
        percussion(skin, f_conga, .51, 57, 84, 87);
        percussion(skin, f_quinto, .42, 58, 88, 87);
        percussion(line(fn6, Role::drums), f_bell, .45, 48, 97, 87);
        auto &wire = line(fn24, Role::drums);
        percussion(wire, f_rim, .42, 39, 103, 93);
        for (auto &h : accents(scan, art::f_wire, .61, 3, 139))
            wire.event(h, 43, 96);
    }
    if(rhythmOnly)return;
    auto &bass = line(fn21, Role::bass);
    auto &bite = line(fn22, Role::bass);
    for (auto &h : attacks(scan, f_bass, .47, 4, 162, 28))
    {
        const int key = notes(h.frame, 0, 1)[0];
        double level = 0;
        for (int i = 1; i <= 4; ++i)
            level += scan.at(h.frame + i).mid[key - 24] * scan.at(h.frame + i).scale;
        double strength = limit(level * .47);
        double vel = 92 + 22 * strength;
        bass.event(h, key, vel);
        bite.event(h, key, vel + 2, .90, .0021);
        bass.point("volume", h.time, bass.volume * (.92 + .22 * strength));
    }
    auto &guitar = line(fn26, Role::guitar);
    auto &wah = line(fn27, Role::guitar);
    for (auto &h : attacks(scan, f_pluck, .44, 3, 94))
    {
        int key = notes(h.frame, 3, 1)[0];
        guitar.event(h, key, 92 + 9 * limit(h.level));
    }
    for (auto &h : attacks(scan, f_wah, .55, 3, 108, 10))
    {
        int key = notes(h.frame, 4, 1)[0];
        wah.event(h, key, 110);
        wah.point("Pedal", h.time, 73. + 7. * limit(h.level));
        wah.point("Pedal", h.time + .70 * h.length, 83. + 4. * limit(h.level));
    }
    auto &horn = line(fn18, Role::melody);
    auto &body = line(fn19, Role::melody);
    auto &accent = line(fn25, Role::melody);
    for (auto &h : attacks(scan, f_blast, .52, 6, 357, 165, -2))
    {
        auto chord = notes(h.frame, 1, 4, 3);
        for (int key : chord)
        {
            horn.event(h, key, 94);
            body.event(h, key - 12, 89, .992, .0148);
        }
        double push = limit((h.level - .65) / .57);
        horn.point("volume", h.time, horn.volume * (.87 + .49 * push));
        body.point("volume", h.time, body.volume * (.90 + .39 * push));
    }
    for (auto &h : attacks(scan, f_climax, .62, 6, 301, 88))
        for (int key : notes(h.frame, 8, 3, 3))
            accent.event(h, key, 105);
    auto &strings = line(fn16, Role::pad);
    auto &voices = line(fn17, Role::pad);
    for (auto &h : withSustain(scan, f_stringsHold, attacks(scan, f_strings, .76, 9, 1820, 365, -4)))
    {
        auto chord = notes(h.frame, 2, 5, 4);
        for (int key : chord)
        {
            strings.event(h, key, 86);
            voices.event(h, key, 85, .994, .0095);
        }
        for (int j = 0; j < 50 * h.length; j += 6)
        {
            const auto &f = scan.at(h.frame + j);
            double spectral = 0;
            for (int key : chord)
                spectral += f.side[key - 24] + .3 * f.mid[key - 24];
            double strength = limit(spectral * f.scale * 2.4);
            double pos = h.time + .02 * j;
            strings.point("Cutoff", pos, 6.2 + 14.5 * strength);
            voices.point("Cutoff", pos, 6.2 + 14.5 * strength);
            strings.point("volume", pos, strings.volume * (.67 + .71 * strength));
            voices.point("volume", pos, voices.volume * (.79 + .45 * strength));
        }
    }
}
inline double semitone(double amount)
{
    return limit(50. + amount * 100. / 24., 0., 100.);
}
// A swept kick can be stronger than the played bass. Require harmonic
// agreement for the root, down-weighting frames occupied by that sweep.
inline int tonic(const Scan &scan)
{
    std::array<double, 12> evidence{};
    for (int i = 0; i < scan.size(); i += 2)
    {
        const auto &obs = scan.at(i);
        const double weight =
            (.25 + scan.p(i, b_bassHold) + .35 * scan.p(i, b_underHold)) * (1. - .86 * scan.p(i, b_subHold));
        for (int j = 0; j < int(evidence.size()); ++j)
        {
            auto partial = [&](int offset) {
                const int k = 2 + j + offset;
                return std::log1p(obs.mid[k] * obs.scale * 65.);
            };
            const double a = partial(0), b = partial(12), c = partial(19);
            evidence[j] += weight * (a + .73 * b + .22 * c + .33 * partial(24) + .17 * partial(28) +
                                     .29 * partial(31) + .25 * partial(36) + .23 * partial(40));
        }
    }
    return 26 + int(std::max_element(evidence.begin(), evidence.end()) - evidence.begin());
}
inline void Parts::breaksParts(const Audio &pcm,bool rhythmOnly)
{
    if (drums)
    {
        auto &kick = line(br0, Role::drums);
        Percussion grid(scan);
        auto hits = attacks(scan, b_kick, .52, 3, 84);
        grid.apply(kick, Percussion::kick, 36, 84, 0.478, 10, hits, .76, 109);
        for (auto &h : hits)
            if (scan.extra(h.frame, art::b_softKick) > .57)
                kick.event(h, 37, 97);
        percussion(kick, b_sub, .55, 47, 101, 90);
        auto &snare = line(br1, Role::drums);
        auto &ghosts = line(br2, Role::drums);
        auto &hats = line(br3, Role::drums);
        auto &chopped = line(br5, Role::drums);
        grid.apply(snare, Percussion::snare, 38, 132, 0.316, 12, attacks(scan, b_snare, .25, 4, 132), .55, 110);
        grid.apply(snare, Percussion::slam, 39, 132, 0.478, 12, attacks(scan, b_slam, .27, 4, 132), .55, 112);
        percussion(snare, b_clap, .5, 40, 105, 114, 4);
        grid.apply(ghosts, Percussion::ghost, 38, 91, 0.478, 6, attacks(scan, b_ghost, .47, 3, 91), .77, 83);
        percussion(ghosts, b_rim, .49, 47, 81, 76, 2);
        grid.apply(hats, Percussion::hat, 42, 91, 0.28, 3, attacks(scan, b_hat, .28, 2, 91), .68, 76);
        for (auto &h : accents(scan, art::b_hatOpen, .57, 3, 174))
            hats.event(h, 43, 82);
        grid.apply(hats, Percussion::ride, 44, 96, 0.28, 6, accents(scan, art::b_hatRide, .47, 3, 96), .73, 79);
        grid.apply(chopped, Percussion::bit, 42, 77, 0.28, 5, accents(scan, art::b_bit, .34, 2, 77), .73, 55);
        for (auto &h : accents(scan, art::b_block, .58, 3, 87))
            chopped.event(h, 38, 56);
        grid.apply(chopped, Percussion::smash, 39, 93, 0.28, 7, accents(scan, art::b_smash, .62, 3, 98), .73, 65);
        for (auto &h : accents(scan, art::b_wash, .62, 3, 165))
            chopped.event(h, 43, 58);
        auto &crash = line(br4, Role::drums);
        for (auto &h : attacks(scan, b_crash, .63, 5, 850))
        {
            bool reverse = scan.extra(h.frame, art::b_back) > .58;
            crash.event(h, reverse ? 46 : 45, 91, reverse ? .42 : 1.);
        }
    }
    if(rhythmOnly)return;
    const int root = tonic(scan);
    Tracker tracker{pcm};
    Controls controls(scan);
    auto &sub = line(br6, Role::bass);
    for (auto &h : attacks(scan, b_sub, .51, 7, 371, 24, -1))
    {
        sub.event(h, root + 11, 120);
        for (int i = 0; i <= 16; ++i)
        {
            double u = i / 16.;
            double bend = 9.3 * std::exp(-11 * u) - 3.1 * (1 - std::exp(-4 * u)) - 3. * u * u;
            int frame = h.frame + int(std::round(h.length * u * 50));
            sub.point("Pitch Offset", h.time + h.length * u,
                      semitone(.38 * bend + .62 * controls(frame, curve::sub_PitchOffset)));
            sub.point("volume", h.time + h.length * u, controls(frame, curve::sub_volume));
        }
    }
    auto &bass = line(br7, Role::bass);
    for (auto &h : attacks(scan, b_bass, .56, 10, 1380, 108, 5))
    {
        bass.event(h, root, 120);
        auto path = tracker.trace(h, root - 4, root + 7, root, true);
        for (int i = 0; i < int(path.size()); i++)
        {
            double t = i * .02;
            auto &q = path[size_t(i)];
            double bend = 5.6 * std::exp(-t / .22) - 1.35 * (1 - std::exp(-t / .48));
            if (t > .23)
                bend = .58 * bend + .42 * limit(q.midi - root, -3, 3);
            bass.point("Pitch Offset", h.time + t,
                       semitone(.18 * bend + .82 * controls(h.frame + i, curve::low_PitchOffset)));
            bass.point("volume", h.time + t, controls(h.frame + i, curve::low_volume));
        }
    }
    auto &reverse = line(br8, Role::bass);
    for (auto &h : attacks(scan, b_reverse, .68, 9, 962, 70, -10))
    {
        reverse.event(h, root, 116);
        for (int i = 0; i <= 8; ++i)
        {
            double u = i / 8.;
            reverse.point("volume", h.time + h.length * u, reverse.volume * 2.04 * u * u);
            reverse.point("Cutoff", h.time + h.length * u, .44 + 1.98 * u * u * u);
        }
    }
    auto &knock = line(br9, Role::melody);
    for (auto &h : attacks(scan, b_knock, .45, 3, 58))
        knock.event(h, root + 24, 84);
    auto &under = line(br10, Role::bass);
    for (auto &h : attacks(scan, b_under, .51, 9, 1120, 84, -2))
    {
        under.event(h, root, 98);
        for (int i = 0; i < 50 * h.length; i += 3)
        {
            under.point("volume", h.time + .02 * i, controls(h.frame + i, curve::under_volume));
            under.point("Cutoff", h.time + .02 * i, controls(h.frame + i, curve::under_Cutoff));
        }
    }
    auto &lead = line(br11, Role::melody);
    auto &pick = line(br12, Role::melody);
    auto &formant = line(br21, Role::voice);
    auto &call = line(br22, Role::voice);
    // Recover pitch continuously from the mix. A syllable is a new MIDI
    // event with four moving spectral levels. No words or samples are stored.
    auto bend = [&](Line &dest, const Hit &h, bool voice, bool shout) {
        const int anchor = root + (voice ? (shout ? 36 : 29) : 38);
        auto path = tracker.trace(h, anchor - (voice ? 8 : 9), anchor + (voice ? 10 : 4), anchor, false, voice);
        if (path.empty())
            return;
        int gain = voice ? (shout ? curve::call_volume : curve::vowel_volume) : curve::lead_volume;
        auto notes = [&](int i) {
            double p = path[size_t(i)].midi;
            const double inferred = anchor + controls(h.frame + i, gain + 1);
            double difference = std::abs(p - inferred);
            if (voice)
            {
                if (difference > 9.)
                    p += p < inferred ? 12. : -12.;
                return inferred + limit(p - inferred, -2.45, 2.45) * (difference < 1.6 ? .76 : .38);
            }
            return difference > .8 ? inferred + .12 * (p - inferred) : .83 * p + .17 * inferred;
        };
        std::vector<double> melody;
        for (int j = 0; j < int(path.size()); ++j)
            melody.push_back(notes(j));
        int base = voice ? int(std::round(percentile(melody, .5))) : anchor;
        dest.event(h, base, 114);
        if (!voice)
            pick.event(h, anchor, 114);
        for (int i = 0; i < int(path.size()); ++i)
        {
            int frame = h.frame + i;
            double pos = h.time + .02 * i;
            auto get = [&](int k) { return melody[size_t(std::clamp(k, 0, int(melody.size()) - 1))]; };
            double midi = .65 * get(i) + .175 * (get(i - 1) + get(i + 1));
            dest.point("Pitch Offset", pos, semitone(midi - base));
            dest.point("volume", pos, controls(frame, gain));
            for (int band = 0; band < 4; ++band)
            {
                int k = gain + 2 + 2 * band;
                double centre = controls(frame, k);
                if (!voice)
                {
                    // The lead formants follow the bent harmonic series.
                    constexpr double floor[] = {100., 300., 550., 850.}, span[] = {1550., 2500., 4250., 7350.};
                    double hz = 440. * std::exp2((midi - 69.) / 12.);
                    double f = 100. * ((1 + band) * hz - floor[band]) / span[band];
                    centre = .28 * centre + .72 * f;
                }
                dest.point("Vocal F" + String(band + 1), pos, centre);
                dest.point("Vocal Gain " + String(band + 1), pos, controls(frame, k + 1));
            }
            if (voice)
            {
                dest.point("Vocal Focus", pos, controls(frame, gain + 10));
                dest.point("Noise Level", pos, controls(frame, gain + 11));
                dest.point("Vocal Breath", pos, controls(frame, gain + 12));
            }
            else
            {
                pick.point("volume", pos, controls(frame, curve::pick_volume));
                pick.point("Pitch Offset", pos,
                           semitone(.71 * (midi - anchor) + .29 * controls(frame, curve::pick_PitchOffset)));
            }
        }
    };
    for (auto &h : attacks(scan, b_riff, .59, 14, 2140, 160, -8))
        bend(lead, h, false, false);
    for (auto &h : attacks(scan, b_voice, .65, 5, 254, 46, -2))
        bend(formant, h, true, false);
    for (auto &h : attacks(scan, b_call, .63, 5, 268, 58))
        bend(call, h, true, true);

    auto &growl = line(br13, Role::melody);
    auto &edge = line(br14, Role::melody);
    auto &grind = line(br15, Role::bass);
    for (auto &h : attacks(scan, b_growl, .57, 11, 1560, 108, -3))
    {
        growl.event(h, root + 39, 100);
        grind.event(h, root + 12, 98, .58, .0027);
        for (int j = 0; j < 50 * h.length; j += 3)
        {
            growl.point("Pitch Offset", h.time + j * .02,
                        semitone(controls(h.frame + j, curve::rough_PitchOffset)));
            growl.point("Cutoff", h.time + j * .02, controls(h.frame + j, curve::rough_Cutoff));
            growl.point("volume", h.time + j * .02, controls(h.frame + j, curve::rough_volume));
            grind.point("Cutoff", h.time + j * .02, controls(h.frame + j, curve::grind_Cutoff));
        }
    }
    for (auto &h : attacks(scan, b_edge, .45, 10, 1380, 95, 5))
    {
        edge.event(h, root + 39, 98);
        for (int j = 0; j < 50 * h.length; j += 3)
        {
            edge.point("Cutoff", h.time + j * .02, controls(h.frame + j, curve::edge_Cutoff));
            edge.point("volume", h.time + j * .02, controls(h.frame + j, curve::edge_volume));
        }
    }
    auto &zap = line(br16, Role::melody);
    for (auto &h : attacks(scan, b_zap, .81, 5, 216))
    {
        zap.event(h, root + 18, 104);
        zap.point("Pitch Offset", h.time, 55.);
        zap.point("Pitch Offset", h.time + .16, 31.);
        zap.point("Cutoff", h.time, 12.6);
        zap.point("Cutoff", h.time + .2, 1.9);
    }
    auto &motor = line(br17, Role::melody);
    for (auto &h : attacks(scan, b_motor, .46, 2, 56))
        motor.event(h, root + 36, 85);
}

// Retain the tailored order of drive, EQ, short rooms and modulation.
// Overrides replace the requested family only. A missing time-based effect
// can be inserted on a pitched part without adding it to every drum mic.
inline Array<var> chainFor(Estimate &result, int idx, const Line &line, const Settings &settings,
                           const fingerprint::Fingerprint &scene, const fingerprint::Fingerprint &local)
{
    Array<var> chain, chosen;
    if (auto *list = line.patch["chain"].getArray())
        chain = *list;
    chosen = chain;
    Voice voice;
    voice.seed = 0;
    voice.label = line.patch["caption"].toString();
    voice.held = line.role == Role::pad ? 1. : .3;
    auto report = fingerprint::apply(chosen, settings, scene, local, voice, idx);
    const bool kit = line.role == Role::drums || line.role == Role::sound;
    const bool bass = line.role == Role::bass;
    auto configure = [&](int selection, const char *id, const char *name) {
        int previous = -1;
        for (int j = 0; j < chain.size(); ++j)
            if (chain[j]["id"].toString() == id)
            {
                previous = j;
                break;
            }
        const bool measuredDelay = String(name) == "delay" && scene.measured && !kit && !bass;
        if (selection == fingerprint::automatic && !measuredDelay)
        {
            report.getDynamicObject()->setProperty(name, previous < 0 ? String("Off")
                                                                      : "Studio " + String(id).substring(3));
            if (String(name) == "delay")
            {
                report.getDynamicObject()->setProperty("timing", previous < 0 ? "off" : "preset");
                auto params = previous < 0 ? var() : chain[previous]["values"];
                report.getDynamicObject()->setProperty(
                    "left_ms", previous < 0 ? 0. : 50. + 11.5 * double(params["Delay Time"]));
                report.getDynamicObject()->setProperty(
                    "right_ms", previous < 0 ? 0. : 50. + 11.5 * double(params["Delay Right Time"]));
            }
            return;
        }
        if (selection == fingerprint::off)
        {
            if (previous >= 0)
                chain.remove(previous);
            return;
        }
        if (previous < 0 && (kit || bass))
        {
            report.getDynamicObject()->setProperty(name, "Off");
            if (String(name) == "delay")
            {
                report.getDynamicObject()->setProperty("timing", "off");
                report.getDynamicObject()->setProperty("left_ms", 0.);
                report.getDynamicObject()->setProperty("right_ms", 0.);
            }
            return;
        }
        for (auto &item : chosen)
            if (item["id"].toString() == id)
            {
                if (previous >= 0)
                    chain.set(previous, item);
                else
                {
                    int position = chain.size();
                    if (String(name) != "reverb")
                        for (int n = 0; n < chain.size(); ++n)
                        {
                            auto existing = chain[n]["id"].toString();
                            if (existing == "AI Reverb" || (String(name) != "delay" && existing == "AI Delay"))
                            {
                                position = n;
                                break;
                            }
                        }
                    chain.insert(position, item);
                }
                break;
            }
    };
    configure(settings.chorus, "AI Chorus", "chorus");
    configure(settings.flanger, "AI Flanger", "flanger");
    configure(settings.phaser, "AI Phaser", "phaser");
    configure(settings.delay, "AI Delay", "delay");
    configure(settings.space, "AI Reverb", "reverb");
    if (!kit && !bass)
        result.matches.add(report);
    fingerprint::compress(chain, settings, result, idx, local, line.role);
    return chain;
}

inline void patterns(Estimate &result, const Part &line, int track, int length)
{
    int section = 0;
    const int span = 4 * result.beatsPerBar * 480;
    for (size_t i = 0; i < line.notes.size();)
    {
        // A pickup just before a section boundary (including the very last
        // hit) can be shorter than the sequencer's minimum clip length. Pad
        // the container, keeping the original note and export range intact.
        int start = std::min(line.notes[i].start, length - kMinSequenceSnapTicks);
        int stop = std::max(start + kMinSequenceSnapTicks, std::min(length, (start / span + 1) * span));
        Array<var> notes;
        do
        {
            auto &q = line.notes[i++];
            notes.add(array({q.start - start, q.duration, q.key, q.velocity}));
            stop = std::max(stop, q.start + q.duration);
            if (length - stop < kMinSequenceSnapTicks)
                stop = length;
        } while (i < line.notes.size() && line.notes[i].start < stop);
        result.notes += notes.size();
        result.operations.add(object({{"op", "pattern"},
                                      {"track", track},
                                      {"id", "import-" + String(track) + "-" + String(++section)},
                                      {"start", start},
                                      {"length", stop - start},
                                      {"notes", var(notes)}}));
    }
}

inline bool arrange(Estimate &result, const Settings &settings, const Audio &pcm, const std::vector<Slice> &frames,
                    const fingerprint::Fingerprint &scene, const std::vector<fingerprint::Frame> &levels,
                    const Progress &fn)
{
    if (!settings.harmony || pcm.side.empty() || result.seconds < 3.)
        return false;
    Scan scan;
    scan.analyse(pcm, frames, fn);
    if (scan.genre < 0)
        return false;
    scan.accents(fn);
    const bool funk = scan.genre == 1;
    Parts parts(scan, result, settings.drums);
    progress(fn, .689, "Fitting separate parts and pitch bends");
    if (funk)
    {
        parts.funkParts();
        parts.details();
    }
    else
        parts.breaksParts(pcm);
    int pitchedNotes = 0;
    for (auto &line : parts.lines)
        if (line.role != Role::drums)
            pitchedNotes += int(line.notes.size());
    if (pitchedNotes < std::max(1, int(result.seconds * .20)))
        return false;
    result.style = funk ? "Synth funk" : "Electronic breakbeat";
    result.genre = result.style;
    result.genreSupport = limit(scan.confidence);
    auto &ops = result.operations;
    ops.add(object({{"op", "tempo"},
                    {"bpm", int(std::round(result.bpm))},
                    {"points", array({array({0, result.bpm}), array({parts.length, result.bpm})})}}));
    std::optional<PadMap> pads;
    if (!funk && settings.drums)
        pads.emplace();
    juce::StringArray folders;
    for (auto &line : parts.lines)
    {
        if (line.notes.empty())
            continue;
        line.clean();
        int idx = result.tracks++;
        progress(fn, .81 + .08 * idx / parts.lines.size(), "Fitting EQ, dynamics and effects");
        String folder = line.role == Role::drums    ? "Rhythm"
                        : line.role == Role::bass   ? "Bass"
                        : line.role == Role::sound  ? "Sound effects"
                        : line.role == Role::keys   ? "Keys"
                        : line.role == Role::voice  ? "Synth voices"
                        : line.role == Role::pad    ? "Strings"
                        : line.role == Role::guitar ? "Guitars"
                                                    : "Synths";
        if (!folders.contains(folder))
        {
            ops.add(object({{"op", "folder"}, {"id", folder}, {"name", folder}}));
            folders.add(folder);
        }
        ops.add(
            object({{"op", "track"}, {"name", line.patch["caption"]}, {"instrument", line.patch["instrument"]}}));
        auto values = line.patch["values"];
        double pan = double(line.patch["pan"]);
        if (line.role != Role::bass && line.role != Role::sound)
            pan = limit(pan * (funk ? 1.12 : 1.31), -.91, .91);
        if (pads && line.role == Role::drums)
            pads->resolve(values, result);
        ops.add(object({{"op", "params"}, {"track", idx}, {"values", values}}));
        // Recover the upper-mid balance after summing the dry patch layers.
        // The low register retains headroom and the kick stays centred.
        double trim = 0.;
        if (funk)
        {
            if (line.role == Role::bass)
                trim = -.65;
            else if (line.role == Role::melody || line.role == Role::pad)
                trim = 1.23;
            else if (line.role == Role::keys)
                trim = .42;
            else if (line.role == Role::guitar || line.role == Role::sound)
                trim = 1.10;
            else if (line.role == Role::drums)
                trim = line.notes.front().key <= 37 ? -.47 : .52;
        }
        else
        {
            if (line.role == Role::voice)
                trim = 1.38;
            else if (line.role == Role::melody)
                trim = .85;
            else if (line.role == Role::drums && line.notes.front().key > 37)
                trim = .48;
        }
        ops.add(object({{"op", "mix"},
                        {"track", idx},
                        {"volume", line.volume},
                        {"gain_db", double(line.patch["gain"]) + trim},
                        {"pan", pan},
                        {"folder", folder}}));
        patterns(result, line, idx, parts.length);
        for (auto &lane : line.envelopes)
        {
            if (lane.second.size() < 2)
                continue;
            Array<var> points;
            for (auto &[at, value] : lane.second)
                points.add(array({at, value}));
            ops.add(
                object({{"op", "automation"}, {"track", idx}, {"target", lane.first}, {"points", var(points)}}));
        }
        auto local = fingerprint::measure(levels, &line, parts.tps);
        auto chain = chainFor(result, idx, line, settings, scene, local);
        if (!chain.isEmpty())
            ops.add(object({{"op", "fx"}, {"track", idx}, {"chain", var(chain)}}));
    }
    auto master = object({{"op", "master"}, {"volume", funk ? 1.74 : 1.13}, {"ceiling_db", -1.25}});
    if (settings.masterWidth)
    {
        // Match side energy conservatively. Mono recordings should not acquire
        // a wide stereo image merely because the chosen patches are stereo.
        const auto energy = [](const auto &x) { return std::inner_product(x.begin(), x.end(), x.begin(), 0.); };
        const double ratio = std::sqrt(energy(pcm.side) / std::max(1.e-12, energy(pcm.mono)));
        const double anchor = funk ? .395 : .297;
        const double width = (funk ? 1.51 : 1.38) * std::pow(limit(ratio / anchor), .65);
        const double excess = std::min(.18, std::max(0., ratio / anchor - 1.) * .42);
        master.getDynamicObject()->setProperty("stereo_width", width + excess);
    }
    ops.add(master);
    ops.add(object({{"op", "range"}, {"start", 0}, {"end", parts.length}}));
    progress(fn, .90, "Building editable tracks");
    return true;
}
} // namespace aims::rebuild::groove
