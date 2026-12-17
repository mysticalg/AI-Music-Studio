#pragma once
namespace aims::rebuild::groove
{
inline int resonance(const Scan &scan, const Hit &h, int low, int high, bool wide = false)
{
    int winner = low;
    double best = -1.;
    for (int note = low; note <= high; ++note)
    {
        double score = 0;
        for (int j = 1; j <= std::min(12, std::max(2, int(50 * h.length))); ++j)
        {
            auto &f = scan.at(h.frame + j);
            auto power = [&](int key) {
                if (key > 107)
                    return 0.;
                return (wide ? 1.3 : .4) * f.side[key - 24] + (wide ? .33 : 1.) * f.mid[key - 24];
            };
            score += power(note) + .37 * power(note + 12) + .25 * power(note + 19);
        }
        if (score > best)
        {
            best = score;
            winner = note;
        }
    }
    return winner;
}

inline void Parts::details()
{
    auto colour = [&](const Hit &h) {
        auto &o = scan.at(h.frame + 1);
        return limit(4.6 * o.trans[2] / (o.trans[0] + 1.e-7));
    };
    if (drums)
    {
        auto &rolls = line(fn7, Role::drums);
        for (auto &h : accents(scan, art::f_roll, .69, 3, 110))
            rolls.event(h, 38, 90);
        auto &pairs = line(fn23, Role::drums);
        for (auto &h : accents(scan, art::f_pair, .63, 5, 335))
            pairs.event(h, 43, 104);
        for (auto &h : accents(scan, art::f_flourish, .72, 7, 450))
            pairs.event(h, 45, 99);

        // Factory effects pads are shared by several transients. Position
        // moving sounds with the observed stereo balance at each attack.
        auto &impacts = line(fn8, Role::sound);
        auto &steps = line(fn9, Role::sound);
        auto &wind = line(fn10, Role::sound);
        auto &room = line(fn11, Role::sound);
        auto &howl = line(fn12, Role::sound);
        auto &thunder = line(fn13, Role::sound);
        for (auto &h : accents(scan, art::f_turn, .74, 8, 465))
            impacts.event(h, 36, 68);
        for (auto &h : accents(scan, art::f_bang, .77, 8, 610))
            impacts.event(h, 39, 71);
        for (auto &h : accents(scan, art::f_bolt, .77, 8, 426))
            impacts.event(h, 50, 66);
        for (auto &h : accents(scan, art::f_steps, .73, 11, 294))
        {
            double pan = 0, weight = 0;
            auto &o = scan.at(h.frame + 1);
            for (int k = 18; k < 84; ++k)
            {
                double level = o.mid[k] + o.side[k];
                pan -= o.pan[k] * level;
                weight += level;
            }
            steps.point("pan", h.time, limit(2.3 * pan / (weight + 1.e-8), -.87, .87));
            steps.event(h, 40 + int(std::round(2 * colour(h))), 93);
        }
        auto stereo = [&](art::Channel ch, int key, int lengthMs, int hold) {
            for (auto &h : accents(scan, ch, .73, 21, lengthMs, hold))
            {
                wind.event(h, key, 90);
                room.event(h, key + 1, 92, 1., .014);
            }
        };
        stereo(art::f_hinge, 37, 4500, 320);
        stereo(art::f_wind, 43, 4200, 302);
        stereo(art::f_rain, 45, 3000, 0);
        for (auto &h : accents(scan, art::f_howl, .73, 40, 3140, 265))
        {
            const double peak = scan.at(h.frame + 1).trans[2] * scan.at(h.frame + 1).scale;
            howl.event(h, peak > .38 ? 49 : h.length < 3.3 ? 48 : 47, 102);
            howl.point("pan", h.time, -.31);
            howl.point("pan", h.time + h.length, .52);
        }
        for (auto &h : accents(scan, art::f_light, .74, 18, 1550))
            thunder.event(h, colour(h) > .44 ? 58 : 55, 74);
        auto &stabs = line(fn30, Role::sound);
        auto &shadow = line(fn31, Role::sound);
        for (auto &h : accents(scan, art::f_laugh, .71, 5, 198))
            stabs.event(h, 52 + int(std::round(2 * colour(h))), 103);
        for (auto &h : accents(scan, art::f_answer, .74, 4, 178))
            shadow.event(h, 53, 96);
    }

    // Split the two registrations so their tone, stereo position and
    // dynamics can be edited separately even when the onsets coincide.
    auto &organ = line(fn14, Role::keys);
    auto &octave = line(fn32, Role::keys);
    for (auto &h :
         withSustain(scan, model::count + int(art::f_organHold), accents(scan, art::f_organ, .80, 58, 4040, 244)))
    {
        int key = resonance(scan, h, 34, 41);
        organ.event(h, key, 96);
        octave.event(h, key + 12, 95, 1., .005);
        for (int j = 0; j < int(h.length * 50); j += 10)
        {
            const auto &f = scan.at(h.frame + j);
            double lo = limit(f.scale * 5. * (f.mid[key - 24] + f.mid[key - 12]));
            double hi = limit(f.scale * 6. * (f.side[key - 12] + f.mid[key] + .5 * f.mid[key - 12]));
            organ.point("volume", h.time + .02 * j, organ.volume * (.70 + .67 * lo));
            octave.point("volume", h.time + .02 * j, octave.volume * (.85 + .92 * hi));
        }
    }
    auto &bell = line(fn15, Role::keys);
    auto &shimmer = line(fn33, Role::keys);
    for (auto &h : accents(scan, art::f_flash, .84, 44, 3540, 242))
    {
        int key = resonance(scan, h, 82, 88, true);
        bell.event(h, key, 98);
        shimmer.event(h, key + 12, 88, .984, .033);
    }
    auto &pedal = line(fn20, Role::bass);
    for (auto &h : accents(scan, art::f_pedal, .70, 6, 325, 240))
        pedal.event(h, resonance(scan, h, 32, 49), 104);
    auto &high = line(fn28, Role::pad);
    for (auto &h : accents(scan, art::f_upper, .69, 8, 744, 183))
    {
        auto chord = notes(h.frame, 5, 4, 3);
        for (int key : chord)
            high.event(h, key, 95);
    }
    auto &call = line(fn29, Role::melody);
    for (auto &h : accents(scan, art::f_moon, .49, 4, 210, 47))
    {
        const int pitch = notes(h.frame, 6, 1).front();
        call.event(h, pitch, 76);
        call.point("pan", h.time, limit(scan.at(h.frame + 2).pan[pitch - 24] * 1.2, -.44, .44));
    }
    auto &shout = line(fn36, Role::melody);
    for (auto &h : accents(scan, art::f_shout, .82, 6, 186))
    {
        const int key = notes(h.frame, 7, 1).front();
        shout.event(h, key, 107);
        // Keep the moving pitch and width of short high replies.
        double last = key;
        for (int j = 0; j <= int(h.length * 50); ++j)
        {
            Hit slice = h;
            slice.frame += j;
            slice.length = .04;
            double p = resonance(scan, slice, key - 8, key + 4, true);
            last = .66 * last + .34 * p;
            double time = h.time + .02 * j;
            const auto &f = scan.at(slice.frame);
            shout.point("Pitch Offset", time, 50. + (last - key) * (100. / 24.));
            shout.point("volume", time,
                        shout.volume * (.47 + limit(7 * f.scale * (f.side[key - 24] + f.mid[key - 24]))));
            shout.point("pan", time, limit(f.pan[key - 24], -.45, .45));
        }
    }
}
} // namespace aims::rebuild::groove
