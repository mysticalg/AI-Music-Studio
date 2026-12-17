#pragma once
namespace aims::rebuild::pulse
{
// Spectral correction for the measured program, followed by time-based effects.
// Mix and feedback are starting values. Time, modulation and drive follow the input.
struct Insert
{
    double mix, feedback, chorus, depth, room;
    double eq[6][3];
};
inline constexpr Insert inserts[] = {
    {0.000,
     0.000,
     0.000,
     0.000,
     0.000,
     {{15.2157, 50.8333, 12.8205},
      {20.0246, 53.1111, 17.0940},
      {22.8785, 54.7500, 19.6581},
      {26.9142, 49.1667, 14.5299},
      {35.0000, 50.0000, 6.0000},
      {35.0000, 50.0000, 6.0000}}}, // Astral Bass
    {30.000,
     33.000,
     0.000,
     0.000,
     11.000,
     {{16.0437, 37.4722, 8.1197},
      {19.9365, 58.7778, 13.6752},
      {24.9813, 42.0833, 17.6068},
      {31.0054, 46.8056, 15.3846},
      {34.2460, 48.0556, 9.0598},
      {38.8412, 59.8333, 9.8291}}}, // Astral Prism
    {25.000,
     28.000,
     0.000,
     0.000,
     11.000,
     {{19.8474, 45.8333, 14.1026},
      {25.1777, 51.5278, 14.8718},
      {28.5444, 45.2778, 16.2393},
      {31.2589, 56.6667, 12.8205},
      {35.6476, 58.8889, 12.0513},
      {43.9460, 56.5278, 10.0855}}}, // Flying Star Lead
    {34.000,
     37.000,
     0.000,
     0.000,
     15.000,
     {{31.4250, 53.6111, 9.0598},
      {38.3221, 55.0000, 17.0940},
      {42.9294, 46.1111, 16.4103},
      {46.8287, 52.5000, 11.1111},
      {53.8465, 60.2778, 11.1111},
      {35.0000, 50.0000, 6.0000}}}, // Astral Parallax
    {40.000,
     46.000,
     20.000,
     26.000,
     18.000,
     {{34.7224, 57.0278, 10.2564},
      {41.4470, 56.9444, 8.8889},
      {49.4877, 65.6944, 8.6325},
      {58.5861, 67.9167, 8.3761},
      {35.0000, 50.0000, 6.0000},
      {35.0000, 50.0000, 6.0000}}}, // Astral Refraction
    {45.000,
     57.000,
     18.000,
     21.000,
     18.000,
     {{34.9335, 53.5000, 11.9658},
      {46.6304, 53.9444, 7.9487},
      {58.8616, 60.7222, 5.9829},
      {35.0000, 50.0000, 6.0000},
      {35.0000, 50.0000, 6.0000},
      {35.0000, 50.0000, 6.0000}}}, // Astral Glass
    {41.000,
     53.000,
     0.000,
     0.000,
     29.000,
     {{32.3006, 56.8056, 8.2051},
      {45.9189, 59.1667, 10.2564},
      {54.7889, 60.9722, 7.8632},
      {62.0308, 55.5556, 9.4017},
      {35.0000, 50.0000, 6.0000},
      {35.0000, 50.0000, 6.0000}}}, // Astral Photons
    {4.400,
     19.000,
     0.000,
     0.000,
     0.000,
     {{16.0437, 49.3611, 14.0171},
      {21.3156, 58.6944, 15.6410},
      {24.5242, 42.9444, 16.5812},
      {27.5114, 53.7778, 16.2393},
      {33.8886, 52.3056, 10.2564},
      {39.4507, 54.2778, 10.0855}}}, // Dancing Galaxy Bass
    {42.794,
     40.056,
     0.000,
     0.000,
     5.093,
     {{21.6088, 52.3611, 11.5385},
      {26.1935, 51.3056, 9.3162},
      {32.1977, 55.1111, 11.9658},
      {37.9035, 53.3333, 6.8376},
      {45.3927, 62.4167, 11.5385},
      {55.3734, 63.5278, 8.8034}}}, // Galaxy Quasar
    {41.976,
     42.732,
     16.000,
     36.000,
     7.639,
     {{21.8222, 54.1944, 10.0000},
      {26.8732, 46.3889, 8.7179},
      {30.4520, 46.9444, 8.1197},
      {36.7742, 56.6389, 8.5470},
      {47.6951, 60.6667, 9.4017},
      {53.7776, 57.7500, 7.1795}}}, // Galaxy Gravity
    {40.627,
     42.192,
     16.000,
     45.000,
     6.734,
     {{26.4537, 41.6667, 7.3504},
      {31.0054, 49.1667, 6.8376},
      {34.6798, 58.9722, 7.2650},
      {39.7241, 52.8333, 11.7949},
      {48.7020, 57.3611, 9.7436},
      {51.9895, 63.1389, 8.8889}}}, // Galaxy Pulsar
    {51.620,
     41.080,
     13.000,
     35.000,
     6.059,
     {{22.7532, 55.1389, 9.0598},
      {26.8732, 47.3889, 10.0000},
      {30.2110, 53.0556, 8.2906},
      {33.7061, 54.8889, 8.9744},
      {40.6161, 57.8056, 8.0342},
      {54.5905, 50.6944, 10.2564}}}, // Galaxy Ion
    {41.000,
     42.000,
     15.000,
     42.000,
     11.000,
     {{30.9197, 51.8056, 6.8376},
      {36.6266, 54.5556, 7.1795},
      {41.6881, 52.9722, 9.4017},
      {45.8253, 53.2778, 11.0256},
      {56.1907, 48.7778, 8.8034},
      {72.3432, 57.6944, 7.6068}}}, // Galaxy Brass
    {36.438,
     42.556,
     15.000,
     29.000,
     8.068,
     {{27.8917, 43.4722, 8.5470},
      {30.4221, 47.0833, 14.1026},
      {32.8765, 48.3056, 10.0855},
      {37.0108, 55.8333, 8.1197},
      {44.4154, 53.3889, 9.9145},
      {49.8269, 56.1111, 12.5641}}}, // Dancing Galaxy Lead
    {56.866,
     41.318,
     0.000,
     0.000,
     4.559,
     {{32.6791, 55.3333, 9.4017},
      {39.3277, 52.0833, 11.5385},
      {46.7298, 47.8056, 9.6581},
      {55.6598, 51.6667, 7.0085},
      {35.0000, 50.0000, 6.0000},
      {35.0000, 50.0000, 6.0000}}}, // Glass Arpeggio
    {56.300,
     36.900,
     0.000,
     0.000,
     3.400,
     {{32.6043, 51.7500, 13.7607},
      {37.0469, 49.5556, 9.4017},
      {41.4200, 49.3333, 12.3932},
      {47.9751, 50.0278, 5.0427},
      {35.0000, 50.0000, 6.0000},
      {35.0000, 50.0000, 6.0000}}}, // Silver Orbit
    {44.500,
     41.700,
     0.000,
     0.000,
     2.500,
     {{35.9037, 47.5000, 10.2564},
      {45.2533, 51.0556, 5.9829},
      {58.4193, 52.7778, 5.1282},
      {35.0000, 50.0000, 6.0000},
      {35.0000, 50.0000, 6.0000},
      {35.0000, 50.0000, 6.0000}}}, // Galaxy Beacon
    {24.700,
     38.800,
     0.000,
     0.000,
     15.000,
     {{36.5894, 55.8611, 8.1197},
      {40.2857, 51.6111, 10.1709},
      {48.8087, 46.5000, 11.8803},
      {53.6390, 53.7222, 12.2222},
      {60.8540, 65.6667, 8.8889},
      {69.5420, 56.9167, 5.9829}}}, // Mercury Drops
};
static_assert(std::size(inserts) == std::size(colour::names));
template <class Add> inline void design(Add fx, const Voice &voice, double bpm)
{
    const auto &group = inserts[voice.seed];
    auto correction = object({{"Parametric EQ Mode", 100}});
    auto set = [&](String key, double val) {
        correction.getDynamicObject()->setProperty(juce::Identifier(key), limit(val, 0, 100));
    };
    for (int i = 0; i < 6; ++i)
    {
        auto id = String(i + 1);
        set("Param EQ Freq " + id, group.eq[i][0]);
        set("Param EQ Gain " + id, 50 + .78 * (group.eq[i][1] - 50));
        set("Param EQ Q " + id, group.eq[i][2]);
    }
    fx("AI Parametric EQ", correction);
    if (group.mix == 0)
    {
        fx("AI Compressor",
           object({{"Threshold", 77}, {"Ratio", 5}, {"Comp Attack", 9}, {"Comp Release", 15}, {"Makeup Gain", 1}}));
        return;
    }
    // Look for changes in spectral envelope and energy a dotted eighth
    // after each attack. Side-channel energy tends to increase on repeats.
    double change = 0, side = 0;
    int pairs = 0;
    for (size_t i = 1; i < voice.events.size(); ++i)
    {
        auto &a = voice.events[i - 1];
        auto &b = voice.events[i];
        if (b.first - a.first > 900)
            continue;
        change += std::abs(b.colour - a.colour) + .63 * std::abs(brightness(a) - brightness(b));
        side += std::min(1., std::abs(b.pan - a.pan) + b.width);
        ++pairs;
    }
    double motion = limit(change / std::max(1, pairs) * 1.75);
    double spread = limit(side / std::max(1, pairs));
    double trail = limit(voice.echo);
    bool resonant = group.depth > 25 || (voice.brightness > .62 && group.mix > 22);
    if (group.chorus > 0)
        fx("AI Chorus", object({{"FX Mix", group.chorus * (.72 + .45 * spread)},
                                {"FX Rate", 1.2 + motion * 2.5},
                                {"FX Intensity", group.depth},
                                {"FX Colour", 46},
                                {"FX Spread", 73 + 17 * spread}}));
    if (group.mix > 22 && (resonant || motion > .3))
    {
        fx(motion > .46 ? "AI Phaser" : "AI Flanger", object({{"FX Mix", 6 + 9 * motion + 4 * spread},
                                                              {"FX Spread", 82 + 15 * motion},
                                                              {"FX Rate", .42 + 1.54 * motion},
                                                              {"FX Intensity", 32 + 48 * motion},
                                                              {"FX Colour", 33 + 35 * voice.brightness}}));
    }
    auto delay = [&](double beats) { return 100 * limit((60 / bpm * beats - .05) / 1.15); };
    double fb = limit(group.feedback * .85 + trail * 19 + spread * 5, 24, 69);
    double wet = limit(group.mix * (.75 + .32 * trail + .15 * spread), 10, 58);
    fx("AI Delay", object({{"FX Mix", wet},
                           {"Delay Time", delay(.75)},
                           {"Delay Right Time", delay(1.5)},
                           {"Delay Feedback", fb},
                           {"Delay Right Feedback", fb * .94},
                           {"Delay Pattern", 100},
                           {"Delay Left Cutoff", 68 + 12 * voice.brightness},
                           {"Delay Right Cutoff", 65 + 10 * voice.brightness}}));
    if (group.mix > 22 && (resonant || motion > .28))
        fx("AI Overdrive", object({{"FX Mix", 4 + 7 * motion},
                                   {"Drive", 27 + 34 * motion},
                                   {"Tone", 43 + 13 * spread},
                                   {"Saturation Type", 33.3333},
                                   {"FX Spread", 45}}));
    if (group.room > 0)
        fx("AI Reverb", object({{"FX Mix", limit(group.room * (.82 + .37 * trail), 4, 24)},
                                {"Reverb Time", 42 + 24 * trail},
                                {"Reverb Damping", 39},
                                {"FX Spread", 78}}));
}
} // namespace aims::rebuild::pulse
