#pragma once
#include "StudioMasterSettings.h"
#include <juce_audio_basics/juce_audio_basics.h>
#include <cmath>

// Final stereo trim, before the linked peak ceiling. No delay line and no
// extra channel buffers. A neutral session takes the bit-transparent fast path.
struct StudioStereoOutput
{
    void configure(const aims::StudioMasterSettings& spec) noexcept
    {
        widthTarget = juce::jlimit(0.f, 2.f, float(spec.width));
        cutTarget = spec.removeDc ? 1.f : 0.f;
    }

    void prepare(double sampleRate) noexcept
    {
        if (rate == sampleRate) return;
        rate = sampleRate;
        auto coefficient = [sampleRate](double hz)
        {
            const auto g = std::tan(juce::MathConstants<double>::pi * hz / sampleRate);
            return g / (1.0 + g);
        };
        dcPole = coefficient(7.5);
        sidePole = coefficient(120.0);
        width.reset(rate, 0.015);
        cut.reset(rate, 0.015);
        clearFilters();
    }

    void reset(bool bypassed) noexcept
    {
        width.setCurrentAndTargetValue(bypassed ? 1.f : widthTarget);
        cut.setCurrentAndTargetValue(bypassed ? 0.f : cutTarget);
        clearFilters();
    }

    void process(juce::AudioBuffer<float>& stereo, bool bypassed) noexcept
    {
        width.setTargetValue(bypassed ? 1.f : widthTarget);
        cut.setTargetValue(bypassed ? 0.f : cutTarget);
        if (!width.isSmoothing() && !cut.isSmoothing()
            && width.getCurrentValue() == 1.f && cut.getCurrentValue() == 0.f)
        {
            clearFilters();
            return;
        }

        auto* l = stereo.getWritePointer(0);
        auto* r = stereo.getWritePointer(1);
        for (int i = 0; i < stereo.getNumSamples(); ++i)
        {
            const auto wet = cut.getNextValue();
            const auto w = width.getNextValue();
            const double left = std::isfinite(l[i]) ? l[i] : 0.f;
            const double right = std::isfinite(r[i]) ? r[i] : 0.f;
            const auto x = left - wet * lowpass(left, dcPole, dcL);
            const auto y = right - wet * lowpass(right, dcPole, dcR);
            const auto side = 0.5 * (x - y);
            const auto highSide = side - lowpass(side, sidePole, bass);
            // Narrow the entire side signal down to mono. For expansion, add
            // only the high-passed side signal, leaving the mid unchanged.
            const auto delta = (w - 1.0) * (w > 1.f ? highSide : side);
            l[i] = float(x + delta);
            r[i] = w == 0.f ? l[i] : float(y - delta);
        }
    }

private:
    static double lowpass(double x, double pole, double& state) noexcept
    {
        const auto change = (x - state) * pole;
        const auto low = state + change;
        state = low + change;
        return low;
    }
    void clearFilters() noexcept { dcL = dcR = bass = 0; }

    juce::SmoothedValue<float> width { 1.f }, cut;
    float widthTarget = 1.f, cutTarget = 0.f;
    double rate = 0, dcPole = 0, sidePole = 0, dcL = 0, dcR = 0, bass = 0;
};

// Feed-forward stereo-linked dynamics. The post-fader key is withheld from
// the bed and added back at unity. The bus compressor hears the complete mix.
struct StudioDynamics
{
    int key = -1;
    float depth = 0, releaseMs = 120, threshold = 0;
    float duck = 0, rms = 0, busGain = 1;
    float ceiling = 0, peakRelease = 0;
    double rate = 0, peakGain = 1;
    float keyAttack = 0, keyRelease = 0, attack = 0, release = 0, smoothing = 0;
    int hold = 0, holdSamples = 0;

    StudioStereoOutput output;
    void resetGain() noexcept { duck = rms = 0; busGain = 1; peakGain = 1; hold = 0; }
    void reset(bool bypassed = false) noexcept { resetGain(); output.reset(bypassed); }

    void configure(const juce::var& spec, bool preserve, bool bypassed = false)
    {
        aims::StudioMasterSettings settings;
        if (const auto* obj = spec.getDynamicObject())
        {
            if (obj->hasProperty("key")) settings.key = int(obj->getProperty("key"));
            if (obj->hasProperty("release")) settings.releaseMs = double(obj->getProperty("release"));
            settings.duckDb = double(obj->getProperty("depth"));
            settings.compressorDb = double(obj->getProperty("threshold"));
            settings.ceilingDb = double(obj->getProperty("output_ceiling"));
            if (obj->hasProperty("stereo_width")) settings.width = double(obj->getProperty("stereo_width"));
            settings.removeDc = bool(obj->getProperty("remove_dc"));
        }
        settings.bypass = bypassed;
        apply(settings, preserve);
    }

    void apply(const aims::StudioMasterSettings& settings, bool preserve) noexcept
    {
        const auto limit = static_cast<float>(settings.ceilingDb);
        const auto nextCeiling = limit < 0 ? juce::Decibels::decibelsToGain(juce::jmax(-12.f,limit)) : 0.f;
        if (ceiling == 0 || nextCeiling == 0)
            peakGain = 1.f;
        ceiling = nextCeiling;
        output.configure(settings);
        if (!preserve) reset(settings.bypass);
        else if (key != settings.key) { duck = 0; hold = 0; }
        key = settings.key;
        depth = 1 - juce::Decibels::decibelsToGain(-juce::jlimit(0.f,12.f,float(settings.duckDb)));
        const auto ms = juce::jlimit(30.f,400.f,float(settings.releaseMs));
        if (releaseMs != ms) rate = 0;
        releaseMs = ms;
        const auto comp = static_cast<float>(settings.compressorDb);
        if (threshold == 0.f || comp >= 0.f) { rms = 0; busGain = 1; }
        threshold = comp < 0 ? juce::Decibels::decibelsToGain(juce::jmax(-42.f,comp)) : 0;
    }

    void prepare(double sr)
    {
        if (rate == sr) return;
        rate = sr;
        output.prepare(sr);
        const auto smooth = [sr](double ms) { return float(-std::expm1(-1000.0 / (sr * ms))); };
        keyAttack = smooth(0.85);
        keyRelease = smooth(releaseMs * 0.44);
        holdSamples = int(sr * 0.011);
        attack = smooth(16.0);
        release = smooth(128.0);
        smoothing = smooth(3.0);
        peakRelease = smooth(40.0);
    }

    void blend(juce::AudioBuffer<float>& buffer, int start, int count,
               const juce::AudioBuffer<float>& kick) noexcept
    {
        auto* l = buffer.getWritePointer(0,start);
        auto* r = buffer.getWritePointer(1,start);
        const auto* kl = kick.getReadPointer(0);
        const auto* kr = kick.getReadPointer(1);
        for (int i=0; i<count; ++i)
        {
            const auto peak = juce::jmax(std::abs(kl[i]),std::abs(kr[i]));
            const auto target = juce::jlimit(0.f, 1.f, (peak - 0.009f) * 6.4f);
            if (target > duck)
            {
                duck += keyAttack * (target-duck);
                hold = holdSamples;
            }
            else if (hold > 0) --hold;
            else duck += keyRelease * (target-duck);
            const float gain = 1 - depth * duck;
            l[i] = l[i]*gain + kl[i];
            r[i] = r[i]*gain + kr[i];
        }
    }

    void compress(juce::AudioBuffer<float>& stereo) noexcept
    {
        auto* l = stereo.getWritePointer(0);
        auto* r = stereo.getWritePointer(1);
        const auto power = threshold * threshold;
        for (int i=0; i<stereo.getNumSamples(); ++i)
        {
            const float x = .5f * (l[i]*l[i] + r[i]*r[i]);
            rms += (x > rms ? attack : release) * (x-rms);
            // Square-root of the RMS ratio gives 2:1 above threshold.
            const auto target = rms > power ? std::sqrt(std::sqrt(power / rms)) : 1.f;
            busGain += smoothing * (target-busGain);
            l[i] *= busGain;
            r[i] *= busGain;
        }
    }

    // Optional final sample-peak stage, after the master fader. Both channels
    // use the same gain. No lookahead, block-size dependency or makeup gain.
    void limitOutput(juce::AudioBuffer<float>& stereo) noexcept
    {
        if (ceiling <= 0.f) return;
        auto* l = stereo.getWritePointer(0);
        auto* r = stereo.getWritePointer(1);
        for (int i = 0; i < stereo.getNumSamples(); ++i)
        {
            if (!std::isfinite(l[i])) l[i] = 0.f;
            if (!std::isfinite(r[i])) r[i] = 0.f;
            const double peak = juce::jmax(std::abs(l[i]), std::abs(r[i]));
            if (peakGain == 1.0 && peak <= ceiling) continue;
            if (peakGain < 1.0)
            {
                peakGain += peakRelease * (1.0 - peakGain);
                if (peakGain > 0.99999999) peakGain = 1.0;
            }
            if (peak * peakGain > ceiling)
                peakGain = ceiling / peak;
            l[i] = static_cast<float>(l[i] * peakGain);
            r[i] = static_cast<float>(r[i] * peakGain);
        }
    }
};

