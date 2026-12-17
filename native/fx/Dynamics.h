#pragma once
// Stereo-linked, zero-latency character processors. Timings and detector choices
// are interpretations of the named families. All modes share the insert controls.
// There is no lookahead or intersample peak guarantee.
struct DynamicsEngine
{
    enum Model
    {
        classic,
        fet,
        opto,
        tube,
        hardVca,
        bus,
        dual,
        clean,
        adaptive,
        weighted,
        bridge,
        harmonic,
        threeBand
    };
    float power = 0, peak = 0, memory = 0, reduction = 0, slow = 0, low[2]{};

    static float knee(int model)
    {
        constexpr float widths[]{0, 3, 10, 15, 0, 5, 4, 9, 1, 5, 11, 4, 6};
        return widths[jlimit(0, (int)threeBand, model)];
    }

    // The same law drives the gain computer and the compressor editor.
    static float curve(int model, float over, float ratio)
    {
        const float width = knee(model);
        if (over <= -.5f * width)
            return 0;
        const float x = over < .5f * width ? square(over + .5f * width) / (2.f * width) : over;
        float slope = 1.f - 1.f / ratio;
        if (model == tube)
            slope *= .45f + .55f * x / (x + 6.f);
        if (model == bridge)
            slope *= .82f + .18f * x / (x + 4.f);
        return x * slope;
    }

    float shade[2]{}, bandMemory[3]{}, attenuation[3]{};
    // Three complementary bands with a shared stereo gain for each band.
    // Low + middle + high reconstruct the input at ratio 1, at zero latency.
    void multiband(float *l, float *r, int n, float sr, float threshold, float ratio, float attack, float release,
                   float makeup)
    {
        const auto smooth = [sr](float ms) { return -std::expm1(-1000.f / (ms * sr)); };
        const float splitLow = smooth(1000.f / (MathConstants<float>::twoPi * 145.f));
        const float splitHigh = smooth(1000.f / (MathConstants<float>::twoPi * 3150.f));
        const float a[] = {smooth(attack * 2.3f), smooth(attack), smooth(attack * .32f)};
        const float b[] = {smooth(release * 1.8f), smooth(release), smooth(release * .69f)};
        const float hold[] = {smooth(10), smooth(3), smooth(.82f)};
        const float offset[] = {0.f, -2.f, -5.f};
        const float makeupGain = Decibels::decibelsToGain(makeup);
        for (int i = 0; i < n; ++i)
        {
            float input[] = {l[i], r[i]}, bands[3][2], output[2]{};
            for (int c = 0; c < 2; ++c)
            {
                low[c] += splitLow * (input[c] - low[c]);
                shade[c] += splitHigh * (input[c] - shade[c]);
                bands[0][c] = low[c];
                bands[1][c] = shade[c] - low[c];
                bands[2][c] = input[c] - shade[c];
            }
            reduction = 0;
            for (int j = 0; j < 3; ++j)
            {
                float level = jmax(std::abs(bands[j][0]), std::abs(bands[j][1]));
                float &detector = bandMemory[j];
                detector = jmax(level, detector + hold[j] * (level - detector));
                auto target = curve(threeBand, Decibels::gainToDecibels(detector) - threshold - offset[j], ratio);
                float &gr = attenuation[j];
                gr += (target - gr) * (target > gr ? a[j] : b[j]);
                reduction = jmax(reduction, gr);
                const float gain = Decibels::decibelsToGain(-gr);
                for (int c = 0; c < 2; ++c)
                    output[c] += gain * bands[j][c];
            }
            l[i] = output[0] * makeupGain;
            r[i] = output[1] * makeupGain;
        }
    }

    void process(float *l, float *r, int n, int mode, float sr, float threshold, float ratio, float attack,
                 float release, float makeup)
    {
        if (mode == threeBand)
        {
            multiband(l, r, n, sr, threshold, ratio, attack, release, makeup);
            return;
        }
        const auto coeff = [sr](float ms) { return -std::expm1(-1000.f / (ms * sr)); };
        const float rmsC = coeff(mode == hardVca ? 3.5f
                                 : mode == dual  ? 52.f
                                 : mode == opto  ? 5.f
                                 : mode == clean ? 9.f
                                                 : 20.f);
        const float peakC = coeff(mode == adaptive              ? .08f
                                  : mode == dual                ? 1.25f
                                  : mode == fet || mode == tube ? 1.5f
                                                                : 4.f);
        const float memoryC = coeff(260.f);
        const float hpC = coeff(1000.f / (MathConstants<float>::twoPi * 65.f));
        const float a = coeff(attack), b = coeff(release), bLong = coeff(5.f * release);
        const float optoFast = coeff(release * .41f), optoTail = coeff(release * 7.f);
        const float optoLong = coeff(release * 31.f);
        const float dbReturn = 1000.f * 12.f / (sr * release);
        const float makeupGain = Decibels::decibelsToGain(makeup);
        const float warm = mode == harmonic ? .92f
                           : mode == bridge ? .44f
                           : mode == fet    ? .18f
                           : mode == tube   ? .31f
                           : mode == opto   ? .09f
                                            : 0.f;
        const float bassC = coeff(1000.f / (MathConstants<float>::twoPi * 165.f));
        const float trebleC = coeff(1000.f / (MathConstants<float>::twoPi * 3600.f));
        for (int i = 0; i < n; ++i)
        {
            float left = l[i], right = r[i];
            if (mode == bus)
            {
                // Only the *detector* sees the low cut. The programme stays full-range.
                low[0] += hpC * (left - low[0]);
                low[1] += hpC * (right - low[1]);
                left -= low[0];
                right -= low[1];
            }
            if (mode == weighted)
            {
                // Moderate detector tilt: less sensitivity to the fundamental,
                // extra sensitivity to the top of a snare or picked string.
                auto tilt = [&](float sample, int c) {
                    low[c] += bassC * (sample - low[c]);
                    shade[c] += trebleC * (sample - shade[c]);
                    return sample - .49f * low[c] + .59f * (sample - shade[c]);
                };
                left = tilt(left, 0);
                right = tilt(right, 1);
            }
            float high = jmax(std::abs(left), std::abs(right));
            power += rmsC * (high * high - power);
            peak = jmax(high, peak + peakC * (high - peak));
            const float rms = std::sqrt(jmax(0.f, power));
            float detector = peak;
            if (mode == hardVca || mode == opto)
                detector = rms;
            if (mode == weighted)
                detector = .67f * rms + .33f * peak;
            if (mode == bridge)
                detector = .37f * rms + .63f * peak;
            if (mode == harmonic)
                detector = .19f * rms + .81f * peak;
            if (mode == clean)
                detector = .72f * rms + .28f * peak;
            float target = curve(mode, Decibels::gainToDecibels(detector) - threshold, ratio);
            memory += memoryC * (target - memory);
            float sustain = jlimit(0.f, 1.f, memory * .125f);
            if (mode == opto)
            {
                // A light-dependent cell has a quick initial recovery and
                // a second, level-history-dependent tail.
                const float tail = optoTail + (optoLong - optoTail) * sustain;
                slow += (target - slow) * (target > slow ? a : tail);

                fast += (target - fast) * (target > fast ? a : optoFast);
                reduction = .52f * fast + .48f * slow;
            }
            else if (mode == hardVca)
            {
                // RMS detector, accelerated attack on overs and linear dB/s recovery.
                if (target > reduction)
                    reduction += jmin(1.f, a * (1.f + .22f * (target - reduction))) * (target - reduction);
                else
                    reduction = jmax(target, reduction - dbReturn);
            }
            else if (mode == dual)
            {
                // Independent short peak and slow programme envelopes.
                const float floor = curve(mode, Decibels::gainToDecibels(rms) - threshold, ratio);
                slow += (floor - slow) * (floor > slow ? a : bLong);
                reduction += (target - reduction) * (target > reduction ? a : b);
                reduction = jmax(slow, reduction);
            }
            else
            {
                float rate = b;
                if (mode == bus || mode == fet)
                    rate += (bLong - b) * sustain;
                if (mode == harmonic)
                    rate += (bLong - b) * .29f * sustain;
                if (mode == adaptive)
                {
                    float density = jmin(1.f, rms / (peak + 1.e-8f));
                    rate += (bLong - b) * jmin(1.f, .68f * density + .32f * sustain);
                }
                reduction += (target - reduction) * (target > reduction ? a : rate);
            }
            // Round the loudest analogue peaks with a symmetric, unity-slope curve.
            const float gain = Decibels::decibelsToGain(-reduction) * makeupGain;
            const float drive = warm * (1.f + .08f * jmin(12.f, reduction));
            auto out = [=](float sample) {
                const float x = sample * gain;
                return warm > 0 ? x / std::sqrt(1.f + square(drive * x)) : x;
            };
            l[i] = out(l[i]);
            r[i] = out(r[i]);
        }
    }

  private:
    float fast = 0;
    static float square(float x)
    {
        return x * x;
    }
};
