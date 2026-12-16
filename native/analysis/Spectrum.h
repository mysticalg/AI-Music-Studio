#pragma once
#include "Monitor.h"
#include <juce_dsp/juce_dsp.h>
#include <algorithm>

namespace mutagen::analysis
{
enum class Channel { stereo, left, right, mid, side };

// Samples, FFT and all display statistics live on the message thread. A
// normalised Hann window gives 0 dBFS for a full-scale, bin-centred sinusoid.
// Combine channel power, not voltages, so antiphase stereo remains visible.
template<int Order>
class Spectrum
{
public:
    static constexpr int samples = 1 << Order, bins = samples/2+1;
    static constexpr float floorDb = -120.f;
    using Trace = std::array<float,bins>;
    Trace db, held;
    float peak = 0.f, rms = 0.f;

    Spectrum() { reset(); }
    void reset()
    {
        history.fill({});
        db.fill(floorDb);
        held.fill(floorDb);
        peak = rms = 0.f;
        pos = 0;
    }
    void add(Stereo f) noexcept
    {
        history[(size_t)pos] = f;
        pos = (pos+1) & (samples-1);
    }
    Stereo fromEnd(int delay) const noexcept
    {
        return history[(size_t)((pos-1-delay)&(samples-1))];
    }
    void update(Channel channel, float decay)
    {
        const bool stereo = channel == Channel::stereo;
        float maxSample = 0.f;
        double power = 0.;
        for (int side=0; side<(stereo?2:1); ++side)
        {
            for (int i=0; i<samples; ++i)
            {
                const auto frame = history[(size_t)((pos+i)&(samples-1))];
                float v = side ? frame.r : frame.l;
                if (channel==Channel::right) v=frame.r;
                if (channel==Channel::mid)   v=.5f*(frame.l+frame.r);
                if (channel==Channel::side)  v=.5f*(frame.l-frame.r);
                data[(size_t)i]=v;
                maxSample=juce::jmax(maxSample,std::abs(v));
                power+=(double)v*v;
            }
            std::fill(data.begin()+samples,data.end(),0.f);
            window.multiplyWithWindowingTable(data.data(),samples);
            fft.performFrequencyOnlyForwardTransform(data.data(),true);
            for (size_t i=0; i<bins; ++i)
            {
                const float magnitude=data[i]*((i>0 && i<bins-1)?2.f:1.f)/samples;
                if (stereo && side==0) { left[i]=magnitude; continue; }
                const auto amp=stereo?std::sqrt(.5f*(magnitude*magnitude+left[i]*left[i])):magnitude;
                const float instant=juce::Decibels::gainToDecibels(amp,floorDb);
                db[i]=juce::jmax(db[i]-decay,instant);
                held[i]=juce::jmax(held[i],instant);
            }
        }
        peak = maxSample;
        rms = (float)std::sqrt(power/(samples*(stereo?2:1)));
    }
    void fade(float amount)
    {
        for (auto& v:db) v=juce::jmax(floorDb,v-amount);
        peak=rms=0.f;
    }
    // Interpolate sub-bin intervals at the low end. Keep narrow high peaks
    // that fall between screen columns by taking the max across wider spans.
    static float read(const Trace& values, float hz, float nextHz, float rate) noexcept
    {
        const float x = juce::jlimit(0.f,float(bins-1),hz*samples/rate);
        const int base=juce::jmin(bins-2,(int)x);
        float value=juce::jmap(x-base,values[(size_t)base],values[(size_t)base+1]);
        const int end=juce::jmin(bins-1,(int)(nextHz*samples/rate));
        for (int i=base+1; i<=end; ++i) value=juce::jmax(value,values[(size_t)i]);
        return value;
    }
    float read(float hz,float nextHz,float rate) const { return read(db,hz,nextHz,rate); }
    float dominant(float rate) const
    {
        const auto first=db.begin()+juce::jlimit(1,bins-2,int(std::ceil(20.f*samples/rate)));
        const int i=int(std::max_element(first,db.end()-1)-db.begin());
        if (db[(size_t)i]<=floorDb) return 0;
        const float a=db[(size_t)i-1], b=db[(size_t)i], c=db[(size_t)i+1];
        const float d=a-2.f*b+c;
        return (i+(d<-.0001f?juce::jlimit(-.5f,.5f,.5f*(a-c)/d):0.f))*rate/samples;
    }

private:
    juce::dsp::FFT fft {Order};
    juce::dsp::WindowingFunction<float> window {samples,juce::dsp::WindowingFunction<float>::hann,true};
    std::array<float,2*samples> data {};
    std::array<Stereo,samples> history {};
    Trace left {};
    int pos=0;
};
} // namespace mutagen::analysis
