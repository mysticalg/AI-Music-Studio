#pragma once
#include <juce_dsp/juce_dsp.h>

// One producer (audio) and one consumer (the editor's timer). A closed UI
// costs one relaxed flag read. A stalled UI loses pictures, never audio.
struct StudioSpectrumFeed
{
    static constexpr int size = 8193;
    juce::AbstractFifo queue { size };
    std::array<float,size> before {}, after {};
    std::atomic<bool> watching {false};
    std::atomic<int> sampleRate {48000};

    void push(const float* inL, const float* inR, const float* outL, const float* outR, int frames) noexcept
    {
        if (!watching.load(std::memory_order_relaxed)) return;
        int i = 0;
        queue.write(juce::jmin(size-1,frames)).forEach([&](int dest)
        {
            before[dest] = .5f*(inL[i]+inR[i]);
            after[dest] = .5f*(outL[i]+outR[i]);
            ++i;
        });
    }
};

class StudioSpectrumView final : public juce::Component, private juce::Timer
{
    static constexpr int order = 11, n = 1 << order;
    using Trace = std::array<float,n/2>;
    StudioSpectrumFeed& feed;
    juce::dsp::FFT fft {order};
    juce::dsp::WindowingFunction<float> window {n,juce::dsp::WindowingFunction<float>::hann,true};
    std::array<float,n*2> a {}, b {};
    Trace pre {}, post {};
    int idleTicks = 0;

    void transform(std::array<float,n*2>& data, Trace& levels)
    {
        std::fill(data.begin()+n,data.end(),0.f);
        window.multiplyWithWindowingTable(data.data(),n);
        fft.performFrequencyOnlyForwardTransform(data.data(),true);
        for (int i=0; i<n/2; ++i)
            levels[i] = juce::jmax(levels[i]-2.5f,juce::Decibels::gainToDecibels(data[i]*2.f/n,-96.f));
    }
    void timerCallback() override
    {
        if (!isShowing()) return;
        const int ready = feed.queue.getNumReady();
        if (ready >= n)
        {
            idleTicks = 0;
            if (ready > n) feed.queue.finishedRead(ready-n);
            int i = 0;
            {
                const auto read = feed.queue.read(n);
                read.forEach([&](int p)
                {
                    a[i] = feed.before[p];
                    b[i++] = feed.after[p];
                });
            }
            if (i == n) { transform(a,pre); transform(b,post); }
            repaint();
        }
        else if (++idleTicks > 3 && idleTicks < 45)
        {
            for (int i=0; i<n/2; ++i)
            {
                pre[i] = juce::jmax(-96.f,pre[i]-4.f);
                post[i] = juce::jmax(-96.f,post[i]-4.f);
            }
            repaint();
        }
    }
public:
    explicit StudioSpectrumView(StudioSpectrumFeed& queue) : feed(queue)
    {
        pre.fill(-96); post.fill(-96);
        feed.queue.finishedRead(feed.queue.getNumReady());
        feed.watching.store(true,std::memory_order_relaxed);
        startTimerHz(20);
    }
    ~StudioSpectrumView() override
    {
        stopTimer();
        feed.watching.store(false,std::memory_order_relaxed);
    }
    void paint(juce::Graphics& g) override
    {
        g.fillAll(juce::Colour(0xff10151b));
        auto bounds = getLocalBounds().reduced(12,6).toFloat();
        const auto legend = bounds.removeFromTop(18);
        bounds.removeFromBottom(16);
        bounds.reduce(12,0);
        g.setFont(juce::FontOptions(12.f));
        const auto faded = juce::Colour(0xff92a4bc), mint = juce::Colour(0xff69ddcd);
        g.setColour(faded);
        g.drawText("Pre EQ",legend,juce::Justification::left);
        g.setColour(mint);
        g.drawText("Post EQ",legend.withTrimmedLeft(56),juce::Justification::left);
        const auto x = [&](float hz) { return bounds.getX()+bounds.getWidth()*std::log(hz/20.f)/std::log(1000.f); };
        for (const auto hz : {20,50,100,200,500,1000,2000,5000,10000,20000})
        {
            const auto col = juce::roundToInt(x(float(hz)));
            g.setColour(faded.withAlpha(.18f));
            g.drawVerticalLine(col,bounds.getY(),bounds.getBottom());
            g.setColour(faded);
            const auto label = hz >= 1000 ? juce::String(hz/1000)+"k" : juce::String(hz);
            g.drawText(label,col-21,int(bounds.getBottom()),42,16,juce::Justification::centred);
        }
        const int sr = feed.sampleRate.load(std::memory_order_relaxed);
        const auto draw = [&](const Trace& levels, juce::Colour ink, float weight)
        {
            juce::Path path;
            bool first = true;
            for (int i=1; i<n/2; ++i)
            {
                const auto hz = float(i*sr)/n;
                if (hz < 20.f || hz > 20000.f) continue;
                const auto y = bounds.getY()+bounds.getHeight()*juce::jlimit(0.f,1.f,-levels[i]/84.f);
                if (first) path.startNewSubPath(x(hz),y);
                else path.lineTo(x(hz),y);
                first = false;
            }
            g.setColour(ink);
            g.strokePath(path,juce::PathStrokeType(weight,juce::PathStrokeType::curved));
        };
        draw(pre,faded,.95f);
        draw(post,mint,1.6f);
    }
};
