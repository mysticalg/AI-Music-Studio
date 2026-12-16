#pragma once

#include <pluginterfaces/vst/ivstcomponent.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <cstdint>

// In-process extension for Mutagen's own inserts. VST3 supplies a beat at the
// start of a block and a single tempo, which cannot locate an echo across a
// swing corner, tempo ramp or loop. The host owns the map and calls its own
// conversion functions. No containers or JUCE objects cross the module ABI.
namespace mutagen::grid
{
struct Clock
{
    using Convert = double (*)(const Clock&, double) noexcept;
    const void* map = nullptr;
    Convert toFrame = nullptr, toBeat = nullptr;
    double frame = 0, rate = 48000, baseBpm = 120, ppq = 480;
    double loopStart = 0, loopEnd = 0, loopFrames = 0;
    int swingStep = 0;
    bool playing = false, curved = false;

    template <typename Map>
    void start (const Map& m, double frameIn, double hz, double bpm, int ticksPerBeat,
                bool running, double startBeat = 0, double endBeat = 0, double loopLength = 0) noexcept
    {
        map = &m;
        frame = frameIn;
        rate = hz;
        ppq = ticksPerBeat;
        baseBpm = bpm;
        playing = running;
        curved = m.active();
        swingStep = (m.amount > 0 || !m.swing.empty()) ? m.step : 0;
        loopStart = startBeat;
        loopEnd = endBeat;
        loopFrames = loopLength;
        toBeat = [] (const Clock& c, double sample) noexcept
        {
            return static_cast<const Map*>(c.map)->ticks(sample/c.rate, c.baseBpm)/c.ppq;
        };
        toFrame = [] (const Clock& c, double beat) noexcept
        {
            return static_cast<const Map*>(c.map)->seconds(beat*c.ppq,c.baseBpm)*c.rate;
        };
    }

    double beatAt (double sampleOffset) const noexcept { return toBeat(*this,frame+sampleOffset); }
    double sampleAt (double beat) const noexcept
    {
        if (loopFrames > 0 && loopEnd > loopStart && (beat < loopStart || beat >= loopEnd))
        {
            const double span = loopEnd-loopStart, wraps = std::floor((beat-loopStart)/span);
            return toFrame(*this,beat-wraps*span)+wraps*loopFrames;
        }
        return toFrame(*this,beat);
    }
    double duration (double beat, double length) const noexcept
    {
        const double origin = std::floor((beat + 1.e-10) / length) * length;
        return std::max(1.,sampleAt(origin+length)-sampleAt(origin))/rate;
    }
};

// This ID is deliberately independent of the editable/state parameter set.
inline constexpr Steinberg::TUID id = INLINE_UID(0x9D66A441,0x76744971,0xB6768723,0xB4E1148F);
struct Connection : Steinberg::FUnknown
{
    virtual void PLUGIN_API bind (const Clock*) = 0;
};

// Queried and released during graph setup only, prior to processing. The
// clock lives alongside the host play head and outlives the hosted plug-ins.
class Endpoint final : public Connection
{
public:
    explicit Endpoint (const Clock*& address) noexcept : slot(address) {}
    Steinberg::tresult PLUGIN_API queryInterface(const Steinberg::TUID key,void** out) override
    {
        *out = nullptr;
        if (std::memcmp(key,id,sizeof(id)) && std::memcmp(key,Steinberg::FUnknown_iid,sizeof(id)))
            return Steinberg::kNoInterface;
        addRef();
        *out = static_cast<Connection*>(this);
        return Steinberg::kResultOk;
    }
    Steinberg::uint32 PLUGIN_API addRef() override { return ++refs; }
    Steinberg::uint32 PLUGIN_API release() override
    {
        const auto remaining = --refs;
        if (!remaining) delete this;
        return remaining;
    }
    void PLUGIN_API bind(const Clock* c) override { slot = c; }
private:
    const Clock*& slot;
    std::atomic<Steinberg::uint32> refs {1};
};

inline void attach(juce::AudioPluginInstance& fx, const Clock& clock)
{
    if (auto* vst = fx.getVST3Client())
        if (auto* component = vst->getIComponentPtr())
        {
            void* out = nullptr;
            if (component->queryInterface(id,&out) == Steinberg::kResultOk && out)
            {
                auto* link = static_cast<Connection*>(out);
                link->bind(&clock);
                link->release();
            }
        }
}
}
