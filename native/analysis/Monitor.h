#pragma once
#include <juce_audio_basics/juce_audio_basics.h>
#include <array>
#include <atomic>
#include <vector>

namespace mutagen::analysis
{
struct Stereo
{
    float l = 0, r = 0;
    float peak() const noexcept { return juce::jmax(std::abs(l),std::abs(r)); }
};

// Single audio producer and one message-thread reader. The producer never
// waits for the display. Even an occluded editor cannot stall the sequencer.
template<class Frame, int Capacity>
class AudioQueue
{
    juce::AbstractFifo fifo {Capacity + 1};
    std::array<Frame,Capacity + 1> data {};
public:
    std::atomic<int> sampleRate {48000};

    template<class Read>
    int drain(Read&& read)
    {
        const int n = fifo.getNumReady();
        const auto range = fifo.read(n);
        range.forEach([&](int p) { read(data[(size_t)p]); });
        return n;
    }
    void discard() { fifo.finishedRead(fifo.getNumReady()); }

    // The readable extent cannot include a partially mixed chunk.
    struct Write
    {
        int first = 0, n1 = 0, second = 0, n2 = 0;
        int size() const noexcept { return n1+n2; }
    };
    Write start(int n) noexcept
    {
        Write w;
        fifo.prepareToWrite(juce::jmin(n,Capacity),w.first,w.n1,w.second,w.n2);
        return w;
    }
    template<class Put>
    void write(const Write& w, Put&& put) noexcept
    {
        for (int i=0; i<w.n1; ++i) put(data[(size_t)(w.first+i)],i);
        for (int i=0; i<w.n2; ++i) put(data[(size_t)(w.second+i)],w.n1+i);
    }
    void finish(const Write& w) noexcept { fifo.finishedWrite(w.size()); }
};

struct InsertFrame { Stereo input, output; };
struct InsertFeed : AudioQueue<InsertFrame,8192>
{
    std::atomic<bool> watching {false};
    std::atomic<bool> songSync {false};
    std::atomic<float> seconds[2] {};
    std::atomic<float> tempo {120.f}, phase {0.f}, reduction {0.f};
    void send(const float* dl,const float* dr,const float* l,const float* r,int n) noexcept
    {
        const auto span=start(n);
        write(span,[&](InsertFrame& frame,int i) {
            frame = {{dl[i],dr[i]},{l[i],r[i]}};
        });
        finish(span);
    }
};

struct MixFrame
{
    Stereo track, folder, master;
    unsigned generation = 0;
};

// One monitor per host. The GUI owns the back selection and the audio thread
// owns the front. Exchanging the middle index transfers ownership, so changing
// a folder (of any size) needs no lock, allocation or destruction on audio.
class MixFeed final : public AudioQueue<MixFrame,16384>
{
    struct Selection
    {
        int track = -1;
        std::vector<unsigned char> members;
        unsigned generation = 0;
    };
    static constexpr int dirty = 4;
    std::array<Selection,3> choices;
    int back = 2, front = 0;
    std::atomic<int> middle {1};
    unsigned serial = 0;
    Write span;

public:
    // Message thread only. A fresh generation prevents stale audio being
    // presented as a new source when playback is paused or the FIFO is full.
    unsigned select(int track, std::vector<unsigned char> members, bool on = true)
    {
        if (++serial == 0) ++serial;
        const unsigned generation = on ? serial : 0;
        choices[(size_t)back] = {track,std::move(members),generation};
        back = middle.exchange(back | dirty,std::memory_order_acq_rel) & ~dirty;
        discard();
        return generation;
    }
    void close() { select(-1,{},false); }
    unsigned revision() const noexcept { return serial; }

    // Audio thread only. Gather the audible track stems before shared returns
    // and the master after the final dynamics and output stage.
    bool begin(int n,int rate) noexcept
    {
        if ((middle.load(std::memory_order_acquire) & dirty) != 0)
            front = middle.exchange(front,std::memory_order_acq_rel) & ~dirty;
        const auto gen=choices[(size_t)front].generation;
        if (!gen) return false;
        sampleRate.store(rate,std::memory_order_relaxed);
        span = start(n);
        write(span,[gen](MixFrame& f,int) { f={{},{},{},gen}; });
        return span.size() != 0;
    }
    void addTrack(int index,const juce::AudioBuffer<float>& audio) noexcept
    {
        const auto& selected = choices[(size_t)front];
        const bool solo = selected.track == index;
        const bool group = (size_t)index < selected.members.size() && selected.members[(size_t)index] != 0;
        if (!(solo || group)) return;
        const auto* l = audio.getReadPointer(0);
        const auto* r = audio.getReadPointer(1);
        write(span,[&](MixFrame& f,int i) {
            if (solo) f.track={l[i],r[i]};
            if (group) { f.folder.l+=l[i]; f.folder.r+=r[i]; }
        });
    }
    void end(const juce::AudioBuffer<float>& output,int offset) noexcept
    {
        if (output.getNumChannels() >= 2)
        {
            const auto* l=output.getReadPointer(0,offset);
            const auto* r=output.getReadPointer(1,offset);
            write(span,[&](MixFrame& f,int i) { f.master={l[i],r[i]}; });
        }
        finish(span);
    }
};
} // namespace mutagen::analysis
