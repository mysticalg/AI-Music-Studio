#pragma once
#include <juce_core/juce_core.h>
#include <algorithm>
#include <atomic>
#include <tuple>
#include <vector>

namespace mutagen
{
// Temporary note-on overrides for the in-process piano roll. A gesture never
// modifies the playing timeline or retriggers voices that are already held.
class VelocityPreview final
{
public:
    struct Entry
    {
        int track, start, end, pitch, velocity;
        auto key() const noexcept { return std::make_tuple(track, start, end, pitch); }
    };
    using Changes = std::vector<Entry>;

    // Single message-thread producer. A newer frame replaces a queued one.
    void publish(Changes changes)
    {
        std::sort(changes.begin(), changes.end(),
                  [](const Entry& a, const Entry& b) { return a.key() < b.key(); });
        const juce::SpinLock::ScopedLockType lock(exchange);
        pending.swap(changes);
        updated.store(true, std::memory_order_release);
    }

    // One audio consumer. No allocation, deallocation or waiting in the callback.
    void beginBlock() noexcept
    {
        if (!updated.load(std::memory_order_acquire)) return;
        const juce::SpinLock::ScopedTryLockType lock(exchange);
        if (!lock.isLocked()) return;
        active.swap(pending);
        updated.store(false, std::memory_order_release);
    }

    int velocity(int track, int start, int end, int pitch, int original) const noexcept
    {
        if (active.empty()) return original;
        const auto key = std::make_tuple(track, start, end, pitch);
        const auto found = std::lower_bound(active.begin(), active.end(), key,
            [] (const Entry& e, const auto& k) { return e.key() < k; });
        return found != active.end() && found->key() == key ? found->velocity : original;
    }

private:
    std::atomic<bool> updated { false };
    juce::SpinLock exchange;
    Changes pending, active;
};
}
