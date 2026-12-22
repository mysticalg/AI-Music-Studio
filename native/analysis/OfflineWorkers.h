#pragma once
#include <algorithm>
#include <array>
#include <atomic>
#include <exception>
#include <functional>
#include <system_error>
#include <thread>
#include <utility>

namespace mutagen
{
// Single submitting thread, which also consumes work. Workers sleep between
// batches. The completion barrier keeps captures and buffers alive, including
// on failure. Never submit from an audio device callback.
template<unsigned MaxThreads, int Grain = 1>
class OfflineWorkers
{
    static_assert(MaxThreads > 1 && Grain > 0);
    static constexpr unsigned extra = MaxThreads - 1;
    std::array<std::thread, extra> workers;
    std::array<std::exception_ptr, MaxThreads> failures{};
    unsigned active = 0;
    std::atomic<unsigned> epoch{0}, remaining{0};
    std::atomic<int> next{0};
    int count = 0;
    std::function<void(int)> job;

    void consume(unsigned lane) noexcept
    {
        try
        {
            for (;;)
            {
                const int start = next.fetch_add(Grain, std::memory_order_relaxed);
                if (start >= count) return;
                const int limit = std::min(count, start + Grain);
                for (int i = start; i < limit; ++i) job(i);
            }
        }
        catch (...)
        {
            failures[lane] = std::current_exception();
            next.store(count);
        }
    }

public:
    explicit OfflineWorkers(unsigned threads)
    {
        const unsigned n = std::min(threads, MaxThreads);
        for (unsigned k = 0; k + 1 < n; ++k)
        {
            try
            {
                workers[k] = std::thread([this,k] {
                    unsigned previous = 0;
                    for (;;)
                    {
                        epoch.wait(previous);
                        previous = epoch.load();
                        if (!job) return;
                        consume(k);
                        if (remaining.fetch_sub(1) == 1) remaining.notify_one();
                    }
                });
                ++active;
            }
            catch (const std::system_error&) { break; }
            catch (...) { stop(); throw; }
        }
    }
    ~OfflineWorkers() { stop(); }

    template<class Function>
    void each(int n, Function fn)
    {
        if (!active || n <= Grain)
        {
            for (int i = 0; i < n; ++i) fn(i);
            return;
        }
        job = std::move(fn);
        count = n;
        next = 0;
        remaining = active;
        ++epoch;
        epoch.notify_all();
        consume(extra);
        while (const auto pending = remaining.load()) remaining.wait(pending);
        job = {};
        for (auto& error : failures)
            if (error)
            {
                auto caught = error;
                failures.fill(nullptr);
                std::rethrow_exception(caught);
            }
    }

private:
    void stop()
    {
        job = {};
        ++epoch;
        epoch.notify_all();
        for (unsigned k = 0; k < active; ++k) workers[k].join();
    }
};
} // namespace mutagen
