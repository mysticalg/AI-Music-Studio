#pragma once

#include <thread>
#include <utility>

namespace aims::rebuild::performance
{
#if defined(__cpp_lib_jthread)
using AnalysisThread = std::jthread;
#else
// Some Apple standard libraries provide C++20 without jthread. Analysis
// uses its own cancellation flags. The only jthread behaviour it needs
// is joining before the captured audio and task objects are destroyed.
class AnalysisThread
{
public:
    AnalysisThread() = default;
    AnalysisThread(AnalysisThread&&) noexcept = default;
    AnalysisThread& operator=(AnalysisThread&& other) noexcept
    {
        if(this!=&other)
        {
            join();
            worker=std::move(other.worker);
        }
        return *this;
    }
    template<class Fn,class... Args>
    explicit AnalysisThread(Fn&& fn,Args&&... args)
        : worker(std::forward<Fn>(fn),std::forward<Args>(args)...) {}
    ~AnalysisThread() { join(); }
    void join() { if(worker.joinable())worker.join(); }
private:
    std::thread worker;
};
#endif
}
