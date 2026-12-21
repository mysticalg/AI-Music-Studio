#pragma once
#include "AnalysisThread.h"

// Used only on the offline analysis worker. The ordinary scalar path also
// builds on ARM and on x86 machines without OS support for YMM registers.
#if defined(_MSC_VER) && defined(_M_X64) && !defined(__clang__)
#include <immintrin.h>
#include <intrin.h>
#include <array>
#include <utility>

namespace aims::rebuild::performance::kernels
{
inline bool available()
{
    static const bool supported=[]{
        int flags[4]{};
        __cpuid(flags,1);
        constexpr int enabled=(1<<27)|(1<<28);
        return (flags[2]&enabled)==enabled && (_xgetbv(0)&6)==6;
    }();
    return supported;
}

#pragma warning(push)
#pragma warning(disable:4752)
// Keep accumulators in registers, consuming row-major features in the
// same order as scalar inference. Separate multiply and add deliberately
// preserve the decision boundaries of existing pitch and onset models.
template<size_t Width,size_t... I>
__forceinline void apply(const float* x,size_t n,const std::array<float,Width>* w,size_t k,float* y,
                         bool linear,std::index_sequence<I...>)
{
    __m256 sum[sizeof...(I)]{_mm256_loadu_ps(w[n].data()+k+8*I)...};
    for(size_t j=0;j<n;++j)
    {
        if(x[j]==0.f)continue;
        const auto level=_mm256_set1_ps(x[j]);
        ((sum[I]=_mm256_add_ps(sum[I],_mm256_mul_ps(level,_mm256_loadu_ps(w[j].data()+k+8*I)))),...);
    }
    if(!linear)
        ((sum[I]=_mm256_max_ps(sum[I],_mm256_setzero_ps())),...);
    (_mm256_storeu_ps(y+8*I,sum[I]),...);
}

// Keep vector instructions out of the caller until after feature checks.
template<size_t Width>
__declspec(noinline) void run(const float* x,size_t n,const std::array<float,Width>* w,float* y,bool linear)
{
    constexpr auto group=Width%96==0?96:Width%64==0?64:Width%48==0?48:Width;
    static_assert(group%8==0 && group<=96);
    for(size_t k=0;k<Width;k+=group)
        apply<Width>(x,n,w,k,y+k,linear,std::make_index_sequence<group/8>{});
    _mm256_zeroupper();
}
#pragma warning(pop)
} // namespace aims::rebuild::performance::kernels
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <exception>
#include <functional>
#include <system_error>
#include <thread>

namespace aims::rebuild::performance
{
namespace kernels
{
// Expand the small, quantised matrices once. Accumulate by row so the
// innermost loop can use SIMD on both x86 and ARM.
template <size_t Rows, size_t O>
class Layer
{
public:
    Layer(const short (&matrix)[Rows][O], float unit)
    {
        for (size_t i = 0; i < Rows; ++i)
            for (size_t j = 0; j < O; ++j)
                w[i][j] = matrix[i][j] * unit;
    }
    std::array<float, O> operator()(const std::array<float, Rows - 1>& x, bool linear = false) const
    {
#if defined(_MSC_VER) && defined(_M_X64) && !defined(__clang__)
        if constexpr (O%8==0 && (O<=96 || O%48==0 || O%64==0))
            if(kernels::available())
            {
                std::array<float, O> output;
                kernels::run<O>(x.data(),Rows-1,w.data(),output.data(),linear);
                return output;
            }
#endif
        auto y = w.back();
        for (size_t i = 0; i + 1 < Rows; ++i)
        {
            const auto scale = x[i];
            if (scale != 0.f)
                for (size_t j = 0; j < O; ++j)
                    y[j] += scale * w[i][j];
        }
        if (!linear)
            for (auto& v : y)
                v = std::max(v, 0.f);
        return y;
    }
private:
    std::array<std::array<float, O>, Rows> w;
};
} // namespace kernels

// The layers within a frame depend only on the previous stage. Distribute
// contiguous groups of frames across a small set of offline workers, then
// join at each stage. Progress, reductions and plugin calls remain serial.
class AnalysisWorkers
{
    static constexpr unsigned extra=3;
    std::array<AnalysisThread,extra> workers;
    std::array<std::exception_ptr,extra+1> failures{};
    unsigned active=0;
    std::atomic<unsigned> epoch{0},remaining{0};
    std::atomic<int> next{0};
    int count=0;
    std::function<void(int)> job;

    void process(unsigned lane)
    {
        try
        {
            constexpr int block=12;
            for(;;)
            {
                const auto start=next.fetch_add(block,std::memory_order_relaxed);
                if(start>=count)return;
                const auto limit=std::min(count,start+block);
                for(int i=start;i<limit;++i)job(i);
            }
        }
        catch(...)
        {
            failures[lane]=std::current_exception();
            next.store(count);
        }
    }
public:
    explicit AnalysisWorkers(int frames)
    {
        if(frames<48)return;
        const auto n=std::clamp(std::thread::hardware_concurrency()/3,1u,extra+1);
        for(unsigned k=0;k+1<n;++k)
        {
            try
            {
                workers[k]=AnalysisThread([this,k]{
                    unsigned previous=0;
                    for(;;)
                    {
                        epoch.wait(previous);
                        previous=epoch.load();
                        if(!job)return;
                        process(k);
                        if(remaining.fetch_sub(1)==1)remaining.notify_one();
                    }
                });
                ++active;
            }
            catch(const std::system_error&){break;}
        }
    }
    ~AnalysisWorkers()
    {
        job={};
        ++epoch;
        epoch.notify_all();
        for(unsigned k=0;k<active;++k)workers[k].join();
    }

    template<class Function>
    void each(int n,Function fn)
    {
        if(!active || n<48)
        {
            for(int i=0;i<n;++i)fn(i);
            return;
        }
        job=fn;
        count=n;
        next=0;
        remaining=active;
        ++epoch;
        epoch.notify_all();
        process(extra);
        while(const auto pending=remaining.load())remaining.wait(pending);
        for(auto& error:failures)if(error)std::rethrow_exception(error);
    }
};
} // namespace aims::rebuild::performance
