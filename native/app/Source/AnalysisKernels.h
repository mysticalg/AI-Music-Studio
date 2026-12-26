#pragma once
#include "../../analysis/OfflineWorkers.h"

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
public:
    static constexpr int maxGroups=8;
    explicit AnalysisWorkers(int frames)
        : workers(frames<48 ? 1u : std::thread::hardware_concurrency()/3) {}

    // Keep short frame runs together. Each independent spectral range
    // can reuse its own mutable FFT scratch space across successive blocks.
    template<class Function>
    void ranges(int n,Function fn)
    {
        const int groups=std::clamp(n/48,1,maxGroups);
        workers.each(groups,[&](int i){fn(i,n*i/groups,n*(i+1)/groups);});
    }

    template<class Function>
    void each(int n,Function fn)
    {
        if(n<48)
            for(int i=0;i<n;++i)fn(i);
        else
            workers.each((n+11)/12,[&](int group){
                for(int i=group*12;i<std::min(n,group*12+12);++i)fn(i);
            });
    }
private:
    mutagen::OfflineWorkers<maxGroups> workers;
};
} // namespace aims::rebuild::performance
