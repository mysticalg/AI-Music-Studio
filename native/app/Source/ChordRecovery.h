#pragma once

#include "InstrumentMatch.h"
#include <algorithm>
#include <cmath>
#include <numeric>

namespace aims::rebuild::performance::phrasing
{
// Observe a phrase as a progression of spectra, rather than naming
// each loud partial a new key. The piano roll remains the source of truth
// for entrances without a convincing, shared attack.
constexpr int bandsPerFrame=108;
using Bands=std::array<float,bandsPerFrame>;
using Gesture=std::array<float,bandsPerFrame*responseSteps>;
constexpr size_t voices=8;

inline float dot(const float* left,const float* right,int length)
{
    std::array<float,4> values{};
    for(int i=0;i<length;i+=4)
        for(int j=0;j<4;++j)values[size_t(j)]+=left[i+j]*right[i+j];
    return values[0]+values[1]+values[2]+values[3];
}
inline std::vector<float> amplitude(const Analysis& a)
{
    std::vector<float> power(a.timbre.size());
    for(size_t i=0;i<power.size();++i)
    {
        float e=0;
        for(auto& bin:a.timbre[i])e+=bin[0]*bin[0];
        power[i]=std::sqrt(e);
    }
    return power;
}
struct Edge
{
    int frame;
    float score;
};

inline std::vector<Edge> attacks(const Analysis& a,const std::vector<float>& env,bool sustained)
{
    int size=int(env.size());
    if(size<10)return {};
    std::vector<float> hits(size_t(size)+2);
    for(auto& row:a.series)
        for(auto& x:row)hits[size_t(x.frame)]+=x.onset*x.onset;
    auto sorted=env;
    auto pos=sorted.begin()+int(.93*size);
    std::nth_element(sorted.begin(),pos,sorted.end());
    const float reference=std::max(*pos,.02f * *std::max_element(sorted.begin(),sorted.end()));
    auto smooth=[&](int frame)
    {
        Bands y{};
        for(int i=std::max(0,frame-4);i<=std::min(size-1,frame+4);++i)
        {
            const float d=float(i-frame);
            const float weight=std::exp(-d*d*.125f);
            for(size_t j=0;j<y.size();++j)y[j]+=weight*a.timbre[size_t(i)][j][0];
        }
        float n=std::sqrt(dot(y.data(),y.data(),bandsPerFrame));
        for(auto& v:y)v/=n+1.e-9f;
        return y;
    };
    std::vector<float> score(size_t(size)+5);
    for(int i=0;i<size-4;++i)
    {
        const auto before=smooth(i-4),after=smooth(i+5);
        auto level=[&](int point){return point<0?0.f:env[size_t(std::min(size-1,point))];};
        const float fall=std::max(0.f,1.f-level(i-4)/(level(i+6)+1.e-9f));
        const float change=std::max(0.f,1.f-dot(before.data(),after.data(),bandsPerFrame));
        const float strike=std::min(hits[size_t(i)],2.f);
        score[size_t(i)]=(.52f*strike+change+.68f*fall)*std::min(1.f,3.f*level(i+5)/(reference+1.e-9f));
    }
    const int gap=sustained?10:5;
    const float gate=std::max(sustained?.72f:.47f,
        *std::max_element(score.begin(),score.end())*(sustained?.365f:.206f));
    std::vector<Edge> result;
    for(int i=0;i<size;++i)
    {
        auto s=score[size_t(i)];
        if(s<gate || (i>0 && s<=score[size_t(i-1)]) || s<score[size_t(i+1)])continue;
        if(!result.empty() && i<result.back().frame+gap)
        {
            if(result.back().score>=s)continue;
            result.pop_back();
        }
        result.push_back({i,s});
    }
    return result;
}

struct Shape
{
    int key;
    Gesture samples;
    std::array<float,responseSteps> factor{};
};
struct Sound
{
    int key;
    float level;
};
struct Fit
{
    float cost=1.f,level=0;
    int position=0;
    std::vector<Sound> notes;
};

class Decoder
{
    std::array<int,responseSteps> timing{};
    std::vector<Shape> basis;
    Bands weights{};
public:
    explicit Decoder(int program)
    {
        auto library=articulation(program);
        timing=library.offsets;
        for(size_t k=0;k<weights.size();++k)
            weights[k]=std::sqrt(std::clamp(std::exp2((float(k)-33)/25.f),.47f,1.f));
        basis.reserve(library.keys.size());
        for(auto& sound:library.keys)
        {
            auto& d=basis.emplace_back();
            d.key=sound.key;
            float norm=0;
            for(size_t t=0;t<timing.size();++t)
            {
                auto* here=d.samples.data()+t*bandsPerFrame;
                for(size_t k=0;k<weights.size();++k)here[k]=weights[k]*sound.magnitudes[t][k];
                norm+=dot(here,here,bandsPerFrame);
                d.factor[t]=1.f/std::sqrt(norm+1.e-7f);
            }
        }
    }
    Fit fit(const Analysis& source,int start,int stop,float cutoff,int limit) const
    {
        Fit result;
        if(basis.empty() || stop<=start+5 || start<0)return result;
        Gesture input{};
        size_t steps=0;
        for(;steps<timing.size();++steps)
        {
            const int frame=start+timing[steps];
            if(frame>=stop || frame>=int(source.timbre.size()))break;
            auto& bins=source.timbre[size_t(frame)];
            for(size_t k=0;k<bins.size();++k)
                input[steps*bandsPerFrame+k]=weights[k]*bins[k][0];
        }
        if(steps<3)return result;
        const int length=int(steps)*bandsPerFrame;
        const auto norm=std::sqrt(dot(input.data(),input.data(),length));
        if(norm<1.e-6f)return result;
        for(int j=0;j<length;++j)input[size_t(j)]/=norm;
        Gesture residual=input;
        std::array<const Shape*,voices> chosen{};
        std::array<float,voices> coefficients{},cross{};
        std::array<std::array<float,voices>,voices> covariance{};
        std::array<bool,128> used{};
        for(size_t k=0;k<voices && int(k)<limit;++k)
        {
            // Choose the key explaining the largest part of the residual.
            const Shape* best=nullptr;
            float gain=.068f;
            for(auto& item:basis)
            {
                if(used[size_t(item.key)])continue;
                auto similarity=dot(item.samples.data(),residual.data(),length)*item.factor[steps-1];
                if(similarity>gain){gain=similarity;best=&item;}
            }
            if(!best)break;
            used[size_t(best->key)]=true;
            chosen[k]=best;
            const float scale=best->factor[steps-1];
            cross[k]=dot(best->samples.data(),input.data(),length)*scale;
            for(size_t j=0;j<=k;++j)
                covariance[k][j]=covariance[j][k]=dot(best->samples.data(),chosen[j]->samples.data(),length)*
                    scale*chosen[j]->factor[steps-1];
            // Nonnegative least squares on the small active set, revisiting
            // quiet chord tones after a loud neighbour has been explained.
            for(int pass=0;pass<15;++pass)
            {
                float delta=0;
                for(size_t j=0;j<=k;++j)
                {
                    float g=cross[j];
                    for(size_t p=0;p<=k;++p)if(p!=j)g-=covariance[j][p]*coefficients[p];
                    const auto update=std::max(0.f,g);
                    delta=std::max(delta,std::abs(update-coefficients[j]));
                    coefficients[j]=update;
                }
                if(delta<.0001f)break;
            }
            std::copy_n(input.data(),length,residual.data());
            for(size_t j=0;j<=k;++j)
            {
                const float amount=coefficients[j]*chosen[j]->factor[steps-1];
                for(int p=0;p<length;++p)residual[size_t(p)]-=amount*chosen[j]->samples[size_t(p)];
            }
        }
        const auto max=*std::max_element(coefficients.begin(),coefficients.end());
        if(max<.12f)return result;
        result.position=start;
        result.cost=dot(residual.data(),residual.data(),length);
        result.level=norm/std::sqrt(float(steps));
        for(size_t j=0;j<voices && chosen[j];++j)
        {
            if(coefficients[j]<std::max(.10f,max*cutoff))
                result.cost+=.41f*coefficients[j]*coefficients[j];
            else result.notes.push_back({chosen[j]->key,coefficients[j]});
        }
        return result;
    }
};
} // namespace aims::rebuild::performance::phrasing
