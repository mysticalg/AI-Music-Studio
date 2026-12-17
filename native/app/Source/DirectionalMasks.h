#pragma once

#include "AnalysisKernels.h"
#include "DirectionWeights.h"
#include "DiffuseWeights.h"
#include <array>
#include <cmath>
#include <complex>
#include <vector>

namespace aims::rebuild::performance
{
// Each point on the stereo stage contributes an independent mid-channel
// signal and its scaled side channel. For three or more players these
// two measurements do not uniquely specify the sources. Estimate the
// contribution of each player using partials in neighbouring bins and
// their evolution over seven FFT frames. Use the measured complex values
// to recover attacks and phase. The two output sums reproduce the input.
class DirectionalMasks
{
    using Complex=std::complex<float>;
    using Cues=std::array<float,16>;
    using State=std::array<float,24>;
    static constexpr size_t memory=6,maximum=7;
    struct Frame
    {
        std::vector<Complex> mid,side;
        std::vector<Cues> input;
        std::vector<State> edge,group;
        bool valid=false;
    };
    std::array<Frame,memory> data;
    size_t index=0;
    int bins,num;
    bool wide;
    std::array<float,maximum> positions{},leftGap{},rightGap{};
    std::vector<State> horizontal;
    AnalysisWorkers workers;

    auto& past(size_t delta) {return data[(index+memory-delta)%memory];}
    static float power(const Complex& z) {return z.real()*z.real()+z.imag()*z.imag();}
    static float length(const Complex& z) {return std::sqrt(power(z));}

    void capture(Frame& frame,const Complex* left,const Complex* right)
    {
        float peak=1.e-7f;
        for(int k=0;k<bins;++k)
        {
            const auto m=frame.mid[k]=.5f*(left[k]+right[k]);
            const auto s=frame.side[k]=.5f*(right[k]-left[k]);
            peak=std::max(peak,std::sqrt(power(m)+power(s)));
        }
        workers.each(bins,[&](int k)
        {
            const auto m=frame.mid[k],s=frame.side[k];
            const float energy=std::sqrt(power(m)+power(s));
            const float inv=1.f/(energy+.000005f*peak);
            const auto ratio=(s*inv)*std::conj(m*inv);
            const float level=std::log1p(1000.f*energy/peak)*.14476f;
            const float coherent=power(m*inv);
            float nearest=10,weight=0;
            std::array<float,maximum> distance{},inverse{};
            for(int i=0;i<num;++i)
            {
                const auto d=length(s-positions[i]*m)*inv;
                nearest=std::min(nearest,d);
                distance[i]=d;
                inverse[i]=1.f/((d+.004f)*(d+.004f));
                weight+=inverse[i];
            }
            for(int i=0;i<num;++i)
            {
                const auto p=positions[i];
                const auto d=distance[i];
                const auto x=ratio.real()-p*coherent,y=ratio.imag();
                frame.input[i*bins+k]={
                    level,.75f*p,leftGap[i],rightGap[i],
                    1.f/(1+88*nearest),1.f/(1+8*nearest),inverse[i]*(nearest+.004f)*(nearest+.004f),
                    inverse[i]/weight,1.f/(1+8*d),1.f/(1+120*d),1.f/(1+1300*d),
                    x/(.003f+d),y/(.003f+d),x/(.075f+d),y/(.075f+d),coherent};
            }
        });
        static const kernels::Layer point(directionWeights::ridge,directionWeights::ridgeUnit);
        static const kernels::Layer diffuse(diffuseWeights::ridge,diffuseWeights::ridgeUnit);
        const auto& filter=wide?diffuse:point;
        workers.each(bins*num,[&](int j)
        {
            const int pos=j%bins;
            std::array<float,80> v{};
            for(int d=-2;d<=2;++d)
                if(pos+d>=0 && pos+d<bins)
                    std::copy_n(frame.input[j+d].data(),16,v.data()+(d+2)*16);
            frame.edge[j]=filter(v);
        });
    }

    void trace()
    {
        auto& frame=past(1);
        if(!frame.valid)
        {
            std::fill(frame.group.begin(),frame.group.end(),State{});
            return;
        }
        static const kernels::Layer continuity(directionWeights::continuity,directionWeights::continuityUnit);
        static const kernels::Layer neighbour(directionWeights::neighbour,directionWeights::neighbourUnit);
        static const kernels::Layer wideTime(diffuseWeights::continuity,diffuseWeights::continuityUnit);
        static const kernels::Layer wideBand(diffuseWeights::neighbour,diffuseWeights::neighbourUnit);
        const auto& temporal=wide?wideTime:continuity;
        const auto& spatial=wide?wideBand:neighbour;
        workers.each(bins*num,[&](int j)
        {
            std::array<float,72> x;
            for(int i=0;i<3;++i)
                std::copy_n(past(2-i).edge[j].data(),24,x.data()+24*i);
            horizontal[j]=temporal(x);
        });
        workers.each(bins*num,[&](int j)
        {
            std::array<float,88> x{};
            const int k=j%bins;
            for(int i=-1;i<=1;++i)
                if(k+3*i>=0 && k+3*i<bins)
                    std::copy_n(horizontal[j+3*i].data(),24,x.data()+24*(i+1));
            std::copy_n(frame.input[j].data(),16,x.data()+72);
            frame.group[j]=spatial(x);
        });
    }

    template<class Output>
    void distribute(Output& output)
    {
        const auto& current=past(3);
        static const kernels::Layer point(directionWeights::context,directionWeights::contextUnit);
        static const kernels::Layer score(directionWeights::score,directionWeights::scoreUnit);
        static const kernels::Layer wideContext(diffuseWeights::context,diffuseWeights::contextUnit);
        static const kernels::Layer wideScore(diffuseWeights::score,diffuseWeights::scoreUnit);
        const auto& context=wide?wideContext:point;
        const auto& readout=wide?wideScore:score;
        workers.each(bins,[&](int k)
        {
            std::array<float,112> x{};
            for(int i=0;i<num;++i)
            {
                const auto& a=current.group[i*bins+k];
                for(int j=0;j<24;++j)x[72+j]=std::max(x[72+j],a[j]);
            }
            std::array<float,maximum> value{},blur{};
            float top=wide?0.f:-1.e10f;
            for(int i=0;i<num;++i)
            {
                const int j=i*bins+k;
                for(int d=0;d<3;++d)
                    std::copy_n(past(5-2*d).group[j].data(),24,x.data()+24*d);
                std::copy_n(current.input[j].data(),16,x.data()+96);
                const auto y=readout(context(x),true);
                value[i]=y[0];blur[i]=y[1];
                top=std::max(top,value[i]);
            }
            float sum=0,centre=0,noise=0;
            for(int i=0;i<num;++i)
            {
                value[i]=std::exp(std::max(value[i]-top,-30.f));
                sum+=value[i];
                centre+=value[i]*positions[i];
                noise+=value[i]*blur[i];
            }
            const float floor=std::exp(std::clamp(noise/sum,-10.f,6.f)-6.f);
            // A stereo accompaniment has no single direction. Allow the
            // softmax to leave power unassigned to the point sources,
            // using zero as the reference logit for the remaining bed.
            const float reserve=wide?std::exp(-top):0.f;
            sum+=reserve;
            centre/=sum;
            float variance=reserve/sum*centre*centre;
            for(int i=0;i<num;++i)
            {
                value[i]/=sum;
                const auto d=positions[i]-centre;
                variance+=value[i]*d*d;
            }
            const auto mid=current.mid[k],side=current.side[k];
            const auto correction=(side-centre*mid)/(variance+floor);
            auto remainingMid=mid,remainingSide=side;
            for(int i=0;i<num;++i)
            {
                const auto m=value[i]*(mid+(positions[i]-centre)*correction);
                const auto s=wide?m*positions[i]:m*positions[i]+value[i]*floor*correction;
                remainingMid-=m;
                remainingSide-=s;
                output[size_t(i)].stereo[size_t(k)]={m-s,m+s};
            }
            if(wide)output[size_t(num)].stereo[size_t(k)]={remainingMid-remainingSide,remainingMid+remainingSide};
        });
    }
public:
    static constexpr int lookahead=3;
    DirectionalMasks(const std::vector<float>& points,int count,bool preserveStereo=false)
        :bins(count),num(int(points.size())),wide(preserveStereo),horizontal(size_t(bins*num)),workers(count)
    {
        for(int i=0;i<num;++i)
        {
            positions[i]=points[size_t(i)];
            leftGap[i]=i?std::min(1.f,2.f*(positions[i]-positions[i-1])):1.f;
            rightGap[i]=i+1<num?std::min(1.f,2.f*(points[size_t(i+1)]-positions[i])):1.f;
        }
        for(auto& f:data)
        {
            f.mid.resize(size_t(bins)); f.side.resize(size_t(bins));
            f.input.resize(horizontal.size()); f.edge.resize(horizontal.size()); f.group.resize(horizontal.size());
        }
    }

    // Supply three empty frames at the end. No audio leaves this delay
    // line until the corresponding centre frame has complete context.
    template<class Output>
    bool advance(const Complex* left,const Complex* right,Output& output)
    {
        auto& frame=data[index];
        frame.valid=left!=nullptr;
        if(frame.valid)capture(frame,left,right);
        else std::fill(frame.edge.begin(),frame.edge.end(),State{});
        trace();
        const bool ready=past(lookahead).valid;
        if(ready)distribute(output);
        index=(index+1)%memory;
        return ready;
    }
};
} // namespace aims::rebuild::performance
