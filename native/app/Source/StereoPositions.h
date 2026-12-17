#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

namespace aims::rebuild::performance
{
// A panned mono instrument produces many unrelated peaks at the same
// *complex* channel ratio. A wide patch or a room generally does not.
// Accumulate only local maxima, keeping memory independent of song length.
class StereoPositions
{
    static constexpr int scale=2000, count=2*scale+1;
    struct Bin
    {
        float mass=0, energy=0, diffuse=0, projection=0;
        int last=-1, frames=0;
    };
    std::vector<Bin> bins=std::vector<Bin>(count);
    double total=0,power=0,amplitude=0,wide=0,decorrelated=0;
    int frames=0;
public:
    void observe(const float* mid,const float* side,const float* level,int n,float floor)
    {
        const auto peak=*std::max_element(level,level+n);
        if(peak<floor*5 || peak<1.e-7f)return;
        ++frames;
        const auto threshold=std::max(floor,peak*.0034f);
        for(int j=10;j<n-3;++j)
        {
            if(level[j]<threshold || level[j]<std::max({level[j-1],level[j+1],level[j-2],
                                                      level[j+2],level[j-3],level[j+3]}))continue;
            const float r=level[j]/peak;
            const auto w=std::sqrt(std::sqrt(r));
            total+=w;
            power+=r;
            const auto x=2*j;
            const auto a=mid[x],b=mid[x+1],c=-side[x],d=-side[x+1];
            const auto norm=1.f/(a*a+b*b+1.e-18f);
            // The imaginary part of the complex ratio is zero for an
            // amplitude-panned mono source. Intersections produce some
            // exceptions. A broad sustained distribution indicates that
            // another stereo part is sharing the same register.
            const float mag=std::sqrt(a*a+b*b+c*c+d*d);
            const float phase=std::abs(a*d-b*c)*std::sqrt(norm)/(mag+1.e-11f);
            amplitude+=mag;
            if(phase>.07f)wide+=mag;
            if(phase>.17f)decorrelated+=mag;
            const float pan=(a*c+b*d)*norm;
            if(std::abs(pan)>1.002f)continue;
            const float spread=(a*d-b*c)*norm;
            const float narrow=1.f/(1.f+spread*spread*250000.f);
            const auto key=std::clamp(int(std::lround(pan*scale))+scale,0,count-1);
            auto& point=bins[size_t(key)];
            point.mass+=w*narrow;
            point.energy+=r*narrow;
            point.projection+=pan*w*narrow;
            point.diffuse+=w/(1.f+spread*spread*2500.f);
            if(narrow>.18f && point.last!=frames){point.last=frames;++point.frames;}
        }
    }

    bool accompaniment() const
    {
        return amplitude>0 && wide>.235*amplitude && decorrelated>.082*amplitude;
    }

    std::vector<float> locate() const
    {
        if(frames<28 || total<120. || power<20.)return {};
        std::vector<int> peaks;
        float mass=0,energy=0;
        for(auto& b:bins){mass+=b.mass;energy+=b.energy;}
        const auto spread=accompaniment();
        if(mass<(spread?.05:.085)*total || energy<(spread?.064:.102)*power)return {};
        // Local maxima of a triangular window. Estimate their sub-bin
        // positions from phase-coherent components in a much smaller band.
        std::vector<float> score(count);
        for(int k=0;k<count;++k)
            for(int j=std::max(0,k-13);j<=std::min(k+13,count-1);++j)
                score[size_t(k)]+=(14-std::abs(j-k))*bins[size_t(j)].mass;
        for(int k=0;k<count;++k)
        {
            if(score[size_t(k)]<.006f*total)continue;
            // Two loud players can sit only a few percent apart. Locate
            // peaks on the scale of the smoothing kernel. A much larger
            // exclusion window also rejects the quieter peak's shoulder.
            if(std::max_element(score.begin()+std::max(0,k-30),score.begin()+std::min(count,k+31))==score.begin()+k)
                peaks.push_back(k);
        }
        std::sort(peaks.begin(),peaks.end(),[&](int a,int b){return score[size_t(a)]>score[size_t(b)];});
        std::vector<float> positions;
        float used=0,level=0;
        for(int k:peaks)
        {
            if(positions.size()>=7)break;
            float centre=float(k-scale)/scale;
            for(float width:{.008f,.003f,.001f,.00042f})
            {
                double x=0,y=0;
                for(int j=std::max(0,k-42);j<=std::min(k+42,count-1);++j)
                {
                    auto& b=bins[size_t(j)];
                    auto offset=(float(j-scale)/scale-centre)/width;
                    auto a=1.f/(1.f+offset*offset);
                    x+=b.projection*a;
                    y+=b.mass*a;
                }
                if(y>1.e-6)centre=float(x/y);
            }
            float qty=0,h=0,broad=0;
            int instances=0;
            for(int j=std::max(0,k-40);j<=std::min(k+40,count-1);++j)
            {
                const auto offset=float(j-scale)/scale-centre;
                const auto m=1.f/(1.f+offset*offset*250000.f);
                auto& b=bins[size_t(j)];
                qty+=b.mass*m;
                h+=b.energy*m;
                broad+=b.diffuse/(1.f+offset*offset*5000.f);
                if(std::abs(offset)<.002f)instances+=b.frames;
            }
            const bool primary=positions.size()<2;
            // Higher strings and flutes share many harmonics with the
            // accompaniment. A quiet position can have very few bins all
            // to itself. Demand a recurring peak well above the local room
            // sound, and two clear anchors before accepting weaker peaks.
            const bool distant=spread && !positions.empty() && positions.size()<3 &&
                qty>.0029f*total && h>.0062f*power && qty>.071f*broad;
            if(instances<std::max(10,frames/16) || (!distant &&
               (qty<(primary?.010f:.0015f)*total || h<(primary?.012f:.0008f)*power ||
               qty<(primary?.113f:.087f)*broad)))continue;
            const bool close=std::any_of(positions.begin(),positions.end(),[&](float p){
                return std::abs(p-centre)<.028f;
            });
            if(close && (qty<.009f*total || qty<.19f*broad || h<.006f*power))continue;
            positions.push_back(std::abs(centre)<.0013f?0.f:std::clamp(centre,-1.f,1.f));
            used+=qty;level+=h;
        }
        if(positions.size()<2 || used<(spread?.017f:.054f)*total ||
           level<(spread?.019f:.092f)*power || used<mass*(spread?.239f:.325f))return {};
        std::sort(positions.begin(),positions.end());
        if(positions.back()-positions.front()<.072f)return {};
        return positions;
    }
};
} // namespace aims::rebuild::performance
