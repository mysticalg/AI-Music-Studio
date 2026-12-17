#pragma once

// Included inside the performance module, with the same quantised matrix
// implementation as the pitched detector. Measure short attacks every 10 ms
// and use longer windows to distinguish the ringing modes of a drum head.
namespace
{
struct KitSpectrum
{
    Vec<240> bands{};
    float peak=0;
};

template<int Order,int Width,int Bands,int Offset>
class AttackWindow
{
    static constexpr int n=1<<Order;
    juce::dsp::FFT fft{Order};
    Vec<Width> taper{};
    Vec<n*2> mid{},side{};
    struct Fraction {int at;float upper;};
    std::array<Fraction,n/2+1> binsIn{};
public:
    AttackWindow()
    {
        for(int i=0;i<Width;++i)taper[size_t(i)]=float((1.-std::cos(2*pi*i/(Width-1)))/Width);
        for(int i=1;i<=n/2;++i)
        {
            const double index=(Bands-1)*std::log1p(i*.1)/std::log1p(n*.05);
            const int base=std::min(int(index),Bands-2);
            binsIn[size_t(i)]={base,float(index-base)};
        }
    }
    void measure(const Signal& s,int centre,KitSpectrum& frame)
    {
        const int first=centre-Width/2;
        auto transform=[&](auto& out,const auto& in){
            std::fill_n(out.begin(),n,0.f);
            for(int i=std::max(-first,0);i<std::min(Width,int(in.size())-first);++i)
                out[size_t(i)]=in[size_t(first+i)]*taper[size_t(i)];
            fft.performRealOnlyForwardTransform(out.data(),true);
        };
        transform(mid,s.mid);
        const bool stereo=!s.side.empty();
        if(stereo)transform(side,s.side);
        Vec<Bands> energy{},spread{},direction{};
        for(size_t j=1;j<=n/2;++j)
        {
            const auto [i,amount]=binsIn[j];
            auto write=[&](Vec<Bands>& v,float power){
                v[size_t(i)]+=(1.f-amount)*power;
                v[size_t(i+1)]+=amount*power;
            };
            const auto k=j*2;
            const float m=mid[k]*mid[k]+mid[k+1]*mid[k+1];
            const float d=stereo ? side[k]*side[k]+side[k+1]*side[k+1] : 0.f;
            write(energy,m+d);
            if constexpr(Order==9)
            {
                write(spread,d);
                if(stereo)write(direction,-mid[k]*side[k]-mid[k+1]*side[k+1]);
            }
        }
        for(size_t i=0;i<Bands;++i)
        {
            const float value=std::sqrt(energy[i]);
            frame.bands[Offset+i]=value;
            frame.peak=std::max(frame.peak,value);
            if constexpr(Order==9)
            {
                frame.bands[144+i]=std::sqrt(spread[i]);
                frame.bands[192+i]=direction[i]/(energy[i]+1.e-9f);
            }
        }
    }
};
}

std::vector<StrikeFrame> detectStrikes(const Signal& pcm,const Report& report)
{
    namespace rw=rhythmWeights;
    static const Layer ear(rw::ear,rw::earUnit);
    static const Layer attack(rw::attack,rw::attackUnit);
    static const Layer body(rw::body,rw::bodyUnit);
    static const Layer detail(rw::detail,rw::detailUnit);
    static const Layer eight(rw::eight,rw::eightUnit);
    static const Layer beat(rw::beat,rw::beatUnit);
    static const Layer bar(rw::bar,rw::barUnit);
    static const Layer summary(rw::summary,rw::summaryUnit);
    static const Layer read(rw::read,rw::readUnit);
    static const Layer gate(rw::gate,rw::gateUnit);
    static const Layer pads(rw::pad,rw::padUnit);
    static const Layer patch(rw::patch,rw::patchUnit);
    static const Layer arrival(rw::arrival,rw::arrivalUnit);
    static const Layer level(rw::level,rw::levelUnit);
    static const Layer pan(rw::pan,rw::panUnit);
    static const Layer tune(rw::tuning,rw::tuningUnit);
    constexpr int pulse=rate/100;
    constexpr int block=1200, halo=105;
    const int count=(int(pcm.mid.size())+pulse-1)/pulse;
    auto wide=std::make_unique<AttackWindow<11,1536,72,0>>();
    auto fast=std::make_unique<AttackWindow<9,384,48,72>>();
    auto edge=std::make_unique<AttackWindow<8,160,24,120>>();
    std::vector<StrikeFrame> result;
    result.resize(size_t(count));
    const auto byte=[](float x){return std::uint8_t(.5f+255.f*std::clamp(x,0.f,1.f));};
    const auto sign=[](float x){return std::int8_t(std::lround(127.f*std::clamp(x,-1.f,1.f)));};
    for(int start=0;start<count;start+=block)
    {
        const auto begin=std::max(0,start-halo),end=std::min(count,start+block+halo);
        const auto n=size_t(end-begin);
        std::vector<KitSpectrum> input(n);
        std::vector<Vec<144>> x(n),y(n);
        float peak=0;
        for(size_t t=0;t<n;++t)
        {
            auto& frame=input[t];
            const auto centre=pulse*(begin+int(t));
            wide->measure(pcm,centre,frame);
            fast->measure(pcm,centre,frame);
            edge->measure(pcm,centre,frame);
            peak=std::max(peak,frame.peak);
        }
        for(size_t t=0;t<n;++t)
        {
            float local=0;
            for(auto i=t>23?t-23:0;i<std::min(t+24,n);++i)local=std::max(local,input[i].peak);
            auto& row=input[t].bands;
            const auto scale=195.f/(local+.037f*peak+1.e-6f);
            for(int j=0;j<192;++j)row[size_t(j)]=.2f*std::log1p(row[size_t(j)]*scale);
            for(int j=0;j<48;++j)row[size_t(j+192)]*=row[size_t(j+72)]*1.75f;
            x[t]=ear(row);
        }
        auto apply=[&](const auto& layer,int stride,bool residual=true){
            for(size_t t=0;t<n;++t)
            {
                y[t]=layer(context<144>(x,int(t),stride));
                if(residual)y[t]=add(x[t],y[t]);
                const float energy=std::inner_product(y[t].begin(),y[t].end(),y[t].begin(),0.f);
                const float scale=1.f/std::sqrt(1.f+(1.7f/144.f)*energy);
                for(auto& v:y[t])v*=scale;
            }
            y.swap(x);
        };
        apply(attack,1,false);
        apply(body,2);
        apply(detail,1);
        apply(eight,4);
        apply(beat,9);
        apply(bar,16);
        std::vector<Vec<80>> histories(n);
        for(size_t t=0;t<n;++t)histories[t]=summary(x[t]);
        for(int i=start;i<std::min(count,start+block);++i)
        {
            const auto t=size_t(i-begin);
            const auto a=t>49?t-49:0,b=std::min(n,t+50);
            Vec<224> features{};
            std::copy_n(x[t].begin(),144,features.begin());
            for(auto j=a;j<b;++j)
                for(size_t k=0;k<80;++k)features[144+k]+=histories[j][k];
            for(size_t k=144;k<224;++k)features[k]/=float(b-a);
            auto& out=result[size_t(i)];
            auto program=patch(features,true);
            softmax(program);
            for(size_t k=0;k<program.size();++k)out.programs[k]=byte(program[k]);
            const auto h=read(features);
            const auto hit=gate(h,true);
            if(*std::max_element(hit.begin(),hit.end())< -2.48f)continue;
            const auto pad=pads(h,true);
            const auto shift=arrival(h,true),pressure=level(h,true),position=pan(h,true),pitch=tune(h,true);
            for(size_t k=0;k<pad.size();++k)out.pads[k]=byte(sigmoid(pad[k]));
            for(size_t k=0;k<hit.size();++k)
                out.hits[k]={byte(sigmoid(hit[k])),byte(pressure[k]),sign(shift[k]),sign(position[k]),sign(pitch[k])};
        }
        if(report)report(double(std::min(start+block,count))/count);
    }
    return result;
}
