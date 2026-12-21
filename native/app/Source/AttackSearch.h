// Implementation detail of PresetMatch.cpp. No filesystem or plugin calls.
// The spectral dictionary is built once. Input buffers and results belong
// to one import. A single scan serves all of the separated tracks.
namespace attacks
{
using Features=std::array<float,48>;
using Complex=std::complex<float>;

template<size_t I,size_t O>
std::array<float,O> project(const std::array<float,I>& input,
                            const float (&layer)[I+1][O],bool final=false)
{
    std::array<float,O> y{};
    std::copy_n(layer[I],O,y.begin());
    for(size_t j=0;j<I;++j)
        if(input[j]!=0)
            for(size_t k=0;k<O;++k)y[k]+=input[j]*layer[j][k];
    if(!final)for(auto& v:y)v=std::max(0.f,v);
    return y;
}

float support(Features x,bool targeted)
{
    // Agreement over four timing tolerances, from sample alignment to
    // slow attacks. Unknown onsets and near-miss patches are negatives.
    auto classify=[&](auto& mean,auto& scale,auto& w0,auto& w1,auto& w2){
        for(size_t j=0;j<x.size();++j)
            x[j]=std::clamp((x[j]-mean[j])/scale[j],-6.f,6.f);
        return project(project(project(x,w0),w1),w2,true);
    };
    // Hard negatives differ for a factory search and a second pass
    // where several articulation lengths of the same patch can compete.
    namespace first=discoveryWeights;
    namespace next=attackWeights;
    const auto scores=targeted?classify(next::centre,next::scale,next::w0,next::w1,next::w2):
                               classify(first::centre,first::scale,first::w0,first::w1,first::w2);
    constexpr float weight[]{.21f,.25f,.33f,.21f};
    float value=0;
    for(size_t j=0;j<scores.size();++j)
        value+=weight[j]/(1.f+std::exp(-std::clamp(scores[j],-38.f,38.f)));
    return value;
}

struct Descriptor
{
    const Template* tone=nullptr;
    int pitch=0;
    struct Item
    {
        uint16_t bin=0;
        uint16_t level=0;
        int16_t x=0,y=0;
    };
    std::array<Item,cells> items;
    float spread=0,peak=0,total=0,centroid=0;

    explicit Descriptor(const Template& patch,int key):tone(&patch),pitch(key)
    {
        float norm=0;
        std::array<Complex,cells> v{};
        auto get=[&](size_t j){
            const auto c=patch.samples[j];
            return Complex(float(c.re),float(c.im))*patch.norm;
        };
        for(size_t j=0;j<cells;++j)
        {
            const auto z=get(j);
            const auto mass=std::norm(z);
            auto& slot=items[j];
            slot.bin=patch.samples[j].bin;
            slot.level=uint16_t(std::min(1.f,std::abs(z))*65535.f+.5f);
            peak=std::max(peak,std::abs(z));
            total+=std::abs(z);
            centroid+=slot.bin*mass/half;
            spread+=mass*mass;
            if(j+1<cells && patch.samples[j+1].bin==slot.bin+1)
            {
                const Complex q=get(j+1)*std::conj(z);
                const auto mag=std::abs(q);
                v[j]=q/std::sqrt(mag+1.e-11f);
                norm+=mag;
            }
        }
        const auto scale=32766.f/std::max(.12f,std::sqrt(norm));
        for(size_t j=0;j<cells;++j)
        {
            items[j].x=int16_t(std::round(v[j].real()*scale));
            items[j].y=int16_t(std::round(v[j].imag()*scale));
        }
    }
};
using Index=std::vector<Descriptor>;
Index index(const Catalog& book)
{
    Index result;
    size_t size=0;
    for(auto& reg:book.registers)size+=reg.read().size();
    result.reserve(size);
    for(size_t k=0;k<book.registers.size();++k)
        for(const auto& t:book.registers[k].read())
            if(t.id>=0 && t.id<book.count)result.emplace_back(t,int(k)+firstKey);
    return result;
}

struct Window
{
    std::array<Complex,half+1> bins{};
    std::array<float,half+1> level{};
};
struct Raw
{
    int number=0,at=0;
    float score=0;
};

constexpr size_t batch=8;
struct alignas(32) Band
{
    std::array<float,batch> level{},bright{},x{},y{};
};
struct Score
{
    int number=0;
    float power=0,strength=0,combined=0;
};

// The local phase difference of two neighbouring frequencies changes
// slowly when the onset shifts. Rank every pitch and patch together at
// three balances of level, high partials and phase. Do the considerably
// more costly time alignment on the union of the shortlists.
struct Coarse
{
    std::array<Band,half+1> bands{};
    std::array<Window,batch> frames;
    std::array<std::vector<Score>,batch> candidates;
    std::vector<int> order;
    std::array<float,half+1> treble{};
    Coarse()
    {
        for(size_t j=0;j<treble.size();++j)
            treble[j]=.63f+1.f/(1.f+std::exp((85.f-float(j))/35.f));
    }
    void observe(const Reader& reader,size_t slot)
    {
        frames[slot]={reader.spectrum,reader.volume};
        for(size_t j=0;j<bands.size();++j)
        {
            auto& bin=bands[j];
            auto v=reader.spectrum[j];
            auto delta=j<half ? reader.spectrum[j+1]*std::conj(v):Complex();
            delta/=std::sqrt(std::abs(delta)+1.e-11f);
            bin.level[slot]=reader.volume[j];
            bin.bright[slot]=reader.volume[j]*treble[j];
            bin.x[slot]=delta.real();
            bin.y[slot]=delta.imag();
        }
    }
    void rank(const Index& book,size_t count)
    {
        for(auto& row:candidates)row.clear();
        for(size_t k=0;k<book.size();++k)
        {
            alignas(32) std::array<float,batch> a{},b{},c{};
            for(const auto& q:book[k].items)
            {
                const auto& bin=bands[q.bin];
                const float mag=q.level/65535.f,u=q.x/32766.f,v=q.y/32766.f;
                for(size_t i=0;i<batch;++i)
                {
                    a[i]+=bin.level[i]*mag;
                    b[i]+=bin.bright[i]*mag;
                    c[i]+=bin.x[i]*u+bin.y[i]*v;
                }
            }
            for(size_t i=0;i<count;++i)
                if(a[i]>.1145f)candidates[i].push_back({int(k),a[i],c[i],.46f*b[i]+.72f*c[i]});
        }
    }
    void shortlist(size_t i)
    {
        auto& row=candidates[i];
        order.clear();
        auto best=[&](size_t n,auto field)
        {
            n=std::min(row.size(),n);
            std::partial_sort(row.begin(),row.begin()+n,row.end(),[&](const Score& a,const Score& b){
                return a.*field != b.*field ? a.*field>b.*field:a.number<b.number;
            });
            for(size_t j=0;j<n;++j)order.push_back(row[j].number);
        };
        best(68,&Score::strength);
        best(68,&Score::combined);
        best(34,&Score::power);
        std::sort(order.begin(),order.end());
        order.erase(std::unique(order.begin(),order.end()),order.end());
    }
};


// Test the agreement of magnitude and phase by frequency range, across
// weak and strong partials, and again either side of the proposed start.
struct Detail
{
    std::array<Complex,half+1> rotation{};
    Detail()
    {
        for(size_t j=0;j<rotation.size();++j)
            rotation[j]=std::polar(1.f,float(juce::MathConstants<double>::twoPi*608.*double(j)/length));
    }
    struct BandFit {float base=0,mass=0,real=0,energy=0;};
    struct Weighted {float mass=0;Complex first{},second{};};
    float estimate(Reader& s,const Descriptor& entry,const Signal& pcm,int sample,
                   float* attack=nullptr,float* phase=nullptr,bool targeted=true,float* phrase=nullptr)const
    {
        if(!s.analyse(pcm,sample))return 0;
        const auto& probe=*entry.tone;
        Features x{};
        x[0]=entry.pitch/127.f;
        x[1]=probe.velocity/127.f;
        x[8]=entry.spread;
        x[9]=entry.peak;
        x[10]=entry.total;
        x[12]=entry.centroid;
        float energy=0;
        Weighted means[3]{};
        BandFit fits[4]{};
        for(auto c:probe.samples)
        {
            const Complex z=Complex(float(c.re),float(-c.im))*probe.norm;
            const auto v=s.spectrum[c.bin];
            const auto q=v*z;
            const auto power=std::norm(q);
            const auto mag=std::sqrt(power);
            x[2]+=q.real();
            energy+=power;
            x[5]+=mag;
            x[6]=std::max(x[6],mag);
            x[11]+=std::norm(v);
            x[13]+=mag*c.bin;
            const auto normal=q/(mag+1.e-9f);
            const auto square=normal*normal;
            float weight[]{mag+1.e-10f,std::sqrt(mag+1.e-10f),std::pow(mag+1.e-10f,.12f)};
            for(size_t j=0;j<3;++j)
            {
                means[j].mass+=weight[j];
                means[j].first+=weight[j]*normal;
                means[j].second+=weight[j]*square;
            }
            auto& band=fits[c.bin<90?0:c.bin<278?1:c.bin<678?2:3];
            band.base+=std::norm(z);
            band.mass+=mag;band.real+=q.real();band.energy+=power;
        }
        x[4]=std::sqrt(.5f*energy+1.e-10f);
        x[3]=x[2]/x[4];
        x[7]=x[5]/cells;
        x[13]/=half*x[5]+1.e-9f;
        size_t next=14;
        for(auto& average:means)
        {
            const auto mass=average.mass+1.e-9f;
            x[next++]=average.first.real()/mass;
            x[next++]=std::abs(average.first.imag())/mass;
            x[next++]=average.second.real()/mass;
            x[next++]=std::abs(average.second.imag())/mass;
        }
        for(auto& band:fits)
        {
            x[next++]=band.base;
            x[next++]=band.mass;
            x[next++]=band.real;
            x[next++]=band.real/std::sqrt(.5f*band.energy+1.e-8f);
        }
        for(int offset:{-608,608})
        {
            if(!s.analyse(pcm,sample+offset)){next+=3;continue;}
            float sum=0,total=0,power=0;
            for(auto c:probe.samples)
            {
                const auto r=offset<0?rotation[c.bin]:std::conj(rotation[c.bin]);
                const auto q=s.spectrum[c.bin]*r*Complex(float(c.re),float(-c.im))*probe.norm;
                sum+=q.real();
                total+=std::abs(q);
                power+=std::norm(q);
            }
            x[next++]=sum;
            x[next++]=sum/(total+1.e-9f);
            x[next++]=sum/std::sqrt(.5f*power+1.e-9f);
        }
        if(attack)*attack=x[2];
        if(phase)*phase=x[18];
        if(phrase)*phrase=support(x,true);
        return support(x,targeted);
    }
};

struct Found
{
    Attack attack;
    int id=0;
    float phrase=0;
};

class Worker
{
public:
    std::vector<Found> result;
    void collect(const Index& book,const Signal& pcm,const std::vector<int>& centres,size_t begin,size_t end,
                 bool targeting)
    {
        std::array<int,batch> starts{};
        size_t count=0;
        raw.clear();
        for(size_t i=begin;i<end;++i)
        {
            if(!reader.analyse(pcm,centres[i]))continue;
            starts[count]=centres[i];
            coarse.observe(reader,count++);
        }
        if(!count)return;
        coarse.rank(book,count);
        for(size_t j=0;j<count;++j)
        {
            coarse.shortlist(j);
            reader.spectrum=coarse.frames[j].bins;
            for(auto number:coarse.order)
            {
                const auto match=reader.align(*book[size_t(number)].tone,false);
                const int sample=starts[j]+match.offset;
                if(match.score>(targeting?.103f:.115f) && std::abs(match.offset)<608 && sample>=-192 && sample<int(pcm.mid.size()))
                    raw.push_back({number,sample,match.score});
            }
        }
        std::sort(raw.begin(),raw.end(),[](auto& a,auto& b){
            if(a.number!=b.number)return a.number<b.number;
            return a.score>b.score;
        });
        size_t pos=0;
        for(size_t j=0;j<raw.size();++j)
        {
            const auto& hit=raw[j];
            if(raw[pos].number!=hit.number)pos=j;
            bool duplicate=false;
            for(size_t k=pos;k<j;++k)
                if(std::abs(raw[k].at-hit.at)<512){duplicate=true;break;}
            if(duplicate)continue;
            const auto& e=book[size_t(hit.number)];
            float score=0,phase=0,phrase=0;
            const auto weight=detail.estimate(reader,e,pcm,hit.at,&score,&phase,targeting,targeting?nullptr:&phrase);
            if(std::max(weight,phrase)>=(targeting?.0016f:.185f))
                result.push_back({{e.pitch,std::max(0,hit.at),e.tone->velocity,weight,score,e.tone->gate,phase},e.tone->id,phrase});
        }
    }
private:
    Reader reader;
    Coarse coarse;
    Detail detail;
    std::vector<Raw> raw;
};

std::vector<int> passages(int samples)
{
    // Scan a set of short passages throughout long recordings. This puts
    // a ceiling on the cost of the discovery pass without a fixed intro.
    constexpr int stride=928, block=32, maximum=24;
    const auto count=(samples+stride-1)/stride;
    std::vector<int> centres;
    if(count<=block*maximum)
        for(int j=0;j<count;++j)centres.push_back(stride*j);
    else
        for(int section=0;section<maximum;++section)
        {
            const auto first=int(double(section)*(count-block)/(maximum-1)+.5);
            for(int j=0;j<block;++j)centres.push_back(stride*(first+j));
        }
    return centres;
}

Survey summarise(std::vector<Found>& events,const Catalog& book,int count)
{
    Survey out;
    out.windows=count;
    std::sort(events.begin(),events.end(),[](auto& a,auto& b){
        if(a.id!=b.id)return a.id<b.id;
        if(a.attack.support!=b.attack.support)return a.attack.support>b.attack.support;
        if(a.attack.sample!=b.attack.sample)return a.attack.sample<b.attack.sample;
        return a.attack.key<b.attack.key;
    });
    for(size_t start=0;start<events.size();)
    {
        const auto id=events[start].id;
        Patch patch;
        patch.id=id;
        patch.match={book.base(id),0,0,0,0,book.recipe(id)};
        std::array<std::vector<int>,128> heard;
        for(;start<events.size() && events[start].id==id;++start)
        {
            const auto& a=events[start].attack;
            auto& played=heard[size_t(a.key)];
            if(std::any_of(played.begin(),played.end(),[&](int t){return std::abs(t-a.sample)<1120;}))continue;
            played.push_back(a.sample);
            if(patch.match.trials<3)patch.match.support+=a.support/3.f;
            if(a.support>.50f)++patch.match.hits;
            ++patch.match.trials;
            patch.match.score=std::max(patch.match.score,a.agreement);
            if(a.support>.236f)patch.evidence+=std::pow(a.support,2.75f);
            patch.notes.push_back(a);
        }
        if(patch.evidence<.26f || patch.notes.size()<2)continue;
        std::sort(patch.notes.begin(),patch.notes.end(),[](auto& a,auto& b){
            return a.sample!=b.sample ? a.sample<b.sample:a.key<b.key;
        });
        out.patches.push_back(std::move(patch));
    }
    std::sort(out.patches.begin(),out.patches.end(),[](auto& a,auto& b){
        if(a.evidence!=b.evidence)return a.evidence>b.evidence;
        return a.id<b.id;
    });
    return out;
}
} // namespace attacks

std::vector<attacks::Found> searchFrames(const Signal& pcm,const attacks::Index& index,
                                         const std::vector<int>& starts,bool targeting,const Report& report)
{
    if(index.empty() || starts.empty())return {};
    const auto total=starts.size();
    constexpr auto step=attacks::batch;
    const auto threads=std::clamp(std::thread::hardware_concurrency()/4,1u,4u);
    std::vector<std::unique_ptr<attacks::Worker>> workers;
    for(size_t i=0;i<std::min<size_t>(threads,(total+step-1)/step);++i)
        workers.push_back(std::make_unique<attacks::Worker>());
    std::atomic<size_t> next{0},done{0};
    std::vector<std::exception_ptr> errors(workers.size());
    // The caller owns progress and cancellation, including in JUCE. A
    // cancellation joins bounded in-flight work before releasing the PCM.
    auto run=[&](size_t i)
    {
        try
        {
            for(;;)
            {
                const auto start=next.fetch_add(step);
                if(start>=total)break;
                auto end=std::min(total,start+step);
                workers[i]->collect(index,pcm,starts,start,end,targeting);
                done+=end-start;
                if(!i && report)report(double(done.load())/total);
            }
        }
        catch(...)
        {
            next.store(total);
            errors[i]=std::current_exception();
        }
    };
    {
        std::vector<AnalysisThread> pool;
        for(size_t i=1;i<workers.size();++i)pool.emplace_back(run,i);
        run(0);
    }
    std::vector<attacks::Found> hits;
    for(size_t i=0;i<workers.size();++i)
    {
        if(errors[i])std::rethrow_exception(errors[i]);
        const auto& collected=workers[i]->result;
        hits.insert(hits.end(),collected.begin(),collected.end());
    }
    if(report)report(1.);
    return hits;
}

Survey search(const Signal& pcm,const Report& report)
{
    const auto& book=catalog();
    if(!book.count || pcm.mid.size()<size_t(rate/3))return {};
    static const auto index=attacks::index(book);
    const auto starts=attacks::passages(int(pcm.mid.size()));
    auto hits=searchFrames(pcm,index,starts,false,report);
    auto phrases=hits;
    for(auto& h:phrases)h.attack.support=h.phrase;
    auto exclude=[](auto& h){return h.attack.support<.185f;};
    std::erase_if(hits,exclude);
    std::erase_if(phrases,exclude);
    auto result=attacks::summarise(hits,book,int(starts.size()));
    result.phrases=attacks::summarise(phrases,book,result.windows).patches;
    return result;
}
