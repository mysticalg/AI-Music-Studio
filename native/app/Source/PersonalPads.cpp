#include "PersonalPads.h"
#include <juce_audio_formats/juce_audio_formats.h>
#include <juce_dsp/juce_dsp.h>
#include <algorithm>
#include <cmath>
#include <map>
#include <numeric>
#include <stdexcept>

namespace aims::rebuild::personal
{
using namespace performance;

Catalogue::Catalogue()
{
    using namespace juce;
    auto configured=SystemStats::getEnvironmentVariable("MUTAGEN_PAD_LIBRARY",{});
    auto local=SystemStats::getEnvironmentVariable("LOCALAPPDATA",{});
    auto appData=File::isAbsolutePath(local)?File(local):File::getSpecialLocation(File::userApplicationDataDirectory);
    root=File::isAbsolutePath(configured)?File(configured):appData.getChildFile("Mutagen Music Studio/Pad Library");
    const auto file=root.getChildFile("index.tsv");
    if(file.getSize()<=0 || file.getSize()>32*1024*1024)return;
    MemoryBlock bytes;
    if(!file.loadFileAsData(bytes))return;
    MemoryInputStream stream(bytes,false);
    std::array<int,23> order{};
    while(!stream.isExhausted())
    {
        const auto row=StringArray::fromTokens(stream.readNextLine(),"\t","");
        if(row.size()!=5 || !row[0].containsOnly("0123456789") || !row[1].containsOnly("0123456789") ||
            row[0].length()!=2 || row[1].length()>4 || row[2].length()!=64 ||
            !row[2].containsOnly("0123456789abcdef") || row[3].isEmpty() || row[4].isEmpty() ||
            row[3].length()>120 || row[4].length()>120)continue;
        const int key=row[0].getIntValue(),slot=row[1].getIntValue();
        if(key<36 || key>58 || slot>4095 || slot!=order[size_t(key-36)]+1)continue;
        ++order[size_t(key-36)];
        entries.push_back({key,slot,row[2]});
    }
}
juce::File Catalogue::audio(const Entry& e) const
{
    return root.getChildFile("Audio").getChildFile(e.digest+".wav");
}

namespace
{
constexpr int times[]{0,1,2,3,4,6,8,11};
constexpr int lowBins=36,starts=5,steps=int(std::size(times));
constexpr size_t size=steps*mixBands+starts*lowBins;
using Features=std::array<float,size>;
// Relative spectral detail in three overlapping regions. Their
// independent normalisation allows a quiet hat to remain identifiable
// during a loud kick, and vice versa. No waveform is stored.
struct Region {int lo=0,end=0;};
constexpr Region regions[]{{1,136},{45,466},{278,940}};
constexpr int detailBins=135+421+662;
using Signature=std::array<std::uint8_t,size+detailBins>;
using Table=std::map<juce::String,Signature>;
constexpr int mark=0x3350444d;

// Reversed cymbals and gated effects can have a nearly silent first
// 100 ms. Fingerprint the next window, but retain the original MIDI time.
int attackOffset(const std::vector<float>& x)
{
    constexpr int window=rate/10;
    if(x.size()<size_t(window*2))return 0;
    float a=0,b=0;
    for(int j=0;j<window;++j)
    {
        a+=x[size_t(j)]*x[size_t(j)];
        b+=x[size_t(j+window)]*x[size_t(j+window)];
    }
    return b>7.f*a+1.e-7f ? window : 0;
}

struct Detail
{
    static constexpr int length=2048,pre=256,body=1584;
    juce::dsp::FFT fft{11};
    std::array<float,length*2> work{};
    std::array<float,length/2+1> magnitudes{};
    std::array<float,detailBins> unit{};

    void sample(const std::vector<float>& mono,int start)
    {
        work.fill(0);
        for(int t=std::max(0,pre-start);t<std::min(pre+body,int(mono.size())-start+pre);++t)
        {
            auto x=mono[size_t(start+t-pre)];
            if(t<144 || t>=pre+body-224)
            {
                const float phase=t<144?t/144.f:(pre+body-t)/224.f;
                x*=.5f-.5f*std::cos(juce::MathConstants<float>::pi*phase);
            }
            work[size_t(t)]=x;
        }
        fft.performRealOnlyForwardTransform(work.data(),true);
        for(size_t i=0;i<magnitudes.size();++i)
        {
            const auto r=work[2*i],s=work[2*i+1];
            magnitudes[i]=std::sqrt(r*r+s*s);
        }
        size_t k=0;
        for(auto [lo,end]:regions)
        {
            const auto floor=std::accumulate(magnitudes.begin()+lo,magnitudes.begin()+end,0.f)*.18f/(end-lo)+1.e-8f;
            const auto first=k;
            float power=1.e-8f;
            for(int i=lo;i<end;++i)
            {
                float sum=0;
                for(int j=i-5;j<=i+5;++j)sum+=magnitudes[size_t(std::clamp(j,lo,end-1))];
                const auto value=magnitudes[size_t(i)]/(floor+sum/11.f)-.74f;
                unit[k++]=value;
                power+=value*value;
            }
            const auto factor=1.f/std::sqrt(power);
            for(auto i=first;i<k;++i)unit[i]*=factor;
        }
    }
    void pack(Signature& data) const
    {
        size_t i=0;
        for(auto [lo,end]:regions)
        {
            const auto scale=32.f*std::sqrt(float(end-lo));
            for(int b=lo;b<end;++b,++i)
                data[size+i]=std::uint8_t(std::lround(std::clamp(unit[i]*scale,-127.f,127.f))+128);
        }
    }
};

Features capture(const std::vector<Response>& frames,int at,int available)
{
    Features result{};
    const auto* pre=at>=3?&frames[size_t(at-3)]:nullptr;
    for(int j=0;j<steps;++j)
    {
        const auto pos=size_t(at+times[j]);
        if(pos>=frames.size())break;
        const auto& now=frames[pos];
        for(int b=0;b<available;++b)
        {
            const auto k=size_t(b);
            const auto baseline=pre?.74f*pre->energy[k]:0.f;
            result[size_t(j*mixBands+b)]=std::max(0.f,now.energy[k]-baseline);
        }
        if(j>=starts)continue;
        for(int b=0;b<lowBins;++b)
        {
            const auto k=size_t(b);
            const auto baseline=pre?.72f*pre->pitches[k]:0.f;
            result[size_t(steps*mixBands+j*lowBins+b)]=std::max(0.f,now.pitches[k]-baseline);
        }
    }
    return result;
}

bool readSound(juce::AudioFormatManager& manager,const juce::File& file,Detail& detail,
               Signature* compact,std::vector<float>* waveform=nullptr)
{
    const auto bytes=file.getSize();
    if(bytes<=0 || bytes>12*1024*1024)return false;
    std::unique_ptr<juce::AudioFormatReader> reader(manager.createReaderFor(file));
    if(!reader || reader->numChannels<1 || reader->numChannels>2 || reader->lengthInSamples<8 ||
       !(reader->sampleRate>=8000. && reader->sampleRate<=192000.))return false;
    const auto inputRate=reader->sampleRate;
    const auto count=int(std::ceil(inputRate*.28));
    const int margin=std::max(128,int(std::ceil(.01*inputRate)));
    juce::AudioBuffer<float> data(2,count+2*margin);
    data.clear();
    if(!reader->read(&data,margin,count,0,true,true))return false;
    Signal signal(.28,inputRate,reader->numChannels>1);
    const auto* l=data.getReadPointer(0,margin);
    signal.append(l,reader->numChannels>1?data.getReadPointer(1,margin):l,0,int(signal.mid.size()));
    if(waveform)
    {
        *waveform=std::move(signal.mid);
        return std::all_of(waveform->begin(),waveform->end(),[](float x){return std::isfinite(x) && std::abs(x)<100.f;});
    }
    const auto frames=measure(signal);
    auto values=capture(frames,0,mixBands);
    auto peak=*std::max_element(values.begin(),values.end());
    if(!(peak>.000004f && peak<100.f))return false;
    for(size_t i=0;i<size;++i)
    {
        const auto x=values[i]/peak;
        if(!std::isfinite(x))return false;
        (*compact)[i]=std::uint8_t(255.f*std::sqrt(std::clamp(x,0.f,1.f))+.5f);
    }
    if(!std::all_of(signal.mid.begin(),signal.mid.end(),[](float x){return std::isfinite(x) && std::abs(x)<100.f;}))
        return false;
    detail.sample(signal.mid,attackOffset(signal.mid));
    detail.pack(*compact);
    return true;
}

juce::File cache(const Catalogue& library)
{
    return library.root.getChildFile("PadResponses.mtg");
}
Table load(const Catalogue& library)
{
    const auto file=cache(library);
    constexpr auto bytes=64+int(sizeof(Signature));
    if(file.getSize()<8 || file.getSize()>8+23*4095*bytes)return {};
    juce::MemoryBlock data;
    if(!file.loadFileAsData(data))return {};
    juce::MemoryInputStream stream(data,false);
    if(stream.readInt()!=mark)return {};
    const auto n=stream.readInt();
    if(n<0 || n>23*4095 || data.getSize()!=size_t(8+n*bytes))return {};
    Table table;
    for(int i=0;i<n;++i)
    {
        char name[65]{};
        Signature stamp{};
        if(stream.read(name,64)!=64 || stream.read(stamp.data(),int(stamp.size()))!=int(stamp.size()))return {};
        if(!std::all_of(name,name+64,[](char c){return (c>='a' && c<='f') || (c>='0' && c<='9');}))return {};
        // Only catalogue entries are ever used to construct filenames.
        table.emplace(juce::String::fromUTF8(name,64),stamp);
    }
    return table;
}
void measureSlots(const Catalogue& library,Table& table,const Report& report)
{
    juce::AudioFormatManager manager;
    manager.registerBasicFormats();
    auto detail=std::make_unique<Detail>();
    size_t i=0;
    for(const auto& entry:library.entries)
    {
        if(report && !(i%128))report(double(i)/library.entries.size());
        ++i;
        if(table.count(entry.digest))continue;
        Signature stamp{};
        if(readSound(manager,library.audio(entry),*detail,&stamp))
            table.emplace(entry.digest,stamp);
    }
}
} // namespace

Result index(const Report& report)
{
    Catalogue library;
    if(library.entries.empty())throw std::runtime_error("Import one-shots into the Mutagen pad library first.");
    Table table;
    measureSlots(library,table,report);
    if(table.empty())throw std::runtime_error("No playable hits were found in the pad library.");
    juce::TemporaryFile temp(cache(library));
    {
        juce::FileOutputStream out(temp.getFile());
        if(!out.openedOk())throw std::runtime_error("Cannot open the pad fingerprint file for writing.");
        bool ok=out.writeInt(mark) && out.writeInt(int(table.size()));
        for(const auto& [name,row]:table)
            ok=ok && out.write(name.toRawUTF8(),64) && out.write(row.data(),row.size());
        out.flush();
        if(!ok || out.getStatus().failed())throw std::runtime_error("Cannot write pad fingerprints.");
    }
    if(!temp.overwriteTargetFileWithTemporary())throw std::runtime_error("Cannot update the pad fingerprint file.");
    int skipped=0;
    for(const auto& row:library.entries)skipped+=!table.count(row.digest);
    if(report)report(1.);
    return {int(library.entries.size()),int(table.size()),skipped};
}
} // namespace aims::rebuild::personal

namespace aims::rebuild::personal
{
namespace
{
struct Target
{
    int pad=0,available=0;
    Features unit{},weights{};
    bool active=false;

    void measureAttacks(const std::vector<int>& attacks,const Analysis& audio)
    {
        available=std::clamp(audio.availableBands,0,mixBands);
        if(attacks.empty() || available<1 || audio.spectrum.empty())return;
        const bool kick=pad<=1;
        const bool upper=pad>=6 && pad<=10;
        const bool tom=pad>=13 && pad<=17;
        const int lower=kick?0:upper?10:tom?2:4;
        const int limit=kick?12:available;
        for(int j=0;j<steps;++j)
            for(int k=lower;k<std::min(limit,available);++k)
                weights[size_t(j*mixBands+k)]=j<3?1.f:j<5?.85f:.6f;
        if(kick || tom)
            std::fill(weights.begin()+steps*mixBands,weights.end(),kick?.8f:.37f);

        // Ignore a long tail from a previous hit and suppress competing
        // drums by taking a low quantile across repeated attacks.
        std::vector<Features> observations;
        for(size_t i=0;i<attacks.size();i+=std::max(size_t(1),attacks.size()/40))
        {
            const int at=attacks[i];
            if(at<0 || at>=int(audio.spectrum.size()))continue;
            auto x=capture(audio.spectrum,at,available);
            float power=0;
            for(size_t k=0;k<size;++k)power+=weights[k]*x[k]*x[k];
            if(power<1.e-10f)continue;
            const auto norm=1.f/std::sqrt(power);
            for(auto& value:x)value*=norm;
            observations.push_back(x);
        }
        if(observations.empty())return;
        const auto index=(observations.size()-1)*3/8;
        std::vector<float> temp(observations.size());
        float norm=0;
        for(size_t k=0;k<size;++k)
        {
            if(!weights[k])continue;
            for(size_t i=0;i<temp.size();++i)temp[i]=observations[i][k];
            std::nth_element(temp.begin(),temp.begin()+std::ptrdiff_t(index),temp.end());
            unit[k]=temp[index];
            norm+=weights[k]*unit[k]*unit[k];
        }
        if(norm<.00001f)return;
        for(size_t k=0;k<size;++k)unit[k]*=weights[k]/std::sqrt(norm);
        active=true;
    }

    float similarity(const Signature& data,int shift) const
    {
        const auto speed=std::exp2(shift/12.f);
        auto interpolate=[&](size_t offset,int bins,float band,int a,int b,float amount)
        {
            const int low=std::clamp(int(std::floor(band)),0,bins-1);
            const float u=std::clamp(band-low,0.f,1.f);
            auto sample=[&](int t)
            {
                const auto start=offset+size_t(t*bins);
                const auto x=float(data[start+size_t(low)]),y=float(data[start+size_t(std::min(low+1,bins-1))]);
                return x*x+u*(y*y-x*x);
            };
            const auto before=sample(a);
            return before+(sample(b)-before)*amount;
        };
        float xy=0,yy=0;
        for(int j=0;j<steps;++j)
        {
            const auto pos=times[j]*speed;
            int a=0;
            while(a+1<steps && pos>times[a+1])++a;
            const int b=std::min(steps-1,a+1);
            const auto f=std::clamp((pos-times[a])/std::max(1,times[b]-times[a]),0.f,1.f);
            for(int k=0;k<available;++k)
            {
                const auto i=size_t(j*mixBands+k);
                if(!weights[i])continue;
                const float v=shift?interpolate(0,mixBands,k-shift/6.f,a,b,f):float(data[i])*data[i];
                xy+=unit[i]*v;
                yy+=weights[i]*v*v;
            }
            if(j>=starts || !weights[steps*mixBands])continue;
            for(int k=0;k<lowBins;++k)
            {
                const auto i=size_t(steps*mixBands+j*lowBins+k);
                const float v=shift?interpolate(steps*mixBands,lowBins,float(k-shift),std::min(a,starts-1),
                                                std::min(b,starts-1),f):float(data[i])*data[i];
                xy+=unit[i]*v;
                yy+=weights[i]*v*v;
            }
        }
        return xy/std::sqrt(yy+1.e-7f)-.0035f*std::abs(shift);
    }
};
} // namespace

Recommendation candidates(const Line& part,int program,const Analysis& audio,const Report& report)
{
    Recommendation out{};
    if(!part.drums || programFamily(program)!=pads)return out;
    Catalogue library;
    if(library.entries.empty())return out;
    auto table=load(library);
    // Small libraries work immediately. Avoid unexpectedly opening tens
    // of thousands of WAVs during a normal project import or dry run.
    if(library.entries.size()<=384)measureSlots(library,table,report);
    if(table.empty())return out;
    std::array<std::vector<int>,23> attacks;
    for(const auto& note:part.notes)
    {
        const auto k=size_t(triggerKey(note,program,true)-36);
        if(k<attacks.size())attacks[k].push_back((note.start+10)/20);
    }
    std::array<Target,23> profiles{};
    for(size_t i=0;i<profiles.size();++i)
    {
        profiles[i].pad=int(i);
        profiles[i].measureAttacks(attacks[i],audio);
    }
    for(const auto& e:library.entries)
    {
        const auto k=size_t(e.key-36);
        const auto& target=profiles[k];
        if(!target.active)continue;
        const auto data=table.find(e.digest);
        if(data==table.end())continue;
        auto& best=out[k];
        Match match{e.slot,target.similarity(data->second,0),0};
        if(match.fit<.47f || match.fit<best.back().fit-.21f)continue;
        for(auto shift:{-3,-2,-1,1,2,3})
        {
            const auto score=target.similarity(data->second,shift);
            if(score>match.fit)match={e.slot,score,float(shift)};
        }
        if(match.fit<=std::max(.64f,best.back().fit) || !library.audio(e).existsAsFile())continue;
        for(auto& item:best)
            if(match.fit>item.fit)std::swap(match,item);
    }
    return out;
}
} // namespace aims::rebuild::personal

namespace aims::rebuild::personal
{
namespace
{
struct Pick
{
    const Entry* entry=nullptr;
    float strength=0,highest=0;
    int attacks=0;
};
struct Attack
{
    std::array<float,detailBins> query{};
    std::array<std::array<Pick,4>,std::size(regions)> nearest{};
};
float product(const float* x,const float* y,int n)
{
    float parts[8]{};
    int i=0;
    for(;i+7<n;i+=8)
        for(int j=0;j<8;++j)parts[j]+=x[i+j]*y[i+j];
    auto sum=std::accumulate(std::begin(parts),std::end(parts),0.f);
    for(;i<n;++i)sum+=x[i]*y[i];
    return sum;
}

std::vector<Pick> nominate(const Catalogue& library,const Table& table,const Line& part,
                           const std::vector<float>& mono,const Report& report,
                           const std::array<bool,23>& occupied={})
{
    std::vector<int> starts;
    for(const auto& n:part.notes)
    {
        if(n.start<0 || n.start*.001*rate>=mono.size())continue;
        if(starts.empty() || n.start-starts.back()>=40)starts.push_back(n.start);
    }
    if(starts.empty())return {};
    auto detail=std::make_unique<Detail>();
    const auto n=std::min(starts.size(),size_t(48));
    const auto slow=std::min(starts.size(),size_t(16));
    std::vector<Attack> pending(n+slow);
    for(size_t i=0;i<n+slow;++i)
    {
        // A swell or a second instrument can hide the first cycle of
        // the attack. The waveform verifier will locate sample zero.
        const int at=i<n?starts[i*starts.size()/n]:starts[(i-n)*starts.size()/slow]-37;
        detail->sample(mono,at*(rate/1000));
        pending[i].query=detail->unit;
    }
    std::map<const Signature*,const Entry*> unique;
    for(auto& e:library.entries)
    {
        if(occupied[size_t(e.key-36)])continue;
        const auto found=table.find(e.digest);
        if(found==table.end())continue;
        auto [pos,added]=unique.emplace(&found->second,&e);
        // Some personal catalogues share one list between the snare
        // and clap pads. Reserve the main key of each before the extras.
        if(!added && e.key==40 && pos->second->key==39)pos->second=&e;
    }
    size_t position=0;
    for(const auto& [data,e]:unique)
    {
        if(report && position%512==0)report(double(position)/unique.size());
        ++position;
        int first=0,region=0;
        for(const auto& [lo,end]:regions)
        {
            const int bins=end-lo;
            float power=0.f;
            for(int b=0;b<bins;++b)
            {
                const auto value=float((*data)[size+size_t(first+b)])-128.f;
                power+=value*value;
                detail->unit[size_t(b)]=value;
            }
            const float gain=1.f/std::sqrt(power+1.e-7f);
            for(auto& attack:pending)
            {
                const auto sim=gain*product(attack.query.data()+first,detail->unit.data(),bins);
                auto& top=attack.nearest[size_t(region)];
                if(sim<(region?.31f:.53f) || sim<=top.back().highest)continue;
                Pick cand{e,0,sim,1};
                for(auto& q:top)
                    if(cand.highest>q.highest)std::swap(cand,q);
            }
            first+=bins;
            ++region;
        }
    }
    std::map<const Entry*,Pick> score;
    for(auto& attack:pending)
    {
        std::map<const Entry*,float> peak;
        for(auto& row:attack.nearest)
            for(const auto& p:row)
                if(p.entry)peak[p.entry]=std::max(peak[p.entry],p.highest);
        for(auto [entry,confidence]:peak)
        {
            auto& s=score[entry];
            s.entry=entry;
            s.highest=std::max(s.highest,confidence);
            s.strength+=confidence*confidence;
            ++s.attacks;
        }
    }
    std::vector<Pick> out;
    for(const auto& [key,pick]:score)
        if(pick.highest>.69f || (pick.attacks>=2 && pick.highest>.42f) ||
           (pick.attacks>=4 && pick.highest>.33f))
            out.push_back(pick);
    std::stable_sort(out.begin(),out.end(),[](const auto& a,const auto& b){
        return a.highest+.24f*std::sqrt(a.strength)>b.highest+.24f*std::sqrt(b.strength);
    });
    if(out.size()>24)out.resize(24);
    return out;
}

struct Correlation
{
    // Use overlap-save so checking a candidate costs approximately the
    // same per second for a short beat and a half-hour recording.
    static constexpr int fftSize=4096,span=1600,chunk=fftSize-span;
    using Block=std::array<float,fftSize*2>;
    juce::dsp::FFT fft{12};
    Block work{},reference{},slope{};
    std::array<float,chunk> correlation{},level{},edge{};
    float norm=0,dNorm=0;
    struct Phase
    {
        std::vector<float> wave;
        float norm=0,slope=0;
    };
    std::array<Phase,9> phases;
    int active=span,offset=0;

    void prepare(const std::vector<float>& audio)
    {
        offset=attackOffset(audio)?rate/25:0;
        reference.fill(0);
        slope.fill(0);
        norm=dNorm=0;
        for(int j=0;j<span;++j)
        {
            const float x=audio[size_t(offset+j)],d=audio[size_t(offset+j+1)]-x;
            reference[size_t(j)]=x;
            slope[size_t(j)]=d;
            norm+=x*x;
            dNorm+=d*d;
        }
        fft.performRealOnlyForwardTransform(reference.data(),true);
        fft.performRealOnlyForwardTransform(slope.data(),true);
        active=span;
        float tail=0;
        while(active>456 && tail<.004f*norm)
        {
            const auto x=audio[size_t(offset+active-1)];
            tail+=x*x;
            --active;
        }
        active=std::min(active+128,span);
        for(size_t p=0;p<phases.size();++p)
        {
            auto& item=phases[p];
            item.wave.assign(audio.size(),0.f);
            item.norm=item.slope=0.f;
            const float fraction=(float(p)-4.f)*.125f;
            if(p==4)item.wave=audio;
            else
            {
                for(int j=-10;j<=10;++j)
                {
                    const float phi=juce::MathConstants<float>::pi*(j-fraction);
                    const float coeff=(std::sin(phi)/phi)*(.5f+.5f*std::cos(phi/11.f));
                    const int stop=int(audio.size())-std::max(0,j);
                    for(int t=std::max(0,-j);t<stop;++t)
                        item.wave[size_t(t)]+=audio[size_t(t+j)]*coeff;
                }
            }
            for(int t=0;t<active;++t)
            {
                const float x=item.wave[size_t(offset+t)],d=item.wave[size_t(offset+t+1)]-x;
                item.norm+=x*x;
                item.slope+=d*d;
            }
        }
    }

    void run(const std::vector<float>& y,int start,bool gradient)
    {
        const auto& shape=gradient?slope:reference;
        const float power=gradient?dNorm:norm;
        work.fill(0);
        for(int j=0;j<fftSize && start+j<int(y.size());++j)
        {
            float x=y[size_t(start+j)];
            if(gradient)x=start+j+1<int(y.size())?y[size_t(start+j+1)]-x:0.f;
            work[size_t(j)]=x;
        }
        std::array<double,fftSize+1> sum{};
        for(size_t i=0;i<fftSize;++i)sum[i+1]=sum[i]+double(work[i])*work[i];
        fft.performRealOnlyForwardTransform(work.data(),true);
        for(size_t i=0;i<=fftSize;i+=2)
        {
            const auto a=work[i],b=work[i+1];
            work[i]=a*shape[i]+b*shape[i+1];
            work[i+1]=b*shape[i]-a*shape[i+1];
        }
        fft.performRealOnlyInverseTransform(work.data());
        for(size_t j=0;j<chunk;++j)
        {
            const auto energy=std::max(0.,sum[j+span]-sum[j]);
            const auto similarity=float(work[j]/std::sqrt(energy*power+1.e-10));
            if(gradient)edge[j]=similarity;
            else
            {
                correlation[j]=similarity;
                level[j]=work[j]/std::max(1.e-7f,power);
            }
        }
    }

    struct Event
    {
        int offset=0;
        float score=0,amp=0,direct=0,edge=0;
        int phase=4;
        int gateMs=0;
    };

    std::vector<Event> match(const std::vector<float>& mono,int key,const Report& progress={})
    {
        std::vector<Event> hits;
        if(norm<.00005f || dNorm<1.e-7f)return hits;
        float best=0,loud=0;
        const bool top=key>=42 && key<=46;
        const bool kick=key==36 || key==37;
        for(int start=0;start<int(mono.size());start+=chunk)
        {
            if(progress && (start/chunk)%128==0)progress(double(start)/mono.size());
            run(mono,start,false);
            run(mono,start,true);
            for(int j=0;j<chunk && start+j<int(mono.size());++j)
            {
                const size_t k=size_t(j);
                const auto a=correlation[k],b=edge[k];
                const auto value=kick?.78f*a+.22f*b:top?.30f*a+.70f*b:.5f*(a+b);
                if(a<.026f || (b<.025f && (!offset || a<.50f)) ||
                   value<(top?.16f:.22f) || level[k]<.00004f)continue;
                const Event e{start+j,value,level[k],a,b};
                if(hits.empty() || e.offset-hits.back().offset>=rate*(offset?103:36)/1000)hits.push_back(e);
                else if(hits.back().score<value)hits.back()=e;
                best=std::max(best,value);
                loud=std::max(loud,e.amp);
            }
        }
        if(best<(kick?.47f:.27f))return {};
        best=loud=0;
        // Position the attack between analysis samples. The wrong
        // fractional delay can halve a perfectly matching cymbal's gain.
        for(auto& h:hits)
        {
            if(h.offset+active+1<int(mono.size()))
            {
                const auto y=mono.data()+h.offset;
                float normY=0,slopeY=0;
                for(int j=0;j<active;++j)
                {
                    normY+=y[j]*y[j];
                    const float d=y[j+1]-y[j];
                    slopeY+=d*d;
                }
                h.score=0;
                for(size_t p=0;p<phases.size();++p)
                {
                    const auto& phase=phases[p];
                    const auto x=phase.wave.data()+offset;
                    float dot=0,diff=0;
                    for(int j=0;j<active;++j)
                    {
                        dot+=x[j]*y[j];
                        diff+=(x[j+1]-x[j])*(y[j+1]-y[j]);
                    }
                    const float a=dot/std::sqrt(normY*phase.norm+1.e-10f);
                    const float b=diff/std::sqrt(slopeY*phase.slope+1.e-10f);
                    const float value=kick?.78f*a+.22f*b:top?.30f*a+.70f*b:.5f*(a+b);
                    if(value>h.score && a>0 && (b>0 || offset))
                        h={h.offset,value,dot/(phase.norm+1.e-9f),a,b,int(p)};
                }
            }
            best=std::max(best,h.score);
            loud=std::max(loud,h.amp);
        }
        const auto cutoff=std::max(kick?.41f:top?.22f:.25f,best*(offset?.56f:top?.29f:.38f));
        std::erase_if(hits,[&](const auto& e){return e.offset<offset || e.score<cutoff || e.amp<loud*.045f ||
            (e.edge<(kick?.066f:.15f) && e.direct<(offset?.54f:.85f));});
        // A long, periodic sample often matches a quiet echo of itself
        // within its own waveform. Keep a fresh attack when it is strong.
        int last=-rate;
        float preceding=0;
        std::erase_if(hits,[&](const auto& e){
            if(e.offset-last<rate*18/100 && e.score<preceding*.67f && e.amp<loud*.45f)return true;
            last=e.offset;
            preceding=e.score;
            return false;
        });
        if(hits.size()<3 && best<.74f)return {};
        for(auto& e:hits)e.offset-=offset;
        return hits;
    }
};

using Hits=std::vector<Correlation::Event>;
struct Voice
{
    const Entry* entry=nullptr;
    std::vector<float> wave;
    Hits events;
    float score=0;
    bool secure=false;
};

// For long material search a spread of observed passages. Only verified
// sounds are correlated with the entire recording. The edits below apply
// to a private scratch signal, never to audio written to the project.
struct Excerpt
{
    std::vector<float> mono;
    Line guide;
    void sample(const std::vector<float>& audio,const Line& part)
    {
        if(audio.size()<=size_t(rate*15))
        {
            mono=audio;
            guide.notes=part.notes;
            return;
        }
        int previous=0;
        constexpr int sections=9,length=rate*3/2;
        for(int i=0;i<sections;++i)
        {
            const auto index=part.notes.size()*(2*i+1)/(2*sections);
            const auto centre=part.notes[index].start*(rate/1000);
            const auto start=std::max(previous,std::clamp(centre-length/2,0,int(audio.size())-length));
            const auto end=std::min(int(audio.size()),start+length);
            if(end-start<rate/4)continue;
            const int shift=(int(mono.size())-start)/(rate/1000);
            for(const auto& e:part.notes)
            {
                if(e.start<start/(rate/1000) || e.start>=(end-1600)/(rate/1000))continue;
                Played n;
                n.start=e.start+shift;
                guide.notes.push_back(n);
            }
            mono.insert(mono.end(),audio.begin()+start,audio.begin()+end);
            mono.resize(mono.size()+rate/8,0.f);
            previous=end;
        }
    }
};

// Personal VEC pads begin their release at note-off. An 80 ms note can
// make a long kick sound completely different. Estimate that time and
// the velocity together using VEC's default 200 ms release contour.
struct Gate
{
    static constexpr int bin=rate/250,frames=70;
    std::array<float,frames> tail{};
    Gate()
    {
        const float floor=std::exp(-4.f);
        for(size_t i=0;i<tail.size();++i)
            tail[i]=std::max(0.f,(std::exp(-.08f*(float(i)+.5f))-floor)/(1.f-floor));
    }
    float at(int t,int held) const
    {
        return t<held?1.f:tail[size_t(t-held)];
    }
    void measure(const float* x,const float* residual,int n,Correlation::Event& hit) const
    {
        std::array<float,frames> power{},cross{};
        const int stop=std::min(n,bin*frames);
        float sum=0;
        for(int j=0;j<stop;++j)
        {
            power[size_t(j/bin)]+=x[j]*x[j];
            cross[size_t(j/bin)]+=residual[j]*x[j];
            sum+=x[j]*x[j];
        }
        if(sum<1.e-7f)return;
        float best=0,level=hit.amp;
        int hold=frames;
        for(int k=frames;k>=4;--k)
        {
            float a=0,b=0;
            for(int j=0;j<frames;++j)
            {
                const float e=at(j,k);
                a+=power[size_t(j)]*e*e;
                b+=cross[size_t(j)]*e;
            }
            if(a<.006f*sum || b<=0)continue;
            const float gain=b/a;
            if(gain>hit.amp*2.4f || gain<hit.amp*.47f)continue;
            // Avoid turning a small mismatch with another simultaneous
            // instrument into a spurious staccato articulation.
            const float fit=b*gain*(k==frames?1.008f:1.f);
            if(fit>best){best=fit;hold=k;level=gain;}
        }
        if(!best)return;
        hit.amp=level;
        hit.gateMs=hold*4;
    }
};

// Remove only the portion supported by the signal. Short local envelopes
// prevent a gated or choked sample from writing a negative copy of its tail.
void subtract(std::vector<float>& residual,const Correlation& engine,Hits& hits)
{
    const Gate gate;
    for(auto& hit:hits)
    {
        const auto& sample=engine.phases[size_t(hit.phase)].wave;
        const int start=hit.offset;
        const int n=std::min({int(sample.size()),int(residual.size())-start,Gate::bin*Gate::frames});
        gate.measure(sample.data(),residual.data()+start,n,hit);
        const int held=hit.gateMs?hit.gateMs/4:Gate::frames;
        for(int i=0;i<n;i+=384)
        {
            const auto end=std::min(i+384,n);
            float power=0,cross=0;
            for(int j=i;j<end;++j)
            {
                const float x=hit.amp*sample[size_t(j)]*gate.at(j/Gate::bin,held);
                power+=x*x;
                cross+=residual[size_t(start+j)]*x;
            }
            const float ratio=std::clamp(cross/(power+1.e-9f),0.f,1.05f);
            for(int j=i;j<end;++j)
                residual[size_t(start+j)]-=ratio*hit.amp*sample[size_t(j)]*gate.at(j/Gate::bin,held)*
                                            std::min(1.f,float(n-j)/288.f);
        }
    }
}

// A spectral resemblance alone is particularly misleading with bass
// drums. Require the phase and high-frequency edge of an actual take too.
Voice confirm(Correlation& engine,const Pick& candidate,std::vector<float> wave,
              const std::vector<float>& residual)
{
    engine.prepare(wave);
    auto hits=engine.match(residual,candidate.entry->key);
    if(hits.empty())return {};
    std::array<float,4> strongest{};
    int reliable=0;
    for(const auto& e:hits)
    {
        if(e.score>.76f && e.edge>.38f)++reliable;
        float strength=e.score;
        for(auto& x:strongest)
            if(strength>x)std::swap(strength,x);
    }
    const auto best=strongest.front(),detail=candidate.highest;
    const auto typical=std::accumulate(strongest.begin(),strongest.end(),0.f)/
                       std::min(hits.size(),strongest.size());
    const bool secure=(detail>.77f && best>.82f && reliable>=2) ||
                      (detail>.92f && best>.91f && reliable>=1);
    if(!secure && !(detail>.67f && best>.53f && typical>.46f && candidate.attacks>=2) &&
       !(detail>.90f && typical>.36f && candidate.attacks>=4) &&
       !(detail>.40f && best>.64f && typical>.51f && candidate.attacks>=2))return {};
    const float score=.46f*detail+.33f*best+.21f*typical;
    return {candidate.entry,std::move(wave),std::move(hits),score,secure};
}
} // namespace

Line identify(const Signal& pcm,const Line& part,const Report& report)
{
    if(part.notes.empty() || pcm.mid.size()<800)return {};
    if(!part.drums)
    {
        // One repeating pitched kick can be mistaken for a monophonic
        // bass. Permit a challenge only for a single repeated pitch.
        if(part.notes.size()<3 || std::any_of(part.notes.begin(),part.notes.end(),[&](const auto& n){
                return n.key!=part.notes.front().key || n.end-n.start>750;
            }))return {};
    }
    const Catalogue library;
    if(library.entries.empty())return {};
    auto table=load(library);
    if(library.entries.size()<=384)measureSlots(library,table,{});
    if(table.empty())return {};
    Excerpt passage;
    passage.sample(pcm.mid,part);
    auto detail=std::make_unique<Detail>();
    auto engine=std::make_unique<Correlation>();
    juce::AudioFormatManager manager;
    manager.registerBasicFormats();
    std::vector<Voice> kit;
    std::array<bool,std::size(controls)> taken{};
    auto energy=[](const std::vector<float>& x){return std::inner_product(x.begin(),x.end(),x.begin(),0.0);};
    const double initial=energy(passage.mono);
    if(initial<=1.e-10)return {};
    for(int pass=0;pass<4 && kit.size()<10;++pass)
    {
        const auto picks=nominate(library,table,passage.guide,passage.mono,[&](double x){
            if(report)report((pass+.25*x)*.15);
        },taken);
        std::vector<Voice> found;
        bool recognised=false;
        for(size_t i=0;i<picks.size();++i)
        {
            if(report)report((pass+.25+.75*i/picks.size())*.15);
            const auto& pick=picks[i];
            const auto& e=*pick.entry;
            if(taken[size_t(e.key-36)] || pick.highest<(pass==0?.67f:.40f))continue;
            if(std::any_of(kit.begin(),kit.end(),[&](const auto& v){return v.entry->digest==e.digest;}))continue;
            std::vector<float> wave;
            if(!readSound(manager,library.audio(e),*detail,nullptr,&wave))continue;
            auto proposed=confirm(*engine,pick,std::move(wave),passage.mono);
            if(!proposed.entry)continue;
            recognised|=proposed.secure;
            found.push_back(std::move(proposed));
        }
        if(kit.empty() && !recognised)return {};
        if(found.empty())break;
        std::stable_sort(found.begin(),found.end(),[](const Voice& a,const Voice& b){return a.score>b.score;});
        bool changed=false;
        for(auto& v:found)
        {
            if(kit.size()>=10)break;
            const auto slot=size_t(v.entry->key-36);
            if(taken[slot] || v.score<(pass==0?.81f:.69f) || (kit.empty() && !v.secure))continue;
            // Recheck after removing stronger hits. Two similar samples
            // can be close in the catalogue but cannot explain one hit twice.
            engine->prepare(v.wave);
            if(changed)
            {
                v.events=engine->match(passage.mono,v.entry->key);
                if(v.events.empty() || std::none_of(v.events.begin(),v.events.end(),
                        [](const auto& h){return h.score>.49f && h.edge>.19f;}))continue;
            }
            auto scratch=passage.mono;
            subtract(scratch,*engine,v.events);
            if((energy(passage.mono)-energy(scratch))<.0004*initial)continue;
            passage.mono.swap(scratch);
            changed=taken[slot]=true;
            kit.push_back(std::move(v));
        }
        if(!changed || energy(passage.mono)<.003*initial)break;
    }
    if(kit.empty())return {};
    // Remeasure the performances on the complete timeline. A single
    // linear velocity scale preserves level differences between pads.
    auto residual=pcm.mid;
    std::vector<float> peaks;
    for(size_t j=0;j<kit.size();++j)
    {
        auto& v=kit[j];
        engine->prepare(v.wave);
        v.events=engine->match(residual,v.entry->key,[&](double p){
            if(report)report(.6+.4*(j+p)/kit.size());
        });
        subtract(residual,*engine,v.events);
        for(auto& h:v.events)peaks.push_back(h.amp);
    }
    if(peaks.empty())return {};
    const auto p=peaks.begin()+std::ptrdiff_t((peaks.size()-1)*99/100);
    std::nth_element(peaks.begin(),p,peaks.end());
    const float scale=120.f/std::max(1.e-5f,*p);
    Line out;
    out.drums=true;
    out.family=pads;
    out.program=186;
    out.stem=part.stem;
    out.confidence=std::min(1.f,kit.front().score);
    out.waveformFit=float(std::clamp(1.-energy(residual)/std::max(1.e-9,energy(pcm.mid)),0.,1.));
    if(!part.drums && out.waveformFit<.89f)return {};
    out.choices.push_back({out.program,out.confidence});
    out.variant="Matched library hits";
    out.voicing["Drum Kit"]=90.f;
    constexpr int kinds[]{0,0,2,2,3,1,4,5,10,9,13,14,11,6,6,7,8,8,15,15,15,15,15};
    for(auto& v:kit)
    {
        if(v.events.empty())continue;
        const int key=v.entry->key;
        const auto slot=size_t(key-36);
        const std::string control=controls[slot];
        out.voicing[control+" Library"]=100.f*v.entry->slot/4095.f;
        out.voicing[control+" Tune"]=50.f;
        for(const auto& h:v.events)
        {
            Played n;
            n.key=kinds[slot];
            n.padKey=key;
            n.padProgram=out.program;
            n.start=(h.offset+rate/2000)/(rate/1000);
            n.end=n.start+(h.gateMs>0?h.gateMs:key==43?165:key==45?370:85);
            n.velocity=std::clamp(std::round(h.amp*scale),6.f,127.f);
            n.confidence=std::clamp(h.score,0.f,1.f);
            out.notes.push_back(n);
        }
    }
    std::stable_sort(out.notes.begin(),out.notes.end(),[](const auto& a,const auto& b){return a.start<b.start;});
    std::array<int,23> next{};
    for(auto it=out.notes.rbegin();it!=out.notes.rend();++it)
    {
        auto& end=next[size_t(it->padKey-36)];
        if(end>it->start)it->end=std::min(it->end,end-1);
        end=it->start;
    }
    if(report)report(1.);
    return out;
}
} // namespace aims::rebuild::personal
