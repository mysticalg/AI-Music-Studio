#include "PerformanceAnalysis.h"
#include "AnalysisKernels.h"
#include "PerformanceWeights.h"
#include "DryWeights.h"
#include "TimbreWeights.h"
#include "OrchestralWeights.h"
#include "PatchWeights.h"
#include "ColourWeights.h"
#include "SourceWeights.h"
#include "FocusWeights.h"
#include "EnsembleWeights.h"
#include "RhythmWeights.h"
#include "MutagenStemWorker.h"
#include "KeyboardMatch.h"
#include "StereoPositions.h"
#include "SpatialListening.h"

#include <juce_dsp/juce_dsp.h>
#include <algorithm>
#include <complex>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace aims::rebuild::performance
{
const ProbeBook& keyboard()
{
    static const auto prepared=[]{
        juce::MemoryInputStream packed(MutagenStemWorker::Keyboard_mtg,MutagenStemWorker::Keyboard_mtgSize,false);
        juce::GZIPDecompressorInputStream in(packed);
        if(in.readInt()!=0x3144424b)return ProbeBook{};
        const auto count=in.readInt();
        if(count<=0 || count>2048)return ProbeBook{};
        ProbeBook result(static_cast<size_t>(count));
        for(auto& candidates:result)
        {
            const auto n=in.readInt();
            if(n<0 || n>1024)return ProbeBook{};
            candidates.resize(size_t(n));
            for(auto& note:candidates)
            {
                note.key=int(in.readByte());
                std::array<std::uint8_t,108> bytes;
                if(in.read(bytes.data(),int(bytes.size()))!=int(bytes.size()))return ProbeBook{};
                std::copy(bytes.begin(),bytes.end(),note.response.begin());
                const float scale=1.f/std::max(1.f,keyboardFit::length(note.response));
                for(float& x:note.response)x*=scale;
            }
        }
        return result;
    }();
    return prepared;
}

std::vector<float> comparePrograms(const Analysis& track)
{
    return keyboardFit::score(track,keyboard());
}

Articulation articulation(int program)
{
    // The temporal dictionary is compressed per preset. Decode only the
    // relevant keyboard, off the audio thread and once per performance.
    juce::MemoryInputStream data(MutagenStemWorker::Articulation_mtg,MutagenStemWorker::Articulation_mtgSize,false);
    if(data.readInt()!=0x31545241)return {};
    const int programs=data.readInt();
    if(program<0 || program>=programs || data.readInt()!=responseSteps)return {};
    Articulation result;
    for(auto& t:result.offsets)t=data.readByte();
    for(int p=0;p<=program;++p)
    {
        const int length=data.readInt();
        if(length<0 || length>data.getNumBytesRemaining())return {};
        if(p<program){data.skipNextBytes(length);continue;}
        if(!length)return {};
        juce::MemoryInputStream stream(static_cast<const char*>(data.getData())+data.getPosition(),size_t(length),false);
        juce::GZIPDecompressorInputStream input(stream);
        for(int i=0;i<256 && !input.isExhausted();++i)
        {
            KeyResponse note;
            note.key=int(input.readByte());
            if(!note.key)break;
            note.velocity=int(input.readByte());
            if(input.read(&note.magnitudes,int(sizeof note.magnitudes))!=int(sizeof note.magnitudes))return {};
            result.keys.push_back(std::move(note));
        }
    }
    return result;
}

namespace
{
constexpr double pi = juce::MathConstants<double>::pi;
constexpr int phasesCount = 256;
constexpr int bins = 108;
constexpr int keyOffset = firstKey - 12;
constexpr int windowSize = 4096;
constexpr float epsilon = 1.e-9f;
template <size_t N> using Vec = std::array<float, N>;
using Feature = Vec<9>;
using Hidden = Vec<48>;
using Rhythm = Vec<96>;
using Field = std::array<Hidden, keys>;

float sigmoid(float x)
{
    return 1.f / (1.f + std::exp(std::clamp(-x, -24.f, 24.f)));
}

template <size_t N>
void softmax(Vec<N>& v)
{
    const auto top = *std::max_element(v.begin(), v.end());
    float total = 0;
    for (auto& x : v)
        total += (x = std::exp(std::max(x - top, -28.f)));
    for (auto& x : v)
        x /= total;
}

using kernels::Layer;

template <size_t N>
Vec<N> add(Vec<N> a, const Vec<N>& b)
{
    for (size_t j = 0; j < N; ++j)
        a[j] += b[j];
    return a;
}

template <size_t N, typename Input>
Vec<N * 3> context(const std::vector<Input>& v, int frame, int stride, int key = 0)
{
    Vec<N * 3> window{};
    auto it = window.begin();
    for (int i : {frame - stride, frame, frame + stride})
    {
        if (i >= 0 && i < int(v.size()))
        {
            const auto& row = v[size_t(i)];
            if constexpr (!std::is_same_v<typename Input::value_type,float>)
                std::copy_n(row[size_t(key)].begin(), N, it);
            else
                std::copy_n(row.begin(), N, it);
        }
        it += N;
    }
    return window;
}

struct Frame
{
    std::array<Feature, bins> spectrum{};
    Vec<bins> pan{}, side{}, tuning{},centrePan{};
    float peak = 0;
};

struct PhaseImage
{
    using Bin=std::complex<float>;
    std::array<Bin,bins> mid{},side{},shortMid{},shortSide{};
    Vec<bins> width{},shortPan{},shortWidth{};
    Vec<bins> level{},shortLevel{},inPhase{},quadrature{};
};

struct Bin
{
    int index;
    float amount;
};

// Three time resolutions keep fast plucks separate without losing the
// spacing between low notes. A short maximum across each third-semitone
// bin avoids missing upper harmonics between two FFT bins.
class Window
{
public:
    Window(int order, int samples)
        : fft(order), n(1 << order), width(samples), taper(size_t(width))
    {
        for (int j = 0; j < width; ++j)
            taper[size_t(j)] = float((1. - std::cos(2 * pi * j / (width - 1))) * 2 / width);
        // A given FFT bin always contributes to the same two response
        // bands. Compute their indices once, preserving accumulation order.
        for(int j=1;j<=n/2;++j)
        {
            const auto hz=float(j*rate)/float(n);
            const auto octave=std::log2(hz/31.25f);
            mapping[size_t(j)]={std::clamp(int(std::floor(2*octave)),0,bands-1),
                                std::clamp(int(std::floor(12*octave)),0,95)};
        }
        for (int j = 0; j < bins * 3; ++j)
        {
            const double midi = 12 + (j - 1) / 3.;
            for (int k = 0; k < 5; ++k)
            {
                const auto hz = 440. * std::exp2((midi + (k - 2) * .075 - 69) / 12.);
                const auto at = std::min(n / 2 - .001, hz * n / rate);
                locations[size_t(j)][size_t(k)] = {int(at), float(at - int(at))};
            }
        }
    }

    void scan(const Signal& pcm, int frame, Frame* out, int scale, Response* response,
              PhaseImage* spatial=nullptr)
    {
        const int start = frame * hop - width / 2;
        auto transform = [&](const std::vector<float>& input, auto& data) {
            std::fill_n(data.begin(), n, 0.f);
            const int first = std::max(0, -start), last = std::min(width, int(input.size()) - start);
            for (int j = first; j < last; ++j)
                data[size_t(j)] = input[size_t(start + j)] * taper[size_t(j)];
            fft.performRealOnlyForwardTransform(data.data(), true);
        };
        transform(pcm.mid, mid);
        const bool stereo = !pcm.side.empty();
        if (stereo)
            transform(pcm.side, side);
        for (int j = 0; j <= n / 2; ++j)
        {
            const auto x = size_t(2 * j), y = x + 1;
            const auto m = mid[x] * mid[x] + mid[y] * mid[y];
            const auto s = stereo ? side[x] * side[x] + side[y] * side[y] : 0.f;
            magnitude[size_t(j)] = std::sqrt(m + .55f * s);
            if (response && j > 0)
            {
                const auto [band,pitchBin]=mapping[size_t(j)];
                response->energy[size_t(band)] += m + s;
                response->pitches[size_t(pitchBin)] += m + s;
                response->rms += m;
                response->side += s;
            }
        }
        if (response)
        {
            const auto norm = float(width - 1) / (3.f * float(n));
            for (auto& v : response->energy)
                v = std::sqrt(v * norm);
            for (auto& v : response->pitches)
                v = std::sqrt(v * norm);
            response->rms = std::sqrt(response->rms * norm);
            response->side = std::sqrt(response->side * norm);
        }
        if (!out)
            return;
        for (int j = 0; j < bins * 3; ++j)
        {
            const auto key = size_t(j / 3);
            float best = 0;
            for (auto sample : locations[size_t(j)])
            {
                const auto i = size_t(sample.index);
                best = std::max(best, magnitude[i] + sample.amount * (magnitude[i + 1] - magnitude[i]));
            }
            out->spectrum[key][size_t(3 * scale + j % 3)] = best;
            out->peak = std::max(best, out->peak);
            if(spatial && j%3==1 && scale<2)
            {
                const auto centre=locations[size_t(j)][2];
                const auto bin=size_t(std::clamp(int(std::round(centre.index+centre.amount)),1,n/2-1));
                const auto m=PhaseImage::Bin(mid[2*bin],mid[2*bin+1]);
                const auto s=stereo ? PhaseImage::Bin(side[2*bin],side[2*bin+1]) : PhaseImage::Bin{};
                const float l=std::abs(m+s), r=std::abs(m-s);
                const auto p=(r-l)/(r+l+4.e-5f/width);
                const float w=std::clamp(std::abs(s)/(magnitude[bin]+1.e-8f)-std::abs(p),0.f,1.f);
                if(scale==0)
                {
                    spatial->mid[key]=m;
                    spatial->side[key]=s;
                    spatial->width[key]=w;
                }
                else
                {
                    spatial->shortMid[key]=m;
                    spatial->shortSide[key]=s;
                    spatial->shortPan[key]=std::clamp(p,-.76f,.76f);
                    spatial->shortWidth[key]=w;
                }
            }
            if (j % 3 != 1 || scale != 0)
                continue;
            const auto index = locations[size_t(j)][2];
            const float centre = float(index.index) + index.amount;
            int peak = int(std::round(centre));
            for (int k = std::max(1, int(std::round(centre * .974f))); k <= std::min(n / 2 - 1, int(std::round(centre * 1.026f))); ++k)
                if (magnitude[size_t(k)] > magnitude[size_t(peak)])
                    peak = k;
            peak = std::clamp(peak, 1, n / 2 - 1);
            const auto at = size_t(peak);
            const float lo = std::log(magnitude[at - 1] + epsilon), hi = std::log(magnitude[at + 1] + epsilon);
            const auto delta = std::clamp(.5f * (hi - lo) / std::max(1.e-6f, 2 * std::log(magnitude[at] + epsilon) - lo - hi), -.5f, .5f);
            out->tuning[key] = std::clamp(12 * std::log2((float(peak) + delta) / centre), -.6f, .6f);
            if (stereo)
            {
                auto level = [&](size_t bin,float sign) {
                    const auto re = mid[2 * bin] + sign * side[2 * bin];
                    const auto im = mid[2 * bin + 1] + sign * side[2 * bin + 1];
                    return std::sqrt(re * re + im * im);
                };
                const auto l = level(at,1.f), r = level(at,-1.f);
                const auto centreBin=size_t(std::clamp(int(std::round(centre)),1,n/2-1));
                const auto left=level(centreBin,1.f), right=level(centreBin,-1.f);
                out->centrePan[key]=std::clamp((right-left)/(left+right+4.e-5f/width),-.76f,.76f);
                out->pan[key] = (r - l) / (l + r + epsilon);
                out->side[key] = std::clamp(std::hypot(side[2 * at], side[2 * at + 1]) / (magnitude[at] + epsilon)
                                               - std::abs(out->pan[key]), 0.f, 1.f);
            }
        }
    }
    void directions(StereoPositions& field,float floor) const
    {
        field.observe(mid.data(),side.data(),magnitude.data(),n/2+1,floor);
    }
    void captureColour(ColourFrame& out) const
    {
        // Shared edges with the isolated-instrument calibration. Fine
        // spacing for low partials and approximately log spacing above.
        static const auto edges=[]{
            std::array<int,225> result{};
            for(size_t j=0;j<result.size();++j)
                result[j]=int(std::round(220.*std::expm1(j/224.*std::log1p(8000./220.))*2048./16000.));
            return result;
        }();
        std::array<float,224> values{};
        float peak=0;
        for(size_t j=0;j<values.size();++j)
        {
            const int left=std::max(1,edges[j]);
            const int right=std::max(left+1,edges[j+1]);
            float power=0;
            for(int k=left;k<right;++k)power=std::max(power,magnitude[size_t(k)]);
            values[j]=power;
            peak=std::max(peak,power);
        }
        if(peak<1.e-11f)return;
        out.peak=peak;
        const auto scale=65025.f/peak;
        for(size_t j=0;j<values.size();++j)
            out.levels[j]=std::uint8_t(std::sqrt(values[j]*scale)+.5f);
    }
    void bearings(seats::View& frame) const
    {
        for(size_t i=0;i<bins;++i)
        {
            const auto bin=locations[i*3+1][2];
            const auto k=size_t(std::clamp(bin.index+int(bin.amount>=.5f),1,n/2-1));
            auto& a=frame.notes[i];
            a.level=magnitude[k];
            frame.peak=std::max(frame.peak,a.level);
            const auto x=mid[k*2],y=mid[k*2+1],u=-side[k*2],v=-side[k*2+1];
            const auto scale=2048.f/(x*x+y*y+1.e-15f);
            auto read=[&](float z){return std::round(std::clamp(z*scale,-4096.f,4096.f))/2048.f;};
            a.pan=read(x*u+y*v);
            a.phase=read(x*v-y*u);
        }
        frame.peak=std::max(frame.peak,1.e-8f);
        for(auto& a:frame.notes)
        {
            const auto level=std::round(255.f*std::sqrt(a.level/frame.peak))/255.f;
            a.level=level*level*frame.peak;
        }
    }
    void capture(ImageFrame& out,bool stereo,bool wide) const
    {
        std::array<size_t,bins> where{};
        float peak=0;
        for(size_t i=0;i<bins;++i)
        {
            const auto position=locations[i*3+1][2];
            where[i]=size_t(std::clamp(position.index+int(position.amount>=.5f),1,n/2-1));
            peak=std::max(peak,magnitude[where[i]]);
        }
        (wide?out.longPeak:out.shortPeak)=peak;
        if(peak<1.e-12f)return;
        for(size_t i=0;i<bins;++i)
        {
            auto& p=out.partials[i];
            const auto value=magnitude[where[i]];
            const auto byte=std::uint8_t(255.f*std::sqrt(value/peak)+.5f);
            if(!wide){p.shortLevel=byte;continue;}
            p.longLevel=byte;
            if(!stereo || !byte)continue;
            const auto j=where[i]*2;
            const auto left=std::hypot(mid[j]+side[j],mid[j+1]+side[j+1]);
            const auto right=std::hypot(mid[j]-side[j],mid[j+1]-side[j+1]);
            const auto position=(right-left)/(right+left+1.e-12f);
            const auto width=std::hypot(side[j],side[j+1])/(value+1.e-12f)-std::abs(position);
            p.pan=std::int8_t(std::round(127.f*position));
            p.width=std::uint8_t(255.f*std::clamp(width,0.f,1.f)+.5f);
        }
    }
private:
    juce::dsp::FFT fft;
    int n, width;
    std::vector<float> taper;
    std::array<std::array<Bin, 5>, bins * 3> locations{};
    Vec<windowSize * 2> mid{}, side{};
    std::array<std::pair<int,int>,windowSize/2+1> mapping{};
    Vec<windowSize / 2 + 1> magnitude{};
};

Field encode(const Frame& frame, float reference, Rhythm& drum,bool individual)
{
    using namespace weights;
    static const Layer allEarly(early, earlyUnit),oneEarly(dryWeights::early,dryWeights::earlyUnit);
    static const Layer allEncode(weights::encode, encodeUnit),oneEncode(dryWeights::encode,dryWeights::encodeUnit);
    static const Layer allPitch(pitch, pitchUnit),onePitch(dryWeights::pitch,dryWeights::pitchUnit);
    static const Layer allReduce(reduce, reduceUnit),oneReduce(dryWeights::reduce,dryWeights::reduceUnit);
    const auto& a=individual?oneEarly:allEarly;
    const auto& b=individual?oneEncode:allEncode;
    const auto& c=individual?onePitch:allPitch;
    const auto& d=individual?oneReduce:allReduce;
    static const Layer r(kitIn, kitInUnit);
    std::array<Feature, bins> x;
    Vec<216> drumInput{};
    float level = 0, average = 0;
    for (size_t key = 0; key < x.size(); ++key)
        for (size_t k = 0; k < 9; ++k)
        {
            const float v = .2f * std::log1p(frame.spectrum[key][k] * (144.f / reference));
            x[key][k] = v;
            level = std::max(level, v);
            average += v;
            const auto band = key / 3 * 3 + k / 3;
            drumInput[band] = std::max(drumInput[band], v);
            drumInput[band + 108] += v / 9;
        }
    if(!individual)drum = r(drumInput);
    std::array<Vec<12>, bins> encoding{};
    for (int key = 0; key < bins; ++key)
    {
        Vec<45> neighbours{};
        for (int i = std::max(0, key - 2); i <= std::min(bins - 1, key + 2); ++i)
            std::copy_n(x[size_t(i)].begin(), 9, neighbours.begin() + (i - key + 2) * 9);
        encoding[size_t(key)] = b(a(neighbours));
    }
    Field field{};
    for (int p = 0; p < keys; ++p)
    {
        const int key = p + keyOffset;
        Vec<192> input{};
        auto dest = input.begin();
        for (int semis : {-24,-19,-12,-7,0,7,12,19,24,28,31,34,36,40,48})
        {
            if (key + semis >= 0 && key + semis < bins)
                std::copy_n(encoding[size_t(key + semis)].begin(), 12, dest);
            dest += 12;
        }
        std::copy_n(x[size_t(key)].begin(), 9, dest);
        input[189] = float(p) / (keys - 1);
        input[190] = level;
        input[191] = average / (bins * 9);
        field[size_t(p)] = d(c(input));
    }
    return field;
}

void harmonicContext(Field& field,bool individual)
{
    static const Layer allShare(weights::share,weights::shareUnit),oneShare(dryWeights::share,dryWeights::shareUnit);
    static const Layer allCross(weights::cross,weights::crossUnit),oneCross(dryWeights::cross,dryWeights::crossUnit);
    const auto& share=individual?oneShare:allShare;
    const auto& cross=individual?oneCross:allCross;
    std::array<Vec<8>, keys> reduced{};
    for (size_t k = 0; k < field.size(); ++k)
        reduced[k] = share(field[k]);
    for (int k = 0; k < keys; ++k)
    {
        auto& y = field[size_t(k)];
        Vec<112> input{};
        auto dest = std::copy_n(y.begin(), 48, input.begin());
        for (int semis : {-24,-19,-12,-1,1,12,19,24})
        {
            if (k + semis >= 0 && k + semis < keys)
                std::copy_n(reduced[size_t(k + semis)].begin(), 8, dest);
            dest += 8;
        }
        y = add(y, cross(input));
    }
}
void emit(const Frame& frame, const Field& x, const Rhythm& kit, int at, Analysis& result,bool individual)
{
    static const Layer note(weights::result, weights::resultUnit);
    static const Layer isolated(dryWeights::result,dryWeights::resultUnit);
    static const Layer program(weights::program, weights::programUnit);
    static const Layer rhythm(weights::kitOut, weights::kitOutUnit);
    if(!individual)
    {
        auto h = rhythm(kit, true);
        std::transform(h.begin(), h.end(), h.begin(), sigmoid);
        auto& perc = result.drums[size_t(at)];
        std::copy_n(h.begin(), drumVoices, perc.hit.begin());
        std::copy_n(h.begin() + drumVoices, kitPrograms, perc.kit.begin());
        std::copy_n(h.begin() + drumVoices + kitPrograms, 3, perc.machine.begin());
    }
    if (frame.peak < 1.e-6f)
        return;
    std::array<Vec<28>, keys> outputs{};
    std::array<int, keys> order;
    for (int i = 0; i < keys; ++i)
    {
        if(individual)outputs[size_t(i)]=isolated(x[size_t(i)],true);
        else
        {
            const auto h=note(x[size_t(i)],true);
            std::copy(h.begin(),h.end(),outputs[size_t(i)].begin());
        }
        order[size_t(i)] = i;
    }
    const auto confidence = [&](int i) {
        const auto& u = outputs[size_t(i)];
        return std::max(u[0], u[1]);
    };
    // Bound storage even for dense noise or an entire 30 minute file.
    constexpr int capacity = 12;
    std::partial_sort(order.begin(), order.begin() + capacity, order.end(), [&](int a, int b) {
        return confidence(a) > confidence(b);
    });
    for (int rank = 0; rank < capacity; ++rank)
    {
        const int k = order[size_t(rank)];
        if (confidence(k) < -2.2f)
            break;
        auto& data = outputs[size_t(k)];
        Observation obs;
        obs.frame = at;
        obs.activity = sigmoid(data[0]);
        obs.onset = sigmoid(data[1]);
        obs.release = sigmoid(data[2]);
        obs.strength = sigmoid(data[3]);
        const auto key = size_t(k + keyOffset);
        obs.pan = frame.pan[key];
        obs.width = frame.side[key];
        obs.tuning = frame.tuning[key];
        if(individual)
        {
            Vec<pitchedFamilies> player;
            std::copy_n(data.begin()+4,pitchedFamilies,player.begin());
            softmax(player);
            const float weight=obs.activity*obs.activity+.82f*obs.onset;
            constexpr int group[]{0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,6,11,7,6,11,0,4};
            for(size_t family=0;family<player.size();++family)
            {
                result.individual[family]+=player[family]*weight;
                obs.family[size_t(group[family])]+=player[family];
            }
        }
        else
        {
            std::copy_n(data.begin()+4,detectedFamilies,obs.family.begin());
            softmax(obs.family);
            auto votes=program(x[size_t(k)],true);
            softmax(votes);
            for(auto& v:obs.programs)
            {
                auto best=std::max_element(votes.begin(),votes.end());
                v={int(best-votes.begin()),*best};
                *best=0;
            }
        }
        constexpr int semis[]{0,12,19,24,28,31,34,36,38,40};
        for (size_t j = 0; j < obs.partials.size(); ++j)
        {
            const auto b = key + size_t(semis[j]);
            if (b < bins)
            {
                const auto& s = frame.spectrum[b];
                obs.partials[j] = std::max({s[3],s[4],s[5]});
            }
        }
        constexpr int extra[]{-12,42,43,48,52};
        for(size_t j=0;j<obs.additional.size();++j)
        {
            const auto b = int(key) + extra[j];
            if(b>=0 && b<bins)
            {
                const auto& s = frame.spectrum[size_t(b)];
                obs.additional[j] = std::max({s[3],s[4],s[5]});
            }
        }
        const auto& spectrum=frame.spectrum[key];
        obs.transient=std::max({spectrum[6],spectrum[7],spectrum[8]});
        for (auto offset : {19,24,28,31,34,36,38,40})
            if(key+size_t(offset)<bins) obs.high+=frame.spectrum[key+size_t(offset)][7];
        for (auto offset : {16,22,26,30,33,35,37,39})
            if(key+size_t(offset)<bins) obs.noise+=frame.spectrum[key+size_t(offset)][1];
        result.series[size_t(k)].push_back(obs);
    }
}
} // namespace

PlayerScores hearPlayer(const Analysis& input,int key,int startMs,int endMs)
{
    if(input.colour.empty() || key<0 || key>=128 || endMs<=startMs)return {};
    // Listen at the same instants for every note, from before the key
    // strike to the sustained tone. Absolute bands describe the body of
    // an instrument. Relative bands follow its partials across octaves.
    static const auto centres=[]{
        std::array<std::array<int,32>,128> table{};
        constexpr double upper[]{13,14,15,16,18,20,24,28};
        for(size_t k=0;k<table.size();++k)
        {
            const auto root=440.*std::exp2((double(k)-69.)/12.);
            for(size_t j=0;j<32;++j)
            {
                const double hz=root*(j<24 ? .5*(j+1) : upper[j-24]);
                table[k][j]=int(std::floor(std::log1p(hz/220.)*224./std::log1p(8000./220.)));
            }
        }
        return table;
    }();
    using namespace colourWeights;
    static const Layer extract(band,bandUnit);
    static const Layer outline(shape,shapeUnit);
    static const Layer evolve(colourWeights::response,responseUnit);
    static const Layer colour(colourWeights::timbre,timbreUnit);
    static const Layer classifier(player,playerUnit);
    constexpr std::array<int,12> moments{-2,0,1,2,3,5,7,10,13,17,23,31};
    const int onset=(startMs+10)/20;
    const int gate=std::clamp((endMs-startMs+10)/20,1,40);
    const auto frame=[&](int t)->const ColourFrame*
    {
        if(t>gate || onset+t<0 || onset+t>=int(input.colour.size()))return nullptr;
        return &input.colour[size_t(onset+t)];
    };
    float peak=0;
    for(int t:moments)if(auto* image=frame(t))peak=std::max(peak,image->peak);
    if(peak<1.e-9f)return {};
    Vec<768> history{};
    size_t pos=0;
    for(int t:moments)
    {
        Vec<160> values{};
        Vec<224> x{};
        if(auto* image=frame(t))
        {
            const float scale=(240.f/65025.f)*image->peak/peak;
            for(size_t j=0;j<x.size();++j)
            {
                const float volume=image->levels[j];
                x[j]=std::log1p(scale*volume*volume)*.182f;
                values[j/4]=std::max(values[j/4],x[j]);
                values[152]=std::max(values[152],x[j]);
                values[153]+=x[j]/224.f;
            }
        }
        for(size_t j=0;j<32;++j)
        {
            const int k=centres[size_t(key)][j];
            if(k>=224)continue;
            auto at=[&](int i){return i>=0 && i<224 ? x[size_t(i)] : 0.f;};
            const float main=std::max({at(k-1),at(k),at(k+1)});
            values[56+j]=main;
            values[88+j]=at(k);
            values[120+j]=main-.5f*(at(k-2)+at(k+2));
            values[155]+=main/32.f;
        }
        values[154]=values[56];
        values[156]=(key-60.f)/32.f;
        values[157]=t/31.f;
        values[158]=t<=gate ? 1.f : 0.f;
        values[159]=values[158]*gate/40.f;
        const auto detail=outline(extract(values));
        std::copy(detail.begin(),detail.end(),history.begin()+pos);
        pos+=detail.size();
    }
    PlayerScores scores=classifier(colour(evolve(history)),true);
    softmax(scores);
    return scores;
}

std::array<float, detectedFamilies + 1> classify(const Analysis& input, int key, int start, int end,
                                                ColourEvidence& colours,FactoryEvidence& factory)
{
    // A second, note-centred view of the sound. Preserve relative levels
    // from the pre-attack to the held note. Both harmonic and interleaved
    // off-harmonic bins help distinguish fundamentals from organ stops.
    using namespace timbreWeights;
    static const Layer a(sound, soundUnit);
    static const Layer b(contour, contourUnit);
    static const Layer c(profile, profileUnit);
    static const Layer d(instrument, instrumentUnit);
    constexpr int times[]{-3,0,2,4,7,11,17,27};
    constexpr int offsets[]{-24,-19,-12,-9,-7,-4,-2,-1,0,1,2,4,5,7,9,11,12,13,
                            15,16,17,18,19,20,21,22,23,24,26,28,30,31,32,34,36,38,40,43,48,52};
    constexpr size_t stride = std::size(offsets)*2+4;
    Vec<stride*std::size(times)+2> x{};
    const auto first = (start+10)/20, last = (end+10)/20;
    float scale = 1.e-6f;
    for (size_t j=0; j<std::size(times); ++j)
    {
        const int t = first + times[j];
        if (t<0 || t>last || t>=int(input.timbre.size())) continue;
        const auto& frame=input.timbre[size_t(t)];
        auto* cursor=x.data()+stride*j;
        for (const int delta : offsets)
        {
            const auto index=size_t(key-12+delta);
            if (index<frame.size()) std::copy_n(frame[index].begin(),2,cursor);
            cursor+=2;
        }
        for (const auto& bin:frame)
            for (size_t n=0; n<2; ++n)
            {
                cursor[n]=std::max(cursor[n],bin[n]);
                cursor[n+2]+=bin[n];
            }
        scale=std::max({scale,cursor[0],cursor[1]});
        cursor[2]*=4.f/bins;
        cursor[3]*=4.f/bins;
    }
    factory={};
    colours={};
    if (scale<=1.e-6f) return {};
    for (size_t i=0; i<x.size()-2; ++i)
        x[i]=std::min(1.02f,.2f*std::log1p(144.f*x[i]/scale));
    x[x.size()-2]=float(key-firstKey)/float(keys-1);
    x.back()=float(std::clamp(last-first,0,40))/40.f;
    // Use the same attack-relative view to distinguish acoustic families.
    // Its categories are independent of the factory oscillator/program IDs.
    {
        using namespace orchestral;
        static const Layer p(strike,strikeUnit);
        static const Layer q(tone,toneUnit);
        static const Layer r(interior,interiorUnit);
        static const Layer s(colour,colourUnit);
        colours=s(r(q(p(x))),true);
        softmax(colours);
    }
    {
        using namespace patchWeights;
        static const Layer enter(entry,entryUnit);
        static const Layer inner(detail,detailUnit);
        static const Layer finish(patchWeights::context,contextUnit);
        static const Layer byPreset(patch,patchUnit);
        static const Layer byFamily(family,familyUnit);
        auto h=finish(inner(enter(x)));
        factory.family=byFamily(h,true);
        softmax(factory.family);
        auto scores=byPreset(h,true);
        softmax(scores);
        scores.back()=0;
        for(auto& vote:factory.candidates)
        {
            auto winner=std::max_element(scores.begin(),scores.end());
            vote={int(winner-scores.begin()),*winner};
            *winner=0;
        }
    }
    auto y=d(c(b(a(x))),true);
    softmax(y);
    return y;
}

EnsembleEvidence inContext(const Analysis& input, int key, int startMs, int endMs)
{
    // Compare complex stereo observations around this note, including
    // neighbouring notes and their tails. A partial at the same stereo
    // position which rises with the fundamental is better evidence than
    // one that was already sounding on the opposite side of the stage.
    using namespace ensembleWeights;
    static const Layer spectral(hear,hearUnit);
    static const Layer window(summarise,summariseUnit);
    static const Layer temporal(phrase,phraseUnit);
    static const Layer timbre(character,characterUnit);
    static const Layer patches(program,programUnit);
    static const Layer families(family,familyUnit);
    static const Layer angles(direction,directionUnit);
    constexpr int times[]{-4,-1,1,2,4,6,9,13,19,28};
    constexpr float focus[]{0,.12f,.76f,1,1,.83f,.58f,.42f,.24f,.12f};
    constexpr int offsets[]{-36,-31,-24,-19,-16,-13,-12,-11,-9,-7,-5,-4,-3,-2,-1,0,
                            1,2,3,4,5,7,9,11,12,13,15,16,17,18,19,20,21,22,23,24,
                            26,28,30,31,32,34,36,38,40,43,48,52};
    const ImageFrame empty;
    auto at=[&](size_t i)->const ImageFrame&{
        const auto index=size_t((startMs+10)/20+times[i]);
        return index<input.image.size()?input.image[index]:empty;
    };
    if(key<firstKey || key>=firstKey+keys)return {};
    float peak=0;
    for(size_t i=0;i<std::size(times);++i)
        peak=std::max({peak,at(i).longPeak,at(i).shortPeak});
    if(peak<1.e-8f)return {};
    const float scale=144.f/(peak*255.f*255.f);
    auto decode=[=](float p,float byte){return .2f*std::log1p(p*scale*byte*byte);};
    float pan=0,weight=.0001f;
    for(size_t i=0;i<std::size(times);++i)
    {
        const auto& frame=at(i);
        const auto& fundamental=frame.partials[size_t(key-12)];
        const auto x=decode(frame.longPeak,fundamental.longLevel);
        const auto w=focus[i]*x*x*x/(1.f+4.f/255.f*fundamental.width);
        weight+=w;
        pan+=w*fundamental.pan/127.f;
    }
    pan/=weight;
    Vec<800> context{};
    for(size_t i=0;i<std::size(times);++i)
    {
        const auto& frame=at(i);
        Vec<248> x{};
        std::array<Vec<2>,bins> level{};
        for(size_t j=0;j<bins;++j)
        {
            const auto& p=frame.partials[j];
            level[j]={decode(frame.longPeak,p.longLevel),decode(frame.shortPeak,p.shortLevel)};
            for(size_t k=0;k<2;++k)
            {
                x[240+k]=std::max(x[240+k],level[j][k]);
                x[242+k]+=level[j][k]/bins;
            }
        }
        for(size_t j=0;j<std::size(offsets);++j)
        {
            const auto k=size_t(key-12+offsets[j]);
            if(k>=bins)continue;
            const auto& p=frame.partials[k];
            const float angle=p.pan/127.f,a=level[k][0];
            x[j*5]=a;
            x[j*5+1]=level[k][1];
            x[j*5+2]=a*angle;
            x[j*5+3]=a*p.width/255.f;
            x[j*5+4]=2*a*std::clamp(angle-pan,-.5f,.5f);
        }
        x[244]=pan;
        x[245]=float(key-firstKey)/(keys-1);
        x[246]=times[i]/28.f;
        x[247]=std::clamp(float(endMs-startMs)/800.f,0.f,1.f);
        const auto frameCode=window(spectral(x));
        std::copy(frameCode.begin(),frameCode.end(),context.begin()+i*frameCode.size());
    }
    EnsembleEvidence result;
    const auto signature=timbre(temporal(context));
    result.family=families(signature,true);
    softmax(result.family);
    result.pan=std::clamp(angles(signature,true)[0],-1.f,1.f);
    auto scores=patches(signature,true);
    softmax(scores);
    // Slot 275 was reserved as an out-of-bank label during calibration.
    constexpr size_t base=276;
    static_assert(std::size(ensembleWeights::program[0])>=base);
    scores[base-1]=0;
    if(scores.size()>base)
        for(auto& candidate:result.variations)
        {
            const auto winner=std::max_element(scores.begin()+base,scores.end());
            candidate={int(winner-(scores.begin()+base)),*winner};
            *winner=0;
        }
    for(auto& candidate:result.candidates)
    {
        const auto winner=std::max_element(scores.begin(),scores.begin()+base);
        candidate={int(winner-scores.begin()),*winner};
        *winner=0;
    }
    return result;
}

std::array<float,128> sustainedPeaks(const Signal& signal,int startMs,int endMs)
{
    constexpr int length=16384;
    const int first=std::max(0,startMs*16);
    const int count=std::min({8192,endMs*16-first,int(signal.mid.size())-first});
    std::array<float,128> peaks{};
    if(count<1800)return peaks;
    std::vector<float> data(length*2,0.f);
    for(int i=0;i<count;++i)
        data[size_t(i)]=signal.mid[size_t(first+i)]*float(1.-std::cos(2.*pi*i/(count-1)));
    thread_local juce::dsp::FFT fft(14);
    fft.performFrequencyOnlyForwardTransform(data.data(),true);
    for(int k=26;k<120;++k)
    {
        const double frequency=440.*std::exp2((k-69.)/12.);
        const double bin=frequency*length/rate;
        const int lo=int(std::round(.978*bin)),hi=int(std::round(1.022*bin));
        const auto top=std::max_element(data.begin()+lo,data.begin()+hi+1);
        if(frequency<120. && (top[-2]>*top || top[2]>*top))continue;
        peaks[size_t(k)]=*top;
    }
    const auto peak=*std::max_element(peaks.begin(),peaks.end());
    if(peak>1.e-6f)
        for(auto& value:peaks)value/=peak;
    return peaks;
}

std::vector<Peak> resonances(const Signal& signal,int key,int startMs,int endMs)
{
    constexpr int length=8192;
    const int first=std::max(0,startMs*16);
    const int count=std::min({4800,16*endMs-first,int(signal.mid.size())-first});
    if(count<1300)return {};
    const float target=440.f*std::exp2(float(key-69)/12.f)*length/rate;
    if(target<6.f*length/count)return {};
    thread_local juce::dsp::FFT fft(13);
    std::vector<float> data(2*length);
    for(int i=0;i<count;++i)
        data[size_t(i)]=signal.mid[size_t(first+i)]*float(1.-std::cos(2.*pi*i/(count-1)));
    fft.performFrequencyOnlyForwardTransform(data.data(),true);
    const int last=std::min(length/2-1,int(target*21.4f));
    const float top=*std::max_element(data.begin()+1,data.begin()+last);
    if(top<1.e-5f)return {};
    std::vector<Peak> peaks;
    float anchor=target,quality=0;
    for(int k=int(target*.45f);k<last;++k)
    {
        const auto* y=data.data()+k;
        if(*y<.031f*top || *y<=y[-1] || *y<y[1])continue;
        const float a=std::log(std::max(y[-1],1.e-12f)),b=std::log(*y),c=std::log(std::max(y[1],1.e-12f));
        const float bin=k+.5f*(c-a)/std::max(1.e-8f,2*b-a-c);
        if(std::abs(bin-target)<.032f*target && *y>quality)
        {
            anchor=bin;
            quality=*y;
        }
        peaks.push_back({bin,*y/top});
    }
    if(quality<.085f*top)return {};
    std::stable_sort(peaks.begin(),peaks.end(),[](auto a,auto b){return a.amplitude>b.amplitude;});
    if(peaks.size()>24)peaks.resize(24);
    for(auto& p:peaks)p.ratio/=anchor;
    return peaks;
}

Signal::Signal(double seconds, double inputRate, bool stereo, bool detail)
    : mid(size_t(std::ceil(rate * seconds))), side(stereo ? mid.size() : 0),
      fullBand((mid.size()+hop-1)/hop),
      treble(detail && inputRate>=24000. ? (mid.size()+31)/32 : 0),
      upper(detail && inputRate>=22050. && inputRate<=192000. ? fullBand.size() : 0),
      sourceRate(inputRate), radius(int(std::ceil(7. * std::max(1., inputRate / rate)))),
      phases(size_t(phasesCount * radius * 2))
{
    // A fractional, band-limited decimator. Summing the channels first would
    // erase wide, out-of-phase sounds, so keep a second difference channel.
    const double cutoff = .94 * std::min(1., rate / sourceRate);
    for (int phase = 0; phase < phasesCount; ++phase)
    {
        auto* filter = phases.data() + phase * 2 * radius;
        double total = 0;
        for (int tap = 0; tap < 2 * radius; ++tap)
        {
            const auto x = tap - radius + 1 - phase / double(phasesCount);
            const auto angle = pi * x * cutoff;
            const auto window = .5 + .5 * std::cos(pi * x / radius);
            const auto value = window * (angle == 0. ? 1. : std::sin(angle) / angle);
            total += value;
            filter[tap] = float(value);
        }
        for (int tap = 0; tap < 2 * radius; ++tap)
            filter[tap] /= float(total);
    }
}

// The 16 kHz signal used to find notes cannot represent a high
// violin's upper partials. Keep a small list of peaks from the original
// sample rate for each 20 ms interval. No full-rate waveform is retained.
struct UpperPeaks
{
    juce::dsp::FFT fft;
    std::vector<float> data,window;
    explicit UpperPeaks(int size)
        : fft(juce::roundToInt(std::log2(double(size)))),data(size_t(2*size)),window(size_t(size))
    {
        for(int i=0;i<size;++i)window[size_t(i)]=.5f-.5f*std::cos(float(2*pi*i/size));
    }

    void read(Signal::Highlights& result,const float* left,const float* right,int n,double hz)
    {
        const int size=fft.getSize();
        if(n<96 || n>size)return;
        for(int k=0;k<n;++k)
            data[size_t(k)]=.5f*(left[k]+right[k])*window[size_t((k*size)/n)];
        std::fill(data.begin()+n,data.end(),0.f);
        fft.performFrequencyOnlyForwardTransform(data.data(),true);
        const float step=float(hz/size);
        const auto end=std::min(size/2-1,int(19500.f/step));
        for(int k=int(6700.f/step);k<end;++k)
        {
            const auto m=data[size_t(k)];
            if(m<1.e-6f || m<=data[size_t(k-1)] || m<data[size_t(k+1)])continue;
            // Parabolic interpolation in log amplitude reduces the
            // dependence on a partial's position between FFT bins.
            const float l=std::log(std::max(1.e-8f,data[size_t(k-1)]/m));
            const float r=std::log(std::max(1.e-8f,data[size_t(k+1)]/m));
            const float delta=.5f*(l-r)/std::min(-1.e-8f,l+r);
            const float level=(4.f*m/n)*std::exp(.25f*delta*(r-l));
            if(level<=result.back().level)continue;
            size_t j=result.size()-1;
            while(j && level>result[j-1].level)
            {
                result[j]=result[j-1];
                --j;
            }
            result[j]={(k+delta)*step,level};
        }
    }
};

// The caller supplies the same 85 ms read margin used by the timing pass.
void Signal::append(const float* left, const float* right, int first, int count)
{
    count = std::min(count, int(mid.size()) - first);
    if(count<=0)return;
    // Retain full-rate stereo power and cymbal energy above the note
    // detector's Nyquist limit. Two cascaded Butterworth sections separate
    // the high bands without storing a second copy of the source.
    struct HighPass
    {
        double b=0,a1=0,a2=0;
        double z1[4]{},z2[4]{};
        HighPass(double sampleRate,double frequency)
        {
            if(frequency>=.48*sampleRate)return;
            const auto k=std::tan(pi*frequency/sampleRate);
            b=1./(1.+std::sqrt(2.)*k+k*k);
            a1=2.*(k*k-1.)*b;
            a2=(1.-std::sqrt(2.)*k+k*k)*b;
        }
        double apply(double x,int channel)
        {
            for(int j=channel;j<4;j+=2)
            {
                const auto u=x*b;
                const auto y=u+z1[j];
                z1[j]=z2[j]-2.*u-a1*y;
                z2[j]=u-a2*y;
                x=y;
            }
            return x;
        }
    };
    HighPass sheen(sourceRate,7450.),air(sourceRate,11200.);
    std::unique_ptr<UpperPeaks> high;
    if(!upper.empty())high=std::make_unique<UpperPeaks>(juce::nextPowerOfTwo(int(std::ceil(hop*sourceRate/rate))));
    // Pre-roll only on the source reader, which supplies a wide overlap.
    if(first>0)
        for(int j=-128;j<0;++j)
        {
            sheen.apply(left[j],0);sheen.apply(right[j],1);
            air.apply(left[j],0);air.apply(right[j],1);
        }
    for(int j=0;j<count;j+=hop)
    {
        const int a=int(std::round(j*sourceRate/rate));
        const int b=int(std::round(std::min(j+hop,count)*sourceRate/rate));
        const int centre=a+(b-a)/2;
        double m=0,s=0,h=0,v=0,early=0;
        int from=a,edge=int(std::round((j+32)*sourceRate/rate));
        size_t slot=size_t((first+j)/32);
        double previous=0,topLeft=0,topRight=0;
        for(int i=a;i<b;++i)
        {
            const auto l=double(left[i]),r=double(right[i]);
            if(i==centre)early=m+s;
            m+=(l+r)*(l+r);
            s+=(l-r)*(l-r);
            if(sheen.b>0)
            {
                const auto x=sheen.apply(l,0),y=sheen.apply(r,1);
                h+=x*x+y*y;
            }
            if(air.b>0)
            {
                const auto x=air.apply(l,0),y=air.apply(r,1);
                v+=x*x+y*y;
                if(slot<treble.size())
                {
                    topLeft+=x*x;
                    topRight+=y*y;
                    if(i+1>=edge || i+1==b)
                    {
                        const double total=topLeft+topRight;
                        const double l=std::sqrt(topLeft),r=std::sqrt(topRight);
                        treble[slot++]={float(std::sqrt(.5*total/(i+1-from))),
                                        float(std::sqrt(total/(h-previous+1.e-23))),
                                        float((r-l)/(r+l+1.e-12))};
                        topLeft=topRight=0;
                        from=i+1;
                        previous=h;
                        edge=int(std::round((int(slot+1)*32-first)*sourceRate/rate));
                    }
                }
            }
        }
        if(high && h>1.e-7*(m+s) && h>1.e-14)
            high->read(upper[size_t((first+j)/hop)],left+a,right+a,b-a,sourceRate);
        const double scale=.5/std::max(1,b-a);
        fullBand[size_t((first+j)/hop)]={float(std::sqrt(.5*m*scale)),float(std::sqrt(.5*s*scale)),
                    float(std::sqrt(std::max(0.,h-v)*scale)),float(std::sqrt(v*scale)),
                    m+s>1.e-15 ? float(early/(m+s)) : .5f};
    }
    for (int i = 0; i < count; ++i)
    {
        const double at = i * sourceRate / rate;
        const int n = int(at);
        const int phase = std::clamp(int((at - n) * phasesCount), 0, phasesCount - 1);
        const auto* filter = phases.data() + phase * 2 * radius;
        float l = 0, r = 0;
        const auto offset = n - radius + 1;
        for (int j = 0; j < radius * 2; ++j)
        {
            l += left[offset + j] * filter[j];
            r += right[offset + j] * filter[j];
        }
        mid[size_t(first + i)] = .5f * (l + r);
        if (!side.empty())
            side[size_t(first + i)] = .5f * (l - r);
    }
}

std::vector<Response> measure(const Signal& pcm)
{
    std::vector<Response> response((pcm.mid.size() + hop - 1) / hop);
    auto window = std::make_unique<Window>(11, 1536);
    for (size_t i = 0; i < response.size(); ++i)
    {
        window->scan(pcm, int(i), nullptr, 1, &response[i]);
        response[i].rms=pcm.fullBand[i][0];
        response[i].side=pcm.fullBand[i][1];
        response[i].firstHalf=pcm.fullBand[i][4];
        response[i].energy[bands]=pcm.fullBand[i][2];
        response[i].energy[bands+1]=pcm.fullBand[i][3];
    }
    return response;
}

SpatialParts hearPositions(const Signal& pcm,const std::vector<float>& positions,const Report& report)
{
    if(pcm.mid.empty() || pcm.side.empty() || positions.size()<2 || positions.size()>7)return {};
    // These phase measurements are needed only when we have distinct
    // players. Keep two windows per block instead of retaining complex
    // spectra for every key and every pass over a long song.
    const int count=(int(pcm.mid.size())+hop-1)/hop;
    SpatialParts out(positions.size());
    for(size_t i=0;i<positions.size();++i)
    {
        out[i].pan=positions[i];
        out[i].frames.resize(size_t(count));
    }
    struct Spectra {Window wide{12,3584},brief{11,1536};};
    std::array<std::unique_ptr<Spectra>,AnalysisWorkers::maxGroups> windows;
    AnalysisWorkers workers(count);
    constexpr int block=368,halo=4+1+2+4+7+1+12;
    for(int start=0;start<count;start+=block)
    {
        const auto begin=std::max(0,start-halo),finish=std::min(start+block,count);
        const auto end=std::min(finish+halo,count);
        std::vector<seats::Scene> field(size_t(end-begin));
        workers.ranges(end-begin,[&](int index,int first,int last){
            auto& pair=windows[size_t(index)];
            if(!pair)pair=std::make_unique<Spectra>();
            for(int j=first;j<last;++j)
            {
                auto& scene=field[size_t(j)];
                pair->wide.scan(pcm,begin+j,nullptr,0,nullptr);
                pair->wide.bearings(scene[0]);
                pair->brief.scan(pcm,begin+j,nullptr,1,nullptr);
                pair->brief.bearings(scene[1]);
            }
        });
        for(size_t i=0;i<out.size();++i)
        {
            if(report)report((start+(finish-start)*double(i)/out.size())/count);
            seats::run(field,start,finish,begin,workers,out[i]);
        }
    }
    if(report)report(1.);
    return out;
}

static Analysis detect(const Signal& pcm,const Report& report,bool individual)
{
    // 20 ms frames. Context on both sides sums to 22 frames, including
    // local gain normalisation. Emit only the middle so adjacent analysis
    // blocks see exactly the same neighbours at a shared boundary.
    constexpr int block = 400, halo = 22;
    const int count = (int(pcm.mid.size()) + hop - 1) / hop;
    AnalysisWorkers workers(count);
    Analysis result;
    StereoPositions field;
    if(!individual)result.drums.resize(size_t(count));
    result.spectrum.resize(size_t(count));
    if(!individual)
    {
        result.timbre.resize(size_t(count));
        result.colour.resize(size_t(count));
        result.image.resize(size_t(count));
    }
    result.availableBands=bands+(pcm.sourceRate*.48>7450.)+(pcm.sourceRate*.48>11200.);
    auto wide = std::make_unique<Window>(12, 3584);
    auto middle = std::make_unique<Window>(11, 1536);
    auto brief = std::make_unique<Window>(9, 448);
    static const Layer first(weights::first, weights::firstUnit);
    static const Layer second(weights::second, weights::secondUnit);
    static const Layer third(weights::third, weights::thirdUnit);
    static const Layer fourth(weights::fourth, weights::fourthUnit);
    static const Layer oneFirst(dryWeights::first,dryWeights::firstUnit);
    static const Layer oneSecond(dryWeights::second,dryWeights::secondUnit);
    static const Layer oneThird(dryWeights::third,dryWeights::thirdUnit);
    static const Layer oneFourth(dryWeights::fourth,dryWeights::fourthUnit);
    static const Layer kit1(weights::kit1, weights::kit1Unit);
    static const Layer kit2(weights::kit2, weights::kit2Unit);
    static const Layer kit3(weights::kit3, weights::kit3Unit);
    float peak = 0;
    for (size_t i = 0; i < pcm.mid.size(); ++i)
        peak = std::max(peak, std::max(std::abs(pcm.mid[i]), pcm.side.empty() ? 0.f : std::abs(pcm.side[i])));
    for (int start = 0; start < count; start += block)
    {
        const int begin = std::max(0, start - halo), end = std::min(count, start + block + halo), n = end - begin;
        const auto size = size_t(n);
        std::vector<Frame> input(size);
        for (int at = begin; at < end; ++at)
        {
            auto& frame = input[size_t(at - begin)];
            wide->scan(pcm, at, &frame, 0, nullptr);
            const bool central=!individual && at>=start && at<start+block;
            if(central)
            {
                wide->capture(result.image[size_t(at)],!pcm.side.empty(),true);
                if(!pcm.side.empty())wide->directions(field,peak*.00052f);
            }
            auto& response = result.spectrum[size_t(at)];
            response = {};
            middle->scan(pcm, at, &frame, 1, &response);
            if(central)
            {
                middle->capture(result.image[size_t(at)],!pcm.side.empty(),false);
                middle->captureColour(result.colour[size_t(at)]);
            }
            brief->scan(pcm, at, &frame, 2, nullptr);
            const auto& full=pcm.fullBand[size_t(at)];
            response.rms=full[0]; response.side=full[1];
            response.firstHalf=full[4];
            response.energy[bands]=full[2];response.energy[bands+1]=full[3];
            if(!individual)for(size_t i=0;i<bins;++i)
            {
                const auto& v=frame.spectrum[i];
                result.timbre[size_t(at)][i]={v[1],std::max({v[3],v[4],v[5]})};
            }
        }
        std::vector<Field> x(size), next(size);
        std::vector<Rhythm> kit(size), buffer(size);
        workers.each(n,[&](int i)
        {
            float level = 0;
            for (int j = std::max(0, i - 4); j <= std::min(n - 1, i + 4); ++j)
                level = std::max(level, input[size_t(j)].peak);
            x[size_t(i)] = encode(input[size_t(i)], level + .012f * peak + 1.e-6f, kit[size_t(i)],individual);
        });
        auto temporal = [&](int stride, const auto& stage, const auto& drumStage) {
            workers.each(n,[&](int i)
            {
                auto& y = next[size_t(i)];
                for (int k = 0; k < keys; ++k)
                {
                    auto h = stage(context<48>(x, i, stride, k));
                    y[size_t(k)] = stride == 1 ? h : add(x[size_t(i)][size_t(k)], h);
                }
                if (stride == 1)
                    harmonicContext(y,individual);
                if (!individual && stride < 10)
                    buffer[size_t(i)] = drumStage(context<96>(kit, i, stride));
            });
            x.swap(next);
            if (stride < 10)
                kit.swap(buffer);
        };
        temporal(1, individual?oneFirst:first, kit1);
        temporal(2, individual?oneSecond:second, kit2);
        temporal(5, individual?oneThird:third, kit3);
        temporal(10, individual?oneFourth:fourth, kit3);
        for (int i = start; i < std::min(count, start + block); ++i)
        {
            const auto j = size_t(i - begin);
            emit(input[j], x[j], kit[j], i, result,individual);
        }
        if (report)
            report(double(std::min(count, start + block)) / count);
    }
    result.positions=field.locate();
    result.stereoAccompaniment=!result.positions.empty() && field.accompaniment();
    if(individual)
    {
        const auto mass=std::accumulate(result.individual.begin(),result.individual.end(),1.e-7f);
        for(auto& v:result.individual)v/=mass;
    }
    return result;
}
Analysis detect(const Signal& pcm,const Report& report){return detect(pcm,report,false);}
Analysis detectIndividual(const Signal& pcm,const Report& report){return detect(pcm,report,true);}
namespace
{
using SourceField=std::array<Vec<96>,bins>;
constexpr int sourceHarmonics[]{-36,-31,-28,-24,-19,-12,-7,-1,0,1,7,12,19,24,28,31,36,40,43,48};

template<size_t N,typename Stage,typename Field>
Vec<N*2> poolSources(const Field& x,const Stage& layer)
{
    Vec<2*N> summary{};
    for(const auto& key:x)
    {
        const auto values=layer(key);
        for(size_t j=0;j<N;++j)
        {
            summary[j]=std::max(summary[j],values[j]);
            summary[N+j]+=values[j]/bins;
        }
    }
    return summary;
}

// Encode note neighbourhoods at three window sizes. Retain both the
// signed stereo position and global spatial spread of the sound.
SourceField sourceFeatures(const Frame& frame,float reference,PhaseImage& scene,const PhaseImage* previous)
{
    namespace sw=sourceWeights;
    static const Layer front(sw::front,sw::frontUnit);
    static const Layer centre(sw::centre,sw::centreUnit);
    static const auto advance=[]{
        std::array<PhaseImage::Bin,bins> turn;
        for(int j=0;j<bins;++j)
        {
            const double hz=440.*std::exp2((j+12.-69.)/12.);
            turn[size_t(j)]=PhaseImage::Bin(std::polar(1.,-2.*pi*hz*hop/rate));
        }
        return turn;
    }();
    static const Layer thin(sw::thin,sw::thinUnit);
    static const Layer interval(sw::interval,sw::intervalUnit);
    std::array<Vec<10>,bins> binsIn{};
    std::array<Vec<8>,bins> cues{};
    Vec<bins> top{},average{};
    float maxLevel=0,noise=0,spread=0;
    for(size_t k=0;k<bins;++k)
    {
        auto& row=binsIn[k];
        for(size_t b=0;b<9;++b)
        {
            row[b]=.2f*std::log1p(144.f*frame.spectrum[k][b]/reference);
            top[k]=std::max(top[k],row[b]);
            average[k]+=row[b]/9.f;
        }
        row[9]=frame.centrePan[k];
        PhaseImage::Bin motion{};
        if(previous)
        {
            motion=(scene.mid[k]*std::conj(previous->mid[k])+
                    .55f*scene.side[k]*std::conj(previous->side[k]))*advance[k];
            motion/=std::abs(motion)+1.e-10f;
        }
        const float value=row[1];
        scene.level[k]=value;
        scene.shortLevel[k]=row[4];
        scene.inPhase[k]=value*motion.real();
        scene.quadrature[k]=value*motion.imag();
        cues[k]={scene.width[k],scene.shortPan[k],scene.shortWidth[k],value*row[9],value*scene.width[k],
                 value*motion.real(),value*motion.imag(),value*std::abs(row[9])};
        maxLevel=std::max(maxLevel,top[k]);
        noise+=average[k]/bins;
        spread+=std::abs(row[9])/bins;
    }
    std::array<Vec<48>,bins> a{};
    std::array<Vec<16>,bins> b{};
    for(int i=0;i<bins;++i)
    {
        Vec<56> input{};
        for(int n=std::max(i-2,0);n<=std::min(i+2,bins-1);++n)
            std::copy_n(binsIn[size_t(n)].begin(),10,input.begin()+(2+n-i)*10);
        const size_t k=size_t(i);
        input[50]=float(i)/(bins-1);
        input[51]=top[k];
        input[52]=average[k];
        input[53]=maxLevel;
        input[54]=noise;
        input[55]=spread;
        Vec<40> positions{};
        for(int n=std::max(i-2,0);n<=std::min(i+2,bins-1);++n)
            std::copy_n(cues[size_t(n)].begin(),8,positions.begin()+(2+n-i)*8);
        a[k]=add(front(input,true),centre(positions,true));
        for(auto& f:a[k])f=std::max(f,0.f);
        b[k]=thin(a[k]);
    }
    SourceField field;
    for(int i=0;i<bins;++i)
    {
        Vec<368> window{};
        auto cursor=std::copy_n(a[size_t(i)].begin(),48,window.begin());
        for(int shift:sourceHarmonics)
        {
            const auto other=size_t(i+shift);
            if(other<bins)std::copy_n(b[other].begin(),16,cursor);
            cursor+=16;
        }
        field[size_t(i)]=interval(window);
    }
    return field;
}

void blendSources(SourceField& x)
{
    namespace sw=sourceWeights;
    static const Layer recap(sw::recap,sw::recapUnit);
    static const Layer lower(sw::lower,sw::lowerUnit);
    static const Layer blend(sw::blend,sw::blendUnit);
    const auto summary=poolSources<24>(x,recap);
    std::array<Vec<12>,bins> y;
    for(size_t i=0;i<bins;++i)y[i]=lower(x[i]);
    for(int i=0;i<bins;++i)
    {
        Vec<264> input{};
        auto& h=x[size_t(i)];
        auto cursor=std::copy_n(h.begin(),96,input.begin());
        for(int delta:{-24,-19,-12,-7,-1,1,7,12,19,24})
        {
            const size_t other=size_t(i+delta);
            if(other<bins)std::copy_n(y[other].begin(),12,cursor);
            cursor+=12;
        }
        std::copy_n(summary.begin(),48,cursor);
        h=add(h,blend(input));
    }
}

void separatePartials(SourceField& x)
{
    // A second pass over the harmonic series after the attack detector
    // reduces assignments of upper partials as separate performances.
    namespace sw=sourceWeights;
    static const Layer tract(sw::tract,sw::tractUnit);
    static const Layer relate(sw::relate,sw::relateUnit);
    std::array<Vec<12>,bins> compressed;
    for(size_t i=0;i<bins;++i)compressed[i]=tract(x[i]);
    for(int i=0;i<bins;++i)
    {
        auto& current=x[size_t(i)];
        Vec<336> input{};
        auto dst=std::copy_n(current.begin(),96,input.begin());
        for(int shift:sourceHarmonics)
        {
            auto index=size_t(i+shift);
            if(index<bins)std::copy_n(compressed[index].begin(),12,dst);
            dst+=12;
        }
        current=add(current,relate(input));
    }
}

using Projection=std::array<Vec<48>,bins>;
void sourceOutput(const SourceField& x,const Frame& frame,size_t at,SourceMap& output,
                  const Vec<80>& summary,const Vec<80>& phrase,Projection* projections,bool keep)
{
    namespace sw=sourceWeights;
    static const Layer fits(sw::fits,sw::fitsUnit);
    static const Layer head(sw::head,sw::headUnit);
    static const Layer phrasing(sw::phrasing,sw::phrasingUnit);
    static const Layer instrument(sw::instrument,sw::instrumentUnit);
    static const Layer timbre(sw::timbre,sw::timbreUnit);
    static const Layer expression(sw::expression,sw::expressionUnit);
    static const Layer response(sw::response,sw::responseUnit);
    static const Layer project(focusWeights::prism,focusWeights::prismUnit);
    const auto support=fits(summary,true);
    if(frame.peak<1.e-6f)return;
    if(keep)
        for(size_t k=0;k<maskGroups;++k)
            output.presence[k]+=sigmoid(support[k])/float(output.frames.size());
    auto& target=output.frames[at];
    const auto byte=[](float p){return std::uint8_t(255.f*std::clamp(p,0.f,1.f)+.5f);};
    const auto bias=phrasing(phrase,true);
    const auto colour=timbre(phrase,true);
    if(keep)
        for(size_t i=0;i<colour.size();++i)target.context[i]=byte(sigmoid(colour[i]));
    Vec<176> input{};
    std::copy_n(summary.begin(),80,input.begin()+96);
    for(size_t i=0;i<bins;++i)
    {
        std::copy_n(x[i].begin(),96,input.begin());
        auto features=add(head(input,true),bias);
        for(auto& f:features)f=std::max(f,0.f);
        if(projections)
        {
            Vec<192> combined{};
            std::copy(x[i].begin(),x[i].end(),combined.begin());
            std::copy(features.begin(),features.end(),combined.begin()+96);
            (*projections)[i]=project(combined,true);
        }
        if(!keep)continue;
        const auto y=response(features,true);
        SourceBalance balance{};
        std::copy_n(y.begin(),maskGroups,balance.begin());
        softmax(balance);
        const auto& spectrum=frame.spectrum[i];
        const auto level=std::max({spectrum[3],spectrum[4],spectrum[5]});
        auto& picks=target.notes[i];
        std::array<float,2> rank{};
        for(size_t k=0;k<maskGroups;++k)
        {
            target.shares[i][k]=byte(balance[k]);
            output.power[k]+=level*level*balance[k];
            const float active=sigmoid(y[k+maskGroups]),onset=sigmoid(y[k+2*maskGroups]);
            output.activity[k]+=active*active*active;
            const float peak=std::max(active,onset);
            if(peak<.065f || peak<=rank[1])continue;
            const SourceNote note{std::uint8_t(k),byte(active),byte(onset)};
            if(peak>rank[0])
            {
                picks[1]=picks[0];rank[1]=rank[0];
                picks[0]=note;rank[0]=peak;
            }
            else
            {
                rank[1]=peak;
                picks[1]=note;
            }
        }
        if(rank[0]>.065f)
        {
            auto id=instrument(features,true);
            softmax(id);
            auto& voice=target.voices[i];
            for(size_t k=0;k<voice.family.size();++k)
            {
                auto peak=std::max_element(id.begin(),id.end());
                voice.family[k]=std::uint8_t(peak-id.begin());
                voice.probability[k]=byte(*peak);
                *peak=0;
            }
            const auto style=expression(features,true);
            voice.pan=std::int8_t(std::lround(127.f*std::clamp(style[0],-1.f,1.f)));
            voice.velocity=byte(style[1]);
        }
    }
}
// Conditional separation uses the same calibrated FFT windows and
// activations. No second invocation of the full source model is needed.
#include "FocusAnalysis.h"
} // namespace

#include "RhythmAnalysis.h"

SourceMap identifySources(const Signal& pcm,const Report& report,bool focus)
{
    namespace sw=sourceWeights;
    static const Layer rapid(sw::rapid,sw::rapidUnit);
    static const Layer quick(sw::shortContext,sw::shortContextUnit);
    static const Layer medium(sw::medium,sw::mediumUnit);
    static const Layer articulation(sw::articulation,sw::articulationUnit);
    static const Layer longer(sw::longer,sw::longerUnit);
    static const Layer space(sw::space,sw::spaceUnit);
    static const Layer spread(sw::spread,sw::spreadUnit);
    const int count=(int(pcm.mid.size())+hop-1)/hop;
    SourceMap result;
    result.frames.resize(size_t(count));
    struct Spectra {Window wide{12,3584},middle{11,1536},brief{9,448};};
    std::array<std::unique_ptr<Spectra>,AnalysisWorkers::maxGroups> windows;
    // 32 neighbours on each side, four for level normalization and
    // 25 for the phrase window. Use one additional hop for phase.
    constexpr int block=320;
    const int halo=focus?100:62;
    AnalysisWorkers workers(count);
    for(int start=0;start<count;start+=block)
    {
        const int begin=std::max(0,start-halo),end=std::min(count,start+block+halo);
        const auto n=size_t(end-begin);
        std::vector<Frame> input(n);
        std::vector<PhaseImage> spatial(n);
        workers.ranges(int(n),[&](int index,int first,int last){
            auto& bank=windows[size_t(index)];
            if(!bank)bank=std::make_unique<Spectra>();
            for(int j=first;j<last;++j)
            {
                auto& frame=input[size_t(j)];
                auto* scene=&spatial[size_t(j)];
                bank->wide.scan(pcm,begin+j,&frame,0,nullptr,scene);
                bank->middle.scan(pcm,begin+j,&frame,1,nullptr,scene);
                bank->brief.scan(pcm,begin+j,&frame,2,nullptr);
            }
        });
        float peak=0;
        for(const auto& frame:input)peak=std::max(peak,frame.peak);
        std::vector<SourceField> x(n),buffer(n);
        workers.each(end-begin,[&](int i)
        {
            float level=0;
            for(int j=std::max(0,i-4);j<std::min(i+5,end-begin);++j)
                level=std::max(level,input[size_t(j)].peak);
            x[size_t(i)]=sourceFeatures(input[size_t(i)],level+.024f*peak+1.e-6f,
                                        spatial[size_t(i)],i ? &spatial[size_t(i-1)] : nullptr);
        });
        auto time=[&](int stride,const auto& layer,void (*condition)(SourceField&)=nullptr)
        {
            workers.each(int(n),[&](size_t t)
            {
                for(int k=0;k<bins;++k)
                    buffer[t][size_t(k)]=add(x[t][size_t(k)],layer(context<96>(x,int(t),stride,k)));
                if(condition)condition(buffer[t]);
            });
            x.swap(buffer);
        };
        time(1,rapid,blendSources);
        time(2,quick);
        time(4,medium,separatePartials);
        time(1,articulation);
        time(8,longer);
        time(16,space);
        std::vector<Vec<80>> summaries(n);
        workers.each(int(n),[&](size_t j){summaries[j]=poolSources<40>(x[j],spread);});
        const int finish=std::min(count,start+block);
        std::vector<Projection> projected(focus?n:0);
        for(int i=focus?begin:start;i<(focus?end:finish);++i)
        {
            const auto j=size_t(i-begin);
            const auto from=j>25?j-25:0, to=std::min(n,j+26);
            Vec<80> phrase{};
            for(auto t=from;t<to;++t)
                for(size_t k=0;k<phrase.size();++k)phrase[k]+=summaries[t][k];
            for(auto& value:phrase)value/=float(to-from);
            sourceOutput(x[j],input[j],size_t(i),result,summaries[j],phrase,
                         focus?&projected[j]:nullptr,i>=start && i<finish);
        }
        if(focus)
            focusSection(result,start,finish,begin,projected,input,spatial,workers,report);
        if(report)report(double(std::min(count,start+block))/count);
    }
    for(auto* relative:{&result.power,&result.activity})
    {
        const float sum=std::accumulate(relative->begin(),relative->end(),0.f);
        for(auto& p:*relative)p/=std::max(epsilon,sum);
    }
    return result;
}
} // namespace aims::rebuild::performance
