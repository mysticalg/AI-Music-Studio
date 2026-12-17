#include "StemSeparation.h"
#include "DirectionalMasks.h"
#include "KickResponse.h"
#include "MutagenStemWorker.h"
#include <juce_dsp/juce_dsp.h>
#include <stdexcept>

namespace aims::rebuild::stems
{
using juce::File;
using juce::String;
using juce::int64;
Mode parse(const String& option)
{
    auto name=option.trim().toLowerCase();
    if (name.isEmpty() || name=="auto")return Mode::automatic;
    if (name=="direct" || name=="off")return Mode::direct;
    if (name=="native")return Mode::native;
    if (name=="demucs-4" || name=="htdemucs")return Mode::demucs4;
    if (name=="demucs-6" || name=="htdemucs_6s")return Mode::demucs6;
    throw std::runtime_error("Choose auto, off, native, demucs-4 or demucs-6 for --separation.");
}

namespace
{
using Reader = std::unique_ptr<juce::AudioFormatReader>;
using Writer = std::unique_ptr<juce::AudioFormatWriter>;

Reader open(const File& input)
{
    juce::AudioFormatManager formats;
    formats.registerBasicFormats();
    Reader reader(formats.createReaderFor(input));
    if(!reader || reader->sampleRate<8000 || reader->sampleRate>192000 ||
       reader->numChannels<1 || reader->numChannels>2)
        throw std::runtime_error("A source part is not valid mono/stereo audio at 8 to 192 kHz.");
    return reader;
}

Writer writer(const File& path,double rate,int channels)
{
    juce::WavAudioFormat wav;
    std::unique_ptr<juce::OutputStream> stream(path.createOutputStream());
    if(stream)
    {
        const auto options=juce::AudioFormatWriterOptions().withSampleRate(rate)
            .withNumChannels(channels).withBitsPerSample(32)
            .withSampleFormat(juce::AudioFormatWriterOptions::SampleFormat::floatingPoint);
        if(auto out=wav.createWriterFor(stream,options))return out;
    }
    throw std::runtime_error("Unable to write temporary source parts. Check free disk space.");
}

void decode(const File& source,const File& output,ImportTiming timing,const Update& update)
{
    // Match the sequencer's gapless MP3 decoding, including leading silence.
    auto reader=open(source);
    auto out=writer(output,reader->sampleRate,int(reader->numChannels));
    constexpr int block=65536;
    juce::AudioBuffer<float> buffer(2,block),carry;
    int64 cursor=0;
    while(cursor<timing.length)
    {
        update(.06*cursor/timing.length,"Decoding audio for separation");
        const auto count=int(std::min<int64>(block,timing.length-cursor));
        if(!importRead(*reader,buffer,cursor,timing.start,timing.length,carry,cursor,0) ||
           !out->writeFromAudioSampleBuffer(buffer,0,count))
            throw std::runtime_error("Cannot decode source for separation.");
    }
}

juce::StringArray interpreters()
{
    juce::StringArray paths;
    auto add=[&](const File& path) {
        if(path.existsAsFile())paths.addIfNotAlreadyThere(path.getFullPathName());
    };
    const auto chosen=juce::SystemStats::getEnvironmentVariable("MUTAGEN_PYTHON","");
    if(chosen.isNotEmpty())
    {
        if(File::isAbsolutePath(chosen))add(File(chosen));
        return paths;
    }
    const auto app=File::getSpecialLocation(File::currentExecutableFile).getParentDirectory();
   #if JUCE_WINDOWS
    add(app.getChildFile("separation/python.exe"));
    add(app.getChildFile("separation/Scripts/python.exe"));
    const auto local=juce::SystemStats::getEnvironmentVariable("LOCALAPPDATA","");
    for (const auto& version:{"310","311","312","313","314","39"})
    {
        const auto exe=String("Python")+version+"/python.exe";
        if(File::isAbsolutePath(local))add(File(local).getChildFile("Programs/Python/"+exe));
        add(File::getSpecialLocation(File::globalApplicationsDirectory).getChildFile(exe));
    }
   #else
    add(app.getChildFile("separation/bin/python3"));
    for(auto* path:{"/opt/homebrew/bin/python3","/usr/local/bin/python3","/usr/bin/python3"})add(File(path));
   #endif
    return paths;
}

struct Worker
{
    juce::ChildProcess process;
    ~Worker()
    {
        if(process.isRunning())
        {
            process.kill();
            process.waitForProcessToFinish(2500);
        }
    }
};
} // namespace

Session::~Session()
{
    if(scratch!=File())scratch.deleteRecursively();
}

void Session::collect(const File& folder,double seconds)
{
    if(!folder.isDirectory())throw std::runtime_error("Choose a folder containing time-aligned WAV or FLAC stems.");
    for(auto* name:{"drums","bass","piano","guitar","vocals","other"})
    {
        for(auto* ext:{".wav",".flac",".aiff",".aif"})
        {
            auto path=folder.getChildFile(String(name)+ext);
            if(!path.existsAsFile())continue;
            auto reader=open(path);
            const auto size=importTiming(path,*reader).length/reader->sampleRate;
            if(std::abs(size-seconds)>.025)
                throw std::runtime_error("Stem length differs from the input. Export aligned stems from the same start to end.");
            files.push_back({name,path});
            break;
        }
    }
    if(files.empty())
        throw std::runtime_error("No aligned drums, bass, piano, guitar, vocals or other WAV/FLAC stems found.");
}

bool Session::demucs(const File& input,ImportTiming timing,double seconds,Mode mode,const Update& update)
{
    const auto python=interpreters();
    detail="Local Demucs unavailable. Install the offline model or set MUTAGEN_PYTHON.";
    if(python.isEmpty())return false;
    const auto worker=scratch.getChildFile("separate.py"), audio=scratch.getChildFile("source.wav");
    if(!worker.replaceWithData(MutagenStemWorker::separate_py,MutagenStemWorker::separate_pySize))
        throw std::runtime_error("Cannot initialise the local separation worker.");
    decode(input,audio,timing,update);
    const String request=mode==Mode::demucs4?"htdemucs":mode==Mode::demucs6?"htdemucs_6s":"auto";
    const auto progress=scratch.getChildFile("progress"),error=scratch.getChildFile("error"),
               done=scratch.getChildFile("done");
    for(auto& executable:python)
    {
        error.deleteFile();
        Worker child;
        if(!child.process.start(juce::StringArray{executable,"-I",worker.getFullPathName(),
                    audio.getFullPathName(),scratch.getFullPathName(),request},0))continue;
        const auto began=juce::Time::getMillisecondCounterHiRes();
        while(child.process.isRunning())
        {
            const double elapsed=(juce::Time::getMillisecondCounterHiRes()-began)/1000.;
            const double step=progress.loadFileAsString().getIntValue()*.001;
            update(.06+.93*std::clamp(step,0.,1.),"Separating instruments locally with Demucs");
            if(elapsed>std::max(180.,seconds*16.))
            {
                detail="The local Demucs worker timed out.";
                return false;
            }
            child.process.waitForProcessToFinish(130);
        }
        if(done.existsAsFile())
        {
            auto lines=juce::StringArray::fromLines(done.loadFileAsString());
            method=lines[0]=="htdemucs_6s"?"demucs-6":"demucs-4";
            detail=lines[0]+" / "+lines[1].toUpperCase();
            collect(scratch,seconds);
            audio.deleteFile();
            return true;
        }
        auto message=error.loadFileAsString().trim();
        if(message.isNotEmpty() && !message.startsWith("Missing Python package"))
            detail=message.substring(0,240);
        // A partial set from a failed process must never be mistaken for
        // valid, aligned audio from a subsequent invocation.
        if(progress.existsAsFile() || scratch.getChildFile("drums.wav").existsAsFile())break;
    }
    audio.deleteFile();
    return false;
}

// When only a pulsed bass drum and a panned instrument are present, two
// independent linear equations recover the pair at the original sample
// rate. Reject diffuse or correlated channels and non-repeating attacks.
// These are analysis files, never imported samples.
bool Session::separatePair(const File& input,ImportTiming timing,const performance::Arrangement& guide,
                           const performance::Signal& signal,const std::vector<float>& positions,const Update& update)
{
    if(positions.size()!=2 || guide.lines.size()<2 || guide.lines.size()>4 ||
       !guide.lines.front().drums || signal.side.empty())return false;
    const auto& kit=guide.lines.front();
    const auto kick=std::count_if(kit.notes.begin(),kit.notes.end(),[](auto& n){return n.key==0;});
    if(kick<4 || kick<kit.notes.size()*.86)return false;
    const auto p=positions[0],q=positions[1];
    if(q-p<.09f)return false;
    const auto sweep=performance::sweep::analyse(signal,kit);
    if(!sweep || sweep.hits<3 || sweep.error>.022)return false;
    double aa=0,ab=0,bb=0,tailA=0,tailB=0;
    size_t h=0;
    int hit=-100000;
    const int duration=int(16000.*(sweep.hold+sweep.release+.018));
    for(int i=0;i<int(signal.mid.size());i+=4)
    {
        while(h<kit.notes.size() && kit.notes[h].start*16<=i+48)
        {
            if(kit.notes[h].key==0)hit=kit.notes[h].start*16;
            ++h;
        }
        const double a=(signal.side[size_t(i)]+q*signal.mid[size_t(i)])/(q-p);
        const double b=signal.mid[size_t(i)]-a;
        aa+=a*a;ab+=a*b;bb+=b*b;
        if(i>hit+duration){tailA+=a*a;tailB+=b*b;}
    }
    if(std::min(aa,bb)<.0007*std::max(aa,bb) || std::abs(ab)>.13*std::sqrt(aa*bb))return false;
    const auto aRatio=tailA/(aa+1.e-16),bRatio=tailB/(bb+1.e-16);
    if(std::min(aRatio,bRatio)>.044 || std::max(aRatio,bRatio)<.115)return false;
    const bool first=aRatio<bRatio;
    auto reader=open(input);
    if(reader->numChannels!=2)return false;
    files={{"drums",scratch.getChildFile("drums.wav"),-1,true},
           {"melody",scratch.getChildFile("melody.wav"),-1,true}};
    auto drum=writer(files[0].path,reader->sampleRate,2),music=writer(files[1].path,reader->sampleRate,2);
    constexpr int block=32768;
    juce::AudioBuffer<float> buffer(2,block),carry,x(2,block),y(2,block);
    int64 cursor=0;
    while(cursor<timing.length)
    {
        update(double(cursor)/timing.length,"Separating the kick and instrument at their stereo positions");
        const int n=int(std::min<int64>(block,timing.length-cursor));
        if(!importRead(*reader,buffer,cursor,timing.start,timing.length,carry,cursor,0))
            throw std::runtime_error("Cannot decode the stereo pair.");
        for(int i=0;i<n;++i)
        {
            const auto l=buffer.getSample(0,i),r=buffer.getSample(1,i);
            const auto mid=.5f*(l+r);
            const auto a=(.5f*(l-r)+q*mid)/(q-p);
            const auto b=mid-a;
            x.setSample(0,i,a*(1-p));x.setSample(1,i,a*(1+p));
            y.setSample(0,i,b*(1-q));y.setSample(1,i,b*(1+q));
        }
        if(!drum->writeFromAudioSampleBuffer(first?x:y,0,n) ||
           !music->writeFromAudioSampleBuffer(first?y:x,0,n))
            throw std::runtime_error("Cannot write the separated stereo pair.");
    }
    method="stereo-pair";
    detail="Separated a repeating kick and a second source at two stable stereo positions.";
    return true;
}

void Session::prepare(const File& input,ImportTiming timing,double seconds,Mode mode,
                      const File& preSeparated,const performance::Arrangement& guide,
                      const performance::SourceMap* map,const Update& update,const std::vector<float>& positions,
                      const performance::Signal* original,bool stereoAccompaniment)
{
    if(preSeparated!=File())
    {
        collect(preSeparated,seconds);
        method="provided";
        return;
    }
    auto temp=File::getSpecialLocation(File::tempDirectory);
    const int64 needed=int64(seconds*44100*2*4*7)+timing.length*8+64000000;
    const auto free=temp.getBytesFreeOnVolume();
    if(free>0 && free<needed)
    {
        detail="Insufficient temporary disk space for source separation.";
        if(mode==Mode::automatic)return;
        throw std::runtime_error(detail.toStdString());
    }
    const auto path=temp.getChildFile("Mutagen-"+juce::Uuid().toString());
    if(path.exists() || path.createDirectory().failed())
        throw std::runtime_error("Cannot create a temporary folder for source separation.");
    scratch=path;
    if(original && !stereoAccompaniment && (mode==Mode::automatic || mode==Mode::native) &&
       separatePair(input,timing,guide,*original,positions,update))return;
    // Several isolated, phase-coherent stage positions carry more
    // information than a single accompaniment bus. The ordinary song
    // separator is still used for kits, diffuse mixes and explicit modes.
    if(mode==Mode::automatic && positions.size()>=2 && positions.size()<=7 &&
       std::none_of(guide.lines.begin(),guide.lines.end(),[](auto& line){return line.drums;}))
        mode=Mode::native;
    if(mode!=Mode::native && demucs(input,timing,seconds,mode,update))return;
    if(mode==Mode::demucs4 || mode==Mode::demucs6)
        throw std::runtime_error(detail.toStdString());
    method="native";
    native(input,timing,guide,map,update,positions,stereoAccompaniment);
}


namespace
{
using namespace performance;
using Buffer = juce::AudioBuffer<float>;
struct Band
{
    const Line* guide = nullptr;
    Writer output;
    Buffer tail;
    std::vector<float> mask;
    float position=0, variance=.018f;
    using Complex=juce::dsp::Complex<float>;
    std::vector<std::array<Complex,2>> stereo;
    size_t firstNote=0;

    // The first transcription supplies approximate partials, register,
    // pan and note edges. No guide MIDI or audio gets copied to the output.
    void footprint(double ms,float binWidth)
    {
        std::fill(mask.begin(),mask.end(),0.f);
        if(!guide)return;
        auto& notes=guide->notes;
        while(firstNote<notes.size() && notes[firstNote].end+280<ms)++firstNote;
        for(size_t i=firstNote;i<notes.size() && notes[i].start<ms+52.;++i)
        {
            const auto& e=notes[i];
            if(e.end+280<ms)continue;
            const float time=std::clamp(1.f-float(ms-e.end)/290.f,.02f,1.f)
                            *std::clamp(1.f+float(ms-e.start)/54.f,.01f,1.f);
            const auto weight=time*(.3f+.7f*e.confidence);
            const auto f=440.f*std::exp2((e.key-69.f)/12.f);
            for(size_t h=0;h<24;++h)
            {
                float center=f*float(h+1)/binWidth;
                if(center>=mask.size()+3)break;
                const auto width=1.55f+.008f*center;
                const float amplitude=weight*(.19f/std::sqrt(float(h+1))
                                      +(h<e.partials.size()?e.partials[h]:.04f));
                const auto stop=std::min(int(mask.size()),int(center+width*2.2f)+1);
                for(int k=std::max(0,int(center-width*2.2f));k<stop;++k)
                {
                    float d=(k-center)/width;
                    mask[size_t(k)]+=amplitude/(1.f+1.6f*d*d);
                }
            }
        }
    }
};

// For sources panned to stable, distinct positions, a complex ratio can
// distinguish instruments even when both play the same note. Estimate
// relative energy from neighbouring bins, then solve the 2 x 2 covariance
// system. Each pass redistributes the original mix. Carry the residual
// side signal through rather than discarding ambience or boosting noise.
void splitPositions(std::vector<Band>& parts,const Band::Complex* left,
                    const Band::Complex* right,int bins)
{
    const size_t count=parts.size();
    float gap=1.f;
    for(size_t i=1;i<count;++i)gap=std::min(gap,parts[i].position-parts[i-1].position);
    if(count==2 && gap>.24f)
    {
        // When two point sources alone explain the L/R ratio the system
        // has a unique solution. An iterative shrinkage mask would keep
        // some of the louder player's harmonics in the softer channel.
        for(int k=0;k<bins;++k)
        {
            const auto m=.5f*(left[k]+right[k]);
            const auto s=.5f*(right[k]-left[k]);
            const auto a=(parts[1].position*m-s)/gap;
            const auto b=m-a;
            const float p=parts[0].position,q=parts[1].position;
            parts[0].stereo[size_t(k)]={a*(1-p),a*(1+p)};
            parts[1].stereo[size_t(k)]={b*(1-q),b*(1+q)};
        }
        return;
    }
    const float penalty=std::clamp(gap*.054f,.0016f,.0044f);
    for(int k=0;k<bins;++k)
    {
        const auto mid=.5f*(left[k]+right[k]);
        const auto side=.5f*(right[k]-left[k]);
        const auto amplitude=std::abs(mid);
        const auto limit=amplitude*penalty+1.e-8f;
        float total=0;
        for(auto& p:parts)
        {
            const float q=limit/(std::abs(side-p.position*mid)+limit);
            const float a=q*q*q;
            total+=a;
            p.mask[size_t(k)]=a;
        }
        for(auto& p:parts)p.mask[size_t(k)]*=amplitude/(total+1.e-20f);
    }
    for(int pass=0;pass<4;++pass)
    {
        for(auto& p:parts)
        {
            float sum=0;
            for(int k=0;k<bins;++k)
            {
                if(!k)for(int j=0;j<4;++j)sum+=p.mask[size_t(j)];
                else
                {
                    if(k>3)sum-=p.mask[size_t(k-4)];
                    if(k+3<bins)sum+=p.mask[size_t(k+3)];
                }
                const float smooth=.36f*p.mask[size_t(k)]+.09143f*std::max(0.f,sum);
                p.stereo[size_t(k)][0]=smooth*smooth;
            }
        }
        for(int k=0;k<bins;++k)
        {
            const size_t j=size_t(k);
            const auto m=.5f*(left[k]+right[k]),s=.5f*(right[k]-left[k]);
            float total=0;
            for(auto& p:parts)total+=p.stereo[j][0].real();
            const auto noise=total*1.e-6f+1.e-22f;
            const auto normal=1.f/(total+count*noise);
            float centre=0;
            for(auto& p:parts)
            {
                p.mask[j]=(p.stereo[j][0].real()+noise)*normal;
                centre+=p.position*p.mask[j];
            }
            float variance=0;
            for(auto& p:parts)
            {
                const auto d=p.position-centre;
                variance+=p.mask[j]*d*d;
            }
            const float floor=pass<2?.000041f:.000002f;
            const auto remainder=s-centre*m;
            const auto correction=remainder/(variance+floor);
            const auto cover=std::min(1.f,(std::abs(m)+std::abs(s)+1.e-9f)*2.4f /
                                         (std::abs(correction)*std::sqrt(variance)+1.e-9f));
            const auto leftOver=remainder-cover*variance*correction;
            for(auto& p:parts)
            {
                const auto estimate=p.mask[j]*(m+cover*(p.position-centre)*correction);
                const auto side=p.position*estimate+p.mask[j]*leftOver;
                p.mask[j]=std::abs(estimate);
                p.stereo[j]={estimate-side,estimate+side};
            }
        }
    }
}
} // namespace

void Session::native(const File& input,ImportTiming timing,const performance::Arrangement& song,
                     const performance::SourceMap* map,const Update& update,const std::vector<float>& positions,
                     bool stereoAccompaniment)
{
    // Native local fallback. Stereo-coherent, soft STFT masks. The masks sum
    // to one at each bin. Sqrt-Hann analysis/synthesis and 75% overlap keep
    // attacks aligned, even on short clips and across input buffer boundaries.
    using namespace performance;
    using Complex=juce::dsp::Complex<float>;
    auto reader=open(input);
    const double sr=reader->sampleRate;
    const bool hasKit=std::any_of(song.lines.begin(),song.lines.end(),[](auto& line){return line.drums;});
    const bool spatial=!hasKit && reader->numChannels==2 && positions.size()>=2 && positions.size()<=7;
    const int order=std::clamp(int(std::round(std::log2(sr*(spatial?.208:.088)))),10,14);
    const int size=1<<order, stride=size/4, bins=size/2+1;
    const float hz=float(sr/size);
    const auto channels=int(reader->numChannels);
    juce::dsp::FFT fft(order);
    std::vector<Band> bandsOut;
    auto add=[&](String name,const Line* line)
    {
        const auto path=scratch.getChildFile("part"+String(int(files.size()))+".wav");
        files.push_back({name,path,line?line->family:-1});
        auto& b=bandsOut.emplace_back();
        b.guide=line;
        b.output=writer(path,sr,channels);
        b.tail.setSize(channels,size);
        b.tail.clear();
        b.mask.resize(size_t(bins));
        if(channels==2)
        {
            b.stereo.resize(size_t(bins));
            if(line)
            {
                b.position=std::tan(std::clamp(line->pan,-.90f,.90f)*.78539816f);
                const float diffuse=std::max(0.f,line->width*line->width-b.position*b.position);
                b.variance=.0048f+std::min(.08f,.54f*diffuse);
            }
        }
    };
    if(!spatial && (hasKit || song.lines.size()<2))add("drums",hasKit?&song.lines[0]:nullptr);
    const size_t start=bandsOut.size();
    int bass=-1;
    if(spatial)
    {
        for(float p:positions)
        {
            add("position "+String(int(bandsOut.size()+1)),nullptr);
            files.back().spatial=true;
            files.back().position=bandsOut.size()-1;
            bandsOut.back().position=p;
        }
        if(stereoAccompaniment)
        {
            add("stereo accompaniment",nullptr);
            files.back().spatial=true;
            files.back().position=positions.size();
        }
    }
    else for(auto& line:song.lines)
    {
        if(line.drums)continue;
        const bool low=isBass(line.family);
        if(low && bass<0)bass=int(bandsOut.size());
        add(low && bass==int(bandsOut.size()) ? String("bass") :
            String(instrumentName(line.family)).replace("AI ","").toLowerCase(),&line);
    }
    if(bandsOut.size()==start || (bass>=0 && bandsOut.size()==start+1))add("other",nullptr);
    std::vector<float> window(size_t(size),0.f),history(size_t(bins),0.f);
    std::vector<float> locations(size_t(bins),0.f);
    for(int j=1;j<bins;++j)
        locations[size_t(j)]=std::clamp(57.f+12.f*std::log2(j*hz/440.f),0.f,106.999f);
    for(int i=0;i<size;++i)
    {
        const float x=std::sin(juce::MathConstants<float>::pi*(i+.5f)/size);
        window[size_t(i)]=spatial?.81649658f*x*x:.70710678f*x;
    }
    Buffer pcm(2,size),carry;
    juce::HeapBlock<Complex> x(size),y(size),left(size),right(size);
    std::unique_ptr<DirectionalMasks> direction;
    if(spatial && (positions.size()>2 || stereoAccompaniment))
        direction=std::make_unique<DirectionalMasks>(positions,bins,stereoAccompaniment);
    const int64 delay=direction?DirectionalMasks::lookahead*stride:0;
    int64 cursor=0;
    for(int64 readPos=-int64(size-stride);readPos<timing.length+delay;readPos+=stride)
    {
        const auto pos=readPos-delay;
        if(pos%(stride*12)==0)
            update(std::max(0.,double(pos)/timing.length),"Separating parts by timing, pitch and stereo position");
        pcm.clear();
        if(cursor<timing.length && !importRead(*reader,pcm,readPos,timing.start,timing.length,carry,cursor,size-stride))
            throw std::runtime_error("Error decoding the recording for source separation.");
        if(readPos<timing.length && cursor==timing.length && readPos+size-stride>=timing.length)
        {
            // Once read-ahead reaches the end, continue shifting the valid
            // tail through the analysis window while zero-padding on the right.
            const auto leftSamples=int(timing.length-readPos);
            for(int c=0;c<channels;++c)
                pcm.copyFrom(c,0,carry,c,carry.getNumSamples()-leftSamples,leftSamples);
        }
        for(int c=0;c<channels;++c)
        {
            for(int j=0;j<size;++j)x[j]=pcm.getSample(c,j)*window[size_t(j)];
            fft.perform(x,c?right:left,false);
        }
        const double ms=1000.*(pos+size/2)/sr;
        const SourceFrame* frame=nullptr;
        if(map && !map->frames.empty())
            frame=&map->frames[size_t(std::clamp(int(std::round(ms/20.)),0,int(map->frames.size())-1))];
        if(direction)
        {
            if(!direction->advance(readPos<timing.length?left.getData():nullptr,right.getData(),bandsOut))
                continue;
        }
        else if(spatial)splitPositions(bandsOut,left.getData(),right.getData(),bins);
        else for(size_t i=start;i<bandsOut.size();++i)bandsOut[i].footprint(ms,hz);
        float hit=0,kick=0;
        if(start && hasKit)
        {
            const auto& kit=song.lines.front().notes;
            auto& now=bandsOut[0].firstNote;
            while(now<kit.size() && kit[now].start+310<ms)++now;
            for(size_t i=now;i<kit.size() && kit[i].start<ms+44;++i)
            {
                const auto& e=kit[i];
                const auto d=float(ms-e.start);
                const auto pulse=e.confidence*std::exp(-std::abs(d)/(d<0?20.f:(e.key==0?104.f:62.f)));
                hit=std::max(hit,pulse);
                if(e.key==0)kick=std::max(kick,pulse);
            }
        }
        for(int j=0;!spatial && j<bins;++j)
        {
            size_t k=size_t(j);
            const float l=std::abs(left[j]),r=channels==1?l:std::abs(right[j]);
            const float freq=j*hz;
            const float level=l+r;
            const float pan=(l-r)/(level+1.e-9f);
            const float key=locations[k];
            const size_t note=size_t(key);
            auto learned=[&](int family)
            {
                if(!frame || family<0)return 0.f;
                const size_t group=size_t(sourceGroup(family));
                const auto a=frame->shares[note][group],b=frame->shares[note+1][group];
                return (a+(b-a)*(key-float(note)))/255.f;
            };
            const float novelty=std::max(0.f,1.f-history[k]/(level+1.e-9f));
            history[k]+=(level-history[k])*(level>history[k]?.53f:.27f);
            float sum=0;
            for(size_t i=start;i<bandsOut.size();++i)
            {
                auto& b=bandsOut[i];
                const float p=b.guide?b.guide->pan:0.f;
                const float error=pan+.78f*p;
                const float alignment=1.f/(1.f+31.f*error*error);
                const float base=int(i)==bass ? (freq<130?.16f:.0015f) :
                                               (bass>=0 && freq<115?.004f:.035f);
                const float feature=learned(b.guide?b.guide->family:-1);
                const float fingerprint=base+b.mask[k]*b.mask[k]*4.4f;
                const float support=frame && b.guide ? .44f*fingerprint+
                    (.19f+1.22f*std::sqrt(fingerprint))*feature : fingerprint;
                const auto weight=support*(.14f+.86f*alignment);
                b.mask[k]=weight;
                sum+=weight;
            }
            if(start)
            {
                const float high=freq>4500.f?1.4f:freq>2000.f?.55f:.22f;
                const float support=hasKit?hit:novelty*novelty*.12f;
                const float transient=.0003f+support*(.12f+high*(novelty+.22f))+
                                      (freq<134.f?kick*(.42f+.54f*novelty):0.f);
                const float energy=frame ? .54f*transient+learned(machine)*(.61f+.48f*novelty) : transient;
                bandsOut.front().mask[k]=energy;
                sum+=energy;
            }
            for(auto& b:bandsOut)b.mask[k]/=std::max(1.e-12f,sum);
            if(channels==2)
            {
                // Two sources sharing the same partial can have different
                // stereo positions. In mid/side space, each contributes a
                // covariance proportional to [[1,p],[p,p*p+variance]].
                // Apply the multichannel Wiener estimate, retaining a soft
                // mask for diffuse sound. The estimates sum to the input.
                float centre=0,sidePower=0;
                for(const auto& b:bandsOut)
                {
                    centre+=b.mask[k]*b.position;
                    sidePower+=b.mask[k]*(b.position*b.position+b.variance);
                }
                const auto m=.5f*(left[j]+right[j]);
                const auto s=.5f*(right[j]-left[j]);
                const auto difference=s-centre*m;
                const auto inverse=1.f/std::max(.004f,sidePower-centre*centre);
                const auto scale=std::sqrt(inverse)*std::abs(difference);
                const auto weight=.86f*std::min(1.f,(level+1.e-9f)/(scale+1.e-9f));
                const auto residual=difference*inverse;
                for(auto& b:bandsOut)
                {
                    const auto p=b.position;
                    const auto correction=(p-centre)*residual;
                    const auto mid=m+weight*correction;
                    const auto side=s+weight*(p*(m+correction)+b.variance*residual-s);
                    b.stereo[k]={b.mask[k]*(mid-side),b.mask[k]*(mid+side)};
                }
            }
        }
        for(auto& b:bandsOut)
        {
            for(int c=0;c<channels;++c)
            {
                if(channels==1)
                    for(int j=0;j<size;++j)x[j]=left[j]*b.mask[size_t(std::min(j,size-j))];
                else
                {
                    for(int j=0;j<bins;++j)x[j]=b.stereo[size_t(j)][size_t(c)];
                    for(int j=bins;j<size;++j)x[j]=std::conj(x[size-j]);
                }
                fft.perform(x,y,true);
                auto* tail=b.tail.getWritePointer(c);
                for(int j=0;j<size;++j)tail[j]+=window[size_t(j)]*y[j].real();
            }
            if(pos>=0 && !b.output->writeFromAudioSampleBuffer(b.tail,0,int(std::min<int64>(stride,timing.length-pos))))
                throw std::runtime_error("Cannot save the temporary instrument separation.");
            for(int c=0;c<channels;++c)
            {
                auto* p=b.tail.getWritePointer(c);
                std::memmove(p,p+stride,size_t(size-stride)*sizeof(float));
                std::fill(p+size-stride,p+size,0.f);
            }
        }
    }
}
} // namespace aims::rebuild::stems
