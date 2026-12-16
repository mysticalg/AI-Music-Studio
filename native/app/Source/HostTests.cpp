#include "NativeVstHostSession.h"
#include "../../analysis/Monitor.h"
#include "../../vst3host/Source/InsertSnapshot.h"
#include <juce_audio_formats/juce_audio_formats.h>
#include <iostream>
#include <stdexcept>

namespace
{
using namespace juce;
using namespace aims;
void check(bool ok,const String& message)
{
    if(!ok)throw std::runtime_error(message.toStdString());
}
void require(Result result) {check(result.wasOk(),result.getErrorMessage());}

var inspect(const File& plugin)
{
    AudioPluginFormatManager formats;
    auto vst=std::make_unique<VST3PluginFormat>();
    OwnedArray<PluginDescription> descriptions;
    vst->findAllTypesForFile(descriptions,plugin.getFullPathName());
    formats.addFormat(std::move(vst));
    check(!descriptions.isEmpty(),"VST3 not found: "+plugin.getFileName());
    String error;
    auto instance=formats.createPluginInstance(*descriptions[0],48000,128,error);
    check(instance!=nullptr,error);
    instance->disableNonMainBuses();
    instance->setRateAndBufferSizeDetails(48000,128);
    instance->prepareToPlay(48000,128);
    mutagen::InsertSnapshot watch;
    watch.start(*instance);
    check(!watch.controls.empty(),"Unrecognised host parameters on "+plugin.getFileName());
    check(watch.changes(*instance).isVoid(),"Default patch dirtied the project");
    AudioBuffer<float> buffer(2,128);
    MidiBuffer midi;
    buffer.clear();
    instance->setCurrentProgram(2);
    instance->processBlock(buffer,midi);
    auto state=watch.changes(*instance);
    check(state.isObject() && state.hasProperty("Studio Bypass"),"Missed program change for "+plugin.getFileName());
    check(!state.hasProperty("Program") && !state.hasProperty("Factory Presets"),"Program selector in saved settings");
    auto& first=watch.controls.front();
    auto* knob=instance->getParameters()[first.index];
    knob->beginChangeGesture();knob->setValueNotifyingHost(.37f);knob->endChangeGesture();
    instance->processBlock(buffer,midi);
    state=watch.changes(*instance);
    check(state.isObject() && std::abs(double(state[Identifier(first.name)])-37.)<.002,"Host gesture readback");
    check(watch.changes(*instance).isVoid(),"Repeated edit");
    instance->releaseResources();
    return state;
}

void makeWave(const File& file)
{
    AudioBuffer<float> data(2,48000);
    for(int i=0;i<48000;++i)
    {
        data.setSample(0,i,.18f*std::sin(float(MathConstants<double>::twoPi*375.*i/48000.)));
        data.setSample(1,i,.14f*std::cos(float(MathConstants<double>::twoPi*750.*i/48000.)));
    }
    std::unique_ptr<OutputStream> stream=file.createOutputStream();
    auto writer=WavAudioFormat{}.createWriterFor(stream,AudioFormatWriterOptions{}
        .withSampleRate(48000).withNumChannels(2).withBitsPerSample(24));
    check(writer && writer->writeFromAudioSampleBuffer(data,0,48000),"Test source");
}

std::vector<float> render(const ProjectState& project,bool monitor)
{
    NativeVstHostSession renderer(true);
    require(renderer.ensureCreated(48000,256));
    require(renderer.setAudioEngineState(project));
    auto* feed=renderer.mixAnalyser();
    check(feed!=nullptr,"No analyser bridge");
    if(monitor)feed->select(0,{1,1,0});
    require(renderer.startAudioEngine(0));
    std::vector<float> result;
    float level=0,original=0,difference=0;
    for(int block=0;block<120;++block)
    {
        AudioBuffer<float> buffer(2,256);
        require(renderer.renderBridgeBlock(buffer.getWritePointer(0),buffer.getWritePointer(1),256));
        int i=0;
        const int read=feed->drain([&](const mutagen::analysis::MixFrame& sample)
        {
            check(sample.master.l==buffer.getSample(0,i) && sample.master.r==buffer.getSample(1,i),
                  "Master tap differs from playback");
            if(block>8)
            {
                check(std::abs(2.f*sample.track.l-sample.folder.l)<.00001f &&
                      std::abs(2.f*sample.track.r-sample.folder.r)<.00001f,
                      "Folder tap does not match the selected post-fader channels");
                original=jmax(original,sample.track.peak());
                difference=jmax(difference,std::abs(sample.master.l-sample.folder.l));
            }
            ++i;
        });
        check(read==(monitor?256:0),"Wrong subscription or chunk size");
        for(int c=0;c<2;++c)
        {
            level=jmax(level,buffer.getMagnitude(c,0,256));
            result.insert(result.end(),buffer.getReadPointer(c),buffer.getReadPointer(c)+256);
        }
    }
    check(level>.01f,"Silent test mix");
    if(monitor)check(original>.01f && difference>.01f,"Track or master monitor did not reflect processing");
    return result;
}

void verify(const File& plugins,const File& tmp)
{
    const auto delay=plugins.getChildFile("AI Delay.vst3");
    const auto state=inspect(delay);
    int others=0;
    for(const auto* name:{"AI Reverb","AI Chorus","AI Flanger","AI Phaser","AI Overdrive","AI Distortion",
                          "AI Compressor","AI Amp Emulator","AI Bit Crusher","AI Rhythm Gate",
                          "AI Graphic EQ","AI Parametric EQ","AI Gated Room"})
    {
        inspect(plugins.getChildFile(String(name)+".vst3"));
        ++others;
    }
    std::cout<<others+1<<" VST3 editors recognise program and knob changes"<<std::endl;
    auto wav=tmp.getNonexistentChildFile("Monitor source",".wav");
    auto path=tmp.getNonexistentChildFile("Monitor project",".aims");
    makeWave(wav);
    ProjectFileData original;
    auto& song=original.project;
    song.bpm=120;song.rightLocatorTick=1920;
    song.vstRack.push_back({"AI Delay",delay.getFullPathName(),"AI Delay",false,true});
    song.trackFolders.push_back({"A","Test"});
    for(int i=0;i<3;++i)
    {
        TrackState track;
        track.name="Track "+String(i+1);track.trackType="sample";
        track.folderId=i<2?"A":"";track.volume=i<2?.55:.18;
        song.tracks.push_back(track);
        song.sampleClips.push_back({wav.getFullPathName(),i,0.,1.,0.,1.,48000});
    }
    song.masterFxChain.add("AI Delay");
    insertSettings::write(song.masterFxParameters,song.masterFxChain,0,state);
    song.recalculateTimeFields();
    require(saveProjectFile(path,original));
    ProjectFileData loaded;
    require(loadProjectFile(path,loaded));
    const auto stored=insertSettings::read(loaded.project.masterFxParameters,loaded.project.masterFxChain,0);
    check(std::abs(double(stored["Delay Feedback"])-double(state["Delay Feedback"]))<.001,"Recall from disk");
    auto a=render(loaded.project,false);
    auto b=render(loaded.project,true);
    check(a==b,"Opening analyser changed the samples");
    loaded.project.masterFxParameters=var{};
    auto c=render(loaded.project,false);
    check(a!=c,"Master settings did not reach the live VST3");
    check(wav.deleteFile() && path.deleteFile(),"Cleanup");
}
}
int main(int argc,char** argv)
{
    juce::ScopedJuceInitialiser_GUI init;
    try
    {
        check(argc==2,"Pass the directory containing the 14 VST3 effects");
        verify(juce::File::getCurrentWorkingDirectory().getChildFile(juce::String::fromUTF8(argv[1])),
               juce::File::getSpecialLocation(juce::File::tempDirectory));
        std::cout<<"Hosted effects, save, recall, playback and three signal taps passed\n";
        return 0;
    }
    catch(const std::exception& e){std::cerr<<"FAILED: "<<e.what()<<std::endl;return 1;}
}
