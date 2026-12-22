#include "NativeVstHostSession.h"
#include "../../analysis/Monitor.h"
#include "../../analysis/OfflineWorkers.h"
#include <chrono>
#include "../../vst3host/Source/InsertSnapshot.h"
#include <juce_audio_formats/juce_audio_formats.h>
#include <iostream>
#include <stdexcept>
void checkEditing(const juce::File&);
void checkPlaybackScroll(const juce::File&, const juce::File&);
void checkImportLayout(const juce::File&, const juce::File&);

namespace
{
using namespace juce;
using namespace aims;
void check(bool ok,const String& message)
{
    if(!ok)throw std::runtime_error(message.toStdString());
}
void require(Result result) {check(result.wasOk(),result.getErrorMessage());}

void checkOfflineWorkers()
{
    const auto owner=std::this_thread::get_id();
    mutagen::OfflineWorkers<2> pool(2);
    std::atomic<int> entered{0};
    bool caught=false;
    try
    {
        pool.each(2,[&](int){
            ++entered;
            const auto until=std::chrono::steady_clock::now()+std::chrono::seconds(3);
            while(entered<2 && std::chrono::steady_clock::now()<until)
                std::this_thread::yield();
            if(std::this_thread::get_id()!=owner)throw std::runtime_error("worker failure");
        });
    }
    catch(const std::runtime_error& e){caught=String(e.what())=="worker failure";}
    check(caught && entered==2,"Failed to run concurrently and propagate the worker error");
    for(int n=0;n<512;++n)
    {
        std::array<std::atomic<int>,23> hits{};
        const int tasks=n%24;
        pool.each(tasks,[&](int i){++hits.at(size_t(i));});
        for(int i=0;i<23;++i)
            check(hits[size_t(i)]==(i<tasks?1:0),"Missed or repeated offline job");
    }
    mutagen::OfflineWorkers<4,12> serial(1);
    int next=0;
    serial.each(32,[&](int i){
        check(std::this_thread::get_id()==owner && i==next++,"Serial fallback changed order");
    });
    check(next==32,"Serial fallback missed work");
}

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

void makeWave(const File& file,bool click=false)
{
    AudioBuffer<float> data(2,48000);
    for(int i=0;i<48000;++i)
    {
        data.setSample(0,i,.18f*std::sin(float(MathConstants<double>::twoPi*375.*i/48000.)));
        data.setSample(1,i,.14f*std::cos(float(MathConstants<double>::twoPi*750.*i/48000.)));
    }
    if (click)
    {
        data.clear();
        for (int c=0;c<2;++c) data.setSample(c,24000,.6f);
    }
    std::unique_ptr<OutputStream> stream=file.createOutputStream();
    auto writer=WavAudioFormat{}.createWriterFor(stream,AudioFormatWriterOptions{}
        .withSampleRate(48000).withNumChannels(2).withBitsPerSample(24));
    check(writer && writer->writeFromAudioSampleBuffer(data,0,48000),"Test source");
}

std::vector<float> render(const ProjectState& project,bool monitor,int blocks=120)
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
    for(int block=0;block<blocks;++block)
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

void checkLiveInserts(const File& delay,const File& wav)
{
    for (const int index : {0,-1})
    {
        ProjectState song;
        song.bpm=120;
        song.rightLocatorTick=1920;
        song.loopEnabled=false;
        song.metronomeEnabled=false;
        song.vstRack.push_back({"AI Delay",delay.getFullPathName(),"AI Delay",false,true});
        auto& track=song.tracks.emplace_back();
        track.trackType="sample";
        song.sampleClips.push_back({wav.getFullPathName(),0,0.,1.,0.,1.,48000});
        song.recalculateTimeFields();
        NativeVstHostSession host(true);
        require(host.ensureCreated(48000,256));
        require(host.setAudioEngineState(song));
        require(host.startAudioEngine(0));
        int frame=0;
        const auto play=[&](int blocks)
        {
            float level=0;
            for (int i=0; i<blocks; ++i)
            {
                float l[256],r[256];
                require(host.renderBridgeBlock(l,r,256));
                frame+=256;
                level=0;
                for (int j=0; j<256; ++j)
                {
                    check(std::isfinite(l[j]) && std::isfinite(r[j]),"Non-finite output during insert edit");
                    level=jmax(level,std::abs(l[j]),std::abs(r[j]));
                }
            }
            NativeVstHostSession::TransportSnapshot state;
            require(host.queryTransportSnapshot(state,false));
            check(state.audioEngineRunning && state.audioEnginePositionFrame==frame,"Live edit moved transport");
            return level;
        };
        auto& chain=index==0?track.vstFxChain:song.masterFxChain;
        auto& values=index==0?track.vstFxParameters:song.masterFxParameters;
        auto& bypass=index==0?track.vstFxSlotBypassed:song.masterFxSlotBypassed;
        const float dry=play(6);
        check(dry>.02f,"No dry audio in live insert check");
        const auto update=[&]{ require(host.editInserts(song,index)); };
        var echo(new DynamicObject());
        for (auto name:{"FX Mix","Timing Mode"})echo.getDynamicObject()->setProperty(name,100.);
        for (auto name:{"Timing Division","Delay Right Division"})
            echo.getDynamicObject()->setProperty(name,1100./18.);
        for (auto name:{"Delay Left Filter","Delay Right Filter","Delay Feedback"})
            echo.getDynamicObject()->setProperty(name,0.);
        chain.add("AI Delay");
        bypass.push_back(false);
        insertSettings::write(values,chain,0,echo);
        update();
        // A wet-only eighth-note echo cannot yet have produced a sample.
        check(play(10)<.05f*dry,"Insert did not take effect");
        bypass[0]=true;
        update();
        check(play(4)>.95f*dry,"Slot bypass did not restore dry audio");
        bypass[0]=false;
        update();
        check(play(6)<.05f*dry,"Slot enable did not return to wet audio");
        check(play(44)>.8f*dry,"Echo did not reach output");
        // Inserting a duplicate must preserve the first delay's memory.
        chain.add("AI Delay");
        bypass.push_back(true);
        insertSettings::initialise(values,chain,1);
        update();
        check(play(2)>.8f*dry,"Adding a second insert reset a playing effect");
        values=insertSettings::reorder(values,chain,1,0);
        bypass={true,false};
        update();
        check(play(2)>.8f*dry,"Reordering inserts reset a playing effect");
        values=insertSettings::reorder(values,chain,0,-1);
        chain.remove(0);
        bypass={false};
        update();
        check(play(2)>.8f*dry,"Removing another slot reset a playing effect");
        chain.clear();
        bypass.clear();
        update();
        check(play(4)>.95f*dry,"Removal did not restore dry audio");
        // A muted track can still be auditioned. Restore the saved mask
        // without preparing the graph again.
        track.mute=true;
        require(host.setProjectMix(song));
        check(play(6)<.05f*dry,"Muted track still audible");
        require(host.setProjectMix(song,0));
        check(play(6)>.95f*dry,"Explicit audition failed on a muted track");
        require(host.setProjectMix(song));
        check(play(6)<.05f*dry,"Audition leaked into the project mix");
        require(host.stopAudioEngine(true));
        std::cout<<(index==0?"Track":"Master")<<" live edits and audition passed at "<<frame<<" samples\n";
    }
}

void checkHostTiming(const File& delay,const File& tmp)
{
    const auto click=tmp.getNonexistentChildFile("Swing",".wav");
    makeWave(click,true);
    for (int place=0;place<3;++place)
    {
        ProjectState song;
        song.bpm=120;
        song.rightLocatorTick=1920;
        song.loopEnabled=false;
        song.quantizeDiv=8;
        song.vstRack.push_back({"AI Delay",delay.getFullPathName(),"AI Delay",false,true});
        song.tracks.emplace_back();
        auto& track=song.tracks.front();
        track.trackType="sample";
        song.sampleClips.push_back({click.getFullPathName(),0,0.,1.,0.,1.,48000});
        var state(new DynamicObject());
        auto& parameters=state.getDynamicObject()->getProperties();
        parameters.set("FX Mix",100.);
        parameters.set("Timing Mode",100.);
        parameters.set("Timing Division",1100./18.);
        parameters.set("Delay Right Division",1100./18.);
        parameters.set("Delay Left Filter",0.);
        parameters.set("Delay Right Filter",0.);
        parameters.set("Delay Feedback",40.);
        if (place==0)
        {
            track.vstFxChain.add("AI Delay");
            insertSettings::write(track.vstFxParameters,track.vstFxChain,0,state);
        }
        if (place==1)
        {
            auto& bus=song.sharedFxBuses.emplace_back();
            bus.id="test";
            bus.name="Test echo";
            bus.effect="AI Delay";
            bus.parameters=parameters;
            track.routingTarget=bus.id;
        }
        if (place==2)
        {
            song.masterFxChain.add("AI Delay");
            insertSettings::write(song.masterFxParameters,song.masterFxChain,0,state);
        }
        for (int swing : {0,50,100})
        {
            song.timing.amount=swing;
            song.recalculateTimeFields();
            auto samples=render(song,false,202);
            const int expected=36000+swing*40;
            int peak=-1;
            float value=0.f;
            const auto sample = [&](int i){return std::abs(samples[(size_t)(i/256*512+i%256)]);};
            for (int i=0;i<50400;++i)
                if (sample(i)>value){value=sample(i);peak=i;}
            const auto title=String(place==0?"Track":place==1?"Bus":"Master")+" "+String(swing)+"%";
            std::cout<<title<<" expected="<<expected<<" first="<<peak<<" second="<<sample(48000)<<std::endl;
            check(std::abs(peak-expected)<=1 && sample(48000)>.01f,"Swung VST3 repeats "+title);
        }
    }
    check(click.deleteFile(),"Swing test cleanup");
}

void checkVelocityPlayback(const File& instruments)
{
    const auto instrument = instruments.getChildFile("AI Clean Guitar.vst3");
    check(instrument.exists(),"Velocity tests require AI Clean Guitar");
    const auto play = [&](bool edit)
    {
        ProjectState song;
        song.bpm=120;
        song.rightLocatorTick=3840;
        auto& track=song.tracks.emplace_back();
        track.rackVst=instrument.getFullPathName();
        auto& pattern=song.midiPatterns.emplace_back();
        pattern.id="velocity";
        pattern.notes={{0,400,48,35},{480,400,48,35},{960,400,48,35},{1440,400,48,35}};
        auto& clip=song.midiSections.emplace_back();
        clip.patternId=pattern.id;
        clip.trackIndex=0;
        song.recalculateTimeFields();
        check(track.notes.size()==4,"Velocity test pattern missing");
        NativeVstHostSession engine(true);
        require(engine.ensureCreated(48000,256));
        require(engine.setAudioEngineState(song));
        require(engine.startAudioEngine(0));
        auto* edits=engine.velocityPreview();
        check(edits!=nullptr,"Missing preview bridge");
        AudioBuffer<float> buffer(2,256);
        std::vector<float> audio;
        for(int block=0;block<375;++block)
        {
            if(edit && block==22)
            {
                // A held note must continue unchanged. The next attack
                // follows the most recently supplied gesture, even before commit.
                edits->publish({{0,480,880,48,10}});
                edits->publish({{0,0,400,48,120},{0,480,880,48,120},{0,960,1360,48,120}});
            }
            if(edit && block==127)
            {
                // Release during the second note. Keep that held voice,
                // cancel the third edit, and commit the fourth.
                track.notes[0].velocity=120;
                track.notes[1].velocity=120;
                track.notes[3].velocity=120;
                require(engine.setAudioEngineTrackNotes(0,song,track));
                edits->publish({});
            }
            require(engine.renderBridgeBlock(buffer.getWritePointer(0),buffer.getWritePointer(1),256));
            audio.insert(audio.end(),buffer.getReadPointer(0),buffer.getReadPointer(0)+256);
        }
        return audio;
    };
    const auto dry=play(false), wet=play(true);
    const auto rms=[](const auto& data,int start,int count)
    {
        double energy=0;
        for(int i=start;i<start+count;++i)energy+=data[(size_t)i]*data[(size_t)i];
        return std::sqrt(energy/count);
    };
    check(rms(dry,0,18000)>.0001,"Silent guitar");
    std::cout<<"Velocity audition RMS ratios:";
    double ratios[4]{};
    for(int note=0;note<4;++note)
    {
        ratios[note]=rms(wet,note*24000,12000)/rms(dry,note*24000,12000);
        std::cout<<" "<<ratios[note];
    }
    std::cout<<std::endl;
    check(std::abs(ratios[0]-1.)<.03 && std::abs(ratios[2]-1.)<.12,"Held/reverted note changed");
    check(ratios[1]>1.5 && ratios[3]>1.5,"Upcoming live/committed velocities were ignored");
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
    checkLiveInserts(delay,wav);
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
    checkHostTiming(delay,tmp);
    checkVelocityPlayback(plugins);
}
}
int main(int argc,char** argv)
{
    juce::ScopedJuceInitialiser_GUI init;
    try
    {
        if (argc == 4 && juce::String(argv[1]) == "--import-layout")
        {
            const auto cwd = juce::File::getCurrentWorkingDirectory();
            checkImportLayout(cwd.getChildFile(juce::String::fromUTF8(argv[2])),
                              cwd.getChildFile(juce::String::fromUTF8(argv[3])));
            return 0;
        }
        if (argc >= 2 && juce::String(argv[1]) == "--chase")
        {
            const auto cwd = juce::File::getCurrentWorkingDirectory();
            checkPlaybackScroll(argc >= 3 ? cwd.getChildFile(juce::String::fromUTF8(argv[2])) : juce::File{},
                                argc >= 4 ? cwd.getChildFile(juce::String::fromUTF8(argv[3])) : juce::File{});
            return 0;
        }
        if (argc>=2 && juce::String(argv[1])=="--edits")
        {
            checkOfflineWorkers();
            checkEditing(argc==3 ? juce::File::getCurrentWorkingDirectory().getChildFile(juce::String::fromUTF8(argv[2])) : juce::File{});
            return 0;
        }
        check(argc==2,"Pass the directory containing the 14 VST3 effects and AI Clean Guitar");
        checkPlaybackScroll({}, {});
        verify(juce::File::getCurrentWorkingDirectory().getChildFile(juce::String::fromUTF8(argv[1])),
               juce::File::getSpecialLocation(juce::File::tempDirectory));
        std::cout<<"Hosted effects, save, recall, playback and three signal taps passed\n";
        return 0;
    }
    catch(const std::exception& e){std::cerr<<"FAILED: "<<e.what()<<std::endl;return 1;}
}
