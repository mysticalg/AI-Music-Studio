#include "SpectrumPanel.h"
#include <cmath>
#include <iostream>
#include <stdexcept>

namespace
{
using namespace juce;
using namespace mutagen::analysis;
void check(bool pass,const char* message) { if(!pass)throw std::runtime_error(message); }
void checkPacer()
{
    for (int hz:{30,50,60,72,75,90,100,120,144,165,240})
    {
        mutagen::ui::FramePacer pacer;
        int frames=0;
        for (int i=0;i<hz*10;++i)
            if (pacer.due(1000.*i/hz)) ++frames;
        check(std::abs(frames-jmin(60,hz)*10)<=1,"Display pacing");
        check(pacer.due(21000.) && !pacer.due(21001.),"Catch-up burst");
    }
}

// Measure the actual JUCE callback rate without opening an interactive
// window. An invisible native peer can still receive display events.
void measureFrames()
{
    Component surface;
    surface.setSize(640,360);
    surface.addToDesktop(ComponentPeer::windowIsTemporary|ComponentPeer::windowIgnoresMouseClicks
                         |ComponentPeer::windowIgnoresKeyPresses);
    if (auto* peer=surface.getPeer())
        std::cout<<"Renderer: "<<peer->getAvailableRenderingEngines()[peer->getCurrentRenderingEngine()]<<std::endl;
    mutagen::ui::FrameClock clock;
    int count=0;
    auto* messages=MessageManager::getInstance();
    const auto start=Time::getMillisecondCounterHiRes();
    clock.start(surface,[&] { ++count; });
    Timer::callAfterDelay(6000,[messages] { messages->stopDispatchLoop(); });
    messages->runDispatchLoop();
    clock.stop();
    const auto elapsed=Time::getMillisecondCounterHiRes()-start;
    surface.removeFromDesktop();
    std::cout<<"Callbacks: "<<count<<", ms: "<<elapsed<<", fps: "<<count*1000./elapsed<<std::endl;
    check(count>0,"No animation frames");
}
void checkInserts()
{
    using namespace aims::insertSettings;
    const StringArray chain {"Delay","EQ","Delay","Delay"};
    var params;
    for (int i=0; i<chain.size(); ++i)
    {
        auto* state=new DynamicObject();
        state->setProperty("mix",i);
        write(params,chain,i,var(state));
    }
    const auto original=params;
    const auto a=reorder(params,chain,3,0);
    check((int)read(a,{"Delay","Delay","EQ","Delay"},0)["mix"]==3,"Mixer reordering");
    const auto b=reorder(params,chain,0,-1);
    check((int)read(b,{"EQ","Delay","Delay"},1)["mix"]==2,"Mixer removal");
    const auto c=replace(params,chain,1,"Delay");
    check(read(c,{"Delay","Delay","Delay","Delay"},1).getDynamicObject()->getProperties().isEmpty(),"New FX should have defaults");
    check((int)read(c,{"Delay","Delay","Delay","Delay"},2)["mix"]==2,"Replaced neighbour");
    write(params,chain,2,var(new DynamicObject()));
    check((int)read(original,chain,2)["mix"]==2,"Undo settings aliased");
}
void checkSpectrum()
{
    auto trace=std::make_unique<Spectrum<13>>();
    for (int rate : {44100,48000,96000})
    {
        constexpr int bin=85;
        trace->reset();
        for(int i=0;i<trace->samples;++i)
        {
            const float x=.5f*std::sin(float(MathConstants<double>::twoPi*bin*i/trace->samples));
            trace->add({x,-x});
        }
        for(auto channel:{Channel::stereo,Channel::left,Channel::right,Channel::side})
        {
            trace->update(channel,200);
            check(std::abs(trace->db[bin]+6.0206f)<.01f,"Hann normalisation or stereo power");
            check(std::abs(trace->rms-.3535534f)<.0001f,"RMS scaling");
            check(std::abs(trace->dominant((float)rate)-float(bin*rate)/trace->samples)<.02f,"Frequency readout");
        }
        trace->update(Channel::mid,200);
        check(trace->db[bin]<=-119.9f && trace->peak==0,"Mid cancellation");
        check(trace->held[bin]>-6.03f,"Peak hold");
    }
}
void checkRouting()
{
    auto feed=std::make_unique<MixFeed>();
    check(!feed->begin(16,44100),"Feed active when closed");
    AudioBuffer<float> a(2,32),b(2,32),mix(2,64);
    a.clear();b.clear();mix.clear();
    for(int i=0;i<32;++i)
    {
        a.setSample(0,i,.5f);a.setSample(1,i,.1f);
        b.setSample(0,i,-.5f);b.setSample(1,i,.4f);
        mix.setSample(0,i+16,.1f);mix.setSample(1,i+16,.3f);
    }
    for(int i=0;i<3500;++i)
    {
        feed->select(1,{1,0,0});feed->select(2,{0,0,1});
        const auto revision=feed->select(0,{1,1,0});
        check(feed->begin(32,48000),"Feed inactive after selection");
        feed->addTrack(0,a);feed->addTrack(1,b);feed->addTrack(2,a);feed->end(mix,16);
        check(feed->drain([&](const MixFrame& frame) {
            check(frame.generation==revision,"Out of date subscription");
            check(frame.track.l==.5f && frame.track.r==.1f,"Track assignment");
            check(frame.folder.l==0 && frame.folder.r==.5f,"Folder must sum audio before FFT");
            check(frame.master.l==.1f && frame.master.r==.3f,"Final mix offset");
        })==32,"Chunk length");
    }
    check(mix.getSample(0,0)==0 && mix.getSample(0,16)==.1f && a.getSample(1,0)==.1f,"Monitor changed audio");
    int filled=0;
    while(feed->begin(32,48000))
    {
        check(++filled<=512,"Queue overflow");feed->end(mix,0);
    }
    check(filled==512,"Queue capacity");
    feed->close();check(!feed->begin(32,48000),"Feed still running");
}
void save(const Image& image,const File& root,const String& stem)
{
    if(root==File()) return;
    MemoryOutputStream stream;
    check(PNGImageFormat{}.writeImageToStream(image,stream),"PNG writer");
    check(root.getChildFile(stem+".png").replaceWithData(stream.getData(),stream.getDataSize()),"PNG capture");
}
void checkDisplay(const File& root,int count)
{
    aims::ProjectState project;
    project.trackFolders.push_back({"g","Rhythm section"});
    project.tracks.resize(3);
    project.tracks[0].name="Rolling bass";project.tracks[0].folderId="g";
    project.tracks[1].name="Drum pads";project.tracks[1].folderId="g";
    project.tracks[2].name="Filter sweep";
    auto feed=std::make_unique<MixFeed>();
    auto panel=std::make_unique<aims::SpectrumPanel>([&]() -> const auto& {return project;},[&]{return feed.get();});
    panel->inspect(0);
    const auto event=[&](Point<float> p) {
        return MouseEvent(Desktop::getInstance().getMainMouseSource(),p,ModifierKeys{},1,0,0,0,0,
            panel.get(),panel.get(),Time::getCurrentTime(),p,Time::getCurrentTime(),1,false);
    };
    const auto button=[&](const String& name,bool on) {
        for(auto* child:panel->getChildren())
            if(auto* b=dynamic_cast<TextButton*>(child); b && b->getButtonText()==name)
            {
                b->setToggleState(on,sendNotificationSync);
                return;
            }
        throw std::runtime_error("Missing button "+name.toStdString());
    };
    constexpr int n=1600;
    AudioBuffer<float> bass(2,n),drums(2,n),keys(2,n),mix(2,n);
    Random random(41);
    int frame=0;
    const auto play=[&] {
        check(feed->begin(n,48000),"Display missing feed");
        for(int i=0;i<n;++i)
        {
            const auto t=(frame*n+i)/48000.;
            const auto beat=std::fmod(t, .5);
            const auto env=std::exp(-std::fmod(t,.125)*13.);
            const auto a=MathConstants<double>::twoPi*t;
            const auto fundamental=55.+(int(t*2)%3)*13.75;
            const auto value=float(.48*std::tanh(2.3*std::sin(a*fundamental))*env);
            const auto percussion=float(.54*std::sin(beat*300+4*std::log1p(beat*300))*std::exp(-beat*18)+
                .085*(random.nextFloat()-.5f)*std::exp(-std::fmod(t,.25)*22));
            for(int c=0;c<2;++c)
            {
                auto lead=float(.13*std::sin(a*(440+3*c))+.076*std::cos(a*659.3)
                                    +.09*std::sin(a*(1460+56*t))+.04*std::cos(a*(2117+148*t)));
                bass.setSample(c,i,value);drums.setSample(c,i,percussion);keys.setSample(c,i,lead);
                mix.setSample(c,i,.68f*(value+percussion+lead));
            }
        }
        feed->addTrack(0,bass);feed->addTrack(1,drums);feed->addTrack(2,keys);feed->end(mix,0);
        ++frame;panel->refresh();
    };
    auto snapshot=[&] {return panel->createComponentSnapshot(panel->getLocalBounds());};
    auto pixels=[&]{
        auto picture=snapshot();
        Image::BitmapData d(picture,Image::BitmapData::readOnly);
        return MemoryBlock(d.data,(size_t)d.lineStride*(size_t)d.height);
    };
    for(int i=0;i<61;++i)play();
    const auto before=pixels();
    for(int i=0;i<7;++i)play();
    check(pixels()!=before,"Display is static");
    panel->mouseMove(event({467,245}));
    save(snapshot(),root,"Spectrum");
    const auto full=pixels();
    MouseWheelDetails wheel{};wheel.deltaY=.5f;
    panel->mouseWheelMove(event({467,245}),wheel);
    check(pixels()!=full,"No zoom");
    panel->mouseDoubleClick(event({467,245}));
    check(pixels()==full,"Zoom reset");
    panel->mouseExit(event({467,245}));
    button("Freeze",true);
    const auto still=pixels();
    for(int i=0;i<12;++i)play();
    check(pixels()==still,"Frozen image changed");
    button("Freeze",false);
    for(int i=0;i<count;++i){play();save(snapshot(),root,"compare-"+String(i).paddedLeft('0',4));}
    button("Master",false);
    button("3D history",true);
    button("Master",true);
    const auto history=pixels();
    check(history!=full,"History mode");
    for(int i=0;i<6;++i)play();
    save(snapshot(),root,"History");
    check(history!=pixels(),"History is static");
    for(int i=0;i<count;++i){play();save(snapshot(),root,"waterfall-"+String(i).paddedLeft('0',4));}
    panel->setSize(840,450);
    save(snapshot(),root,"Compact");
    panel->inspect(-1,"g");
    for(int i=0;i<15;++i)play();
    project.trackFolders.clear();
    for(int i=0;i<10;++i)play();
    panel->inspect(-1,{},true);play();
    panel->stop();
    check(!feed->begin(n,48000),"Panel did not release feed");
}
}
int main(int argc,char** argv)
{
    juce::ScopedJuceInitialiser_GUI gui;
    try
    {
        checkPacer();
        if(argc>1 && juce::String(argv[1])=="--frames") { measureFrames(); return 0; }
        const auto root=argc>1?juce::File::getCurrentWorkingDirectory().getChildFile(juce::String::fromUTF8(argv[1])):juce::File{};
        if(argc>1)check(root.createDirectory().wasOk(),"Capture directory");
        checkInserts();checkSpectrum();checkRouting();checkDisplay(root,argc>2?juce::String(argv[2]).getIntValue():0);
        std::cout<<"Spectrum checks passed (levels, channels, track, folder, master, zoom, freeze, history, close)\n";
        return 0;
    }
    catch(const std::exception& e){std::cerr<<"FAILED: "<<e.what()<<std::endl;return 1;}
}
