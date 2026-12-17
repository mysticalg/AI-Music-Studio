#include "GuitarPerformance.h"
#include <juce_audio_processors/juce_audio_processors.h>
#include <iostream>
#include <stdexcept>
#include <cmath>
#include <chrono>

juce::AudioProcessor* createSessionInstrument(int, const char*);

namespace
{
using namespace juce;
namespace gt=mutagen::guitar;
void require(bool yes,const char* why)
{
    if(!yes)throw std::runtime_error(why);
}
void value(AudioProcessor& plugin,const String& name,float actual)
{
    for(auto* parameter:plugin.getParameters())
        if(parameter->getName(128)==name)
        {
            auto* ranged=dynamic_cast<RangedAudioParameter*>(parameter);
            require(ranged!=nullptr,"Expected ranged guitar parameter");
            ranged->setValueNotifyingHost(ranged->convertTo0to1(actual));
            return;
        }
    throw std::runtime_error("Guitar parameter "+name.toStdString());
}
float parameter(AudioProcessor& plugin,const String& name)
{
    for(auto* p:plugin.getParameters())if(p->getName(128)==name)return p->getValue();
    throw std::runtime_error("Missing parameter "+name.toStdString());
}
void testGestures()
{
    gt::Hand hand;
    gt::Touch p;p.profile=gt::electric;
    constexpr int rate=48000;
    hand.reset(rate);
    auto play=[&](int frames)
    {
        for(int i=0;i<frames;++i)
        {
            for(auto& v:hand.strings)if(v.note>=0)
            {
                float y=v.next(0,0,0);
                require(std::isfinite(y) && std::abs(y)<12,"Non-finite or unbounded output");
            }
            ++hand.frame;
        }
    };
    auto picked=[&]()->gt::String&{return hand.strings[hand.history[1].index];};
    hand.start(47,1,.84f,p,0);play(6912);
    int first=hand.history[1].index;
    hand.stop(1,47,false);play(216);
    hand.start(49,1,.66f,p,0);
    require(hand.lastMove==gt::hammer && first==hand.history[1].index,"A soft ascending legato pair must hammer on");
    play(3800);hand.stop(1,49,false);play(40);
    hand.start(47,1,.63f,p,0);
    require(hand.lastMove==gt::pull && first==hand.history[1].index,"Descending legato should pull off");
    play(2500);
    p.gesture=gt::slide;p.slideMs=100.f;
    hand.start(52,1,.78f,p,0);
    require(hand.lastMove==gt::slide && picked().basePitch==47,"Slide starts from the original fret");
    hand.stop(1,47,false);
    play(2400);
    require(picked().held && std::abs(picked().basePitch-49.5f)<.21f,"Slide midpoint");
    play(2500);
    require(picked().basePitch==52,"Slide never reaches target");
    hand.stop(1,52,true);
    play(300);
    require(picked().held && picked().pedal,"Pedal sustain");
    hand.releasePedal(1);
    require(!picked().held,"Pedal release");
    hand.silence(1,true);
    require(!hand.active(),"All sound off");
    p.gesture=gt::automatic;p.legato=0;
    hand.start(40,1,.9f,p,0);play(2700);hand.stop(1,40,false);
    hand.start(40,1,.9f,p,0);
    require(hand.lastMove==gt::up,"Repeated strokes alternate");
    hand.reset(rate);
    for(int i:gt::openNote){hand.start(i,1,.83f,p,0);play(130);}
    std::array<bool,6> used{};
    for(auto& v:hand.strings)if(v.held)used[v.course]=true;
    require(std::all_of(used.begin(),used.end(),[](bool x){return x;}),"Chord lost a string");
    hand.silence(2,true);
    require(hand.active(),"Wrong channel stopped the chord");
    hand.silence(1,false);play(rate/8);
    require(!hand.active(),"Damped notes should stop");
    hand.reset(rate);
    p.gesture=gt::automatic;p.legato=.95f;
    hand.start(52,1,.93f,p,0);play(rate/6);
    hand.start(54,1,.49f,p,0);play(22);
    require(std::count_if(hand.strings.begin(),hand.strings.end(),[](auto& v){return v.held;})==2,"Arpeggio stole a ringing string");
    hand.start(54,1,.68f,p,0);play(22);
    require(std::count_if(hand.strings.begin(),hand.strings.end(),[](auto& v){return v.held;})==2,"Double strike multiplied voices");
    hand.reset(rate);
    p.gesture=gt::down;p.variation=0;
    auto repeat=[&]{
        hand.start(40,1,.86f,p,0);
        std::array<float,960> out{};
        for(float& f:out){f=picked().next(0,0,0);++hand.frame;}
        hand.silence(1,true);
        return out;
    };
    const auto a=repeat();const auto b=repeat();
    require(a==b,"Zero variation must allow an identical repeated pick");
    p.variation=.8f;
    const auto c=repeat();const auto d=repeat();
    require(c!=d,"Variation must affect repeated picks");
    p.variation=0;p.strumMs=7.5f;
    for(int direction:{gt::down,gt::up})
    {
        hand.reset(rate);
        p.gesture=direction;
        for(auto key:{49,54,42})hand.start(key,1,.84f,p,0);
        for(auto& v:hand.strings)if(v.held)
        {
            int rank=v.note==49?1:(v.note==42?0:2);
            require(v.wait==(direction==gt::up?2-rank:rank)*360,"Strum must respect direction regardless of MIDI order");
        }
        hand.stop(1,49,false);
        play(800);
        for(auto& v:hand.strings)require(v.note!=49,"A cancelled strum left a stuck note");
    }
    p.strumMs=0;
    hand.silence(1,true);
    for(auto key:{42,49,54})hand.start(key,1,.8f,p,0);
    for(auto& v:hand.strings)if(v.held)require(v.wait==0,"Zero strum must keep sample alignment");
    std::cout<<"Attack direction, legato, fret travel, chord, sustain and channel release passed\n";
}
double rms(const std::vector<float>& x,int start,int end)
{
    double sum=0;
    for(int i=start;i<end;++i)sum+=x[(size_t)i]*x[(size_t)i];
    return std::sqrt(sum/(end-start));
}
std::vector<float> render(AudioProcessor& plugin,int fs,int block,int pitch=45,int velocity=102)
{
    plugin.prepareToPlay(fs,block);
    std::vector<float> result((size_t)fs);
    int cursor=0;
    MidiBuffer midi;
    AudioBuffer<float> y(2,block);
    for(;cursor<fs;cursor+=block)
    {
        midi.clear();y.clear();
        if(cursor==0)midi.addEvent(MidiMessage::noteOn(1,pitch,(uint8)velocity),0);
        if(cursor<=fs*3/4 && cursor+block>fs*3/4)
            midi.addEvent(MidiMessage::noteOff(1,pitch),fs*3/4-cursor);
        plugin.processBlock(y,midi);
        for(int i=0;i<std::min(block,fs-cursor);++i)
        {
            const float v=y.getSample(0,i);
            if(!(std::isfinite(v) && std::abs(v)<4.f)){std::cerr<<"unsafe "<<v<<" at "<<cursor+i<<" block "<<block<<" "<<fs<<" Hz, pitch "<<pitch<<"\n";throw std::runtime_error("Unsafe signal");}
            result[(size_t)(cursor+i)]=v;
        }
    }
    plugin.releaseResources();
    return result;
}
void panel(AudioProcessor& fx,const File& folder)
{
    if(folder==File{})return;
    folder.createDirectory();
    fx.prepareToPlay(48000,1024);
    AudioBuffer<float> y(2,1024);
    MidiBuffer chord;
    for(int n:{42,49,54})chord.addEvent(MidiMessage::noteOn(1,n,(uint8)98),(n-42)*48);
    fx.processBlock(y,chord);
    std::unique_ptr<AudioProcessorEditor> editor(fx.createEditorIfNeeded());
    require(editor!=nullptr,"Editor");
    for(int width:{800,934,1230})
    {
        editor->setSize(width,width==800?574:width==934?636:875);
        int count=0;
        for(auto* c:editor->getChildren())
        {
            if(!c->isVisible() || c->getBounds().isEmpty())continue;
            if(dynamic_cast<Slider*>(c) || dynamic_cast<ComboBox*>(c))
            {
                require(editor->getLocalBounds().contains(c->getBounds()),"Control clipped");
                ++count;
            }
        }
        require(count==31,"Guitar knobs and selectors");
        auto shot=editor->createComponentSnapshot(editor->getLocalBounds());
        MemoryOutputStream data;
        require(PNGImageFormat{}.writeImageToStream(shot,data),"PNG");
        require(folder.getChildFile("guitar-"+String(width)+".png").replaceWithData(data.getData(),data.getDataSize()),"Save preview");
        TextButton* show=nullptr;Component* panel=nullptr;
        for(auto* child:editor->getChildren())
        {
            if(auto* button=dynamic_cast<TextButton*>(child))
                if(button->getButtonText()=="Harmonics")show=button;
            if(child->getName()=="Harmonic EQ")panel=child;
        }
        require(show && panel && !panel->isVisible(),"Guitar EQ shortcut");
        show->setToggleState(true,dontSendNotification);show->onClick();
        require(panel->isVisible(),"Guitar EQ panel");
        int eqCount=0;
        for(auto* child:panel->getChildren())if(dynamic_cast<Slider*>(child))
        {
            ++eqCount;
            require(child->isVisible() && panel->getLocalBounds().contains(child->getBounds()),"EQ slider clipped");
        }
        require(eqCount==16,"EQ controls");
        auto eqShot=editor->createComponentSnapshot(editor->getLocalBounds());
        MemoryOutputStream image;
        require(PNGImageFormat{}.writeImageToStream(eqShot,image),"PNG");
        require(folder.getChildFile("harmonics-"+String(width)+".png").replaceWithData(image.getData(),image.getDataSize()),"Save EQ screenshot");
        show->setToggleState(false,dontSendNotification);show->onClick();
    }
    ComboBox* profile=nullptr;ComboBox* move=nullptr;
    for(auto* c:editor->getChildren())if(auto* menu=dynamic_cast<ComboBox*>(c))
    {
        if(c->getName()=="Tone profile")profile=menu;
        if(c->getName()=="Technique")move=menu;
    }
    require(profile && move,"Guitar selectors");
    profile->setSelectedItemIndex(gt::original,sendNotificationSync);
    require(parameter(fx,"Tone profile")==0.f,"Select Original");
    Slider* bend=nullptr;
    for(auto* c:editor->getChildren())
        if(c->getName()=="Pitch Offset")bend=dynamic_cast<Slider*>(c);
    require(bend && bend->isEnabled() && bend->isVisible(),"Pitch Offset must work on Original");
    bend->setValue(2.5,sendNotificationSync);
    require(std::abs(parameter(fx,"Pitch Offset")-(.5f+2.5f/24))<.0001f,"Set pitch by semitone");
    bend->setValue(0.,sendNotificationSync);
    profile->setSelectedItemIndex(gt::lead,sendNotificationSync);
    move->setSelectedItemIndex(gt::slide,sendNotificationSync);
    require(parameter(fx,"Tone profile")==1.f && std::abs(parameter(fx,"Technique")-5.f/7)<1.e-6f,"Select a slide");
    move->setSelectedItemIndex(gt::automatic,sendNotificationSync);
    editor.reset();fx.releaseResources();
}
void stressTest(AudioProcessor& g)
{
    using Clock=std::chrono::steady_clock;
    constexpr int block=128;
    g.prepareToPlay(48000,block);
    AudioBuffer<float> y(2,block);
    MidiBuffer midi;
    midi.ensureSize(2000);
    float peak=0;
    auto time=Clock::now();
    for(int j=0;j<3200;++j)
    {
        midi.clear();y.clear();
        if(j%53==0)
        {
            value(g,"Tone profile",1+(j/53)%5);
            value(g,"Technique",(j/53)%gt::gestureCount);
            value(g,"Drive",j%106==0?100.f:25.f);
            value(g,"Palm mute",j%159==0?68.f:4.f);
            value(g,"Fret noise",55.f);
            value(g,"Variation",100.f);
            value(g,"Strum",(j/53)%2?6.f:0.f);
            value(g,"Vibrato",32.f);
            value(g,"Wah mix",(j/53)%3?0.f:96.f);
            midi.addEvent(MidiMessage::controllerEvent(1,64,j%159==0?127:0),0);
            for(int n:gt::openNote)
            {
                midi.addEvent(MidiMessage::noteOff(1,n+(j/53+6)%7),9);
                midi.addEvent(MidiMessage::noteOn(1,n+(j/53)%7,(uint8)111),24);
            }
        }
        if(j%79==0)midi.addEvent(MidiMessage::pitchWheel(1,(j*241)%16384),17);
        if(j%87==0)midi.addEvent(MidiMessage::controllerEvent(1,1,(j*33)%128),23);
        if(j%601==600)midi.addEvent(MidiMessage::allNotesOff(1),7);
        if(j%3100==3099)midi.addEvent(MidiMessage::controllerEvent(1,121,0),19);
        g.processBlock(y,midi);
        for(int ch=0;ch<2;++ch)for(int k=0;k<block;++k)
        {
            float v=y.getSample(ch,k);
            require(std::isfinite(v),"Invalid sample on a profile or controller change");
            peak=std::max(peak,std::abs(v));
        }
    }
    const auto elapsed=std::chrono::duration<double>(Clock::now()-time).count();
    std::cout<<"Fast chord and controller changes: "<<3200*block/48000.0<<" seconds in "<<elapsed
             <<" seconds, peak="<<peak<<"\n";
    require(peak>.02f && peak<8,"Unbounded or silent stress render");
    midi.clear();midi.addEvent(MidiMessage::allSoundOff(1),39);
    value(g,"Wah mix",0);
    for(int i=0;i<100;++i)g.processBlock(y,midi);
    require(y.getMagnitude(0,block)<.00001f,"All Sound Off failed");
    g.releaseResources();
}
void fullTest(const File& folder)
{
    auto fx=std::unique_ptr<AudioProcessor>(createSessionInstrument(1,"AI Clean Guitar"));
    auto& g=*fx;
    auto& ps=g.getParameters();
    require(g.getNumPrograms()==10,"Preserve old program indices");
    require(ps.size()==48 && ps[21]->getName(128)=="Automation Bypass" &&
            ps[22]->getName(128)=="Tone profile" && ps[29]->getName(128)=="Pitch Offset" &&
            ps[30]->getName(128)=="Recorded Voice" && ps[31]->getName(128)=="Recorded Mix",
            "Stable parameter indices");
    g.setCurrentProgram(6);
    MemoryBlock old;
    g.getStateInformation(old);
    auto xml=AudioProcessor::getXmlFromBinary(old.getData(),(int)old.getSize());
    require(xml && xml->hasTagName("ELECTRIC"),"State header");
    for(const auto* id:{"PROFILE","GESTURE","VARIATION","LEGATO","SLIDETIME","CABINET","STRUM","PITCHOFFSET","RECVOICE","RECMIX"})
    {
        auto* child=xml->getChildByAttribute("id",id);
        require(child!=nullptr,"Missing new guitar control");
        xml->removeChildElement(child,true);
    }
    MemoryBlock legacy;
    for(const auto& setting:mutagen::harmonic::controls)
    {
        auto* child=xml->getChildByAttribute("id",setting.id);
        require(child!=nullptr,"Missing EQ control");
        xml->removeChildElement(child,true);
    }
    AudioProcessor::copyXmlToBinary(*xml,legacy);
    auto basis=render(g,48000,257);
    for(int model:{gt::original,gt::nylon})
    {
        value(g,"Tone profile",(float)model);
        auto clean=render(g,48000,157,56);
        std::vector<float> last;
        for(int voice:{1,2,3})
        {
            value(g,"Recorded Voice",(float)voice);
            value(g,"Recorded Mix",0);
            require(render(g,48000,157,56)==clean,"Model mix at zero");
            value(g,"Recorded Mix",100);
            auto take=render(g,48000,157,56);
            require(take!=clean && take!=last && rms(take,50,8400)>.001,"Guitar recording or layer missing");
            require(take==render(g,48000,512,56),"Recording must play independently of block size");
            value(g,"Harmonic 1 Gain",-7);
            auto filtered=render(g,48000,157,56);
            require(take!=filtered && filtered==render(g,48000,512,56),"Harmonic EQ per voice");
            value(g,"Harmonic 1 Gain",0);
            require(rms(take,46400,48000)<rms(take,300,3000)*.12,"Released string stuck");
            MemoryBlock recorded;
            g.getStateInformation(recorded);
            value(g,"Recorded Voice",0);
            g.setStateInformation(recorded.getData(),(int)recorded.getSize());
            require(take==render(g,48000,157,56),"Recover recording with host state");
            last=take;
        }
        value(g,"Recorded Voice",0);
    }
    value(g,"Tone profile",gt::original);
    value(g,"Pitch Offset",2.f);
    require(render(g,48000,257)!=basis,"Bend the Original voice");
    value(g,"Tone profile",gt::stack);
    value(g,"Technique",gt::pull);
    value(g,"Recorded Voice",1.f);
    value(g,"Recorded Mix",38.f);
    value(g,"Harmonic 1 Gain",12.f);
    g.setStateInformation(legacy.getData(),(int)legacy.getSize());
    require(std::abs(parameter(g,"Harmonic 1 Gain")-.5f)<.001f,"Reset EQ for old recordings");
    require(parameter(g,"Recorded Voice")==0 && parameter(g,"Recorded Mix")==1.f,"Reset recordings for legacy state");
    require(parameter(g,"Tone profile")==0 && parameter(g,"Technique")==0,"Missing controls must restore Original");
    require(parameter(g,"Pitch Offset")==.5f,"A legacy project must centre Pitch Offset");
    auto again=render(g,48000,257);
    require(basis==again,"Legacy guitar recall");
    std::cout<<"Legacy program, parameter order and old state matched exactly\n";
    value(g,"Tone profile",gt::stack);
    panel(g,folder);
    for(int n=gt::electric;n<gt::profileCount;++n)
    {
        value(g,"Tone profile",(float)n);
        value(g,"Technique",gt::automatic);
        value(g,"Variation",64.f);
        value(g,"Palm mute",5.f);
        const auto y=render(g,48000,113),z=render(g,48000,512),soft=render(g,48000,197,45,39);
        value(g,"Pitch Offset",-2.25f);
        const auto bent=render(g,48000,113);
        require(bent!=y && bent==render(g,48000,512),"Expression must be independent of block size");
        value(g,"Pitch Offset",0.f);
        double high=rms(y,384,6000),quiet=rms(soft,384,6000);
        require(y==z,"Dependence on host buffer size");
        require(high>.002 && quiet<high,"Velocity dynamics");
        const double held=rms(y,17000,22400);
        value(g,"Palm mute",91);
        auto muted=render(g,48000,128);
        value(g,"Palm mute",5);
        require(rms(muted,17000,22400)<held*.39,"Damping");
        std::cout<<gt::profiles[n]<<" quiet="<<quiet<<" loud="<<high<<" held="<<held<<" muted="<<rms(muted,17000,22400)<<"\n";
        for(int motion:{gt::down,gt::up,gt::hammer,gt::pull,gt::slide,gt::harmonic,gt::dead})
        {
            value(g,"Technique",(float)motion);
            auto test=render(g,44100,233);
            require(rms(test,30,3500)>.0005,"Technique produced silence");
        }
    }
    value(g,"Tone profile",gt::stack);
    value(g,"Technique",gt::automatic);
    value(g,"Slide time",94);
    MemoryBlock state;
    g.getStateInformation(state);
    value(g,"Tone profile",0);
    g.setStateInformation(state.getData(),(int)state.getSize());
    require(std::abs(parameter(g,"Tone profile")-.6f)<.00001f,"Restoring the new model");
    for(int fs:{32000,44100,48000,96000,192000})
        for(int key:{21,40,57,79,96,124})render(g,fs,447,key);

    stressTest(g);
    std::cout<<"All five profiles, seven strokes, five sample rates, recall and block invariance passed\n";
}
}
int main(int argc,char** argv)
{
    ScopedJuceInitialiser_GUI init;
    try{testGestures();fullTest(argc>1?File(String(argv[1])):File{});}
    catch(const std::exception& error){std::cerr<<"TEST FAILED "<<error.what()<<std::endl;return 1;}
    return 0;
}
