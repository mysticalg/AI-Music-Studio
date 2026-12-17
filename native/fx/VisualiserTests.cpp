#include <juce_audio_processors/juce_audio_processors.h>
#include "../vst3host/Source/InsertSnapshot.h"
#include <iostream>
#include <stdexcept>

juce::AudioProcessor* createStudioEffect(int,const char*);

namespace
{
using namespace juce;
#include "InsertPresets.h"
void require(bool ok,const String& message)
{
    if (!ok) throw std::runtime_error(message.toStdString());
}

const char* names[]={"AI Delay","AI Reverb","AI Chorus","AI Flanger","AI Phaser",
                     "AI Overdrive","AI Distortion","AI Compressor","AI Amp Emulator",
                     "AI Bit Crusher","AI Rhythm Gate","AI Graphic EQ","AI Parametric EQ","AI Gated Room"};

struct Listener : AudioProcessorListener
{
    int starts=0,ends=0,changes=0;
    void audioProcessorParameterChanged(AudioProcessor*,int,float) override {++changes;}
    void audioProcessorChanged(AudioProcessor*,const ChangeDetails&) override {}
    void audioProcessorParameterChangeGestureBegin(AudioProcessor*,int) override {++starts;}
    void audioProcessorParameterChangeGestureEnd(AudioProcessor*,int) override {++ends;}
};

void save(const Image& image,const File& root,const String& stem)
{
    if (root==File())return;
    MemoryOutputStream stream;
    require(PNGImageFormat{}.writeImageToStream(image,stream),"PNG write");
    require(root.getChildFile(stem+".png").replaceWithData(stream.getData(),stream.getDataSize()),"PNG file");
}

auto values(const AudioProcessor& processor)
{
    std::vector<float> result;
    for(auto* p:processor.getParameters())result.push_back(p->getValue());
    return result;
}

void checkPresets(int id,const char* product)
{
    std::unique_ptr<AudioProcessor> processor(createStudioEffect(id,product));
    auto folder=File::getSpecialLocation(File::tempDirectory).getNonexistentChildFile("Mutagen FX tests","",false);
    InsertPresets bank(*processor,static_cast<Effect>(id),folder);
    mutagen::InsertSnapshot monitor;
    monitor.start(*processor);
    require(!monitor.controls.empty() && monitor.changes(*processor).isVoid(),"Opened FX must not dirty project");
    processor->setCurrentProgram(4);
    const auto state=monitor.changes(*processor);
    require(state.isObject() && state.hasProperty("Studio Bypass"),"Host did not capture program edit");
    require(monitor.changes(*processor).isVoid(),"Duplicate edit");
    auto original=bank.capture("Room & bass / 01");
    const auto first=bank.save(original.title),second=bank.save(original.title);
    require(first!=second && first.existsAsFile() && second.existsAsFile(),"User preset collision");
    const auto wrong=folder.getChildFile("wrong.xml");
    require(wrong.replaceWithText("<MutagenEffect effect=\"Another\" name=\"Wrong\"/>"),"Fixture");
    const auto user=bank.load();
    require(user.size()==2 && user.front().title==original.title,"Preset name, filtering or XML");
    processor->setCurrentProgram(1);
    processor->getBypassParameter()->setValueNotifyingHost(1);
    bank.apply(user.front(),0,true);
    require(bank.matches(original) && processor->getBypassParameter()->getValue()==1.f,
            "User preset values or bypass");
    require(first.deleteFile() && second.deleteFile() && wrong.deleteFile() && folder.deleteFile(),
            "Scratch cleanup");
}

void check(int id,File directory,int pictures)
{
    const auto* product=names[id-100];
    checkPresets(id,product);
    std::unique_ptr<AudioProcessor> fx(createStudioEffect(id,product)),blind(createStudioEffect(id,product));
    AudioBuffer<float> input(2,256),copy(2,256);
    MidiBuffer midi;
    for (auto* p:{fx.get(),blind.get()})
    {
        p->setRateAndBufferSizeDetails(48000,256);
        p->prepareToPlay(48000,256);
    }
    static constexpr int programCounts[] = {12,14,14,9,9,6,6,18,6,6,6,6,6,7};
    const int programs = fx->getNumPrograms();
    require(programs==programCounts[id-100],"Unexpected factory program count for "+String(product));
    const auto defaults=values(*fx);
    std::vector<std::vector<float>> seen;
    StringArray titles;
    for(int i=0;i<fx->getNumPrograms();++i)
    {
        fx->setCurrentProgram(i);
        blind->setCurrentProgram(i);
        const auto title=fx->getProgramName(i);
        require(title.isNotEmpty() && !titles.contains(title),"Empty or duplicate program name");
        titles.add(title);
        const auto parameters=values(*fx);
        require(i!=0 || defaults==parameters,"Studio changed the original sound");
        require(std::find(seen.begin(),seen.end(),parameters)==seen.end(),"Duplicate program "+title);
        seen.push_back(parameters);
        MemoryBlock saved;
        fx->getStateInformation(saved);
        fx->setCurrentProgram((i+1)%programs);
        blind->setCurrentProgram((i+1)%programs);
        fx->setStateInformation(saved.getData(),(int)saved.getSize());
        blind->setStateInformation(saved.getData(),(int)saved.getSize());
        require(fx->getCurrentProgram()==i,"Wrong program after state recall");
        const auto restored=values(*fx);
        for(size_t j=0;j<parameters.size();++j)
            require(std::abs(restored[j]-parameters[j])<.0001f,"Restored a different value in "+title);
    }
    fx->setCurrentProgram(0);
    blind->setCurrentProgram(0);
    require(values(*fx)==values(*blind),"Mismatched settings before opening the editor");
    std::unique_ptr<AudioProcessorEditor> editor(fx->createEditorIfNeeded());
    require(editor!=nullptr,"Editor missing");
    // JUCE only considers a component "showing" if it has a peer. Keep it
    // off-screen, transparent and unfocusable while exercising real timers.
    Component surface;
    surface.setBounds(-24000,-24000,editor->getWidth(),editor->getHeight());
    surface.setAlpha(0.f);
    surface.addToDesktop(ComponentPeer::windowIsTemporary | ComponentPeer::windowIgnoresMouseClicks
                         | ComponentPeer::windowIgnoresKeyPresses);
    surface.addAndMakeVisible(*editor);
    surface.setVisible(true);
    auto* graph=editor->findChildWithID("mutagen.fx.plot");
    require(graph!=nullptr && graph->getHeight()>170,"Plot missing");
    Listener listener;
    fx->addListener(&listener);
    const auto frame=[&] {return editor->createComponentSnapshot(editor->getLocalBounds());};
    const auto filename=String(id)+"-"+String(product).substring(3).replace(" ","-");
    require(graph->isShowing(),"Off-screen test peer unavailable");
    frame();
    int n=0;
    const int length=jmax(26,pictures+21);
    int animated=0;
    Image last;
    for (int i=0;i<length;++i)
    {
        for(int b=0;b<6;++b)
        {
            for(int j=0;j<256;++j,++n)
            {
                const float t=n/48000.f;
                const float env=.035f+.78f*std::exp(-9.f*std::fmod(t,.39f));
                const float f=MathConstants<float>::twoPi*t;
                input.setSample(0,j,env*(.58f*std::sin(f*109)+.3f*std::sin(f*(400+t*320))+.1f*std::cos(f*5860)));
                input.setSample(1,j,env*(.41f*std::sin(f*165)+.39f*std::sin(f*(1000+t*240))+.16f*std::sin(f*7070)));
            }
            copy.makeCopyOf(input);
            fx->processBlock(input,midi);
            blind->processBlock(copy,midi);
            for(int c=0;c<2;++c)
                for(int j=0;j<256;++j)
                    if(input.getSample(c,j)!=copy.getSample(c,j))
                        throw std::runtime_error(String(product).toStdString()+" sample "+std::to_string(n-256+j)
                           +" differs with display open by "+String(input.getSample(c,j)-copy.getSample(c,j),10).toStdString());
        }
        Thread::sleep(35);
        Timer::callPendingTimersSynchronously();
        if(i<21) continue;
        auto image=frame();
        if (i==21) save(image,directory,filename);
        if(pictures>0)save(image,directory,filename+"-"+String(i-21).paddedLeft('0',3));
        if(last.isValid())
        {
            const auto area=graph->getBounds().reduced(26,4).withTrimmedTop(31).withTrimmedBottom(66);
            int differences=0;
            for (int y=area.getY();y<area.getBottom();y+=3)
                for(int x=area.getX();x<area.getRight();x+=3)
                    differences+=image.getPixelAt(x,y)!=last.getPixelAt(x,y);
            if (differences>4)++animated;
        }
        last=image;
    }
    require(animated>=2,"Display never moved for "+String(product));
    const auto event=[graph](Point<float> at,Point<float> start,bool down,int clicks=1)
    {
        return MouseEvent(Desktop::getInstance().getMainMouseSource(),at,
            ModifierKeys(down?(int)ModifierKeys::leftButtonModifier:0),1,0,0,0,0,graph,graph,
            Time::getCurrentTime(),start,Time::getCurrentTime(),clicks,at!=start);
    };
    bool moved=false;
    for(int y=30;y<graph->getHeight()-43 && !moved;y+=10)
        for(int x=12;x<graph->getWidth()-12 && !moved;x+=10)
        {
            const Point<float> a((float)x,(float)y);
            graph->mouseMove(event(a,a,false));
            if(graph->getMouseCursor()!=MouseCursor::DraggingHandCursor)continue;
            for(float step:{-1.f,1.f})
            {
                const auto end=a+Point<float>(61,-36)*step;
                graph->mouseDown(event(a,a,true));
                graph->mouseDrag(event(end,a,true));
                graph->mouseUp(event(end,a,false));
                if (values(*fx)!=defaults){moved=true;break;}
            }
        }
    require(moved && listener.changes>0 && listener.starts>0 && listener.starts==listener.ends,"Unbalanced or missing edit gesture");
    fx->removeListener(&listener);
    editor.reset();
    fx->releaseResources();
    blind->releaseResources();
    std::cout<<product<<" "<<fx->getNumPrograms()<<" programs, live frames="<<animated<<", gestures="<<listener.starts
             <<", state and PCM OK"<<std::endl;
}
}

int main(int argc,char** argv)
{
    juce::ScopedJuceInitialiser_GUI gui;
    try
    {
        const juce::File out=argc>1?juce::File(juce::String(argv[1])):juce::File{};
        if(out!=juce::File{})out.createDirectory();
        for(int id=100;id<=113;++id)
            check(id,out,argc>2?juce::String(argv[2]).getIntValue():0);
        return 0;
    }
    catch(const std::exception& e)
    {
        std::cerr<<"Visualiser test failed: "<<e.what()<<std::endl;
        return 1;
    }
}
