#pragma once
#include <juce_audio_processors/juce_audio_processors.h>

// The original AI insert family exposes the entire synth parameter tree.
// Bind only the controls belonging to the selected processor. All changes
// go to the same VST instance, so host automation and saved states still work.
class EffectsView final : public juce::Component, private juce::Timer
{
    using Param = juce::AudioProcessorParameter;
    using String = juce::String;
    static constexpr auto text = 0xffe4ecf2, accent = 0xff69ddcd;
    struct Control final : juce::Component
    {
        Param& parameter;
        String title, display, unit;
        juce::Slider dial;
        juce::ComboBox menu;
        float last = -1.f;
        bool discrete, dragging = false, percentage = false;
        int clockRole = 0;
        Control(Param& p, String caption, bool vertical)
            : parameter(p), title(caption), discrete(p.getNumSteps()>=2 && p.getNumSteps()<=128)
        {
            if (discrete)
            {
                for(int i=0;i<p.getNumSteps();++i)
                    menu.addItem(p.getText(float(i)/(p.getNumSteps()-1),40),i+1);
                addAndMakeVisible(menu);
                menu.onChange=[this] {
                    if(menu.getSelectedItemIndex()>=0)
                        change((float)menu.getSelectedItemIndex()/(parameter.getNumSteps()-1));
                };
            }
            else
            {
                dial.setSliderStyle(vertical ? juce::Slider::LinearVertical : juce::Slider::RotaryHorizontalVerticalDrag);
                dial.setTextBoxStyle(juce::Slider::NoTextBox,false,0,0);
                dial.setRange(0.,1.);
                dial.setDoubleClickReturnValue(true,juce::jlimit(0.f,1.f,p.getDefaultValue()));
                dial.setColour(juce::Slider::rotarySliderFillColourId,juce::Colour(accent));
                dial.onDragStart=[this]{dragging=true;parameter.beginChangeGesture();};
                dial.onDragEnd=[this]{if(dragging) parameter.endChangeGesture();dragging=false;};
                dial.onValueChange=[this]{change((float)dial.getValue());};
                addAndMakeVisible(dial);
            }
            const auto id = p.getName(64);
            percentage = juce::StringArray{"FX Mix","FX Intensity","FX Spread","FX Colour","Tone","Drive","Presence",
                           "Reverb Damping","Rhythm Gate Depth","Gate Floor","Room Bloom","Diffusion"}.contains(id);
            if (id == "Timing Division" || id == "Delay Right Division") clockRole = 1;
            if (id == "Delay Time" || id == "Delay Right Time" || id == "FX Rate" ||
                id == "Rhythm Gate Rate" || id == "Reverb Time" || id == "Gate Hold") clockRole = -1;
            unit=p.getLabel();
            if(unit.isEmpty())
            {
                const auto key=p.getName(64);
                if(key.contains("Gain") || key=="Threshold" || key.startsWith("Param EQ Attack"))unit="dB";
                if(key.contains("Freq") || key.contains("Cutoff") || key.endsWith(" Rate"))unit="Hz";
                if(key=="Delay Sync Offset" || key=="Comp Attack" || key=="Comp Release" || key=="Gate Hold" || key=="Gate Release" || key=="Pre Delay")unit="ms";
                if(key=="Room Decay")unit="s";
                if(key=="Low Cut")unit="Hz";
                if(key=="Delay Time" || key=="Delay Right Time")unit="s";
            }
            dial.setName(caption);
            menu.setName(caption);
            sync();
        }
        ~Control() override { if(dragging)parameter.endChangeGesture(); }
        void change(float v)
        {
            if(!dragging)parameter.beginChangeGesture();
            parameter.setValueNotifyingHost(v);
            if(!dragging)parameter.endChangeGesture();
            sync();
        }
        void sync()
        {
            const float v=parameter.getValue();
            if(v==last)return;
            last=v;
            if(discrete)menu.setSelectedItemIndex(juce::roundToInt(v*(parameter.getNumSteps()-1)),juce::dontSendNotification);
            else
            {
                if(!dragging)dial.setValue(v,juce::dontSendNotification);
                display = percentage ? String(juce::roundToInt(100.f*v))+"%"
                                     : (parameter.getText(v,14)+" "+unit).trim();
                repaint();
            }
        }
        void resized() override
        {
            auto r=getLocalBounds().reduced(3,0).withTrimmedTop(21).withTrimmedBottom(21);
            if(discrete)menu.setBounds(r.withSizeKeepingCentre(r.getWidth(),30));
            else dial.setBounds(r);
        }
        void paint(juce::Graphics& g) override
        {
            auto r=getLocalBounds();
            g.setFont(juce::FontOptions(13.f,juce::Font::bold));
            g.setColour(juce::Colour(text));
            g.drawFittedText(title,r.removeFromTop(21),juce::Justification::centred,1);
            g.setColour(juce::Colour(accent));
            g.drawFittedText(display,r.removeFromBottom(21),juce::Justification::centred,1);
        }
    };
    juce::AudioProcessor& processor;
    String title;
    juce::TextButton native{"Original editor"},bypass{"Bypass"};
    juce::Viewport view;
    juce::OwnedArray<Control> controls;
    Param* mode=nullptr;
    Param* timing=nullptr;
    int lastClock = -1;
    int columns=0,rows=0,bandCount=-1;
    bool supported=true, graphic=false, parametric=false;
    int cellHeight = 156;
    Param* find(const String& key)
    {
        for(auto* p:processor.getParameters())
            if(p && p->getName(64)==key)return p;
        return nullptr;
    }
    void add(const String& key, String caption={},bool vertical=false)
    {
        if(auto* p=find(key))
        {
            auto* ctl=controls.add(new Control(*p,caption.isEmpty()?key:caption,vertical));
            addAndMakeVisible(ctl);
        }
        else supported=false;
    }
    void timerCallback() override
    {
        if(!isVisible() || view.isVisible())return;
        for(auto* ctl:controls)ctl->sync();
        updateClock();
        if(auto* p=processor.getBypassParameter())bypass.setToggleState(p->getValue()>.5f,juce::dontSendNotification);
        if(mode)
        {
            auto n=mode->getCurrentValueAsText().getIntValue();
            if(n!=bandCount){bandCount=n;resized();}
        }
    }
    void updateClock()
    {
        if (!timing) return;
        const int role = timing->getValue() >= .5f ? 1 : -1;
        if (role == lastClock) return;
        lastClock = role;
        for (auto* control : controls)
        {
            if (control->clockRole == 0) continue;
            const bool active = control->clockRole == role;
            control->setEnabled(active);
            control->setAlpha(active ? 1.f : .54f);
        }
    }
    EffectsView(juce::AudioProcessor& p,String kind,bool embedded = false) : processor(p),title(kind)
    {
        if (!embedded) addAndMakeVisible(native);
        addChildComponent(view);
        native.onClick=[this]{
            if(!view.getViewedComponent())view.setViewedComponent(processor.createEditorIfNeeded(),true);
            if(!view.getViewedComponent())return;
            view.setVisible(!view.isVisible());
            native.setButtonText(view.isVisible()?"Studio controls":"Original editor");
            resized();
        };
        if(auto* control=p.getBypassParameter())
        {
            addAndMakeVisible(bypass);
            bypass.setClickingTogglesState(true);
            bypass.setToggleState(control->getValue()>.5f,juce::dontSendNotification);
            bypass.onClick=[control,this] {
                control->beginChangeGesture();
                control->setValueNotifyingHost(bypass.getToggleState()?1.f:0.f);
                control->endChangeGesture();
            };
        }
        graphic=kind=="Graphic EQ";
        parametric=kind=="Parametric EQ";
        add("Input Gain","Input");
        add("Output Gain","Output");
        if(parametric || graphic)
        {
            mode=find(kind+" Mode");
            add(kind+" Mode","Bands");
            if (parametric && find("EQ Low Cut") && find("EQ High Cut"))
            {
                add("EQ Low Cut","Low cut");
                add("EQ High Cut","High cut");
            }
            if(mode)bandCount=mode->getCurrentValueAsText().getIntValue();
            columns=graphic?12:7;
            rows=graphic || find("Param EQ Attack 1")?4:3;
            if(graphic)
                for(int i=1;i<=48;++i)add("Graphic EQ Gain "+String(i),String(i),true);
            else
            {
                auto row = [&](const String& key)
                {
                    for(int i=1;i<=7;++i)add("Param EQ "+key+" "+String(i),key+" "+String(i));
                };
                for(auto key:{"Freq","Gain","Q"})row(key);
                if(rows==4)row("Attack");
            }
        }
        else
        {
            add("FX Mix","Mix");
            if(kind=="Gated Room")
            {
                if(find("Timing Mode")) { add("Timing Mode","Clock");add("Timing Division","Hold sync"); }
                add("Threshold");add("Gate Hold","Hold");add("Gate Release","Release");
                add("Pre Delay","Pre-delay");add("Room Bloom","Bloom");
                add("Room Decay","Decay");add("Diffusion");add("Low Cut");
                add("Reverb Damping","Damping");add("FX Spread","Width");
            }
            else if(kind=="Compressor")
            {
                if(find("Dynamics Model"))add("Dynamics Model","Model");
                add("Threshold");add("Ratio");add("Comp Attack","Attack");add("Comp Release","Release");add("Makeup Gain","Makeup");
            }
            else if(kind=="Amp Emulator" || kind=="Distortion" || kind=="Overdrive")
            {
                if(kind=="Amp Emulator")add("Amp Model","Model");
                add("Saturation Type","Saturation");add("Drive");add("Tone");
                if(kind=="Amp Emulator")add("Presence");else add("FX Spread","Spread");
            }
            else if(kind=="Bit Crusher"){add("Bit Depth");add("Sample Reduce","Reduction");}
            else if(kind=="Delay")
            {
                add("Timing Mode","Clock");
                if(find("Delay Pattern"))add("Delay Pattern","Pattern");
                if(find("Delay Taps"))add("Delay Taps","Taps");
                if(find("Delay Crossfeed"))add("Delay Crossfeed","Crossfeed");
                if(find("Delay Sync Offset"))add("Delay Sync Offset","Sync offset");
                add("Timing Division","Left sync");add("Delay Time","Left time");
                if(find("Delay Left Fine"))add("Delay Left Fine","Fine L");
                add("Delay Feedback","Feedback L");
                add("Delay Left Filter","Filter L");add("Delay Left Cutoff","Cutoff L");
                add("Delay Right Division","Right sync");add("Delay Right Time","Right time");
                if(find("Delay Right Fine"))add("Delay Right Fine","Fine R");
                add("Delay Right Feedback","Feedback R");
                add("Delay Right Filter","Filter R");add("Delay Right Cutoff","Cutoff R");
            }
            else if(kind=="Rhythm Gate")
            {
                add("Timing Mode","Clock");add("Timing Division","Sync");add("Rhythm Gate Rate","Rate");add("LFO3 Shape","Shape");
                add("Rhythm Gate Depth","Depth");add("Gate Floor","Floor");add("FX Spread","Spread");
            }
            else if(kind=="Reverb" || kind=="Chorus" || kind=="Phaser" || kind=="Flanger")
            {
                add("Timing Mode","Clock");add("Timing Division","Sync");
                if(find("FX Circuit"))add("FX Circuit","Circuit");
                if(kind=="Reverb"){add("Reverb Time","Time");add("Reverb Damping","Damping");}
                else{add("FX Rate","Rate");add("FX Intensity","Intensity");add("FX Colour","Colour");}
                add("FX Spread","Spread");
            }
            else supported=false;
            rows=kind=="Delay" || kind=="Gated Room"?2:1;
            columns=kind=="Delay"?(find("Delay Left Fine")?6:5):(controls.size()-3)/rows;
        }
        if(!supported)return;
        timing = find("Timing Mode");
        updateClock();
        cellHeight=embedded ? (graphic?66:parametric?(rows==4?76:94):rows==2?118:144)
                            : (graphic?95:parametric?(rows==4?96:122):156);
        setSize(graphic?896:parametric?800:kind=="Delay" || kind=="Gated Room" || columns>=6?758:660,
                178+rows*cellHeight);
        startTimerHz(20);
    }
public:
    static std::unique_ptr<EffectsView> forInsert(juce::AudioProcessor& p)
    {
        return std::unique_ptr<EffectsView>(new EffectsView(p,p.getName().substring(3),true));
    }
    static juce::Component* create(juce::AudioProcessor& p)
    {
        auto* vst=dynamic_cast<juce::AudioPluginInstance*>(&p);
        if(!vst || !p.getName().startsWith("AI ") || vst->getPluginDescription().manufacturerName!="AI Music Studio")return nullptr;
        // Studio inserts have this panel inside their own editor. In particular
        // the EQ analyser belongs to that editor, never to the audio callback.
        if (auto* control = p.getBypassParameter(); control && control->getName(64) == "Studio Bypass")
            return nullptr;
        const auto kind=p.getName().substring(3);
        if(!juce::StringArray{"Amp Emulator","Bit Crusher","Chorus","Compressor","Delay","Distortion","Flanger",
                               "Graphic EQ","Overdrive","Parametric EQ","Phaser","Reverb","Rhythm Gate"}.contains(kind))return nullptr;
        std::unique_ptr<EffectsView> panel(new EffectsView(p,kind));
        return panel->supported ? panel.release() : nullptr;
    }
    ~EffectsView() override {stopTimer();}
    void resized() override
    {
        native.setBounds(getWidth()-144,12,130,30);
        bypass.setBounds(getWidth()-(native.isVisible()?242:106),12,90,30);
        view.setBounds(0,54,getWidth(),getHeight()-54);
        const int top=controls.size()-rows*columns;
        const int count=bandCount>0?juce::jmin(graphic?48:columns,bandCount):columns;
        const int bandsPerRow=graphic?juce::jmin(count,24):columns;
        const int height=graphic?(getHeight()-178)/((count+bandsPerRow-1)/bandsPerRow):cellHeight;
        for(int i=0;i<controls.size();++i)
        {
            auto* c=controls[i];
            const int k=i-top;
            bool shown=k<0 || (!graphic && !parametric) || (graphic?k<count:k%columns<count);
            c->setVisible(!view.isVisible() && shown);
            if(!shown)continue;
            if (graphic && k >= 0 && count>1)
            {
                const auto hz = 40.*std::pow(400., (double)k/(count-1));
                const auto label = hz < 1000. ? String(juce::roundToInt(hz)) : String(hz/1000.,1)+"k";
                if (c->title != label) { c->title = label; c->repaint(); }
            }
            const int across=k<0?top:graphic?bandsPerRow:count;
            const int w=juce::jmin(k<0?144:graphic?76:174,(getWidth()-24)/across);
            int x=(getWidth()-w*across)/2+(k<0?i:k%bandsPerRow)*w;
            c->setBounds(x,k<0?56:166+(k/bandsPerRow)*height,w,k<0?98:height-8);
        }
    }
    void paint(juce::Graphics& g) override
    {
        g.fillAll(juce::Colour(0xff10151b));
        g.setColour(juce::Colour(accent));
        g.setFont(juce::FontOptions(13.f,juce::Font::bold));
        g.drawText("M U T A G E N    /    F X",16,1,220,22,juce::Justification::centredLeft);
        g.setFont(juce::FontOptions(22.f,juce::Font::bold));
        g.setColour(juce::Colour(text));
        g.drawText(title,15,21,getWidth()-270,28,juce::Justification::centredLeft);
        if(view.isVisible())return;
        juce::ColourGradient surface(juce::Colour(0xff30373f),0,52,juce::Colour(0xff191f27),0,154,false);
        g.setGradientFill(surface);
        g.fillRoundedRectangle(8,52,(float)getWidth()-16,106,6);
        g.setColour(juce::Colour(0xff202730));
        g.fillRoundedRectangle(8,162,(float)getWidth()-16,(float)getHeight()-170,6);
    }
};
