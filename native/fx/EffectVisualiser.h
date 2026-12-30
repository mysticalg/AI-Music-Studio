#pragma once
// A message-thread instrument display. Handles bind directly to the same
// ranged parameters as EffectsView. There is no second editable DSP state.
class EffectVisualiser final : public Component
{
    using Param=RangedAudioParameter;
    using Rect=Rectangle<float>;
    using Pt=Point<float>;
    using Trace=mutagen::analysis::Spectrum<12>;
    using Feed=mutagen::analysis::InsertFeed;
    AudioProcessor& owner;
    InsertPresets& bank;
    const Effect type;
    Feed& feed;
    Trace before,after;
    float rate=48000, inMeter=0, outMeter=0, movement=0;
    double lastUpdate=0;
    std::vector<float> lastValues;
    int idle=0,writePosition=0;
    mutagen::ui::FrameClock frames;
    static constexpr int memory=256;
    struct Envelope {float pre=0,post=0,gr=0;};
    std::array<Envelope,memory> trail {};
    const Colour ink{0xffe0edf6},quiet{0xff99afc3},aqua{0xff69ddcd},blue{0xff74adff},
                 gold{0xffffbf70},violet{0xffc39bff},ground{0xff0b1118};
    ComboBox target;
    Slider scrub;
    Param* focused=nullptr;
    bool scrubbing=false;
    enum Curve { linear,reverse,logHz };
    struct Axis
    {
        Param* p=nullptr;
        float low=0,high=1;
        Curve curve=linear;
        float unit() const
        {
            if(!p) return 0;
            const auto v=p->getValue();
            if (curve==logHz) return jlimit(0.f,1.f,std::log(p->convertFrom0to1(v)/20.f)/std::log(1000.f));
            return curve==reverse?1.f-v:v;
        }
        float screen() const { return jmap(unit(),low,high); }
        void move(float initial,float delta) const
        {
            if (!p || low==high) return;
            float x=initial+delta/(high-low);
            if (curve==logHz) x=x<=0.f?0.f:x>=1.f?1.f:p->convertTo0to1(20.f*std::pow(1000.f,x));
            else if(curve==reverse) x=1.f-x;
            set(*p,x);
        }
    };
    struct Handle
    {
        Axis x,y;
        Param* wheel;
        Pt centre;
        String label;
        Colour tint;
        bool compact;
    };
    std::vector<Handle> nodes;
    std::optional<Handle> dragging;
    Pt origin,initial;
    int hover=-1;
    Rect chart;
    String title,caption;
    static constexpr float tau=MathConstants<float>::twoPi;

    Param* find(const String& key) const
    {
        for(auto* p:bank.controls) if(p->paramID==key) return p;
        return nullptr;
    }
    static float value(Param* p) {return p?p->convertFrom0to1(p->getValue()):0.f;}
    float v(const String& key) const {return value(find(key));}
    static float unit(float x) {return jlimit(0.f,1.f,x);}
    static float xHz(float hz) {return std::log(hz/20.f)/std::log(1000.f);}
    static float db(float amp) {return Decibels::gainToDecibels(amp,-100.f);}
    static float scaled(float amp) {return unit((db(amp)+60.f)/60.f);}
    bool synced() const {return v("TIMEMODE")>.5f;}
    float tempo() const {return feed.tempo.load(std::memory_order_relaxed);}
    float beatSeconds(const String& id="TIMEDIV") const
    {
        if (feed.songSync.load(std::memory_order_relaxed) && idle<10)
        {
            const float period=feed.seconds[id=="DELAYDIVRIGHT" ? 1 : 0].load(std::memory_order_relaxed);
            if (period>0.f) return period;
        }
        return float(60.*beats[jlimit(0,18,roundToInt(v(id)))]/tempo());
    }
    static void set(Param& p,float x)
    {
        const float normal=p.convertTo0to1(p.convertFrom0to1(unit(x)));
        if (normal!=p.getValue()) p.setValueNotifyingHost(normal);
    }
    static String display(Param* p)
    {
        if (!p) return {};
        const auto id=p->paramID;
        const auto val=value(p);
        if (id.startsWith("PARAMEQ") && id.endsWith("CUT")) return p->getCurrentValueAsText();
        if (id.contains("FREQ") || id.contains("CUTOFF") || id=="LOWCUT" || id.contains("RATE"))
            return val>=1000?String(val/1000,2)+" kHz":String(val,val<100?2:0)+" Hz";
        if (id.contains("GAIN") || id.startsWith("PARAMEQATTACK") || id.endsWith("THRESHOLD")) return String(val,1)+" dB";
        if (id.startsWith("DELAYTIME") || id=="ROOMRT60") return String(val*1000,0)+" ms";
        if (id.startsWith("DELAYFINE") || id=="DELAYSYNCOFFSET" || id=="COMPATTACK" || id=="COMPRELEASE" ||
            id=="GATEHOLD" || id=="GATERELEASE" || id=="GATEPRE") return String(val,2)+" ms";
        if (id=="RATIO") return String(val,1)+":1";
        if (id=="BITDEPTH") return String(val,0)+" bit";
        if (id=="SAMPLEREDUCE") return "x"+String(val,0);
        if (!p->isDiscrete() && p->getNormalisableRange().start==0 && p->getNormalisableRange().end==1)
            return String(val*100,1)+"%";
        return p->getCurrentValueAsText().substring(0,24);
    }
    Param* clock(const String& free,const String& sync="TIMEDIV") const {return find(synced()?sync:free);}
    void focus(Param* param)
    {
        if (param==nullptr || scrubbing) return;
        focused=param;
        for (size_t i=0;i<bank.controls.size();++i)
            if (bank.controls[i]==param) target.setSelectedId((int)i+1,dontSendNotification);
        scrub.setDoubleClickReturnValue(true,param->getDefaultValue());
        scrub.setValue(param->getValue(),dontSendNotification);
        scrub.setName(param->getName(64));
        repaint();
    }
    void advance()
    {
        const auto now=Time::getMillisecondCounterHiRes();
        const auto dt=jlimit(.001f,.12f,(float)((now-lastUpdate)*.001));
        lastUpdate=now;
        rate=(float)jmax(1,feed.sampleRate.load(std::memory_order_relaxed));
        float in=0,out=0;
        const int n=feed.drain([&](const auto& f)
        {
            before.add(f.input); after.add(f.output);
            in=jmax(in,f.input.peak()); out=jmax(out,f.output.peak());
        });
        const float release=std::exp(-dt*5.5f);
        inMeter=jmax(in,inMeter*release);outMeter=jmax(out,outMeter*release);
        idle=n>0?0:jmin(memory+8,idle+1);
        const bool fft=type==graphic||type==parametric||type==flanger||type==phaser||type==amplifier;
        if (n>0)
        {
            const float speed=synced()?1.f/beatSeconds():type==gate?v("RHYTHMGATE_RATE"):v("FXRATE");
            movement=std::fmod(movement+n/rate*jmax(.06f,speed),1.f);
            if (feed.songSync.load(std::memory_order_relaxed) && (type==chorus||type==flanger||type==phaser||type==gate))
                movement=feed.phase.load(std::memory_order_relaxed);
            if(fft)
            {
                before.update(mutagen::analysis::Channel::stereo,dt*54);
                after.update(mutagen::analysis::Channel::stereo,dt*54);
            }
        }
        else if (idle>5)
        {
            if (idle==6) {before.reset();after.reset();}
            if (fft) {before.fade(dt*60);after.fade(dt*60);}
        }
        if (n || idle>5)
        {
            trail[(size_t)writePosition]={in,out,n?feed.reduction.load(std::memory_order_relaxed):0.f};
            writePosition=(writePosition+1)%memory;
        }
        if (focused && !scrubbing) scrub.setValue(focused->getValue(),dontSendNotification);
    }
    void updateFrame()
    {
        const bool showing=isShowing();
        feed.watching.store(showing,std::memory_order_relaxed);
        if (!showing) return;
        advance();
        bool changed=false;
        for (size_t k=0;k<lastValues.size();++k)
        {
            const auto value=bank.controls[k]->getValue();
            changed|=lastValues[k]!=value;
            lastValues[k]=value;
        }
        if (changed || idle<=memory+6) repaint();
    }
    const Envelope& previous(int n) const {return trail[(size_t)((writePosition+memory-1-n)%memory)];}
    Axis horizontal(Param* p,Rect r,Curve c=linear) const { return {p,r.getX(),r.getRight(),c}; }
    Axis vertical(Param* p,Rect r,Curve c=linear) const { return {p,r.getBottom(),r.getY(),c}; }
    void node(Axis x,Axis y,Pt fallback,const String& label,Colour tint,Param* wheel=nullptr,bool compact=false)
    {
        nodes.push_back({x,y,wheel,{x.p?x.screen():fallback.x,y.p?y.screen():fallback.y},label,tint,compact});
    }
    void xy(Rect r,Param* x,Param* y,String label,Colour color,Param* wheel=nullptr,Curve cx=linear)
    {
        node(horizontal(x,r,cx),vertical(y,r),{},label,color,wheel);
    }
    void text(Graphics& g,Rect area,const String& s,Colour c,float size=12.f,
              Justification align=Justification::centredLeft,bool bold=false) const
    {
        g.setColour(c); g.setFont(FontOptions(size,bold?Font::bold:Font::plain));
        g.drawFittedText(s,area.toNearestInt(),align,1,.85f);
    }
    void line(Graphics& g,float x1,float y1,float x2,float y2,Colour c,float width=1.f) const
    {
        g.setColour(c); g.drawLine(x1,y1,x2,y2,width);
    }
    void stroke(Graphics& g,const Path& p,Colour c,float width=1.6f) const
    {
        g.setColour(c); g.strokePath(p,PathStrokeType(width,PathStrokeType::curved,PathStrokeType::rounded));
    }
    void dot(Graphics& g,Pt centre,Colour colour,float radius) const
    {
        g.setColour(colour);
        g.fillEllipse(centre.x-radius,centre.y-radius,radius*2,radius*2);
    }
    void grid(Graphics& g,Rect r,int cols=10,int rows=4) const
    {
        for (int i=0;i<=cols;++i)
        {
            const auto x=r.getX()+r.getWidth()*i/cols;
            line(g,x,r.getY(),x,r.getBottom(),quiet.withAlpha(.13f));
        }
        for(int i=0;i<=rows;++i)
        {
            const auto y=r.getY()+r.getHeight()*i/rows;
            line(g,r.getX(),y,r.getRight(),y,quiet.withAlpha(2*i==rows?.22f:.115f));
        }
    }
    void trace(Graphics& g,Rect r,const Trace& analyser,Colour tint,float alpha=.85f)
    {
        Path path;
        const int count=(int)r.getWidth();
        const float step=std::pow(1000.f,1.f/(float)count);
        float f=20;
        for (int i=0;i<=count;++i)
        {
            const float level=analyser.read(f,f*step,rate);
            const float x=r.getX()+i,y=r.getBottom()-r.getHeight()*unit((level+84)/84);
            if (i==0) path.startNewSubPath(x,y);else path.lineTo(x,y);
            f*=step;
        }
        stroke(g,path,tint.withAlpha(alpha),1.2f);
        path.lineTo(r.getRight(),r.getBottom());path.lineTo(r.getX(),r.getBottom());path.closeSubPath();
        g.setGradientFill(ColourGradient(tint.withAlpha(.3f*alpha),r.getTopLeft(),
                                         tint.withAlpha(.025f),r.getBottomLeft(),false));
        g.fillPath(path);
    }
    void history(Graphics& g,Rect r,bool showReduction=false)
    {
        for(int k=0;k<(showReduction?3:2);++k)
        {
            Path path;
            for(int i=0;i<memory;++i)
            {
                const auto& h=previous(memory-1-i);
                const float f=k==2?1.f-unit(h.gr/30.f):scaled(k==0?h.pre:h.post);
                auto pt=r.getRelativePoint(i/float(memory-1),1.f-f);
                if(i==0) path.startNewSubPath(pt);else path.lineTo(pt);
            }
            stroke(g,path,(k==0?blue:k==1?aqua:gold).withAlpha(k==0?.48f:.9f),k==0?1.f:1.6f);
        }
    }
    void paintEQ(Graphics&,Rect);
    void paintDelay(Graphics&,Rect);
    void paintSpace(Graphics&,Rect);
    void paintModulation(Graphics&,Rect);
    void paintDrive(Graphics&,Rect);
    void paintCompressor(Graphics&,Rect);
    void paintCrusher(Graphics&,Rect);
    void paintGate(Graphics&,Rect);
    void paintHandles(Graphics& g)
    {
        for (int i=0;i<(int)nodes.size();++i)
        {
            const auto& h=nodes[(size_t)i];
            const auto p=h.centre;
            const bool active=dragging?dragging->x.p==h.x.p && dragging->y.p==h.y.p:i==hover;
            const auto c=h.tint;
            const float radius=(h.compact?4.8f:8.f)+(active?1.f:0.f);
            dot(g,p,c.withAlpha(active?.38f:.15f),radius+(active?6:4));
            dot(g,p,ground,radius+1);
            dot(g,p,c,radius);
            if (h.compact) {dot(g,p,ground,2.f);continue;}
            if (h.label.length()<=2)
                text(g,Rect(20.f,17.f).withCentre(p),h.label,ground,11.f,Justification::centred,true);
            else
            {
                dot(g,p,ground,3.5f);
                const auto w=12.f+h.label.length()*6.5f;
                const auto x=p.x+w+18>chart.getRight()?p.x-w-13:p.x+13;
                Rect box(x,p.y-9,w,18);
                g.setColour(ground.withAlpha(.87f));g.fillRoundedRectangle(box,4);
                text(g,box,h.label,c,11.f,Justification::centred,true);
            }
        }
    }
    int nearest(Pt mouse) const
    {
        int best=-1;
        float distance=18;
        for (int i=0;i<(int)nodes.size();++i)
        {
            const auto& n=nodes[(size_t)i];
            const auto d=n.centre.getDistanceFrom(mouse);
            if (d<distance){distance=d;best=i;}
        }
        return best;
    }
    void stopDrag()
    {
        if (!dragging) return;
        for (auto* p:{dragging->x.p,dragging->y.p}) if(p) p->endChangeGesture();
        dragging.reset();
    }
public:
    EffectVisualiser(AudioProcessor& processor,InsertPresets& patches,Effect kind,Feed& monitor)
        : owner(processor),bank(patches),type(kind),feed(monitor)
    {
        setComponentID("mutagen.fx.plot");
        setName("Interactive effect display");
        setOpaque(true);
        setRepaintsOnMouseActivity(true);
        nodes.reserve(50);
        lastValues.resize(bank.controls.size(),-1.f);
        addAndMakeVisible(target);addAndMakeVisible(scrub);
        target.setName("Graph parameter");
        for(size_t i=0;i<bank.controls.size();++i) target.addItem(bank.controls[i]->getName(64),(int)i+1);
        target.onChange=[this] {if (auto i=target.getSelectedId(); i>0)focus(bank.controls[(size_t)i-1]);};
        scrub.setSliderStyle(Slider::LinearHorizontal);
        scrub.setTextBoxStyle(Slider::NoTextBox,false,0,0);
        scrub.setRange(0,1);
        scrub.setColour(Slider::trackColourId,aqua);
        scrub.setColour(Slider::thumbColourId,aqua);
        scrub.setTooltip("Drag to adjust. Double-click to restore the default.");
        scrub.onDragStart=[this] {scrubbing=true;focused->beginChangeGesture();};
        scrub.onDragEnd=[this] {if(scrubbing)focused->endChangeGesture();scrubbing=false;};
        scrub.onValueChange=[this] {
            if (!scrubbing) focused->beginChangeGesture();
            set(*focused,(float)scrub.getValue());
            if (!scrubbing) focused->endChangeGesture();
            repaint();
        };
        focus(find(type==graphic?"GRAPHICEQMODE":type==parametric?"PARAMETRICEQMODE":"FXMIX"));
        feed.discard();
        lastUpdate=Time::getMillisecondCounterHiRes();
        feed.watching.store(true,std::memory_order_relaxed);
        frames.start(*this,[this] { updateFrame(); });
    }
    ~EffectVisualiser() override
    {
        frames.stop();
        feed.watching.store(false,std::memory_order_relaxed);
        stopDrag();
        if(scrubbing) focused->endChangeGesture();
    }
    int preferredHeight() const {return (type==graphic||type==parametric)?244:224;}
    void resized() override
    {
        target.setBounds(16,getHeight()-36,173,27);
        scrub.setBounds(195,getHeight()-36,getWidth()-308,27);
    }
    void mouseMove(const MouseEvent& e) override
    {
        hover=nearest(e.position);
        setMouseCursor(hover<0?MouseCursor::NormalCursor:MouseCursor::DraggingHandCursor);
        repaint();
    }
    void mouseExit(const MouseEvent&) override {hover=-1;repaint();}
    void mouseDown(const MouseEvent& e) override
    {
        stopDrag();
        const int i=nearest(e.position);
        if (i<0) return;
        const auto& h=nodes[(size_t)i];
        if(e.getNumberOfClicks()>1)
        {
            for(auto* p:{h.x.p,h.y.p}) if(p)
            {
                p->beginChangeGesture();set(*p,p->getDefaultValue());p->endChangeGesture();
            }
            repaint();return;
        }
        focus(h.x.p?h.x.p:h.y.p);
        dragging=h;origin=e.position;
        initial={h.x.unit(),h.y.unit()};
        for (auto* p:{h.x.p,h.y.p}) if(p) p->beginChangeGesture();
    }
    void mouseDrag(const MouseEvent& e) override
    {
        if(!dragging) return;
        auto d=(e.position-origin)*(e.mods.isShiftDown()?.15f:1.f);
        dragging->x.move(initial.x,d.x);
        dragging->y.move(initial.y,d.y);
        repaint();
    }
    void mouseUp(const MouseEvent&) override {stopDrag();repaint();}
    void mouseWheelMove(const MouseEvent& e,const MouseWheelDetails& wheel) override
    {
        const int i=nearest(e.position);
        if(i<0 || dragging) return;
        const auto& h=nodes[(size_t)i];
        auto* p=h.wheel?h.wheel:(h.y.p?h.y.p:h.x.p);
        if(!p) return;
        focus(p);
        const float amount=p->isDiscrete()?1.f/jmax(1,p->getNumSteps()-1):e.mods.isShiftDown()?.002f:.02f;
        p->beginChangeGesture();set(*p,p->getValue()+std::copysign(amount,wheel.deltaY));p->endChangeGesture();repaint();
    }
    void paint(Graphics& g) override
    {
        g.fillAll(Colour(0xff10151b));
        auto panel=getLocalBounds().toFloat().reduced(8,0).withTrimmedBottom(44);
        g.setGradientFill(ColourGradient(Colour(0xff131e29),panel.getTopLeft(),ground,panel.getBottomLeft(),false));
        g.fillRoundedRectangle(panel,6);
        g.setColour(quiet.withAlpha(.22f));g.drawRoundedRectangle(panel.reduced(.5f),6,1);
        chart=panel.reduced(24,0).withTrimmedTop(37).withTrimmedBottom(25);
        nodes.clear();
        switch(type)
        {
            case delay: paintDelay(g,chart);break;
            case room:case gatedRoom:paintSpace(g,chart);break;
            case chorus:case flanger:case phaser:paintModulation(g,chart);break;
            case distortion:case overdrive:case amplifier:paintDrive(g,chart);break;
            case compressor:paintCompressor(g,chart);break;
            case gate:paintGate(g,chart);break;
            case crusher:paintCrusher(g,chart);break;
            case graphic:case parametric:paintEQ(g,chart);break;
        }
        paintHandles(g);
        const auto header=panel.reduced(12,0).withHeight(28);
        text(g,header.withWidth(190),title,ink,13,Justification::centredLeft,true);
        const auto* h=dragging?&*dragging:isPositiveAndBelow(hover,(int)nodes.size())?&nodes[(size_t)hover]:nullptr;
        if (h)
        {
            StringArray details;
            for(auto* p:{h->x.p,h->y.p,h->wheel}) if(p) details.add(p->getName(30)+" "+display(p));
            caption=details.joinIntoString("   /   ");
        }
        if (auto* bypass=owner.getBypassParameter();bypass && bypass->getValue()>.5f) caption="Bypassed";
        text(g,header.withTrimmedLeft(170).withTrimmedRight(88),caption,h?aqua:quiet,12,Justification::centredRight);
        auto x=header.getRight()-75;
        for (int i=0;i<2;++i)
        {
            const float peak=i?outMeter:inMeter;
            const auto color=peak>=1?Colour(0xfff88979):i?aqua:blue;
            const float y=i?17.f:10.f;
            line(g,x,y,x+74,y,quiet.withAlpha(.14f),3);
            line(g,x,y,x+74*scaled(peak),y,color,3);
        }
        text(g,Rect((float)getWidth()-113,getHeight()-35.f,96,26),display(focused),aqua,13,Justification::centredRight,true);
    }
};

#include "EffectPlots.h"
