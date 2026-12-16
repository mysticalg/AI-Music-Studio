#include "SpectrumPanel.h"
#include <cmath>

namespace aims
{
using namespace juce;
namespace
{
const Colour bright(0xffecf4fa), label(0xff9fb4c7), lineInk(0xff263442), panel(0xff101720);
const Colour mint(0xff65e4c6), dim(0xff748ca3), dark(0xff090f17);

void writeText(Graphics& g,Rectangle<float> bounds,String text,Colour colour,float height=12.f,
               Justification alignment=Justification::centredLeft,bool bold=false)
{
    g.setFont(FontOptions(height,bold?Font::bold:Font::plain));
    g.setColour(colour);
    g.drawFittedText(text,bounds.toNearestInt(),alignment,1,.78f);
}

String formatHz(float f)
{
    if (f<=0.f) return "--";
    return f<1000.f?String(f,f>=100?0:1)+" Hz":String(f*.001f,2)+" kHz";
}
String formatDb(float v) {return v<=-119.f?"--":String(v,1)+" dB";}
String noteLabel(float hz)
{
    const double exact=69.+12.*std::log2(hz/440.);
    const int key=roundToInt(exact);
    const int cents=roundToInt((exact-key)*100.);
    if (!isPositiveAndBelow(key,128)) return {};
    return MidiMessage::getMidiNoteName(key,true,true,4)+"  "+(cents>0?"+":"")+String(cents)+" ct";
}
}

SpectrumPanel::Lane::Lane(const String& name,Colour tint) : title(name),colour(tint),button(name)
{
    button.setClickingTogglesState(true);
    button.setToggleState(true,dontSendNotification);
    button.setColour(TextButton::buttonOnColourId,colour.withMultipliedBrightness(.42f));
    button.setColour(TextButton::textColourOnId,colour);
    button.setTooltip("Show or hide the "+name.toLowerCase()+" trace. This does not mute audio.");
    clear();
}
void SpectrumPanel::Lane::clear()
{
    trace.reset();
    for (auto& row:history) row.fill(Band::floorDb);
}

SpectrumPanel::SpectrumPanel(Project project,Source provider)
    :getProject(std::move(project)),source(std::move(provider))
{
    setOpaque(true);
    for(auto* b:{&track.button,&group.button,&master.button,&view,&freeze,&peak,&reset})
    {
        addAndMakeVisible(b);
        b->setClickingTogglesState(b!=&reset);
    }
    for(auto* c:{&trackNames,&groupNames,&channel,&range,&waterSource})
    {
        addAndMakeVisible(c);
        c->setColour(ComboBox::backgroundColourId,Colour(0xff192530));
        c->setColour(ComboBox::outlineColourId,Colour(0xff354757));
        c->setColour(ComboBox::textColourId,bright);
    }
    trackNames.setName("Track to analyse");groupNames.setName("Folder to analyse");
    trackNames.setTextWhenNothingSelected("Choose a track");
    groupNames.setTextWhenNothingSelected("Choose a folder");
    channel.setName("Analysis channels");
    channel.addItemList({"Stereo","Left","Right","Mid","Side"},1);
    channel.setSelectedId(1,dontSendNotification);
    range.setName("Display range");
    range.addItemList({"60 dB","84 dB","108 dB"},1);
    range.setSelectedId(2,dontSendNotification);
    waterSource.setName("History source");
    waterSource.addItemList({"Track","Folder","Master"},1);
    waterSource.setSelectedId(3,dontSendNotification);
    range.onChange=[this] { bottom=-float(36+24*range.getSelectedId());repaint(); };
    channel.onChange=[this] {
        // Keep the selected channel's readings coherent even when frozen.
        for(auto* lane:lanes)
        {
            lane->trace.held.fill(Band::floorDb);
            lane->trace.update((mutagen::analysis::Channel)(channel.getSelectedId()-1),200.f);
            for(auto& row:lane->history)row.fill(Band::floorDb);
        }
        repaint();
    };
    trackNames.onChange=[this] {
        const auto index=trackNames.getSelectedId()-1;
        if(!isPositiveAndBelow(index,(int)getProject().tracks.size())) return;
        selected=index;
        track.button.setToggleState(true,dontSendNotification);
        waterSource.setSelectedId(1,dontSendNotification);
        const auto id=getProject().tracks[(size_t)selected].folderId;
        if(id.isNotEmpty()) {folderId=id;group.button.setToggleState(true,dontSendNotification);}
        updateChoices(true);
    };
    groupNames.onChange=[this] {
        const auto index=groupNames.getSelectedId()-1;
        if(!isPositiveAndBelow(index,(int)getProject().trackFolders.size())) return;
        folderId=getProject().trackFolders[(size_t)index].id;
        group.button.setToggleState(true,dontSendNotification);
        waterSource.setSelectedId(2,dontSendNotification);
        updateChoices(true);
    };
    for(int i=0;i<3;++i) lanes[i]->button.onClick=[this,i] {
        if (view.getToggleState())
        {
            lanes[i]->button.setToggleState(true,dontSendNotification);
            waterSource.setSelectedId(i+1,dontSendNotification);
        }
        if(!track.button.getToggleState() && !group.button.getToggleState() && !master.button.getToggleState())
            master.button.setToggleState(true,dontSendNotification);
        repaint();
    };
    view.onClick=[this] {updateView();};
    waterSource.onChange=[this] {repaint();};
    freeze.onClick=[this] {frozen=freeze.getToggleState();repaint();};
    peak.onClick=[this] {
        for(auto* lane:lanes)lane->trace.held=lane->trace.db;
        repaint();
    };
    reset.onClick=[this] {resetView();};
    freeze.setTooltip("Pause the display while the audio keeps playing");
    view.setTooltip("Switch between a frequency plot and a 3D history of the last few seconds");
    reset.setTooltip("Restore full range, clear held peaks and resume the live display");
    peak.setTooltip("Keep the maximum at each frequency until you reset");
    updateView();
    setSize(1000,560);
}
SpectrumPanel::~SpectrumPanel() {stop();}
void SpectrumPanel::inspect(int index,const String& folder,bool justMaster)
{
    const auto& song=getProject();
    selected=isPositiveAndBelow(index,(int)song.tracks.size())?index:-1;
    folderId=folder;
    if(folderId.isEmpty() && selected>=0) folderId=song.tracks[(size_t)selected].folderId;
    track.button.setToggleState(selected>=0 && !justMaster,dontSendNotification);
    group.button.setToggleState(folderId.isNotEmpty() && !justMaster,dontSendNotification);
    master.button.setToggleState(true,dontSendNotification);
    waterSource.setSelectedId(justMaster?3:selected>=0?1:folderId.isNotEmpty()?2:3,dontSendNotification);
    updateChoices(true);
    lastFrame=Time::getMillisecondCounterHiRes();
    displayClock.start(*this,[this] { updateFrame(); });
}
void SpectrumPanel::stop()
{
    displayClock.stop();
    if(subscribed) if(auto* feed=source();feed && feed->revision()==generation)feed->close();
    subscribed=false;
}
void SpectrumPanel::connect()
{
    if(auto* feed=source())
    {
        generation=feed->select(selected,membership);
        subscribed=true;
    }
    else subscribed=false;
}
void SpectrumPanel::updateChoices(bool force)
{
    const auto& song=getProject();
    const auto n=(int)song.tracks.size(),m=(int)song.trackFolders.size();
    const auto trackName=[&](int i) {return String(i+1).paddedLeft('0',2)+"  "+song.tracks[(size_t)i].name;};
    bool changed=trackNames.getNumItems()!=n || groupNames.getNumItems()!=m;
    for(int i=0;i<n && !changed;++i)changed=trackNames.getItemText(i)!=trackName(i);
    for(int i=0;i<m && !changed;++i)changed=groupNames.getItemText(i)!=song.trackFolders[(size_t)i].name;
    if(changed)
    {
        trackNames.clear(dontSendNotification);
        groupNames.clear(dontSendNotification);
        for(int i=0;i<n;++i)trackNames.addItem(trackName(i),i+1);
        for(int i=0;i<m;++i)groupNames.addItem(song.trackFolders[(size_t)i].name,i+1);
    }
    if(selected>=n)selected=-1;
    int folder=-1;
    for(int i=0;i<m;++i)if(song.trackFolders[(size_t)i].id==folderId)folder=i;
    if(folder<0)folderId.clear();
    trackNames.setEnabled(n>0);
    groupNames.setEnabled(m>0);
    if(changed || force)
    {
        groupNames.setTextWhenNothingSelected(m?"Choose a folder":"No folders");
        trackNames.setSelectedId(selected+1,dontSendNotification);
        groupNames.setSelectedId(folder+1,dontSendNotification);
    }
    track.button.setEnabled(selected>=0);
    group.button.setEnabled(folder>=0);
    if(selected<0)track.button.setToggleState(false,dontSendNotification);
    if(folder<0)group.button.setToggleState(false,dontSendNotification);
    for (int i=0;i<2;++i)
    {
        const bool enabled=lanes[i]->button.isEnabled();
        waterSource.setItemEnabled(i+1,enabled);
        if(!enabled && waterSource.getSelectedId()==i+1)waterSource.setSelectedId(3,dontSendNotification);
    }
    if(!track.button.getToggleState() && !group.button.getToggleState()) master.button.setToggleState(true,dontSendNotification);
    std::vector<unsigned char> next((size_t)n,0);
    if(folder>=0) for(int i=0;i<n;++i)next[(size_t)i]=song.tracks[(size_t)i].folderId==folderId;
    if (force || membership!=next || changed)
    {
        membership=std::move(next);
        frozen=false;freeze.setToggleState(false,dontSendNotification);
        clear();connect();
    }
}
void SpectrumPanel::clear()
{
    for(auto* lane:lanes)lane->clear();
    historyIndex=idle=0;
    lastHistory=-100.;
    times.fill(0.);
    repaint();
}
void SpectrumPanel::resetView()
{
    low=0;high=1;slope=.44f;perspective=.18f;
    frozen=false;freeze.setToggleState(false,dontSendNotification);
    for(auto* lane:lanes)lane->trace.held=lane->trace.db;
    repaint();
}
void SpectrumPanel::updateView()
{
    const bool water=view.getToggleState();
    waterSource.setVisible(water);
    peak.setVisible(!water);
    resized();repaint();
}
void SpectrumPanel::resized()
{
    auto bounds=getLocalBounds().reduced(18,12);
    auto bar=bounds.removeFromTop(29);
    auto place=[&](Component& widget,int w){widget.setBounds(bar.removeFromRight(w));bar.removeFromRight(8);};
    place(reset,63);place(freeze,68);
    place(view,94);place(view.getToggleState()?static_cast<Component&>(waterSource):static_cast<Component&>(peak),98);
    place(range,94);place(channel,97);
    bounds.removeFromTop(15);
    auto row=bounds.removeFromTop(31);
    master.button.setBounds(row.removeFromRight(89));
    row.removeFromRight(12);
    const auto left=row.removeFromLeft((row.getWidth()-12)/2);
    row.removeFromLeft(12);
    track.button.setBounds(left.withWidth(68));
    trackNames.setBounds(left.withTrimmedLeft(72));
    group.button.setBounds(row.removeFromLeft(75));
    row.removeFromLeft(4);
    groupNames.setBounds(row);
    plot=getLocalBounds().toFloat().withTrimmedLeft(61).withTrimmedRight(34).withTrimmedTop(155).withTrimmedBottom(68);
}
void SpectrumPanel::updateFrame()
{
    if(!isShowing())
    {
        if(subscribed)if(auto* feed=source();feed && feed->revision()==generation)feed->close();
        subscribed=false;
        return;
    }
    refresh();
}
void SpectrumPanel::refresh()
{
    const auto now=Time::getMillisecondCounterHiRes();
    const auto dt=jlimit(.001f,.15f,(float)((now-lastFrame)*.001));
    lastFrame=now;
    if (++choiceTick>=20){choiceTick=0; updateChoices(false);}
    auto* feed=source();
    if (!feed)
    {
        if(subscribed){clear();subscribed=false;}
        return;
    }
    if (!subscribed || generation!=feed->revision()){clear();connect();}
    if (frozen){feed->discard();return;}
    const auto sr=feed->sampleRate.load(std::memory_order_relaxed);
    if(sr!=rate && sr>0){rate=sr;clear();}
    int frames=0;
    feed->drain([this,&frames](const auto& frame){
        if (frame.generation!=generation) return;
        track.trace.add(frame.track);
        group.trace.add(frame.folder);
        master.trace.add(frame.master);
        ++frames;
    });
    if(frames>0)
    {
        idle=0;
        const auto ch=static_cast<mutagen::analysis::Channel>(channel.getSelectedId()-1);
        for(auto* lane:lanes)
            if(lane->button.isEnabled())lane->trace.update(ch,dt*38.f);
    }
    else
    {
        idle=jmin(200,idle+1);
        if (idle>6 && idle<172)
            for(auto* lane:lanes)lane->trace.fade(dt*74.f);
        if (idle>171) return;
    }
    // Keep the same history duration as the 30 Hz version. The front
    // trace still follows every frame on a 60 Hz display.
    if ((frames || idle>6) && (now-lastHistory>=31. || !isShowing()))
    {
        appendHistory();
        lastHistory=now;
    }
    repaint();
}
float SpectrumPanel::hz(float x) const {return 20.f*std::pow(1000.f,low+(high-low)*x);}
float SpectrumPanel::logX(float f) const {return plot.getX()+plot.getWidth()*(std::log(f/20.f)/std::log(1000.f)-low)/(high-low);}
float SpectrumPanel::dbY(float d) const {return plot.getBottom()-jlimit(0.f,1.f,(d-bottom)/(ceiling-bottom))*plot.getHeight();}
void SpectrumPanel::appendHistory()
{
    for(auto* lane:lanes)
    {
        auto& row=lane->history[(size_t)historyIndex];
        if(!lane->button.isEnabled())continue;
        const auto step=std::pow(1000.f,1.f/samples);
        float f=20;
        for(auto& v:row)
        {
            v=lane->trace.read(f,f*step,(float)rate); f*=step;
        }
    }
    times[(size_t)historyIndex]=lastFrame;
    historyIndex=(historyIndex+1)%rows;
}

void SpectrumPanel::drawLegend(Graphics& g)
{
    const float width=(float)(getWidth()-36)/3;
    for(int i=0;i<3;++i)
    {
        auto& lane=*lanes[i];
        const auto x=18.f+width*i;
        const bool active=lane.button.isEnabled() &&
            (view.getToggleState()?waterSource.getSelectedId()==i+1:lane.button.getToggleState());
        auto area=Rect{x,101.f,width-10,28.f};
        auto accent=active?lane.colour:dim.withAlpha(.6f);
        g.setColour(accent);
        g.fillRoundedRectangle(area.removeFromLeft(3).reduced(0,5),1.5f);
        area.removeFromLeft(8);
        writeText(g,area.removeFromLeft(61),lane.title,accent,14,Justification::centredLeft,true);
        if (!active)
        {
            writeText(g,area,lane.button.isEnabled()?"Hidden":"Unassigned",dim);
            continue;
        }
        const float f=lane.trace.dominant((float)rate);
        auto value=area.removeFromLeft(jmin(area.getWidth()*.55f,96.f));
        writeText(g,value,formatHz(f),bright,15,Justification::centredLeft,true);
        if(f>0.f)
        {
            const auto bin=jlimit(0,Band::bins-1,roundToInt(f*Band::samples/rate));
            writeText(g,area,formatDb(lane.trace.db[(size_t)bin]),accent,14);
        }
    }
}

void SpectrumPanel::drawSpectrum(Graphics& g)
{
    const auto left=plot.getX(),right=plot.getRight(),top=plot.getY(),base=plot.getBottom();
    g.setColour(dark);g.fillRect(plot);
    writeText(g,{8,top-24,44,19},"dBFS",label,11,Justification::centredRight);
    for (int db=0;db>=(int)bottom;db-=6)
    {
        const auto y=dbY((float)db);
        g.setColour(lineInk.withAlpha(db%12==0?1.f:.45f));
        g.drawHorizontalLine(roundToInt(y),left,right);
        if(db%12==0 || plot.getHeight()*6.f/-bottom>17)
            writeText(g,{4,y-9,47,18},String(db),label,12,Justification::centredRight);
    }
    float previous=left-50;
    for (int scale=1;scale<=10000;scale*=10)
        for(int division=1;division<=9;++division)
        {
            const int f=scale*division;
            if(f<20 || f>20000)continue;
            const float x=logX((float)f);
            if(x<left-.01f || x>right+.01f)continue;
            const auto major=division==1 || division==2 || division==5;
            g.setColour(lineInk.withAlpha(major?1.f:.5f));
            g.drawVerticalLine(roundToInt(x),top,base);
            if ((major || ((high-low)<.42f && logX((float)(f+scale))-x>=48)) && x-previous>=42)
            {
                writeText(g,{x-26,base+4,52,19},f>=1000?String(f/1000)+"k":String(f),label,12,Justification::centred);
                previous=x;
            }
        }
    Graphics::ScopedSaveState clip(g);
    g.reduceClipRegion(plot.getSmallestIntegerContainer().expanded(1));
    for(int index=2;index>=0;--index)
    {
        const auto& lane=*lanes[index];
        if(!lane.button.isEnabled() || !lane.button.getToggleState())continue;
        const auto tint=lane.colour;
        const auto step=std::pow(1000.f,(high-low)/plot.getWidth());
        float f=hz(0);
        Path trace,maxima;
        const bool hold=peak.getToggleState();
        for(int i=0;i<=(int)plot.getWidth();++i)
        {
            const auto next=f*step;
            const float x=left+i;
            const float y=dbY(lane.trace.read(f,next,(float)rate));
            if(i==0)trace.startNewSubPath(x,y);else trace.lineTo(x,y);
            if(hold)
            {
                const float y2=dbY(Band::read(lane.trace.held,f,next,(float)rate));
                if(i==0)maxima.startNewSubPath(x,y2);else maxima.lineTo(x,y2);
            }
            f=next;
        }
        if(hold)
        {
            g.setColour(tint.withAlpha(.45f));
            g.strokePath(maxima,PathStrokeType(1.f));
        }
        g.setColour(tint.withAlpha(.97f));
        g.strokePath(trace,PathStrokeType(1.7f,PathStrokeType::curved));
        trace.lineTo(right,base+2);trace.lineTo(left,base+2);trace.closeSubPath();
        g.setGradientFill(ColourGradient(tint.withAlpha(.32f),left,top,tint.withAlpha(.012f),left,base,false));
        g.fillPath(trace);
    }
}

void SpectrumPanel::drawHistory(Graphics& g)
{
    const auto& lane=*lanes[jlimit(0,2,waterSource.getSelectedId()-1)];
    const auto w=plot.getWidth(),h=plot.getHeight(),depth=h*slope;
    const auto front=plot.getBottom(),x=plot.getX();
    const auto drift=w*perspective;
    const auto span=w-std::abs(drift);
    const auto foot=x+jmax(0.f,-drift);
    const auto size=h-depth;
    auto leftEdge=[=](float z){return foot+(drift+span*.06f)*z;};
    auto spanAt=[=](float z){return span*(1.f-.12f*z);};
    const auto tint=lane.colour;
    g.setColour(dark);g.fillRect(plot.expanded(8,5));
    for(int d=0;d>=(int)bottom;d-=12)
    {
        const float y=plot.getY()-d*size/-bottom;
        g.setColour(lineInk);
        g.drawLine(leftEdge(1),y,leftEdge(1)+spanAt(1),y);
        if(size*12.f/-bottom>15 || d%24==0)
            writeText(g,{leftEdge(1)-43,y-9,37,18},String(d),label,11,Justification::centredRight);
    }
    float last=foot-60;
    for(const int hzTick:{20,30,50,70,100,150,200,300,500,700,1000,1500,2000,3000,5000,7000,10000,15000,20000})
    {
        const auto fraction=(logX((float)hzTick)-x)/w;
        if(fraction<0 || fraction>1)continue;
        const auto startX=foot+fraction*span;
        if(startX-last<44)continue;
        last=startX;
        const auto endX=leftEdge(1)+fraction*spanAt(1);
        g.setColour(lineInk);
        g.drawLine(startX,front,endX,front-depth);
        g.drawLine(endX,front-depth,endX,plot.getY());
        writeText(g,{startX-27,front+5,54,18},hzTick>=1000?String(hzTick*.001f,hzTick%1000?1:0)+"k":String(hzTick),
                  label,12,Justification::centred);
    }
    for(int age=rows-1;age>=0;--age)
    {
        const int index=(historyIndex+rows-1-age)%rows;
        const float z=age/(float)(rows-1);
        const auto& row=lane.history[(size_t)index];
        const float y=front-depth*z,x0=leftEdge(z),dx=spanAt(z);
        const float height=size*(1.f-z*.08f);
        Path ridge;
        const auto at=[&](float p) {
            const float i=jlimit(0.f,float(samples-1),(low+p*(high-low))*samples);
            const auto k=jmin(samples-2,(int)i);
            return y-height*jlimit(0.f,1.f,(jmap(i-k,row[(size_t)k],row[(size_t)k+1])-bottom)/-bottom);
        };
        ridge.startNewSubPath(x0,at(0));
        for(int j=1;j<=samples;++j)
        {
            const auto p=j/(float)samples;
            ridge.lineTo(x0+dx*p,at(p));
        }
        g.setColour(tint.interpolatedWith(Colour(0xff5679c6),z*.86f).withAlpha(1.f-.65f*z));
        g.strokePath(ridge,PathStrokeType(age==0?2.f:1.f,PathStrokeType::curved));
        ridge.lineTo(x0+dx,y+1);ridge.lineTo(x0,y+1);ridge.closeSubPath();
        const auto fill=tint.interpolatedWith(dark,.50f+.38f*z);
        g.setGradientFill(ColourGradient(fill.withAlpha(.88f),x0,y-height,dark.withAlpha(.92f),x0,y,false));
        g.fillPath(ridge);
    }
    const auto first=times[(size_t)historyIndex],latest=times[(size_t)((historyIndex+rows-1)%rows)];
    const auto elapsed=(latest-first)*.001;
    if(first>0. && elapsed>0.)
        writeText(g,{leftEdge(1),plot.getY()-23,210,18},String(elapsed,2)+" s ago",label,12);
    writeText(g,{foot+span-94,front-20,90,17},frozen?"Frozen":"Now",bright,12,Justification::centredRight);
}

void SpectrumPanel::drawCursor(Graphics& g)
{
    if(!plot.contains(cursor) || view.getToggleState())return;
    const auto f=hz((cursor.x-plot.getX())/plot.getWidth());
    const auto next=hz((cursor.x+1-plot.getX())/plot.getWidth());
    int count=0;
    for(auto* lane:lanes)if(lane->button.getToggleState()&&lane->button.isEnabled())++count;
    const float height=42.f+20*count;
    Rect box(cursor.x+14,cursor.y+12,205.f,height);
    if(box.getRight()>plot.getRight())box=box.withRightX(cursor.x-14);
    if(box.getBottom()>plot.getBottom())box=box.withBottomY(plot.getBottom());
    g.setColour(bright.withAlpha(.38f));
    g.drawVerticalLine(roundToInt(cursor.x),plot.getY(),plot.getBottom());
    g.drawHorizontalLine(roundToInt(cursor.y),plot.getX(),plot.getRight());
    g.setColour(Colour(0xf6182534));g.fillRoundedRectangle(box,6);
    g.setColour(Colour(0xff415568));g.drawRoundedRectangle(box,6,1);
    box.reduce(11,5);
    auto head=box.removeFromTop(26);
    writeText(g,head.removeFromLeft(91),formatHz(f),bright,15,Justification::centredLeft,true);
    writeText(g,head,noteLabel(f),label,12,Justification::centredRight);
    for(auto* lane:lanes)
    {
        if(!lane->button.isEnabled() || !lane->button.getToggleState())continue;
        const float v=lane->trace.read(f,next,(float)rate);
        auto row=box.removeFromTop(20);
        writeText(g,row,lane->title,lane->colour,13);
        writeText(g,row,formatDb(v),bright,13,Justification::centredRight,true);
        if(v>bottom)
        {
            g.setColour(lane->colour);g.fillEllipse(cursor.x-4,dbY(v)-4,8,8);
            g.setColour(dark);g.fillEllipse(cursor.x-2,dbY(v)-2,4,4);
        }
    }
}

void SpectrumPanel::paint(Graphics& g)
{
    g.fillAll(panel);
    writeText(g,{18,10,106,32},"Spectrum",bright,22,Justification::centredLeft,true);
    const bool live=subscribed && idle<10 && !frozen;
    const auto led=live?mint:frozen?Colour(0xffffc67d):dim;
    g.setColour(led);g.fillEllipse(134,23,7,7);
    const String status=frozen?"Frozen":!subscribed?"Offline":live?"Live":"Idle";
    writeText(g,{148,12,(float)channel.getX()-156,29},status+"    "+String(rate/1000.,rate%1000?1:0)+" kHz",led,13);
    drawLegend(g);
    if(view.getToggleState())drawHistory(g);
    else {drawSpectrum(g);drawCursor(g);}
    auto help=getLocalBounds().toFloat().removeFromBottom(32.f).reduced(18.f,0.f);
    writeText(g,help.removeFromRight(188),String(Band::samples)+" FFT    /    Hann    /    Hz",dim,12,Justification::centredRight);
    const String hint=view.getToggleState()?"Drag to rotate and tilt     Scroll to zoom     Double-click to fit":
        "Hover to read a frequency     Scroll to zoom     Drag to pan     Double-click to fit";
    writeText(g,help,hint,label,12.5f);
}
void SpectrumPanel::mouseMove(const MouseEvent& e)
{
    cursor=e.position;
    setMouseCursor(plot.contains(cursor)?(view.getToggleState()?MouseCursor::DraggingHandCursor:
                   MouseCursor::CrosshairCursor):MouseCursor::NormalCursor);
    repaint();
}
void SpectrumPanel::mouseExit(const MouseEvent&) {cursor={-1,-1};repaint();}
void SpectrumPanel::mouseDown(const MouseEvent& e)
{
    if(!plot.contains(e.position))return;
    start=cursor=e.position;startLow=low;startHigh=high;
    startSlope=slope;startPerspective=perspective;
}
void SpectrumPanel::mouseDrag(const MouseEvent& e)
{
    if(!plot.contains(e.getMouseDownPosition().toFloat()))return;
    cursor=e.position;
    if(view.getToggleState())
    {
        perspective=jlimit(-.42f,.42f,startPerspective+(cursor.x-start.x)/plot.getWidth());
        slope=jlimit(.14f,.78f,startSlope+(cursor.y-start.y)/plot.getHeight());
    }
    else
    {
        const auto span=startHigh-startLow;
        low=jlimit(0.f,1.f-span,startLow+(start.x-cursor.x)*span/plot.getWidth());
        high=low+span;
    }
    repaint();
}
void SpectrumPanel::mouseDoubleClick(const MouseEvent& e)
{
    if(!plot.contains(e.position))return;
    low=0;high=1;slope=.44f;perspective=.18f;repaint();
}
void SpectrumPanel::mouseWheelMove(const MouseEvent& e,const MouseWheelDetails& wheel)
{
    if(!plot.contains(e.position))return;
    cursor=e.position;
    const float u=(cursor.x-plot.getX())/plot.getWidth();
    const auto span=jlimit(.09f,1.f,(high-low)*std::exp(-wheel.deltaY*1.75f));
    low=jlimit(0.f,1.f-span,low+u*((high-low)-span));
    high=low+span;repaint();
}
} // namespace aims
