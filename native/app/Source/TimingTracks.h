#pragma once
#include "ProjectModel.h"
#include <juce_gui_basics/juce_gui_basics.h>

namespace aims
{
class TimingTracks final : public juce::Component
{
public:
    std::function<const ProjectState&()> read;
    std::function<void(const PerformanceMap&,const PerformanceMap&,bool)> edit;

    TimingTracks()
    {
        for(auto* button:{&line,&curve,&triangle,&clearTempo,&clearSwing})
            addAndMakeVisible(button);
        line.onClick=[this]{setTool(0);};
        curve.onClick=[this]{setTool(1);};
        triangle.onClick=[this]{setTool(2);};
        clearTempo.onClick=[this]{clear(true);};
        clearSwing.onClick=[this]{clear(false);};
        setTool(0);
    }
    void resized() override
    {
        auto row=getLocalBounds().removeFromTop(25).reduced(2,1);
        for(auto* button:{&line,&curve,&triangle}) button->setBounds(row.removeFromLeft(76).reduced(2,0));
        clearSwing.setBounds(row.removeFromRight(92).reduced(2,0));
        clearTempo.setBounds(row.removeFromRight(92).reduced(2,0));
    }
    void paint(juce::Graphics& g) override
    {
        if(!read) return;
        auto& p=read();
        g.fillAll(findColour(juce::ResizableWindow::backgroundColourId).darker(.38f));
        auto colour=findColour(juce::Label::textColourId);
        g.setColour(colour);g.setFont(13.f);
        g.drawFittedText("Drag across a lane between the locators   /   Shift for fine timing",240,1,getWidth()-430,23,juce::Justification::centred,1);
        for(bool isTempo:{true,false})
        {
            auto box=laneBox(isTempo);
            auto& data=isTempo?p.timing.tempo:p.timing.swing;
            auto value=[&](double tick){return isTempo?PerformanceMap::at(data,tick,p.bpm):p.timing.swingAt(tick);};
            const int tick=dragging?endTick:p.playheadTick;
            g.setColour(colour);
            g.drawText(isTempo?"TEMPO":"SWING",4,box.getY()+4,82,17,juce::Justification::centredLeft);
            g.drawText(juce::String(value(tick),1)+(isTempo?" bpm":"%"),4,box.getY()+21,82,17,juce::Justification::centredLeft);
            g.setColour(colour.withAlpha(.05f));g.fillRect(box);
            int step=ticksPerBar(p);
            while(step<length()/22) step*=2;
            for(int t=p.leftLocatorTick;t<p.rightLocatorTick;t+=step)
            {
                auto x=toX(t);g.setColour(colour.withAlpha(.16f));g.drawVerticalLine((int)x,(float)box.getY(),(float)box.getBottom());
                if(isTempo){g.setColour(colour.withAlpha(.52f));g.drawText(juce::String(1+t/ticksPerBar(p)),(int)x+3,box.getY(),38,14,juce::Justification::centredLeft);}
            }
            auto y=[&](double v){return (float)(box.getBottom()-3-(box.getHeight()-6)*std::clamp(isTempo?(v-20.)/280.:v/100.,0.,1.));};
            auto ink=isTempo?juce::Colour(0xff83b4f1):juce::Colour(0xff64ceb4);
            g.setColour(data.empty()?ink.withAlpha(.5f):ink);
            juce::Path path;path.startNewSubPath((float)box.getX(),y(value(p.leftLocatorTick)));
            for(auto& pt:data) if(pt.tick>=p.leftLocatorTick && pt.tick<=p.rightLocatorTick)
            {
                float x=toX(pt.tick),py=y(value(pt.tick));path.lineTo(x,py);
                g.fillEllipse(x-2,py-2,4,4);
            }
            path.lineTo((float)box.getRight(),y(value(p.rightLocatorTick)));
            g.strokePath(path,juce::PathStrokeType(1.8f));
            g.setColour(colour.withAlpha(.65f));
            g.drawVerticalLine((int)toX(tick),(float)box.getY(),(float)box.getBottom());
        }
    }
    void mouseDown(const juce::MouseEvent& e) override
    {
        tempo=laneBox(true).contains(e.getPosition());
        if (!tempo && !laneBox(false).contains(e.getPosition()))return;
        before=read().timing;dragging=true;
        beginTick=toTick(e);beginValue=toValue(e);
        mouseDrag(e);
    }
    void mouseDrag(const juce::MouseEvent& e) override
    {
        if(!dragging)return;
        auto map=before;
        auto& data=tempo?map.tempo:map.swing;
        if(!tempo)
        {
            for(auto& pt:data)pt.value=map.swingAt(pt.tick);
            map.reference=map.amount;
        }
        endTick=toTick(e);
        auto left=std::min(beginTick,endTick),right=std::max(beginTick,endTick);
        const double v=toValue(e),base=tempo?read().bpm:map.amount;
        if(data.empty() && left>0) data.push_back({0,base});
        data.erase(std::remove_if(data.begin(),data.end(),[&](auto& pt){return pt.tick>=left && pt.tick<=right;}),data.end());
        const int segments=right==left?0:(tool==1?std::min(32,right-left):(tool==2?std::min(2,right-left):1));
        for(int i=0;i<=segments;++i)
        {
            const auto z=segments?double(i)/segments:1.;
            double y=segments==0?1.:tool==1?z*z*(3-2*z):tool==2 && segments==2?1-std::abs(2*z-1):z;
            data.push_back({juce::roundToInt(beginTick+z*(endTick-beginTick)),beginValue+y*(v-beginValue)});
        }
        if(tempo && left>0 && before.tempo.empty() && left>1) data.push_back({left-1,base});
        if(!tempo && left>1 && before.swing.empty()) data.push_back({left-1,base});
        map.prepare();edit(before,map,false);repaint();
    }
    void mouseUp(const juce::MouseEvent&) override
    {
        if(!dragging)return;
        dragging=false;auto now=read().timing;edit(before,now,true);repaint();
    }
private:
    int length() const {return juce::jmax(1,read().rightLocatorTick-read().leftLocatorTick);}
    juce::Rectangle<int> laneBox(bool top) const
    {
        int h=(getHeight()-28)/2;
        return {88,26+(top?0:h),juce::jmax(1,getWidth()-96),h-3};
    }
    float toX(int tick) const {auto b=laneBox(true);return b.getX()+float(tick-read().leftLocatorTick)/length()*b.getWidth();}
    int toTick(const juce::MouseEvent& e) const
    {
        auto b=laneBox(true);
        int grid=e.mods.isShiftDown()?1:juce::jmax(1,read().timing.step);
        return read().leftLocatorTick+juce::jlimit(0,length(),grid*juce::roundToInt((e.x-b.getX())*double(length())/b.getWidth()/grid));
    }
    double toValue(const juce::MouseEvent& e) const
    {
        auto box=laneBox(tempo);
        const auto f=std::clamp((box.getBottom()-3.-e.y)/(box.getHeight()-6.),0.,1.);
        return std::round(tempo?20.+280*f:100*f);
    }
    void clear(bool t)
    {
        auto start=read().timing,now=start;
        if(t)now.tempo.clear();else{now.swing.clear();now.reference=0;}
        edit(start,now,true);
    }
    void setTool(int i)
    {
        tool=i;int n=0;
        for(auto* b:{&line,&curve,&triangle})b->setToggleState(i==n++,juce::dontSendNotification);
    }
    juce::TextButton line{"Ramp"},curve{"Curve"},triangle{"Triangle"},clearTempo{"Clear tempo"},clearSwing{"Clear swing"};
    int tool=0,beginTick=0,endTick=0;
    double beginValue=0;
    bool tempo=false,dragging=false;
    PerformanceMap before;
};
}

