#pragma once
#include <juce_audio_processors/juce_audio_processors.h>
#include <vector>

namespace mutagen
{
// Editor and project operations are serialised on the message thread. Poll
// only inserts whose editor has been opened. A closed editor still gets one
// last read, so dragging a handle and immediately closing the window is safe.
struct InsertSnapshot
{
    struct Control { int index; juce::String name; float last; };
    std::vector<Control> controls;

    void start(const juce::AudioProcessor& processor)
    {
        if(!controls.empty())return;
        const auto& parameters=processor.getParameters();
        bool studio=false;
        for(int i=0;i<parameters.size();++i)
        {
            auto* p=parameters[i];
            const auto name=p->getName(256).trim();
            if(name=="Studio Bypass")studio=true;
            if(name.isEmpty() || name=="Program" || name=="Factory Presets"
               || name=="Bypass" || name.startsWith("MIDI CC "))continue;
            controls.push_back({i,name,p->getValue()});
        }
        // Third-party plug-ins may require opaque state or have duplicate
        // labels. Leave their state handling untouched.
        if(!studio)controls.clear();
    }
    juce::var changes(const juce::AudioProcessor& processor)
    {
        bool changed=false;
        const auto& parameters=processor.getParameters();
        for(auto& control:controls)
        {
            if(!juce::isPositiveAndBelow(control.index,parameters.size()))return {};
            const auto value=parameters[control.index]->getValue();
            changed|=control.last!=value;
            control.last=value;
        }
        if(!changed)return {};
        auto* state=new juce::DynamicObject();
        for(const auto& c:controls)
            state->setProperty(juce::Identifier(c.name),100.*juce::jlimit(0.f,1.f,c.last));
        return juce::var(state);
    }
};
} // namespace mutagen
