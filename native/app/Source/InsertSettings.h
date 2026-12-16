#pragma once
#include <juce_core/juce_core.h>

namespace aims::insertSettings
{
// Old songs store one object per rack reference. Keep that first key and give
// later instances of the same effect individual values, even on the master.
inline juce::Identifier key(const juce::StringArray& chain,int index)
{
    int occurrence=1;
    for(int i=0;i<index;++i)
        if(chain[i]==chain[index]) ++occurrence;
    if(occurrence==1)return juce::Identifier(chain[index]);
    return juce::Identifier(chain[index]+" #"+juce::String(occurrence));
}

inline juce::var read(const juce::var& settings,const juce::StringArray& chain,int index)
{
    return settings.getProperty(key(chain,index),settings.getProperty(juce::Identifier(chain[index]),{}));
}

inline void write(juce::var& settings,const juce::StringArray& chain,int index,const juce::var& values)
{
    // Project undo objects may share their DynamicObjects with the live model.
    auto next=settings.isObject()?settings.clone():juce::var(new juce::DynamicObject());
    next.getDynamicObject()->setProperty(key(chain,index),values);
    settings=next;
}

// Remove or move one slot while preserving each instance's settings. A newly
// appended instance uses defaults, even when an earlier instance was edited.
inline juce::var reorder(const juce::var& old,const juce::StringArray& chain,int from,int to)
{
    juce::Array<juce::var> slots;
    for(int i=0;i<chain.size();++i)slots.add(read(old,chain,i));
    auto order=chain;
    if(to<0) {slots.remove(from); order.remove(from);}
    else     {slots.move(from,to); order.move(from,to);}
    auto* next=new juce::DynamicObject();
    juce::var result(next);
    for(int i=0;i<order.size();++i)
        if(slots[i].isObject())next->setProperty(key(order,i),slots[i]);
        else if (order.indexOf(order[i])!=i)next->setProperty(key(order,i),juce::var(new juce::DynamicObject()));
    return result;
}
inline juce::var replace(const juce::var& old,juce::StringArray chain,int index,const juce::String& effect)
{
    auto next=reorder(old,chain,index,-1);
    chain.remove(index);
    chain.add(effect);
    write(next,chain,chain.size()-1,juce::var(new juce::DynamicObject()));
    return reorder(next,chain,chain.size()-1,index);
}
inline void initialise(juce::var& settings,const juce::StringArray& chain,int index)
{
    if(index>=0 && chain.indexOf(chain[index])!=index)
        write(settings,chain,index,juce::var(new juce::DynamicObject()));
}
} // namespace aims::insertSettings
