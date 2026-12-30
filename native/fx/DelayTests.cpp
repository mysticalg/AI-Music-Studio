#include <juce_audio_processors/juce_audio_processors.h>
#include <cmath>
#include "MixProfiles.h"
#include <iostream>
#include <stdexcept>

juce::AudioProcessor* createStudioEffect(int flavor, const char* name);
void checkGroove();

namespace
{
using namespace juce;

void check(bool ok, const char* text)
{
    if (!ok) throw std::runtime_error(text);
}

RangedAudioParameter& param(AudioProcessor& fx, const String& name)
{
    for (auto* p : fx.getParameters())
        if (p->getName(64)==name) return *static_cast<RangedAudioParameter*>(p);
    throw std::runtime_error("Missing parameter " + name.toStdString());
}

void checkProfiles()
{
    auto checkBank=[](int id, const char* name, const auto& bank)
    {
        std::unique_ptr<AudioProcessor> fx(createStudioEffect(id,name));
        int first=fx->getNumPrograms()-int(std::size(bank));
        check(first==6,"Factory program ordering");
        for (auto& p:bank)
        {
            check(fx->getProgramName(first)==p.label,"Missing FX fingerprint");
            fx->setCurrentProgram(first++);
            auto get=[&](String key){auto& v=param(*fx,key);return v.convertFrom0to1(v.getValue());};
            check(std::abs(get("FX Mix")-p.mix)<.006f,"Wrong mix");
            if constexpr (requires {p.model;})
                check(get("Dynamics Model")==p.model && std::abs(get("Comp Attack")-p.attack)<.002f &&
                    std::abs(get("Comp Release")-p.release)<.002f,"Dynamics settings");
            if constexpr (requires {p.circuit;})
                check(get("FX Circuit")==p.circuit,"Wrong circuit");
            if constexpr (requires {p.leftMs;})
            {
                if (first==7) continue; // Existing tempo-synced Astral Delay
                check(std::abs(1000*get("Delay Time")+get("Delay Left Fine")-p.leftMs)<.02f &&
                      std::abs(1000*get("Delay Right Time")+get("Delay Right Fine")-p.rightMs)<.02f,"Tap times");
            }
        }
    };
    checkBank(100,"AI Delay",mutagenFX::delays);
    checkBank(101,"AI Reverb",mutagenFX::spaces);
    checkBank(102,"AI Chorus",mutagenFX::choruses);
    checkBank(103,"AI Flanger",mutagenFX::flangers);
    checkBank(104,"AI Phaser",mutagenFX::phasers);
    checkBank(107,"AI Compressor",mutagenFX::dynamics);
}

// Keep the attack and recovery estimates in the analyser tied to actual
// wet renders, including the slow release after a sustained signal.
void checkDynamicsTiming()
{
    constexpr int rate = 44100, blockSize = 337, samples = rate * 5;
    for (size_t m = 0; m < std::size(mutagenFX::dynamics); ++m)
    {
        const auto& preset = mutagenFX::dynamics[m];
        const auto& expected = mutagenFX::measuredDynamics[m];
        std::unique_ptr<AudioProcessor> fx(createStudioEffect(107, "AI Compressor"));
        fx->setCurrentProgram(6 + (int)m);
        auto set = [&](const String& key, float level)
        {
            auto& value = param(*fx, key);
            value.setValueNotifyingHost(value.convertTo0to1(level));
        };
        set("Threshold", -22.f);
        set("Ratio", 4.f);
        set("FX Mix", 1.f);
        set("Makeup Gain", 0.f);
        fx->setRateAndBufferSizeDetails(rate, blockSize);
        fx->prepareToPlay(rate, blockSize);
        fx->reset();
        std::vector<float> gain(samples);
        AudioBuffer<float> block(2, blockSize);
        MidiBuffer midi;
        const int a = rate / 4, b = a + rate / 10, c = 3 * rate / 2, d = c + rate * 2;
        for (int i = 0; i < samples; i += blockSize)
        {
            for (int j = 0; j < blockSize; ++j)
            {
                int t = i + j;
                float amplitude = (t >= a && t < b) || (t >= c && t < d) ? .5f : .012f;
                block.setSample(0, j, t % 2 ? -amplitude : amplitude);
                block.setSample(1, j, t % 2 ? -.01f : .01f);
            }
            fx->processBlock(block, midi);
            for (int j = 0; j < blockSize && i + j < samples; ++j)
                gain[(size_t)(i + j)] = -Decibels::gainToDecibels(std::abs(block.getSample(1, j)) * 100.f);
        }
        fx->releaseResources();
        const auto verify = [&](int start, float target, bool rising, double ms, const char* label)
        {
            int n = start;
            while (n < samples && (rising ? gain[(size_t)n] < target : gain[(size_t)n] > target))
                ++n;
            const double observed = 1000. * (n - start) / rate;
            // Allow for coefficient rounding in different libm implementations.
            if (n == samples || std::abs(observed - ms) > .055)
                throw std::runtime_error(std::string(preset.label) + " " + label + " measured "
                    + std::to_string(observed) + " ms, expected " + std::to_string(ms));
        };
        const auto shortGr = gain[(size_t)(b - 45)], longGr = gain[(size_t)(d - 45)];
        check(shortGr > 1.f && longGr > 1.f, "Step input must cause gain reduction");
        verify(a, .63f * shortGr, true, expected.attack63, "attack");
        verify(b, .5f * shortGr, false, expected.short50, "short half-recovery");
        verify(d, .5f * longGr, false, expected.long50, "long half-recovery");
        verify(d, .1f * longGr, false, expected.long90, "long tail");
    }
    std::cout << "PASS - 48 rendered dynamics timing measurements" << std::endl;
}

void bandIsolation()
{
    std::unique_ptr<AudioProcessor> fx(createStudioEffect(107,"AI Compressor"));
    fx->setRateAndBufferSizeDetails(48000,256);
    fx->prepareToPlay(48000,256);
    auto set=[&](String key,float level){
        auto& v=param(*fx,key);
        v.setValueNotifyingHost(v.convertTo0to1(level));
    };
    set("Dynamics Model",12);
    set("Threshold",-18);
    set("Makeup Gain",0);
    set("FX Mix",1);
    set("Comp Attack",2);
    MidiBuffer midi;
    for (int mode:{0,1,2})
    {
        fx->reset();
        set("Ratio",mode==0 ? 1.f : 8.f);
        AudioBuffer<float> block(2,48000);
        for(int i=0;i<48000;++i)
        {
            block.setSample(0,i,.65f*std::sin(float(i)*.00654f));
            block.setSample(1,i,.02f*std::sin(float(i)*(mode==2?.00654f:1.0472f)));
        }
        const AudioBuffer<float> dry(block);
        fx->processBlock(block,midi);
        auto level=[&](int channel){return block.getRMSLevel(channel,24000,24000)/dry.getRMSLevel(channel,24000,24000);};
        if(mode==0)
        {
            for (int j=0;j<2;++j)
                for(int i=0;i<48000;++i)
                    check(std::abs(block.getSample(j,i)-dry.getSample(j,i))<.00001f,"Three-band reconstruction");
        }
        else if(mode==1)
            check(level(1)>level(0)*1.32f,"Band separation");
        else
            check(std::abs(level(1)-level(0))<.001f,"Band stereo linking");
    }
    fx->releaseResources();
}


void renders(int rate)
{
    MidiBuffer midi;
    for (auto id : {101, 102, 103, 104, 107})
    {
        std::unique_ptr<AudioProcessor> fx(createStudioEffect(id,"Insert test"));
        fx->setRateAndBufferSizeDetails(rate,256);
        fx->prepareToPlay(rate,256);
        auto& style=param(*fx,id==107 ? "Dynamics Model" : "FX Circuit");
        check(style.getValue()==0 && style.getParameterIndex()==fx->getParameters().size()-1,"Legacy ordering");
        for (int program=6; program<fx->getNumPrograms(); ++program)
        {
            fx->setCurrentProgram(program);
            fx->reset();
            MemoryBlock state;
            fx->getStateInformation(state);
            float expected=style.getValue();
            style.setValueNotifyingHost(0);
            fx->setStateInformation(state.getData(),(int)state.getSize());
            check(style.getValue()==expected,"Insert model recall");
            AudioBuffer<float> block(2,317);
            float tail=0, loud=0, quiet=0;
            for (int start=0;start<rate/2;start+=317)
            {
                block.clear();
                if (start==0 && id!=107)
                    block.setSample(0,0,.5f);
                if (id==107)
                    for (int i=0;i<317;++i)
                    {
                        block.setSample(0,i,((start+i)%2 ? -.77f : .77f)*(start<rate/5 ? 1.f : .01f));
                        block.setSample(1,i,((i+start)%2?-.01f:.01f));
                    }
                fx->processBlock(block,midi);
                for (int i=0;i<317;++i)
                    for (int c=0;c<2;++c)
                    {
                        float value=block.getSample(c,i);
                        check(std::isfinite(value) && std::abs(value)<2.f,"Insert level");
                        if(start+i>0) tail+=value*value;
                    }
                if (start<rate/5) loud=std::abs(block.getSample(1,316));
                else quiet=std::abs(block.getSample(1,316));
            }
            check(tail>1.e-8f,"Missing output");
            if (id==107) check(loud>0 && quiet>loud*1.015f,"Stereo link and recovery");
        }
        fx->setCurrentProgram(0);
        check(style.getValue()==0,"Classic preset recall");
        fx->releaseResources();
    }
}


void test(int rate, String screen)
{
    renders(rate);
    std::unique_ptr<AudioProcessor> fx(createStudioEffect(100,"AI Delay"));
    fx->setRateAndBufferSizeDetails(rate,256);
    fx->prepareToPlay(rate,256);
    auto set = [&](String key, float value)
    {
        auto& p = param(*fx,key);
        p.setValueNotifyingHost(p.convertTo0to1(value));
    };
    auto& pattern = param(*fx,"Delay Pattern");
    check(pattern.getValue() == 0.f && pattern.getParameterIndex()==param(*fx,"Studio Bypass").getParameterIndex()+1,"Default and ordering");
    set("FX Mix",1);
    set("Delay Left Filter",0);
    set("Delay Right Filter",0);
    set("Delay Feedback",.5f);
    set("Delay Right Feedback",.25f);
    set("Delay Time",.11f);
    set("Delay Right Time",.25f);
    auto play = [&](int l, int r, bool shared, int inputChannel, bool bypass=false)
    {
        fx->reset();
        MidiBuffer midi;
        for (int start=0; start<rate; start+=333)
        {
            AudioBuffer<float> data(2,333);
            data.clear();
            if (start==0) data.setSample(inputChannel,0,.5f);
            if (bypass) fx->processBlockBypassed(data,midi);
            else fx->processBlock(data,midi);
            for (int c=0; c<2; ++c)
                for (int i=0; i<333; ++i)
                {
                    const int first=c?r:l, period=(c||shared)?r:l;
                    const int t=start+i-first;
                    const float expected = c!=inputChannel ? 0.f : bypass ? (start+i==0 ? .5f : 0.f)
                        : t>=0 && t%period==0 ? .5f*std::pow(c?.25f:.5f,float(t/period)) : 0.f;
                    check(std::abs(data.getSample(c,i)-expected)<.006f,"Impulse time, feedback, bypass or channel error");
                }
        }
    };
    play(rate*11/100,rate/4,false,0);
    auto& cross = param(*fx,"Delay Crossfeed");
    check(cross.getValue()==0.f && cross.getParameterIndex()==param(*fx,"Delay Taps").getParameterIndex()+1,
          "Crossfeed must be appended and off by default");
    set("Delay Crossfeed",1);
    MemoryBlock alternating;
    fx->getStateInformation(alternating);
    set("Delay Crossfeed",0);
    fx->setStateInformation(alternating.getData(),int(alternating.getSize()));
    check(cross.getValue()==1.f,"Crossfeed recall");
    // The return from R enters L after 110 ms and travels back in
    // 250 ms. No extra host block may be added to either traversal.
    for(int start=0;start<2;++start)
    {
        fx->reset();
        MidiBuffer midi;
        AudioBuffer<float> x(2,rate);
        x.clear();
        x.setSample(start,0,.5f);
        fx->processBlock(x,midi);
        int channel=1-start;
        int when=channel ? rate/4 : rate*11/100;
        float level=.5f;
        for(int i=0;i<rate;++i)
        {
            for(int c=0;c<2;++c)
                check(std::abs(x.getSample(c,i)-(c==channel && i==when?level:0.f))<.006f,
                      "Crossfeed impulse, feedback or timing");
            if(i==when)
            {
                level*=channel?.25f:.5f;
                channel=1-channel;
                when+=channel ? rate/4 : rate*11/100;
            }
        }
    }
    set("Delay Crossfeed",0);
    set("Delay Pattern",1);
    play(rate*11/100,rate/4,true,0);
    play(rate*11/100,rate/4,true,1);
    play(rate*11/100,rate/4,true,0,true);
    auto& taps = param(*fx,"Delay Taps");
    check(taps.getValue()==0.f && taps.getParameterIndex()==param(*fx,"Delay Right Fine").getParameterIndex()+1,
          "Classic tap mode preserves parameter ordering");
    set("Delay Taps",1);
    set("Delay Time",.3f);
    set("Delay Right Time",.6f);
    MemoryBlock astral;
    fx->getStateInformation(astral);
    set("Delay Taps",0);
    fx->setStateInformation(astral.getData(),(int)astral.getSize());
    check(taps.getValue()==1.f,"Astral recall");
    {
        fx->reset();
        MidiBuffer midi;
        AudioBuffer<float> data(2,rate*6);
        data.clear();
        for(int c=0;c<2;++c)data.setSample(c,0,.5f);
        fx->processBlock(data,midi);
        for(int c=0;c<2;++c)
        {
            auto sample=[&](int tenth){return data.getSample(c,rate*tenth/10);};
            check(std::abs(sample(c?2:1)-.105f)<.006f && std::abs(sample(c?5:4)-.060f)<.006f &&
                  std::abs(sample(c?6:3)-.385f)<.008f,"Astral ghost timing and level");
            const float repeat=.77f*std::tanh(1.2f)/2.4f*(c?.25f:.5f);
            check(std::abs(sample(c?12:9)-repeat)<.006f,"Astral saturated return");
            check(data.getMagnitude(c,rate*5,rate)<.002f,"Astral tail decay");
        }
    }
    set("Delay Taps",0);
    set("Delay Time",.11f);
    set("Delay Right Time",.25f);
    set("Delay Left Fine",2.1f);
    set("Delay Right Fine",-3.3f);
    auto measured = [&](int ch, double a, double b)
    {
        fx->reset();
        MidiBuffer midi;
        AudioBuffer<float> x(2,rate);
        x.clear();
        x.setSample(ch,0,.5f);
        fx->processBlock(x,midi);
        for (const auto at : {a,a+b})
        {
            double sum=0, time=0;
            for(int i=roundToInt(at*rate)-4; i<=roundToInt(at*rate)+4; ++i)
            {
                const auto sample=x.getSample(ch,i);
                sum+=sample;
                time+=i*sample;
            }
            check(sum>.1 && std::abs(time/sum-at*rate)<.02,"Sub-sample timing");
        }
    };
    measured(0,.1121,.2467);
    measured(1,.2467,.2467);
    set("Delay Sync Offset",8.2f);
    measured(0,.1121,.2467); // Free mode ignores the sync offset.
    MemoryBlock snapshot;
    fx->getStateInformation(snapshot);
    auto xml=AudioProcessor::getXmlFromBinary(snapshot.getData(),(int)snapshot.getSize());
    check(xml != nullptr,"State");
    xml->removeChildElement(xml->getChildByAttribute("id","DELAYPATTERN"),true);
    xml->removeChildElement(xml->getChildByAttribute("id","DELAYFINELEFT"),true);
    xml->removeChildElement(xml->getChildByAttribute("id","DELAYFINERIGHT"),true);
    xml->removeChildElement(xml->getChildByAttribute("id","DELAYTAPS"),true);
    xml->removeChildElement(xml->getChildByAttribute("id","DELAYCROSS"),true);
    xml->removeChildElement(xml->getChildByAttribute("id","DELAYSYNCOFFSET"),true);
    set("Delay Crossfeed",1);
    set("Delay Taps",1);
    MemoryBlock old;
    AudioProcessor::copyXmlToBinary(*xml,old);
    fx->setStateInformation(old.getData(),(int)old.getSize());
    check(cross.getValue()==0.f,"Legacy sessions restore independent channels");
    check(param(*fx,"Delay Sync Offset").getValue()==.5f,"Old states must clear sync trims");
    check(taps.getValue()==0.f,"Legacy sessions restore Classic");
    check(pattern.getValue()==0.f,"Old states must restore Dual");
    check(param(*fx,"Delay Left Fine").getValue()==.5f && param(*fx,"Delay Right Fine").getValue()==.5f,"Old states must clear fine offsets");
    play(rate*11/100,rate/4,false,0);
    fx->setStateInformation(snapshot.getData(),(int)snapshot.getSize());
    check(pattern.getValue()==1.f,"Recall");
    measured(0,.1121,.2467);
    measured(1,.2467,.2467);
    set("Timing Mode",1);
    set("Timing Division",14);
    set("Delay Right Division",11);
    measured(0,.1353,.2549);
    measured(1,.2549,.2549);
    set("Delay Sync Offset",0);
    set("Delay Left Fine",0);
    set("Delay Right Fine",0);
    set("Timing Division",11);
    set("Delay Right Division",8);
    play(rate/4,rate/2,true,0);
    play(rate/4,rate/2,true,1);
    set("Timing Mode",0);
    set("Delay Left Fine",2.1f);
    set("Delay Right Fine",-3.3f);
    if (screen.isNotEmpty())
    {
        set("Delay Taps",1);
        std::unique_ptr<AudioProcessorEditor> editor(fx->createEditorIfNeeded());
        check(editor && editor->getWidth()>=700,"Editor");
        auto image=editor->createComponentSnapshot(editor->getLocalBounds());
        FileOutputStream stream{File(screen)};
        check(stream.openedOk() && PNGImageFormat{}.writeImageToStream(image,stream),"Save editor");
    }
    // Clear the right-hand test impulse before testing left-only automation.
    fx->reset();
    MidiBuffer midi;
    for (int i=0; i<512; ++i)
    {
        AudioBuffer<float> data(2,337);
        data.clear();
        data.setSample(0,0,.1f);
        set("Delay Pattern",float((i/11)%2));
        set("Delay Taps",float((i/19)%2));
        set("Delay Left Filter",float((i/29)%3));
        set("Delay Time",.07f+.1f*std::sin(.05f*i)+.12f);
        set("Delay Right Time",.18f+.09f*std::cos(.125f*i));
        fx->processBlock(data,midi);
        for (int j=0; j<337; ++j)
            check(std::abs(data.getSample(0,j))<.8f && data.getSample(1,j)==0.f,"Automation stability");
    }
    fx->releaseResources();
    std::cout << rate << " Hz passed" << std::endl;
}

// Cubase's additive dry + 0.4*echo conversion is mix=2/7, output=1.4.
// Verify the actual rendered coefficients, not just the parameter display.
void checkConvertedDoubleDelay()
{
    struct Head final : AudioPlayHead
    {
        PositionInfo position;
        Optional<PositionInfo> getPosition() const override { return position; }
    };
    for (const int rate : {44100,48000})
        for (const double bpm : {140.,100.})
        {
            Head head;
            head.position.setBpm(bpm);
            head.position.setIsPlaying(true);
            std::unique_ptr<AudioProcessor> fx(createStudioEffect(100,"AI Delay"));
            fx->setPlayHead(&head);
            fx->setRateAndBufferSizeDetails(rate,337);
            fx->prepareToPlay(rate,337);
            const auto set = [&](String key,float value)
            {
                auto& p=param(*fx,key);
                p.setValueNotifyingHost(p.convertTo0to1(value));
            };
            set("Input Gain",0);
            set("Output Gain",20.f*std::log10(1.4f));
            set("FX Mix",2.f/7.f);
            set("Timing Mode",1);
            set("Timing Division",8); // Quarter note, left.
            set("Delay Right Division",11); // Eighth note, right.
            set("Delay Pattern",0);
            set("Delay Taps",0);
            set("Delay Crossfeed",0);
            set("Delay Feedback",.5f);
            set("Delay Right Feedback",.5f);
            set("Delay Left Filter",0);
            set("Delay Right Filter",0);
            set("Delay Left Fine",0);
            set("Delay Right Fine",0);
            set("Delay Sync Offset",0);
            MemoryBlock saved;
            fx->getStateInformation(saved);
            set("FX Mix",.1f);
            set("Output Gain",-1.f);
            fx->setStateInformation(saved.getData(),(int)saved.getSize());
            for (const int inputChannel : {0,1})
            {
                fx->reset();
                const double period=60./bpm*(inputChannel==0?1.:.5);
                const int frames=(int)std::ceil(rate*60./bpm*3.5);
                AudioBuffer<float> rendered(2,frames);
                rendered.clear();
                for(int at=0;at<frames;at+=337)
                {
                    const int count=jmin(337,frames-at);
                    AudioBuffer<float> block(2,count);
                    block.clear();
                    if(at==0)block.setSample(inputChannel,0,1.f);
                    head.position.setTimeInSamples(at);
                    head.position.setTimeInSeconds((double)at/rate);
                    head.position.setPpqPosition(at*bpm/(60.*rate));
                    MidiBuffer midi;
                    fx->processBlock(block,midi);
                    for(int ch=0;ch<2;++ch)rendered.copyFrom(ch,at,block,ch,0,count);
                }
                check(std::abs(rendered.getSample(inputChannel,0)-1.f)<2.e-6f,
                      "Converted DoubleDelay dry gain must remain exactly unity");
                check(rendered.getMagnitude(1-inputChannel,0,frames)<1.e-8f,
                      "Converted DoubleDelay must keep independent stereo channels");
                for(int repeat=1;repeat<=3;++repeat)
                {
                    const double target=period*rate*repeat;
                    double sum=0.,centroid=0.;
                    for(int frame=roundToInt(target)-8;frame<=roundToInt(target)+8;++frame)
                    {
                        const double value=rendered.getSample(inputChannel,frame);
                        sum+=value;centroid+=frame*value;
                    }
                    const double expected=.4*std::pow(.5,repeat-1);
                    check(std::abs(sum-expected)<2.e-6,
                          "Converted DoubleDelay wet/dry ratio or feedback gain changed");
                    check(std::abs(centroid/sum-target)<1.,
                          "Converted DoubleDelay quarter/eighth timing changed by a sample");
                }
            }
            fx->releaseResources();
        }
    std::cout<<"PASS - exact additive DoubleDelay dry/wet gains, stereo feedback and sync at 44.1/48 kHz and 100/140 BPM"<<std::endl;
}
}

int main(int argc, char** argv)
{
    juce::ScopedJuceInitialiser_GUI gui;
    try
    {
        checkProfiles();
        checkDynamicsTiming();
        bandIsolation();
        checkConvertedDoubleDelay();
        test(44100,argc>1 ? juce::String(argv[1]) : juce::String{});
        test(48000,{});
        test(96000,{});
        checkGroove();
        std::cout << "PASS - dual, staggered and Astral impulses, sync, bypass, recall, legacy and automation" << std::endl;
        return 0;
    }
    catch (const std::exception& e)
    {
        std::cerr << e.what() << std::endl;
        return 1;
    }
}
