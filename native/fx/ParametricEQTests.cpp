#include <juce_audio_processors/juce_audio_processors.h>
#include <cmath>
#include <iostream>
#include <stdexcept>

juce::AudioProcessor* createStudioEffect(int flavor, const char* name);

namespace
{
using namespace juce;

void require(bool ok, const char* what)
{
    if (!ok) throw std::runtime_error(what);
}

RangedAudioParameter& get(AudioProcessor& insert, const String& name)
{
    for (auto* p : insert.getParameters())
        if (p->getName(64) == name) return *static_cast<RangedAudioParameter*>(p);
    throw std::runtime_error("Parameter not found: " + name.toStdString());
}

double tone(AudioProcessor& insert, int rate, int hz, bool bypass = false)
{
    MidiBuffer midi;
    insert.reset();
    const int length = rate;
    double in = 0., out = 0.;
    for (int start = 0; start < length; start += 256)
    {
        const int n = jmin(256, length-start);
        AudioBuffer<float> buffer(2,n);
        buffer.clear();
        for (int i=0; i<n; ++i)
        {
            const auto s = .1f * (float)std::sin(MathConstants<double>::twoPi * hz * (start+i) / rate);
            buffer.setSample(0,i,s);
            if (start+i >= rate/2) in += s*s;
        }
        if (bypass) insert.processBlockBypassed(buffer,midi);
        else insert.processBlock(buffer,midi);
        for (int i=0; i<n; ++i)
        {
            const auto s = buffer.getSample(0,i);
            require(std::isfinite(s) && std::abs(s) < .5f, "Unexpected sample");
            require(buffer.getSample(1,i) == 0.f,"Crosstalk between channels");
            if (start+i >= rate/2) out += s*s;
        }
    }
    return 10. * std::log10(out / in);
}

// Play two equal strokes with a sustained body and a silent gap.
// Reading the wet signal at the start and end of each stroke catches
// a static boost accidentally wired to the transient control.
void checkAttack(AudioProcessor& insert, int rate)
{
    auto& attack=get(insert,"Param EQ Attack 4");
    auto& centre=get(insert,"Param EQ Freq 4");
    require(attack.getValue()==.5f,"Initial attack must be neutral");
    require(get(insert,"Param EQ Attack 1").getParameterIndex() >
            get(insert,"EQ High Cut").getParameterIndex(),"Moved legacy parameter");
    const int hz=1400;
    centre.setValueNotifyingHost(centre.convertTo0to1((float)hz));
    const auto play = [&](float amount, int block)
    {
        attack.setValueNotifyingHost(attack.convertTo0to1(amount));
        insert.reset();
        MidiBuffer midi;
        double in[4]{}, out[4]{};
        const int cycle=rate*3/4;
        for (int start=0; start<2*cycle; start+=block)
        {
            const int n=jmin(block,2*cycle-start);
            AudioBuffer<float> buf(2,n);
            for (int i=0; i<n; ++i)
            {
                const auto t=(start+i)%cycle;
                const float x=t<rate/2 ? .12f*float(std::sin(MathConstants<double>::twoPi*hz*t/rate)) : 0.f;
                buf.setSample(0,i,x);
                buf.setSample(1,i,-x*.5f);
            }
            insert.processBlock(buf,midi);
            for (int i=0; i<n; ++i)
            {
                const int t=(start+i)%cycle;
                const float y=buf.getSample(0,i);
                require(std::isfinite(y) && std::abs(y)<.5f,"Transient stability");
                require(std::abs(buf.getSample(1,i)+.5f*y)<1.e-6f,"Stereo linking");
                const bool early=t>=rate/250 && t<rate/90;
                if (!early && (t<rate/3 || t>=rate/2)) continue;
                const int band=2*((start+i)/cycle)+(early?0:1);
                const double x=.12*std::sin(MathConstants<double>::twoPi*hz*t/rate);
                in[band]+=x*x;
                out[band]+=y*y;
            }
        }
        for (int j=0; j<4; ++j)
        {
            const auto db=10.*std::log10(out[j]/in[j]);
            require(std::abs(db-(j%2?0.:amount))<.15,"Stroke versus sustain response");
        }
    };
    play(6.f,127);
    play(-6.f,509);
    play(0.f,83);
    attack.setValueNotifyingHost(.75f);
    require(std::abs(tone(insert,rate,hz,true))<.0001,"Attack bypass");
    MemoryBlock saved;
    insert.getStateInformation(saved);
    attack.setValueNotifyingHost(.5f);
    insert.setStateInformation(saved.getData(),(int)saved.getSize());
    require(attack.getValue()==.75f,"Attack recall");
    attack.setValueNotifyingHost(.5f);
}

void test(int rate, String imagePath)
{
    std::unique_ptr<AudioProcessor> eq(createStudioEffect(112,"AI Parametric EQ"));
    eq->setRateAndBufferSizeDetails(rate,256);
    eq->prepareToPlay(rate,256);
    checkAttack(*eq,rate);
    auto& low = get(*eq,"EQ Low Cut");
    auto& high = get(*eq,"EQ High Cut");
    require(low.getValue() == 0.f && high.getValue() == 1.f,"Defaults");
    require(std::abs(tone(*eq,rate,25)) < .0001,"Default transparency");
    low.setValueNotifyingHost(low.convertTo0to1(100.f));
    high.setValueNotifyingHost(high.convertTo0to1(6000.f));
    const auto sub = tone(*eq,rate,25);
    const auto lower = tone(*eq,rate,100);
    const auto pass = tone(*eq,rate,1000);
    const auto upper = tone(*eq,rate,6000);
    const auto top = tone(*eq,rate,12000);
    std::cout << rate << " Hz response " << sub << ' ' << lower << ' ' << pass
              << ' ' << upper << ' ' << top << std::endl;
    require(sub < -46. && std::abs(lower+3.01) < .05,"Low cut response");
    require(std::abs(pass) < .01,"Passband gain");
    require(top < -46. && std::abs(upper+3.01) < .05,"High cut response");
    require(std::abs(tone(*eq,rate,25,true)) < .0001,"Bypass");
    MemoryBlock state;
    eq->getStateInformation(state);
    auto xml = AudioProcessor::getXmlFromBinary(state.getData(),(int)state.getSize());
    require(xml != nullptr,"Missing saved state");
    for (int i=xml->getNumChildElements(); --i >= 0;)
    {
        auto* child = xml->getChildElement(i);
        const auto id=child->getStringAttribute("id");
        if (id.endsWith("CUT") || id.startsWith("PARAMEQATTACK")) xml->removeChildElement(child,true);
    }
    MemoryBlock legacy;
    AudioProcessor::copyXmlToBinary(*xml,legacy);
    for (int j=1;j<=7;++j) get(*eq,"Param EQ Attack "+String(j)).setValueNotifyingHost(.92f);
    eq->setStateInformation(legacy.getData(),(int)legacy.getSize());
    for (int j=1;j<=7;++j) require(get(*eq,"Param EQ Attack "+String(j)).getValue()==.5f,"Legacy attack reset");
    require(low.getValue() == 0.f && high.getValue() == 1.f,"Old state must clear the cuts");
    eq->setStateInformation(state.getData(),(int)state.getSize());
    require(std::abs(tone(*eq,rate,100)-lower) < .001,"Filter recall");
    if (imagePath.isNotEmpty())
    {
        get(*eq,"Param EQ Attack 3").setValueNotifyingHost(.75f);
        get(*eq,"Param EQ Attack 5").setValueNotifyingHost(.34f);
        std::unique_ptr<AudioProcessorEditor> editor(eq->createEditorIfNeeded());
        require(editor && editor->getWidth() >= 700,"Editor creation");
        auto snap = editor->createComponentSnapshot(editor->getLocalBounds());
        FileOutputStream stream{File(imagePath)};
        require(stream.openedOk() && PNGImageFormat{}.writeImageToStream(snap,stream),"Screenshot");
    }
    MidiBuffer midi;
    for (int n=1; n<299; ++n)
    {
        AudioBuffer<float> buf(2,n);
        for (int i=0; i<n; ++i)
        {
            buf.setSample(0,i,.05f*std::sin(float(i)*.07f));
            buf.setSample(1,i,.1f*std::cos(float(i)*.54f));
        }
        get(*eq,"Param EQ Attack 2").setValueNotifyingHost(float(n%7)/6.f);
        low.setValueNotifyingHost(n%4 ? (float)(n%7)/6.f : 0.f);
        high.setValueNotifyingHost(n%5 ? (float)(n%9)/8.f : 1.f);
        eq->processBlock(buf,midi);
        for (int c=0; c<2; ++c)
            for (int i=0; i<n; ++i)
                require(std::isfinite(buf.getSample(c,i)) && std::abs(buf.getSample(c,i)) < 1.0f,"Sweep stability");
    }
    eq->releaseResources();
}
}

int main(int argc, char** argv)
{
    juce::ScopedJuceInitialiser_GUI gui;
    try
    {
        test(44100, argc > 1 ? juce::String(argv[1]) : juce::String{});
        test(48000, {});
        test(96000, {});
        std::cout << "PASS - transparent defaults, transient boosts and cuts, stereo, bypass, recall, legacy, sweeps" << std::endl;
        return 0;
    }
    catch (const std::exception& e)
    {
        std::cerr << e.what() << std::endl;
        return 1;
    }
}
