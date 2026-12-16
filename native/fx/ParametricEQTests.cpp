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

void test(int rate, String imagePath)
{
    std::unique_ptr<AudioProcessor> eq(createStudioEffect(112,"AI Parametric EQ"));
    eq->setRateAndBufferSizeDetails(rate,256);
    eq->prepareToPlay(rate,256);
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
        if (child->getStringAttribute("id").endsWith("CUT")) xml->removeChildElement(child,true);
    }
    MemoryBlock legacy;
    AudioProcessor::copyXmlToBinary(*xml,legacy);
    eq->setStateInformation(legacy.getData(),(int)legacy.getSize());
    require(low.getValue() == 0.f && high.getValue() == 1.f,"Old state must clear the cuts");
    eq->setStateInformation(state.getData(),(int)state.getSize());
    require(std::abs(tone(*eq,rate,100)-lower) < .001,"Filter recall");
    if (imagePath.isNotEmpty())
    {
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
        std::cout << "PASS - transparent defaults, cuts, bypass, recall, legacy, sweeps" << std::endl;
        return 0;
    }
    catch (const std::exception& e)
    {
        std::cerr << e.what() << std::endl;
        return 1;
    }
}
