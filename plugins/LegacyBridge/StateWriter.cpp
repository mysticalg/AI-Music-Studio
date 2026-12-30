#include <juce_audio_processors/juce_audio_processors.h>
#include <juce_audio_formats/juce_audio_formats.h>
#include <iostream>
#include <map>

int main(int argc, char** argv)
{
    juce::ScopedJuceInitialiser_GUI initialiser;
    std::map<juce::String, juce::String> options;
    for (int i = 1; i + 1 < argc; i += 2) options[argv[i]] = argv[i + 1];
    const bool chunk=options["--chunk"].isNotEmpty();
    const auto source=chunk ? options["--chunk"] : options["--bank"].isNotEmpty() ? options["--bank"] : options["--fxb"];
    const auto bundle = juce::File(options["--bundle"]), plugin = juce::File(options["--plugin"]), bank = juce::File(source);
    const auto helper = juce::File(options["--helper"]), output = juce::File(options["--out"]);
    if (!bundle.exists() || !plugin.existsAsFile() || !bank.existsAsFile() || !helper.existsAsFile() || options["--out"].isEmpty() || output.exists())
    { std::cerr << "Use --bundle VST3 --plugin DLL (--bank FXB | --chunk CHUNK --chunk-index0) --helper EXE --out NEW.state\n"; return 2; }
    juce::AudioPluginFormatManager formats; formats.addFormat(std::make_unique<juce::VST3PluginFormat>());
    juce::OwnedArray<juce::PluginDescription> descriptions;
    formats.getFormat(0)->findAllTypesForFile(descriptions, bundle.getFullPathName());
    if (descriptions.isEmpty()) { std::cerr << "Cannot describe proxy VST3\n"; return 3; }
    juce::String error;
    auto instance = formats.createPluginInstance(*descriptions[0], 48000., 512, error);
    if (!instance) { std::cerr << error << "\n"; return 3; }
    instance->disableNonMainBuses(); instance->setNonRealtime(true); instance->prepareToPlay(48000., 512);
    juce::MemoryBlock snapshot; instance->getStateInformation(snapshot);
    auto outer = juce::AudioProcessor::getXmlFromBinary(snapshot.getData(), (int)snapshot.getSize());
    if (!outer || !outer->getChildByName("IComponent")) { std::cerr << "Unexpected host state\n"; return 3; }
    const bool instrument=descriptions[0]->isInstrument;
    juce::XmlElement state(instrument ? "LegacyInstrumentState" : "LegacyFXState");
    state.setAttribute("plugin_path", plugin.getFullPathName()); state.setAttribute("bank_path", bank.getFullPathName()); state.setAttribute("helper_path", helper.getFullPathName());
    state.setAttribute("state_kind",chunk ? "chunk" : "bank");state.setAttribute("chunk_index",options["--chunk-index"].getIntValue());
    juce::MemoryBlock bankBytes;
    if (bank.getSize() > 32 * 1024 * 1024 || !bank.loadFileAsData(bankBytes)) { std::cerr << "Cannot read bounded FXB bank\n"; return 3; }
    state.setAttribute("bank_b64", juce::Base64::toBase64(bankBytes.getData(), bankBytes.getSize()));
    juce::MemoryBlock component; juce::AudioProcessor::copyXmlToBinary(state, component);
    auto* child = outer->getChildByName("IComponent"); child->deleteAllTextElements(); child->addTextElement(component.toBase64Encoding());
    juce::AudioProcessor::copyXmlToBinary(*outer, snapshot);
    instance->setStateInformation(snapshot.getData(), (int)snapshot.getSize());
    instance->getStateInformation(snapshot);
    outer = juce::AudioProcessor::getXmlFromBinary(snapshot.getData(), (int)snapshot.getSize());
    if (!outer || !component.fromBase64Encoding(outer->getChildByName("IComponent")->getAllSubText())) return 3;
    auto restored = juce::AudioProcessor::getXmlFromBinary(component.getData(), (int)component.getSize());
    if (!restored || !restored->getBoolAttribute("ready"))
    { std::cerr << "Proxy failed: " << (restored ? restored->getStringAttribute("status") : "Missing component") << "\n"; instance->releaseResources(); return 5; }
    if (!output.replaceWithData(snapshot.getData(), snapshot.getSize())) { std::cerr << "Cannot write state\n"; return 3; }
    std::cout << "Ready. Latency=" << instance->getLatencySamples() << "; " << restored->getStringAttribute("status") << "; state=" << output.getFullPathName() << "\n";
    if(instrument)
    {
        std::cout<<"PARAMETERS source_count="<<restored->getIntAttribute("source_parameter_count")<<" exposed="<<instance->getParameters().size()<<"\n";
        for(auto* parameter:restored->getChildIterator())if(parameter->hasTagName("Parameter"))
        {
            const int index=parameter->getIntAttribute("index");
            if(index==0||index==1||index==13||index==15||index==19||index==254)std::cout<<"INITIAL index="<<index<<" value="<<parameter->getDoubleAttribute("value")<<" override="<<parameter->getBoolAttribute("override")<<"\n";
        }
        if(options["--render"].isNotEmpty())
        {
            const juce::File target(options["--render"]);
            if(target.exists())return 2;
            const int rate=48000,frames=juce::roundToInt((options["--seconds"].isEmpty()?3.:options["--seconds"].getDoubleValue())*rate);
            const int block=options["--block"].isEmpty()?256:juce::jlimit(1,4096,options["--block"].getIntValue());
            const int note=options["--note"].isEmpty()?60:options["--note"].getIntValue();
            const int velocity=options["--velocity"].isEmpty()?75:options["--velocity"].getIntValue();
            const int gate=juce::roundToInt((options["--gate"].isEmpty()?1.5:options["--gate"].getDoubleValue())*rate);
            const int changed=options["--change-at"].isEmpty()?-1:juce::roundToInt(options["--change-at"].getDoubleValue()*rate);
            const int parameter=options["--parameter"].getIntValue();bool changeDone=false;
            juce::var changes;
            if(options["--changes"].isNotEmpty())changes=juce::JSON::parse(juce::File(options["--changes"]).loadFileAsString());
            int changeIndex=0;
            juce::AudioBuffer<float> rendered(2,frames);rendered.clear();
            for(int at=0;at<frames;at+=block)
            {
                const int count=juce::jmin(block,frames-at);juce::AudioBuffer<float> audio(2,count);audio.clear();juce::MidiBuffer midi;
                if(at==0)midi.addEvent(juce::MidiMessage::noteOn(1,note,(juce::uint8)velocity),0);
                if(gate>=at&&gate<at+count)midi.addEvent(juce::MidiMessage::noteOff(1,note),gate-at);
                if(!changeDone&&changed>=0&&at>=changed)
                {
                    if(juce::isPositiveAndBelow(parameter,instance->getParameters().size()))instance->getParameters()[parameter]->setValueNotifyingHost((float)options["--value"].getDoubleValue());
                    changeDone=true;std::cout<<"PARAM_CHANGE index="<<parameter<<" frame="<<at<<" value="<<options["--value"]<<"\n";
                }
                if(const auto* list=changes.getArray())
                    while(changeIndex<list->size() && (int)(*list)[changeIndex]["frame"]<=at)
                    {
                        const auto item=(*list)[changeIndex++];const int index=(int)item["index"];
                        if(juce::isPositiveAndBelow(index,instance->getParameters().size()))instance->getParameters()[index]->setValueNotifyingHost((float)item["value"]);
                        std::cout<<"PARAM_CHANGE index="<<index<<" frame="<<at<<" value="<<item["value"].toString()<<"\n";
                    }
                instance->processBlock(audio,midi);for(int ch=0;ch<2;++ch)rendered.copyFrom(ch,at,audio,ch,0,count);
            }
            auto stream=target.createOutputStream();if(!stream)return 3;
            stream->write("RIFF",4);stream->writeInt(36+frames*8);stream->write("WAVEfmt ",8);stream->writeInt(16);stream->writeShort(3);stream->writeShort(2);stream->writeInt(rate);stream->writeInt(rate*8);stream->writeShort(8);stream->writeShort(32);stream->write("data",4);stream->writeInt(frames*8);
            double power=0.;float peak=0.f;for(int frame=0;frame<frames;++frame)for(int ch=0;ch<2;++ch){const auto v=rendered.getSample(ch,frame);stream->writeFloat(v);power+=(double)v*v;peak=juce::jmax(peak,std::abs(v));}
            stream->flush();std::cout<<"INSTRUMENT_RENDER frames="<<frames<<" peak="<<peak<<" rms="<<std::sqrt(power/(2*frames))<<"\n";
            instance->getStateInformation(snapshot);outer=juce::AudioProcessor::getXmlFromBinary(snapshot.getData(),(int)snapshot.getSize());component.fromBase64Encoding(outer->getChildByName("IComponent")->getAllSubText());restored=juce::AudioProcessor::getXmlFromBinary(component.getData(),(int)component.getSize());
            std::cout<<"APPLIED_OVERRIDES";for(auto* p:restored->getChildIterator())if(p->hasTagName("Parameter")&&p->getBoolAttribute("override"))std::cout<<" "<<p->getIntAttribute("index");std::cout<<"\n";
            if(!restored->getBoolAttribute("ready")||peak==0.f){std::cerr<<"Instrument render failed: "<<restored->getStringAttribute("status")<<"\n";return 6;}
        }
    }
    if (options["--input"].isNotEmpty() && options["--compare"].isNotEmpty())
    {
        juce::AudioFormatManager audio; audio.registerBasicFormats();
        auto input = std::unique_ptr<juce::AudioFormatReader>(audio.createReaderFor(juce::File(options["--input"])));
        auto reference = std::unique_ptr<juce::AudioFormatReader>(audio.createReaderFor(juce::File(options["--compare"])));
        if (!input || !reference || input->sampleRate != 48000. || reference->sampleRate != 48000.
            || input->lengthInSamples != reference->lengthInSamples || input->lengthInSamples > 48000 * 120)
        { std::cerr << "Test audio must be equal-length48kHz local files up to120s\n"; return 4; }
        const auto frames = (int)input->lengthInSamples;
        juce::AudioBuffer<float> source(2, frames), expected(2, frames), actual(2, frames), repeated(2, frames);
        input->read(&source, 0, frames, 0, true, true); reference->read(&expected, 0, frames, 0, true, true);
        const int blockSize = options["--block"].isEmpty() ? 512 : juce::jlimit(1, 8192, options["--block"].getIntValue());
        instance->setNonRealtime(options["--mode"] != "realtime");
        auto process = [&](juce::AudioBuffer<float>& destination)
        {
            for (int at = 0; at < frames; at += blockSize)
            {
                const auto count = juce::jmin(blockSize, frames - at);
                juce::AudioBuffer<float> block(2, count);
                for (int ch = 0; ch < 2; ++ch) block.copyFrom(ch, 0, source, ch, at, count);
                juce::MidiBuffer midi; instance->processBlock(block, midi);
                for (int ch = 0; ch < 2; ++ch) destination.copyFrom(ch, at, block, ch, 0, count);
            }
        };
        process(actual); instance->reset(); process(repeated);
        double squared = 0.; float maximum = 0.f, repeatMaximum = 0.f;
        for (int ch = 0; ch < 2; ++ch) for (int i = 0; i < frames; ++i)
        {
            const auto difference = actual.getSample(ch, i) - expected.getSample(ch, i);
            squared += (double)difference * difference; maximum = juce::jmax(maximum, std::abs(difference));
            repeatMaximum = juce::jmax(repeatMaximum, std::abs(actual.getSample(ch, i) - repeated.getSample(ch, i)));
        }
        const auto rmse = std::sqrt(squared / (2 * frames));
        std::cout << "DSP_COMPARE block=" << blockSize << " frames=" << frames << " rmse=" << rmse << " peak_error=" << maximum << " reset_peak_error=" << repeatMaximum << "\n";
        instance->getStateInformation(snapshot); outer = juce::AudioProcessor::getXmlFromBinary(snapshot.getData(), (int)snapshot.getSize());
        component.fromBase64Encoding(outer->getChildByName("IComponent")->getAllSubText());
        restored = juce::AudioProcessor::getXmlFromBinary(component.getData(), (int)component.getSize());
        if (!restored->getBoolAttribute("ready") || rmse > 1.e-6 || repeatMaximum > 1.e-6)
        { std::cerr << "DSP compare or reset failed: " << restored->getStringAttribute("status") << "\n"; return 6; }
    }
    instance->releaseResources();
    return 0;
}
