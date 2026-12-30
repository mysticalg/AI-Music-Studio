#include <JuceHeader.h>
#include "LegacyBridgeProtocol.h"
#include "LegacyInstrumentProtocol.h"
#include <windows.h>
#include <mutex>
#include <array>
#include <map>

#ifndef MUTAGEN_LEGACY_INSTRUMENT
#define MUTAGEN_LEGACY_INSTRUMENT 0
#endif
static constexpr bool legacyInstrument = MUTAGEN_LEGACY_INSTRUMENT != 0;

namespace
{
using namespace juce;
static const int moduleTag = 0;

File bundledHelper()
{
    HMODULE module = nullptr;
    if (GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                          reinterpret_cast<LPCWSTR>(&moduleTag), &module))
    {
        wchar_t filename[32768] {};
        if (GetModuleFileNameW(module, filename, (DWORD) std::size(filename)) > 0)
            return File(String(filename)).getParentDirectory().getParentDirectory()
                .getChildFile("Resources/legacy_bridge_x86.exe");
    }
    return {};
}

std::wstring quoted(const String& value)
{
    // Windows paths cannot contain a quote. Escape backslashes before the
    // closing quote, so a directory argument ending in a slash stays literal.
    const std::wstring text(value.toWideCharPointer());
    std::wstring out = L"\"";
    size_t slashes = 0;
    for (const auto c : text)
    {
        if (c == L'\\') { ++slashes; continue; }
        if (c == L'\"') { out.append(2 * slashes + 1, L'\\'); out += c; }
        else { out.append(slashes, L'\\'); out += c; }
        slashes = 0;
    }
    out.append(2 * slashes, L'\\'); out += L'\"';
    return out;
}

class Bridge
{
public:
    HANDLE mapping = nullptr, request = nullptr, response = nullptr, process = nullptr;
    LegacyBridgeBlock* shared = nullptr;
    bool failed = false;
    String message;
    uint32_t sequence = 0;
    LegacyInstrumentBlock* instrument = nullptr;

    ~Bridge() { stop(); }
    void stop()
    {
        if (shared && request && process)
        {
            shared->command = 2;
            MemoryBarrier(); SetEvent(request);
            if (WaitForSingleObject(process, 1500) == WAIT_TIMEOUT)
                TerminateProcess(process, 0);
        }
        if (shared) UnmapViewOfFile(shared);
        if (process) CloseHandle(process);
        if (request) CloseHandle(request);
        if (response) CloseHandle(response);
        if (mapping) CloseHandle(mapping);
        mapping = request = response = process = nullptr; shared = nullptr; instrument = nullptr;
    }

    bool start(const File& helper, const File& plugin, const File& bank, double rate,
               bool chunk = false, int chunkIndex = 0, const std::array<float,16>& gains = {})
    {
        if (!helper.existsAsFile() || !plugin.existsAsFile() || !bank.existsAsFile())
        { message = "Missing helper, original VST2 DLL, or saved FXB state"; return false; }
        const auto token = Uuid().toString().removeCharacters("-");
        const auto prefix = "Local\\MutagenLegacy_" + token;
        constexpr auto mappingBytes = legacyInstrument ? sizeof(LegacyInstrumentBlock) : sizeof(LegacyBridgeBlock);
        mapping = CreateFileMappingW(INVALID_HANDLE_VALUE, nullptr, PAGE_READWRITE, 0,
                                     mappingBytes, (prefix + "_memory").toWideCharPointer());
        request = CreateEventW(nullptr, FALSE, FALSE, (prefix + "_request").toWideCharPointer());
        response = CreateEventW(nullptr, FALSE, FALSE, (prefix + "_response").toWideCharPointer());
        if (!mapping || !request || !response)
        { message = "Cannot create local audio bridge IPC"; return false; }
        shared = static_cast<LegacyBridgeBlock*>(MapViewOfFile(mapping, FILE_MAP_ALL_ACCESS, 0, 0, mappingBytes));
        if (!shared) { message = "Cannot map local audio bridge"; return false; }
        std::memset(shared, 0, mappingBytes);
        shared->magic = 0x4d4c4231; shared->version = legacyInstrument ? 2 : 1; shared->sampleRate = (uint32_t) roundToInt(rate);
        shared->maxFrames = 4096; shared->bpm = 140.;
        if constexpr (legacyInstrument)
        {
            instrument = reinterpret_cast<LegacyInstrumentBlock*>(shared);
            for (size_t i=0;i<gains.size();++i) instrument->outputPairGains[i] = gains[i];
        }
        auto command = quoted(helper.getFullPathName()) + L" --server " + quoted(token)
            + L" --parent-pid " + std::to_wstring(GetCurrentProcessId())
            + L" --plugin " + quoted(plugin.getFullPathName()) + (chunk ? L" --state " : L" --fxb ") + quoted(bank.getFullPathName())
            + L" --rate " + std::to_wstring(roundToInt(rate));
        if (chunk) command += L" --chunk-index " + std::to_wstring(chunkIndex);
        if constexpr (legacyInstrument) command += L" --instrument";
        STARTUPINFOW startup {}; startup.cb = sizeof(startup); startup.dwFlags = STARTF_USESHOWWINDOW; startup.wShowWindow = SW_HIDE;
        PROCESS_INFORMATION child {};
        if (!CreateProcessW(helper.getFullPathName().toWideCharPointer(), command.data(), nullptr, nullptr, FALSE,
                            CREATE_NO_WINDOW, nullptr, helper.getParentDirectory().getFullPathName().toWideCharPointer(), &startup, &child))
        { message = "Cannot start the isolated x86 FX helper (Windows " + String((int)GetLastError()) + ")"; return false; }
        process = child.hProcess; CloseHandle(child.hThread);
        if (WaitForSingleObject(response, 15000) != WAIT_OBJECT_0)
        { message = "Original FX helper did not become ready within 15 seconds"; return false; }
        MemoryBarrier();
        if (shared->status != 1)
        { message = String::fromUTF8(shared->message, (int)sizeof(shared->message)); return false; }
        message = String::fromUTF8(shared->message, (int)sizeof(shared->message));
        return true;
    }

    bool render(AudioBuffer<float>& buffer, int start, int frames, bool offline, int64 position, double bpm)
    {
        if (failed || !shared) return false;
        shared->frames = (uint32_t)frames; shared->command = 1; shared->status = 0;
        shared->sequence = ++sequence; shared->framePosition = position; shared->bpm = bpm;
        for (int ch = 0; ch < 2; ++ch)
            std::memcpy(shared->input[ch], buffer.getReadPointer(ch, start), sizeof(float) * (size_t)frames);
        MemoryBarrier(); SetEvent(request);
        const auto waited = WaitForSingleObject(response, offline ? 15000 : 25);
        MemoryBarrier();
        if (waited != WAIT_OBJECT_0 || shared->status != 1 || shared->processedSequence != sequence)
        {
            failed = true;
            message = waited != WAIT_OBJECT_0 ? "Original FX helper missed its audio deadline; bypassed until restart"
                : String::fromUTF8(shared->message, (int)sizeof(shared->message));
            return false;
        }
        for (int ch = 0; ch < 2; ++ch)
        {
            const auto* source = shared->output[ch];
            for (int i = 0; i < frames; ++i)
                if (!std::isfinite(source[i]))
                { failed = true; message = "Original FX returned invalid audio; bypassed until restart"; return false; }
        }
        for (int ch = 0; ch < 2; ++ch)
            std::memcpy(buffer.getWritePointer(ch, start), shared->output[ch], sizeof(float) * (size_t)frames);
        return true;
    }
};
}

class LegacyFXProcessor final : public juce::AudioProcessor, private juce::AudioProcessorParameter::Listener
{
    static BusesProperties buses()
    {
        auto result = BusesProperties();
        if constexpr (!legacyInstrument) result = result.withInput("Input", juce::AudioChannelSet::stereo(), true);
        return result.withOutput("Output", juce::AudioChannelSet::stereo(), true);
    }
public:
    LegacyFXProcessor() : AudioProcessor(buses())
    {
        outputGains.fill(1.f);
        for (auto& flag : parameterDirty) flag.store(false);
        for (auto& flag : parameterOverride) flag.store(false);
        for (auto& value : lastParameterValue) value.store(0.f);
        if constexpr (legacyInstrument)
        {
            for (int i=0;i<256;++i)
            {
                auto* parameter = new juce::AudioParameterFloat(juce::ParameterID("legacy_parameter_"+juce::String(i),1), "Legacy Parameter "+juce::String(i),juce::NormalisableRange<float>(0.f,1.f,0.f),0.f);
                parameters[(size_t)i] = parameter;
                addParameter(parameter); parameter->addListener(this);
            }
            for(int i=0;i<16;++i)
            {
                auto* parameter=new juce::AudioParameterFloat(juce::ParameterID("return_gain_"+juce::String(i+1),1),"Return Gain "+juce::String(i+1),juce::NormalisableRange<float>(-60.f,12.f),0.f,juce::AudioParameterFloatAttributes().withLabel("dB"));
                returns[(size_t)i]=parameter;addParameter(parameter);parameter->addListener(this);
            }
        }
    }
    ~LegacyFXProcessor() override
    {
        for (auto* parameter : parameters) if (parameter) parameter->removeListener(this);
        for (auto* parameter : returns) if (parameter) parameter->removeListener(this);
        const std::lock_guard lock(mutex); bridge.reset();
    }
    const juce::String getName() const override { return legacyInstrument ? "AI Legacy Instrument" : "AI Legacy FX"; }
    bool acceptsMidi() const override { return legacyInstrument; }
    bool producesMidi() const override { return false; }
    bool isMidiEffect() const override { return false; }
    bool isBusesLayoutSupported(const BusesLayout& layout) const override
    { return (legacyInstrument ? layout.getMainInputChannelSet().isDisabled() : layout.getMainInputChannelSet() == juce::AudioChannelSet::stereo()) && layout.getMainOutputChannelSet() == juce::AudioChannelSet::stereo(); }
    double getTailLengthSeconds() const override { return 4.; }
    int getNumPrograms() override { return 1; }
    int getCurrentProgram() override { return 0; }
    void setCurrentProgram(int) override {}
    const juce::String getProgramName(int) override { return "Original project state"; }
    void changeProgramName(int, const juce::String&) override {}
    bool hasEditor() const override { return true; }
    juce::AudioProcessorEditor* createEditor() override;

    void prepareToPlay(double rate, int) override
    {
        const std::lock_guard lock(mutex); sampleRate = rate; prepared = true; position = 0; start();
    }
    void releaseResources() override
    { const std::lock_guard lock(mutex); prepared = false; bridge.reset(); }
    void reset() override
    {
        const std::lock_guard lock(mutex);
        position = 0;
        // Some original processors retain delay buffers across suspend/resume.
        // Recreate this instance to make seeks and offline repeats deterministic.
        if (prepared) start();
    }
    void processBlock(juce::AudioBuffer<float>& audio, juce::MidiBuffer& midi) override
    {
        juce::ScopedNoDenormals noDenormals;
        if constexpr (legacyInstrument) audio.clear();
        const std::unique_lock lock(mutex, std::try_to_lock);
        if (!lock.owns_lock() || !bridge || bridge->failed || audio.getNumChannels() < 2) return;
        double bpm = 140.;
        if (auto* playhead = getPlayHead())
            if (const auto info = playhead->getPosition())
            {
                if (const auto tempo = info->getBpm()) bpm = *tempo;
                if (const auto frame = info->getTimeInSamples()) position = *frame;
            }
        for (int offset = 0; offset < audio.getNumSamples(); offset += 4096)
        {
            const int frames = juce::jmin(4096, audio.getNumSamples() - offset);
            if constexpr (legacyInstrument)
            {
                auto* data = bridge->instrument;
                if (!data) break;
                for(int i=0;i<16;++i)data->outputPairGains[i]=juce::Decibels::decibelsToGain(returns[(size_t)i]->get());
                for (int i=0;i<256;++i)
                {
                    const bool dirty = parameterDirty[(size_t)i].exchange(false);
                    data->parametersDirty[i] = dirty ? 1 : 0;
                    if (dirty) data->parametersValues[i] = parameters[(size_t)i]->get();
                }
                data->midiCount = 0;
                for (const auto event : midi)
                {
                    if (event.samplePosition < offset || event.samplePosition >= offset + frames) continue;
                    if (event.numBytes > 4 || data->midiCount >= 2048)
                    { bridge->failed = true; bridge->message = "MIDI payload exceeds bridge capacity; restart instrument"; break; }
                    auto& dest = data->midi[data->midiCount++];
                    dest.deltaFrames = event.samplePosition - offset; std::memset(dest.data,0,sizeof(dest.data));
                    std::memcpy(dest.data,event.data,(size_t)event.numBytes);
                }
                if (bridge->failed) break;
            }
            if (!bridge->render(audio, offset, frames, isNonRealtime(), position + offset, bpm)) break;
        }
        position += audio.getNumSamples();
    }
    void getStateInformation(juce::MemoryBlock& data) override
    {
        const std::lock_guard lock(mutex);
        juce::XmlElement xml(legacyInstrument ? "LegacyInstrumentState" : "LegacyFXState");
        xml.setAttribute("plugin_path", pluginPath); xml.setAttribute("bank_path", bankPath); xml.setAttribute("helper_path", helperPath);
        if constexpr (legacyInstrument)
        {
            xml.setAttribute("state_kind", stateIsChunk ? "chunk" : "bank"); xml.setAttribute("chunk_index", chunkIndex);
            xml.setAttribute("source_parameter_count", sourceParameterCount);
            for (int i=0;i<256;++i)
            {
                auto* value=xml.createNewChildElement("Parameter"); value->setAttribute("index",i);
                value->setAttribute("value",parameters[(size_t)i]->get()); value->setAttribute("override",parameterOverride[(size_t)i].load());
            }
            for (int i=0;i<16;++i)
            { auto* gain=xml.createNewChildElement("OutputGain");gain->setAttribute("index",i);gain->setAttribute("value",juce::Decibels::decibelsToGain(returns[(size_t)i]->get())); }
        }
        if (bankData.getSize() > 0) xml.setAttribute("bank_b64", juce::Base64::toBase64(bankData.getData(), bankData.getSize()));
        xml.setAttribute("ready", bridge && !bridge->failed); xml.setAttribute("status", statusUnlocked());
        xml.setAttribute("latency_samples", getLatencySamples());
        copyXmlToBinary(xml, data);
    }
    void setStateInformation(const void* data, int bytes) override
    {
        if (auto xml = getXmlFromBinary(data, bytes); xml && xml->hasTagName(legacyInstrument ? "LegacyInstrumentState" : "LegacyFXState"))
        {
            const std::lock_guard lock(mutex);
            pluginPath = xml->getStringAttribute("plugin_path"); bankPath = xml->getStringAttribute("bank_path"); helperPath = xml->getStringAttribute("helper_path");
            if constexpr (legacyInstrument)
            {
                stateIsChunk = xml->getStringAttribute("state_kind") == "chunk";
                chunkIndex = juce::jlimit(0,1,xml->getIntAttribute("chunk_index",0)); outputGains.fill(1.f);
                for (auto& flag : parameterOverride) flag.store(false);
                for (auto& flag : parameterDirty) flag.store(false);
                for (auto* gain : xml->getChildIterator()) if(gain->hasTagName("OutputGain"))
                { const auto i=gain->getIntAttribute("index",-1);if(i>=0&&i<16)outputGains[(size_t)i]=(float)gain->getDoubleAttribute("value",1.); }
                for(int i=0;i<16;++i)returns[(size_t)i]->setValueNotifyingHost((juce::jlimit(-60.f,12.f,juce::Decibels::gainToDecibels(outputGains[(size_t)i],-60.f))+60.f)/72.f);
                savedOverrides.clear();
                for (auto* value : xml->getChildIterator()) if(value->hasTagName("Parameter") && value->getBoolAttribute("override"))
                { const auto i=value->getIntAttribute("index",-1);if(i>=0&&i<256)savedOverrides[i]=(float)value->getDoubleAttribute("value"); }
            }
            bankData.reset();
            const auto embedded = xml->getStringAttribute("bank_b64");
            if (embedded.isNotEmpty() && embedded.length() <= 45 * 1024 * 1024)
            {
                juce::MemoryOutputStream decoded(bankData, false);
                if (!juce::Base64::convertFromBase64(decoded, embedded) || bankData.getSize() > 32 * 1024 * 1024) bankData.reset();
            }
            else if (bankPath.isNotEmpty()) readBank();
            if (prepared) start();
        }
    }
    void configure(juce::String plugin, juce::String bank, juce::String helper)
    {
        const std::lock_guard lock(mutex);
        pluginPath = std::move(plugin); bankPath = std::move(bank); helperPath = std::move(helper);
        if constexpr (legacyInstrument)
        {
            stateIsChunk=juce::File(bankPath).getFileExtension().equalsIgnoreCase(".chunk");
            savedOverrides.clear();for(auto& flag:parameterOverride)flag.store(false);
        }
        readBank();
        if (prepared) start();
        updateHostDisplay();
    }
    juce::String status() const { const std::lock_guard lock(mutex); return statusUnlocked(); }
    juce::String plugin() const { const std::lock_guard lock(mutex); return pluginPath; }
    juce::String bank() const { const std::lock_guard lock(mutex); return bankPath; }
    juce::String helper() const { const std::lock_guard lock(mutex); return helperPath; }

private:
    void parameterValueChanged(int index,float value) override
    {
        if constexpr (legacyInstrument)
            if(index>=0 && index<256 && !initializingParameters.load())
            {
                const auto previous=lastParameterValue[(size_t)index].exchange(value);
                // Host state refreshes may repeat the restored getter value.
                // Some original plugins do not round-trip that value exactly.
                if(std::abs(previous-value)>1.e-7f)
                {parameterDirty[(size_t)index].store(true);parameterOverride[(size_t)index].store(true);}
            }
    }
    void parameterGestureChanged(int,bool) override {}
    void readBank()
    {
        bankData.reset();
        if (bankPath.isEmpty()) return;
        const juce::File bank(bankPath);
        if (bank.getSize() > 0 && bank.getSize() <= 32 * 1024 * 1024) bank.loadFileAsData(bankData);
    }
    juce::File cachedBank()
    {
        if (bankData.getSize() == 0) return bankPath.isEmpty() ? juce::File() : juce::File(bankPath);
        uint64_t nameHash = 14695981039346656037ull;
        const auto* bytes = static_cast<const uint8_t*>(bankData.getData());
        for (size_t i = 0; i < bankData.getSize(); ++i) nameHash = (nameHash ^ bytes[i]) * 1099511628211ull;
        const auto local = juce::SystemStats::getEnvironmentVariable("LOCALAPPDATA", {});
        const auto base = juce::File::isAbsolutePath(local) ? juce::File(local) : juce::File::getSpecialLocation(juce::File::userApplicationDataDirectory);
        const auto root = base.getChildFile("Mutagen Music Studio/Legacy FX States");
        if (root.createDirectory().failed()) return {};
        auto file = root.getChildFile("state-" + juce::String::toHexString((juce::int64)nameHash) + ".fxb");
        juce::MemoryBlock existing;
        if (file.existsAsFile())
        {
            if (file.loadFileAsData(existing) && existing == bankData) return file;
            file = root.getNonexistentChildFile(file.getFileNameWithoutExtension(), ".fxb", false);
        }
        return file.replaceWithData(bankData.getData(), bankData.getSize()) ? file : juce::File();
    }
    void start()
    {
        if constexpr (legacyInstrument)
            for(int i=0;i<256;++i)if(parameterOverride[(size_t)i].load())savedOverrides[i]=parameters[(size_t)i]->get();
        bridge.reset(); statusMessage.clear(); setLatencySamples(0);
        if (pluginPath.isEmpty() || bankPath.isEmpty()) { statusMessage = "Choose an installed VST2 effect and saved FXB state"; return; }
        auto candidate = std::make_unique<Bridge>();
        const auto helperFile = helperPath.isNotEmpty() ? juce::File(helperPath) : bundledHelper();
        if (!candidate->start(helperFile, juce::File(pluginPath), cachedBank(), sampleRate,stateIsChunk,chunkIndex,outputGains))
        { statusMessage = candidate->message; return; }
        if constexpr (legacyInstrument)
        {
            sourceParameterCount=juce::jmin(256,(int)candidate->instrument->parameterCount);
            initializingParameters.store(true);
            for(int i=0;i<256;++i)
            {
                parameters[(size_t)i]->setValueNotifyingHost(i<sourceParameterCount ? candidate->instrument->parametersInitial[i] : 0.f);
                lastParameterValue[(size_t)i].store(parameters[(size_t)i]->get());
                parameterDirty[(size_t)i].store(false);parameterOverride[(size_t)i].store(false);
            }
            initializingParameters.store(false);
            for(const auto& [index,value]:savedOverrides)parameters[(size_t)index]->setValueNotifyingHost(juce::jlimit(0.f,1.f,value));
        }
        setLatencySamples((int)candidate->shared->latencySamples);
        bridge = std::move(candidate);
    }
    juce::String statusUnlocked() const
    { return bridge ? (bridge->failed ? "Bypassed: " : "Running: ") + bridge->message : "Bypassed: " + statusMessage; }
    mutable std::mutex mutex;
    std::unique_ptr<Bridge> bridge;
    juce::String pluginPath, bankPath, helperPath, statusMessage;
    juce::MemoryBlock bankData;
    bool stateIsChunk=false;int chunkIndex=0,sourceParameterCount=0;
    std::array<float,16> outputGains;
    std::array<juce::AudioParameterFloat*,256> parameters {};
    std::array<juce::AudioParameterFloat*,16> returns {};
    std::array<std::atomic<bool>,256> parameterDirty,parameterOverride;
    std::array<std::atomic<float>,256> lastParameterValue;
    std::atomic<bool> initializingParameters{false};
    std::map<int,float> savedOverrides;
    double sampleRate = 48000.; bool prepared = false; juce::int64 position = 0;
};

class LegacyFXEditor final : public juce::AudioProcessorEditor, private juce::Timer
{
public:
    explicit LegacyFXEditor(LegacyFXProcessor& processor) : AudioProcessorEditor(processor), owner(processor)
    {
        title.setText(legacyInstrument ? "Original legacy instrument" : "Original legacy effect", juce::dontSendNotification);
        title.setFont(juce::Font(juce::FontOptions(22.f)));
        for (auto* label : {&title, &state, &paths}) { addAndMakeVisible(label); label->setColour(juce::Label::textColourId, juce::Colours::whitesmoke); }
        state.setFont(juce::Font(juce::FontOptions(15.f))); paths.setFont(juce::Font(juce::FontOptions(13.f)));
        for (auto* button : {&choosePlugin, &chooseBank, &restart}) addAndMakeVisible(button);
        choosePlugin.setButtonText(legacyInstrument ? "Choose VST2 instrument..." : "Choose VST2 effect..."); chooseBank.setButtonText(legacyInstrument ? "Choose saved state..." : "Choose FXB state..."); restart.setButtonText("Restart");
        choosePlugin.onClick = [this] { choose(true); }; chooseBank.onClick = [this] { choose(false); };
        restart.onClick = [this] { owner.configure(owner.plugin(), owner.bank(), owner.helper()); refresh(); };
        setSize(680, 250); startTimer(500); refresh();
    }
    void paint(juce::Graphics& g) override { g.fillAll(juce::Colour(0xff181e25)); }
    void resized() override
    {
        auto r = getLocalBounds().reduced(20); title.setBounds(r.removeFromTop(36)); state.setBounds(r.removeFromTop(50)); paths.setBounds(r.removeFromTop(75));
        auto buttons = r.removeFromTop(38); choosePlugin.setBounds(buttons.removeFromLeft(210).reduced(3)); chooseBank.setBounds(buttons.removeFromLeft(210).reduced(3)); restart.setBounds(buttons.reduced(3));
    }
private:
    void choose(bool plugin)
    {
        chooser = std::make_unique<juce::FileChooser>(plugin ? "Choose an installed VST2 plugin" : "Choose original saved state", juce::File(), plugin ? "*.dll" : legacyInstrument ? "*.fxb;*.chunk" : "*.fxb");
        const juce::Component::SafePointer<LegacyFXEditor> safe(this);
        chooser->launchAsync(juce::FileBrowserComponent::openMode | juce::FileBrowserComponent::canSelectFiles, [safe,plugin](const juce::FileChooser& file)
        {
            if (!safe || !file.getResult().existsAsFile()) return;
            safe->owner.configure(plugin ? file.getResult().getFullPathName() : safe->owner.plugin(),
                                  plugin ? safe->owner.bank() : file.getResult().getFullPathName(), safe->owner.helper());
            safe->refresh();
        });
    }
    void refresh()
    {
        state.setText(owner.status(), juce::dontSendNotification);
        paths.setText(owner.plugin() + "\n" + owner.bank(), juce::dontSendNotification);
        paths.setTooltip(owner.plugin() + "\n" + owner.bank());
    }
    void timerCallback() override { refresh(); }
    LegacyFXProcessor& owner; juce::Label title, state, paths; juce::TextButton choosePlugin, chooseBank, restart;
    std::unique_ptr<juce::FileChooser> chooser;
};
juce::AudioProcessorEditor* LegacyFXProcessor::createEditor() { return new LegacyFXEditor(*this); }
juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter() { return new LegacyFXProcessor; }
