#include "BundledContent.h"
#include "AudioExport.h"
#include "../../vst3host/Source/StudioDynamics.h"

#include <juce_audio_formats/juce_audio_formats.h>
#include <juce_audio_processors/juce_audio_processors.h>

#include <cmath>
#include <iostream>
#include <vector>

namespace aims
{
namespace
{
constexpr int sampleRate = 48000;
constexpr int blockSize = 128;
#if JUCE_WINDOWS
constexpr int expectedPlugins = 42, expectedInstruments = 27, expectedEffects = 15;
#else
constexpr int expectedPlugins = 40, expectedInstruments = 26, expectedEffects = 14;
#endif

bool probeNote(juce::AudioPluginInstance& instrument, int note, int blocks = 220)
{
    juce::AudioBuffer<float> block(2, blockSize);
    juce::MidiBuffer midi;
    instrument.reset();
    midi.addEvent(juce::MidiMessage::noteOn(1, note, 0.85f), 0);
    float peak = 0.0f;
    for (int i = 0; i < blocks; ++i)
    {
        block.clear();
        if (i == 160)
            midi.addEvent(juce::MidiMessage::noteOff(1, note), 0);
        instrument.processBlock(block, midi);
        midi.clear();
        for (int ch = 0; ch < 2; ++ch)
            for (int frame = 0; frame < blockSize; ++frame)
            {
                const auto value = block.getSample(ch, frame);
                if (!std::isfinite(value))
                    return false;
                peak = juce::jmax(peak, std::abs(value));
            }
    }
    return peak > 0.0001f;
}

bool checkMachines(juce::AudioPluginInstance& pads)
{
    juce::AudioProcessorParameter *kit = nullptr, *mix = nullptr, *live = nullptr, *concert = nullptr;
    for (auto* p : pads.getParameters())
    {
        if (p->getName(64) == "Drum Kit") kit = p;
        if (p->getName(64) == "Linn Mix") mix = p;
        if (p->getName(64) == "Live Room") live = p;
        if (p->getName(64) == "Concert Percussion") concert = p;
    }
    if (!kit || !mix || !live || !concert) return false;
    int count = 0;
    for (int bank = 1; bank <= 12; ++bank)
    {
        // The console sound is a second voicing of LinnDrum / Studio.
        // Index 10 of the original kit parameter is always user content.
        kit->setValueNotifyingHost(bank >= 10 ? .8f : bank * .1f);
        mix->setValueNotifyingHost(bank == 10 ? 1.f : 0.f);
        live->setValueNotifyingHost(bank == 11 ? 1.f : 0.f);
        concert->setValueNotifyingHost(bank == 12 ? 1.f : 0.f);
        for (int note = 36; note <= 58; ++note)
        {
            // The soundstage includes a slow rise before the first impact.
            if (!probeNote(pads, note, 430))
            {
                std::cerr << "Silent kit " << bank << " note " << note << std::endl;
                return false;
            }
            ++count;
        }
    }
    std::cout << "Embedded kits=12 sounding=" << count << "/276" << std::endl;
    return count == 276;
}

bool checkSession(juce::AudioPluginInstance& sampler)
{
    for (auto* parameter : sampler.getParameters())
    {
        if (parameter->getName(64) != "Session Voice") continue;
        const int notes[] = {36, 36, 36, 36, 57, 64, 69, 72, 60};
        for (int i = 0; i < 9; ++i)
        {
            parameter->setValueNotifyingHost(float(i + 1) / 9.f);
            if (!probeNote(sampler, notes[i], 280))
            {
                std::cerr << "Silent Session voice " << i + 1 << std::endl;
                return false;
            }
        }
        std::cout << "Session voices=9 sounding=9/9" << std::endl;
        return true;
    }
    return false;
}

// Offline package check. A nonzero waveform can still be in the wrong key.
// Measure the energy at concert pitch after the attack. A small search band
// accommodates the vibrato of the bowed and wind instruments.
bool checkPitch(juce::AudioPluginInstance& instrument, int note)
{
    juce::AudioBuffer<float> block(2, blockSize);
    juce::MidiBuffer midi;
    instrument.reset();
    midi.addEvent(juce::MidiMessage::noteOn(1, note, 0.81f), 0);
    std::vector<float> samples;
    double energy = 0;
    for (int i = 0; i < 234; ++i)
    {
        block.clear();
        instrument.processBlock(block, midi);
        midi.clear();
        if (i < 64) continue;
        for (int j = 0; j < blockSize; ++j)
        {
            const auto value = 0.5f * (block.getSample(0,j) + block.getSample(1,j));
            samples.push_back(value);
            energy += value * value;
        }
    }
    if (!std::isfinite(energy) || energy < 1.e-6) return false;
    const auto hz = juce::MidiMessage::getMidiNoteInHertz(note);
    for (int cents = -20; cents <= 20; cents += 5)
    {
        const auto step = juce::MathConstants<double>::twoPi * hz * std::exp2(double(cents) / 1200.) / sampleRate;
        // Goertzel power at one frequency. Require a substantial component
        // at the fundamental, even on patches with a strong second harmonic.
        const auto coeff = 2.0 * std::cos(step);
        double u = 0, v = 0;
        for (auto x : samples)
        {
            const double next = x + coeff * u - v;
            v = u;
            u = next;
        }
        if (2.0 * (u*u + v*v - coeff*u*v) > .12 * energy * double(samples.size()))
            return true;
    }
    return false;
}

bool checkEffect(juce::AudioPluginInstance& fx, const juce::String& name)
{
    if (fx.getTotalNumInputChannels() != 2 || fx.getTotalNumOutputChannels() != 2
        || fx.getLatencySamples() != 0)
        return false;
    auto* bypass = fx.getBypassParameter();
    juce::AudioProcessorParameter* amount = nullptr;
    for (auto* p : fx.getParameters())
    {
        const auto label = p->getName(64);
        if (label == "Param EQ Gain 1" || label == "Graphic EQ Gain 1" || label == "FX Mix")
            amount = p;
    }
    if (!amount || !bypass) return false;

    juce::AudioBuffer<float> input(2,blockSize), block(2,blockSize);
    juce::MidiBuffer midi;
    int frame = 0;
    auto signal = [&]
    {
        for (int i=0; i<blockSize; ++i, ++frame)
        {
            input.setSample(0,i,0.52f * std::sin(float(frame) * .01178f));
            input.setSample(1,i,0.31f * std::cos(float(frame) * .081f));
        }
        block.makeCopyOf(input,true);
        fx.processBlock(block,midi);
        return block.getMagnitude(0,blockSize);
    };
    amount->setValueNotifyingHost(.79f);
    signal();
    const auto expected = amount->getValue();
    juce::MemoryBlock saved;
    fx.getStateInformation(saved);
    amount->setValueNotifyingHost(.12f);
    signal();
    if (saved.getSize() == 0 || std::abs(amount->getValue()-expected) < .45f)
        return false;
    fx.setStateInformation(saved.getData(),(int)saved.getSize());
    signal();
    if (std::abs(amount->getValue()-expected) > .0002f)
    {
        std::cerr << name << " did not restore mix or EQ gain" << std::endl;
        return false;
    }
    float difference = 0, dryError = 0, peak = 0;
    for (int i=0; i<338; ++i)
    {
        if (i == 330) bypass->setValueNotifyingHost(1.f);
        peak = juce::jmax(peak,signal());
        for (int ch=0; ch<2; ++ch)
            for (int j=0; j<blockSize; ++j)
            {
                const auto sample = block.getSample(ch,j);
                if (!std::isfinite(sample)) return false;
                const auto error = std::abs(sample-input.getSample(ch,j));
                if (i > 333) dryError = juce::jmax(dryError,error);
                if (i >= 250 && i < 330) difference = juce::jmax(difference,error);
            }
    }
    if (peak < .001f || difference < .0001f || dryError > .00001f)
    {
        std::cerr << name << " peak=" << peak << " wet delta=" << difference << " dry error=" << dryError << std::endl;
        return false;
    }
    std::cout << name << " FX signal=ok recall=ok bypass=ok" << std::endl;
    return true;
}

bool checkPlugin(juce::AudioPluginFormatManager& formats, const juce::File& file,
                 int& programs, int& instruments, int& effects, int& recordings)
{
    juce::OwnedArray<juce::PluginDescription> descriptions;
    formats.getFormat(0)->findAllTypesForFile(descriptions, file.getFullPathName());
    if (descriptions.isEmpty())
        return false;

    juce::String error;
    auto plugin = formats.createPluginInstance(*descriptions[0], sampleRate, blockSize, error);
    if (plugin == nullptr)
    {
        std::cerr << error << std::endl;
        return false;
    }
    plugin->disableNonMainBuses();
    plugin->setNonRealtime(true);
    plugin->setRateAndBufferSizeDetails(sampleRate, blockSize);
    plugin->prepareToPlay(sampleRate, blockSize);

    const auto name = file.getFileNameWithoutExtension();
    if (name == "AI Legacy FX" || name == "AI Legacy Instrument")
    {
        const bool instrument = name == "AI Legacy Instrument";
        if (instrument) ++instruments; else ++effects;
        const auto helper = file.getChildFile("Contents/Resources/legacy_bridge_x86.exe");
        juce::MemoryBlock state;
        plugin->getStateInformation(state);
        bool valid = helper.existsAsFile() && state.getSize() > 8
            && descriptions[0]->isInstrument == instrument && plugin->getTotalNumOutputChannels() == 2;
        juce::AudioBuffer<float> probe(2, blockSize);
        juce::MidiBuffer midi;
        for (int frame = 0; frame < blockSize; ++frame)
        { probe.setSample(0, frame, .2f); probe.setSample(1, frame, -.1f); }
        if (instrument) { probe.clear(); midi.addEvent(juce::MidiMessage::noteOn(1, 60, .8f), 0); }
        plugin->processBlock(probe, midi);
        for (int frame = 0; frame < blockSize; ++frame)
            valid = valid && std::abs(probe.getSample(0, frame) - (instrument ? 0.f : .2f)) < 1.e-6f
                && std::abs(probe.getSample(1, frame) - (instrument ? 0.f : -.1f)) < 1.e-6f;
        plugin->releaseResources();
        std::cout << name << " bridge metadata/state/unconfigured signal=" << (valid ? "ok" : "failed") << std::endl;
        return valid;
    }
    if (!descriptions[0]->isInstrument)
    {
        ++effects;
        const bool ok = checkEffect(*plugin,name);
        plugin->releaseResources();
        return ok;
    }
    ++instruments;
    const auto pads = name == "AI VEC1 Drum Pads";
    const int first = pads || name.contains("Drum") || name.contains("808") || name.contains("Bass") ? 36 : 60;
    const int count = pads ? 23 : 1;
    int sounding = 0;
    for (int i = 0; i < count; ++i)
        if (probeNote(*plugin, first + i))
            ++sounding;
        else
            std::cerr << name << " failed on note " << first + i << std::endl;

    const auto presets = juce::jmax(1, plugin->getNumPrograms());
    bool checked = !pads || checkMachines(*plugin);
    if (name == "AI Sampler")
        checked = checkSession(*plugin) && checked;
    if (name == "AI Saxophone" || name == "AI Strings" || name == "AI Violin"
        || name == "AI Flute" || name == "AI Bass Guitar")
    {
        const int root = name == "AI Bass Guitar" ? 41 : 62;
        for (int i = 0; i < presets; ++i)
        {
            plugin->setCurrentProgram(i);
            for (const int key : {root, root + 7})
                if (!checkPitch(*plugin, key))
                {
                    std::cerr << name << " pitch failed at program " << i << " note " << key << std::endl;
                    checked = false;
                }
        }
        if (checked)
            std::cout << name << " pitch=ok notes=" << presets * 2 << std::endl;
    }
    if (name == "AI Clean Guitar")
    {
        checked = presets == 10;
        for (int i = 0; i < presets; ++i)
        {
            plugin->setCurrentProgram(i);
            checked = probeNote(*plugin, 56) && checked;
        }
    }
    for (auto* param : plugin->getParameters())
    {
        const auto id = param->getName(64);
        if (id != "Recorded Voice" && id != "Section Bowing") continue;
        plugin->setCurrentProgram(0);
        const auto countVoices = param->getNumSteps() - 1;
        if (countVoices < 1 || countVoices > 16) return false;
        for (int voice = 1; voice <= countVoices; ++voice)
        {
            param->setValueNotifyingHost(float(voice) / countVoices);
            if (!probeNote(*plugin, first, 280))
            {
                std::cerr << name << " silent recording=" << voice << std::endl;
                checked = false;
            }
            else ++recordings;
        }
        param->setValueNotifyingHost(0.f);
    }
    programs += presets;
    plugin->releaseResources();
    std::cout << name << " programs=" << presets << " sounding=" << sounding << "/" << count << std::endl;
    return checked && sounding == count;
}

bool checkOutputCeiling()
{
    const auto cap = juce::Decibels::decibelsToGain(-1.5f);
    for (int rate : { 44100, 48000, 96000, 192000 })
    {
        StudioDynamics dynamics;
        juce::AudioBuffer<float> signal(2, 128);
        signal.clear();
        signal.setSample(0, 127, -2.f);
        signal.setSample(1, 127, 1.f);
        dynamics.configure(juce::var{}, false);
        dynamics.prepare(rate);
        dynamics.limitOutput(signal);
        if (signal.getSample(0, 127) != -2.f) return false;

        juce::var config(new juce::DynamicObject());
        config.getDynamicObject()->setProperty("output_ceiling", -1.5);
        dynamics.configure(config, true);
        dynamics.prepare(rate);
        signal.setSample(1, 126, 0.4f);
        dynamics.limitOutput(signal);
        if (signal.getSample(1, 126) != 0.4f || signal.getSample(0, 127) != -cap
            || signal.getSample(1, 127) != cap * .5f) return false;

        // A peak on the last sample must retain its gain into the next block.
        // Preserve this state when an unrelated mix parameter changes.
        dynamics.configure(config, true);
        dynamics.prepare(rate);
        signal.clear();
        signal.setSample(0, 0, .5f);
        dynamics.limitOutput(signal);
        if (signal.getSample(0, 0) >= .25f || signal.getSample(0, 0) <= 0) return false;
        signal.clear();
        for (int i = 0; i < rate; i += signal.getNumSamples())
            dynamics.limitOutput(signal);
        signal.setSample(0, 0, .5f);
        dynamics.limitOutput(signal);
        if (signal.getSample(0, 0) != .5f) return false;
        dynamics.configure(juce::var{}, true);
        signal.setSample(1, 0, 2.f);
        dynamics.limitOutput(signal);
        if (signal.getSample(1, 0) != 2.f) return false;
    }
    std::cout << "Output ceiling: stereo, boundary, release and off passed" << std::endl;
    return true;
}

bool checkStereoOutput()
{
    for (const int rate : { 44100, 48000, 96000, 192000 })
    {
        StudioDynamics dynamics;
        juce::AudioBuffer<float> signal(2, 128);
        auto fill = [&]
        {
            for (int i = 0; i < 128; ++i)
            {
                signal.setSample(0, i, .75f);
                signal.setSample(1, i, -.25f);
            }
        };
        dynamics.configure(juce::var{}, false);
        dynamics.prepare(rate);
        fill();
        dynamics.output.process(signal, false);
        if (signal.getSample(0, 127) != .75f || signal.getSample(1, 127) != -.25f) return false;

        juce::var config(new juce::DynamicObject());
        auto set = [&](double width, bool cut, bool preserve)
        {
            config.getDynamicObject()->setProperty("stereo_width", width);
            config.getDynamicObject()->setProperty("remove_dc", cut);
            dynamics.configure(config, preserve);
            dynamics.prepare(rate);
        };
        auto transition = [&](bool bypassed, float from, float to)
        {
            float previous = from;
            for (int start = 0; start < rate / 50; start += 128)
            {
                fill();
                dynamics.output.process(signal, bypassed);
                for (int i = 0; i < 128; ++i)
                {
                    const auto value = signal.getSample(0, i);
                    if (std::abs(previous - value) > .001f
                        || std::abs(value + signal.getSample(1, i) - .5f) > 1.e-6f) return false;
                    previous = value;
                }
            }
            return previous == to;
        };
        set(0, false, true);
        if (!transition(false, .75f, .25f) || !transition(true, .25f, .75f)) return false;

        set(1, true, false);
        for (int start = 0; start < rate / 2; start += 128)
        {
            fill();
            dynamics.output.process(signal, false);
        }
        if (signal.getMagnitude(0, 128) > .000001f) return false;
        dynamics.reset();
        fill();
        dynamics.output.process(signal, false);
        if (signal.getSample(0, 0) < .748f) return false;

        // Measure complete cycles after settling. Mid is identical at any
        // width, while low-frequency side content gets much less boost.
        for (int hz : { 40, 2000 })
        {
            set(2, true, false);
            double midPower = 0, sidePower = 0;
            for (int start = 0; start < rate; start += 128)
            {
                for (int i = 0; i < 128; ++i)
                {
                    const auto x = float(std::sin(juce::MathConstants<double>::twoPi * hz * (start + i) / rate));
                    signal.setSample(0, i, .1f + x);
                    signal.setSample(1, i, -.1f);
                }
                dynamics.output.process(signal, false);
                for (int i = 0; i < 128 && start + i < rate; ++i)
                {
                    if (start + i < rate / 2) continue;
                    const double l = signal.getSample(0, i), r = signal.getSample(1, i);
                    midPower += (l + r) * (l + r);
                    sidePower += (l - r) * (l - r);
                }
            }
            const auto midGain = std::sqrt(midPower * 4 / rate);
            const auto sideGain = std::sqrt(sidePower / midPower);
            if (!(midGain > .982 && midGain <= 1.0001)) return false;
            if (hz == 40 ? !(sideGain > 1 && sideGain < 1.15) : !(sideGain > 1.99 && sideGain < 2.001)) return false;
        }
    }
    std::cout << "Stereo output: neutral, mono, bypass ramps, DC, reset, 40 Hz and 2 kHz passed" << std::endl;
    return true;
}

bool checkMasterUpdates(ProjectState song)
{
    constexpr int frames = 128;
    NativeVstHostSession host(true);
    song.loopEnabled = false;
    song.metronomeEnabled = false;
    if (host.ensureCreated(48000, frames).failed() || host.setAudioEngineState(song).failed()
        || host.startAudioEngine(108 * kTicksPerBar).failed()) return false;
    NativeVstHostSession::TransportSnapshot position;
    float left[frames], right[frames];
    auto render = [&](int blocks, bool mono)
    {
        double power = 0.0, side = 0.0;
        for (int n = 0; n < blocks; ++n)
        {
            if (host.renderBridgeBlock(left, right, frames).failed()) return false;
            if (n < 6) continue; // Allow the 15 ms width transition to finish.
            for (int i = 0; i < frames; ++i)
            {
                power += left[i] * left[i] + right[i] * right[i];
                side += std::abs(left[i] - right[i]);
            }
        }
        return power > .01 && std::isfinite(power) && (mono ? side == 0.0 : side > .001);
    };
    if (!render(128, false) || host.queryTransportSnapshot(position, false).failed()) return false;
    const auto start = position.audioEnginePositionFrame;
    const auto saved = song.getMasterSettings();
    auto mono = saved;
    mono.width = 0;
    mono.key = -1;
    mono.releaseMs = 200;
    song.applyMasterSettings(mono);
    if (song.getMasterSettings() != mono
        || host.setMasterSettings(song).failed() || !render(128, true)) return false;
    song.masterFxBypassed = true;
    if (host.setMasterSettings(song).failed() || !render(128, false)) return false;
    song.applyMasterSettings(mono);
    if (host.setMasterSettings(song).failed()) return false;
    song.applyMasterSettings(saved);
    if (song.getMasterSettings() != saved || host.setMasterSettings(song).failed()
        || !render(128, false) || host.queryTransportSnapshot(position, false).failed()
        || !position.audioEngineRunning || position.audioEnginePositionFrame - start != 3 * 128 * frames)
        return false;
    song.tracks.pop_back();
    if (host.setMasterSettings(song).wasOk() || host.stopAudioEngine(false).failed()) return false;
    std::cout << "Live master: mono, bypass, last change, restore, graph mismatch and timeline passed" << std::endl;
    return true;
}

bool checkSong(const juce::File& file)
{
    ProjectFileData document;
    const auto loaded = loadProjectFile(file, document);
    if (loaded.failed())
    {
        std::cerr << loaded.getErrorMessage() << std::endl;
        return false;
    }
    const auto& project = document.project;
    if (file.getFileNameWithoutExtension() == "Sunward" && !checkMasterUpdates(project))
        return false;
    if (project.outputCeilingDb >= 0 || project.masterFxBypassed || !project.removeDc
        || project.stereoWidth <= 1.0) return false;
    const juce::TemporaryFile saved(".aims");
    ProjectFileData reloaded;
    if (saveProjectFile(saved.getFile(), document).failed()
        || loadProjectFile(saved.getFile(), reloaded).failed()
        || reloaded.project.outputCeilingDb != project.outputCeilingDb
        || reloaded.project.stereoWidth != project.stereoWidth
        || reloaded.project.removeDc != project.removeDc) return false;
    for (const auto& track : project.tracks)
    {
        const auto plugin = juce::File(resolveRackPluginPath(project, track));
        if (!plugin.isDirectory() || plugin.getParentDirectory() != bundledInstrumentsDirectory())
        {
            std::cerr << "Unresolved instrument in " << file.getFileName() << std::endl;
            return false;
        }
    }
    int inserts = 0;
    for (const auto& track : project.tracks)
        for (const auto& name : track.vstFxChain)
        {
            const int index = findRackInstrumentIndexByReference(project,name);
            if (index < 0) return false;
            const auto& fx = project.vstRack[(size_t)index];
            const juce::File path(fx.path);
            if (!fx.isEffect || fx.isInstrument || !path.isDirectory()
                || path.getParentDirectory() != bundledInstrumentsDirectory())
            {
                std::cerr << "Unresolved effect " << name << " in " << file.getFileName() << std::endl;
                return false;
            }
            ++inserts;
        }
    if (inserts == 0) return false;
    const juce::TemporaryFile wave(".wav");
    AudioExportSummary summary;
    NativeVstHostSession host(true);
    const auto result = exportProjectRangeToWavFile(wave.getFile(), project, host, summary, sampleRate);
    if (result.failed() || !summary.warnings.isEmpty()
        || summary.renderedInstrumentTrackCount != static_cast<int>(project.tracks.size()))
    {
        std::cerr << file.getFileName() << " " << result.getErrorMessage()
                  << " " << summary.warnings.joinIntoString(", ") << std::endl;
        return false;
    }
    juce::WavAudioFormat wav;
    std::unique_ptr<juce::AudioFormatReader> reader(wav.createReaderFor(wave.getFile().createInputStream().release(), true));
    if (reader == nullptr || reader->numChannels != 2 || reader->sampleRate != sampleRate
        || reader->lengthInSamples != summary.frameCount || reader->lengthInSamples < sampleRate)
        return false;

    juce::AudioBuffer<float> block(2, 8192);
    float peak = 0.0f;
    for (int pos = 0; pos < summary.frameCount; pos += block.getNumSamples())
    {
        const int frames = juce::jmin(block.getNumSamples(), summary.frameCount - pos);
        if (!reader->read(&block, 0, frames, pos, true, true))
            return false;
        peak = juce::jmax(peak, block.getMagnitude(0, frames));
    }
    std::cout << file.getFileName() << " bpm=" << project.bpm << " tracks=" << summary.renderedInstrumentTrackCount
              << " inserts=" << inserts << " frames=" << summary.frameCount << " peak=" << peak << std::endl;
    const auto cap = juce::Decibels::decibelsToGain(static_cast<float>(project.outputCeilingDb));
    return std::isfinite(peak) && peak > 0.001f && peak <= cap + 1.0e-6f;
}
} // namespace

int verifyBundledContent()
{
    const auto plugins = bundledInstrumentsDirectory().findChildFiles(juce::File::findDirectories, false, "*.vst3");
    const auto demos = bundledDemosDirectory().findChildFiles(juce::File::findFiles, false, "*.aims");
    if (plugins.size() != expectedPlugins || demos.size() != 10)
        return 2;

    juce::AudioPluginFormatManager formats;
    formats.addFormat(std::make_unique<juce::VST3PluginFormat>());
    int programs = 0, instruments = 0, effects = 0, recordings = 0;
    bool ok = checkOutputCeiling() && checkStereoOutput();
    for (const auto& plugin : plugins)
        if (!checkPlugin(formats, plugin, programs, instruments, effects, recordings))
        {
            std::cerr << "Plug-in check failed for " << plugin.getFileName() << std::endl;
            ok = false;
        }
    std::cout << "Instruments=" << instruments << " effects=" << effects << " demos=" << demos.size() << std::endl;
    std::cout << "Factory programs=" << programs << std::endl;
    std::cout << "Recorded voices=" << recordings << std::endl;
    for (const auto& demo : demos)
        if (!checkSong(demo))
            ok = false;
    return ok && instruments == expectedInstruments && effects == expectedEffects
        && programs == 213 && recordings == 46 ? 0 : 3;
}
} // namespace aims
