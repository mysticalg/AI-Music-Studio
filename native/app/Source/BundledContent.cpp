#include "BundledContent.h"
#include "AudioExport.h"

#include <juce_audio_formats/juce_audio_formats.h>
#include <juce_audio_processors/juce_audio_processors.h>

#include <cmath>
#include <iostream>

namespace aims
{
namespace
{
constexpr int sampleRate = 48000;
constexpr int blockSize = 128;

bool probeNote(juce::AudioPluginInstance& instrument, int note)
{
    juce::AudioBuffer<float> block(2, blockSize);
    juce::MidiBuffer midi;
    instrument.reset();
    midi.addEvent(juce::MidiMessage::noteOn(1, note, 0.85f), 0);
    float peak = 0.0f;
    for (int i = 0; i < 220; ++i)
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

bool checkInstrument(juce::AudioPluginFormatManager& formats, const juce::File& file, int& programs)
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
    programs += presets;
    plugin->releaseResources();
    std::cout << name << " programs=" << presets << " sounding=" << sounding << "/" << count << std::endl;
    return sounding == count;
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
    for (const auto& track : project.tracks)
    {
        const auto plugin = juce::File(resolveRackPluginPath(project, track));
        if (!plugin.isDirectory() || plugin.getParentDirectory() != bundledInstrumentsDirectory())
        {
            std::cerr << "Unresolved instrument in " << file.getFileName() << std::endl;
            return false;
        }
    }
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
              << " frames=" << summary.frameCount << " peak=" << peak << std::endl;
    return std::isfinite(peak) && peak > 0.001f && peak < 1.0f;
}
} // namespace

int verifyBundledContent()
{
    const auto plugins = bundledInstrumentsDirectory().findChildFiles(juce::File::findDirectories, false, "*.vst3");
    const auto demos = bundledDemosDirectory().findChildFiles(juce::File::findFiles, false, "*.aims");
    std::cout << "Instruments=" << plugins.size() << " demos=" << demos.size() << std::endl;
    if (plugins.size() != 18 || demos.size() != 10)
        return 2;

    juce::AudioPluginFormatManager formats;
    formats.addFormat(std::make_unique<juce::VST3PluginFormat>());
    int programs = 0;
    bool ok = true;
    for (const auto& plugin : plugins)
        if (!checkInstrument(formats, plugin, programs))
        {
            std::cerr << "Instrument check failed for " << plugin.getFileName() << std::endl;
            ok = false;
        }
    std::cout << "Factory programs=" << programs << std::endl;
    for (const auto& demo : demos)
        if (!checkSong(demo))
            ok = false;
    return ok && programs == 111 ? 0 : 3;
}
} // namespace aims
