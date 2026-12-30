#include <bitset>
#include "EffectsView.h"
#include "InsertSnapshot.h"
#include "../../analysis/Monitor.h"
#include "VelocityPreview.h"
#include "StudioDynamics.h"
#include "MixAutomation.h"
#include "../../PerformanceMap.h"
#include <juce_audio_devices/juce_audio_devices.h>
#include <juce_audio_formats/juce_audio_formats.h>
#include <juce_audio_processors/juce_audio_processors.h>
#include <juce_audio_utils/juce_audio_utils.h>
#include <juce_gui_extra/juce_gui_extra.h>
#include "../../analysis/GrooveClock.h"
#include "../../analysis/OfflineWorkers.h"
#if JUCE_WINDOWS
#include <windows.h>
#include <crtdbg.h>
#else
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#endif
#include <array>
#include <atomic>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <deque>
#include <limits>
#include <map>
#include <mutex>
#include <optional>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace
{
constexpr int kDefaultWindowWidth = 1040;
constexpr int kDefaultWindowHeight = 720;
constexpr int kDefaultMidiChannel = 1;
const juce::String kMainAudioStreamId = "main";
const juce::String kPreviewAudioStreamId = "preview";
const juce::String kLiveMidiAudioStreamId = "live_midi";

juce::String normaliseVst3PathForSettings(const juce::String& path)
{
    auto normalised = path.trim();
    const auto lower = normalised.toLowerCase();
    const auto vst3Index = lower.indexOf(".vst3");

    if (vst3Index >= 0)
        return normalised.substring(0, vst3Index + 5);

    return normalised;
}

juce::var makeResponse(bool ok, const juce::String& message)
{
    auto* object = new juce::DynamicObject();
    object->setProperty("ok", ok);
    object->setProperty("message", message);
    return juce::var(object);
}

void setResponseField(juce::var& response, const juce::Identifier& name, const juce::var& value)
{
    if (auto* object = response.getDynamicObject())
        object->setProperty(name, value);
}

int clampMidiChannel(int channel)
{
    return juce::jlimit(1, 16, channel);
}

int clampMidiNote(int note)
{
    return juce::jlimit(0, 127, note);
}

float clampMidiVelocity(float velocity)
{
    return juce::jlimit(0.0f, 1.0f, velocity);
}

juce::String normaliseQueuedAudioStreamId(const juce::String& value)
{
    const auto streamId = value.trim().toLowerCase();
    if (streamId == kPreviewAudioStreamId || streamId == kLiveMidiAudioStreamId)
        return streamId;
    return kMainAudioStreamId;
}

#if JUCE_WINDOWS
void suppressWindowsCrashDialogs()
{
    const auto currentMode = ::SetErrorMode(0);
    ::SetErrorMode(currentMode | SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX | SEM_NOOPENFILEERRORBOX);
    _set_abort_behavior(0, _WRITE_ABORT_MSG | _CALL_REPORTFAULT);
}
#endif

enum class HostProfileSection
{
    audioCallback,
    audioCallbackLockWait,
    processAudioEngine,
    processAudioEnginePluginBlock,
    processAudioEngineFxChain,
    processAudioEngineMixAutomation,
    applyQueuedTrackParameterUpdates,
    applyTrackParameterAutomation,
    transportSnapshot,
    transportSnapshotLockWait,
    parameterSnapshot,
    parameterSnapshotLockWait,
    pluginSnapshot,
    pluginSnapshotLockWait,
    count
};

constexpr auto kHostProfileSectionCount = static_cast<size_t>(HostProfileSection::count);

const char* hostProfileSectionName(HostProfileSection section)
{
    switch (section)
    {
        case HostProfileSection::audioCallback: return "audio_callback";
        case HostProfileSection::audioCallbackLockWait: return "audio_callback_lock_wait";
        case HostProfileSection::processAudioEngine: return "process_audio_engine";
        case HostProfileSection::processAudioEnginePluginBlock: return "process_audio_engine_plugin_block";
        case HostProfileSection::processAudioEngineFxChain: return "process_audio_engine_fx_chain";
        case HostProfileSection::processAudioEngineMixAutomation: return "process_audio_engine_mix_automation";
        case HostProfileSection::applyQueuedTrackParameterUpdates: return "apply_queued_track_parameter_updates";
        case HostProfileSection::applyTrackParameterAutomation: return "apply_track_parameter_automation";
        case HostProfileSection::transportSnapshot: return "transport_snapshot";
        case HostProfileSection::transportSnapshotLockWait: return "transport_snapshot_lock_wait";
        case HostProfileSection::parameterSnapshot: return "parameter_snapshot";
        case HostProfileSection::parameterSnapshotLockWait: return "parameter_snapshot_lock_wait";
        case HostProfileSection::pluginSnapshot: return "plugin_snapshot";
        case HostProfileSection::pluginSnapshotLockWait: return "plugin_snapshot_lock_wait";
        case HostProfileSection::count: break;
    }

    return "unknown";
}

int64_t profileNowMicroseconds() noexcept
{
    return std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::steady_clock::now().time_since_epoch()
    ).count();
}

struct ProfileCounter
{
    std::atomic<int64_t> count{0};
    std::atomic<int64_t> totalMicros{0};
    std::atomic<int64_t> maxMicros{0};

    void addSample(int64_t durationMicros) noexcept
    {
        count.fetch_add(1, std::memory_order_relaxed);
        totalMicros.fetch_add(durationMicros, std::memory_order_relaxed);

        auto currentMax = maxMicros.load(std::memory_order_relaxed);
        while (durationMicros > currentMax
               && !maxMicros.compare_exchange_weak(currentMax, durationMicros, std::memory_order_relaxed))
        {
        }
    }
};

class RuntimeProfiler final
{
public:
    RuntimeProfiler()
    {
        const auto logPath = juce::SystemStats::getEnvironmentVariable("AIMS_NATIVE_PROFILE_LOG", {}).trim();
        enabled = logPath.isNotEmpty();
        if (enabled)
            logFile = juce::File(logPath);
    }

    bool isEnabled() const noexcept
    {
        return enabled;
    }

    void addSample(HostProfileSection section, int64_t durationMicros) noexcept
    {
        if (!enabled)
            return;

        counters[static_cast<size_t>(section)].addSample(durationMicros);
    }

    void dump(const juce::String& sectionTitle)
    {
        if (!enabled)
            return;

        bool expected = false;
        if (!dumped.compare_exchange_strong(expected, true, std::memory_order_relaxed))
            return;

        if (logFile == juce::File())
            return;

        logFile.getParentDirectory().createDirectory();
        juce::FileOutputStream output(logFile);
        if (!output.openedOk())
            return;

        output.setPosition(output.getFile().getSize());

        juce::StringArray lines;
        lines.add("[" + sectionTitle + "] time=" + juce::Time::getCurrentTime().toString(true, true));
        for (size_t index = 0; index < counters.size(); ++index)
        {
            const auto count = counters[index].count.load(std::memory_order_relaxed);
            if (count <= 0)
                continue;

            const auto totalMicros = counters[index].totalMicros.load(std::memory_order_relaxed);
            const auto maxMicros = counters[index].maxMicros.load(std::memory_order_relaxed);
            const auto averageMicros = static_cast<double>(totalMicros) / static_cast<double>(count);
            lines.add(juce::String(hostProfileSectionName(static_cast<HostProfileSection>(index)))
                      + ": count=" + juce::String(count)
                      + " avg_us=" + juce::String(averageMicros, 2)
                      + " max_us=" + juce::String(maxMicros)
                      + " total_ms=" + juce::String(static_cast<double>(totalMicros) / 1000.0, 2));
        }
        lines.add({});

        output.writeText(lines.joinIntoString("\n"), false, false, nullptr);
    }

private:
    bool enabled = false;
    std::atomic<bool> dumped{false};
    juce::File logFile;
    std::array<ProfileCounter, kHostProfileSectionCount> counters;
};

RuntimeProfiler& runtimeProfiler()
{
    static RuntimeProfiler profiler;
    return profiler;
}

class ScopedProfileSample final
{
public:
    explicit ScopedProfileSample(HostProfileSection sectionIn) noexcept
        : section(sectionIn),
          startMicros(runtimeProfiler().isEnabled() ? profileNowMicroseconds() : 0)
    {
    }

    ~ScopedProfileSample()
    {
        if (startMicros <= 0)
            return;

        runtimeProfiler().addSample(section, profileNowMicroseconds() - startMicros);
    }

private:
    HostProfileSection section;
    int64_t startMicros = 0;
};
}

class HostComponent;

class HostCommandServer final : private juce::Thread
{
public:
    HostCommandServer(HostComponent& ownerIn, int requestedPortIn);
    ~HostCommandServer() override;

    bool startServer();
    void stopServer();
    int getBoundPort() const noexcept;

private:
    void run() override;
    void handleClient(juce::StreamingSocket& client);

    HostComponent& owner;
    const int requestedPort;
    std::atomic<int> boundPort{0};
    std::unique_ptr<juce::StreamingSocket> listener;
};

class PluginEditorWindow final : public juce::DocumentWindow,
                                 private juce::Timer
{
public:
    PluginEditorWindow(juce::AudioProcessor& processor,
                       const juce::String& key,
                       juce::PropertiesFile& settings,
                       std::function<void(const juce::String&)> shortcutCallback = {})
        : juce::DocumentWindow("VST3 Editor",
                               juce::Colours::black,
                               juce::DocumentWindow::allButtons),
          editorKey(key),
          appSettings(settings),
          onShortcutCommand(std::move(shortcutCallback))
    {
        setUsingNativeTitleBar(true);
        setResizable(false, false);
        setAlwaysOnTop(true);

        auto* editor = EffectsView::create(processor);
        if (!editor) editor = processor.createEditorIfNeeded();
        if (editor)
        {
            const auto requested = editor->getLocalBounds();
            setContentOwned(editor, true);
            setName(processor.getName());
            setContentComponentSize(requested.getWidth(), requested.getHeight());
            restoreBounds();
            boundsReady = true;
        }
        else
        {
            auto* label = new juce::Label();
            label->setText("This plugin does not expose a native editor.", juce::dontSendNotification);
            label->setJustificationType(juce::Justification::centred);
            setContentOwned(label, true);
            centreWithSize(440, 140);
        }
    }

    ~PluginEditorWindow() override
    {
        stopTimer();
        saveBounds();
    }

    std::function<void()> onWindowClosed;

    void forceTopmostFront()
    {
        setMinimised(false);
        setVisible(true);
        toFront(false);
    }

    void showBridgeEditorWindow()
    {
        setMinimised(false);
        setVisible(true);
        toFront(false);
    }

    void beginTopmostWarmup()
    {
        stopTimer();
    }

private:
    bool keyPressed(const juce::KeyPress& key) override
    {
        return juce::DocumentWindow::keyPressed(key);
    }

    void closeButtonPressed() override
    {
        saveBounds();
        setVisible(false);
        if (onWindowClosed != nullptr)
            juce::MessageManager::callAsync([safeThis = juce::Component::SafePointer<PluginEditorWindow>(this)]
            {
                if (safeThis != nullptr && safeThis->onWindowClosed != nullptr)
                    safeThis->onWindowClosed();
            });
    }

    void moved() override
    {
        juce::DocumentWindow::moved();
        saveBounds();
    }

    void resized() override
    {
        juce::DocumentWindow::resized();
        saveBounds();
    }

    void activeWindowStatusChanged() override
    {
        juce::DocumentWindow::activeWindowStatusChanged();
    }

    void timerCallback() override
    {
        stopTimer();
    }

    void dispatchShortcutCommand(const juce::String& command)
    {
        if (command.isEmpty() || onShortcutCommand == nullptr)
            return;

        const auto nowMs = juce::Time::getMillisecondCounterHiRes();
        if ((nowMs - lastShortcutDispatchMs) < 120.0)
            return;

        lastShortcutDispatchMs = nowMs;
        onShortcutCommand(command);
    }

    void restoreBounds()
    {
        const auto saved = juce::Rectangle<int>::fromString(appSettings.getValue(editorKey + "_bounds"));
        auto& displays = juce::Desktop::getInstance().getDisplays();
        const auto* display = saved.isEmpty() ? displays.getPrimaryDisplay() : displays.getDisplayForRect(saved);
        if (display && !display->userBounds.toNearestInt().intersects(saved))
            display = displays.getPrimaryDisplay();
        if (display == nullptr)
            return;
        const auto work = display->userBounds.toNearestInt().reduced(6, 32);
        // Preserve the plugin's negotiated size, never stale dimensions from a different DPI.
        auto target = work.withSizeKeepingCentre(getWidth(), getHeight());
        if (!saved.isEmpty() && work.intersects(saved))
            target = target.withPosition(saved.getPosition());
        setTopLeftPosition(juce::jlimit(work.getX(), juce::jmax(work.getX(),work.getRight()-getWidth()),target.getX()),
                           juce::jlimit(work.getY(), juce::jmax(work.getY(),work.getBottom()-getHeight()),target.getY()));
    }

    void saveBounds() const
    {
        if (boundsReady && !isMinimised() && !getBounds().isEmpty())
            appSettings.setValue(editorKey + "_bounds", getBounds().toString());
    }

    bool boundsReady = false;
    juce::String editorKey;
    juce::PropertiesFile& appSettings;
    std::function<void(const juce::String&)> onShortcutCommand;
    double lastShortcutDispatchMs = 0.0;
};

using EditorStateCallback = void (*)(int isOpen, void* userData);

struct AimsVstHostTransportSnapshot
{
    double sampleRate = 0.0;
    double cpuUsage = 0.0;
    double inprocessTransportPositionFrame = 0.0;
    double audioEnginePositionFrame = 0.0;
    float pluginOutputPeakLevel = 0.0f;
    float masterPeakLeft = 0.0f;
    float masterPeakRight = 0.0f;
    int inprocessTransportRunning = 0;
    int audioEngineRunning = 0;
    int audioEngineTailing = 0;
    int editorOpen = 0;
    int stateGeneration = 0;
    int audioEngineTrackCount = 0;
};

struct AimsVstHostParameterSnapshot
{
    int editorOpen = 0;
    int stateGeneration = 0;
    int parameterCount = 0;
};

struct AimsVstHostParameterSnapshotEntry
{
    char name[256] = {};
    float normalizedValue = 0.0f;
};

struct AimsVstHostTrackNoteEntry
{
    int startTick = 0;
    int endTick = 0;
    int pitch = 60;
    int velocity = 100;
    int channel = 1;
};

struct AimsVstHostTrackControllerEventEntry
{
    int tick = 0;
    int control = 0;
    int value = 0;
    int channel = 1;
};

struct AimsVstHostStringEntry
{
    char value[256] = {};
};

struct AimsVstHostPluginSnapshot
{
    int pluginLoaded = 0;
    int editorOpen = 0;
    int stateGeneration = 0;
    double sampleRate = 0.0;
    int bufferSize = 0;
    char pluginPath[1024] = {};
};

struct AimsVstHostAudioDeviceSnapshot
{
    char audioDeviceType[256] = {};
    char audioDeviceName[256] = {};
    double sampleRate = 0.0;
    int bufferSize = 0;
    int availableAudioDeviceTypeCount = 0;
    int availableAudioOutputDeviceCount = 0;
    int availableAudioSampleRateCount = 0;
    int availableAudioBufferSizeCount = 0;
};

class HostComponent final : public juce::Component,
                            private juce::Button::Listener,
                            private juce::ComboBox::Listener,
                            private juce::ChangeListener,
                            private juce::Timer,
                            private juce::AudioIODeviceCallback,
                            private juce::AudioProcessorListener
{
public:
    // The mix display borrows this queue only while the in-process host lives.
    mutagen::analysis::MixFeed analyser;
    mutagen::VelocityPreview velocityPreview;

    HostComponent(juce::PropertiesFile& settings,
                  const juce::String& startupPluginPath,
                  const juce::String& startupStatePath,
                  bool restoreLastPluginOnStartup,
                  bool shouldOpenEditorOnStartup,
                  int requestedCommandPort,
                  bool bridgeModeEnabled,
                  double startupSampleRate,
                  int startupBufferSize,
                  const juce::String& startupAudioDeviceType,
                  const juce::String& startupAudioOutputDeviceName,
                  bool offlineRenderEnabled = false)
        : appSettings(settings),
          keyboardComponent(keyboardState, juce::MidiKeyboardComponent::horizontalKeyboard),
          bridgeMode(bridgeModeEnabled),
          offlineRender(offlineRenderEnabled),
          managedStateFile(startupStatePath.isNotEmpty() ? juce::File(startupStatePath) : juce::File())
    {
        // A first use in the callback would query the environment and allocate
        // strings, even when diagnostics are disabled. Prime it before audio.
        (void) runtimeProfiler();
        formatManager.addFormat(std::make_unique<juce::VST3PluginFormat>());
        audioFormatManager.registerBasicFormats();

        addAndMakeVisible(pathLabel);
        pathLabel.setText("Plugin path", juce::dontSendNotification);
        pathLabel.setColour(juce::Label::textColourId, juce::Colours::whitesmoke);

        addAndMakeVisible(pathEditor);
        pathEditor.setText(appSettings.getValue("last_plugin_path"));

        configureButton(browseButton, "Browse...");
        configureButton(loadButton, "Load");
        configureButton(unloadButton, "Unload");
        configureButton(editorButton, "Open Editor");

        addAndMakeVisible(statusLabel);
        statusLabel.setColour(juce::Label::textColourId, juce::Colours::lightgreen);
        statusLabel.setJustificationType(juce::Justification::centredLeft);
        statusLabel.setText("Ready", juce::dontSendNotification);

        addAndMakeVisible(deviceLabel);
        deviceLabel.setColour(juce::Label::textColourId, juce::Colours::whitesmoke);

        if (!bridgeMode)
        {
            addAndMakeVisible(deviceTypeBox);
            deviceTypeBox.addListener(this);

            addAndMakeVisible(outputDeviceBox);
            outputDeviceBox.addListener(this);
        }

        addAndMakeVisible(sampleRateBox);
        sampleRateBox.addListener(this);

        addAndMakeVisible(bufferSizeBox);
        bufferSizeBox.addListener(this);

        if (!bridgeMode)
        {
            addAndMakeVisible(keyboardComponent);
            keyboardComponent.setAvailableRange(24, 96);
            keyboardComponent.setKeyWidth(18.0f);
            keyboardComponent.setLowestVisibleKey(36);
        }

        setOpaque(true);

        if (!bridgeMode)
        {
            initialiseAudio();
            restoreAudioPreferences(startupSampleRate, startupBufferSize, startupAudioDeviceType, startupAudioOutputDeviceName);
        }
        else
        {
            currentSampleRate = startupSampleRate > 0.0
                ? startupSampleRate
                : appSettings.getDoubleValue("audio_sample_rate", currentSampleRate);
            currentBlockSize = startupBufferSize > 0
                ? startupBufferSize
                : appSettings.getIntValue("audio_buffer_size", currentBlockSize);
            currentSampleRate = currentSampleRate > 0.0 ? currentSampleRate : 44100.0;
            currentBlockSize = juce::jmax(64, currentBlockSize);
        }
        updateDeviceBoxes();
        updateDeviceLabel();
        updateButtons();

        const auto startupPath = startupPluginPath.isNotEmpty()
            ? startupPluginPath
            : (restoreLastPluginOnStartup ? appSettings.getValue("last_plugin_path") : juce::String());
        if (startupPath.isNotEmpty())
        {
            loadPlugin(startupPath);
            if (pluginInstance != nullptr && managedStateFile.existsAsFile())
                loadPluginStateFromFile(managedStateFile);
            if (shouldOpenEditorOnStartup && pluginInstance != nullptr)
                openEditorWindow();
        }

        if (requestedCommandPort > 0)
        {
            commandServer = std::make_unique<HostCommandServer>(*this, requestedCommandPort);
            if (commandServer->startServer())
                statusLabel.setText("Ready  |  Command port " + juce::String(commandServer->getBoundPort()),
                                    juce::dontSendNotification);
            else
                statusLabel.setText("Ready  |  Command server failed", juce::dontSendNotification);
        }

        refreshRealtimeTransportSnapshot();
    }

    ~HostComponent() override
    {
        stopTimer();
        persistManagedState();
        commandServer.reset();
        if (audioInitialised)
        {
            deviceManager.removeChangeListener(this);
            deviceManager.removeAudioCallback(this);
            deviceManager.closeAudioDevice();
        }
        closeGraphEditorWindow();
        closeAllAudioEngineTrackEditorWindows();
        closeAllAudioEngineEffectEditorWindows();
        clearPersistentPluginGraph();
        clearAudioEngine();
        closeEditorWindow();
        unloadPlugin();
        runtimeProfiler().dump("native_host_profile");
    }

    void paint(juce::Graphics& g) override
    {
        g.fillAll(juce::Colour::fromRGB(18, 20, 25));
        g.setColour(juce::Colour::fromRGB(42, 46, 56));
        g.drawRoundedRectangle(getLocalBounds().toFloat().reduced(6.0f), 10.0f, 1.0f);
    }

    void resized() override
    {
        auto area = getLocalBounds().reduced(14);

        auto pathRow = area.removeFromTop(34);
        pathLabel.setBounds(pathRow.removeFromLeft(86));
        browseButton.setBounds(pathRow.removeFromRight(92));
        loadButton.setBounds(pathRow.removeFromRight(78).reduced(4, 0));
        pathEditor.setBounds(pathRow.reduced(4, 0));

        area.removeFromTop(8);

        auto deviceRow = area.removeFromTop(34);
        if (!bridgeMode)
        {
            deviceTypeBox.setBounds(deviceRow.removeFromLeft(210));
            deviceRow.removeFromLeft(8);
            outputDeviceBox.setBounds(deviceRow.removeFromLeft(250));
            deviceRow.removeFromLeft(8);
            sampleRateBox.setBounds(deviceRow.removeFromLeft(140));
            deviceRow.removeFromLeft(8);
            bufferSizeBox.setBounds(deviceRow.removeFromLeft(140));
            deviceRow.removeFromLeft(8);
            editorButton.setBounds(deviceRow.removeFromLeft(120));
            deviceRow.removeFromLeft(8);
            unloadButton.setBounds(deviceRow.removeFromLeft(90));

            area.removeFromTop(8);
            deviceLabel.setBounds(area.removeFromTop(24));
        }
        else
        {
            deviceLabel.setBounds(deviceRow.removeFromLeft(300));
            deviceRow.removeFromLeft(8);
            sampleRateBox.setBounds(deviceRow.removeFromLeft(140));
            deviceRow.removeFromLeft(8);
            bufferSizeBox.setBounds(deviceRow.removeFromLeft(140));
            deviceRow.removeFromLeft(8);
            editorButton.setBounds(deviceRow.removeFromLeft(120));
            deviceRow.removeFromLeft(8);
            unloadButton.setBounds(deviceRow.removeFromLeft(90));
        }

        area.removeFromTop(8);
        statusLabel.setBounds(area.removeFromTop(24));
        if (!bridgeMode)
        {
            area.removeFromTop(10);
            keyboardComponent.setBounds(area.removeFromTop(120));
        }
    }

    juce::String handleRemoteCommandLine(const juce::String& line)
    {
        const auto request = juce::JSON::parse(line);
        if (request.isVoid())
            return juce::JSON::toString(makeResponse(false, "Invalid JSON command"), true);

        // Performance-critical commands (render_audio, schedule_midi, status,
        // ping) are safe to run directly on the calling thread because they
        // use their own locks (pluginLock, scheduledMidiLock).  Dispatching
        // them through MessageManager::callSync adds ~15-18 ms of thread
        // synchronisation overhead per call on Windows, which is far too
        // slow for realtime audio rendering.
        auto* requestObject = request.getDynamicObject();
        if (requestObject != nullptr)
        {
            const auto command = requestObject->getProperty("command")
                                     .toString().trim().toLowerCase();
        if (command == "render_audio" || command == "render_plugin_graph"
            || command == "schedule_midi"
            || command == "schedule_graph_midi"
            || command == "status" || command == "ping"
            || command == "editor_state"
            || command == "note_on" || command == "note_off"
            || command == "all_notes_off" || command == "panic"
            || command == "set_shortcut_callback"
                || command == "start_graph_transport"
                || command == "stop_graph_transport"
                || command == "set_graph_slot_mix"
                || command == "set_graph_transport_state"
                || command == "set_graph_slot_parameters"
                || command == "load_graph_slot_state"
                || command == "queue_audio" || command == "clear_audio_queue"
                || command == "start_audio_stream"
                || command == "set_audio_engine_transport"
                || command == "set_audio_engine_track_parameters"
                || command == "set_audio_engine_track_state"
                || command == "seek_audio_engine"
                || command == "set_transport_notes"
                || command == "start_inprocess_transport"
                || command == "stop_inprocess_transport")
            {
                const auto result = handleRemoteCommand(request);
                return juce::JSON::toString(result, true);
            }
        }

        // All other commands (load_plugin, open_editor, etc.) touch GUI
        // state and must run on the message thread.
        const auto result = juce::MessageManager::callSync([this, request]() mutable
        {
            return handleRemoteCommand(request);
        });

        if (!result.has_value())
            return juce::JSON::toString(makeResponse(false, "Failed to dispatch command to message thread"), true);

        // Use compact (single-line) JSON so newlines can be used as message
        // delimiters for the persistent TCP connection protocol.
        return juce::JSON::toString(*result, true);
    }

    int getActiveCommandPort() const noexcept
    {
        return commandServer != nullptr ? commandServer->getBoundPort() : 0;
    }

    void setEditorStateCallback(EditorStateCallback callback, void* userData)
    {
        editorStateCallback = callback;
        editorStateUserData = userData;
        notifyEditorStateChanged(editorWindow != nullptr && editorWindow->isVisible());
    }

    juce::Result getTransportSnapshot(AimsVstHostTransportSnapshot& snapshot,
                                      float* trackPeakLevels,
                                      int trackPeakLevelCapacity) const
    {
        const ScopedProfileSample profileSample(HostProfileSection::transportSnapshot);
        snapshot = {};

        snapshot.sampleRate = transportSnapshotSampleRate.load(std::memory_order_acquire);
        snapshot.cpuUsage = transportSnapshotCpuUsage.load(std::memory_order_acquire);
        snapshot.inprocessTransportRunning = transportSnapshotInProcessRunning.load(std::memory_order_acquire);
        snapshot.inprocessTransportPositionFrame = transportSnapshotInProcessPositionFrame.load(std::memory_order_acquire);
        snapshot.audioEngineRunning = transportSnapshotAudioEngineRunning.load(std::memory_order_acquire);
        snapshot.audioEngineTailing = transportSnapshotAudioEngineTailing.load(std::memory_order_acquire);
        snapshot.audioEnginePositionFrame = transportSnapshotAudioEnginePositionFrame.load(std::memory_order_acquire);
        snapshot.pluginOutputPeakLevel = juce::jlimit(0.0f, 1.0f,
                                                      transportSnapshotPluginOutputPeakLevel.load(std::memory_order_acquire));
        snapshot.masterPeakLeft = juce::jlimit(0.0f, 1.0f,
                                               transportSnapshotMasterPeakLeft.load(std::memory_order_acquire));
        snapshot.masterPeakRight = juce::jlimit(0.0f, 1.0f,
                                                transportSnapshotMasterPeakRight.load(std::memory_order_acquire));
        snapshot.editorOpen = transportSnapshotEditorOpen.load(std::memory_order_acquire);
        snapshot.stateGeneration = pluginStateGeneration.load(std::memory_order_relaxed);
        snapshot.audioEngineTrackCount = audioEngineTrackCount.load(std::memory_order_acquire);

        if (trackPeakLevels != nullptr && trackPeakLevelCapacity > 0)
        {
            const juce::SpinLock::ScopedLockType peakLock(transportSnapshotTrackPeaksLock);
            const auto count = juce::jmin(trackPeakLevelCapacity, static_cast<int>(transportSnapshotTrackPeaks.size()));
            for (int index = 0; index < count; ++index)
                trackPeakLevels[index] = juce::jlimit(0.0f, 1.0f, transportSnapshotTrackPeaks[static_cast<size_t>(index)]);
        }

        return juce::Result::ok();
    }

    juce::Result getParameterSnapshot(AimsVstHostParameterSnapshot& snapshot,
                                      AimsVstHostParameterSnapshotEntry* parameterEntries,
                                      int parameterEntryCapacity) const
    {
        const ScopedProfileSample profileSample(HostProfileSection::parameterSnapshot);
        snapshot = {};

        const auto lockStartMicros = runtimeProfiler().isEnabled() ? profileNowMicroseconds() : 0;
        const juce::ScopedLock lock(pluginLock);
        if (lockStartMicros > 0)
            runtimeProfiler().addSample(HostProfileSection::parameterSnapshotLockWait,
                                        profileNowMicroseconds() - lockStartMicros);
        snapshot.editorOpen = (editorWindow != nullptr && editorWindow->isVisible()) ? 1 : 0;
        snapshot.stateGeneration = pluginStateGeneration.load(std::memory_order_relaxed);

        if (pluginInstance == nullptr || parameterEntries == nullptr || parameterEntryCapacity <= 0)
            return juce::Result::ok();

        auto pluginParameters = pluginInstance->getParameters();
        const auto count = juce::jmin(parameterEntryCapacity, pluginParameters.size());
        for (int index = 0; index < count; ++index)
        {
            auto* parameter = pluginParameters[index];
            if (parameter == nullptr)
                continue;

            auto parameterName = parameter->getName(256).trim();
            if (parameterName.isEmpty())
                parameterName = "Param " + juce::String(index + 1);

            std::memset(parameterEntries[index].name, 0, sizeof(parameterEntries[index].name));
            parameterName.copyToUTF8(parameterEntries[index].name,
                                     static_cast<int>(sizeof(parameterEntries[index].name)));
            parameterEntries[index].normalizedValue = juce::jlimit(0.0f, 1.0f, parameter->getValue());
            snapshot.parameterCount = index + 1;
        }

        return juce::Result::ok();
    }

    juce::Result getPluginSnapshot(AimsVstHostPluginSnapshot& snapshot) const
    {
        const ScopedProfileSample profileSample(HostProfileSection::pluginSnapshot);
        snapshot = {};

        const auto lockStartMicros = runtimeProfiler().isEnabled() ? profileNowMicroseconds() : 0;
        const juce::ScopedLock lock(pluginLock);
        if (lockStartMicros > 0)
            runtimeProfiler().addSample(HostProfileSection::pluginSnapshotLockWait,
                                        profileNowMicroseconds() - lockStartMicros);
        snapshot.pluginLoaded = pluginInstance != nullptr ? 1 : 0;
        snapshot.editorOpen = (editorWindow != nullptr && editorWindow->isVisible()) ? 1 : 0;
        snapshot.stateGeneration = pluginStateGeneration.load(std::memory_order_relaxed);
        snapshot.sampleRate = currentSampleRate;
        snapshot.bufferSize = currentBlockSize;
        if (loadedPluginPath.isNotEmpty())
            loadedPluginPath.copyToUTF8(snapshot.pluginPath, static_cast<int>(sizeof(snapshot.pluginPath)));

        return juce::Result::ok();
    }

    juce::Result getAudioDeviceSnapshot(AimsVstHostAudioDeviceSnapshot& snapshot,
                                        AimsVstHostStringEntry* availableDeviceTypes,
                                        int availableDeviceTypeCapacity,
                                        AimsVstHostStringEntry* availableOutputDevices,
                                        int availableOutputDeviceCapacity,
                                        double* availableSampleRates,
                                        int availableSampleRateCapacity,
                                        int* availableBufferSizes,
                                        int availableBufferSizeCapacity) const
    {
        snapshot = {};

        juce::String audioDeviceType;
        juce::String audioDeviceName;
        juce::StringArray deviceTypes;
        juce::StringArray outputDevices;
        juce::Array<juce::var> sampleRates;
        juce::Array<juce::var> bufferSizes;

        {
            const juce::ScopedLock lock(statusSnapshotLock);
            audioDeviceType = cachedAudioDeviceType;
            audioDeviceName = cachedAudioDeviceName;
            deviceTypes = cachedAvailableAudioDeviceTypes;
            outputDevices = cachedAvailableAudioOutputDevices;
            sampleRates = cachedAvailableAudioSampleRates;
            bufferSizes = cachedAvailableAudioBufferSizes;
        }

        audioDeviceType.copyToUTF8(snapshot.audioDeviceType, static_cast<int>(sizeof(snapshot.audioDeviceType)));
        audioDeviceName.copyToUTF8(snapshot.audioDeviceName, static_cast<int>(sizeof(snapshot.audioDeviceName)));
        snapshot.sampleRate = currentSampleRate;
        snapshot.bufferSize = currentBlockSize;

        if (availableDeviceTypes != nullptr && availableDeviceTypeCapacity > 0)
        {
            const auto count = juce::jmin(availableDeviceTypeCapacity, deviceTypes.size());
            for (int index = 0; index < count; ++index)
            {
                std::memset(availableDeviceTypes[index].value, 0, sizeof(availableDeviceTypes[index].value));
                deviceTypes[index].copyToUTF8(availableDeviceTypes[index].value,
                                              static_cast<int>(sizeof(availableDeviceTypes[index].value)));
            }
            snapshot.availableAudioDeviceTypeCount = count;
        }

        if (availableOutputDevices != nullptr && availableOutputDeviceCapacity > 0)
        {
            const auto count = juce::jmin(availableOutputDeviceCapacity, outputDevices.size());
            for (int index = 0; index < count; ++index)
            {
                std::memset(availableOutputDevices[index].value, 0, sizeof(availableOutputDevices[index].value));
                outputDevices[index].copyToUTF8(availableOutputDevices[index].value,
                                                static_cast<int>(sizeof(availableOutputDevices[index].value)));
            }
            snapshot.availableAudioOutputDeviceCount = count;
        }

        if (availableSampleRates != nullptr && availableSampleRateCapacity > 0)
        {
            const auto count = juce::jmin(availableSampleRateCapacity, sampleRates.size());
            for (int index = 0; index < count; ++index)
                availableSampleRates[index] = static_cast<double>(sampleRates.getReference(index));
            snapshot.availableAudioSampleRateCount = count;
        }

        if (availableBufferSizes != nullptr && availableBufferSizeCapacity > 0)
        {
            const auto count = juce::jmin(availableBufferSizeCapacity, bufferSizes.size());
            for (int index = 0; index < count; ++index)
                availableBufferSizes[index] = static_cast<int>(bufferSizes.getReference(index));
            snapshot.availableAudioBufferSizeCount = count;
        }

        return juce::Result::ok();
    }

    juce::Result noteOn(int note, int channel, float velocity)
    {
        enqueueMidiMessage(juce::MidiMessage::noteOn(clampMidiChannel(channel),
                                                     clampMidiNote(note),
                                                     clampMidiVelocity(velocity)));
        return juce::Result::ok();
    }

    juce::Result noteOff(int note, int channel, float velocity)
    {
        enqueueMidiMessage(juce::MidiMessage::noteOff(clampMidiChannel(channel),
                                                      clampMidiNote(note),
                                                      clampMidiVelocity(velocity)));
        return juce::Result::ok();
    }

    juce::Result allNotesOff(int channel)
    {
        clearScheduledMidiEvents(channel);
        enqueuePanicMessages(channel);
        return juce::Result::ok();
    }

    juce::Result loadPluginDirect(const juce::String& pluginPath)
    {
        loadPlugin(pluginPath);
        if (pluginInstance != nullptr)
            return juce::Result::ok();

        const auto error = statusLabel.getText().trim();
        return juce::Result::fail(error.isNotEmpty() ? error : "Could not load plugin.");
    }

    juce::Result loadPluginStateDirect(const juce::String& statePath)
    {
        if (pluginInstance == nullptr)
            return juce::Result::fail("No plugin loaded");

        const auto stateFile = juce::File(statePath);
        if (!stateFile.existsAsFile())
            return juce::Result::fail("State file not found");

        if (loadPluginStateFromFile(stateFile))
            return juce::Result::ok();

        return juce::Result::fail("Could not load plugin state");
    }

    juce::Result savePluginStateDirect(const juce::String& statePath)
    {
        if (pluginInstance == nullptr)
            return juce::Result::fail("No plugin loaded");

        const auto stateFile = juce::File(statePath);
        if (savePluginStateToFile(stateFile))
            return juce::Result::ok();

        return juce::Result::fail("Could not save plugin state");
    }

    juce::Result openEditorDirect()
    {
        if (pluginInstance == nullptr)
            return juce::Result::fail("No plugin loaded");

        openEditorWindow();
        if (editorWindow != nullptr && editorWindow->isVisible())
            return juce::Result::ok();

        return juce::Result::fail("Could not open plugin editor");
    }

    juce::Result closeEditorDirect()
    {
        closeEditorWindow();
        return juce::Result::ok();
    }

    juce::Result openAudioEngineTrackEditorDirect(int trackIndex)
    {
        return openAudioEngineTrackEditorWindow(trackIndex);
    }

    juce::Result closeAudioEngineTrackEditorDirect(int trackIndex)
    {
        closeAudioEngineTrackEditorWindow(trackIndex);
        return juce::Result::ok();
    }

    juce::Result queryAudioEngineTrackEditorOpenDirect(int trackIndex, bool& isOpen) const
    {
        return queryAudioEngineTrackEditorOpen(trackIndex, isOpen);
    }

    juce::Result getAudioEngineTrackParameterSnapshotDirect(int trackIndex,
                                                            AimsVstHostParameterSnapshot& snapshot,
                                                            AimsVstHostParameterSnapshotEntry* parameterEntries,
                                                            int parameterEntryCapacity) const
    {
        return getAudioEngineTrackParameterSnapshot(trackIndex, snapshot, parameterEntries, parameterEntryCapacity);
    }

    // A project stores JUCE's entire VST3 component/controller pair. Third-party
    // patches often contain wavetables and routing absent from the parameter list.
    static constexpr int maxInstrumentSnapshot = 32 * 1024 * 1024;
    static bool isInstrumentSnapshot(const void* bytes, int size)
    {
        if (size <= 8 || size > maxInstrumentSnapshot)
            return false;
        auto state = juce::AudioProcessor::getXmlFromBinary(bytes, size);
        return state && state->hasTagName("VST3PluginState")
            && (state->getChildByName("IComponent") || state->getChildByName("IEditController"));
    }

    // Run on the editor thread. Only the short ownership swap touches the
    // callback lock. Keep the instrument, MIDI, automation and other chains
    // playing, including the delay lines of inserts that have not changed.
    bool editInserts(int trackIndex, int trackCount, const juce::var& payload, bool bypass)
    {
        if (!juce::MessageManager::getInstance()->isThisTheMessageThread()) return false;
        const juce::ScopedLock builder(graphBuilderLock);
        const auto* rows = payload.getArray();
        if (!rows || trackCount != (int)audioEngine.tracks.size() || trackIndex < -1 || trackIndex >= trackCount)
            return false;
        auto* track = trackIndex >= 0 ? &audioEngine.tracks[size_t(trackIndex)] : nullptr;
        auto& chain = track ? track->fxChain : audioEngine.masterFxChain;
        auto& signature = track ? track->fxChainSignature : audioEngine.masterFxChainSignature;
        auto nextSignature = graphEffectChainPayloadSignature(payload);
        if (nextSignature == signature && rows->size() == int(chain.size()))
        {
            const juce::ScopedLock lock(pluginLock);
            updateAudioEngineEffectBypassStates(chain, payload);
            if (track) track->fxBypassed = bypass;
            return true;
        }

        std::vector<AudioEngineTrack::EffectSlot> next(size_t(rows->size()));
        std::vector<int> reused(next.size(), -1);
        std::vector<bool> taken(chain.size());
        int channels = audioEngine.effectChannels;
        for (int i=0; i<rows->size(); ++i)
        {
            const auto& row = rows->getReference(i);
            const auto path = normaliseVst3PathForSettings(row["plugin_path"].toString().trim());
            const auto state = row["state_path"].toString().trim();
            const auto parameters = parameterPayloadSignature(row["parameters"]);
            if (path.isEmpty()) return false;
            // Prefer the same slot in a chain containing repeated instances.
            auto matches = [&](size_t j)
            {
                return j < chain.size() && !taken[j] && chain[j].plugin &&
                       chain[j].pluginPath == path && chain[j].statePath == state &&
                       chain[j].parameterSignature == parameters;
            };
            size_t j = size_t(i);
            if (!matches(j))
                for (j=0; j<chain.size() && !matches(j); ++j) {}
            if (j < chain.size())
            {
                taken[j] = true;
                reused[size_t(i)] = int(j);
                continue;
            }

            auto& slot = next[size_t(i)];
            juce::String error;
            slot.plugin = createPreparedGraphPluginInstance(path, state, row["parameters"], error);
            if (!slot.plugin) return false;
            slot.pluginPath = path;
            slot.statePath = state;
            slot.parameterSignature = parameters;
            slot.name = row["name"].toString().trim();
            if (slot.name.isEmpty()) slot.name = juce::File(path).getFileNameWithoutExtension();
            slot.plugin->setPlayHead(&enginePlayHead);
            mutagen::grid::attach(*slot.plugin, effectClock);
            channels = juce::jmax(channels,slot.plugin->getTotalNumInputChannels(),slot.plugin->getTotalNumOutputChannels());
        }
        juce::AudioBuffer<float> scratch;
        if (channels > audioEngine.effectChannels)
            scratch.setSize(channels, juce::jmax(1,currentBlockSize));
        // Each editor's callbacks address a particular slot. Only detach
        // editors whose slot is disappearing or changing identity.
        detachEffectEditors([&](const auto& entry)
        {
            if (track ? entry.isMaster || entry.trackIndex != trackIndex : !entry.isMaster) return false;
            const int i = entry.effectIndex;
            return !juce::isPositiveAndBelow(i,int(reused.size())) || reused[size_t(i)] != i;
        });
        {
            const juce::ScopedLock lock(pluginLock);
            for (size_t i=0; i<reused.size(); ++i)
                if (reused[i] >= 0) next[i] = std::move(chain[size_t(reused[i])]);
            chain.swap(next);
            signature.swapWith(nextSignature);
            updateAudioEngineEffectBypassStates(chain, payload);
            if (track) track->fxBypassed = bypass;
            if (channels > audioEngine.effectChannels)
            {
                std::swap(scratch,audioEngine.effectScratch);
                audioEngine.effectChannels = channels;
            }
        }
        for (auto& retired : next) releaseAudioEngineEffectSlot(retired);
        return true;
    }

    bool collectInsertEdits(juce::Array<juce::var>& changes, bool detach)
    {
        if (!juce::MessageManager::getInstance()->isThisTheMessageThread()) return false;
        bool watching = false;
        const auto read = [&](auto& slot, int track, int index, const juce::String& bus)
        {
            if (slot.edits.controls.empty() || !slot.plugin) return false;
            auto next = slot.edits.changes(*slot.plugin);
            if (detach || findAudioEngineEffectEditorWindow(track == -1, track >= 0 ? track : -1, index, bus) == nullptr)
                slot.edits.controls.clear();
            else
                watching = true;
            if (!next.isObject()) return false;
            slot.parameterSignature = parameterPayloadSignature(next);
            auto* item = new juce::DynamicObject();
            item->setProperty("track", track);
            item->setProperty("index", index);
            item->setProperty("bus", bus);
            item->setProperty("path", slot.pluginPath);
            item->setProperty("settings", next);
            changes.add(juce::var(item));
            return true;
        };
        const auto chain = [&](auto& slots, int track, juce::String& signature)
        {
            bool dirty = false;
            for (int i=0; i<(int)slots.size(); ++i)
                dirty |= read(slots[(size_t)i], track, i, {});
            if (!dirty) return;
            // Match graphEffectChainPayloadSignature. The live plug-in has
            // these values already. Keep its window and tails on the next edit.
            juce::StringArray entries;
            for (const auto& slot : slots)
                entries.add(slot.pluginPath + "|" + slot.statePath + "|" + slot.parameterSignature);
            signature = entries.joinIntoString(">");
        };
        for (int i=0; i<(int)audioEngine.tracks.size(); ++i)
        {
            auto& track = audioEngine.tracks[(size_t)i];
            chain(track.fxChain, i, track.fxChainSignature);
        }
        chain(audioEngine.masterFxChain, -1, audioEngine.masterFxChainSignature);
        for (auto& bus : audioEngine.sharedFxBuses)
            read(bus, -2, 0, bus.id);
        if (detach) detachEffectEditors([](const auto&) { return true; });
        return watching;
    }

    bool captureInstrumentState(int index, juce::MemoryBlock& result)
    {
        // Editor and project operations are serialized on the message thread.
        if (!juce::MessageManager::getInstance()->isThisTheMessageThread()
            || !juce::isPositiveAndBelow(index, static_cast<int>(audioEngine.tracks.size())))
            return false;
        auto& track = audioEngine.tracks[static_cast<size_t>(index)];
        if (!track.plugin)
            return false;
        track.plugin->getStateInformation(result);
        return result.getSize() <= maxInstrumentSnapshot
            && isInstrumentSnapshot(result.getData(), static_cast<int>(result.getSize()));
    }

    juce::Result saveAudioEngineTrackPluginStateDirect(int trackIndex, const juce::String& statePath)
    {
        return saveAudioEngineTrackPluginStateToFile(trackIndex, juce::File(statePath));
    }

    bool expressionDirect(int index, int channel, int control, int value)
    {
        juce::ScopedLock lock(pluginLock);
        if (!juce::isPositiveAndBelow(index, static_cast<int>(audioEngine.tracks.size())))
            return false;
        auto& track = audioEngine.tracks[static_cast<size_t>(index)];
        if (track.kind != AudioEngineTrackKind::instrument || !track.plugin)
            return false;
        const auto ch = clampMidiChannel(channel);
        if (control == -1)
            track.livePreviewMessages.addEvent(juce::MidiMessage::pitchWheel(ch, juce::jlimit(0, 16383, value)), 0);
        else if (control == 1 || control == 121)
            track.livePreviewMessages.addEvent(juce::MidiMessage::controllerEvent(ch, control, juce::jlimit(0, 127, value)), 0);
        else
            return false;
        return true;
    }

    juce::Result noteOnAudioEngineTrackDirect(int trackIndex, int note, int channel, float velocity)
    {
        return noteOnAudioEngineTrack(trackIndex, note, channel, velocity);
    }

    juce::Result noteOffAudioEngineTrackDirect(int trackIndex, int note, int channel, float velocity)
    {
        return noteOffAudioEngineTrack(trackIndex, note, channel, velocity);
    }

    juce::Result allNotesOffAudioEngineTrackDirect(int trackIndex, int channel)
    {
        return allNotesOffAudioEngineTrack(trackIndex, channel);
    }

    // Single UI producer, single audio consumer. The UI owns all allocations.
    // Swap whole curves between buffers without reclaiming audio-thread storage.
    std::array<PerformanceMap,3> timingSlots;
    std::atomic<int> timingMiddle { 2 };
    int timingWrite = 1, timingRead = 0;
    void setTiming(const PerformanceMap& map)
    {
        timingSlots[(size_t) timingWrite] = map;
        timingWrite = timingMiddle.exchange(timingWrite | 4, std::memory_order_acq_rel) & 3;
    }

    int audioEngineMasterLatencySamplesDirect() const
    {
        if (audioEngine.masterFxBypassed) return 0;
        int samples = 0;
        for (const auto& slot : audioEngine.masterFxChain)
            if (!slot.bypassed && slot.plugin != nullptr)
                samples += juce::jlimit(0, 1920000, slot.plugin->getLatencySamples());
        return juce::jlimit(0, 1920000, samples);
    }

    juce::Result setAudioEngineStateDirect(const juce::String& tracksJson,
                                           double bpm,
                                           int ticksPerBeat,
                                           bool loopEnabled,
                                           int64_t loopStartTick,
                                           int64_t loopEndTick,
                                           bool metronomeEnabled,
                                           bool preserveTransport)
    {
        const auto payload = juce::JSON::parse(tracksJson);
        if (payload.isVoid())
            return juce::Result::fail("Invalid audio engine track payload");

        auto tracksVar = payload;
        auto masterVolume = 1.0f;
        juce::var sharedFxBusesVar(juce::Array<juce::var>{});
        juce::var masterFxChainVar(juce::Array<juce::var>{});
        bool masterFxBypassed = false;
        if (auto* payloadObject = payload.getDynamicObject())
        {
            tracksVar = payloadObject->getProperty("tracks");
            masterVolume = payloadObject->hasProperty("master_volume")
                ? static_cast<float>(static_cast<double>(payloadObject->getProperty("master_volume")))
                : 1.0f;
            sharedFxBusesVar = payloadObject->getProperty("shared_fx_buses");
            masterFxChainVar = payloadObject->getProperty("master_fx_chain");
            masterFxBypassed = payloadObject->hasProperty("master_fx_bypassed")
                && static_cast<bool>(payloadObject->getProperty("master_fx_bypassed"));
        }

        juce::Array<juce::var> trackErrors;
        juce::String error;
        {
            if (!configureAudioEngine(tracksVar,
                                      sharedFxBusesVar,
                                      masterVolume,
                                      masterFxChainVar,
                                      masterFxBypassed,
                                      bpm,
                                      ticksPerBeat,
                                      loopEnabled,
                                      loopStartTick,
                                      loopEndTick,
                                      metronomeEnabled,
                                      preserveTransport,
                                      trackErrors,
                                      error, payload["mix_dynamics"]))
            {
                if (error.isNotEmpty())
                    return juce::Result::fail(error);

                if (!trackErrors.isEmpty())
                {
                    if (auto* firstError = trackErrors.getReference(0).getDynamicObject())
                    {
                        const auto message = firstError->getProperty("message").toString().trim();
                        if (message.isNotEmpty())
                            return juce::Result::fail(message);
                    }
                }

                return juce::Result::fail("Could not configure audio engine");
            }
            if (bridgeMode && !trackErrors.isEmpty())
                return juce::Result::fail("Offline track setup failed " + juce::JSON::toString(juce::var(trackErrors), true));
        }

        return juce::Result::ok();
    }

    bool shouldDeferAudioEngineTransportMutation() const
    {
        return transportSnapshotAudioEngineRunning.load(std::memory_order_acquire) != 0
            || transportSnapshotAudioEngineTailing.load(std::memory_order_acquire) != 0;
    }

    void applyAudioEngineTransportUpdateLocked(double bpm,
                                               int ticksPerBeat,
                                               bool loopEnabled,
                                               int64_t loopStartTick,
                                               int64_t loopEndTick,
                                               bool metronomeEnabled)
    {
        const auto sampleRate = juce::jmax(1.0, currentSampleRate);
        const auto preservedTick = audioEngine.frameToTickDouble(audioEngine.positionFrame, sampleRate);
        const bool tempoChanged = audioEngine.bpm != bpm || audioEngine.ticksPerBeat != ticksPerBeat;

        audioEngine.bpm = juce::jmax(1.0, bpm);
        audioEngine.ticksPerBeat = juce::jmax(1, ticksPerBeat);
        audioEngine.loopEnabled = loopEnabled;
        audioEngine.loopStartTick = loopStartTick;
        audioEngine.loopEndTick = loopEndTick;
        audioEngine.metronomeEnabled = metronomeEnabled;

        // Click buffers depend on the device rate only. Never rebuild on the callback.
        // Never round the playhead to an integer tick for a loop/click edit.
        auto targetFrame = audioEngine.positionFrame;
        if (tempoChanged)
        {
            const double seconds = audioEngine.timing.active()
                ? audioEngine.timing.seconds(preservedTick, audioEngine.bpm)
                : preservedTick * 60.0 / (audioEngine.bpm * audioEngine.ticksPerBeat);
            targetFrame = static_cast<int64_t>(std::llround(seconds * sampleRate));
        }
        const auto loopStartFrame = audioEngine.tickToFrame(audioEngine.loopStartTick, sampleRate);
        const auto loopEndFrame = audioEngine.tickToFrame(audioEngine.loopEndTick, sampleRate);
        bool clampedIntoLoop = false;
        if (audioEngine.loopEnabled && loopEndFrame > loopStartFrame
            && (targetFrame < loopStartFrame || targetFrame >= loopEndFrame))
        {
            targetFrame = loopStartFrame;
            clampedIntoLoop = true;
        }

        audioEngine.positionFrame = juce::jmax<int64_t>(0, targetFrame);
        if (clampedIntoLoop) clearAudioEngineTailState();
        if (audioEngine.running && clampedIntoLoop)
            markAudioEngineSoftSeekPendingLocked();
    }

    void markAudioEngineSoftSeekPendingLocked()
    {
        for (auto& track : audioEngine.tracks)
        {
            if (track.kind != AudioEngineTrackKind::instrument)
                continue;

            track.transportSeekFlushPending = true;
            track.livePreviewMessages.clear();
            track.livePreviewActiveNotes = 0;
            track.livePreviewTailActive = false;
            track.livePreviewTailSilentBlocks = 0;
        }
        audioEngine.bootstrapPending = true;
    }

    void applyAudioEngineSeekLocked(int64_t startTick)
    {
        if (currentSampleRate <= 0.0 || currentBlockSize <= 0)
            return;

        auto targetFrame = audioEngine.tickToFrame(startTick, currentSampleRate);
        const auto loopStartFrame = audioEngine.tickToFrame(audioEngine.loopStartTick, currentSampleRate);
        const auto loopEndFrame = audioEngine.tickToFrame(audioEngine.loopEndTick, currentSampleRate);
        if (audioEngine.loopEnabled && loopEndFrame > loopStartFrame
            && (targetFrame < loopStartFrame || targetFrame >= loopEndFrame))
        {
            targetFrame = loopStartFrame;
        }

        audioEngine.positionFrame = juce::jmax<int64_t>(0, targetFrame);
        clearAudioEngineTailState();
        if (audioEngine.running)
            markAudioEngineSoftSeekPendingLocked();
    }

    void queueAudioEngineTransportUpdate(double bpm,
                                         int ticksPerBeat,
                                         bool loopEnabled,
                                         int64_t loopStartTick,
                                         int64_t loopEndTick,
                                         bool metronomeEnabled)
    {
        pendingAudioEngineTransportBpm.store(juce::jmax(1.0, bpm), std::memory_order_release);
        pendingAudioEngineTransportTicksPerBeat.store(juce::jmax(1, ticksPerBeat), std::memory_order_release);
        pendingAudioEngineTransportLoopEnabled.store(loopEnabled ? 1 : 0, std::memory_order_release);
        pendingAudioEngineTransportLoopStartTick.store(loopStartTick, std::memory_order_release);
        pendingAudioEngineTransportLoopEndTick.store(loopEndTick, std::memory_order_release);
        pendingAudioEngineTransportMetronomeEnabled.store(metronomeEnabled ? 1 : 0, std::memory_order_release);
        pendingAudioEngineTransportRevision.fetch_add(1, std::memory_order_acq_rel);
    }

    void markAudioEngineTransportUpdateAppliedLocked(double bpm,
                                                     int ticksPerBeat,
                                                     bool loopEnabled,
                                                     int64_t loopStartTick,
                                                     int64_t loopEndTick,
                                                     bool metronomeEnabled)
    {
        pendingAudioEngineTransportBpm.store(juce::jmax(1.0, bpm), std::memory_order_release);
        pendingAudioEngineTransportTicksPerBeat.store(juce::jmax(1, ticksPerBeat), std::memory_order_release);
        pendingAudioEngineTransportLoopEnabled.store(loopEnabled ? 1 : 0, std::memory_order_release);
        pendingAudioEngineTransportLoopStartTick.store(loopStartTick, std::memory_order_release);
        pendingAudioEngineTransportLoopEndTick.store(loopEndTick, std::memory_order_release);
        pendingAudioEngineTransportMetronomeEnabled.store(metronomeEnabled ? 1 : 0, std::memory_order_release);
        appliedAudioEngineTransportRevision = pendingAudioEngineTransportRevision.fetch_add(1, std::memory_order_acq_rel) + 1;
    }

    void queueAudioEngineSeek(int64_t startTick)
    {
        pendingAudioEngineSeekTick.store(juce::jmax<int64_t>(0, startTick), std::memory_order_release);
        pendingAudioEngineSeekRevision.fetch_add(1, std::memory_order_acq_rel);
    }

    void markAudioEngineSeekAppliedLocked(int64_t startTick)
    {
        pendingAudioEngineSeekTick.store(juce::jmax<int64_t>(0, startTick), std::memory_order_release);
        appliedAudioEngineSeekRevision = pendingAudioEngineSeekRevision.fetch_add(1, std::memory_order_acq_rel) + 1;
    }

    void applyPendingAudioEngineTransportMutationsLocked()
    {
        if (timingMiddle.load(std::memory_order_acquire) & 4)
        {
            timingRead = timingMiddle.exchange(timingRead, std::memory_order_acq_rel) & 3;
            const auto sr = juce::jmax(1., currentSampleRate);
            const auto tick = audioEngine.frameToTickDouble(audioEngine.positionFrame,sr);
            std::swap(audioEngine.timing, timingSlots[(size_t) timingRead]);
            audioEngine.positionFrame = (int64_t) std::llround(audioEngine.timing.seconds(tick,audioEngine.bpm)*sr);
        }
        const auto transportRevision = pendingAudioEngineTransportRevision.load(std::memory_order_acquire);
        if (transportRevision != appliedAudioEngineTransportRevision)
        {
            applyAudioEngineTransportUpdateLocked(pendingAudioEngineTransportBpm.load(std::memory_order_acquire),
                                                  pendingAudioEngineTransportTicksPerBeat.load(std::memory_order_acquire),
                                                  pendingAudioEngineTransportLoopEnabled.load(std::memory_order_acquire) != 0,
                                                  pendingAudioEngineTransportLoopStartTick.load(std::memory_order_acquire),
                                                  pendingAudioEngineTransportLoopEndTick.load(std::memory_order_acquire),
                                                  pendingAudioEngineTransportMetronomeEnabled.load(std::memory_order_acquire) != 0);
            appliedAudioEngineTransportRevision = transportRevision;
        }

        const auto seekRevision = pendingAudioEngineSeekRevision.load(std::memory_order_acquire);
        if (seekRevision != appliedAudioEngineSeekRevision)
        {
            applyAudioEngineSeekLocked(pendingAudioEngineSeekTick.load(std::memory_order_acquire));
            appliedAudioEngineSeekRevision = seekRevision;
        }
    }

    juce::Result updateAudioEngineTransportDirect(double bpm,
                                                  int ticksPerBeat,
                                                  bool loopEnabled,
                                                  int64_t loopStartTick,
                                                  int64_t loopEndTick,
                                                  bool metronomeEnabled)
    {
        if (shouldDeferAudioEngineTransportMutation())
        {
            queueAudioEngineTransportUpdate(bpm, ticksPerBeat, loopEnabled, loopStartTick, loopEndTick, metronomeEnabled);
            return juce::Result::ok();
        }

        const juce::ScopedLock lock(pluginLock);
        applyAudioEngineTransportUpdateLocked(bpm, ticksPerBeat, loopEnabled, loopStartTick, loopEndTick, metronomeEnabled);
        markAudioEngineTransportUpdateAppliedLocked(bpm, ticksPerBeat, loopEnabled, loopStartTick, loopEndTick, metronomeEnabled);
        refreshRealtimeTransportSnapshot();

        return juce::Result::ok();
    }

    juce::Result queueAudioEngineTrackParametersDirect(int trackIndex,
                                                       const AimsVstHostParameterSnapshotEntry* parameterEntries,
                                                       int parameterCount,
                                                       const juce::String& parameterSignature)
    {
        if (!juce::isPositiveAndBelow(trackIndex, audioEngineTrackCount.load(std::memory_order_acquire)))
            return juce::Result::fail("Invalid audio engine track index");

        std::vector<ParameterValueUpdate> parameterUpdates;
        if (parameterEntries != nullptr && parameterCount > 0)
        {
            parameterUpdates.reserve(static_cast<size_t>(parameterCount));
            for (int index = 0; index < parameterCount; ++index)
            {
                const auto name = juce::String::fromUTF8(parameterEntries[index].name).trim();
                if (name.isEmpty())
                    continue;

                ParameterValueUpdate update;
                update.name = name;
                update.value = static_cast<float>(
                    juce::jlimit(0.0, 100.0, static_cast<double>(parameterEntries[index].normalizedValue) * 100.0));
                parameterUpdates.push_back(std::move(update));
            }
        }

        if (parameterUpdates.empty())
            return juce::Result::ok();

        queueAudioEngineTrackParameterUpdate(trackIndex,
                                             parameterUpdates,
                                             parameterSignature.isNotEmpty()
                                                 ? std::optional<juce::String>(parameterSignature)
                                                 : std::nullopt);
        return juce::Result::ok();
    }

    juce::Result setAudioEngineTrackNotesDirect(int trackIndex,
                                                const AimsVstHostTrackNoteEntry* noteEntries,
                                                int noteCount,
                                                const AimsVstHostTrackControllerEventEntry* controllerEntries,
                                                int controllerCount,
                                                int* appliedNoteCount)
    {
        // Prepare, validate, sort and allocate away from the render lock. The
        // replaced timeline and MIDI storage are reclaimed on this caller.
        AudioEngineTrack ready;
        if (noteEntries && noteCount > 0)
        {
            ready.notes.reserve((size_t) noteCount);
            for (int i = 0; i < noteCount; ++i)
            {
                const auto& input = noteEntries[i];
                AudioEngineTrackNote note;
                note.startTick = input.startTick;
                note.endTick = juce::jmax(note.startTick + 1, (int) input.endTick);
                note.channel = clampMidiChannel(input.channel);
                note.pitch = clampMidiNote(input.pitch);
                note.velocity = juce::jlimit(1, 127, (int) input.velocity);
                ready.notes.push_back(note);
            }
            std::sort(ready.notes.begin(), ready.notes.end(), [](const auto& a, const auto& b)
            {
                return std::tie(a.startTick, a.endTick, a.channel, a.pitch)
                     < std::tie(b.startTick, b.endTick, b.channel, b.pitch);
            });
        }
        if (controllerEntries && controllerCount > 0)
        {
            ready.controllerEvents.reserve((size_t) controllerCount);
            for (int i = 0; i < controllerCount; ++i)
            {
                const auto& input = controllerEntries[i];
                AudioEngineTrackControllerEvent event;
                event.tick = input.tick;
                event.channel = clampMidiChannel(input.channel);
                event.controller = juce::jlimit(0, 127, (int) input.control);
                event.value = juce::jlimit(0, 127, (int) input.value);
                ready.controllerEvents.push_back(event);
            }
            std::sort(ready.controllerEvents.begin(), ready.controllerEvents.end(), [](const auto& a, const auto& b)
            {
                return std::tie(a.tick, a.channel, a.controller) < std::tie(b.tick, b.channel, b.controller);
            });
        }
        indexTrackNotes(ready);
        {
            const juce::ScopedLock lock(pluginLock);
            if (!juce::isPositiveAndBelow(trackIndex, (int) audioEngine.tracks.size()))
                return juce::Result::fail("Invalid MIDI track");
            auto& track = audioEngine.tracks[(size_t) trackIndex];
            if (track.kind != AudioEngineTrackKind::instrument)
                return juce::Result::fail("Not a MIDI track");
            ready.notes.swap(track.notes);
            ready.noteOffs.swap(track.noteOffs);
            ready.controllerEvents.swap(track.controllerEvents);
            ready.controllerHistory.swap(track.controllerHistory);
            const bool controllersChanged = track.controllerId != ready.controllerId;
            track.timelineId = ready.timelineId;
            track.controllerId = ready.controllerId;
            ready.blockMidi.swapWith(track.blockMidi);
            track.usedChannels = ready.usedChannels;
            track.longestNoteTicks = ready.longestNoteTicks;
            // A note edit is not a transport seek. Preserve unrelated held
            // voices and automation. Keep a full chase for controller changes.
            if (audioEngine.running && (controllersChanged || track.notes.empty()))
                track.transportSeekFlushPending = track.chasePending = true;
            track.pendingNoteEdit = audioEngine.running && !track.transportSeekFlushPending && !track.chasePending;
            if (appliedNoteCount) *appliedNoteCount = (int) track.notes.size();
        }
        return juce::Result::ok();
    }

    bool setProjectMixDirect(const float* rows, int count, float master = -1.0f)
    {
        if (count < 0 || count != audioEngineTrackCount.load(std::memory_order_acquire) || (count && !rows))
            return false;
        // Single latest-value mailbox. Allocation and reclamation happen here,
        // never on the callback. A full mix is published as one coherent unit.
        const juce::SpinLock::ScopedLockType lock(mixLock);
        if (count) incomingMix.assign(rows, rows + (size_t) count * 4);
        else incomingMix.clear();
        pendingMaster = master;
        mixPending.store(true, std::memory_order_release);
        return true;
    }

    bool setMasterSettingsDirect(const aims::StudioMasterSettings& settings, int count)
    {
        if (count < 0 || count != audioEngineTrackCount.load(std::memory_order_acquire)
            || settings.key < -1 || settings.key >= count)
            return false;
        const juce::SpinLock::ScopedLockType lock(masterSettingsLock);
        incomingMaster = settings;
        masterSettingsPending.store(true, std::memory_order_release);
        return true;
    }

    void consumeMasterSettings() noexcept
    {
        if (!masterSettingsPending.load(std::memory_order_acquire)) return;
        aims::StudioMasterSettings settings;
        {
            const juce::SpinLock::ScopedTryLockType lock(masterSettingsLock);
            if (!lock.isLocked()) return;
            settings = incomingMaster;
            masterSettingsPending.store(false, std::memory_order_release);
        }
        audioEngine.masterFxBypassed = settings.bypass;
        audioEngine.dynamics.apply(settings, audioEngine.running || audioEngine.tailStopping
                                             || audioEngineHasLivePreviewActivity());
    }

    void consumeProjectMix()
    {
        if (!mixPending.load(std::memory_order_acquire)) return;
        {
            const juce::SpinLock::ScopedTryLockType lock(mixLock);
            if (!lock.isLocked()) return;
            incomingMix.swap(renderMix);
            if (pendingMaster >= 0.0f) audioEngine.masterVolume = juce::jlimit(0.0f, 2.0f, pendingMaster);
            mixPending.store(false, std::memory_order_release);
        }
        if (renderMix.size() != 4 * audioEngine.tracks.size()) return;
        auto* rows = renderMix.data();
        for (auto& track : audioEngine.tracks)
        {
            track.baseVolume = juce::jmax(0.0f, rows[0]);
            track.baseOutputGainDb = rows[1];
            track.basePan = juce::jlimit(-1.0f, 1.0f, rows[2]);
            track.audible = rows[3] != 0.0f;
            rows += 4;
        }
    }

    juce::Result setAudioEngineTrackMixStateDirect(int trackIndex,
                                                   float volume,
                                                   float outputGainDb,
                                                   float pan,
                                                   bool audible)
    {
        juce::String error;
        {
            const juce::ScopedLock lock(pluginLock);
            if (!updateAudioEngineTrackMixState(trackIndex, volume, outputGainDb, pan, audible, error))
                return juce::Result::fail(error.isNotEmpty() ? error : "Could not update audio engine track mix");
        }

        return juce::Result::ok();
    }

    bool renderBridgeBlock(float* left, float* right, int frames)
    {
        if (!bridgeMode || left == nullptr || right == nullptr || frames <= 0 || frames > currentBlockSize)
            return false;
        float* output[] { left, right };
        audioDeviceIOCallbackWithContext(nullptr, 0, output, 2, frames, {});
        return true;
    }

    juce::Result startAudioEngineDirect(int64_t startTick)
    {
        const juce::ScopedLock lock(pluginLock);
        if (audioEngine.tracks.empty() && !audioEngine.metronomeEnabled)
            return juce::Result::fail("Audio engine has no tracks");
        if (currentSampleRate <= 0.0 || currentBlockSize <= 0)
            return juce::Result::fail("Audio device is not ready");

        applyPendingAudioEngineTransportMutationsLocked();

        const auto loopStartFrame = audioEngine.tickToFrame(audioEngine.loopStartTick, currentSampleRate);
        const auto loopEndFrame = audioEngine.tickToFrame(audioEngine.loopEndTick, currentSampleRate);
        auto targetFrame = audioEngine.tickToFrame(startTick, currentSampleRate);
        if (audioEngine.loopEnabled && loopEndFrame > loopStartFrame
            && (targetFrame < loopStartFrame || targetFrame >= loopEndFrame))
        {
            targetFrame = loopStartFrame;
        }

        graphTransportEnabled.store(false);
        inProcessTransport.running = false;
        clearScheduledMidiEvents();
        prepareTransportStart();
        clearAudioEngineTailState();
        audioEngine.positionFrame = juce::jmax<int64_t>(0, targetFrame);
        audioEngine.running = true;
        audioEngine.bootstrapPending = true;
        renderedSampleFrames.store(0);
        refreshRealtimeTransportSnapshot();
        return juce::Result::ok();
    }

    juce::Result stopAudioEngineDirect(bool allowTail)
    {
        // A normal Stop only releases sequenced notes. No processor restart.
        // Project replacement also has to discard the complete DSP history.
        // Acquire the reset gate BEFORE pluginLock, never the other way round.
        {
            const juce::ScopedLock lock(pluginLock);
            if (allowTail || pluginInstance != nullptr || graphTransportEnabled.load())
            {
                stopAudioEngineLocked(allowTail);
                return juce::Result::ok();
            }
        }

        // Only the dedicated song graph enters this window. A VST3 reset can
        // deactivate every processor and reload a sample bank. The device
        // continues delivering independent queued streams during that time.
        const juce::ScopedLock resetting(songResetGate);
        const juce::ScopedLock lock(pluginLock);
        stopAudioEngineLocked(false);
        return juce::Result::ok();
    }

    void stopAudioEngineLocked(bool allowTail)
    {
        audioEngine.running = false;
        audioEngine.bootstrapPending = false;
        clearAudioEngineTailState();
        if (allowTail)
        {
            audioEngine.tailStopping = true;
            audioEngine.tailReleasePending = true;
            audioEngine.tailMaxFrames = audioEngineStopTailMaxFrames();
        }
        refreshRealtimeTransportSnapshot();
        if (!allowTail)
            resetAudioEngineProcessingState();
    }

    juce::Result configureAudioDeviceDirect(const juce::String& requestedType,
                                            const juce::String& requestedOutputName,
                                            double requestedSampleRate,
                                            int requestedBufferSize)
    {
        if (!audioInitialised)
            return juce::Result::fail("Audio device is not ready");

        lastDeviceScanMs = -10000.0;
        const auto oldType = deviceManager.getCurrentAudioDeviceType();
        const auto oldSetup = deviceManager.getAudioDeviceSetup();
        const auto rollback = [&](juce::String reason)
        {
            if (oldType.isNotEmpty() && !deviceManager.getCurrentAudioDeviceType().equalsIgnoreCase(oldType))
                deviceManager.setCurrentAudioDeviceType(oldType, false);
            if (!oldSetup.outputDeviceName.isEmpty() && (deviceManager.getCurrentAudioDevice() == nullptr
                || deviceManager.getAudioDeviceSetup() != oldSetup))
                deviceManager.setAudioDeviceSetup(oldSetup, false);
            ensureFallbackAudioDeviceOpen();
            refreshAudioStatusSnapshot();
            return juce::Result::fail(reason);
        };

        if (requestedType.isNotEmpty() && !applyAudioDeviceType(requestedType, false))
            return rollback("Audio backend unavailable: " + requestedType);
        auto setup = deviceManager.getAudioDeviceSetup();
        if (requestedOutputName.isNotEmpty())
        {
            const auto name = canonicalAudioOutputDeviceName(requestedOutputName);
            if (name.isEmpty())
                return rollback("Output unavailable: " + requestedOutputName);
            if (!setup.outputDeviceName.equalsIgnoreCase(name))
            {
                setup.outputDeviceName = name;
                setup.inputDeviceName.clear();
                setup.sampleRate = 0;
                setup.bufferSize = 0;
                const auto error = deviceManager.setAudioDeviceSetup(setup, false);
                if (error.isNotEmpty())
                    return rollback(error);
            }
        }
        auto* device = deviceManager.getCurrentAudioDevice();
        if (!device || !device->isOpen())
            return rollback("No open audio output. Check your interface and driver.");
        setup = deviceManager.getAudioDeviceSetup();
        if (requestedSampleRate > 0.0)
        {
            if (!device->getAvailableSampleRates().contains(requestedSampleRate))
                return rollback("Sample rate unavailable on this device.");
            setup.sampleRate = requestedSampleRate;
        }
        if (requestedBufferSize > 0)
        {
            if (!device->getAvailableBufferSizes().contains(requestedBufferSize))
                return rollback("Buffer size unavailable on this device.");
            setup.bufferSize = requestedBufferSize;
        }
        if (setup != deviceManager.getAudioDeviceSetup())
        {
            const auto error = deviceManager.setAudioDeviceSetup(setup, true);
            if (error.isNotEmpty())
                return rollback(error);
        }
        device = deviceManager.getCurrentAudioDevice();
        if (!device || !device->isOpen() || (requestedSampleRate > 0 && std::abs(device->getCurrentSampleRate()-requestedSampleRate) > 0.1)
            || (requestedBufferSize > 0 && device->getCurrentBufferSizeSamples() != requestedBufferSize))
            return rollback("The driver did not accept the requested audio format.");
        // Persist only the format actually negotiated. Device start prepares plugins once.
        appSettings.setValue("audio_device_type", deviceManager.getCurrentAudioDeviceType());
        appSettings.setValue("audio_output_device_name", device->getName());
        appSettings.setValue("audio_sample_rate", device->getCurrentSampleRate());
        appSettings.setValue("audio_buffer_size", device->getCurrentBufferSizeSamples());
        updateDeviceBoxes();
        updateDeviceLabel();
        return juce::Result::ok();
    }

private:
    struct ScheduledMidiEvent
    {
        int64_t frame = 0;
        int priority = 0;
        int64_t sequence = 0;
        int64_t loopEpoch = 0;
        juce::MidiMessage message;
    };

    struct EngineEditorHandle
    {
        bool serialiseWithRender = true;
        std::unique_ptr<PluginEditorWindow> window;
    };

    struct AudioEngineTrackEditorWindowEntry : EngineEditorHandle
    {
        int trackIndex = -1;
    };

    struct AudioEngineEffectEditorWindowEntry : EngineEditorHandle
    {
        bool isMaster = false;
        int trackIndex = -1;
        int effectIndex = -1;
        juce::String sharedBusId;
    };

    // In-process transport: the host owns the note list and generates MIDI
    // sample-accurately inside the audio callback, eliminating IPC drift.
    struct TransportNote
    {
        int startTick = 0;
        int endTick = 0;
        int pitch = 60;
        int velocity = 100;
        int channel = 1;
    };

    struct TransportControllerEvent
    {
        int tick = 0;
        int controller = 0;
        int value = 0;
        int channel = 1;
    };

    struct InProcessTransport
    {
        std::vector<TransportNote> notes;
        std::vector<TransportControllerEvent> controllerEvents;
        double bpm = 120.0;
        int ticksPerBeat = 480;
        int64_t positionFrame = 0;      // current playback position in samples
        int64_t loopStartTick = 0;
        int64_t loopEndTick = 0;
        bool loopEnabled = false;
        bool running = false;

        // Convert tick to sample frame (floor division, matching Python side)
        int64_t tickToFrame(int64_t tick, double sampleRate) const
        {
            return static_cast<int64_t>(
                (static_cast<double>(tick) * sampleRate * 60.0)
                / (bpm * static_cast<double>(ticksPerBeat))
            );
        }

        // Convert sample frame to tick (floor)
        int64_t frameToTick(int64_t frame, double sampleRate) const
        {
            return static_cast<int64_t>(
                (static_cast<double>(frame) * bpm * static_cast<double>(ticksPerBeat))
                / (sampleRate * 60.0)
            );
        }

        // Generate MIDI events for a block of numSamples starting at positionFrame.
        // When looping, splits the block at the loop boundary so each sub-block
        // maps cleanly onto the note range with no iteration math drift.
        void generateMidi(juce::MidiBuffer& midi, int numSamples, double sampleRate)
        {
            if (!running || notes.empty())
                return;

            // Compute loop frame boundaries once, consistently from tick values
            const auto lsFrame = tickToFrame(loopStartTick, sampleRate);
            const auto leFrame = tickToFrame(loopEndTick, sampleRate);
            const bool looping = loopEnabled && leFrame > lsFrame;

            int samplesRemaining = numSamples;
            int sampleOffset = 0;  // offset into the output MidiBuffer

            while (samplesRemaining > 0)
            {
                // How many samples until the loop boundary (or end of block)?
                int chunkSamples = samplesRemaining;
                if (looping)
                {
                    const auto framesUntilLoopEnd = leFrame - positionFrame;
                    if (framesUntilLoopEnd > 0 && framesUntilLoopEnd < chunkSamples)
                        chunkSamples = static_cast<int>(framesUntilLoopEnd);
                }

                const auto chunkStart = positionFrame;
                const auto chunkEnd = positionFrame + chunkSamples;

                // Emit MIDI events for notes that fall within [chunkStart, chunkEnd)
                const auto noteOffAdvance = juce::jmax<int64_t>(1, static_cast<int64_t>(sampleRate) / 1000);
                for (const auto& note : notes)
                {
                    const auto nsFrame = tickToFrame(note.startTick, sampleRate);
                    auto neFrame = tickToFrame(note.endTick, sampleRate);
                    neFrame = juce::jmax(nsFrame + 1, neFrame - noteOffAdvance);
                    // Clamp note end just before the loop boundary so the
                    // note-off fires inside the pre-wrap chunk (not on the
                    // exact boundary frame which equals chunkEnd and would
                    // be skipped by the < chunkEnd check).
                    if (looping && nsFrame < leFrame && neFrame >= leFrame)
                        neFrame = juce::jmax(nsFrame + 1, leFrame - 1);

                    if (nsFrame >= chunkStart && nsFrame < chunkEnd)
                    {
                        midi.addEvent(
                            juce::MidiMessage::noteOn(note.channel, note.pitch,
                                static_cast<float>(note.velocity) / 127.0f),
                            sampleOffset + static_cast<int>(nsFrame - chunkStart));
                    }
                    if (neFrame >= chunkStart && neFrame < chunkEnd)
                    {
                        midi.addEvent(
                            juce::MidiMessage::noteOff(note.channel, note.pitch, 0.0f),
                            sampleOffset + static_cast<int>(neFrame - chunkStart));
                    }
                }

                for (const auto& controllerEvent : controllerEvents)
                {
                    const auto eventFrame = tickToFrame(controllerEvent.tick, sampleRate);
                    if (eventFrame >= chunkStart && eventFrame < chunkEnd)
                    {
                        midi.addEvent(
                            juce::MidiMessage::controllerEvent(controllerEvent.channel,
                                                               controllerEvent.controller,
                                                               controllerEvent.value),
                            sampleOffset + static_cast<int>(eventFrame - chunkStart));
                    }
                }

                positionFrame += chunkSamples;
                sampleOffset += chunkSamples;
                samplesRemaining -= chunkSamples;

                // Wrap at loop boundary — send explicit noteOff for every note
                // to avoid overlap. CC 123 (allNotesOff) is unreliable across
                // VST plugins, so we send per-note noteOff messages instead.
                if (looping && positionFrame >= leFrame)
                {
                    for (const auto& n : notes)
                    {
                        midi.addEvent(
                            juce::MidiMessage::noteOff(n.channel, n.pitch, 0.0f),
                            juce::jmax(0, sampleOffset - 1));
                    }
                    positionFrame = lsFrame;
                }
            }
        }
    };

    struct BufferedOutputStream
    {
        juce::MemoryBlock data;
        size_t readOffset = 0;
        int channelCount = 2;
        int64_t inputFrames = 0;
        int64_t outputFrames = 0;
        int64_t underruns = 0;
    };

    struct PersistentGraphSlot
    {
        struct GraphEffectSlot
        {
            juce::String name;
            juce::String pluginPath;
            juce::String statePath;
            int64_t stateMtimeNs = 0;
            juce::String parameterSignature;
            bool bypassed = false;
            std::unique_ptr<juce::AudioPluginInstance> plugin;
        };

        juce::String name;
        juce::String pluginPath;
        juce::String statePath;
        int64_t stateMtimeNs = 0;
        juce::String parameterSignature;
        juce::String fxChainSignature;
        std::unique_ptr<juce::AudioPluginInstance> plugin;
        std::vector<GraphEffectSlot> fxChain;
        juce::Array<ScheduledMidiEvent> scheduledEvents;
        float gain = 1.0f;
        float pan = 0.0f;
        float peakLevel = 0.0f;
    };

    struct OfflineGraphTrack
    {
        juce::String name;
        juce::String pluginPath;
        PersistentGraphSlot* slot = nullptr;
        juce::AudioPluginInstance* plugin = nullptr;
        float gain = 1.0f;
        float pan = 0.0f;
        std::vector<ScheduledMidiEvent> events;
    };

    struct AudioEngineTrackNote
    {
        int startTick = 0;
        int endTick = 0;
        int pitch = 60;
        int velocity = 100;
        int channel = 1;
    };

    struct AudioEngineTrackControllerEvent
    {
        int tick = 0;
        int controller = 0;
        int value = 0;
        int channel = 1;
    };

    struct ParameterValueUpdate
    {
        juce::String name;
        float value = 0.0f;
        std::string lookupKey;
    };

    enum class AudioEngineTrackKind
    {
        instrument,
        audio
    };

    struct AudioEngineAudioClip
    {
        juce::String path;
        int64_t startFrame = 0;
        int64_t sourceOffsetFrames = 0;
        int64_t clipFrameLength = 0;
        juce::AudioBuffer<float> audioData;
    };

    enum class AudioEngineAutomationTargetType
    {
        volume,
        pan,
        outputGainDb,
        vstParameter
    };

    struct AudioEngineAutomationPoint
    {
        int tick = 0;
        float value = 0.0f;
    };

    struct AudioEngineAutomationLane
    {
        AudioEngineAutomationTargetType type = AudioEngineAutomationTargetType::volume;
        juce::String target;
        juce::String parameterName;
        int parameterIndex = -1;
        juce::AudioProcessorParameter* parameter = nullptr;
        float defaultValue = 0.0f;
        float lastAppliedValue = std::numeric_limits<float>::quiet_NaN();
        std::vector<AudioEngineAutomationPoint> points;
    };

    struct AudioEngineTrack
    {
        struct EffectSlot
        {
            mutagen::InsertSnapshot edits;
            juce::String name;
            juce::String pluginPath;
            juce::String statePath;
            int64_t stateMtimeNs = 0;
            juce::String parameterSignature;
            bool bypassed = false;
            std::unique_ptr<juce::AudioPluginInstance> plugin;
        };

        AudioEngineTrackKind kind = AudioEngineTrackKind::instrument;
        int64_t embeddedHash = 0;
        juce::String name;
        juce::String pluginPath;
        juce::String statePath;
        int64_t stateMtimeNs = 0;
        juce::String parameterSignature;
        juce::String fxChainSignature;
        std::unique_ptr<juce::AudioPluginInstance> plugin;
        std::unordered_map<std::string, int> parameterIndexLookup;
        std::vector<EffectSlot> fxChain;
        std::vector<AudioEngineTrackNote> notes;
        std::vector<AudioEngineTrackNote> noteOffs;
        juce::MidiBuffer blockMidi;
        int busIndex = -1;
        std::array<bool, 16> usedChannels {};
        std::array<std::bitset<128>, 16> sounding {};
        int longestNoteTicks = 0;
        uint64_t timelineId = 0;
        uint64_t controllerId = 0;
        bool pendingNoteEdit = false;
        std::vector<std::vector<AudioEngineTrackControllerEvent>> controllerHistory;
        bool chasePending = false;
        std::vector<AudioEngineTrackControllerEvent> controllerEvents;
        std::vector<AudioEngineAudioClip> audioClips;
        std::vector<AudioEngineAutomationLane> automationLanes;
        juce::AudioProcessorParameter* automationBypass = nullptr;
        bool automationWasBypassed = false;
        float baseVolume = 1.0f;
        float basePan = 0.0f;
        float baseOutputGainDb = 0.0f;
        bool fxBypassed = false;
        bool audible = true;
        float audibleGain = 1.0f;
        float previousLeft = -1.0f, previousRight = -1.0f;
        float previousVolume = 1.0f, previousPan = 0.0f;
        float peakLevel = 0.0f;
        juce::AudioBuffer<float> processBuffer;
        juce::AudioBuffer<float> stereoBuffer;
        juce::MidiBuffer livePreviewMessages;
        bool editorAudition = false;
        int livePreviewActiveNotes = 0;
        bool livePreviewTailActive = false;
        int livePreviewTailSilentBlocks = 0;
        bool transportSeekFlushPending = false;
        juce::String routingTarget = "master";
    };

    struct AudioEngineSharedFxBus
    {
        mutagen::InsertSnapshot edits;
        juce::String id;
        juce::String name;
        juce::String pluginPath;
        juce::StringArray outputTargets;
        std::vector<int> outputIndices;
        juce::String statePath;
        juce::String parameterSignature;
        bool bypassed = false;
        std::unique_ptr<juce::AudioPluginInstance> plugin;
        float peakLevel = 0.0f;
        juce::AudioBuffer<float> processBuffer;
        juce::AudioBuffer<float> stereoBuffer;
    };

    struct AudioEngineState
    {
        std::vector<AudioEngineTrack> tracks;
        std::vector<AudioEngineSharedFxBus> sharedFxBuses;
        std::vector<juce::AudioBuffer<float>> busInputs;
        std::vector<int> busOrder;
        juce::AudioBuffer<float> effectScratch;
        int effectChannels = 2;
        juce::MidiBuffer effectMidi;
        std::vector<AudioEngineTrack::EffectSlot> masterFxChain;
        double bpm = 120.0;
        int ticksPerBeat = 480;
        int64_t positionFrame = 0;
        int64_t loopStartTick = 0;
        int64_t loopEndTick = 0;
        bool loopEnabled = false;
        StudioDynamics dynamics;
        float masterVolume = 1.0f;
        bool masterFxBypassed = false;
        juce::String masterFxChainSignature;
        bool running = false;
        bool bootstrapPending = false;
        bool tailStopping = false;
        bool tailReleasePending = false;
        int tailSilentBlocks = 0;
        int64_t tailFramesProcessed = 0;
        int64_t tailMaxFrames = 0;
        bool metronomeEnabled = false;
        juce::AudioBuffer<float> metronomeClickBuffer;
        juce::AudioBuffer<float> metronomeAccentBuffer;

        PerformanceMap timing;
        // Reuse the exact inverse time map across automated strips in a block.
        // Larger offline blocks retain a bounded, uncached fallback.
        std::array<double, 4096> mixTicks;
        int cachedTicks = 0;
        int64_t tickToFrame(int64_t tick, double sr) const
        {
            if (timing.active()) return (int64_t) std::llround(timing.seconds((double) tick, bpm) * sr);
            return (int64_t) ((tick * sr * 60.) / (bpm * ticksPerBeat));
        }
        int64_t frameToTick(int64_t frame, double sr) const { return (int64_t) frameToTickDouble(frame, sr); }
        double frameToTickDouble(int64_t frame, double sr) const
        {
            return timing.active() ? timing.ticks(frame / sr, bpm) : frame * bpm * ticksPerBeat / (sr*60.);
        }
        int64_t chaseWindow(int64_t end, int64_t length, double sr) const
        {
            if (!timing.active()) return end - tickToFrame(length, sr) - 1;
            return tickToFrame(std::max<int64_t>(0, frameToTick(end, sr)-length), sr) - 1;
        }
    };

    struct QueuedAudioEngineTrackParameterUpdate
    {
        int trackIndex = -1;
        juce::String parameterSignature;
        std::vector<ParameterValueUpdate> parameters;
    };

    juce::var handleRemoteCommand(const juce::var& request)
    {
        auto* object = request.getDynamicObject();
        if (object == nullptr)
            return makeResponse(false, "Command payload must be a JSON object");

        const auto command = object->getProperty("command").toString().trim().toLowerCase();
        if (command.isEmpty())
            return makeResponse(false, "Missing command");

        if (command == "ping")
        {
            const auto lightweight = static_cast<bool>(object->getProperty("lightweight"));
            const auto includePluginParameters = static_cast<bool>(object->getProperty("include_plugin_parameters"));
            auto response = makeResponse(true, "pong");
            appendStatusFields(response, lightweight, includePluginParameters);
            return response;
        }

        if (command == "status")
        {
            const auto lightweight = static_cast<bool>(object->getProperty("lightweight"));
            const auto includePluginParameters = static_cast<bool>(object->getProperty("include_plugin_parameters"));
            auto response = makeResponse(true, "status");
            appendStatusFields(response, lightweight, includePluginParameters);
            return response;
        }

        if (command == "configure_buses")
        {
            if (pluginInstance == nullptr)
                return makeResponse(false, "No plugin loaded");

            juce::String error;
            if (!configureBuses(request, error))
                return makeResponse(false, error.isNotEmpty() ? error : "Could not configure plugin buses");

            auto response = makeResponse(true, "Plugin buses configured");
            appendStatusFields(response);
            return response;
        }

        if (command == "load")
        {
            const auto path = object->getProperty("path").toString().trim();
            if (path.isEmpty())
                return makeResponse(false, "Missing plugin path");

            loadPlugin(path);

            auto response = makeResponse(pluginInstance != nullptr,
                                         pluginInstance != nullptr ? "Plugin loaded" : "Plugin load failed");
            appendStatusFields(response);
            return response;
        }

        if (command == "unload")
        {
            unloadPlugin();
            auto response = makeResponse(true, "Plugin unloaded");
            appendStatusFields(response);
            return response;
        }

        if (command == "load_state")
        {
            if (pluginInstance == nullptr)
                return makeResponse(false, "No plugin loaded");

            const auto path = object->getProperty("path").toString().trim();
            if (path.isEmpty())
                return makeResponse(false, "Missing state path");

            const auto stateFile = juce::File(path);
            if (!stateFile.existsAsFile())
                return makeResponse(false, "State file not found");

            if (!loadPluginStateFromFile(stateFile))
                return makeResponse(false, "Could not load plugin state");

            auto response = makeResponse(true, "Plugin state loaded");
            appendStatusFields(response, true);
            setResponseField(response, "state_path", stateFile.getFullPathName());
            return response;
        }

        if (command == "save_state")
        {
            if (pluginInstance == nullptr)
                return makeResponse(false, "No plugin loaded");

            const auto path = object->getProperty("path").toString().trim();
            if (path.isEmpty())
                return makeResponse(false, "Missing state path");

            const auto stateFile = juce::File(path);
            if (!savePluginStateToFile(stateFile))
                return makeResponse(false, "Could not save plugin state");

            auto response = makeResponse(true, "Plugin state saved");
            appendStatusFields(response, true);
            setResponseField(response, "state_path", stateFile.getFullPathName());
            return response;
        }

        if (command == "open_editor")
        {
            if (pluginInstance == nullptr)
                return makeResponse(false, "No plugin loaded");

            openEditorWindow();
            const bool editorOpened = editorWindow != nullptr && editorWindow->isVisible();
            auto response = makeResponse(editorOpened,
                                         editorOpened ? "Editor opened"
                                                      : "Editor did not open");
            appendStatusFields(response);
            return response;
        }

        if (command == "close_editor")
        {
            closeEditorWindow();
            auto response = makeResponse(true, "Editor closed");
            appendStatusFields(response, true);
            return response;
        }

        if (command == "editor_state")
        {
            auto response = makeResponse(true, "Editor state");
            setResponseField(response, "editor_open", editorWindow != nullptr && editorWindow->isVisible());
            setResponseField(response, "graph_editor_open", graphEditorWindow != nullptr && graphEditorWindow->isVisible());
            return response;
        }

        if (command == "open_audio_engine_track_effect_editor")
        {
            const auto trackIndex = static_cast<int>(object->hasProperty("track_index")
                ? object->getProperty("track_index")
                : juce::var(-1));
            const auto effectIndex = static_cast<int>(object->hasProperty("effect_index")
                ? object->getProperty("effect_index")
                : juce::var(-1));
            const auto result = openAudioEngineTrackEffectEditorWindow(trackIndex, effectIndex);
            if (result.failed())
                return makeResponse(false, result.getErrorMessage());

            auto response = makeResponse(true, "Track FX editor opened");
            appendStatusFields(response, true);
            setResponseField(response, "track_index", trackIndex);
            setResponseField(response, "effect_index", effectIndex);
            return response;
        }

        if (command == "open_audio_engine_master_effect_editor")
        {
            const auto effectIndex = static_cast<int>(object->hasProperty("effect_index")
                ? object->getProperty("effect_index")
                : juce::var(-1));
            const auto result = openAudioEngineMasterEffectEditorWindow(effectIndex);
            if (result.failed())
                return makeResponse(false, result.getErrorMessage());

            auto response = makeResponse(true, "Master FX editor opened");
            appendStatusFields(response, true);
            setResponseField(response, "effect_index", effectIndex);
            return response;
        }

        if (command == "open_audio_engine_shared_fx_bus_editor")
        {
            const auto busId = object->hasProperty("bus_id")
                ? object->getProperty("bus_id").toString().trim()
                : juce::String();
            const auto result = openAudioEngineSharedFxBusEditorWindow(busId);
            if (result.failed())
                return makeResponse(false, result.getErrorMessage());

            auto response = makeResponse(true, "Shared FX editor opened");
            appendStatusFields(response, true);
            setResponseField(response, "bus_id", busId);
            return response;
        }

        if (command == "set_shortcut_callback")
        {
            const auto callbackPort = juce::jlimit(
                0,
                65535,
                static_cast<int>(object->hasProperty("port") ? object->getProperty("port") : juce::var(0)));
            shortcutCallbackPort.store(callbackPort);
            auto response = makeResponse(true, callbackPort > 0 ? "Shortcut callback updated" : "Shortcut callback cleared");
            appendStatusFields(response, true);
            setResponseField(response, "shortcut_callback_port", callbackPort);
            return response;
        }

        if (command == "configure_plugin_graph")
        {
            juce::Array<juce::var> trackErrors;
            juce::String error;
            if (!configurePersistentPluginGraph(object->getProperty("tracks"), trackErrors, error))
            {
                auto response = makeResponse(false, error.isNotEmpty() ? error : "Could not configure plugin graph");
                if (!trackErrors.isEmpty())
                    setResponseField(response, "track_errors", juce::var(trackErrors));
                return response;
            }

            auto response = makeResponse(true, "Plugin graph configured");
            appendStatusFields(response);
            setResponseField(response, "graph_slot_count", static_cast<int>(persistentGraphSlots.size()));
            if (!trackErrors.isEmpty())
                setResponseField(response, "track_errors", juce::var(trackErrors));
            return response;
        }

        if (command == "clear_plugin_graph")
        {
            clearPersistentPluginGraph();
            auto response = makeResponse(true, "Plugin graph cleared");
            appendStatusFields(response);
            return response;
        }

        if (command == "start_graph_transport")
        {
            {
                juce::ScopedLock lock(pluginLock);
                audioEngine.running = false;
                audioEngine.bootstrapPending = false;
                for (auto& slot : persistentGraphSlots)
                    resetPersistentGraphSlotProcessingState(slot);
            }
            graphTransportEnabled.store(true);
            auto response = makeResponse(true, "Graph transport started");
            appendStatusFields(response);
            return response;
        }

        if (command == "stop_graph_transport")
        {
            const auto sendPanic = static_cast<bool>(object->hasProperty("panic")
                ? object->getProperty("panic")
                : juce::var(true));
            {
                juce::ScopedLock lock(pluginLock);
                graphTransportEnabled.store(false);
                for (auto& slot : persistentGraphSlots)
                {
                    if (slot.plugin == nullptr)
                        continue;
                    slot.scheduledEvents.clear();
                    if (sendPanic)
                        panicPersistentGraphSlot(slot, 0);
                    resetPersistentGraphSlotProcessingState(slot);
                }
            }
            auto response = makeResponse(true, "Graph transport stopped");
            appendStatusFields(response);
            return response;
        }

        if (command == "open_graph_slot_editor")
        {
            const auto slotIndex = static_cast<int>(object->hasProperty("slot_index")
                ? object->getProperty("slot_index")
                : juce::var(-1));
            if (!juce::isPositiveAndBelow(slotIndex, static_cast<int>(persistentGraphSlots.size()))
                || persistentGraphSlots[static_cast<size_t>(slotIndex)].plugin == nullptr)
            {
                return makeResponse(false, "Graph slot not loaded");
            }

            juce::MessageManager::callAsync([this, slotIndex]
            {
                openGraphEditorWindow(slotIndex);
            });
            auto response = makeResponse(true, "Graph editor opened");
            appendStatusFields(response, true);
            setResponseField(response, "graph_editor_slot", slotIndex);
            return response;
        }

        if (command == "close_graph_editor")
        {
            closeGraphEditorWindow();
            auto response = makeResponse(true, "Graph editor closed");
            appendStatusFields(response, true);
            return response;
        }

        if (command == "note_on")
        {
            const auto note = clampMidiNote(static_cast<int>(object->getProperty("note")));
            const auto channel = clampMidiChannel(static_cast<int>(object->hasProperty("channel")
                                                                       ? object->getProperty("channel")
                                                                       : juce::var(kDefaultMidiChannel)));
            const auto velocity = clampMidiVelocity(static_cast<float>(object->hasProperty("velocity")
                                                                          ? static_cast<double>(object->getProperty("velocity"))
                                                                          : 1.0));

            enqueueMidiMessage(juce::MidiMessage::noteOn(channel, note, velocity));
            auto response = makeResponse(true, "Note on");
            setResponseField(response, "note", note);
            setResponseField(response, "channel", channel);
            return response;
        }

        if (command == "note_off")
        {
            const auto note = clampMidiNote(static_cast<int>(object->getProperty("note")));
            const auto channel = clampMidiChannel(static_cast<int>(object->hasProperty("channel")
                                                                       ? object->getProperty("channel")
                                                                       : juce::var(kDefaultMidiChannel)));
            const auto velocity = clampMidiVelocity(static_cast<float>(object->hasProperty("velocity")
                                                                          ? static_cast<double>(object->getProperty("velocity"))
                                                                          : 0.0));

            enqueueMidiMessage(juce::MidiMessage::noteOff(channel, note, velocity));
            auto response = makeResponse(true, "Note off");
            setResponseField(response, "note", note);
            setResponseField(response, "channel", channel);
            return response;
        }

        if (command == "all_notes_off")
        {
            const auto channel = object->hasProperty("channel")
                ? clampMidiChannel(static_cast<int>(object->getProperty("channel")))
                : 0;
            clearScheduledMidiEvents(channel);
            enqueuePanicMessages(channel);
            auto response = makeResponse(true, "All notes off");
            setResponseField(response, "channel", channel);
            return response;
        }

        if (command == "panic")
        {
            clearScheduledMidiEvents();
            keyboardState.reset();
            enqueuePanicMessages(0);
            return makeResponse(true, "Panic sent");
        }

        if (command == "set_output_mix")
        {
            const auto gain = object->hasProperty("gain")
                ? static_cast<float>(static_cast<double>(object->getProperty("gain")))
                : 1.0f;
            const auto pan = object->hasProperty("pan")
                ? static_cast<float>(static_cast<double>(object->getProperty("pan")))
                : 0.0f;
            pluginOutputGain.store(juce::jmax(0.0f, gain));
            pluginOutputPan.store(juce::jlimit(-1.0f, 1.0f, pan));
            return makeResponse(true, "Output mix updated");
        }

        if (command == "set_parameters")
        {
            if (pluginInstance == nullptr)
                return makeResponse(false, "No plugin loaded");

            juce::String error;
            int appliedCount = 0;
            juce::StringArray unmatchedParameters;
            if (!applyRequestedParameterValues(object->getProperty("parameters"), error, appliedCount, unmatchedParameters))
                return makeResponse(false, error.isNotEmpty() ? error : "Could not update plugin parameters");

            auto response = makeResponse(true, "Plugin parameters updated");
            setResponseField(response, "applied_parameter_count", appliedCount);
            if (!unmatchedParameters.isEmpty())
            {
                juce::Array<juce::var> unmatched;
                for (const auto& name : unmatchedParameters)
                    unmatched.add(name);
                setResponseField(response, "unmatched_parameters", juce::var(unmatched));
            }
            return response;
        }

        if (command == "set_graph_slot_parameters")
        {
            const auto slotIndex = static_cast<int>(object->hasProperty("slot_index")
                ? object->getProperty("slot_index")
                : juce::var(-1));
            if (!juce::isPositiveAndBelow(slotIndex, static_cast<int>(persistentGraphSlots.size())))
                return makeResponse(false, "Graph slot not loaded");

            auto& slot = persistentGraphSlots[static_cast<size_t>(slotIndex)];
            if (slot.plugin == nullptr)
                return makeResponse(false, "Graph slot not loaded");

            juce::String error;
            int appliedCount = 0;
            juce::StringArray unmatchedParameters;
            {
                juce::ScopedLock lock(pluginLock);
                if (!applyRequestedParameterValuesToPlugin(
                        *slot.plugin,
                        object->getProperty("parameters"),
                        error,
                        appliedCount,
                        unmatchedParameters))
                {
                    return makeResponse(false, error.isNotEmpty() ? error : "Could not update graph slot parameters");
                }
            }

            const auto parameterSignature = object->hasProperty("parameter_signature")
                ? object->getProperty("parameter_signature").toString().trim()
                : parameterPayloadSignature(object->getProperty("parameters"));
            slot.parameterSignature = parameterSignature;
            auto response = makeResponse(true, "Graph slot parameters updated");
            setResponseField(response, "graph_editor_slot", slotIndex);
            setResponseField(response, "applied_parameter_count", appliedCount);
            if (!unmatchedParameters.isEmpty())
            {
                juce::Array<juce::var> unmatched;
                for (const auto& name : unmatchedParameters)
                    unmatched.add(name);
                setResponseField(response, "unmatched_parameters", juce::var(unmatched));
            }
            return response;
        }

        if (command == "load_graph_slot_state")
        {
            const auto slotIndex = static_cast<int>(object->hasProperty("slot_index")
                ? object->getProperty("slot_index")
                : juce::var(-1));
            const auto stateMtimeNs = object->hasProperty("state_mtime_ns")
                ? static_cast<int64_t>(static_cast<double>(object->getProperty("state_mtime_ns")))
                : int64_t(0);
            if (!juce::isPositiveAndBelow(slotIndex, static_cast<int>(persistentGraphSlots.size())))
                return makeResponse(false, "Graph slot not loaded");

            auto& slot = persistentGraphSlots[static_cast<size_t>(slotIndex)];
            if (slot.plugin == nullptr)
                return makeResponse(false, "Graph slot not loaded");

            const auto path = object->getProperty("path").toString().trim();
            if (path.isEmpty())
                return makeResponse(false, "Missing state path");

            const auto stateFile = juce::File(path);
            if (!stateFile.existsAsFile())
                return makeResponse(false, "State file not found");

            juce::String error;
            int appliedCount = 0;
            juce::StringArray unmatchedParameters;
            {
                juce::ScopedLock lock(pluginLock);
                clearPersistentGraphScheduledEvents(slot, 0);
                panicPersistentGraphSlot(slot, 0);
                resetPersistentGraphSlotProcessingState(slot);
                if (!loadPluginStateIntoInstance(*slot.plugin, stateFile))
                    return makeResponse(false, "Could not load graph slot state");

                if (object->hasProperty("parameters") && object->getProperty("parameters").isObject())
                {
                    if (!applyRequestedParameterValuesToPlugin(
                            *slot.plugin,
                            object->getProperty("parameters"),
                            error,
                            appliedCount,
                            unmatchedParameters))
                    {
                        return makeResponse(false, error.isNotEmpty() ? error : "Could not update graph slot parameters");
                    }
                    const auto parameterSignature = object->hasProperty("parameter_signature")
                        ? object->getProperty("parameter_signature").toString().trim()
                        : parameterPayloadSignature(object->getProperty("parameters"));
                    slot.parameterSignature = parameterSignature;
                }

                slot.statePath = stateFile.getFullPathName();
                slot.stateMtimeNs = stateMtimeNs;
            }

            auto response = makeResponse(true, "Graph slot state loaded");
            appendStatusFields(response);
            setResponseField(response, "graph_editor_slot", slotIndex);
            setResponseField(response, "state_path", stateFile.getFullPathName());
            setResponseField(response, "applied_parameter_count", appliedCount);
            if (!unmatchedParameters.isEmpty())
            {
                juce::Array<juce::var> unmatched;
                for (const auto& name : unmatchedParameters)
                    unmatched.add(name);
                setResponseField(response, "unmatched_parameters", juce::var(unmatched));
            }
            return response;
        }

        if (command == "set_graph_slot_mix")
        {
            const auto slotIndex = static_cast<int>(object->hasProperty("slot_index")
                ? object->getProperty("slot_index")
                : juce::var(-1));
            if (!juce::isPositiveAndBelow(slotIndex, static_cast<int>(persistentGraphSlots.size())))
                return makeResponse(false, "Graph slot not loaded");

            auto& slot = persistentGraphSlots[static_cast<size_t>(slotIndex)];
            if (slot.plugin == nullptr)
                return makeResponse(false, "Graph slot not loaded");

            const auto gain = object->hasProperty("gain")
                ? static_cast<float>(static_cast<double>(object->getProperty("gain")))
                : slot.gain;
            const auto pan = object->hasProperty("pan")
                ? static_cast<float>(static_cast<double>(object->getProperty("pan")))
                : slot.pan;

            {
                juce::ScopedLock lock(pluginLock);
                slot.gain = juce::jmax(0.0f, gain);
                slot.pan = juce::jlimit(-1.0f, 1.0f, pan);
            }

            auto response = makeResponse(true, "Graph slot mix updated");
            appendStatusFields(response);
            setResponseField(response, "graph_editor_slot", slotIndex);
            setResponseField(response, "gain", static_cast<double>(slot.gain));
            setResponseField(response, "pan", static_cast<double>(slot.pan));
            return response;
        }

        if (command == "set_graph_transport_state")
        {
            const auto slotMixesVar = object->getProperty("slot_mixes");
            const auto resetSlotsVar = object->getProperty("reset_slots");
            const auto baseOffsetFrames = juce::jmax<int64_t>(
                0,
                static_cast<int64_t>(object->hasProperty("base_offset_frames")
                    ? static_cast<double>(object->getProperty("base_offset_frames"))
                    : 0.0)
            );

            juce::String error;
            int updatedMixCount = 0;
            int scheduledCount = 0;
            {
                juce::ScopedLock lock(pluginLock);
                if (slotMixesVar.isArray())
                {
                    auto* slotMixesArray = slotMixesVar.getArray();
                    for (const auto& slotVar : *slotMixesArray)
                    {
                        auto* slotObject = slotVar.getDynamicObject();
                        if (slotObject == nullptr)
                            continue;

                        const auto slotIndex = static_cast<int>(slotObject->hasProperty("slot_index")
                            ? slotObject->getProperty("slot_index")
                            : juce::var(-1));
                        if (!juce::isPositiveAndBelow(slotIndex, static_cast<int>(persistentGraphSlots.size())))
                            return makeResponse(false, "Graph slot not loaded");

                        auto& slot = persistentGraphSlots[static_cast<size_t>(slotIndex)];
                        if (slot.plugin == nullptr)
                            return makeResponse(false, "Graph slot not loaded");

                        const auto gain = slotObject->hasProperty("gain")
                            ? static_cast<float>(static_cast<double>(slotObject->getProperty("gain")))
                            : slot.gain;
                        const auto pan = slotObject->hasProperty("pan")
                            ? static_cast<float>(static_cast<double>(slotObject->getProperty("pan")))
                            : slot.pan;

                        slot.gain = juce::jmax(0.0f, gain);
                        slot.pan = juce::jlimit(-1.0f, 1.0f, pan);
                        ++updatedMixCount;
                    }
                }

                if (resetSlotsVar.isArray())
                {
                    if (!schedulePersistentGraphMidi(resetSlotsVar, baseOffsetFrames, scheduledCount, error))
                        return makeResponse(false, error.isNotEmpty() ? error : "Could not update graph transport state");
                }
            }

            auto response = makeResponse(true, "Graph transport state updated");
            appendStatusFields(response);
            setResponseField(response, "updated_slot_mix_count", updatedMixCount);
            setResponseField(response, "scheduled_count", scheduledCount);
            setResponseField(response, "base_offset_frames", static_cast<double>(baseOffsetFrames));
            return response;
        }

        if (command == "schedule_graph_midi")
        {
            const auto baseOffsetFrames = juce::jmax<int64_t>(
                0,
                static_cast<int64_t>(object->hasProperty("base_offset_frames")
                    ? static_cast<double>(object->getProperty("base_offset_frames"))
                    : 0.0)
            );
            const auto slotsVar = object->getProperty("slots");
            if (!slotsVar.isArray())
                return makeResponse(false, "schedule_graph_midi requires a slots array");

            juce::String error;
            int scheduledCount = 0;
            {
                juce::ScopedLock lock(pluginLock);
                if (!schedulePersistentGraphMidi(slotsVar, baseOffsetFrames, scheduledCount, error))
                    return makeResponse(false, error.isNotEmpty() ? error : "Could not schedule graph MIDI");
            }

            auto response = makeResponse(true, "Scheduled graph MIDI events");
            appendStatusFields(response);
            setResponseField(response, "scheduled_count", scheduledCount);
            setResponseField(response, "base_offset_frames", static_cast<double>(baseOffsetFrames));
            return response;
        }

        if (command == "queue_audio")
        {
            const auto audioBase64 = object->getProperty("audio_b64").toString();
            if (audioBase64.isEmpty())
                return makeResponse(false, "queue_audio requires audio_b64");
            const auto streamId = normaliseQueuedAudioStreamId(
                object->hasProperty("stream_id")
                    ? object->getProperty("stream_id").toString()
                    : kMainAudioStreamId
            );

            const auto format = object->hasProperty("format")
                ? object->getProperty("format").toString().trim().toLowerCase()
                : juce::String("f32le-interleaved");
            if (format.isNotEmpty() && format != "f32le-interleaved")
                return makeResponse(false, "queue_audio currently supports only f32le-interleaved audio");

            const auto channels = juce::jmax(
                1,
                static_cast<int>(object->hasProperty("channels")
                    ? object->getProperty("channels")
                    : juce::var(2))
            );

            juce::String error;
            int appendedFrames = 0;
            if (!queueStreamedAudio(streamId, audioBase64, channels, error, appendedFrames))
                return makeResponse(false, error.isNotEmpty() ? error : "Could not queue audio");

            auto response = makeResponse(true, "Queued audio");
            appendStatusFields(response);
            setResponseField(response, "stream_id", streamId);
            setResponseField(response, "appended_audio_frames", appendedFrames);
            return response;
        }

        if (command == "clear_audio_queue")
        {
            const auto streamId = normaliseQueuedAudioStreamId(
                object->hasProperty("stream_id")
                    ? object->getProperty("stream_id").toString()
                    : kMainAudioStreamId
            );
            const auto resetCounters = static_cast<bool>(object->hasProperty("reset_counters")
                ? object->getProperty("reset_counters")
                : juce::var(false));
            clearStreamedAudioQueue(streamId, resetCounters);
            auto response = makeResponse(true, "Cleared audio queue");
            appendStatusFields(response);
            setResponseField(response, "stream_id", streamId);
            return response;
        }

        if (command == "start_audio_stream")
        {
            const auto streamId = normaliseQueuedAudioStreamId(
                object->hasProperty("stream_id")
                    ? object->getProperty("stream_id").toString()
                    : kMainAudioStreamId
            );
            if (streamId == kMainAudioStreamId)
                audioStreamEnabled.store(true);
            auto response = makeResponse(true, "Audio stream started");
            appendStatusFields(response);
            setResponseField(response, "stream_id", streamId);
            return response;
        }

        if (command == "set_transport_notes")
        {
            const auto bpm = object->hasProperty("bpm")
                ? static_cast<double>(object->getProperty("bpm")) : 120.0;
            const auto ticksPerBeat = object->hasProperty("ticks_per_beat")
                ? static_cast<int>(object->getProperty("ticks_per_beat")) : 480;
            const auto loopEnabled = object->hasProperty("loop_enabled")
                ? static_cast<bool>(object->getProperty("loop_enabled")) : false;
            const auto loopStartTick = object->hasProperty("loop_start_tick")
                ? static_cast<int64_t>(static_cast<double>(object->getProperty("loop_start_tick"))) : int64_t(0);
            const auto loopEndTick = object->hasProperty("loop_end_tick")
                ? static_cast<int64_t>(static_cast<double>(object->getProperty("loop_end_tick"))) : int64_t(0);
            const auto notesVar = object->getProperty("notes");
            const auto controllerEventsVar = object->getProperty("controller_events");

            std::vector<TransportNote> notes;
            std::vector<TransportControllerEvent> controllerEvents;
            if (auto* notesArray = notesVar.getArray())
            {
                notes.reserve(static_cast<size_t>(notesArray->size()));
                for (const auto& noteVar : *notesArray)
                {
                    auto* noteObj = noteVar.getDynamicObject();
                    if (noteObj == nullptr) continue;
                    TransportNote note;
                    note.startTick = static_cast<int>(noteObj->getProperty("start_tick"));
                    note.endTick = static_cast<int>(noteObj->getProperty("end_tick"));
                    note.pitch = clampMidiNote(static_cast<int>(noteObj->getProperty("pitch")));
                    note.velocity = juce::jlimit(1, 127, static_cast<int>(noteObj->getProperty("velocity")));
                    note.channel = clampMidiChannel(
                        noteObj->hasProperty("channel")
                            ? static_cast<int>(noteObj->getProperty("channel"))
                            : kDefaultMidiChannel);
                    notes.push_back(note);
                }
            }

            if (auto* controllerArray = controllerEventsVar.getArray())
            {
                controllerEvents.reserve(static_cast<size_t>(controllerArray->size()));
                for (const auto& controllerVar : *controllerArray)
                {
                    auto* controllerObj = controllerVar.getDynamicObject();
                    if (controllerObj == nullptr)
                        continue;

                    TransportControllerEvent event;
                    event.tick = static_cast<int>(controllerObj->hasProperty("tick")
                        ? controllerObj->getProperty("tick")
                        : juce::var(0));
                    event.controller = juce::jlimit(0,
                                                    127,
                                                    static_cast<int>(controllerObj->hasProperty("control")
                                                        ? controllerObj->getProperty("control")
                                                        : juce::var(0)));
                    event.value = juce::jlimit(0,
                                               127,
                                               static_cast<int>(controllerObj->hasProperty("value")
                                                   ? controllerObj->getProperty("value")
                                                   : juce::var(0)));
                    event.channel = clampMidiChannel(controllerObj->hasProperty("channel")
                        ? static_cast<int>(controllerObj->getProperty("channel"))
                        : kDefaultMidiChannel);
                    controllerEvents.push_back(event);
                }
            }

            {
                juce::ScopedLock lock(pluginLock);
                inProcessTransport.notes = std::move(notes);
                inProcessTransport.controllerEvents = std::move(controllerEvents);
                inProcessTransport.bpm = juce::jmax(1.0, bpm);
                inProcessTransport.ticksPerBeat = juce::jmax(1, ticksPerBeat);
                inProcessTransport.loopEnabled = loopEnabled;
                inProcessTransport.loopStartTick = loopStartTick;
                inProcessTransport.loopEndTick = loopEndTick;
            }

            auto response = makeResponse(true, "Transport notes updated");
            appendStatusFields(response, true);
            setResponseField(response, "note_count", static_cast<int>(inProcessTransport.notes.size()));
            setResponseField(response, "controller_event_count", static_cast<int>(inProcessTransport.controllerEvents.size()));
            return response;
        }

        if (command == "start_inprocess_transport")
        {
            const auto startTick = object->hasProperty("start_tick")
                ? static_cast<int64_t>(static_cast<double>(object->getProperty("start_tick")))
                : int64_t(0);

            {
                juce::ScopedLock lock(pluginLock);
                inProcessTransport.positionFrame = inProcessTransport.tickToFrame(
                    startTick, currentSampleRate);
                inProcessTransport.running = true;
                audioEngine.running = false;
                audioEngine.bootstrapPending = false;
                // Clear any leftover scheduled events from the old IPC-based path
                clearScheduledMidiEvents();
                renderedSampleFrames.store(0);
            }

            auto response = makeResponse(true, "In-process transport started");
            appendStatusFields(response, true);
            setResponseField(response, "start_tick", static_cast<double>(startTick));
            setResponseField(response, "position_frame", static_cast<double>(inProcessTransport.positionFrame));
            return response;
        }

        if (command == "stop_inprocess_transport")
        {
            {
                juce::ScopedLock lock(pluginLock);
                inProcessTransport.running = false;
                enqueuePanicMessages(0);
            }

            auto response = makeResponse(true, "In-process transport stopped");
            appendStatusFields(response, true);
            return response;
        }

        if (command == "set_audio_engine_state")
        {
            const auto bpm = object->hasProperty("bpm")
                ? static_cast<double>(object->getProperty("bpm")) : 120.0;
            const auto ticksPerBeat = object->hasProperty("ticks_per_beat")
                ? static_cast<int>(object->getProperty("ticks_per_beat")) : 480;
            const auto loopEnabled = object->hasProperty("loop_enabled")
                ? static_cast<bool>(object->getProperty("loop_enabled")) : false;
            const auto loopStartTick = object->hasProperty("loop_start_tick")
                ? static_cast<int64_t>(static_cast<double>(object->getProperty("loop_start_tick"))) : int64_t(0);
            const auto loopEndTick = object->hasProperty("loop_end_tick")
                ? static_cast<int64_t>(static_cast<double>(object->getProperty("loop_end_tick"))) : int64_t(0);
            const auto metronomeEnabled = object->hasProperty("metronome_enabled")
                ? static_cast<bool>(object->getProperty("metronome_enabled")) : false;
            const auto preserveTransport = object->hasProperty("preserve_transport")
                ? static_cast<bool>(object->getProperty("preserve_transport")) : false;
            const auto masterVolume = object->hasProperty("master_volume")
                ? static_cast<float>(static_cast<double>(object->getProperty("master_volume")))
                : 1.0f;
            const auto masterFxBypassed = object->hasProperty("master_fx_bypassed")
                && static_cast<bool>(object->getProperty("master_fx_bypassed"));

            juce::Array<juce::var> trackErrors;
            juce::String error;
            {
                if (!configureAudioEngine(
                        object->getProperty("tracks"),
                        object->getProperty("shared_fx_buses"),
                        masterVolume,
                        object->getProperty("master_fx_chain"),
                        masterFxBypassed,
                        bpm,
                        ticksPerBeat,
                        loopEnabled,
                        loopStartTick,
                        loopEndTick,
                        metronomeEnabled,
                        preserveTransport,
                        trackErrors,
                        error, object->getProperty("mix_dynamics")))
                {
                    auto failedResponse = makeResponse(false, error.isNotEmpty() ? error : "Could not configure audio engine");
                    if (!trackErrors.isEmpty())
                        setResponseField(failedResponse, "track_errors", juce::var(trackErrors));
                    return failedResponse;
                }
            }

            auto response = makeResponse(true, "Audio engine state updated");
            appendStatusFields(response, true);
            setResponseField(response, "track_count", static_cast<int>(audioEngine.tracks.size()));
            if (!trackErrors.isEmpty())
                setResponseField(response, "track_errors", juce::var(trackErrors));
            return response;
        }

        if (command == "set_audio_engine_transport")
        {
            const auto bpm = object->hasProperty("bpm")
                ? static_cast<double>(object->getProperty("bpm")) : audioEngine.bpm;
            const auto ticksPerBeat = object->hasProperty("ticks_per_beat")
                ? static_cast<int>(object->getProperty("ticks_per_beat")) : audioEngine.ticksPerBeat;
            const auto loopEnabled = object->hasProperty("loop_enabled")
                ? static_cast<bool>(object->getProperty("loop_enabled")) : audioEngine.loopEnabled;
            const auto loopStartTick = object->hasProperty("loop_start_tick")
                ? static_cast<int64_t>(static_cast<double>(object->getProperty("loop_start_tick"))) : audioEngine.loopStartTick;
            const auto loopEndTick = object->hasProperty("loop_end_tick")
                ? static_cast<int64_t>(static_cast<double>(object->getProperty("loop_end_tick"))) : audioEngine.loopEndTick;
            const auto metronomeEnabled = object->hasProperty("metronome_enabled")
                ? static_cast<bool>(object->getProperty("metronome_enabled")) : audioEngine.metronomeEnabled;

            {
                juce::ScopedLock lock(pluginLock);
                const auto sampleRate = juce::jmax(1.0, currentSampleRate);
                const auto preservedTick = audioEngine.frameToTickDouble(audioEngine.positionFrame, sampleRate);

                audioEngine.bpm = juce::jmax(1.0, bpm);
                audioEngine.ticksPerBeat = juce::jmax(1, ticksPerBeat);
                audioEngine.loopEnabled = loopEnabled;
                audioEngine.loopStartTick = loopStartTick;
                audioEngine.loopEndTick = loopEndTick;
                audioEngine.metronomeEnabled = metronomeEnabled;

                if (currentSampleRate > 0.0 && currentBlockSize > 0)
                    prepareAudioEngineMetronome();

                auto targetFrame = audioEngine.tickToFrame(static_cast<int64_t>(std::llround(preservedTick)), sampleRate);
                const auto loopStartFrame = audioEngine.tickToFrame(audioEngine.loopStartTick, sampleRate);
                const auto loopEndFrame = audioEngine.tickToFrame(audioEngine.loopEndTick, sampleRate);
                if (audioEngine.loopEnabled && loopEndFrame > loopStartFrame
                    && (targetFrame < loopStartFrame || targetFrame >= loopEndFrame))
                {
                    targetFrame = loopStartFrame;
                }

                audioEngine.positionFrame = juce::jmax<int64_t>(0, targetFrame);
                clearAudioEngineTailState();
                if (audioEngine.running)
                {
                    prepareTransportStart();
                    audioEngine.bootstrapPending = true;
                }
            }

            auto response = makeResponse(true, "Audio engine transport updated");
            appendStatusFields(response, true);
            return response;
        }

        if (command == "set_audio_engine_track_parameters")
        {
            const auto trackIndex = static_cast<int>(object->hasProperty("track_index")
                ? object->getProperty("track_index") : juce::var(-1));
            if (!juce::isPositiveAndBelow(trackIndex, audioEngineTrackCount.load(std::memory_order_acquire)))
                return makeResponse(false, "Invalid audio engine track index");

            juce::String error;
            std::vector<ParameterValueUpdate> parameterUpdates;
            if (!parseRequestedParameterValues(object->getProperty("parameters"), parameterUpdates, error))
                return makeResponse(false, error.isNotEmpty() ? error : "Could not update track parameters");

            queueAudioEngineTrackParameterUpdate(
                trackIndex,
                parameterUpdates,
                object->hasProperty("parameter_signature")
                    ? std::optional<juce::String>(object->getProperty("parameter_signature").toString().trim())
                    : std::nullopt
            );

            auto response = makeResponse(true, "Audio engine track parameters queued");
            setResponseField(response, "queued_parameter_count", static_cast<int>(parameterUpdates.size()));
            return response;
        }

        if (command == "set_audio_engine_track_notes")
        {
            const auto trackIndex = static_cast<int>(object->hasProperty("track_index")
                ? object->getProperty("track_index") : juce::var(-1));

            juce::String error;
            int noteCount = 0;
            {
                juce::ScopedLock lock(pluginLock);
                if (!updateAudioEngineTrackNotes(trackIndex,
                                                object->getProperty("notes"),
                                                object->getProperty("controller_events"),
                                                error,
                                                noteCount))
                    return makeResponse(false, error.isNotEmpty() ? error : "Could not update audio engine track notes");
            }

            auto response = makeResponse(true, "Audio engine track notes updated");
            setResponseField(response, "track_index", trackIndex);
            setResponseField(response, "note_count", noteCount);
            return response;
        }

        if (command == "set_audio_engine_track_mix_state")
        {
            const auto trackIndex = static_cast<int>(object->hasProperty("track_index")
                ? object->getProperty("track_index") : juce::var(-1));
            const auto volume = object->hasProperty("volume")
                ? static_cast<float>(static_cast<double>(object->getProperty("volume")))
                : 1.0f;
            const auto outputGainDb = object->hasProperty("output_gain_db")
                ? static_cast<float>(static_cast<double>(object->getProperty("output_gain_db")))
                : 0.0f;
            const auto pan = object->hasProperty("pan")
                ? static_cast<float>(static_cast<double>(object->getProperty("pan")))
                : 0.0f;
            const auto audible = !object->hasProperty("audible")
                || static_cast<bool>(object->getProperty("audible"));

            juce::String error;
            {
                juce::ScopedLock lock(pluginLock);
                if (!updateAudioEngineTrackMixState(trackIndex, volume, outputGainDb, pan, audible, error))
                    return makeResponse(false, error.isNotEmpty() ? error : "Could not update audio engine track mix");
            }

            auto response = makeResponse(true, "Audio engine track mix updated");
            setResponseField(response, "track_index", trackIndex);
            return response;
        }

        if (command == "set_audio_engine_track_state")
        {
            const auto trackIndex = static_cast<int>(object->hasProperty("track_index")
                ? object->getProperty("track_index") : juce::var(-1));
            const auto path = object->getProperty("path").toString().trim();
            const auto stateMtimeNs = object->hasProperty("state_mtime_ns")
                ? static_cast<int64_t>(static_cast<double>(object->getProperty("state_mtime_ns")))
                : int64_t(0);

            juce::ScopedLock lock(pluginLock);
            if (!juce::isPositiveAndBelow(trackIndex, static_cast<int>(audioEngine.tracks.size())))
                return makeResponse(false, "Invalid audio engine track index");

            auto& track = audioEngine.tracks[static_cast<size_t>(trackIndex)];
            if (track.plugin == nullptr)
                return makeResponse(false, "Audio engine track has no plugin loaded");

            discardQueuedAudioEngineTrackParameterUpdate(trackIndex);

            if (path.isEmpty())
                return makeResponse(false, "Missing state path");

            const auto stateFile = juce::File(path);
            if (!stateFile.existsAsFile())
                return makeResponse(false, "State file not found");

            if (!loadPluginStateIntoInstance(*track.plugin, stateFile))
                return makeResponse(false, "Could not load plugin state into audio engine track");

            track.statePath = path;
            track.stateMtimeNs = stateMtimeNs;
            track.parameterSignature = {};

            // Apply parameter overlay if provided.
            if (object->hasProperty("parameters"))
            {
                juce::String error;
                int appliedCount = 0;
                juce::StringArray unmatchedParameters;
                applyRequestedParameterValuesToPlugin(
                    *track.plugin,
                    object->getProperty("parameters"),
                    error, appliedCount, unmatchedParameters);
                track.parameterSignature = parameterPayloadSignature(object->getProperty("parameters"));
            }

            auto response = makeResponse(true, "Audio engine track state loaded");
            appendStatusFields(response);
            setResponseField(response, "state_path", stateFile.getFullPathName());
            return response;
        }

        if (command == "seek_audio_engine")
        {
            const auto startTick = object->hasProperty("start_tick")
                ? static_cast<int64_t>(static_cast<double>(object->getProperty("start_tick")))
                : int64_t(0);

            if (shouldDeferAudioEngineTransportMutation())
            {
                queueAudioEngineSeek(startTick);

                auto response = makeResponse(true, "Audio engine seek queued");
                appendStatusFields(response, true);
                setResponseField(response, "start_tick", static_cast<double>(startTick));
                return response;
            }

            {
                juce::ScopedLock lock(pluginLock);
                if (currentSampleRate <= 0.0 || currentBlockSize <= 0)
                    return makeResponse(false, "Audio device is not ready");

                applyAudioEngineSeekLocked(startTick);
                markAudioEngineSeekAppliedLocked(startTick);
            }

            auto response = makeResponse(true, "Audio engine seek updated");
            appendStatusFields(response, true);
            setResponseField(response, "start_tick", static_cast<double>(startTick));
            setResponseField(response, "position_frame", static_cast<double>(audioEngine.positionFrame));
            return response;
        }

        if (command == "start_audio_engine")
        {
            const auto startTick = object->hasProperty("start_tick")
                ? static_cast<int64_t>(static_cast<double>(object->getProperty("start_tick")))
                : int64_t(0);

            {
                juce::ScopedLock lock(pluginLock);
                if (audioEngine.tracks.empty() && !audioEngine.metronomeEnabled)
                    return makeResponse(false, "Audio engine has no tracks");
                if (currentSampleRate <= 0.0 || currentBlockSize <= 0)
                    return makeResponse(false, "Audio device is not ready");

                const auto loopStartFrame = audioEngine.tickToFrame(audioEngine.loopStartTick, currentSampleRate);
                const auto loopEndFrame = audioEngine.tickToFrame(audioEngine.loopEndTick, currentSampleRate);
                auto targetFrame = audioEngine.tickToFrame(startTick, currentSampleRate);
                if (audioEngine.loopEnabled && loopEndFrame > loopStartFrame
                    && (targetFrame < loopStartFrame || targetFrame >= loopEndFrame))
                {
                    targetFrame = loopStartFrame;
                }

                graphTransportEnabled.store(false);
                inProcessTransport.running = false;
                clearScheduledMidiEvents();
                prepareTransportStart();
                clearAudioEngineTailState();
                audioEngine.positionFrame = juce::jmax<int64_t>(0, targetFrame);
                audioEngine.running = true;
                audioEngine.bootstrapPending = true;
                renderedSampleFrames.store(0);
                refreshRealtimeTransportSnapshot();
            }

            auto response = makeResponse(true, "Audio engine started");
            appendStatusFields(response, true);
            setResponseField(response, "start_tick", static_cast<double>(startTick));
            setResponseField(response, "position_frame", static_cast<double>(audioEngine.positionFrame));
            return response;
        }

        if (command == "stop_audio_engine")
        {
            const auto allowTail = object->hasProperty("allow_tail")
                ? static_cast<bool>(object->getProperty("allow_tail"))
                : false;
            stopAudioEngineDirect(allowTail);

            auto response = makeResponse(true, "Audio engine stopped");
            appendStatusFields(response, true);
            return response;
        }

        if (command == "configure_audio_device")
        {
            if (!audioInitialised)
                return makeResponse(false, "Audio device is not ready");

            const auto requestedType = object->hasProperty("audio_device_type")
                ? object->getProperty("audio_device_type").toString().trim()
                : juce::String();
            const auto requestedOutputName = object->hasProperty("audio_device_name")
                ? object->getProperty("audio_device_name").toString().trim()
                : juce::String();
            const auto requestedSampleRate = object->hasProperty("sample_rate")
                ? static_cast<double>(object->getProperty("sample_rate"))
                : 0.0;
            const auto requestedBufferSize = object->hasProperty("buffer_size")
                ? static_cast<int>(object->getProperty("buffer_size"))
                : 0;

            if (requestedType.isNotEmpty() && !applyAudioDeviceType(requestedType, true))
                return makeResponse(false, "Could not switch audio driver backend to \"" + requestedType + "\"");

            auto* device = deviceManager.getCurrentAudioDevice();
            if (device == nullptr)
                return makeResponse(false, "Audio device is not ready");

            auto setup = deviceManager.getAudioDeviceSetup();
            bool changed = false;

            if (requestedOutputName.isNotEmpty())
            {
                const auto canonicalName = canonicalAudioOutputDeviceName(requestedOutputName);
                if (canonicalName.isEmpty())
                    return makeResponse(false, "Could not resolve audio output device \"" + requestedOutputName + "\"");

                if (!setup.outputDeviceName.equalsIgnoreCase(canonicalName))
                {
                    setup.outputDeviceName = canonicalName;
                    appSettings.setValue("audio_output_device_name", canonicalName);
                    changed = true;
                }
            }

            if (requestedSampleRate > 0.0)
            {
                bool matched = false;
                for (const auto rate : device->getAvailableSampleRates())
                {
                    if (std::abs(rate - requestedSampleRate) < 0.1)
                    {
                        if (std::abs(setup.sampleRate - rate) >= 0.1)
                        {
                            setup.sampleRate = rate;
                            appSettings.setValue("audio_sample_rate", rate);
                            changed = true;
                        }
                        matched = true;
                        break;
                    }
                }

                if (!matched)
                    return makeResponse(false, "Unsupported sample rate requested.");
            }

            if (requestedBufferSize > 0)
            {
                bool matched = false;
                for (const auto size : device->getAvailableBufferSizes())
                {
                    if (size == requestedBufferSize)
                    {
                        if (setup.bufferSize != size)
                        {
                            setup.bufferSize = size;
                            appSettings.setValue("audio_buffer_size", size);
                            changed = true;
                        }
                        matched = true;
                        break;
                    }
                }

                if (!matched)
                    return makeResponse(false, "Unsupported audio buffer size requested.");
            }

            if (changed)
            {
                const auto error = deviceManager.setAudioDeviceSetup(setup, true);
                if (error.isNotEmpty())
                    return makeResponse(false, error);

                preparePluginForPlayback();
            }

            updateDeviceBoxes();
            updateDeviceLabel();

            auto response = makeResponse(true, changed ? "Audio device updated" : "Audio device unchanged");
            appendStatusFields(response);
            return response;
        }

        if (command == "schedule_midi")
        {
            const auto baseOffsetFrames = juce::jmax<int64_t>(
                0,
                static_cast<int64_t>(object->hasProperty("base_offset_frames")
                    ? static_cast<double>(object->getProperty("base_offset_frames"))
                    : 0.0)
            );
            const auto loopEpoch = juce::jmax<int64_t>(
                0,
                static_cast<int64_t>(object->hasProperty("loop_epoch")
                    ? static_cast<double>(object->getProperty("loop_epoch"))
                    : 0.0)
            );
            const auto clearChannelsVar = object->getProperty("clear_channels");
            const auto resetChannelsVar = object->getProperty("reset_channels");
            const auto eventsVar = object->getProperty("events");
            if (!eventsVar.isArray())
                return makeResponse(false, "schedule_midi requires an events array");
            const auto currentFrame = renderedSampleFrames.load();
            const auto resetFrame = currentFrame + baseOffsetFrames;
            juce::Array<int> resetChannels;

            if (clearChannelsVar.isArray())
            {
                if (auto* clearArray = clearChannelsVar.getArray())
                {
                    for (const auto& channelVar : *clearArray)
                    {
                        const auto channel = clampMidiChannel(static_cast<int>(channelVar));
                        clearScheduledMidiEvents(channel, loopEpoch, resetFrame);
                    }
                }
            }

            if (resetChannelsVar.isArray())
            {
                if (auto* resetArray = resetChannelsVar.getArray())
                {
                    for (const auto& channelVar : *resetArray)
                    {
                        const auto channel = clampMidiChannel(static_cast<int>(channelVar));
                        clearScheduledMidiEvents(channel, loopEpoch, resetFrame);
                        resetChannels.addIfNotAlreadyThere(channel);
                    }
                }
            }

            int scheduledCount = 0;
            if (auto* array = eventsVar.getArray())
            {
                juce::ScopedLock lock(scheduledMidiLock);
                for (const auto channel : resetChannels)
                    scheduledCount += appendScheduledPanicEvents(scheduledMidiEvents, channel, resetFrame, loopEpoch);
                for (const auto& eventVar : *array)
                {
                    auto* eventObject = eventVar.getDynamicObject();
                    if (eventObject == nullptr)
                        continue;

                    const auto type = eventObject->getProperty("type").toString().trim().toLowerCase();
                    const auto channel = clampMidiChannel(static_cast<int>(eventObject->hasProperty("channel")
                                                                               ? eventObject->getProperty("channel")
                                                                               : juce::var(kDefaultMidiChannel)));
                    const auto note = clampMidiNote(static_cast<int>(eventObject->hasProperty("note")
                                                                         ? eventObject->getProperty("note")
                                                                         : juce::var(60)));
                    const auto velocity = clampMidiVelocity(static_cast<float>(eventObject->hasProperty("velocity")
                                                                                  ? static_cast<double>(eventObject->getProperty("velocity"))
                                                                                  : 0.0));
                    const auto controller = juce::jlimit(
                        0,
                        127,
                        static_cast<int>(eventObject->hasProperty("control")
                            ? eventObject->getProperty("control")
                            : juce::var(0))
                    );
                    const auto controllerValue = juce::jlimit(
                        0,
                        127,
                        static_cast<int>(eventObject->hasProperty("value")
                            ? eventObject->getProperty("value")
                            : juce::var(0))
                    );
                    const auto sampleOffset = juce::jmax<int64_t>(
                        0,
                        static_cast<int64_t>(eventObject->hasProperty("sample_offset")
                            ? static_cast<double>(eventObject->getProperty("sample_offset"))
                            : 0.0)
                    );
                    const auto priority = static_cast<int>(eventObject->hasProperty("priority")
                        ? eventObject->getProperty("priority")
                        : juce::var(0));

                    juce::MidiMessage message;
                    if (type == "note_on")
                        message = juce::MidiMessage::noteOn(channel, note, velocity);
                    else if (type == "note_off")
                        message = juce::MidiMessage::noteOff(channel, note, velocity);
                    else if (type == "control_change")
                        message = juce::MidiMessage::controllerEvent(channel, controller, controllerValue);
                    else
                        continue;

                    const auto targetFrame = currentFrame + baseOffsetFrames + sampleOffset;
                    scheduledMidiEvents.add({
                        targetFrame,
                        priority,
                        scheduledMidiSequence.fetch_add(1),
                        loopEpoch,
                        message,
                    });
                    ++scheduledCount;
                }
            }

            auto response = makeResponse(true, "Scheduled MIDI events");
            appendStatusFields(response);
            setResponseField(response, "scheduled_count", scheduledCount);
            setResponseField(response, "base_offset_frames", static_cast<double>(baseOffsetFrames));
            return response;
        }

        if (command == "render_audio")
        {
            if (pluginInstance == nullptr)
                return makeResponse(false, "No plugin loaded");

            juce::String loadedPluginPathSnapshot;
            {
                juce::ScopedLock lock(pluginLock);
                loadedPluginPathSnapshot = loadedPluginPath;
            }

            const auto requestedFrames = static_cast<int>(object->hasProperty("frames")
                ? object->getProperty("frames")
                : juce::var(currentBlockSize));
            const auto frames = juce::jlimit(1, 4096, requestedFrames);
            auto response = renderOfflineAudioBlock(frames, object->getProperty("input_buses"));
            setResponseField(response, "plugin_loaded", pluginInstance != nullptr);
            setResponseField(response, "plugin_name", pluginDescription.name);
            setResponseField(response, "plugin_path",
                             normaliseVst3PathForSettings(loadedPluginPathSnapshot));
            setResponseField(response, "editor_open", editorWindow != nullptr && editorWindow->isVisible());
            setResponseField(response, "sample_rate", currentSampleRate);
            setResponseField(response, "buffer_size", currentBlockSize);
            setResponseField(response, "command_port", getActiveCommandPort());
            setResponseField(response, "bridge_mode", bridgeMode);
            setResponseField(response, "input_buses", describeBuses(true));
            setResponseField(response, "frames", frames);
            return response;
        }

        if (command == "render_plugin_graph")
        {
            const auto requestedFrames = static_cast<int>(object->hasProperty("frames")
                ? object->getProperty("frames")
                : juce::var(currentBlockSize));
            const auto frames = juce::jlimit(1, 262144, requestedFrames);
            auto response = renderOfflinePluginGraph(object->getProperty("tracks"), frames);
            setResponseField(response, "sample_rate", currentSampleRate);
            setResponseField(response, "buffer_size", currentBlockSize);
            setResponseField(response, "frames", frames);
            return response;
        }

        if (command == "quit")
        {
            juce::JUCEApplication::getInstance()->systemRequestedQuit();
            return makeResponse(true, "Quit requested");
        }

        return makeResponse(false, "Unknown command: " + command);
    }

    void appendStatusFields(juce::var& response,
                            bool lightweight = false,
                            bool includePluginParameters = false) const
    {
        bool pluginIsInstrument = false;
        bool pluginIsEffect = false;
        juce::String pluginCategory = pluginDescription.category;
        juce::String loadedPluginPathSnapshot;
        juce::StringArray parameterNames;
        juce::Array<juce::var> parameters;
        juce::String audioDeviceType;
        juce::String audioDeviceName;
        juce::StringArray availableAudioDeviceTypes;
        juce::StringArray availableAudioOutputDevices;
        juce::Array<juce::var> availableAudioSampleRates;
        juce::Array<juce::var> availableAudioBufferSizes;
        juce::Array<juce::var> graphSlots;
        float currentPluginOutputPeakLevel = 0.0f;

        {
            juce::ScopedLock lock(pluginLock);
            currentPluginOutputPeakLevel = pluginOutputPeakLevel;
            loadedPluginPathSnapshot = loadedPluginPath;
            if (pluginInstance != nullptr)
            {
                pluginIsInstrument = pluginDescription.isInstrument
                    || (pluginInstance->acceptsMidi() && pluginInstance->getTotalNumInputChannels() == 0);
                pluginIsEffect = !pluginIsInstrument;

                if (!lightweight || includePluginParameters)
                {
                    auto pluginParameters = pluginInstance->getParameters();
                    for (int index = 0; index < pluginParameters.size(); ++index)
                    {
                        auto* parameter = pluginParameters[index];
                        if (parameter == nullptr)
                            continue;

                        auto parameterName = parameter->getName(256).trim();
                        if (parameterName.isEmpty())
                            parameterName = "Param " + juce::String(index + 1);

                        auto* parameterObject = new juce::DynamicObject();
                        parameterObject->setProperty("index", index);
                        parameterObject->setProperty("name", parameterName);
                        parameterObject->setProperty("label", parameter->getLabel().trim());
                        parameterObject->setProperty("normalized_value", parameter->getValue());
                        parameters.add(juce::var(parameterObject));
                        parameterNames.addIfNotAlreadyThere(parameterName);
                    }
                }
            }
            for (int index = 0; index < static_cast<int>(persistentGraphSlots.size()); ++index)
            {
                const auto& slot = persistentGraphSlots[static_cast<size_t>(index)];
                if (slot.plugin == nullptr)
                    continue;
                auto* slotObject = new juce::DynamicObject();
                slotObject->setProperty("slot_index", index);
                slotObject->setProperty("peak_level", slot.peakLevel);
                if (!lightweight)
                {
                    slotObject->setProperty("name", slot.name);
                    slotObject->setProperty("plugin_path", slot.pluginPath);
                    slotObject->setProperty("state_path", slot.statePath);
                    slotObject->setProperty("gain", slot.gain);
                    slotObject->setProperty("pan", slot.pan);
                    slotObject->setProperty("fx_count", static_cast<int>(slot.fxChain.size()));
                }
                graphSlots.add(juce::var(slotObject));
            }
        }

        {
            const juce::ScopedLock lock(statusSnapshotLock);
            audioDeviceType = cachedAudioDeviceType;
            audioDeviceName = cachedAudioDeviceName;
            if (!lightweight)
            {
                availableAudioDeviceTypes = cachedAvailableAudioDeviceTypes;
                availableAudioOutputDevices = cachedAvailableAudioOutputDevices;
                availableAudioSampleRates = cachedAvailableAudioSampleRates;
                availableAudioBufferSizes = cachedAvailableAudioBufferSizes;
            }
        }

        setResponseField(response, "plugin_loaded", pluginInstance != nullptr);
        setResponseField(response, "plugin_name", pluginDescription.name);
        setResponseField(response, "plugin_path",
                         normaliseVst3PathForSettings(loadedPluginPathSnapshot));
        if (!lightweight)
        {
            setResponseField(response, "plugin_is_instrument", pluginIsInstrument);
            setResponseField(response, "plugin_is_effect", pluginIsEffect);
            setResponseField(response, "plugin_category", pluginCategory);
        }
        if (!lightweight || includePluginParameters)
        {
            setResponseField(response, "parameter_names", juce::var(parameterNames));
            setResponseField(response, "plugin_parameters", juce::var(parameters));
        }
        const bool editorWindowPresent = editorWindow != nullptr;
        const bool editorVisible = editorWindowPresent && editorWindow->isVisible();
        const bool graphEditorVisible = graphEditorWindow != nullptr && graphEditorWindow->isVisible();
        setResponseField(response, "editor_open", editorVisible);

        setResponseField(response, "state_generation", pluginStateGeneration.load(std::memory_order_relaxed));
        setResponseField(response, "sample_rate", currentSampleRate);
        setResponseField(response, "buffer_size", currentBlockSize);
        setResponseField(response, "rendered_sample_frames", static_cast<double>(renderedSampleFrames.load()));
        setResponseField(response, "command_port", getActiveCommandPort());
        setResponseField(response, "bridge_mode", bridgeMode);
        setResponseField(response, "plugin_output_gain", pluginOutputGain.load());
        setResponseField(response, "plugin_output_pan", pluginOutputPan.load());
        setResponseField(response, "plugin_output_peak_level", currentPluginOutputPeakLevel);
        setResponseField(response, "graph_slot_count", static_cast<int>(graphSlots.size()));
        setResponseField(response, "graph_slots", juce::var(graphSlots));
        setResponseField(response, "graph_editor_slot", graphEditorSlotIndex);
        setResponseField(response, "graph_transport_enabled", static_cast<bool>(graphTransportEnabled.load()));
        if (!lightweight)
            setResponseField(response, "graph_editor_open", graphEditorVisible);
        setResponseField(response, "inprocess_transport_running", inProcessTransport.running);
        setResponseField(response, "inprocess_transport_position_frame",
                         static_cast<double>(inProcessTransport.positionFrame));
        juce::Array<juce::var> audioEngineTracks;
        for (int trackIndex = 0; trackIndex < static_cast<int>(audioEngine.tracks.size()); ++trackIndex)
        {
            const auto& track = audioEngine.tracks[static_cast<size_t>(trackIndex)];
            auto* trackObject = new juce::DynamicObject();
            trackObject->setProperty("track_index", trackIndex);
            trackObject->setProperty("peak_level", track.peakLevel);
            if (!lightweight)
            {
                trackObject->setProperty("name", track.name);
                trackObject->setProperty("track_type",
                    track.kind == AudioEngineTrackKind::audio ? "audio" : "instrument");
                trackObject->setProperty("plugin_path", track.pluginPath);
                trackObject->setProperty("note_count", static_cast<int>(track.notes.size()));
                trackObject->setProperty("clip_count", static_cast<int>(track.audioClips.size()));
            }
            audioEngineTracks.add(juce::var(trackObject));
        }
        setResponseField(response, "audio_engine_track_count", static_cast<int>(audioEngine.tracks.size()));
        setResponseField(response, "audio_engine_running", audioEngine.running);
        setResponseField(response, "audio_engine_tailing", audioEngine.tailStopping);
        setResponseField(response, "audio_engine_position_frame", static_cast<double>(audioEngine.positionFrame));
        setResponseField(response, "audio_engine_tracks", juce::var(audioEngineTracks));
        if (!lightweight)
        {
            setResponseField(response, "audio_engine_metronome_enabled", audioEngine.metronomeEnabled);
            setResponseField(response, "graph_scheduled_event_count", totalPersistentGraphScheduledEventCount());
            setResponseField(response, "input_buses", describeBuses(true));
            setResponseField(response, "output_buses", describeBuses(false));
            setResponseField(response, "audio_device_type", audioDeviceType);
            setResponseField(response, "audio_device_name", audioDeviceName);
            setResponseField(response, "available_audio_device_types", juce::var(availableAudioDeviceTypes));
            setResponseField(response, "available_audio_output_devices", juce::var(availableAudioOutputDevices));
            setResponseField(response, "available_audio_sample_rates", juce::var(availableAudioSampleRates));
            setResponseField(response, "available_audio_buffer_sizes", juce::var(availableAudioBufferSizes));
        }
        setResponseField(response, "audio_stream_enabled", static_cast<bool>(audioStreamEnabled.load()));
        setResponseField(response, "queued_audio_frames", queuedStreamAudioFrames(kMainAudioStreamId));
        setResponseField(response, "queued_audio_channels", queuedStreamAudioChannels(kMainAudioStreamId));
        setResponseField(response, "audio_queue_underruns", static_cast<double>(queuedStreamAudioUnderruns(kMainAudioStreamId)));
        if (!lightweight)
            setResponseField(response, "audio_streams", describeQueuedAudioStreams());
    }

    void configureButton(juce::TextButton& button, const juce::String& text)
    {
        addAndMakeVisible(button);
        button.setButtonText(text);
        button.addListener(this);
    }

    bool isUsableAudioDeviceType(const juce::AudioIODeviceType& type) const
    {
        return !type.getDeviceNames(false).isEmpty();
    }

    juce::String canonicalAudioDeviceTypeName(const juce::String& requestedType)
    {
        const auto target = requestedType.trim();
        if (target.isEmpty())
            return {};

        scanAvailableAudioDeviceTypes();
        for (auto* type : deviceManager.getAvailableDeviceTypes())
        {
            if (type == nullptr)
                continue;
            const auto typeName = type->getTypeName();
            if (typeName.equalsIgnoreCase(target))
                return typeName;
        }

        return {};
    }

    juce::String canonicalAudioOutputDeviceName(const juce::String& requestedName) const
    {
        const auto target = requestedName.trim();
        if (target.isEmpty())
            return {};

        scanAvailableAudioDeviceTypes();
        if (auto* type = deviceManager.getCurrentDeviceTypeObject())
        {
            for (const auto& deviceName : type->getDeviceNames(false))
            {
                if (deviceName.equalsIgnoreCase(target))
                    return deviceName;
            }
        }

        return {};
    }

    mutable double lastDeviceScanMs = -10000.0;
    void scanAvailableAudioDeviceTypes() const
    {
        // A single refresh used to enumerate all ASIO and WASAPI endpoints
        // separately for each combo, including the hidden host window.
        const auto now = juce::Time::getMillisecondCounterHiRes();
        if (now - lastDeviceScanMs < 2000.0)
            return;
        for (auto* type : const_cast<juce::AudioDeviceManager&>(deviceManager).getAvailableDeviceTypes())
        {
            if (type != nullptr)
                type->scanForDevices();
        }
        lastDeviceScanMs = juce::Time::getMillisecondCounterHiRes();
    }

    bool ensureFallbackAudioDeviceOpen()
    {
        if (!audioInitialised)
            return false;

        if (deviceManager.getCurrentAudioDevice() != nullptr)
            return true;
        scanAvailableAudioDeviceTypes();

        for (auto* type : deviceManager.getAvailableDeviceTypes())
        {
            if (type == nullptr || ! isUsableAudioDeviceType(*type))
                continue;

            const auto typeName = type->getTypeName();
            if (typeName.containsIgnoreCase("ASIO") || typeName.containsIgnoreCase("Exclusive"))
                continue;

            if (typeName == deviceManager.getCurrentAudioDeviceType())
                deviceManager.initialise(0, 2, nullptr, true, {}, nullptr);
            else
                deviceManager.setCurrentAudioDeviceType(typeName, false);
            if (deviceManager.getCurrentAudioDevice() != nullptr)
                return true;
        }

        return deviceManager.getCurrentAudioDevice() != nullptr;
    }

    bool applyAudioDeviceType(const juce::String& requestedType, bool treatAsChosenDevice)
    {
        if (!audioInitialised)
            return false;

        const auto typeName = canonicalAudioDeviceTypeName(requestedType);
        if (typeName.isEmpty())
            return false;

        if (! deviceManager.getCurrentAudioDeviceType().equalsIgnoreCase(typeName))
            deviceManager.setCurrentAudioDeviceType(typeName, treatAsChosenDevice);

        const auto activeType = deviceManager.getCurrentAudioDeviceType();
        if (treatAsChosenDevice && activeType.isNotEmpty())
            appSettings.setValue("audio_device_type", activeType);
        return activeType.equalsIgnoreCase(typeName);
    }

    void initialiseAudio()
    {
        audioInitialised = true;
        deviceManager.initialise(0, 2, nullptr, true, {}, nullptr);
        lastDeviceScanMs = juce::Time::getMillisecondCounterHiRes();
        ensureFallbackAudioDeviceOpen();
        deviceManager.addAudioCallback(this);
        deviceManager.addChangeListener(this);
        if (deviceManager.getCurrentAudioDevice() == nullptr)
            startTimer(2000);
    }

    void restoreAudioPreferences(double startupSampleRate,
                                 int startupBufferSize,
                                 const juce::String& startupDeviceType = {},
                                 const juce::String& startupOutputDeviceName = {})
    {
        if (!audioInitialised)
            return;

        scanAvailableAudioDeviceTypes();
        const auto preferredType = startupDeviceType.isNotEmpty()
            ? startupDeviceType.trim()
            : appSettings.getValue("audio_device_type").trim();
        const auto wantedRate = startupSampleRate > 0.0
            ? startupSampleRate
            : appSettings.getDoubleValue("audio_sample_rate", 0.0);
        const auto wantedBuffer = startupBufferSize > 0
            ? startupBufferSize
            : appSettings.getIntValue("audio_buffer_size", 0);
        const auto wantedOutputDevice = startupOutputDeviceName.isNotEmpty()
            ? startupOutputDeviceName.trim()
            : appSettings.getValue("audio_output_device_name").trim();
        // The default shared device is a fallback, not a new user selection.
        if (preferredType.isNotEmpty())
        {
            for (auto* type : deviceManager.getAvailableDeviceTypes())
                if (type && type->getTypeName().equalsIgnoreCase(preferredType) && wantedOutputDevice.isNotEmpty()
                    && !type->getDeviceNames(false).contains(wantedOutputDevice, true))
                    return;
            if (!applyAudioDeviceType(preferredType, false))
            {
                ensureFallbackAudioDeviceOpen();
                return;
            }
        }
        auto setup = deviceManager.getAudioDeviceSetup();
        if (wantedOutputDevice.isNotEmpty() && !setup.outputDeviceName.equalsIgnoreCase(wantedOutputDevice))
        {
            const auto name = canonicalAudioOutputDeviceName(wantedOutputDevice);
            if (name.isEmpty())
                return;
            setup.outputDeviceName = name;
            setup.inputDeviceName.clear();
            setup.sampleRate = 0;
            setup.bufferSize = 0;
            if (deviceManager.setAudioDeviceSetup(setup, false).isNotEmpty())
            {
                ensureFallbackAudioDeviceOpen();
                return;
            }
        }
        if (auto* device = deviceManager.getCurrentAudioDevice())
        {
            const auto original = deviceManager.getAudioDeviceSetup();
            setup = original;
            if (wantedRate > 0 && device->getAvailableSampleRates().contains(wantedRate))
                setup.sampleRate = wantedRate;
            if (wantedBuffer > 0 && device->getAvailableBufferSizes().contains(wantedBuffer))
                setup.bufferSize = wantedBuffer;
            if (setup != original && deviceManager.setAudioDeviceSetup(setup, false).isNotEmpty())
                deviceManager.setAudioDeviceSetup(original, false);
        }
        ensureFallbackAudioDeviceOpen();
    }

    void updateOutputDeviceBox()
    {
        if (bridgeMode)
            return;

        scanAvailableAudioDeviceTypes();
        outputDeviceBox.clear(juce::dontSendNotification);

        juce::String currentDeviceName;
        if (auto* device = deviceManager.getCurrentAudioDevice())
            currentDeviceName = device->getName();

        int selectedId = 0;
        int itemId = 1;
        if (auto* type = deviceManager.getCurrentDeviceTypeObject())
        {
            for (const auto& deviceName : type->getDeviceNames(false))
            {
                outputDeviceBox.addItem(deviceName, itemId);
                if (deviceName.equalsIgnoreCase(currentDeviceName))
                    selectedId = itemId;
                ++itemId;
            }
        }

        if (selectedId != 0)
            outputDeviceBox.setSelectedId(selectedId, juce::dontSendNotification);
        else if (outputDeviceBox.getNumItems() > 0)
            outputDeviceBox.setSelectedItemIndex(0, juce::dontSendNotification);

        outputDeviceBox.setEnabled(outputDeviceBox.getNumItems() > 0);
    }

    void updateDeviceTypeBox()
    {
        if (bridgeMode)
            return;

        scanAvailableAudioDeviceTypes();
        deviceTypeBox.clear(juce::dontSendNotification);

        const auto currentType = deviceManager.getCurrentAudioDeviceType();
        int selectedId = 0;
        int itemId = 1;

        for (auto* type : deviceManager.getAvailableDeviceTypes())
        {
            if (type == nullptr || ! isUsableAudioDeviceType(*type))
                continue;

            const auto typeName = type->getTypeName();
            deviceTypeBox.addItem(typeName, itemId);
            if (typeName.equalsIgnoreCase(currentType))
                selectedId = itemId;
            ++itemId;
        }

        if (selectedId != 0)
            deviceTypeBox.setSelectedId(selectedId, juce::dontSendNotification);
        else if (deviceTypeBox.getNumItems() > 0)
            deviceTypeBox.setSelectedItemIndex(0, juce::dontSendNotification);

        deviceTypeBox.setEnabled(deviceTypeBox.getNumItems() > 1);
    }

    void updateDeviceBoxes()
    {


        updateDeviceTypeBox();
        updateOutputDeviceBox();
        sampleRateBox.clear(juce::dontSendNotification);
        bufferSizeBox.clear(juce::dontSendNotification);

        if (bridgeMode)
        {
            const auto rateValue = juce::jmax(1, static_cast<int>(std::round(currentSampleRate)));
            const auto bufferValue = juce::jmax(64, currentBlockSize);
            sampleRateBox.addItem(juce::String(rateValue) + " Hz", rateValue);
            sampleRateBox.setSelectedId(rateValue, juce::dontSendNotification);
            bufferSizeBox.addItem(juce::String(bufferValue) + " samples", bufferValue);
            bufferSizeBox.setSelectedId(bufferValue, juce::dontSendNotification);
            refreshAudioStatusSnapshot();
            return;
        }

        if (auto* device = deviceManager.getCurrentAudioDevice())
        {
            int selectedRate = 0;
            int selectedBuffer = 0;
            for (const auto rate : device->getAvailableSampleRates())
            {
                const int value = static_cast<int>(std::round(rate));
                sampleRateBox.addItem(juce::String(value) + " Hz", value);
                if (std::abs(rate - device->getCurrentSampleRate()) < 0.1)
                    selectedRate = value;
            }
            for (const auto size : device->getAvailableBufferSizes())
            {
                bufferSizeBox.addItem(juce::String(size) + " samples", size);
                if (size == device->getCurrentBufferSizeSamples())
                    selectedBuffer = size;
            }
            if (selectedRate != 0)
                sampleRateBox.setSelectedId(selectedRate, juce::dontSendNotification);
            if (selectedBuffer != 0)
                bufferSizeBox.setSelectedId(selectedBuffer, juce::dontSendNotification);
        }

        refreshAudioStatusSnapshot();
    }

    void refreshAudioStatusSnapshot()
    {
        juce::String deviceType;
        juce::String deviceName;
        juce::StringArray availableDeviceTypes;
        juce::StringArray availableOutputDevices;
        juce::Array<juce::var> availableSampleRates;
        juce::Array<juce::var> availableBufferSizes;

        if (bridgeMode)
        {
            availableSampleRates.add(static_cast<int>(std::round(currentSampleRate)));
            availableBufferSizes.add(juce::jmax(64, currentBlockSize));
        }
        else if (audioInitialised)
        {
            scanAvailableAudioDeviceTypes();
            deviceType = deviceManager.getCurrentAudioDeviceType();

            if (auto* device = deviceManager.getCurrentAudioDevice())
            {
                deviceName = device->getName();
                for (const auto rate : device->getAvailableSampleRates())
                    availableSampleRates.add(static_cast<int>(std::round(rate)));
                for (const auto size : device->getAvailableBufferSizes())
                    availableBufferSizes.add(size);
            }

            for (auto* type : const_cast<juce::AudioDeviceManager&>(deviceManager).getAvailableDeviceTypes())
            {
                if (type == nullptr || !isUsableAudioDeviceType(*type))
                    continue;
                availableDeviceTypes.addIfNotAlreadyThere(type->getTypeName());
            }

            if (auto* type = deviceManager.getCurrentDeviceTypeObject())
                availableOutputDevices = type->getDeviceNames(false);
        }

        const juce::ScopedLock lock(statusSnapshotLock);
        cachedAudioDeviceType = deviceType;
        cachedAudioDeviceName = deviceName;
        cachedAvailableAudioDeviceTypes = availableDeviceTypes;
        cachedAvailableAudioOutputDevices = availableOutputDevices;
        cachedAvailableAudioSampleRates = availableSampleRates;
        cachedAvailableAudioBufferSizes = availableBufferSizes;
    }

    void updateDeviceLabel()
    {
        if (bridgeMode)
        {
            deviceLabel.setText(
                "Bridge render mode  "
                    + juce::String(static_cast<int>(std::round(currentSampleRate))) + " Hz"
                    + "  " + juce::String(currentBlockSize) + " samples",
                juce::dontSendNotification
            );
            return;
        }

        if (auto* device = deviceManager.getCurrentAudioDevice())
        {
            const auto currentType = deviceManager.getCurrentAudioDeviceType();
            deviceLabel.setText(
                "Audio: " + (currentType.isNotEmpty() ? currentType + "  |  " : juce::String())
                + device->getName()
                + "  " + juce::String(static_cast<int>(std::round(device->getCurrentSampleRate()))) + " Hz"
                + "  " + juce::String(device->getCurrentBufferSizeSamples()) + " samples",
                juce::dontSendNotification
            );
            return;
        }
        deviceLabel.setText("Audio: unavailable", juce::dontSendNotification);
    }

    void updateButtons()
    {
        const auto loaded = (pluginInstance != nullptr);
        loadButton.setEnabled(true);
        unloadButton.setEnabled(loaded);
        editorButton.setEnabled(loaded);
    }

    // AudioProcessorListener — detect preset / state changes in the main plugin.
    void audioProcessorParameterChanged(juce::AudioProcessor*, int, float) override
    {
        pluginStateGeneration.fetch_add(1, std::memory_order_relaxed);
    }
    void audioProcessorChanged(juce::AudioProcessor*, const juce::AudioProcessorListener::ChangeDetails&) override
    {
        pluginStateGeneration.fetch_add(1, std::memory_order_relaxed);
    }

    void buttonClicked(juce::Button* button) override
    {
        if (button == &browseButton)
        {
            fileChooser = std::make_unique<juce::FileChooser>("Select a VST3 plugin",
                                                              juce::File(pathEditor.getText().trim()),
                                                              "*.vst3");
            fileChooser->launchAsync(
                juce::FileBrowserComponent::openMode | juce::FileBrowserComponent::canSelectFiles,
                [this](const juce::FileChooser& chooser)
                {
                    const auto result = chooser.getResult();
                    if (result.exists())
                        pathEditor.setText(result.getFullPathName(), juce::dontSendNotification);
                    fileChooser.reset();
                }
            );
            return;
        }

        if (button == &loadButton)
        {
            loadPlugin(pathEditor.getText().trim());
            return;
        }

        if (button == &unloadButton)
        {
            unloadPlugin();
            return;
        }

        if (button == &editorButton)
        {
            openEditorWindow();
            return;
        }
    }

    void comboBoxChanged(juce::ComboBox* box) override
    {
        if (bridgeMode)
            return;
        const auto result = configureAudioDeviceDirect(box == &deviceTypeBox ? deviceTypeBox.getText() : juce::String(),
                                                       box == &outputDeviceBox ? outputDeviceBox.getText() : juce::String(),
                                                       box == &sampleRateBox ? sampleRateBox.getSelectedId() : 0,
                                                       box == &bufferSizeBox ? bufferSizeBox.getSelectedId() : 0);
        if (result.failed())
            statusLabel.setText(result.getErrorMessage(), juce::dontSendNotification);
    }

    void changeListenerCallback(juce::ChangeBroadcaster* source) override
    {
        if (source != &deviceManager || !audioInitialised || bridgeMode)
            return;
        // JUCE posts device-list changes to the message thread, including hot-plugs.
        // Never switch a working output when another interface appears.
        lastDeviceScanMs = juce::Time::getMillisecondCounterHiRes();
        if (deviceManager.getCurrentAudioDevice() != nullptr)
            stopTimer();
        else if (!isTimerRunning())
            startTimer(200);
        updateDeviceBoxes();
        updateDeviceLabel();
    }

    // Some drivers notify us of removal before a replacement output is ready.
    // Bound the retry rate even if a failed open generates more notifications.
    void timerCallback() override
    {
        if (deviceManager.getCurrentAudioDevice() == nullptr)
        {
            lastDeviceScanMs = -10000.0;
            if (!ensureFallbackAudioDeviceOpen())
            {
                startTimer(2000);
                return;
            }
        }
        stopTimer();
        updateDeviceBoxes();
        updateDeviceLabel();
    }

    void audioDeviceAboutToStart(juce::AudioIODevice* device) override
    {
        const juce::ScopedLock builder(graphBuilderLock);
        currentSampleRate = device != nullptr ? device->getCurrentSampleRate() : 44100.0;
        currentBlockSize = device != nullptr ? device->getCurrentBufferSizeSamples() : 512;
        keyboardState.reset();
        pluginMidi.ensureSize(32768);
        ensureScratchBufferSize(currentBlockSize);
        preparePluginForPlayback();
        preparePersistentPluginGraphForPlayback();
        prepareAudioEngineForPlayback();
        refreshRealtimeTransportSnapshot();
    }

    void audioDeviceStopped() override
    {
        const juce::ScopedLock builder(graphBuilderLock);
        releasePluginResources();
        releasePersistentPluginGraphResources();
        releaseAudioEngineResources();
        refreshRealtimeTransportSnapshot();
    }

    void audioDeviceIOCallbackWithContext(const float* const* /*inputChannelData*/,
                                          int /*numInputChannels*/,
                                          float* const* outputChannelData,
                                          int numOutputChannels,
                                          int numSamples,
                                          const juce::AudioIODeviceCallbackContext& /*context*/) override
    {
        const juce::ScopedNoDenormals noDenormals;
        const ScopedProfileSample profileSample(HostProfileSection::audioCallback);
        juce::AudioBuffer<float> buffer(outputChannelData, numOutputChannels, numSamples);
        buffer.clear();
        ensureScratchBufferSize(numSamples);

        // Only an explicit, exclusive hard reset may silence the stopped
        // graph. Never discard a running buffer on normal UI lock contention.
        if (const juce::ScopedTryLock ready(songResetGate); ready.isLocked())
        {
            const auto lockStartMicros = runtimeProfiler().isEnabled() ? profileNowMicroseconds() : 0;
            juce::ScopedLock lock(pluginLock);
            if (lockStartMicros > 0)
                runtimeProfiler().addSample(HostProfileSection::audioCallbackLockWait,
                                            profileNowMicroseconds() - lockStartMicros);
            auto* plugin = pluginInstance.get();
            if (plugin != nullptr)
            {
                auto& midi = pluginMidi;
                midi.clear();
                keyboardState.processNextMidiBuffer(midi, 0, numSamples, true);
                appendPendingMidiMessages(midi);
                if (inProcessTransport.running)
                    inProcessTransport.generateMidi(midi, numSamples, currentSampleRate);
                else
                    appendScheduledMidiMessages(midi, numSamples);
                plugin->processBlock(buffer, midi);
                applyPluginOutputMix(buffer);
                pluginOutputPeakLevel = peakLevelForBuffer(buffer);
            }
            else
            {
                pluginOutputPeakLevel = 0.0f;
            }
            if (graphTransportEnabled.load())
                processPersistentPluginGraphTransport(buffer, numSamples, renderedSampleFrames.load());
            consumeProjectMix();
            consumeMasterSettings();
            const bool active = audioEngine.running || audioEngine.tailStopping || audioEngineHasLivePreviewActivity();
            if (active) processAudioEngine(buffer, numSamples);
            refreshRealtimeTransportSnapshot(numSamples,active);
        }

        mixQueuedAudioStreamsIntoBuffer(buffer);
        // Fast attack and a 30 dB/s release retain short transients between UI polls.
        const float fall = meterRelease(numSamples);
        const auto peak = [&](int channel, std::atomic<float>& published)
        {
            const float now = buffer.getNumChannels() ? buffer.getMagnitude(juce::jmin(channel,buffer.getNumChannels()-1), 0, numSamples) : 0.f;
            const float value = juce::jmax(now, published.load(std::memory_order_relaxed) * fall);
            published.store(value > .0001f ? juce::jmin(1.f,value) : 0.f, std::memory_order_relaxed);
        };
        peak(0,transportSnapshotMasterPeakLeft);
        peak(1,transportSnapshotMasterPeakRight);

        renderedSampleFrames.fetch_add(numSamples);
    }

    void applyPluginOutputMix(juce::AudioBuffer<float>& buffer)
    {
        applyOutputMixToBuffer(
            buffer,
            juce::jmax(0.0f, pluginOutputGain.load()),
            juce::jlimit(-1.0f, 1.0f, pluginOutputPan.load())
        );
    }

    static void applyOutputMixToBuffer(juce::AudioBuffer<float>& buffer, float gain, float pan)
    {
        gain = juce::jmax(0.0f, gain);
        pan = juce::jlimit(-1.0f, 1.0f, pan);
        const auto angle = (pan + 1.0f) * juce::MathConstants<float>::pi * 0.25f;
        const auto leftGain = std::cos(angle) * gain;
        const auto rightGain = std::sin(angle) * gain;

        if (buffer.getNumChannels() > 0)
            buffer.applyGain(0, 0, buffer.getNumSamples(), leftGain);
        if (buffer.getNumChannels() > 1)
            buffer.applyGain(1, 0, buffer.getNumSamples(), rightGain);
        for (int channel = 2; channel < buffer.getNumChannels(); ++channel)
            buffer.applyGain(channel, 0, buffer.getNumSamples(), gain);
    }

    static float peakLevelForBuffer(const juce::AudioBuffer<float>& buffer)
    {
        return juce::jlimit(0.0f, 1.0f, buffer.getMagnitude(0, buffer.getNumSamples()));
    }

    static void copyStereoBufferToPluginInput(
        juce::AudioPluginInstance& plugin,
        juce::AudioBuffer<float>& processBuffer,
        const juce::AudioBuffer<float>& inputBuffer
    )
    {
        if (plugin.getBusCount(true) > 0)
        {
            auto inputBus = plugin.getBusBuffer(processBuffer, true, 0);
            for (int channel = 0; channel < inputBus.getNumChannels(); ++channel)
            {
                const auto sourceChannel = channel < inputBuffer.getNumChannels() ? channel : 0;
                inputBus.copyFrom(channel, 0, inputBuffer, sourceChannel, 0, inputBuffer.getNumSamples());
            }
            return;
        }

        for (int channel = 0; channel < processBuffer.getNumChannels(); ++channel)
        {
            const auto sourceChannel = channel < inputBuffer.getNumChannels() ? channel : 0;
            processBuffer.copyFrom(channel, 0, inputBuffer, sourceChannel, 0, inputBuffer.getNumSamples());
        }
    }

    static void extractPluginOutputToStereo(
        juce::AudioPluginInstance& plugin,
        juce::AudioBuffer<float>& processBuffer,
        juce::AudioBuffer<float>& stereoBuffer
    )
    {
        stereoBuffer.clear();
        if (plugin.getBusCount(false) > 0)
        {
            auto outputBus = plugin.getBusBuffer(processBuffer, false, 0);
            if (outputBus.getNumChannels() > 0)
            {
                const auto leftChannel = 0;
                const auto rightChannel = outputBus.getNumChannels() > 1 ? 1 : 0;
                stereoBuffer.copyFrom(0, 0, outputBus, leftChannel, 0, stereoBuffer.getNumSamples());
                stereoBuffer.copyFrom(1, 0, outputBus, rightChannel, 0, stereoBuffer.getNumSamples());
            }
            return;
        }

        if (processBuffer.getNumChannels() <= 0)
            return;
        const auto rightChannel = processBuffer.getNumChannels() > 1 ? 1 : 0;
        stereoBuffer.copyFrom(0, 0, processBuffer, 0, 0, stereoBuffer.getNumSamples());
        stereoBuffer.copyFrom(1, 0, processBuffer, rightChannel, 0, stereoBuffer.getNumSamples());
    }

    static juce::AudioBuffer<float> ensureStereoAudioEngineBuffer(const juce::AudioBuffer<float>& input)
    {
        juce::AudioBuffer<float> stereo(2, juce::jmax(0, input.getNumSamples()));
        stereo.clear();
        if (input.getNumChannels() <= 0 || input.getNumSamples() <= 0)
            return stereo;

        const auto rightChannel = input.getNumChannels() > 1 ? 1 : 0;
        stereo.copyFrom(0, 0, input, 0, 0, input.getNumSamples());
        stereo.copyFrom(1, 0, input, rightChannel, 0, input.getNumSamples());
        return stereo;
    }

    static juce::AudioBuffer<float> resampleAudioEngineBuffer(const juce::AudioBuffer<float>& input,
                                                              double sourceSampleRate,
                                                              double targetSampleRate)
    {
        if (input.getNumSamples() <= 0 || input.getNumChannels() <= 0)
            return ensureStereoAudioEngineBuffer(input);
        if (sourceSampleRate <= 0.0 || targetSampleRate <= 0.0
            || std::abs(sourceSampleRate - targetSampleRate) < 0.01)
        {
            return ensureStereoAudioEngineBuffer(input);
        }

        const auto ratio = targetSampleRate / sourceSampleRate;
        const auto targetSamples = juce::jmax(1, static_cast<int>(std::llround(input.getNumSamples() * ratio)));
        juce::AudioBuffer<float> output(input.getNumChannels(), targetSamples);
        output.clear();

        for (int channel = 0; channel < input.getNumChannels(); ++channel)
        {
            const auto* source = input.getReadPointer(channel);
            auto* destination = output.getWritePointer(channel);
            for (int sample = 0; sample < targetSamples; ++sample)
            {
                const auto sourcePosition = (static_cast<double>(sample) * sourceSampleRate) / targetSampleRate;
                const auto lowerIndex = juce::jlimit(0, juce::jmax(0, input.getNumSamples() - 1), static_cast<int>(std::floor(sourcePosition)));
                const auto upperIndex = juce::jlimit(0, juce::jmax(0, input.getNumSamples() - 1), lowerIndex + 1);
                const auto fraction = static_cast<float>(sourcePosition - static_cast<double>(lowerIndex));
                destination[sample] = source[lowerIndex] + ((source[upperIndex] - source[lowerIndex]) * fraction);
            }
        }

        return ensureStereoAudioEngineBuffer(output);
    }

    bool loadAudioEngineClipBuffer(const juce::String& path,
                                   juce::AudioBuffer<float>& destination,
                                   juce::String& error)
    {
        if (currentSampleRate <= 0.0)
        {
            error = "Audio device is not ready for audio clips";
            return false;
        }

        const juce::File audioFile(path);
        if (!audioFile.existsAsFile())
        {
            error = "Audio clip file not found";
            return false;
        }

        auto reader = std::unique_ptr<juce::AudioFormatReader>(audioFormatManager.createReaderFor(audioFile));
        if (reader == nullptr)
        {
            error = "Could not open audio clip";
            return false;
        }

        const auto sourceSamples = juce::jmax<int>(1, static_cast<int>(reader->lengthInSamples));
        const auto sourceChannels = juce::jmax(1, static_cast<int>(reader->numChannels));
        juce::AudioBuffer<float> source(sourceChannels, sourceSamples);
        source.clear();
        if (!reader->read(&source, 0, sourceSamples, 0, true, true))
        {
            error = "Could not read audio clip";
            return false;
        }

        auto resampled = resampleAudioEngineBuffer(source, reader->sampleRate, currentSampleRate);
        destination = std::move(resampled);
        return true;
    }

    static void prepareAudioEngineMetronomeBuffer(juce::AudioBuffer<float>& buffer,
                                                  double sampleRate,
                                                  bool accented)
    {
        const auto clickFrames = juce::jmax(8, static_cast<int>(sampleRate * (accented ? 0.032 : 0.022)));
        buffer.setSize(2, clickFrames, false, false, true);
        buffer.clear();

        const auto frequency = accented ? 1760.0f : 1320.0f;
        const auto gain = accented ? 0.22f : 0.14f;
        const auto decayRate = accented ? 78.0f : 96.0f;
        const auto harmonic = accented ? 0.28f : 0.18f;
        auto* left = buffer.getWritePointer(0);
        auto* right = buffer.getWritePointer(1);
        for (int sample = 0; sample < clickFrames; ++sample)
        {
            const auto t = static_cast<float>(sample / sampleRate);
            const auto envelope = std::exp(-t * decayRate);
            const auto value = (std::sin(2.0f * juce::MathConstants<float>::pi * frequency * t)
                + (harmonic * std::sin(2.0f * juce::MathConstants<float>::pi * frequency * 2.0f * t)))
                * envelope * gain;
            left[sample] = value;
            right[sample] = value;
        }
    }

    void prepareAudioEngineMetronome()
    {
        if (currentSampleRate <= 0.0)
        {
            audioEngine.metronomeClickBuffer.setSize(0, 0);
            audioEngine.metronomeAccentBuffer.setSize(0, 0);
            return;
        }

        prepareAudioEngineMetronomeBuffer(audioEngine.metronomeClickBuffer, currentSampleRate, false);
        prepareAudioEngineMetronomeBuffer(audioEngine.metronomeAccentBuffer, currentSampleRate, true);
    }

    static void renderAudioEngineTrackClips(AudioEngineTrack& track,
                                            int64_t chunkStartFrame,
                                            int chunkSamples)
    {
        track.stereoBuffer.clear();
        if (track.audioClips.empty() || chunkSamples <= 0)
            return;

        const auto chunkEndFrame = chunkStartFrame + static_cast<int64_t>(chunkSamples);
        for (const auto& clip : track.audioClips)
        {
            const auto clipSamples = clip.audioData.getNumSamples();
            if (clipSamples <= 0)
                continue;

            const auto sourceOffsetFrames = juce::jlimit<int64_t>(0,
                                                                  clipSamples,
                                                                  clip.sourceOffsetFrames);
            const auto remainingSamples = juce::jmax<int64_t>(0,
                                                              static_cast<int64_t>(clipSamples) - sourceOffsetFrames);
            const auto clipRenderableSamples = clip.clipFrameLength > 0
                ? juce::jmin<int64_t>(remainingSamples, clip.clipFrameLength)
                : remainingSamples;
            if (clipRenderableSamples <= 0)
                continue;

            const auto clipStartFrame = clip.startFrame;
            const auto clipEndFrame = clipStartFrame + clipRenderableSamples;
            const auto overlapStart = juce::jmax(chunkStartFrame, clipStartFrame);
            const auto overlapEnd = juce::jmin(chunkEndFrame, clipEndFrame);
            if (overlapEnd <= overlapStart)
                continue;

            const auto sourceOffset = static_cast<int>(sourceOffsetFrames + (overlapStart - clipStartFrame));
            const auto destinationOffset = static_cast<int>(overlapStart - chunkStartFrame);
            const auto overlapSamples = static_cast<int>(overlapEnd - overlapStart);
            track.stereoBuffer.addFrom(0, destinationOffset, clip.audioData, 0, sourceOffset, overlapSamples);
            track.stereoBuffer.addFrom(1, destinationOffset, clip.audioData, 1, sourceOffset, overlapSamples);
        }
    }

    void mixAudioEngineMetronomeChunk(juce::AudioBuffer<float>& destination,
                                      int sampleOffset,
                                      int64_t chunkStartFrame,
                                      int chunkSamples,
                                      double sampleRate)
    {
        if (!audioEngine.metronomeEnabled || chunkSamples <= 0 || audioEngine.ticksPerBeat <= 0)
            return;

        const auto chunkEndFrame = chunkStartFrame + static_cast<int64_t>(chunkSamples);
        int64_t beatIndex = juce::jmax<int64_t>(
            0,
            (audioEngine.frameToTick(chunkStartFrame, sampleRate) / audioEngine.ticksPerBeat) - 1
        );

        while (audioEngine.tickToFrame((beatIndex + 1) * static_cast<int64_t>(audioEngine.ticksPerBeat), sampleRate) <= chunkStartFrame)
            ++beatIndex;
        while (beatIndex > 0
            && audioEngine.tickToFrame(beatIndex * static_cast<int64_t>(audioEngine.ticksPerBeat), sampleRate) > chunkStartFrame)
        {
            --beatIndex;
        }

        while (true)
        {
            const auto beatFrame = audioEngine.tickToFrame(
                beatIndex * static_cast<int64_t>(audioEngine.ticksPerBeat),
                sampleRate
            );
            const auto& clickBuffer = (beatIndex % 4) == 0
                ? audioEngine.metronomeAccentBuffer
                : audioEngine.metronomeClickBuffer;
            const auto clickSamples = clickBuffer.getNumSamples();
            if (clickSamples <= 0 && beatFrame >= chunkEndFrame)
                break;
            if (clickSamples > 0)
            {
                const auto clickEndFrame = beatFrame + static_cast<int64_t>(clickSamples);
                const auto overlapStart = juce::jmax(chunkStartFrame, beatFrame);
                const auto overlapEnd = juce::jmin(chunkEndFrame, clickEndFrame);
                if (overlapEnd > overlapStart)
                {
                    const auto sourceOffset = static_cast<int>(overlapStart - beatFrame);
                    const auto destinationOffset = sampleOffset + static_cast<int>(overlapStart - chunkStartFrame);
                    const auto overlapSamples = static_cast<int>(overlapEnd - overlapStart);
                    destination.addFrom(0, destinationOffset, clickBuffer, 0, sourceOffset, overlapSamples);
                    destination.addFrom(1, destinationOffset, clickBuffer, 1, sourceOffset, overlapSamples);
                }
            }

            if (beatFrame >= chunkEndFrame)
                break;
            ++beatIndex;
        }
    }

    void enqueueMidiMessage(const juce::MidiMessage& message)
    {
        juce::ScopedLock lock(pendingMidiLock);
        pendingMidiMessages.addEvent(message, 0);
    }

    void appendPendingMidiMessages(juce::MidiBuffer& destination)
    {
        const juce::ScopedTryLock lock(pendingMidiLock);
        if (lock.isLocked())
        {
            destination.addEvents(pendingMidiMessages, 0, -1, 0);
            pendingMidiMessages.clear();
        }
    }

    void enqueuePanicMessages(int channel)
    {
        const auto enqueueChannel = [this](int midiChannel)
        {
            enqueueMidiMessage(juce::MidiMessage::controllerEvent(midiChannel, 64, 0));
            enqueueMidiMessage(juce::MidiMessage::controllerEvent(midiChannel, 66, 0));
            enqueueMidiMessage(juce::MidiMessage::controllerEvent(midiChannel, 67, 0));
            enqueueMidiMessage(juce::MidiMessage::controllerEvent(midiChannel, 120, 0));
            enqueueMidiMessage(juce::MidiMessage::controllerEvent(midiChannel, 123, 0));
        };

        if (channel <= 0)
        {
            for (int midiChannel = 1; midiChannel <= 16; ++midiChannel)
                enqueueChannel(midiChannel);
            keyboardState.reset();
            return;
        }

        enqueueChannel(clampMidiChannel(channel));
        keyboardState.allNotesOff(clampMidiChannel(channel));
    }

    int appendScheduledPanicEvents(juce::Array<ScheduledMidiEvent>& destination,
                                   int channel,
                                   int64_t targetFrame,
                                   int64_t loopEpoch)
    {
        int added = 0;
        const auto enqueueChannel = [&](int midiChannel)
        {
            const juce::MidiMessage messages[] = {
                juce::MidiMessage::controllerEvent(midiChannel, 64, 0),
                juce::MidiMessage::controllerEvent(midiChannel, 66, 0),
                juce::MidiMessage::controllerEvent(midiChannel, 67, 0),
                juce::MidiMessage::controllerEvent(midiChannel, 120, 0),
                juce::MidiMessage::controllerEvent(midiChannel, 123, 0),
            };
            for (const auto& message : messages)
            {
                destination.add({
                    targetFrame,
                    0,
                    scheduledMidiSequence.fetch_add(1),
                    loopEpoch,
                    message,
                });
                ++added;
            }
        };

        if (channel <= 0)
        {
            for (int midiChannel = 1; midiChannel <= 16; ++midiChannel)
                enqueueChannel(midiChannel);
            return added;
        }

        enqueueChannel(clampMidiChannel(channel));
        return added;
    }

    void appendScheduledMidiMessages(juce::MidiBuffer& destination, int numSamples)
    {
        const auto blockStart = renderedSampleFrames.load();
        const auto blockEnd = blockStart + juce::jmax(1, numSamples);

        juce::ScopedLock lock(scheduledMidiLock);
        if (scheduledMidiEvents.isEmpty())
            return;

        // Partition in-place: move future events to the front, collect ready ones
        int keepCount = 0;
        scheduledMidiReady.clearQuick();
        for (int i = 0; i < scheduledMidiEvents.size(); ++i)
        {
            auto& event = scheduledMidiEvents.getReference(i);
            if (event.frame >= blockEnd)
            {
                if (keepCount != i)
                    scheduledMidiEvents.getReference(keepCount) = std::move(event);
                ++keepCount;
            }
            else
            {
                if (event.frame < blockStart)
                    event.frame = blockStart;
                scheduledMidiReady.add(std::move(event));
            }
        }
        scheduledMidiEvents.removeRange(keepCount, scheduledMidiEvents.size() - keepCount);

        if (scheduledMidiReady.isEmpty())
            return;

        std::sort(scheduledMidiReady.begin(), scheduledMidiReady.end(),
            [](const ScheduledMidiEvent& a, const ScheduledMidiEvent& b)
        {
            if (a.frame != b.frame)
                return a.frame < b.frame;
            if (a.priority != b.priority)
                return a.priority < b.priority;
            return a.sequence < b.sequence;
        });

        for (const auto& event : scheduledMidiReady)
        {
            const auto samplePosition = static_cast<int>(
                juce::jlimit<int64_t>(0, juce::jmax(0, numSamples - 1), event.frame - blockStart)
            );
            destination.addEvent(event.message, samplePosition);
        }
    }

    void clearScheduledMidiEvents(int channel = 0,
                                  int64_t beforeLoopEpoch = -1,
                                  int64_t /*minFrame*/ = -1)
    {
        juce::ScopedLock lock(scheduledMidiLock);
        if (channel <= 0)
        {
            scheduledMidiEvents.clear();
            renderedSampleFrames.store(0);
            scheduledMidiSequence.store(0);
            return;
        }

        juce::Array<ScheduledMidiEvent> keep;
        const auto targetChannel = clampMidiChannel(channel);
        for (const auto& event : scheduledMidiEvents)
        {
            if (event.message.getChannel() != targetChannel)
            {
                keep.add(event);
                continue;
            }
            // Keep events from the current or future epoch unconditionally.
            if (beforeLoopEpoch >= 0 && event.loopEpoch >= beforeLoopEpoch)
            {
                keep.add(event);
                continue;
            }
            // Old-epoch events are removed regardless of frame position.
            // The bootstrap logic will re-trigger any notes that should
            // still be sounding after the loop wrap, so keeping "near
            // playback" old events just causes double triggers.
        }
        scheduledMidiEvents.swapWith(keep);
    }

    juce::var describeBuses(bool isInput) const
    {
        juce::Array<juce::var> buses;
        auto* plugin = pluginInstance.get();
        if (plugin == nullptr)
            return juce::var(buses);

        for (int busIndex = 0; busIndex < plugin->getBusCount(isInput); ++busIndex)
        {
            const auto* bus = plugin->getBus(isInput, busIndex);
            if (bus == nullptr)
                continue;

            auto* object = new juce::DynamicObject();
            object->setProperty("bus_index", busIndex);
            object->setProperty("name", bus->getName());
            object->setProperty("direction", isInput ? "input" : "output");
            object->setProperty("is_main", bus->isMain());
            object->setProperty("enabled", bus->isEnabled());
            object->setProperty("enabled_by_default", bus->isEnabledByDefault());
            object->setProperty("channel_count", bus->getNumberOfChannels());
            object->setProperty("default_channel_count", bus->getDefaultLayout().size());
            object->setProperty("last_enabled_channel_count", bus->getLastEnabledLayout().size());
            object->setProperty("max_supported_channels", bus->getMaxSupportedChannels(16));
            object->setProperty("layout", bus->getCurrentLayout().getDescription());
            buses.add(juce::var(object));
        }

        return juce::var(buses);
    }

    bool applyRequestedBusLayouts(const juce::var& busesVar,
                                  bool isInput,
                                  juce::AudioProcessor::BusesLayout& layout,
                                  juce::String& error) const
    {
        if (!busesVar.isArray())
            return true;

        auto* plugin = pluginInstance.get();
        if (plugin == nullptr)
        {
            error = "No plugin loaded";
            return false;
        }

        auto* busesArray = busesVar.getArray();
        auto& targets = isInput ? layout.inputBuses : layout.outputBuses;

        for (const auto& busVar : *busesArray)
        {
            auto* busObject = busVar.getDynamicObject();
            if (busObject == nullptr)
                continue;

            const auto busIndex = static_cast<int>(busObject->getProperty("bus_index"));
            if (busIndex < 0 || busIndex >= targets.size())
            {
                error = "Invalid bus index";
                return false;
            }

            auto* bus = plugin->getBus(isInput, busIndex);
            if (bus == nullptr)
            {
                error = "Bus not found";
                return false;
            }

            auto shouldEnable = !busObject->hasProperty("enabled")
                || static_cast<bool>(busObject->getProperty("enabled"));
            if (bus->isMain())
                shouldEnable = true;

            if (!shouldEnable)
            {
                targets.getReference(busIndex) = juce::AudioChannelSet::disabled();
                continue;
            }

            int channels = busObject->hasProperty("channels")
                ? static_cast<int>(busObject->getProperty("channels"))
                : 0;
            if (channels <= 0)
                channels = bus->getLastEnabledLayout().size();
            if (channels <= 0)
                channels = bus->getDefaultLayout().size();
            if (channels <= 0)
                channels = juce::jmax(1, bus->getNumberOfChannels());

            auto desiredLayout = bus->supportedLayoutWithChannels(channels);
            if (desiredLayout.isDisabled())
                desiredLayout = bus->getLastEnabledLayout();
            if (desiredLayout.isDisabled())
                desiredLayout = bus->getDefaultLayout();
            if (desiredLayout.isDisabled() && bus->isMain())
                desiredLayout = juce::AudioChannelSet::canonicalChannelSet(juce::jmax(1, channels));
            if (desiredLayout.isDisabled())
            {
                error = "Unsupported bus channel layout";
                return false;
            }

            targets.getReference(busIndex) = desiredLayout;
        }

        return true;
    }

    bool configureBuses(const juce::var& request, juce::String& error)
    {
        auto* requestObject = request.getDynamicObject();
        if (requestObject == nullptr)
        {
            error = "configure_buses requires an object payload";
            return false;
        }

        juce::AudioProcessor::BusesLayout layout;
        {
            juce::ScopedLock lock(pluginLock);
            if (pluginInstance == nullptr)
            {
                error = "No plugin loaded";
                return false;
            }

            layout = pluginInstance->getBusesLayout();
            if (requestObject->hasProperty("input_buses"))
            {
                for (int busIndex = 1; busIndex < layout.inputBuses.size(); ++busIndex)
                    layout.inputBuses.getReference(busIndex) = juce::AudioChannelSet::disabled();
            }
            if (requestObject->hasProperty("output_buses"))
            {
                for (int busIndex = 1; busIndex < layout.outputBuses.size(); ++busIndex)
                    layout.outputBuses.getReference(busIndex) = juce::AudioChannelSet::disabled();
            }

            if (!applyRequestedBusLayouts(requestObject->getProperty("input_buses"), true, layout, error))
                return false;
            if (!applyRequestedBusLayouts(requestObject->getProperty("output_buses"), false, layout, error))
                return false;

            pluginInstance->releaseResources();
            if (!pluginInstance->setBusesLayout(layout))
            {
                error = "Plugin rejected the requested bus layout";
                return false;
            }
        }

        preparePluginForPlayback();
        return true;
    }

    void loadPlugin(const juce::String& pluginPath)
    {
        const auto preferredPath = normaliseVst3PathForSettings(pluginPath);
        const juce::File pluginFile(preferredPath);
        if (!pluginFile.exists())
        {
            statusLabel.setText("Plugin not found", juce::dontSendNotification);
            return;
        }

        unloadPlugin();
        clearScheduledMidiEvents();

        auto descriptions = describePlugin(pluginFile);
        if (descriptions.isEmpty())
        {
            statusLabel.setText("No loadable VST3 plugin description found", juce::dontSendNotification);
            return;
        }

        juce::String error;
        const auto& description = *descriptions[0];

        auto instance = formatManager.createPluginInstance(
            description,
            currentSampleRate,
            currentBlockSize,
            error
        );

        if (instance == nullptr)
        {
            statusLabel.setText("Load failed: " + error, juce::dontSendNotification);
            return;
        }

        {
            juce::ScopedLock lock(pluginLock);
            pluginDescription = description;
            loadedPluginPath = pluginFile.getFullPathName();
            pluginInstance = std::move(instance);
            pluginInstance->disableNonMainBuses();
            pluginInstance->addListener(this);
            lastPluginStateChecksum = 0;
            pluginStateGeneration.store(0, std::memory_order_relaxed);
        }

        pathEditor.setText(pluginFile.getFullPathName(), juce::dontSendNotification);
        appSettings.setValue("last_plugin_path", pluginFile.getFullPathName());
        preparePluginForPlayback();
        statusLabel.setText("Loaded: " + pluginDescription.name, juce::dontSendNotification);
        updateButtons();
        refreshRealtimeTransportSnapshot();
    }

    void unloadPlugin()
    {
        closeEditorWindow();
        clearScheduledMidiEvents();
        {
            juce::ScopedLock lock(pluginLock);
            if (pluginInstance != nullptr)
            {
                pluginInstance->removeListener(this);
                pluginInstance->suspendProcessing(true);
            }
        }
        releasePluginResources();
        {
            juce::ScopedLock lock(pluginLock);
            pluginInstance.reset();
            pluginDescription = {};
            loadedPluginPath.clear();
        }
        statusLabel.setText("Plugin unloaded", juce::dontSendNotification);
        updateButtons();
        refreshRealtimeTransportSnapshot();
    }

    void preparePluginForPlayback()
    {
        clearScheduledMidiEvents();
        juce::ScopedLock lock(pluginLock);
        if (pluginInstance == nullptr)
            return;
        pluginInstance->setRateAndBufferSizeDetails(currentSampleRate, currentBlockSize);
        pluginInstance->prepareToPlay(currentSampleRate, currentBlockSize);
        pluginInstance->suspendProcessing(false);
    }

    void releasePluginResources()
    {
        juce::ScopedLock lock(pluginLock);
        if (pluginInstance != nullptr)
        {
            pluginInstance->suspendProcessing(true);
            pluginInstance->releaseResources();
        }
    }

    BufferedOutputStream& queuedAudioStreamForId(const juce::String& streamId)
    {
        if (streamId == kPreviewAudioStreamId)
            return previewOutputStream;
        if (streamId == kLiveMidiAudioStreamId)
            return liveMidiOutputStream;
        return mainOutputStream;
    }

    const BufferedOutputStream& queuedAudioStreamForId(const juce::String& streamId) const
    {
        if (streamId == kPreviewAudioStreamId)
            return previewOutputStream;
        if (streamId == kLiveMidiAudioStreamId)
            return liveMidiOutputStream;
        return mainOutputStream;
    }

    void compactQueuedAudioIfNeeded(BufferedOutputStream& stream)
    {
        if (stream.readOffset == 0)
            return;
        if (stream.readOffset >= stream.data.getSize())
        {
            stream.data.setSize(0);
            stream.readOffset = 0;
            return;
        }

        juce::MemoryBlock compacted(
            static_cast<const char*>(stream.data.getData()) + stream.readOffset,
            stream.data.getSize() - stream.readOffset
        );
        stream.data.swapWith(compacted);
        stream.readOffset = 0;
    }

    bool queueStreamedAudio(const juce::String& streamId,
                            const juce::String& audioBase64,
                            int channels,
                            juce::String& error,
                            int& appendedFrames)
    {
        appendedFrames = 0;
        const auto channelCount = juce::jmax(1, channels);
        juce::MemoryOutputStream decoded;
        if (!juce::Base64::convertFromBase64(decoded, audioBase64))
        {
            error = "Could not decode queued audio";
            return false;
        }

        const auto frameBytes = static_cast<size_t>(channelCount) * sizeof(float);
        if (frameBytes == 0 || (decoded.getDataSize() % frameBytes) != 0)
        {
            error = "Queued audio payload size does not match channel count";
            return false;
        }

        appendedFrames = static_cast<int>(decoded.getDataSize() / frameBytes);
        if (appendedFrames <= 0)
            return true;

        juce::ScopedLock lock(streamAudioLock);
        auto& stream = queuedAudioStreamForId(streamId);
        compactQueuedAudioIfNeeded(stream);
        stream.data.append(decoded.getData(), decoded.getDataSize());
        stream.channelCount = channelCount;
        stream.inputFrames += appendedFrames;
        return true;
    }

    void clearStreamedAudioQueue(const juce::String& streamId, bool resetCounters)
    {
        {
            juce::ScopedLock lock(streamAudioLock);
            auto& stream = queuedAudioStreamForId(streamId);
            stream.data.setSize(0);
            stream.readOffset = 0;
            stream.channelCount = 2;
            if (resetCounters)
            {
                stream.inputFrames = 0;
                stream.outputFrames = 0;
                stream.underruns = 0;
            }
        }
        if (streamId == kMainAudioStreamId)
            audioStreamEnabled.store(false);
    }

    int queuedStreamAudioFrames(const juce::String& streamId) const
    {
        juce::ScopedLock lock(streamAudioLock);
        const auto& stream = queuedAudioStreamForId(streamId);
        if (stream.channelCount <= 0)
            return 0;
        const auto frameBytes = static_cast<size_t>(stream.channelCount) * sizeof(float);
        if (frameBytes == 0 || stream.data.getSize() <= stream.readOffset)
            return 0;
        return static_cast<int>((stream.data.getSize() - stream.readOffset) / frameBytes);
    }

    int queuedStreamAudioChannels(const juce::String& streamId) const
    {
        juce::ScopedLock lock(streamAudioLock);
        return juce::jmax(1, queuedAudioStreamForId(streamId).channelCount);
    }

    int64_t queuedStreamAudioUnderruns(const juce::String& streamId) const
    {
        juce::ScopedLock lock(streamAudioLock);
        return queuedAudioStreamForId(streamId).underruns;
    }

    juce::var describeQueuedAudioStreams() const
    {
        juce::Array<juce::var> streams;
        const auto addStream = [&](const juce::String& streamId, const BufferedOutputStream& stream)
        {
            auto* object = new juce::DynamicObject();
            const auto frameBytes = static_cast<size_t>(juce::jmax(1, stream.channelCount)) * sizeof(float);
            const auto queuedFrames = (frameBytes == 0 || stream.data.getSize() <= stream.readOffset)
                ? 0
                : static_cast<int>((stream.data.getSize() - stream.readOffset) / frameBytes);
            object->setProperty("stream_id", streamId);
            object->setProperty("queued_frames", queuedFrames);
            object->setProperty("channels", juce::jmax(1, stream.channelCount));
            object->setProperty("underruns", static_cast<double>(stream.underruns));
            object->setProperty("active", streamId == kMainAudioStreamId ? static_cast<bool>(audioStreamEnabled.load()) : true);
            streams.add(juce::var(object));
        };

        juce::ScopedLock lock(streamAudioLock);
        addStream(kMainAudioStreamId, mainOutputStream);
        addStream(kPreviewAudioStreamId, previewOutputStream);
        addStream(kLiveMidiAudioStreamId, liveMidiOutputStream);
        return juce::var(streams);
    }

    bool mixQueuedAudioStreamIntoBuffer(const juce::String& streamId, juce::AudioBuffer<float>& buffer)
    {
        const auto numSamples = buffer.getNumSamples();
        const auto numChannels = buffer.getNumChannels();
        auto& stream = queuedAudioStreamForId(streamId);
        if (stream.channelCount <= 0)
            return false;
        const auto frameBytes = static_cast<size_t>(stream.channelCount) * sizeof(float);
        if (frameBytes == 0 || stream.data.getSize() <= stream.readOffset)
            return false;

        const auto availableFrames = static_cast<int>((stream.data.getSize() - stream.readOffset) / frameBytes);
        const auto copiedFrames = juce::jmin(numSamples, availableFrames);
        auto* source = reinterpret_cast<const float*>(
            static_cast<const char*>(stream.data.getData()) + stream.readOffset
        );

        if (stream.channelCount == 2 && numChannels >= 2)
        {
            // Fast path: stereo-to-stereo bulk de-interleave + add
            for (int sample = 0; sample < copiedFrames; ++sample)
            {
                const auto sampleIndex = static_cast<size_t>(sample);
                deinterleaveLeft[sampleIndex] = source[sample * 2];
                deinterleaveRight[sampleIndex] = source[sample * 2 + 1];
            }
            juce::FloatVectorOperations::add(buffer.getWritePointer(0), deinterleaveLeft.data(), copiedFrames);
            juce::FloatVectorOperations::add(buffer.getWritePointer(1), deinterleaveRight.data(), copiedFrames);
            for (int channel = 2; channel < numChannels; ++channel)
                juce::FloatVectorOperations::add(buffer.getWritePointer(channel), deinterleaveRight.data(), copiedFrames);
        }
        else if (stream.channelCount == 1)
        {
            // Mono source: bulk add the same data to all output channels
            for (int channel = 0; channel < numChannels; ++channel)
                juce::FloatVectorOperations::add(buffer.getWritePointer(channel), source, copiedFrames);
        }
        else
        {
            // Generic fallback for unusual channel counts
            for (int sample = 0; sample < copiedFrames; ++sample)
            {
                for (int channel = 0; channel < numChannels; ++channel)
                {
                    const auto sourceChannel = juce::jmin(channel, stream.channelCount - 1);
                    buffer.addSample(channel, sample, source[(sample * stream.channelCount) + sourceChannel]);
                }
            }
        }

        stream.readOffset += static_cast<size_t>(copiedFrames) * frameBytes;
        stream.outputFrames += copiedFrames;
        // The producer compacts consumed storage on append.
        if (copiedFrames < numSamples)
            ++stream.underruns;
        return true;
    }

    void mixQueuedAudioStreamsIntoBuffer(juce::AudioBuffer<float>& buffer)
    {
        juce::ScopedTryLock lock(streamAudioLock);
        if (!lock.isLocked()) return;
        if (audioStreamEnabled.load())
            mixQueuedAudioStreamIntoBuffer(kMainAudioStreamId, buffer);
        mixQueuedAudioStreamIntoBuffer(kPreviewAudioStreamId, buffer);
        mixQueuedAudioStreamIntoBuffer(kLiveMidiAudioStreamId, buffer);
    }

    bool loadPluginStateFromFile(const juce::File& stateFile)
    {
        juce::MemoryBlock rawState;
        if (!stateFile.loadFileAsData(rawState) || rawState.getSize() == 0)
            return false;

        clearScheduledMidiEvents();
        keyboardState.reset();
        juce::ScopedLock lock(pluginLock);
        if (pluginInstance == nullptr)
            return false;
        pluginInstance->setStateInformation(rawState.getData(), static_cast<int>(rawState.getSize()));
        return true;
    }

    static bool loadPluginStateIntoInstance(juce::AudioPluginInstance& plugin, const juce::File& stateFile)
    {
        juce::MemoryBlock rawState;
        if (!stateFile.loadFileAsData(rawState) || rawState.getSize() == 0)
            return false;
        plugin.setStateInformation(rawState.getData(), static_cast<int>(rawState.getSize()));
        return true;
    }

    bool savePluginStateToFile(const juce::File& stateFile)
    {
        juce::MemoryBlock rawState;
        {
            juce::ScopedLock lock(pluginLock);
            if (pluginInstance == nullptr)
                return false;
            pluginInstance->getStateInformation(rawState);
        }
        if (rawState.getSize() == 0)
            return false;
        const auto parentDir = stateFile.getParentDirectory();
        if (!parentDir.exists() && !parentDir.createDirectory())
            return false;
        return stateFile.replaceWithData(rawState.getData(), rawState.getSize());
    }

    static int resolvePluginParameterIndex(juce::AudioPluginInstance& plugin, const juce::String& rawName)
    {
        auto parameters = plugin.getParameters();
        const auto requestedName = rawName.trim();
        if (requestedName.isEmpty())
            return -1;

        if (requestedName.startsWithIgnoreCase("Param "))
        {
            const auto legacyNumber = requestedName.fromFirstOccurrenceOf(" ", false, false).trim().getIntValue();
            const auto legacyIndex = legacyNumber - 1;
            if (juce::isPositiveAndBelow(legacyIndex, parameters.size()))
                return legacyIndex;
        }

        for (int index = 0; index < parameters.size(); ++index)
        {
            auto* parameter = parameters[index];
            if (parameter == nullptr)
                continue;

            auto parameterName = parameter->getName(256).trim();
            if (parameterName.isEmpty())
                parameterName = "Param " + juce::String(index + 1);

            if (parameterName.equalsIgnoreCase(requestedName)
                || ("Param " + juce::String(index + 1)).equalsIgnoreCase(requestedName))
            {
                return index;
            }
        }

        return -1;
    }

    static std::string normalisePluginParameterLookupKey(const juce::String& rawName)
    {
        return rawName.trim().toLowerCase().toStdString();
    }

    static std::unordered_map<std::string, int> buildPluginParameterLookup(juce::AudioPluginInstance& plugin)
    {
        std::unordered_map<std::string, int> lookup;
        auto parameters = plugin.getParameters();
        lookup.reserve(static_cast<size_t>(parameters.size()));

        for (int index = 0; index < parameters.size(); ++index)
        {
            auto* parameter = parameters[index];
            if (parameter == nullptr)
                continue;

            auto parameterName = parameter->getName(256).trim();
            if (parameterName.isEmpty())
                parameterName = "Param " + juce::String(index + 1);

            lookup.emplace(normalisePluginParameterLookupKey(parameterName), index);
            lookup.emplace(normalisePluginParameterLookupKey("Param " + juce::String(index + 1)), index);
        }

        return lookup;
    }

    static bool parseRequestedParameterValues(const juce::var& parametersVar,
                                              std::vector<ParameterValueUpdate>& parameterUpdates,
                                              juce::String& error)
    {
        auto* parameterObject = parametersVar.getDynamicObject();
        if (parameterObject == nullptr)
        {
            error = "set_parameters requires an object payload";
            return false;
        }

        parameterUpdates.clear();
        parameterUpdates.reserve(static_cast<size_t>(parameterObject->getProperties().size()));
        for (const auto& property : parameterObject->getProperties())
        {
            const auto parameterName = property.name.toString().trim();
            if (parameterName.isEmpty())
                continue;

            parameterUpdates.push_back({
                parameterName,
                juce::jlimit(
                    0.0f,
                    100.0f,
                    static_cast<float>(static_cast<double>(property.value))
                ),
            });
        }
        return true;
    }

    bool applyRequestedParameterValues(const juce::var& parametersVar,
                                       juce::String& error,
                                       int& appliedCount,
                                       juce::StringArray& unmatchedParameters)
    {
        std::vector<ParameterValueUpdate> parameterUpdates;
        if (!parseRequestedParameterValues(parametersVar, parameterUpdates, error))
            return false;

        juce::ScopedLock lock(pluginLock);
        if (pluginInstance == nullptr)
        {
            error = "No plugin loaded";
            return false;
        }

        return applyRequestedParameterValuesToPlugin(
            *pluginInstance,
            parameterUpdates,
            error,
            appliedCount,
            unmatchedParameters
        );
    }

    static bool applyRequestedParameterValuesToPlugin(juce::AudioPluginInstance& plugin,
                                                      const juce::var& parametersVar,
                                                      juce::String& error,
                                                      int& appliedCount,
                                                      juce::StringArray& unmatchedParameters)
    {
        std::vector<ParameterValueUpdate> parameterUpdates;
        if (!parseRequestedParameterValues(parametersVar, parameterUpdates, error))
            return false;

        return applyRequestedParameterValuesToPlugin(
            plugin,
            parameterUpdates,
            error,
            appliedCount,
            unmatchedParameters
        );
    }

    static bool applyRequestedParameterValuesToPlugin(juce::AudioPluginInstance& plugin,
                                                      const std::vector<ParameterValueUpdate>& parameterUpdates,
                                                      juce::String& error,
                                                      int& appliedCount,
                                                      juce::StringArray& unmatchedParameters)
    {
        juce::ignoreUnused(error);
        auto parameters = plugin.getParameters();

        for (const auto& parameterUpdate : parameterUpdates)
        {
            const auto parameterName = parameterUpdate.name;
            const auto parameterIndex = resolvePluginParameterIndex(plugin, parameterName);
            if (!juce::isPositiveAndBelow(parameterIndex, parameters.size()))
            {
                unmatchedParameters.addIfNotAlreadyThere(parameterName);
                continue;
            }

            auto* parameter = parameters[parameterIndex];
            if (parameter == nullptr)
            {
                unmatchedParameters.addIfNotAlreadyThere(parameterName);
                continue;
            }

            const auto normalizedValue = juce::jlimit(
                0.0f,
                1.0f,
                parameterUpdate.value / 100.0f
            );
            if (std::abs(parameter->getValue() - normalizedValue) <= 1.0e-6f)
                continue;
            parameter->beginChangeGesture();
            parameter->setValueNotifyingHost(normalizedValue);
            parameter->endChangeGesture();
            ++appliedCount;
        }

        if (appliedCount > 0)
            plugin.updateHostDisplay();
        return true;
    }

    void queueAudioEngineTrackParameterUpdate(
        int trackIndex,
        const std::vector<ParameterValueUpdate>& parameterUpdates,
        std::optional<juce::String> parameterSignature = std::nullopt)
    {
        if (trackIndex < 0 || parameterUpdates.empty())
            return;

        const juce::SpinLock::ScopedLockType lock(pendingAudioEngineTrackParameterLock);
        retiredParameterUpdates.clear();
        auto existing = std::find_if(
            pendingAudioEngineTrackParameterUpdates.begin(),
            pendingAudioEngineTrackParameterUpdates.end(),
            [trackIndex](const auto& update) { return update.trackIndex == trackIndex; }
        );

        if (existing == pendingAudioEngineTrackParameterUpdates.end())
        {
            QueuedAudioEngineTrackParameterUpdate update;
            update.trackIndex = trackIndex;
            update.parameters = parameterUpdates;
            for (auto& item : update.parameters)
                item.lookupKey = normalisePluginParameterLookupKey(item.name);
            if (parameterSignature.has_value())
                update.parameterSignature = *parameterSignature;
            pendingAudioEngineTrackParameterUpdates.push_back(std::move(update));
            return;
        }

        for (const auto& parameterUpdate : parameterUpdates)
        {
            auto valueIt = std::find_if(
                existing->parameters.begin(),
                existing->parameters.end(),
                [&parameterUpdate](const auto& current)
                {
                    return current.name.equalsIgnoreCase(parameterUpdate.name);
                }
            );
            if (valueIt == existing->parameters.end())
            {
                existing->parameters.push_back(parameterUpdate);
                existing->parameters.back().lookupKey = normalisePluginParameterLookupKey(parameterUpdate.name);
            }
            else
                valueIt->value = parameterUpdate.value;
        }

        if (parameterSignature.has_value())
            existing->parameterSignature = *parameterSignature;
    }

    void discardQueuedAudioEngineTrackParameterUpdate(int trackIndex)
    {
        if (trackIndex < 0)
            return;

        const juce::SpinLock::ScopedLockType lock(pendingAudioEngineTrackParameterLock);
        pendingAudioEngineTrackParameterUpdates.erase(
            std::remove_if(
                pendingAudioEngineTrackParameterUpdates.begin(),
                pendingAudioEngineTrackParameterUpdates.end(),
                [trackIndex](const auto& update) { return update.trackIndex == trackIndex; }
            ),
            pendingAudioEngineTrackParameterUpdates.end()
        );
    }

    void clearQueuedAudioEngineTrackParameterUpdates()
    {
        const juce::SpinLock::ScopedLockType lock(pendingAudioEngineTrackParameterLock);
        pendingAudioEngineTrackParameterUpdates.clear();
    }

    void applyQueuedAudioEngineTrackParameterUpdates()
    {
        const ScopedProfileSample profileSample(HostProfileSection::applyQueuedTrackParameterUpdates);
        auto& queuedUpdates = processingParameterUpdates;
        {
            const juce::SpinLock::ScopedTryLockType lock(pendingAudioEngineTrackParameterLock);
            if (!lock.isLocked() || !retiredParameterUpdates.empty() || pendingAudioEngineTrackParameterUpdates.empty())
                return;
            // Retire the previous block only when consuming the next batch.
            // The producer clears retired storage before publishing another batch.
            // One try-lock avoids both a lost wake-up and destruction in the callback.
            retiredParameterUpdates.swap(queuedUpdates);
            queuedUpdates.swap(pendingAudioEngineTrackParameterUpdates);
        }

        for (auto& update : queuedUpdates)
        {
            if (!juce::isPositiveAndBelow(update.trackIndex, static_cast<int>(audioEngine.tracks.size())))
                continue;

            auto& track = audioEngine.tracks[static_cast<size_t>(update.trackIndex)];
            if (track.plugin == nullptr)
                continue;

            int appliedCount = 0;
            const auto& parameters = track.plugin->getParameters();
            for (const auto& parameterUpdate : update.parameters)
            {
                const auto lookupIt = track.parameterIndexLookup.find(parameterUpdate.lookupKey);
                if (lookupIt == track.parameterIndexLookup.end())
                    continue;
                const auto parameterIndex = lookupIt->second;
                if (!juce::isPositiveAndBelow(parameterIndex, parameters.size()))
                    continue;

                auto* parameter = parameters[parameterIndex];
                if (parameter == nullptr)
                    continue;

                parameter->setValue(juce::jlimit(0.0f, 1.0f, parameterUpdate.value / 100.0f));
                ++appliedCount;
            }

            if (appliedCount > 0 && update.parameterSignature.isNotEmpty())
            {
                track.parameterSignature.swapWith(update.parameterSignature);
            }
        }
    }

    static juce::String parameterPayloadSignature(const juce::var& parametersVar)
    {
        auto* parameterObject = parametersVar.getDynamicObject();
        if (parameterObject == nullptr)
            return {};

        juce::StringArray entries;
        for (const auto& property : parameterObject->getProperties())
        {
            const auto name = property.name.toString().trim();
            if (name.isEmpty())
                continue;
            const auto value = juce::String(static_cast<double>(property.value), 6);
            entries.add(name + "=" + value);
        }
        entries.sort(true);
        return entries.joinIntoString("|");
    }

    static juce::String graphEffectChainPayloadSignature(const juce::var& fxChainVar)
    {
        auto* fxArray = fxChainVar.getArray();
        if (fxArray == nullptr || fxArray->isEmpty())
            return {};

        juce::StringArray entries;
        entries.ensureStorageAllocated(fxArray->size());
        for (const auto& fxVar : *fxArray)
        {
            auto* fxObject = fxVar.getDynamicObject();
            if (fxObject == nullptr)
                continue;
            const auto pluginPath = normaliseVst3PathForSettings(
                fxObject->getProperty("plugin_path").toString().trim()
            );
            const auto statePath = fxObject->getProperty("state_path").toString().trim();
            const auto parameterSignature = parameterPayloadSignature(fxObject->getProperty("parameters"));
            entries.add(pluginPath + "|" + statePath + "|" + parameterSignature);
        }
        return entries.joinIntoString(">");
    }

    std::unique_ptr<juce::AudioPluginInstance> createPreparedGraphPluginInstance(
        const juce::String& pluginPath,
        const juce::String& statePath,
        const juce::var& parametersVar,
        juce::String& error,
        const juce::String& embeddedState = {}
    )
    {
        const juce::File pluginFile(pluginPath);
        auto descriptions = describePlugin(pluginFile);
        if (descriptions.isEmpty())
        {
            error = "No loadable VST3 plugin description found";
            return {};
        }

        juce::String createError;
        auto instance = formatManager.createPluginInstance(*descriptions[0], currentSampleRate, currentBlockSize, createError);
        if (instance == nullptr)
        {
            error = createError.isNotEmpty() ? createError : "Could not create plugin instance";
            return {};
        }

        instance->disableNonMainBuses();
        // Declare the mode before JUCE sets up VST3 processing. In particular,
        // drum noise and random attacks must repeat between offline bounces.
        instance->setNonRealtime(offlineRender);
        instance->setRateAndBufferSizeDetails(currentSampleRate, currentBlockSize);
        instance->prepareToPlay(currentSampleRate, currentBlockSize);
        instance->suspendProcessing(false);

        juce::MemoryOutputStream stream;
        if (embeddedState.isNotEmpty() && embeddedState.length() <= 4 * ((maxInstrumentSnapshot + 2) / 3)
            && juce::Base64::convertFromBase64(stream, embeddedState)
            && isInstrumentSnapshot(stream.getData(), static_cast<int>(stream.getDataSize())))
            instance->setStateInformation(stream.getData(), static_cast<int>(stream.getDataSize()));
        else if (statePath.isNotEmpty())
        {
            const auto stateFile = juce::File(statePath);
            if (stateFile.existsAsFile())
                loadPluginStateIntoInstance(*instance, stateFile);
        }

        if (parametersVar.isObject())
        {
            juce::String parameterError;
            int appliedParameterCount = 0;
            juce::StringArray unmatchedParameters;
            applyRequestedParameterValuesToPlugin(
                *instance,
                parametersVar,
                parameterError,
                appliedParameterCount,
                unmatchedParameters
            );
        }

        // The bundled VEC1 processor flushes pending pad loads on state capture.
        // Finish selection while staging the instance. A synchronous export may
        // not dispatch any UI messages between loading the song and rendering it.
        if (descriptions[0]->manufacturerName == "AI Music Studio"
            && descriptions[0]->name == "AI VEC1 Drum Pads")
        {
            juce::MemoryBlock snapshot;
            instance->getStateInformation(snapshot);
        }

        // TAL has a measured first-block initialization cost. Prime this
        // specific instrument only, on the staging thread before publication.
        // A generic silent block would advance arbitrary sequencers and FX.
        if (descriptions[0]->isInstrument && currentBlockSize > 0
            && descriptions[0]->name.equalsIgnoreCase("TAL-NoiseMaker"))
        {
            const juce::ScopedNoDenormals noDenormals;
            juce::AudioBuffer<float> silence(juce::jmax(2,instance->getTotalNumInputChannels(),
                                                           instance->getTotalNumOutputChannels()),currentBlockSize);
            silence.clear();
            juce::MidiBuffer noEvents;
            instance->processBlock(silence,noEvents);
        }
        return instance;
    }

    void releasePersistentGraphEffectSlot(PersistentGraphSlot::GraphEffectSlot& slot)
    {
        if (slot.plugin != nullptr)
        {
            slot.plugin->suspendProcessing(true);
            slot.plugin->releaseResources();
        }
        slot.plugin.reset();
        slot.name.clear();
        slot.pluginPath.clear();
        slot.statePath.clear();
        slot.stateMtimeNs = 0;
        slot.parameterSignature.clear();
    }

    void releasePersistentGraphSlot(PersistentGraphSlot& slot)
    {
        if (slot.plugin != nullptr)
        {
            slot.plugin->suspendProcessing(true);
            slot.plugin->releaseResources();
        }
        for (auto& effectSlot : slot.fxChain)
            releasePersistentGraphEffectSlot(effectSlot);
        slot.plugin.reset();
        slot.fxChain.clear();
        slot.name.clear();
        slot.pluginPath.clear();
        slot.statePath.clear();
        slot.stateMtimeNs = 0;
        slot.parameterSignature.clear();
        slot.fxChainSignature.clear();
        slot.scheduledEvents.clear();
        slot.gain = 1.0f;
        slot.pan = 0.0f;
        slot.peakLevel = 0.0f;
    }

    void clearPersistentPluginGraph()
    {
        closeGraphEditorWindow();
        graphTransportEnabled.store(false);
        for (auto& slot : persistentGraphSlots)
            releasePersistentGraphSlot(slot);
        persistentGraphSlots.clear();
    }

    int totalPersistentGraphScheduledEventCount() const
    {
        int total = 0;
        for (const auto& slot : persistentGraphSlots)
            total += slot.scheduledEvents.size();
        return total;
    }

    void clearPersistentGraphScheduledEvents(PersistentGraphSlot& slot,
                                             int channel = 0,
                                             int64_t beforeLoopEpoch = -1,
                                             int64_t /* minFrame */ = -1)
    {
        if (channel <= 0)
        {
            slot.scheduledEvents.clear();
            return;
        }

        juce::Array<ScheduledMidiEvent> keep;
        const auto targetChannel = clampMidiChannel(channel);
        for (const auto& event : slot.scheduledEvents)
        {
            if (event.message.getChannel() != targetChannel)
            {
                keep.add(event);
                continue;
            }
            if (beforeLoopEpoch >= 0 && event.loopEpoch >= beforeLoopEpoch)
            {
                keep.add(event);
                continue;
            }
            // Old-epoch events removed unconditionally — bootstrap re-triggers
            // any notes that should still be sounding after loop wrap.
        }
        slot.scheduledEvents.swapWith(keep);
    }

    void panicPersistentGraphSlot(PersistentGraphSlot& slot, int channel)
    {
        if (slot.plugin == nullptr)
            return;

        const auto enqueueChannel = [](juce::MidiBuffer& midi, int midiChannel)
        {
            midi.addEvent(juce::MidiMessage::controllerEvent(midiChannel, 64, 0), 0);
            midi.addEvent(juce::MidiMessage::controllerEvent(midiChannel, 66, 0), 0);
            midi.addEvent(juce::MidiMessage::controllerEvent(midiChannel, 67, 0), 0);
            midi.addEvent(juce::MidiMessage::controllerEvent(midiChannel, 120, 0), 0);
            midi.addEvent(juce::MidiMessage::controllerEvent(midiChannel, 123, 0), 0);
        };

        const auto channelCount = juce::jmax(
            2,
            juce::jmax(slot.plugin->getTotalNumInputChannels(), slot.plugin->getTotalNumOutputChannels())
        );
        const auto blockSamples = juce::jmax(64, currentBlockSize > 0 ? currentBlockSize : 512);
        juce::AudioBuffer<float> processBuffer(channelCount, blockSamples);
        processBuffer.clear();
        juce::MidiBuffer midi;
        if (channel <= 0)
        {
            for (int midiChannel = 1; midiChannel <= 16; ++midiChannel)
                enqueueChannel(midi, midiChannel);
        }
        else
        {
            enqueueChannel(midi, clampMidiChannel(channel));
        }
        slot.plugin->processBlock(processBuffer, midi);
    }

    void appendPersistentGraphScheduledMidiMessages(PersistentGraphSlot& slot,
                                                    juce::MidiBuffer& destination,
                                                    int64_t blockStart,
                                                    int numSamples)
    {
        if (slot.scheduledEvents.isEmpty())
            return;

        const auto blockEnd = blockStart + juce::jmax(1, numSamples);

        // Partition in-place: compact future events to the front
        int keepCount = 0;
        graphMidiReady.clearQuick();
        for (int i = 0; i < slot.scheduledEvents.size(); ++i)
        {
            auto& event = slot.scheduledEvents.getReference(i);
            if (event.frame >= blockEnd)
            {
                if (keepCount != i)
                    slot.scheduledEvents.getReference(keepCount) = std::move(event);
                ++keepCount;
            }
            else
            {
                if (event.frame < blockStart)
                    event.frame = blockStart;
                graphMidiReady.add(std::move(event));
            }
        }
        slot.scheduledEvents.removeRange(keepCount, slot.scheduledEvents.size() - keepCount);

        if (graphMidiReady.isEmpty())
            return;

        std::sort(graphMidiReady.begin(), graphMidiReady.end(),
            [](const ScheduledMidiEvent& a, const ScheduledMidiEvent& b)
        {
            if (a.frame != b.frame)
                return a.frame < b.frame;
            if (a.priority != b.priority)
                return a.priority < b.priority;
            return a.sequence < b.sequence;
        });

        for (const auto& event : graphMidiReady)
        {
            const auto samplePosition = static_cast<int>(
                juce::jlimit<int64_t>(0, juce::jmax(0, numSamples - 1), event.frame - blockStart)
            );
            destination.addEvent(event.message, samplePosition);
        }
    }

    bool schedulePersistentGraphMidi(const juce::var& slotsVar,
                                     int64_t baseOffsetFrames,
                                     int& scheduledCount,
                                     juce::String& error)
    {
        auto* slotsArray = slotsVar.getArray();
        if (slotsArray == nullptr)
        {
            error = "schedule_graph_midi requires a slots array";
            return false;
        }

        const auto currentFrame = renderedSampleFrames.load();
        const auto resetFrame = currentFrame + baseOffsetFrames;
        scheduledCount = 0;

        for (const auto& slotVar : *slotsArray)
        {
            auto* slotObject = slotVar.getDynamicObject();
            if (slotObject == nullptr)
                continue;

            const auto slotIndex = static_cast<int>(slotObject->hasProperty("slot_index")
                ? slotObject->getProperty("slot_index")
                : juce::var(-1));
            if (!juce::isPositiveAndBelow(slotIndex, static_cast<int>(persistentGraphSlots.size())))
            {
                error = "Graph slot not loaded";
                return false;
            }

            auto& slot = persistentGraphSlots[static_cast<size_t>(slotIndex)];
            if (slot.plugin == nullptr)
            {
                error = "Graph slot not loaded";
                return false;
            }

            const auto loopEpoch = juce::jmax<int64_t>(
                0,
                static_cast<int64_t>(slotObject->hasProperty("loop_epoch")
                    ? static_cast<double>(slotObject->getProperty("loop_epoch"))
                    : 0.0)
            );
            const auto clearChannelsVar = slotObject->getProperty("clear_channels");
            const auto resetChannelsVar = slotObject->getProperty("reset_channels");
            const auto eventsVar = slotObject->getProperty("events");
            juce::Array<int> resetChannels;

            if (clearChannelsVar.isArray())
            {
                if (auto* clearArray = clearChannelsVar.getArray())
                {
                    for (const auto& channelVar : *clearArray)
                        clearPersistentGraphScheduledEvents(slot, static_cast<int>(channelVar), loopEpoch, resetFrame);
                }
            }

            if (resetChannelsVar.isArray())
            {
                if (auto* resetArray = resetChannelsVar.getArray())
                {
                    for (const auto& channelVar : *resetArray)
                    {
                        const auto channel = clampMidiChannel(static_cast<int>(channelVar));
                        clearPersistentGraphScheduledEvents(slot, channel, loopEpoch, resetFrame);
                        resetChannels.addIfNotAlreadyThere(channel);
                    }
                }
            }

            for (const auto channel : resetChannels)
                scheduledCount += appendScheduledPanicEvents(slot.scheduledEvents, channel, resetFrame, loopEpoch);

            auto* eventsArray = eventsVar.getArray();
            if (eventsArray == nullptr)
                continue;

            for (const auto& eventVar : *eventsArray)
            {
                auto* eventObject = eventVar.getDynamicObject();
                if (eventObject == nullptr)
                    continue;

                const auto type = eventObject->getProperty("type").toString().trim().toLowerCase();
                const auto channel = clampMidiChannel(static_cast<int>(eventObject->hasProperty("channel")
                    ? eventObject->getProperty("channel")
                    : juce::var(kDefaultMidiChannel)));
                const auto note = clampMidiNote(static_cast<int>(eventObject->hasProperty("note")
                    ? eventObject->getProperty("note")
                    : juce::var(60)));
                const auto velocity = clampMidiVelocity(static_cast<float>(eventObject->hasProperty("velocity")
                    ? static_cast<double>(eventObject->getProperty("velocity"))
                    : 0.0));
                const auto controller = juce::jlimit(
                    0,
                    127,
                    static_cast<int>(eventObject->hasProperty("control")
                        ? eventObject->getProperty("control")
                        : juce::var(0))
                );
                const auto controllerValue = juce::jlimit(
                    0,
                    127,
                    static_cast<int>(eventObject->hasProperty("value")
                        ? eventObject->getProperty("value")
                        : juce::var(0))
                );
                const auto sampleOffset = juce::jmax<int64_t>(
                    0,
                    static_cast<int64_t>(eventObject->hasProperty("sample_offset")
                        ? static_cast<double>(eventObject->getProperty("sample_offset"))
                        : 0.0)
                );
                const auto priority = static_cast<int>(eventObject->hasProperty("priority")
                    ? eventObject->getProperty("priority")
                    : juce::var(0));

                juce::MidiMessage message;
                if (type == "note_on")
                    message = juce::MidiMessage::noteOn(channel, note, velocity);
                else if (type == "note_off")
                    message = juce::MidiMessage::noteOff(channel, note, velocity);
                else if (type == "control_change")
                    message = juce::MidiMessage::controllerEvent(channel, controller, controllerValue);
                else
                    continue;

                const auto targetFrame = currentFrame + baseOffsetFrames + sampleOffset;
                slot.scheduledEvents.add({
                    targetFrame,
                    priority,
                    scheduledMidiSequence.fetch_add(1),
                    loopEpoch,
                    message,
                });
                ++scheduledCount;
            }
        }

        return true;
    }

    bool configurePersistentGraphEffectChain(
        PersistentGraphSlot& slot,
        const juce::var& fxChainVar,
        int trackIndex,
        juce::Array<juce::var>& trackErrors
    )
    {
        for (auto& effectSlot : slot.fxChain)
            releasePersistentGraphEffectSlot(effectSlot);
        slot.fxChain.clear();

        auto* fxArray = fxChainVar.getArray();
        if (fxArray == nullptr || fxArray->isEmpty())
            return true;

        slot.fxChain.reserve(static_cast<size_t>(fxArray->size()));
        for (int fxIndex = 0; fxIndex < fxArray->size(); ++fxIndex)
        {
            auto* fxObject = fxArray->getReference(fxIndex).getDynamicObject();
            if (fxObject == nullptr)
            {
                auto* errorObject = new juce::DynamicObject();
                errorObject->setProperty("track_index", trackIndex);
                errorObject->setProperty("fx_index", fxIndex);
                errorObject->setProperty("message", "FX payload must be an object");
                trackErrors.add(juce::var(errorObject));
                continue;
            }

            const auto pluginPath = normaliseVst3PathForSettings(
                fxObject->getProperty("plugin_path").toString().trim()
            );
            const auto statePath = fxObject->getProperty("state_path").toString().trim();
            const auto parameterSignature = parameterPayloadSignature(fxObject->getProperty("parameters"));
            const auto name = fxObject->hasProperty("name")
                ? fxObject->getProperty("name").toString().trim()
                : juce::String();

            if (pluginPath.isEmpty())
            {
                auto* errorObject = new juce::DynamicObject();
                errorObject->setProperty("track_index", trackIndex);
                errorObject->setProperty("fx_index", fxIndex);
                errorObject->setProperty("message", "Missing FX plugin path");
                trackErrors.add(juce::var(errorObject));
                continue;
            }

            juce::String createError;
            auto instance = createPreparedGraphPluginInstance(
                pluginPath,
                statePath,
                fxObject->getProperty("parameters"),
                createError
            );
            if (instance == nullptr)
            {
                auto* errorObject = new juce::DynamicObject();
                errorObject->setProperty("track_index", trackIndex);
                errorObject->setProperty("fx_index", fxIndex);
                errorObject->setProperty("plugin_path", pluginPath);
                errorObject->setProperty("message", createError.isNotEmpty() ? createError : "Could not create FX instance");
                trackErrors.add(juce::var(errorObject));
                continue;
            }

            PersistentGraphSlot::GraphEffectSlot effectSlot;
            effectSlot.name = name.isNotEmpty() ? name : juce::File(pluginPath).getFileNameWithoutExtension();
            effectSlot.pluginPath = pluginPath;
            effectSlot.statePath = statePath;
            effectSlot.parameterSignature = parameterSignature;
            effectSlot.plugin = std::move(instance);
            slot.fxChain.push_back(std::move(effectSlot));
        }

        return true;
    }

    void resetPersistentGraphSlotProcessingState(PersistentGraphSlot& slot)
    {
        if (slot.plugin != nullptr)
            slot.plugin->reset();
        for (auto& effectSlot : slot.fxChain)
        {
            if (effectSlot.plugin != nullptr)
                effectSlot.plugin->reset();
        }
        slot.peakLevel = 0.0f;
    }

    void processPersistentGraphEffectChain(PersistentGraphSlot& slot, juce::AudioBuffer<float>& stereoBuffer)
    {
        if (slot.fxChain.empty() || stereoBuffer.getNumSamples() <= 0)
            return;

        for (auto& effectSlot : slot.fxChain)
        {
            auto* plugin = effectSlot.plugin.get();
            if (plugin == nullptr)
                continue;

            const auto channelCount = juce::jmax(
                2,
                juce::jmax(plugin->getTotalNumInputChannels(), plugin->getTotalNumOutputChannels())
            );
            juce::AudioBuffer<float> processBuffer(channelCount, stereoBuffer.getNumSamples());
            processBuffer.clear();
            copyStereoBufferToPluginInput(*plugin, processBuffer, stereoBuffer);

            juce::MidiBuffer midi;
            plugin->processBlock(processBuffer, midi);
            extractPluginOutputToStereo(*plugin, processBuffer, stereoBuffer);
        }
    }

    void preparePersistentPluginGraphForPlayback()
    {
        for (auto& slot : persistentGraphSlots)
        {
            if (slot.plugin == nullptr)
                continue;
            slot.plugin->setRateAndBufferSizeDetails(currentSampleRate, currentBlockSize);
            slot.plugin->prepareToPlay(currentSampleRate, currentBlockSize);
            slot.plugin->suspendProcessing(false);
            for (auto& effectSlot : slot.fxChain)
            {
                if (effectSlot.plugin == nullptr)
                    continue;
                effectSlot.plugin->setRateAndBufferSizeDetails(currentSampleRate, currentBlockSize);
                effectSlot.plugin->prepareToPlay(currentSampleRate, currentBlockSize);
                effectSlot.plugin->suspendProcessing(false);
            }
            resetPersistentGraphSlotProcessingState(slot);
        }
    }

    void releasePersistentPluginGraphResources()
    {
        for (auto& slot : persistentGraphSlots)
        {
            if (slot.plugin == nullptr)
                continue;
            slot.plugin->suspendProcessing(true);
            slot.plugin->releaseResources();
            for (auto& effectSlot : slot.fxChain)
            {
                if (effectSlot.plugin == nullptr)
                    continue;
                effectSlot.plugin->suspendProcessing(true);
                effectSlot.plugin->releaseResources();
            }
        }
    }

    bool configurePersistentPluginGraph(const juce::var& tracksVar,
                                        juce::Array<juce::var>& trackErrors,
                                        juce::String& error)
    {
        auto* tracksArray = tracksVar.getArray();
        if (tracksArray == nullptr || tracksArray->isEmpty())
        {
            error = "configure_plugin_graph requires at least one track";
            return false;
        }

        if (persistentGraphSlots.size() > static_cast<size_t>(tracksArray->size()))
        {
            if (graphEditorSlotIndex >= tracksArray->size())
                closeGraphEditorWindow();
            for (size_t index = static_cast<size_t>(tracksArray->size()); index < persistentGraphSlots.size(); ++index)
                releasePersistentGraphSlot(persistentGraphSlots[index]);
            persistentGraphSlots.resize(static_cast<size_t>(tracksArray->size()));
        }
        else if (persistentGraphSlots.size() < static_cast<size_t>(tracksArray->size()))
        {
            persistentGraphSlots.resize(static_cast<size_t>(tracksArray->size()));
        }

        int loadedCount = 0;
        for (int index = 0; index < tracksArray->size(); ++index)
        {
            auto* trackObject = tracksArray->getReference(index).getDynamicObject();
            auto& slot = persistentGraphSlots[static_cast<size_t>(index)];
            if (trackObject == nullptr)
            {
                releasePersistentGraphSlot(slot);
                auto* errorObject = new juce::DynamicObject();
                errorObject->setProperty("track_index", index);
                errorObject->setProperty("message", "Track payload must be an object");
                trackErrors.add(juce::var(errorObject));
                continue;
            }

            const auto pluginPath = normaliseVst3PathForSettings(trackObject->getProperty("plugin_path").toString().trim());
            const auto statePath = trackObject->getProperty("state_path").toString().trim();
            const auto stateMtimeNs = trackObject->hasProperty("state_mtime_ns")
                ? static_cast<int64_t>(static_cast<double>(trackObject->getProperty("state_mtime_ns")))
                : int64_t(0);
            const auto parameterSignature = parameterPayloadSignature(trackObject->getProperty("parameters"));
            const auto fxChainSignature = graphEffectChainPayloadSignature(trackObject->getProperty("fx_chain"));
            const auto name = trackObject->hasProperty("name")
                ? trackObject->getProperty("name").toString().trim()
                : juce::String();
            const auto gain = trackObject->hasProperty("gain")
                ? static_cast<float>(static_cast<double>(trackObject->getProperty("gain")))
                : 1.0f;
            const auto pan = trackObject->hasProperty("pan")
                ? static_cast<float>(static_cast<double>(trackObject->getProperty("pan")))
                : 0.0f;

            if (pluginPath.isEmpty())
            {
                releasePersistentGraphSlot(slot);
                auto* errorObject = new juce::DynamicObject();
                errorObject->setProperty("track_index", index);
                errorObject->setProperty("message", "Missing plugin path");
                trackErrors.add(juce::var(errorObject));
                continue;
            }

            const auto canReuse = slot.plugin != nullptr
                && slot.pluginPath == pluginPath
                && slot.statePath == statePath
                && (static_cast<bool>(graphTransportEnabled.load()) || slot.stateMtimeNs == stateMtimeNs)
                && slot.parameterSignature == parameterSignature
                && slot.fxChainSignature == fxChainSignature;
            if (canReuse)
            {
                slot.name = name.isNotEmpty() ? name : juce::File(pluginPath).getFileNameWithoutExtension();
                slot.scheduledEvents.clear();
                slot.gain = gain;
                slot.pan = pan;
                slot.peakLevel = 0.0f;
                ++loadedCount;
                continue;
            }

            if (graphEditorSlotIndex == index)
                closeGraphEditorWindow();
            releasePersistentGraphSlot(slot);

            juce::String createError;
            auto instance = createPreparedGraphPluginInstance(
                pluginPath,
                statePath,
                trackObject->getProperty("parameters"),
                createError
            );
            if (instance == nullptr)
            {
                auto* errorObject = new juce::DynamicObject();
                errorObject->setProperty("track_index", index);
                errorObject->setProperty("plugin_path", pluginPath);
                errorObject->setProperty("message", createError.isNotEmpty() ? createError : "Could not create plugin instance");
                trackErrors.add(juce::var(errorObject));
                continue;
            }

            slot.name = name.isNotEmpty() ? name : juce::File(pluginPath).getFileNameWithoutExtension();
            slot.pluginPath = pluginPath;
            slot.statePath = statePath;
            slot.stateMtimeNs = stateMtimeNs;
            slot.parameterSignature = parameterSignature;
            slot.fxChainSignature = fxChainSignature;
            slot.plugin = std::move(instance);
            configurePersistentGraphEffectChain(slot, trackObject->getProperty("fx_chain"), index, trackErrors);
            slot.scheduledEvents.clear();
            slot.gain = gain;
            slot.pan = pan;
            slot.peakLevel = 0.0f;
            ++loadedCount;
        }

        if (loadedCount <= 0)
        {
            error = "Could not configure plugin graph";
            return false;
        }
        return true;
    }

    void persistManagedState()
    {
        if (managedStateFile == juce::File())
            return;
        savePluginStateToFile(managedStateFile);
    }

    static juce::String encodeInterleavedBusAudio(const juce::AudioBuffer<float>& buffer)
    {
        juce::MemoryOutputStream stream;
        const auto channelCount = buffer.getNumChannels();
        const auto sampleCount = buffer.getNumSamples();
        for (int sample = 0; sample < sampleCount; ++sample)
        {
            for (int channel = 0; channel < channelCount; ++channel)
            {
                const auto value = buffer.getSample(channel, sample);
                stream.write(&value, sizeof(value));
            }
        }
        return juce::Base64::toBase64(stream.getData(), stream.getDataSize());
    }

    void populateInputBuses(juce::AudioBuffer<float>& processBuffer, int numSamples, const juce::var& inputBusesVar)
    {
        auto* plugin = pluginInstance.get();
        if (plugin == nullptr || !inputBusesVar.isArray())
            return;

        if (auto* busesArray = inputBusesVar.getArray())
        {
            for (const auto& busVar : *busesArray)
            {
                auto* busObject = busVar.getDynamicObject();
                if (busObject == nullptr)
                    continue;

                const auto busIndex = static_cast<int>(busObject->getProperty("bus_index"));
                if (busIndex < 0 || busIndex >= plugin->getBusCount(true))
                    continue;

                auto busBuffer = plugin->getBusBuffer(processBuffer, true, busIndex);
                busBuffer.clear();
                if (busBuffer.getNumChannels() <= 0)
                    continue;

                const auto base64Audio = busObject->getProperty("audio_b64").toString();
                if (base64Audio.isEmpty())
                    continue;

                const auto providedChannels = juce::jmax(
                    1,
                    static_cast<int>(busObject->hasProperty("channels")
                        ? busObject->getProperty("channels")
                        : juce::var(busBuffer.getNumChannels())))
                ;

                juce::MemoryOutputStream decoded;
                if (!juce::Base64::convertFromBase64(decoded, base64Audio))
                    continue;

                const auto totalFloats = static_cast<int>(decoded.getDataSize() / sizeof(float));
                const auto availableFrames = providedChannels > 0 ? totalFloats / providedChannels : 0;
                auto* samples = static_cast<const float*>(decoded.getData());

                for (int channel = 0; channel < busBuffer.getNumChannels(); ++channel)
                {
                    const auto sourceChannel = channel < providedChannels ? channel : 0;
                    auto* destination = busBuffer.getWritePointer(channel);
                    for (int sample = 0; sample < numSamples; ++sample)
                    {
                        if (sample < availableFrames)
                            destination[sample] = samples[(sample * providedChannels) + sourceChannel];
                        else
                            destination[sample] = 0.0f;
                    }
                }
            }
        }
    }

    juce::var describeRenderedOutputBuses(juce::AudioBuffer<float>& processBuffer) const
    {
        juce::Array<juce::var> outputs;
        auto* plugin = pluginInstance.get();
        if (plugin == nullptr)
            return juce::var(outputs);

        for (int busIndex = 0; busIndex < plugin->getBusCount(false); ++busIndex)
        {
            const auto* bus = plugin->getBus(false, busIndex);
            if (bus == nullptr)
                continue;

            auto* object = new juce::DynamicObject();
            object->setProperty("bus_index", busIndex);
            object->setProperty("name", bus->getName());
            object->setProperty("is_main", bus->isMain());
            object->setProperty("enabled", bus->isEnabled());
            object->setProperty("channel_count", bus->getNumberOfChannels());

            auto busBuffer = plugin->getBusBuffer(processBuffer, false, busIndex);
            if (bus->isEnabled() && busBuffer.getNumChannels() > 0)
            {
                object->setProperty("audio_b64", encodeInterleavedBusAudio(busBuffer));
                object->setProperty("channels", busBuffer.getNumChannels());
                object->setProperty("frames", busBuffer.getNumSamples());
                object->setProperty("format", "f32le-interleaved");
            }

            outputs.add(juce::var(object));
        }

        return juce::var(outputs);
    }

    juce::var renderOfflineAudioBlock(int numSamples, const juce::var& inputBusesVar)
    {
        auto response = makeResponse(true, "Rendered audio");
        const auto channelCount = juce::jmax(
            pluginInstance != nullptr ? pluginInstance->getTotalNumInputChannels() : 0,
            pluginInstance != nullptr ? pluginInstance->getTotalNumOutputChannels() : 2
        );
        juce::AudioBuffer<float> buffer(juce::jmax(2, channelCount), juce::jmax(1, numSamples));
        buffer.clear();

        {
            juce::ScopedLock lock(pluginLock);
            if (pluginInstance == nullptr)
                return makeResponse(false, "No plugin loaded");

            populateInputBuses(buffer, numSamples, inputBusesVar);

            juce::MidiBuffer midi;
            keyboardState.processNextMidiBuffer(midi, 0, numSamples, true);
            appendPendingMidiMessages(midi);
            appendScheduledMidiMessages(midi, numSamples);
            pluginInstance->processBlock(buffer, midi);
            renderedSampleFrames.fetch_add(numSamples);
        }

        juce::AudioBuffer<float> mainBusBuffer(2, numSamples);
        mainBusBuffer.clear();
        if (pluginInstance != nullptr && pluginInstance->getBusCount(false) > 0)
        {
            auto renderedMainBus = pluginInstance->getBusBuffer(buffer, false, 0);
            if (renderedMainBus.getNumChannels() > 0)
            {
                const auto leftChannel = 0;
                const auto rightChannel = renderedMainBus.getNumChannels() > 1 ? 1 : 0;
                for (int sample = 0; sample < numSamples; ++sample)
                {
                    mainBusBuffer.setSample(0, sample, renderedMainBus.getSample(leftChannel, sample));
                    mainBusBuffer.setSample(1, sample, renderedMainBus.getSample(rightChannel, sample));
                }
            }
        }

        pluginOutputPeakLevel = peakLevelForBuffer(mainBusBuffer);
        setResponseField(response, "audio_b64", encodeInterleavedBusAudio(mainBusBuffer));
        setResponseField(response, "channels", 2);
        setResponseField(response, "format", "f32le-interleaved");
        setResponseField(response, "output_buses", describeRenderedOutputBuses(buffer));
        return response;
    }

    juce::var renderOfflinePluginGraph(const juce::var& tracksVar, int numSamples)
    {
        if (!tracksVar.isArray())
            return makeResponse(false, "render_plugin_graph requires a tracks array");

        auto response = makeResponse(true, "Rendered plugin graph");
        auto* tracksArray = tracksVar.getArray();
        if (tracksArray == nullptr || tracksArray->isEmpty())
            return makeResponse(false, "render_plugin_graph requires at least one track");

        juce::Array<juce::var> trackErrors;
        juce::String error;
        if (!configurePersistentPluginGraph(tracksVar, trackErrors, error))
        {
            auto failedResponse = makeResponse(false, error.isNotEmpty() ? error : "Could not build plugin graph");
            if (!trackErrors.isEmpty())
                setResponseField(failedResponse, "track_errors", juce::var(trackErrors));
            return failedResponse;
        }

        std::vector<OfflineGraphTrack> graphTracks;
        graphTracks.reserve(static_cast<size_t>(tracksArray->size()));
        for (int trackIndex = 0; trackIndex < tracksArray->size(); ++trackIndex)
        {
            auto* trackObject = tracksArray->getReference(trackIndex).getDynamicObject();
            if (trackObject == nullptr)
                continue;
            if (!juce::isPositiveAndBelow(trackIndex, static_cast<int>(persistentGraphSlots.size())))
                continue;

            auto& slot = persistentGraphSlots[static_cast<size_t>(trackIndex)];
            if (slot.plugin == nullptr)
                continue;

            OfflineGraphTrack graphTrack;
            graphTrack.name = slot.name;
            graphTrack.pluginPath = slot.pluginPath;
            graphTrack.slot = &slot;
            graphTrack.plugin = slot.plugin.get();
            graphTrack.gain = trackObject->hasProperty("gain")
                ? static_cast<float>(static_cast<double>(trackObject->getProperty("gain")))
                : slot.gain;
            graphTrack.pan = trackObject->hasProperty("pan")
                ? static_cast<float>(static_cast<double>(trackObject->getProperty("pan")))
                : slot.pan;

            const auto eventsVar = trackObject->getProperty("events");
            if (auto* eventsArray = eventsVar.getArray())
            {
                graphTrack.events.reserve(static_cast<size_t>(eventsArray->size()));
                for (const auto& eventVar : *eventsArray)
                {
                    auto* eventObject = eventVar.getDynamicObject();
                    if (eventObject == nullptr)
                        continue;

                    const auto type = eventObject->getProperty("type").toString().trim().toLowerCase();
                    const auto channel = clampMidiChannel(static_cast<int>(
                        eventObject->hasProperty("channel") ? eventObject->getProperty("channel") : juce::var(kDefaultMidiChannel)
                    ));
                    const auto note = clampMidiNote(static_cast<int>(
                        eventObject->hasProperty("note") ? eventObject->getProperty("note") : juce::var(60)
                    ));
                    const auto velocity = clampMidiVelocity(static_cast<float>(
                        eventObject->hasProperty("velocity") ? static_cast<double>(eventObject->getProperty("velocity")) : 0.0
                    ));
                    const auto controller = juce::jlimit(
                        0,
                        127,
                        static_cast<int>(eventObject->hasProperty("control")
                            ? eventObject->getProperty("control")
                            : juce::var(0))
                    );
                    const auto controllerValue = juce::jlimit(
                        0,
                        127,
                        static_cast<int>(eventObject->hasProperty("value")
                            ? eventObject->getProperty("value")
                            : juce::var(0))
                    );
                    const auto sampleOffset = juce::jlimit<int64_t>(
                        0,
                        juce::jmax<int64_t>(0, numSamples - 1),
                        static_cast<int64_t>(eventObject->hasProperty("sample_offset")
                            ? static_cast<double>(eventObject->getProperty("sample_offset"))
                            : 0.0)
                    );
                    const auto priority = static_cast<int>(
                        eventObject->hasProperty("priority") ? eventObject->getProperty("priority") : juce::var(0)
                    );

                    juce::MidiMessage message;
                    if (type == "note_on")
                        message = juce::MidiMessage::noteOn(channel, note, velocity);
                    else if (type == "note_off")
                        message = juce::MidiMessage::noteOff(channel, note, velocity);
                    else if (type == "control_change")
                        message = juce::MidiMessage::controllerEvent(channel, controller, controllerValue);
                    else
                        continue;

                    graphTrack.events.push_back({ sampleOffset, priority, static_cast<int64_t>(graphTrack.events.size()), 0, message });
                }
            }

            std::sort(graphTrack.events.begin(), graphTrack.events.end(), [](const ScheduledMidiEvent& a, const ScheduledMidiEvent& b)
            {
                if (a.frame != b.frame)
                    return a.frame < b.frame;
                if (a.priority != b.priority)
                    return a.priority < b.priority;
                return a.sequence < b.sequence;
            });

            graphTracks.push_back(std::move(graphTrack));
        }

        if (graphTracks.empty())
        {
            auto failedResponse = makeResponse(false, "Could not build plugin graph");
            if (!trackErrors.isEmpty())
                setResponseField(failedResponse, "track_errors", juce::var(trackErrors));
            return failedResponse;
        }

        juce::AudioBuffer<float> mixBuffer(2, juce::jmax(1, numSamples));
        mixBuffer.clear();
        const auto blockSize = juce::jmax(64, juce::jmin(juce::jmax(64, currentBlockSize > 0 ? currentBlockSize : 512), juce::jmax(1, numSamples)));

        juce::ScopedLock lock(pluginLock);
        for (int blockStart = 0; blockStart < numSamples; blockStart += blockSize)
        {
            const auto blockSamples = juce::jmin(blockSize, numSamples - blockStart);
            for (auto& graphTrack : graphTracks)
            {
                auto* plugin = graphTrack.plugin;
                if (plugin == nullptr)
                    continue;

                const auto trackChannelCount = juce::jmax(
                    2,
                    juce::jmax(plugin->getTotalNumInputChannels(), plugin->getTotalNumOutputChannels())
                );
                juce::AudioBuffer<float> processBuffer(trackChannelCount, blockSamples);
                processBuffer.clear();

                juce::MidiBuffer midi;
                for (const auto& event : graphTrack.events)
                {
                    if (event.frame < blockStart || event.frame >= blockStart + blockSamples)
                        continue;
                    midi.addEvent(event.message, static_cast<int>(event.frame - blockStart));
                }

                plugin->processBlock(processBuffer, midi);

                juce::AudioBuffer<float> stereoBuffer(2, blockSamples);
                extractPluginOutputToStereo(*plugin, processBuffer, stereoBuffer);
                processPersistentGraphEffectChain(*graphTrack.slot, stereoBuffer);
                applyOutputMixToBuffer(stereoBuffer, graphTrack.gain, graphTrack.pan);
                graphTrack.slot->peakLevel = peakLevelForBuffer(stereoBuffer);
                mixBuffer.addFrom(0, blockStart, stereoBuffer, 0, 0, blockSamples);
                mixBuffer.addFrom(1, blockStart, stereoBuffer, 1, 0, blockSamples);
            }
        }

        setResponseField(response, "audio_b64", encodeInterleavedBusAudio(mixBuffer));
        setResponseField(response, "channels", 2);
        setResponseField(response, "format", "f32le-interleaved");
        setResponseField(response, "rendered_track_count", static_cast<int>(graphTracks.size()));
        if (!trackErrors.isEmpty())
            setResponseField(response, "track_errors", juce::var(trackErrors));
        return response;
    }

    void processPersistentPluginGraphTransport(juce::AudioBuffer<float>& buffer,
                                               int numSamples,
                                               int64_t blockStart)
    {
        if (persistentGraphSlots.empty())
            return;

        // Reuse pre-allocated stereo scratch buffer
        graphStereoBuffer.setSize(2, numSamples, false, false, true);

        for (auto& slot : persistentGraphSlots)
        {
            auto* plugin = slot.plugin.get();
            if (plugin == nullptr)
                continue;

            const auto trackChannelCount = juce::jmax(
                2,
                juce::jmax(plugin->getTotalNumInputChannels(), plugin->getTotalNumOutputChannels())
            );
            // Reuse pre-allocated process buffer, resizing only when channel count grows
            graphProcessBuffer.setSize(trackChannelCount, numSamples, false, false, true);
            graphProcessBuffer.clear();

            juce::MidiBuffer midi;
            appendPersistentGraphScheduledMidiMessages(slot, midi, blockStart, numSamples);
            plugin->processBlock(graphProcessBuffer, midi);

            graphStereoBuffer.clear();
            extractPluginOutputToStereo(*plugin, graphProcessBuffer, graphStereoBuffer);
            processPersistentGraphEffectChain(slot, graphStereoBuffer);
            applyOutputMixToBuffer(graphStereoBuffer, slot.gain, slot.pan);
            slot.peakLevel = peakLevelForBuffer(graphStereoBuffer);
            buffer.addFrom(0, 0, graphStereoBuffer, 0, 0, numSamples);
            buffer.addFrom(1, 0, graphStereoBuffer, 1, 0, numSamples);
        }
    }

    void releaseAudioEngineEffectSlot(AudioEngineTrack::EffectSlot& slot)
    {
        if (slot.plugin != nullptr)
        {
            slot.plugin->suspendProcessing(true);
            slot.plugin->releaseResources();
        }
        slot.plugin.reset();
        slot.name.clear();
        slot.pluginPath.clear();
        slot.statePath.clear();
        slot.stateMtimeNs = 0;
        slot.parameterSignature.clear();
    }

    void releaseAudioEngineSharedFxBus(AudioEngineSharedFxBus& bus)
    {
        if (bus.plugin != nullptr)
        {
            bus.plugin->suspendProcessing(true);
            bus.plugin->releaseResources();
        }
        bus.plugin.reset();
        bus.id.clear();
        bus.name.clear();
        bus.pluginPath.clear();
        bus.statePath.clear();
        bus.parameterSignature.clear();
        bus.peakLevel = 0.0f;
        bus.processBuffer.setSize(0, 0);
        bus.stereoBuffer.setSize(0, 0);
    }

    void releaseAudioEngineTrack(AudioEngineTrack& track)
    {
        if (track.plugin != nullptr)
        {
            track.plugin->suspendProcessing(true);
            track.plugin->releaseResources();
        }
        track.kind = AudioEngineTrackKind::instrument;
        track.plugin.reset();
        for (auto& effectSlot : track.fxChain)
            releaseAudioEngineEffectSlot(effectSlot);
        track.fxChain.clear();
        track.notes.clear();
        track.noteOffs.clear();
        track.audioClips.clear();
        track.automationLanes.clear();
        track.name.clear();
        track.pluginPath.clear();
        track.statePath.clear();
        track.stateMtimeNs = 0;
        track.parameterSignature.clear();
        track.fxChainSignature.clear();
        track.parameterIndexLookup.clear();
        track.baseVolume = 1.0f;
        track.basePan = 0.0f;
        track.baseOutputGainDb = 0.0f;
        track.fxBypassed = false;
        track.audible = true;
        track.editorAudition = false;
        track.processBuffer.setSize(0, 0);
        track.stereoBuffer.setSize(0, 0);
        track.peakLevel = 0.0f;
        track.livePreviewMessages.clear();
        track.livePreviewActiveNotes = 0;
        track.livePreviewTailActive = false;
        track.livePreviewTailSilentBlocks = 0;
    }

    void clearAudioEngine()
    {
        closeAllAudioEngineTrackEditorWindows();
        closeAllAudioEngineEffectEditorWindows();
        audioEngine.running = false;
        audioEngine.bootstrapPending = false;
        clearQueuedAudioEngineTrackParameterUpdates();
        for (auto& track : audioEngine.tracks)
            releaseAudioEngineTrack(track);
        audioEngine.tracks.clear();
        for (auto& bus : audioEngine.sharedFxBuses)
            releaseAudioEngineSharedFxBus(bus);
        audioEngine.sharedFxBuses.clear();
        for (auto& effectSlot : audioEngine.masterFxChain)
            releaseAudioEngineEffectSlot(effectSlot);
        audioEngine.masterFxChain.clear();
        audioEngine.masterFxChainSignature.clear();
        audioEngine.masterVolume = 1.0f;
        audioEngine.masterFxBypassed = false;
        audioEngineTrackCount.store(0, std::memory_order_release);
        masterSettingsPending.store(false, std::memory_order_release);
        audioEngine.positionFrame = 0;
        audioEngine.metronomeEnabled = false;
        audioEngine.metronomeClickBuffer.setSize(0, 0);
        audioEngine.metronomeAccentBuffer.setSize(0, 0);
        clearAudioEngineTailState();
        refreshRealtimeTransportSnapshot();
    }

    void resetAudioEngineTrackProcessingState(AudioEngineTrack& track)
    {
        if (track.plugin != nullptr)
            track.plugin->reset();
        for (auto& effectSlot : track.fxChain)
        {
            if (effectSlot.plugin != nullptr)
                effectSlot.plugin->reset();
        }
        for (auto& lane : track.automationLanes)
            lane.lastAppliedValue = std::numeric_limits<float>::quiet_NaN();
        track.peakLevel = 0.0f;
        track.transportSeekFlushPending = false;
        track.sounding = {};
        track.pendingNoteEdit = false;
        track.livePreviewMessages.clear();
        track.livePreviewActiveNotes = 0;
        track.livePreviewTailActive = false;
        track.livePreviewTailSilentBlocks = 0;
    }

    void resetAudioEngineSharedFxBusProcessingState(AudioEngineSharedFxBus& bus)
    {
        if (bus.plugin != nullptr)
            bus.plugin->reset();
        bus.peakLevel = 0.0f;
    }

    void resetAudioEngineMasterProcessingState()
    {
        for (auto& effectSlot : audioEngine.masterFxChain)
        {
            if (effectSlot.plugin != nullptr)
                effectSlot.plugin->reset();
        }
    }

    void clearAudioEngineTailState()
    {
        audioEngine.tailStopping = false;
        audioEngine.tailReleasePending = false;
        audioEngine.tailSilentBlocks = 0;
        audioEngine.tailFramesProcessed = 0;
        audioEngine.tailMaxFrames = 0;
    }

    int64_t audioEngineStopTailMaxFrames() const
    {
        constexpr double defaultTailSeconds = 6.0;
        constexpr double maxTailSeconds = 12.0;
        double requestedTailSeconds = 0.0;
        auto accumulateTailSeconds = [&requestedTailSeconds](const auto* plugin)
        {
            if (plugin == nullptr)
                return;
            const auto tailSeconds = plugin->getTailLengthSeconds();
            if (std::isfinite(tailSeconds) && tailSeconds > 0.0)
                requestedTailSeconds = juce::jmax(requestedTailSeconds, tailSeconds);
        };

        for (const auto& track : audioEngine.tracks)
        {
            accumulateTailSeconds(track.plugin.get());
            for (const auto& effectSlot : track.fxChain)
                accumulateTailSeconds(effectSlot.plugin.get());
        }
        for (const auto& bus : audioEngine.sharedFxBuses)
            accumulateTailSeconds(bus.plugin.get());
        for (const auto& effectSlot : audioEngine.masterFxChain)
            accumulateTailSeconds(effectSlot.plugin.get());

        const auto sampleRate = juce::jmax(1.0, currentSampleRate);
        const auto cappedTailSeconds = juce::jlimit(
            0.25,
            maxTailSeconds,
            requestedTailSeconds > 0.0 ? requestedTailSeconds : defaultTailSeconds);
        return juce::jmax<int64_t>(1, static_cast<int64_t>(std::llround(cappedTailSeconds * sampleRate)));
    }

    void prepareTransportStart()
    {
        // JUCE VST3 reset() cycles setActive, which can rebuild sample banks.
        // Flush pending song notes in MIDI order without reinitialising processors.
        const bool flush = audioEngine.running || audioEngine.tailReleasePending;
        for (auto& track : audioEngine.tracks)
        {
            track.transportSeekFlushPending = flush;
            track.pendingNoteEdit = false;
            track.peakLevel = 0.0f;
            for (auto& lane : track.automationLanes)
                lane.lastAppliedValue = std::numeric_limits<float>::quiet_NaN();
        }
    }

    void resetAudioEngineProcessingState()
    {
        for (auto& track : audioEngine.tracks)
            resetAudioEngineTrackProcessingState(track);
        for (auto& bus : audioEngine.sharedFxBuses)
            resetAudioEngineSharedFxBusProcessingState(bus);
        resetAudioEngineMasterProcessingState();
    }

    static float evaluateAudioEngineAutomationLane(const AudioEngineAutomationLane& lane, double tick)
    {
        if (lane.points.empty())
            return lane.defaultValue;

        if (lane.points.size() == 1)
        {
            const auto& point = lane.points.front();
            return tick >= static_cast<double>(point.tick) ? point.value : lane.defaultValue;
        }

        const auto next = std::upper_bound(lane.points.begin(), lane.points.end(), tick,
            [](double time, const AudioEngineAutomationPoint& point) { return time < point.tick; });
        if (next == lane.points.begin()) return lane.defaultValue;
        const auto& previous = *std::prev(next);
        if (next == lane.points.end()) return previous.value;
        const auto proportion = (tick - previous.tick) / juce::jmax(1.0, (double) next->tick - previous.tick);
        return (float) (previous.value + proportion * (next->value - previous.value));
    }

    // A render chunk is monotonic and ends at each loop boundary. Find the
    // first segment once, then advance across breakpoints in sample order.
    // The cursor expires before the audio lock is released or a lane replaced.
    struct MixCursor
    {
        const AudioEngineAutomationLane* lane = nullptr;
        size_t next = 0;

        MixCursor(const AudioEngineAutomationLane* source, double tick) : lane(source)
        {
            if (!lane) return;
            const auto& points = lane->points;
            next = (size_t) (std::upper_bound(points.begin(),points.end(),tick,
                [](double t, const AudioEngineAutomationPoint& point) { return t < point.tick; }) - points.begin());
        }

        float value(double tick)
        {
            const auto& points = lane->points;
            while (next < points.size() && tick >= points[next].tick) ++next;
            if (!next) return lane->defaultValue;
            const auto& a = points[next-1];
            if (next == points.size() || points[next].value == a.value) return a.value;
            const auto& b = points[next];
            const auto fraction = (tick-a.tick) / juce::jmax(1.,double(b.tick)-a.tick);
            return float(a.value + fraction * (b.value-a.value));
        }
    };

    static bool audioEngineTrackHasParameterAutomation(const AudioEngineTrack& track)
    {
        return std::any_of(track.automationLanes.begin(), track.automationLanes.end(), [](const AudioEngineAutomationLane& lane)
        {
            return lane.type == AudioEngineAutomationTargetType::vstParameter
                && lane.parameterIndex >= 0
                && !lane.points.empty();
        });
    }

    static void applyAudioEngineTrackParameterAutomation(AudioEngineTrack& track, double tick)
    {
        const ScopedProfileSample profileSample(HostProfileSection::applyTrackParameterAutomation);
        if (track.automationBypass && track.automationBypass->getValue() >= .5f)
        {
            track.automationWasBypassed = true;
            return;
        }
        const bool resume = std::exchange(track.automationWasBypassed, false);
        for (auto& lane : track.automationLanes)
        {
            if (lane.type != AudioEngineAutomationTargetType::vstParameter
                || lane.parameter == nullptr || lane.parameter == track.automationBypass)
            {
                continue;
            }

            const auto value = juce::jlimit(0.0f, 100.0f, evaluateAudioEngineAutomationLane(lane, tick));
            if (!resume && std::isfinite(lane.lastAppliedValue)
                && std::abs(lane.lastAppliedValue - value) < 0.001f)
            {
                continue;
            }

            lane.parameter->setValue(juce::jlimit(0.0f, 1.0f, value / 100.0f));
            lane.lastAppliedValue = value;
        }
    }

    static void applyAudioEngineTrackMixAutomation(AudioEngineState& engineState,
                                                   AudioEngineTrack& track,
                                                   juce::AudioBuffer<float>& stereoBuffer,
                                                   int64_t chunkStartFrame,
                                                   double sampleRate)
    {
        if (stereoBuffer.getNumSamples() <= 0)
            return;
        if (!track.audible && track.audibleGain == 0.0f)
        {
            stereoBuffer.clear();
            return;
        }

        const AudioEngineAutomationLane* volumeLane = nullptr;
        const AudioEngineAutomationLane* panLane = nullptr;
        const AudioEngineAutomationLane* outputGainLane = nullptr;
        for (const auto& lane : track.automationLanes)
        {
            if (lane.points.empty())
                continue;
            if (lane.type == AudioEngineAutomationTargetType::volume)
                volumeLane = &lane;
            else if (lane.type == AudioEngineAutomationTargetType::pan)
                panLane = &lane;
            else if (lane.type == AudioEngineAutomationTargetType::outputGainDb)
                outputGainLane = &lane;
        }

        if (volumeLane == nullptr && panLane == nullptr && outputGainLane == nullptr)
        {
            const auto gain = juce::jmax(0.0f, track.baseVolume * std::pow(10.0f, track.baseOutputGainDb / 20.0f));
            const auto angle = (track.basePan + 1.0f) * juce::MathConstants<float>::pi * 0.25f;
            const float left = gain * std::cos(angle), right = gain * std::sin(angle);
            stereoBuffer.applyGainRamp(0, 0, stereoBuffer.getNumSamples(), track.previousLeft < 0 ? left : track.previousLeft, left);
            stereoBuffer.applyGainRamp(1, 0, stereoBuffer.getNumSamples(), track.previousRight < 0 ? right : track.previousRight, right);
            track.previousLeft = left;
            track.previousRight = right;
            track.previousVolume = track.baseVolume;
            track.previousPan = track.basePan;
            return;
        }

        const auto staticGain = std::pow(10.0f, track.baseOutputGainDb / 20.0f);
        const auto staticAngle = (track.basePan + 1.0f) * juce::MathConstants<float>::pi * 0.25f;
        const float staticLeft = std::cos(staticAngle), staticRight = std::sin(staticAngle);
        const auto firstTick = engineState.cachedTicks ? engineState.mixTicks[0]
                                                       : engineState.frameToTickDouble(chunkStartFrame, sampleRate);
        MixCursor volumes(volumeLane,firstTick), pans(panLane,firstTick), outputGains(outputGainLane,firstTick);
        const auto sampleCount = stereoBuffer.getNumSamples();
        const auto reference = volumeLane ? aims::mix::volumeReference(volumeLane->defaultValue) : 1.f;
        const auto panReference = panLane ? panLane->defaultValue : 0.f;
        const bool initial = track.previousLeft < 0.f;
        const aims::mix::FaderRamp trim((initial ? track.baseVolume : track.previousVolume) / reference,
                                       track.baseVolume / reference, sampleCount);
        const aims::mix::FaderRamp balance((initial ? track.basePan : track.previousPan) - panReference,
                                          track.basePan - panReference, sampleCount);
        track.previousVolume = track.baseVolume;
        track.previousPan = track.basePan;
        auto lastDb = track.baseOutputGainDb;
        auto linearGain = staticGain;
        auto panValue = track.basePan;
        auto leftPan = staticLeft, rightPan = staticRight;
        auto* left = stereoBuffer.getWritePointer(0);
        auto* right = stereoBuffer.getWritePointer(1);
        float lastGain = 0.f;
        for (int sample = 0; sample < stereoBuffer.getNumSamples(); ++sample)
        {
            const auto tick = sample < engineState.cachedTicks
                ? engineState.mixTicks[(size_t) sample]
                : engineState.frameToTickDouble(chunkStartFrame + sample, sampleRate);
            if (sample == engineState.cachedTicks && sample < (int) engineState.mixTicks.size())
                engineState.mixTicks[(size_t) engineState.cachedTicks++] = tick;
            const auto volume = volumeLane ? aims::mix::volumeAt(volumes.value(tick), trim.at(sample)) : trim.at(sample);
            if (outputGainLane)
            {
                const float db = outputGains.value(tick);
                if (db != lastDb)
                {
                    lastDb = db;
                    linearGain = std::pow(10.f,db/20.f);
                }
            }
            if (panLane || balance.moving())
            {
                const auto pan = panLane ? aims::mix::panAt(pans.value(tick), balance.at(sample)) : balance.at(sample);
                if (pan != panValue)
                {
                    panValue = pan;
                    const auto angle = (pan+1.f)*juce::MathConstants<float>::pi*.25f;
                    leftPan = std::cos(angle);
                    rightPan = std::sin(angle);
                }
            }
            const auto gain = juce::jmax(0.f, volume * linearGain);
            left[sample] *= gain * leftPan;
            right[sample] *= gain * rightPan;
            lastGain = gain;
        }
        track.previousLeft = lastGain * leftPan;
        track.previousRight = lastGain * rightPan;
    }

    void processAudioEngineEffectChain(std::vector<AudioEngineTrack::EffectSlot>& fxChain,
                                       bool bypassed,
                                       juce::AudioBuffer<float>& stereoBuffer,
                                       juce::MidiBuffer& midi, juce::AudioBuffer<float>& processBuffer)
    {
        if (bypassed || fxChain.empty() || stereoBuffer.getNumSamples() <= 0)
            return;

        for (auto& effectSlot : fxChain)
        {
            if (effectSlot.bypassed)
                continue;

            auto* plugin = effectSlot.plugin.get();
            if (plugin == nullptr)
                continue;

            if (plugin->getTotalNumInputChannels() == 2 && plugin->getTotalNumOutputChannels() == 2
                && plugin->getMainBusNumInputChannels() == 2 && plugin->getMainBusNumOutputChannels() == 2)
            {
                midi.clear();
                plugin->processBlock(stereoBuffer, midi);
                continue;
            }

            const auto channelCount = juce::jmax(
                2,
                juce::jmax(plugin->getTotalNumInputChannels(), plugin->getTotalNumOutputChannels())
            );
            processBuffer.setSize(channelCount, stereoBuffer.getNumSamples(), false, false, true);
            processBuffer.clear();
            copyStereoBufferToPluginInput(*plugin, processBuffer, stereoBuffer);

            midi.clear();
            plugin->processBlock(processBuffer, midi);
            extractPluginOutputToStereo(*plugin, processBuffer, stereoBuffer);
        }
    }

    void processAudioEngineMasterEffectChain(juce::AudioBuffer<float>& stereoBuffer)
    {
        processAudioEngineEffectChain(audioEngine.masterFxChain, audioEngine.masterFxBypassed,
                                      stereoBuffer, audioEngine.effectMidi, audioEngine.effectScratch);
    }

    void processAudioEngineSharedFxBus(AudioEngineSharedFxBus& bus, juce::AudioBuffer<float>& stereoBuffer)
    {
        if (stereoBuffer.getNumSamples() <= 0)
            return;

        if (bus.bypassed || bus.plugin == nullptr)
        {
            bus.peakLevel = peakLevelForBuffer(stereoBuffer);
            return;
        }

        const auto channelCount = juce::jmax(
            2,
            juce::jmax(bus.plugin->getTotalNumInputChannels(), bus.plugin->getTotalNumOutputChannels())
        );
        bus.processBuffer.setSize(channelCount, stereoBuffer.getNumSamples(), false, false, true);
        bus.processBuffer.clear();
        copyStereoBufferToPluginInput(*bus.plugin, bus.processBuffer, stereoBuffer);

        auto& midi = audioEngine.effectMidi;
        midi.clear();
        bus.plugin->processBlock(bus.processBuffer, midi);
        extractPluginOutputToStereo(*bus.plugin, bus.processBuffer, stereoBuffer);
        bus.peakLevel = peakLevelForBuffer(stereoBuffer);
    }

    void updateAudioEngineEffectBypassStates(std::vector<AudioEngineTrack::EffectSlot>& fxChain,
                                             const juce::var& fxChainVar)
    {
        auto* fxArray = fxChainVar.getArray();
        for (int fxIndex = 0; fxIndex < static_cast<int>(fxChain.size()); ++fxIndex)
        {
            bool effectBypassed = false;
            if (fxArray != nullptr && juce::isPositiveAndBelow(fxIndex, fxArray->size()))
            {
                if (auto* fxObject = fxArray->getReference(fxIndex).getDynamicObject())
                    effectBypassed = fxObject->hasProperty("bypassed")
                        && static_cast<bool>(fxObject->getProperty("bypassed"));
            }

            fxChain[static_cast<size_t>(fxIndex)].bypassed = effectBypassed;
        }
    }

    int findAudioEngineSharedFxBusIndex(const juce::String& busId) const
    {
        const auto trimmedId = busId.trim();
        if (trimmedId.isEmpty() || trimmedId.equalsIgnoreCase("master") || trimmedId.equalsIgnoreCase("none"))
            return -1;

        for (int index = 0; index < static_cast<int>(audioEngine.sharedFxBuses.size()); ++index)
        {
            if (audioEngine.sharedFxBuses[static_cast<size_t>(index)].id.equalsIgnoreCase(trimmedId))
                return index;
        }

        return -1;
    }

    std::vector<int> computeAudioEngineSharedFxBusProcessOrder() const
    {
        const auto busCount = static_cast<int>(audioEngine.sharedFxBuses.size());
        std::vector<int> indegrees(static_cast<size_t>(busCount), 0);
        std::vector<std::vector<int>> adjacency(static_cast<size_t>(busCount));

        for (int busIndex = 0; busIndex < busCount; ++busIndex)
        {
            for (const auto& target : audioEngine.sharedFxBuses[static_cast<size_t>(busIndex)].outputTargets)
            {
                const auto downstreamIndex = findAudioEngineSharedFxBusIndex(target);
                if (!juce::isPositiveAndBelow(downstreamIndex, busCount) || downstreamIndex == busIndex)
                    continue;

                adjacency[static_cast<size_t>(busIndex)].push_back(downstreamIndex);
                ++indegrees[static_cast<size_t>(downstreamIndex)];
            }
        }

        std::vector<int> order;
        order.reserve(static_cast<size_t>(busCount));
        std::deque<int> ready;
        for (int busIndex = 0; busIndex < busCount; ++busIndex)
        {
            if (indegrees[static_cast<size_t>(busIndex)] == 0)
                ready.push_back(busIndex);
        }

        while (!ready.empty())
        {
            const auto busIndex = ready.front();
            ready.pop_front();
            order.push_back(busIndex);
            for (const auto downstreamIndex : adjacency[static_cast<size_t>(busIndex)])
            {
                auto& indegree = indegrees[static_cast<size_t>(downstreamIndex)];
                if (--indegree == 0)
                    ready.push_back(downstreamIndex);
            }
        }

        if (static_cast<int>(order.size()) < busCount)
        {
            for (int busIndex = 0; busIndex < busCount; ++busIndex)
            {
                if (std::find(order.begin(), order.end(), busIndex) == order.end())
                    order.push_back(busIndex);
            }
        }

        return order;
    }

    void prepareAudioEngineTrackForPlayback(AudioEngineTrack& track)
    {
        if (track.plugin == nullptr)
        {
            track.processBuffer.setSize(0, 0);
        }
        else
        {
            track.plugin->setRateAndBufferSizeDetails(currentSampleRate, currentBlockSize);
            track.plugin->prepareToPlay(currentSampleRate, currentBlockSize);
            track.plugin->suspendProcessing(false);
        }
        for (auto& effectSlot : track.fxChain)
        {
            if (effectSlot.plugin == nullptr)
                continue;
            effectSlot.plugin->setRateAndBufferSizeDetails(currentSampleRate, currentBlockSize);
            effectSlot.plugin->prepareToPlay(currentSampleRate, currentBlockSize);
            effectSlot.plugin->suspendProcessing(false);
        }
        resetAudioEngineTrackProcessingState(track);
    }

    void prepareAudioEngineMasterForPlayback()
    {
        for (auto& effectSlot : audioEngine.masterFxChain)
        {
            if (effectSlot.plugin == nullptr)
                continue;
            effectSlot.plugin->setRateAndBufferSizeDetails(currentSampleRate, currentBlockSize);
            effectSlot.plugin->prepareToPlay(currentSampleRate, currentBlockSize);
            effectSlot.plugin->suspendProcessing(false);
        }
        resetAudioEngineMasterProcessingState();
    }

    void prepareAudioEngineSharedFxBusesForPlayback()
    {
        for (auto& bus : audioEngine.sharedFxBuses)
        {
            if (bus.plugin == nullptr)
                continue;
            bus.plugin->setRateAndBufferSizeDetails(currentSampleRate, currentBlockSize);
            bus.plugin->prepareToPlay(currentSampleRate, currentBlockSize);
            bus.plugin->suspendProcessing(false);
            resetAudioEngineSharedFxBusProcessingState(bus);
        }
    }

    static void indexTrackNotes(AudioEngineTrack& track)
    {
        // One searchable history per used CC, in channel/controller order.
        // Seeking no longer walks every CC since the beginning of the project.
        std::map<int, std::vector<AudioEngineTrackControllerEvent>> histories;
        uint64_t hash = 14695981039346656037ULL;
        const auto add = [&](int value) { hash = (hash ^ (uint32_t) value) * 1099511628211ULL; };
        add((int) track.notes.size());
        for (const auto& n : track.notes)
        {
            add(n.startTick); add(n.endTick); add(n.channel); add(n.pitch); add(n.velocity);
        }
        const uint64_t notesHash = hash;
        hash = 14695981039346656037ULL;
        for (const auto& ev : track.controllerEvents)
        {
            add(ev.tick); add(ev.channel); add(ev.controller); add(ev.value);
            histories[(ev.channel - 1) * 128 + ev.controller].push_back(ev);
        }
        track.controllerId = hash;
        track.timelineId = (notesHash ^ hash) * 1099511628211ULL;
        track.controllerHistory.clear();
        for (auto& item : histories) track.controllerHistory.push_back(std::move(item.second));
        track.noteOffs = track.notes;
        std::sort(track.noteOffs.begin(), track.noteOffs.end(), [](const auto& a, const auto& b) { return a.endTick < b.endTick; });
        track.usedChannels.fill(false);
        if (track.notes.empty())
            track.usedChannels[kDefaultMidiChannel - 1] = true;
        for (const auto& note : track.notes)
            track.usedChannels[static_cast<size_t>(clampMidiChannel(note.channel) - 1)] = true;
        track.longestNoteTicks = 0;
        for (const auto& note : track.notes)
            track.longestNoteTicks = juce::jmax(track.longestNoteTicks, (int) (note.endTick - note.startTick));
        track.blockMidi.ensureSize(32768 + track.notes.size() * 20 + track.controllerEvents.size() * 10);
    }

    void prepareOfflineWorkers()
    {
        if (!offlineRender) return;
        offlineWorkers.reset();
        const unsigned tracks = static_cast<unsigned>(audioEngine.tracks.size());
        if (tracks < 2) return;
        const auto cores = std::thread::hardware_concurrency();
        const auto setting = juce::SystemStats::getEnvironmentVariable("MUTAGEN_RENDER_THREADS", {}).getIntValue();
        const unsigned threads = juce::jmin(tracks, setting > 0 ? static_cast<unsigned>(setting) : cores / 2);
        if (threads < 2) return;

        // Only the bundled processors have been tested with concurrent
        // instances. Keep sessions with external VSTs on the original path.
        const auto external = [](const auto& plugin)
        {
            return plugin && plugin->getPluginDescription().manufacturerName != "AI Music Studio";
        };
        for (auto& track : audioEngine.tracks)
        {
            if (external(track.plugin)) return;
            for (auto& slot : track.fxChain)
                if (external(slot.plugin)) return;
        }
        offlineTracks.reserve(tracks);
        offlineWorkers = std::make_unique<TrackWorkers>(threads);
    }

    void prepareEngineScratch()
    {
        const int frames = juce::jmax(1, currentBlockSize);
        {
            const juce::SpinLock::ScopedLockType lock(transportSnapshotTrackPeaksLock);
            transportSnapshotTrackPeaks.assign(audioEngine.tracks.size(),0.f);
        }
        ensureScratchBufferSize(frames);
        audioEngine.busOrder = computeAudioEngineSharedFxBusProcessOrder();
        for (auto& bus : audioEngine.sharedFxBuses)
        {
            bus.outputIndices.clear();
            for (const auto& target : bus.outputTargets)
            {
                const auto name = target.trim();
                bus.outputIndices.push_back(name.isEmpty() || name.equalsIgnoreCase("master")
                    ? -2 : findAudioEngineSharedFxBusIndex(name));
            }
        }
        audioEngine.busInputs.resize(audioEngine.sharedFxBuses.size());
        for (auto& input : audioEngine.busInputs)
            input.setSize(2, frames, false, false, true);
        const auto channels = [](const auto& plugin) { return plugin ? juce::jmax(2, plugin->getTotalNumInputChannels(), plugin->getTotalNumOutputChannels()) : 2; };
        const auto connectEffect = [this] (auto& slot)
        {
            if (slot.plugin && slot.plugin->getPlayHead() != &enginePlayHead)
            {
                slot.plugin->setPlayHead(&enginePlayHead);
                mutagen::grid::attach(*slot.plugin, effectClock);
            }
        };
        for (auto& track : audioEngine.tracks)
        {
            if (track.plugin && track.plugin->getPlayHead() != &enginePlayHead) track.plugin->setPlayHead(&enginePlayHead);
            for (auto& fx : track.fxChain) connectEffect(fx);
        }
        for (auto& bus : audioEngine.sharedFxBuses) connectEffect(bus);
        for (auto& fx : audioEngine.masterFxChain) connectEffect(fx);
        int maxChannels = 2;
        for (auto& track : audioEngine.tracks)
        {
            track.busIndex = track.routingTarget.equalsIgnoreCase("none") ? -2 : findAudioEngineSharedFxBusIndex(track.routingTarget);
            track.stereoBuffer.setSize(2, frames, false, false, true);
            track.processBuffer.setSize(channels(track.plugin), frames, false, false, true);
            track.livePreviewMessages.ensureSize(4096);
            for (auto& slot : track.fxChain)
                maxChannels = juce::jmax(maxChannels, channels(slot.plugin));
        }
        for (auto& slot : audioEngine.masterFxChain)
            maxChannels = juce::jmax(maxChannels, channels(slot.plugin));
        for (auto& bus : audioEngine.sharedFxBuses)
            bus.processBuffer.setSize(channels(bus.plugin), frames, false, false, true);
        audioEngine.effectScratch.setSize(maxChannels, frames, false, false, true);
        audioEngine.effectChannels = maxChannels;
        audioEngine.effectMidi.ensureSize(4096);
        prepareOfflineWorkers();
    }

    void prepareAudioEngineForPlayback()
    {
        prepareAudioEngineMetronome();
        for (auto& track : audioEngine.tracks)
            prepareAudioEngineTrackForPlayback(track);
        prepareAudioEngineSharedFxBusesForPlayback();
        prepareAudioEngineMasterForPlayback();
        prepareEngineScratch();
    }

    void releaseAudioEngineResources()
    {
        for (auto& track : audioEngine.tracks)
        {
            if (track.plugin != nullptr)
            {
                track.plugin->suspendProcessing(true);
                track.plugin->releaseResources();
            }
            for (auto& effectSlot : track.fxChain)
            {
                if (effectSlot.plugin != nullptr)
                {
                    effectSlot.plugin->suspendProcessing(true);
                    effectSlot.plugin->releaseResources();
                }
            }
        }
        for (auto& bus : audioEngine.sharedFxBuses)
        {
            if (bus.plugin != nullptr)
            {
                bus.plugin->suspendProcessing(true);
                bus.plugin->releaseResources();
            }
        }
        for (auto& effectSlot : audioEngine.masterFxChain)
        {
            if (effectSlot.plugin != nullptr)
            {
                effectSlot.plugin->suspendProcessing(true);
                effectSlot.plugin->releaseResources();
            }
        }
        audioEngine.metronomeClickBuffer.setSize(0, 0);
        audioEngine.metronomeAccentBuffer.setSize(0, 0);
        clearAudioEngineTailState();
    }

    bool configureAudioEngineTrackEffectChain(AudioEngineTrack& track,
                                              const juce::var& fxChainVar,
                                              int trackIndex,
                                              juce::Array<juce::var>& trackErrors)
    {
        auto* fxArray = fxChainVar.getArray();
        if (fxArray == nullptr || fxArray->isEmpty())
            return true;

        track.fxChain.reserve(static_cast<size_t>(fxArray->size()));
        for (int fxIndex = 0; fxIndex < fxArray->size(); ++fxIndex)
        {
            auto* fxObject = fxArray->getReference(fxIndex).getDynamicObject();
            if (fxObject == nullptr)
            {
                auto* errorObject = new juce::DynamicObject();
                errorObject->setProperty("track_index", trackIndex);
                errorObject->setProperty("fx_index", fxIndex);
                errorObject->setProperty("message", "FX payload must be an object");
                trackErrors.add(juce::var(errorObject));
                continue;
            }

            const auto pluginPath = normaliseVst3PathForSettings(
                fxObject->getProperty("plugin_path").toString().trim()
            );
            const auto statePath = fxObject->getProperty("state_path").toString().trim();
            const auto parameterSignature = parameterPayloadSignature(fxObject->getProperty("parameters"));
            const auto bypassed = fxObject->hasProperty("bypassed")
                && static_cast<bool>(fxObject->getProperty("bypassed"));
            const auto name = fxObject->hasProperty("name")
                ? fxObject->getProperty("name").toString().trim()
                : juce::String();

            if (pluginPath.isEmpty())
            {
                auto* errorObject = new juce::DynamicObject();
                errorObject->setProperty("track_index", trackIndex);
                errorObject->setProperty("fx_index", fxIndex);
                errorObject->setProperty("message", "Missing FX plugin path");
                trackErrors.add(juce::var(errorObject));
                continue;
            }

            juce::String createError;
            auto instance = createPreparedGraphPluginInstance(
                pluginPath,
                statePath,
                fxObject->getProperty("parameters"),
                createError
            );
            if (instance == nullptr)
            {
                auto* errorObject = new juce::DynamicObject();
                errorObject->setProperty("track_index", trackIndex);
                errorObject->setProperty("fx_index", fxIndex);
                errorObject->setProperty("plugin_path", pluginPath);
                errorObject->setProperty("message", createError.isNotEmpty() ? createError : "Could not create FX instance");
                trackErrors.add(juce::var(errorObject));
                continue;
            }

            AudioEngineTrack::EffectSlot effectSlot;
            effectSlot.name = name.isNotEmpty() ? name : juce::File(pluginPath).getFileNameWithoutExtension();
            effectSlot.pluginPath = pluginPath;
            effectSlot.statePath = statePath;
            effectSlot.parameterSignature = parameterSignature;
            effectSlot.bypassed = bypassed;
            effectSlot.plugin = std::move(instance);
            track.fxChain.push_back(std::move(effectSlot));
        }

        return true;
    }

    bool configureAudioEngineMasterEffectChain(AudioEngineState& staging, const juce::var& fxChainVar,
                                               juce::Array<juce::var>& trackErrors)
    {
        auto* fxArray = fxChainVar.getArray();
        if (fxArray == nullptr || fxArray->isEmpty())
            return true;

        staging.masterFxChain.reserve(static_cast<size_t>(fxArray->size()));
        for (int fxIndex = 0; fxIndex < fxArray->size(); ++fxIndex)
        {
            auto* fxObject = fxArray->getReference(fxIndex).getDynamicObject();
            if (fxObject == nullptr)
            {
                auto* errorObject = new juce::DynamicObject();
                errorObject->setProperty("track_index", -1);
                errorObject->setProperty("fx_index", fxIndex);
                errorObject->setProperty("message", "Master FX payload must be an object");
                trackErrors.add(juce::var(errorObject));
                continue;
            }

            const auto pluginPath = normaliseVst3PathForSettings(
                fxObject->getProperty("plugin_path").toString().trim()
            );
            const auto statePath = fxObject->getProperty("state_path").toString().trim();
            const auto parameterSignature = parameterPayloadSignature(fxObject->getProperty("parameters"));
            const auto bypassed = fxObject->hasProperty("bypassed")
                && static_cast<bool>(fxObject->getProperty("bypassed"));
            const auto name = fxObject->hasProperty("name")
                ? fxObject->getProperty("name").toString().trim()
                : juce::String();

            if (pluginPath.isEmpty())
            {
                auto* errorObject = new juce::DynamicObject();
                errorObject->setProperty("track_index", -1);
                errorObject->setProperty("fx_index", fxIndex);
                errorObject->setProperty("message", "Missing master FX plugin path");
                trackErrors.add(juce::var(errorObject));
                continue;
            }

            juce::String createError;
            auto instance = createPreparedGraphPluginInstance(
                pluginPath,
                statePath,
                fxObject->getProperty("parameters"),
                createError
            );
            if (instance == nullptr)
            {
                auto* errorObject = new juce::DynamicObject();
                errorObject->setProperty("track_index", -1);
                errorObject->setProperty("fx_index", fxIndex);
                errorObject->setProperty("plugin_path", pluginPath);
                errorObject->setProperty("message", createError.isNotEmpty() ? createError : "Could not create master FX instance");
                trackErrors.add(juce::var(errorObject));
                continue;
            }

            AudioEngineTrack::EffectSlot effectSlot;
            effectSlot.name = name.isNotEmpty() ? name : juce::File(pluginPath).getFileNameWithoutExtension();
            effectSlot.pluginPath = pluginPath;
            effectSlot.statePath = statePath;
            effectSlot.parameterSignature = parameterSignature;
            effectSlot.bypassed = bypassed;
            effectSlot.plugin = std::move(instance);
            staging.masterFxChain.push_back(std::move(effectSlot));
        }

        return true;
    }

    bool configureAudioEngineSharedFxBuses(AudioEngineState& staging, const juce::var& busesVar,
                                           juce::Array<juce::var>& trackErrors)
    {
        auto* busArray = busesVar.getArray();
        if (busArray == nullptr || busArray->isEmpty())
            return true;

        staging.sharedFxBuses.reserve(static_cast<size_t>(busArray->size()));
        for (int busIndex = 0; busIndex < busArray->size(); ++busIndex)
        {
            auto* busObject = busArray->getReference(busIndex).getDynamicObject();
            if (busObject == nullptr)
            {
                auto* errorObject = new juce::DynamicObject();
                errorObject->setProperty("bus_index", busIndex);
                errorObject->setProperty("message", "Shared FX bus payload must be an object");
                trackErrors.add(juce::var(errorObject));
                continue;
            }

            AudioEngineSharedFxBus bus;
            bus.id = busObject->getProperty("id").toString().trim();
            bus.name = busObject->hasProperty("name")
                ? busObject->getProperty("name").toString().trim()
                : juce::String();
            bus.pluginPath = normaliseVst3PathForSettings(busObject->getProperty("plugin_path").toString().trim());
            bus.statePath = busObject->getProperty("state_path").toString().trim();
            bus.parameterSignature = parameterPayloadSignature(busObject->getProperty("parameters"));
            bus.bypassed = busObject->hasProperty("bypassed")
                && static_cast<bool>(busObject->getProperty("bypassed"));
            if (busObject->hasProperty("output_targets"))
            {
                if (auto* outputTargetsArray = busObject->getProperty("output_targets").getArray())
                {
                    for (const auto& item : *outputTargetsArray)
                    {
                        const auto target = item.toString().trim();
                        if (target.isNotEmpty())
                            bus.outputTargets.addIfNotAlreadyThere(target);
                    }
                }
            }
            else
            {
                bus.outputTargets.add("master");
            }

            if (bus.id.isEmpty())
                bus.id = juce::Uuid().toString();
            if (bus.name.isEmpty())
                bus.name = "FX Bus " + juce::String(busIndex + 1);

            if (bus.pluginPath.isEmpty())
            {
                auto* errorObject = new juce::DynamicObject();
                errorObject->setProperty("bus_index", busIndex);
                errorObject->setProperty("message", "Missing shared FX plugin path");
                trackErrors.add(juce::var(errorObject));
                continue;
            }

            juce::String createError;
            auto instance = createPreparedGraphPluginInstance(
                bus.pluginPath,
                bus.statePath,
                busObject->getProperty("parameters"),
                createError
            );
            if (instance == nullptr)
            {
                auto* errorObject = new juce::DynamicObject();
                errorObject->setProperty("bus_index", busIndex);
                errorObject->setProperty("plugin_path", bus.pluginPath);
                errorObject->setProperty("message", createError.isNotEmpty() ? createError : "Could not create shared FX instance");
                trackErrors.add(juce::var(errorObject));
                continue;
            }

            bus.plugin = std::move(instance);
            staging.sharedFxBuses.push_back(std::move(bus));
        }

        return true;
    }

    std::vector<AudioEngineTrackNote> parseAudioEngineTrackNotes(const juce::var& notesVar) const
    {
        std::vector<AudioEngineTrackNote> notes;
        if (auto* notesArray = notesVar.getArray())
        {
            notes.reserve(static_cast<size_t>(notesArray->size()));
            for (const auto& noteVar : *notesArray)
            {
                auto* noteObject = noteVar.getDynamicObject();
                if (noteObject == nullptr)
                    continue;

                AudioEngineTrackNote note;
                note.startTick = static_cast<int>(noteObject->hasProperty("start_tick")
                    ? noteObject->getProperty("start_tick")
                    : juce::var(0));
                note.endTick = static_cast<int>(noteObject->hasProperty("end_tick")
                    ? noteObject->getProperty("end_tick")
                    : juce::var(note.startTick + 1));
                note.pitch = clampMidiNote(static_cast<int>(noteObject->hasProperty("pitch")
                    ? noteObject->getProperty("pitch")
                    : juce::var(60)));
                note.velocity = juce::jlimit(1, 127, static_cast<int>(noteObject->hasProperty("velocity")
                    ? noteObject->getProperty("velocity")
                    : juce::var(100)));
                note.channel = clampMidiChannel(static_cast<int>(noteObject->hasProperty("channel")
                    ? noteObject->getProperty("channel")
                    : juce::var(kDefaultMidiChannel)));
                note.endTick = juce::jmax(note.startTick + 1, note.endTick);
                notes.push_back(note);
            }
        }

        std::sort(notes.begin(), notes.end(), [](const AudioEngineTrackNote& a, const AudioEngineTrackNote& b)
        {
            if (a.startTick != b.startTick)
                return a.startTick < b.startTick;
            if (a.endTick != b.endTick)
                return a.endTick < b.endTick;
            if (a.channel != b.channel)
                return a.channel < b.channel;
            return a.pitch < b.pitch;
        });
        return notes;
    }

    std::vector<AudioEngineTrackControllerEvent> parseAudioEngineTrackControllerEvents(const juce::var& controllerEventsVar) const
    {
        std::vector<AudioEngineTrackControllerEvent> events;
        if (auto* eventsArray = controllerEventsVar.getArray())
        {
            events.reserve(static_cast<size_t>(eventsArray->size()));
            for (const auto& eventVar : *eventsArray)
            {
                auto* eventObject = eventVar.getDynamicObject();
                if (eventObject == nullptr)
                    continue;

                AudioEngineTrackControllerEvent event;
                event.tick = static_cast<int>(eventObject->hasProperty("tick")
                    ? eventObject->getProperty("tick")
                    : juce::var(0));
                event.controller = juce::jlimit(0,
                                                127,
                                                static_cast<int>(eventObject->hasProperty("control")
                                                    ? eventObject->getProperty("control")
                                                    : juce::var(0)));
                event.value = juce::jlimit(0,
                                           127,
                                           static_cast<int>(eventObject->hasProperty("value")
                                               ? eventObject->getProperty("value")
                                               : juce::var(0)));
                event.channel = clampMidiChannel(static_cast<int>(eventObject->hasProperty("channel")
                    ? eventObject->getProperty("channel")
                    : juce::var(kDefaultMidiChannel)));
                events.push_back(event);
            }
        }

        std::sort(events.begin(), events.end(), [] (const AudioEngineTrackControllerEvent& lhs, const AudioEngineTrackControllerEvent& rhs)
        {
            if (lhs.tick != rhs.tick)
                return lhs.tick < rhs.tick;
            if (lhs.channel != rhs.channel)
                return lhs.channel < rhs.channel;
            return lhs.controller < rhs.controller;
        });
        return events;
    }

    bool configureAudioEngine(const juce::var& tracksVar,
                              const juce::var& sharedFxBusesVar,
                              float masterVolume,
                              const juce::var& masterFxChainVar,
                              bool masterFxBypassed,
                              double bpm,
                              int ticksPerBeat,
                              bool loopEnabled,
                              int64_t loopStartTick,
                              int64_t loopEndTick,
                              bool metronomeEnabled,
                              bool preserveTransport,
                              juce::Array<juce::var>& trackErrors,
                              juce::String& error,
                              const juce::var& dynamics = {})
    {
        auto* tracksArray = tracksVar.getArray();
        auto nextTiming = PerformanceMap::read(dynamics["timing"]);
        const auto requestedTrackCount = tracksArray != nullptr ? tracksArray->size() : 0;
        if (requestedTrackCount <= 0 && !metronomeEnabled)
        {
            error = "set_audio_engine_state requires track or metronome state";
            return false;
        }

        // Keep the old graph rendering while reading clips, sorting timelines,
        // creating plug-ins and applying state on the control thread. Publication
        // below transfers ownership without resetting unaffected voices.
        const juce::ScopedLock builder(graphBuilderLock);
        AudioEngineState staging;
        staging.tracks.resize(static_cast<size_t>(requestedTrackCount));
        std::vector<bool> reuse(staging.tracks.size());
        const auto shouldPrepare = currentSampleRate > 0.0 && currentBlockSize > 0;
        bool structuralChange = false;
        const auto previousTrackCount = static_cast<int>(audioEngine.tracks.size());
        const auto masterFxChainSignature = graphEffectChainPayloadSignature(masterFxChainVar);
        const bool masterFxChanged = audioEngine.masterFxChainSignature != masterFxChainSignature;
        if (masterFxChanged)
            configureAudioEngineMasterEffectChain(staging, masterFxChainVar, trackErrors);
        configureAudioEngineSharedFxBuses(staging, sharedFxBusesVar, trackErrors);
        structuralChange = masterFxChanged || !staging.sharedFxBuses.empty() || !audioEngine.sharedFxBuses.empty()
            || requestedTrackCount != previousTrackCount;
        if (shouldPrepare && audioEngine.metronomeClickBuffer.getNumSamples() == 0)
        {
            prepareAudioEngineMetronomeBuffer(staging.metronomeClickBuffer, currentSampleRate, false);
            prepareAudioEngineMetronomeBuffer(staging.metronomeAccentBuffer, currentSampleRate, true);
        }

        int loadedCount = 0;
        for (int trackIndex = 0; trackIndex < requestedTrackCount; ++trackIndex)
        {
            auto* trackObject = tracksArray->getReference(trackIndex).getDynamicObject();
            auto& track = staging.tracks[static_cast<size_t>(trackIndex)];
            if (trackObject == nullptr)
            {
                auto* errorObject = new juce::DynamicObject();
                errorObject->setProperty("track_index", trackIndex);
                errorObject->setProperty("message", "Track payload must be an object");
                trackErrors.add(juce::var(errorObject));
                continue;
            }

            const auto trackType = trackObject->hasProperty("track_type")
                ? trackObject->getProperty("track_type").toString().trim().toLowerCase()
                : juce::String("instrument");
            const auto requestedKind = trackType == "audio"
                ? AudioEngineTrackKind::audio
                : AudioEngineTrackKind::instrument;
            const auto pluginPath = normaliseVst3PathForSettings(trackObject->getProperty("plugin_path").toString().trim());
            const auto statePath = trackObject->getProperty("state_path").toString().trim();
            const auto stateMtimeNs = trackObject->hasProperty("state_mtime_ns")
                ? static_cast<int64_t>(static_cast<double>(trackObject->getProperty("state_mtime_ns")))
                : int64_t(0);
            const auto parameterSignature = parameterPayloadSignature(trackObject->getProperty("parameters"));
            const auto fxChainSignature = graphEffectChainPayloadSignature(trackObject->getProperty("fx_chain"));
            const auto name = trackObject->hasProperty("name")
                ? trackObject->getProperty("name").toString().trim()
                : juce::String();
            const auto baseVolume = trackObject->hasProperty("volume")
                ? static_cast<float>(static_cast<double>(trackObject->getProperty("volume")))
                : (trackObject->hasProperty("gain")
                    ? static_cast<float>(static_cast<double>(trackObject->getProperty("gain")))
                    : 1.0f);
            const auto pan = trackObject->hasProperty("pan")
                ? static_cast<float>(static_cast<double>(trackObject->getProperty("pan")))
                : 0.0f;
            const auto outputGainDb = trackObject->hasProperty("output_gain_db")
                ? static_cast<float>(static_cast<double>(trackObject->getProperty("output_gain_db")))
                : 0.0f;
            const auto fxBypassed = trackObject->hasProperty("fx_bypassed")
                && static_cast<bool>(trackObject->getProperty("fx_bypassed"));
            const auto audible = !trackObject->hasProperty("audible")
                || static_cast<bool>(trackObject->getProperty("audible"));
            const auto requestedRoutingTarget = trackObject->hasProperty("routing_target")
                ? trackObject->getProperty("routing_target").toString().trim()
                : juce::String("master");

            auto notes = parseAudioEngineTrackNotes(trackObject->getProperty("notes"));
            auto controllerEvents = parseAudioEngineTrackControllerEvents(trackObject->getProperty("controller_events"));

            std::vector<AudioEngineAudioClip> audioClips;
            if (requestedKind == AudioEngineTrackKind::audio)
            {
                if (auto* clipsArray = trackObject->getProperty("clips").getArray())
                {
                    audioClips.reserve(static_cast<size_t>(clipsArray->size()));
                    for (int clipIndex = 0; clipIndex < clipsArray->size(); ++clipIndex)
                    {
                        auto* clipObject = clipsArray->getReference(clipIndex).getDynamicObject();
                        if (clipObject == nullptr)
                            continue;

                        const auto clipPath = clipObject->getProperty("path").toString().trim();
                        const auto startFrame = clipObject->hasProperty("start_frame")
                            ? static_cast<int64_t>(static_cast<double>(clipObject->getProperty("start_frame")))
                            : int64_t(0);
                        const auto sourceOffsetFrames = clipObject->hasProperty("source_offset_frames")
                            ? static_cast<int64_t>(static_cast<double>(clipObject->getProperty("source_offset_frames")))
                            : int64_t(0);
                        const auto clipFrameLength = clipObject->hasProperty("length_frames")
                            ? static_cast<int64_t>(static_cast<double>(clipObject->getProperty("length_frames")))
                            : int64_t(0);
                        if (clipPath.isEmpty())
                        {
                            auto* errorObject = new juce::DynamicObject();
                            errorObject->setProperty("track_index", trackIndex);
                            errorObject->setProperty("clip_index", clipIndex);
                            errorObject->setProperty("message", "Missing audio clip path");
                            trackErrors.add(juce::var(errorObject));
                            continue;
                        }

                        AudioEngineAudioClip clip;
                        clip.path = clipPath;
                        clip.startFrame = juce::jmax<int64_t>(0, startFrame);
                        clip.sourceOffsetFrames = juce::jmax<int64_t>(0, sourceOffsetFrames);
                        clip.clipFrameLength = juce::jmax<int64_t>(0, clipFrameLength);
                        juce::String clipError;
                        if (!loadAudioEngineClipBuffer(clipPath, clip.audioData, clipError))
                        {
                            auto* errorObject = new juce::DynamicObject();
                            errorObject->setProperty("track_index", trackIndex);
                            errorObject->setProperty("clip_index", clipIndex);
                            errorObject->setProperty("path", clipPath);
                            errorObject->setProperty("message", clipError.isNotEmpty() ? clipError : "Could not load audio clip");
                            trackErrors.add(juce::var(errorObject));
                            continue;
                        }

                        audioClips.push_back(std::move(clip));
                    }
                }

                std::sort(audioClips.begin(), audioClips.end(), [](const AudioEngineAudioClip& a, const AudioEngineAudioClip& b)
                {
                    if (a.startFrame != b.startFrame)
                        return a.startFrame < b.startFrame;
                    return a.path.compareNatural(b.path) < 0;
                });
            }

            if (requestedKind == AudioEngineTrackKind::instrument && pluginPath.isEmpty())
            {
                auto* errorObject = new juce::DynamicObject();
                errorObject->setProperty("track_index", trackIndex);
                errorObject->setProperty("message", "Missing plugin path");
                trackErrors.add(juce::var(errorObject));
                continue;
            }

            bool canReuse = false;
            juce::AudioPluginInstance* instrument = nullptr;
            const auto embeddedHash = trackObject->getProperty("embedded_state").toString().hashCode64();
            {
                const juce::ScopedLock lock(pluginLock);
                if (trackIndex < previousTrackCount)
                {
                    const auto& live = audioEngine.tracks[(size_t) trackIndex];
                    canReuse = live.embeddedHash == embeddedHash && live.kind == requestedKind
                        && live.statePath == statePath
                        && ((preserveTransport && audioEngine.running) || live.stateMtimeNs == stateMtimeNs)
                        && live.parameterSignature == parameterSignature
                        && live.fxChainSignature == fxChainSignature
                        && (
                            (requestedKind == AudioEngineTrackKind::instrument
                                && live.plugin != nullptr
                                && live.pluginPath == pluginPath)
                            || (requestedKind == AudioEngineTrackKind::audio
                                && live.plugin == nullptr)
                        );

                    if (canReuse) instrument = live.plugin.get();
                }
            }
            reuse[(size_t) trackIndex] = canReuse;
            track.embeddedHash = embeddedHash;
            if (!canReuse)
            {
                structuralChange = true;
                track.kind = requestedKind;

                if (requestedKind == AudioEngineTrackKind::instrument)
                {
                    juce::String createError;
                    auto instance = createPreparedGraphPluginInstance(
                        pluginPath,
                        statePath,
                        trackObject->getProperty("parameters"),
                        createError,
                        trackObject->getProperty("embedded_state").toString()
                    );
                    if (instance == nullptr)
                    {
                        auto* errorObject = new juce::DynamicObject();
                        errorObject->setProperty("track_index", trackIndex);
                        errorObject->setProperty("plugin_path", pluginPath);
                        errorObject->setProperty("message", createError.isNotEmpty() ? createError : "Could not create plugin instance");
                        trackErrors.add(juce::var(errorObject));
                        continue;
                    }

                    track.pluginPath = pluginPath;
                    track.statePath = statePath;
                    track.stateMtimeNs = stateMtimeNs;
                    track.parameterSignature = parameterSignature;
                    track.fxChainSignature = fxChainSignature;
                    track.plugin = std::move(instance);
                    track.parameterIndexLookup = buildPluginParameterLookup(*track.plugin);
                }
                else
                {
                    track.pluginPath = {};
                    track.statePath = statePath;
                    track.stateMtimeNs = stateMtimeNs;
                    track.parameterSignature = parameterSignature;
                    track.fxChainSignature = fxChainSignature;
                    track.parameterIndexLookup.clear();
                }

                configureAudioEngineTrackEffectChain(track, trackObject->getProperty("fx_chain"), trackIndex, trackErrors);
            }

            if (!canReuse) instrument = track.plugin.get();
            std::vector<AudioEngineAutomationLane> automationLanes;
            if (auto* automationArray = trackObject->getProperty("automation").getArray())
            {
                automationLanes.reserve(static_cast<size_t>(automationArray->size()));
                for (const auto& laneVar : *automationArray)
                {
                    auto* laneObject = laneVar.getDynamicObject();
                    if (laneObject == nullptr)
                        continue;

                    const auto target = laneObject->getProperty("target").toString().trim();
                    if (target.isEmpty())
                        continue;

                    AudioEngineAutomationLane lane;
                    lane.target = target;
                    if (target.equalsIgnoreCase("volume"))
                    {
                        lane.type = AudioEngineAutomationTargetType::volume;
                        lane.defaultValue = aims::mix::volumeReference(laneObject->hasProperty("mix_reference")
                            ? static_cast<float>(laneObject->getProperty("mix_reference")) : baseVolume);
                    }
                    else if (target.equalsIgnoreCase("pan"))
                    {
                        lane.type = AudioEngineAutomationTargetType::pan;
                        lane.defaultValue = laneObject->hasProperty("mix_reference")
                            ? juce::jlimit(-1.f, 1.f, static_cast<float>(laneObject->getProperty("mix_reference"))) : pan;
                    }
                    else if (target.equalsIgnoreCase("vsti_output_gain_db"))
                    {
                        lane.type = AudioEngineAutomationTargetType::outputGainDb;
                        lane.defaultValue = outputGainDb;
                    }
                    else if (target.startsWithIgnoreCase("vsti_parameter:"))
                    {
                        if (requestedKind != AudioEngineTrackKind::instrument || instrument == nullptr)
                            continue;
                        lane.type = AudioEngineAutomationTargetType::vstParameter;
                        lane.parameterName = target.fromFirstOccurrenceOf(":", false, false).trim();
                        lane.parameterIndex = instrument != nullptr
                            ? resolvePluginParameterIndex(*instrument, lane.parameterName)
                            : -1;
                        lane.parameter = nullptr;
                        if (lane.parameterName.isEmpty() || lane.parameterIndex < 0)
                        {
                            auto* errorObject = new juce::DynamicObject();
                            errorObject->setProperty("track_index", trackIndex);
                            errorObject->setProperty("target", target);
                            errorObject->setProperty("message", "Unknown automation parameter");
                            trackErrors.add(juce::var(errorObject));
                            continue;
                        }
                        const auto& parameters = instrument->getParameters();
                        if (juce::isPositiveAndBelow(lane.parameterIndex, parameters.size())
                            && parameters[lane.parameterIndex] != nullptr)
                        {
                            lane.parameter = parameters[lane.parameterIndex];
                            lane.defaultValue = parameters[lane.parameterIndex]->getValue() * 100.0f;
                        }
                    }
                    else
                    {
                        continue;
                    }

                    std::vector<AudioEngineAutomationPoint> rawPoints;
                    if (auto* pointsArray = laneObject->getProperty("points").getArray())
                    {
                        for (const auto& pointVar : *pointsArray)
                        {
                            auto* pointObject = pointVar.getDynamicObject();
                            if (pointObject == nullptr)
                                continue;

                            AudioEngineAutomationPoint point;
                            point.tick = juce::jmax(0, static_cast<int>(pointObject->hasProperty("tick")
                                ? pointObject->getProperty("tick")
                                : juce::var(0)));
                            point.value = static_cast<float>(static_cast<double>(pointObject->hasProperty("value")
                                ? pointObject->getProperty("value")
                                : juce::var(lane.defaultValue)));
                            rawPoints.push_back(point);
                        }
                    }

                    std::sort(rawPoints.begin(), rawPoints.end(), [](const AudioEngineAutomationPoint& a, const AudioEngineAutomationPoint& b)
                    {
                        return a.tick < b.tick;
                    });
                    for (const auto& point : rawPoints)
                    {
                        if (!lane.points.empty() && lane.points.back().tick == point.tick)
                            lane.points.back().value = point.value;
                        else
                            lane.points.push_back(point);
                    }

                    if (!lane.points.empty())
                        automationLanes.push_back(std::move(lane));
                }
            }

            track.kind = requestedKind;
            track.name = name.isNotEmpty()
                ? name
                : (requestedKind == AudioEngineTrackKind::instrument
                    ? juce::File(pluginPath).getFileNameWithoutExtension()
                    : "Audio Track " + juce::String(trackIndex + 1));
            track.notes = requestedKind == AudioEngineTrackKind::instrument
                ? std::move(notes)
                : std::vector<AudioEngineTrackNote>{};
            track.controllerEvents = requestedKind == AudioEngineTrackKind::instrument
                ? std::move(controllerEvents)
                : std::vector<AudioEngineTrackControllerEvent>{};
            track.audioClips = requestedKind == AudioEngineTrackKind::audio
                ? std::move(audioClips)
                : std::vector<AudioEngineAudioClip>{};
            track.automationLanes = std::move(automationLanes);
            track.automationBypass = nullptr;
            if (instrument != nullptr)
                for (auto* control : instrument->getParameters())
                    if (control && control->getName(64) == "Automation Bypass")
                    {
                        track.automationBypass = control;
                        break;
                    }
            track.previousLeft = track.previousRight = -1.0f;
            track.baseVolume = baseVolume;
            track.basePan = pan;
            track.baseOutputGainDb = outputGainDb;
            track.fxBypassed = fxBypassed;
            track.audible = audible;
            track.audibleGain = audible ? 1.0f : 0.0f;
            if (requestedRoutingTarget.isEmpty() || requestedRoutingTarget.equalsIgnoreCase("none"))
                track.routingTarget = "none";
            else
                track.routingTarget = requestedRoutingTarget;
            track.peakLevel = 0.0f;
            // createPreparedGraphPluginInstance already set rate and block size.
            indexTrackNotes(track);
            track.stereoBuffer.setSize(2, currentBlockSize);
            track.processBuffer.setSize(instrument ? juce::jmax(2, instrument->getTotalNumInputChannels(),
                instrument->getTotalNumOutputChannels()) : 2, currentBlockSize);
            if (requestedKind == AudioEngineTrackKind::instrument)
            {
                if (instrument != nullptr)
                    ++loadedCount;
            }
            else if (!track.audioClips.empty())
            {
                ++loadedCount;
            }
        }

        if (loadedCount <= 0 && !metronomeEnabled)
        {
            error = "Could not configure audio engine";
            return false;
        }

        if (masterFxChanged) closeAudioEngineMasterEffectEditorWindows();
        for (int i = 0; i < previousTrackCount; ++i)
            if (i >= requestedTrackCount || !reuse[(size_t) i])
            {
                closeAudioEngineTrackEditorWindow(i);
                closeAudioEngineTrackEffectEditorWindows(i);
            }

        {
            const juce::ScopedLock lock(pluginLock);
            clearQueuedAudioEngineTrackParameterUpdates();
            const bool keepTransportRunning = preserveTransport && shouldPrepare && audioEngine.running;
            const double preservedTick = audioEngine.frameToTickDouble(audioEngine.positionFrame, juce::jmax(1.0, currentSampleRate));
            const auto previousFrame = audioEngine.positionFrame;
            const bool sameTimebase = audioEngine.bpm == bpm && audioEngine.ticksPerBeat == ticksPerBeat && audioEngine.timing == nextTiming;
            timingMiddle.fetch_and(3, std::memory_order_acq_rel);
            std::swap(audioEngine.timing,nextTiming);
            if (masterFxChanged)
            {
                staging.masterFxChain.swap(audioEngine.masterFxChain);
                audioEngine.masterFxChainSignature = masterFxChainSignature;
            }
            staging.sharedFxBuses.swap(audioEngine.sharedFxBuses);
            if (staging.metronomeClickBuffer.getNumSamples() > 0)
            {
                audioEngine.metronomeClickBuffer = std::move(staging.metronomeClickBuffer);
                audioEngine.metronomeAccentBuffer = std::move(staging.metronomeAccentBuffer);
            }
            audioEngine.masterVolume = juce::jlimit(0.0f, 2.0f, masterVolume);
            if (!keepTransportRunning) lastMaster = audioEngine.masterVolume;
            audioEngine.masterFxBypassed = masterFxBypassed;
            audioEngine.dynamics.configure(dynamics, keepTransportRunning, masterFxBypassed);
            masterSettingsPending.store(false, std::memory_order_release);
            updateAudioEngineEffectBypassStates(audioEngine.masterFxChain, masterFxChainVar);
            mixPending.store(false, std::memory_order_release);
            for (size_t i = 0; i < staging.tracks.size(); ++i)
            {
                auto& next = staging.tracks[i];
                if (reuse[i])
                {
                    auto& old = audioEngine.tracks[i];
                    next.plugin.swap(old.plugin);
                    next.fxChain.swap(old.fxChain);
                    next.parameterIndexLookup.swap(old.parameterIndexLookup);
                    next.parameterSignature.swapWith(old.parameterSignature);
                    next.fxChainSignature.swapWith(old.fxChainSignature);
                    next.pluginPath.swapWith(old.pluginPath);
                    next.statePath.swapWith(old.statePath);
                    next.stateMtimeNs = old.stateMtimeNs;
                    next.livePreviewMessages.swapWith(old.livePreviewMessages);
                    next.livePreviewActiveNotes = old.livePreviewActiveNotes;
                    next.livePreviewTailActive = old.livePreviewTailActive;
                    next.livePreviewTailSilentBlocks = old.livePreviewTailSilentBlocks;
                    next.editorAudition = old.editorAudition;
                    next.previousLeft = old.previousLeft;
                    next.previousRight = old.previousRight;
                    next.previousVolume = old.previousVolume;
                    next.previousPan = old.previousPan;
                    next.audibleGain = old.audibleGain;
                    next.sounding = old.sounding;
                    const bool changed = keepTransportRunning && old.timelineId != next.timelineId;
                    next.transportSeekFlushPending = changed || old.transportSeekFlushPending;
                    next.chasePending = changed || old.chasePending;
                    next.pendingNoteEdit = !changed && old.pendingNoteEdit;
                }
                else
                    next.chasePending = keepTransportRunning;
                if (auto* obj = tracksArray->getReference((int) i).getDynamicObject())
                    updateAudioEngineEffectBypassStates(next.fxChain, obj->getProperty("fx_chain"));
            }
            staging.tracks.swap(audioEngine.tracks);
            prepareEngineScratch();
            audioEngine.bpm = juce::jmax(1.0, bpm);
            audioEngine.ticksPerBeat = juce::jmax(1, ticksPerBeat);
            audioEngine.loopEnabled = loopEnabled;
            audioEngine.loopStartTick = loopStartTick;
            audioEngine.loopEndTick = loopEndTick;
            audioEngine.metronomeEnabled = metronomeEnabled;
            const auto preserveTail = !keepTransportRunning
                && audioEngine.tailStopping
                && !structuralChange;
            if (!preserveTail)
                clearAudioEngineTailState();

            if (keepTransportRunning)
            {
                auto targetFrame = sameTimebase ? previousFrame : audioEngine.tickToFrame(
                    static_cast<int64_t>(std::llround(preservedTick)),
                    juce::jmax(1.0, currentSampleRate));
                const auto loopStartFrame = audioEngine.tickToFrame(audioEngine.loopStartTick, juce::jmax(1.0, currentSampleRate));
                const auto loopEndFrame = audioEngine.tickToFrame(audioEngine.loopEndTick, juce::jmax(1.0, currentSampleRate));
                if (audioEngine.loopEnabled && loopEndFrame > loopStartFrame
                    && (targetFrame < loopStartFrame || targetFrame >= loopEndFrame))
                {
                    targetFrame = loopStartFrame;
                }
                audioEngine.positionFrame = juce::jmax<int64_t>(0, targetFrame);
                audioEngine.running = true;
            }
            else
            {
                audioEngine.running = false;
                audioEngine.bootstrapPending = false;
                if (!preserveTail)
                    audioEngine.positionFrame = 0;
            }

            refreshRealtimeTransportSnapshot();
        }

        // No callback can still reference retired processors or sample memory.
        for (auto& retired : staging.tracks)
            releaseAudioEngineTrack(retired);
        for (auto& retired : staging.masterFxChain)
            releaseAudioEngineEffectSlot(retired);
        for (auto& retired : staging.sharedFxBuses)
            releaseAudioEngineSharedFxBus(retired);
        return true;
    }

    bool updateAudioEngineTrackNotes(int trackIndex,
                                     const juce::var& notesVar,
                                     const juce::var& controllerEventsVar,
                                     juce::String& error,
                                     int& noteCount)
    {
        if (!juce::isPositiveAndBelow(trackIndex, static_cast<int>(audioEngine.tracks.size())))
        {
            error = "Invalid audio engine track index";
            return false;
        }

        auto& track = audioEngine.tracks[static_cast<size_t>(trackIndex)];
        if (track.kind != AudioEngineTrackKind::instrument)
        {
            error = "Audio engine track does not accept MIDI notes";
            return false;
        }

        track.transportSeekFlushPending = track.chasePending = audioEngine.running;
        track.notes = parseAudioEngineTrackNotes(notesVar);
        track.controllerEvents = parseAudioEngineTrackControllerEvents(controllerEventsVar);
        indexTrackNotes(track);
        noteCount = static_cast<int>(track.notes.size());
        return true;
    }

    bool updateAudioEngineTrackMixState(int trackIndex,
                                        float volume,
                                        float outputGainDb,
                                        float pan,
                                        bool audible,
                                        juce::String& error)
    {
        if (!juce::isPositiveAndBelow(trackIndex, static_cast<int>(audioEngine.tracks.size())))
        {
            error = "Invalid audio engine track index";
            return false;
        }

        auto& track = audioEngine.tracks[static_cast<size_t>(trackIndex)];
        track.baseVolume = juce::jmax(0.0f, volume);
        track.baseOutputGainDb = outputGainDb;
        track.basePan = juce::jlimit(-1.0f, 1.0f, pan);
        track.audible = audible;
        return true;
    }

    // Compare notes crossing this block boundary with the sequencer's
    // existing note-ons. Live auditions are tracked independently. A note
    // starting or ending exactly at the boundary is handled by normal scheduling.
    void reconcileHeldNotes(int trackIndex, const AudioEngineTrack& track, juce::MidiBuffer& midi,
                            int64_t frame, double sampleRate) const
    {
        const auto earliest = frame - audioEngine.tickToFrame(track.longestNoteTicks, sampleRate) - 1;
        const auto start = [&](const auto& n) { return audioEngine.tickToFrame(n.startTick, sampleRate); };
        auto first = std::lower_bound(track.notes.begin(), track.notes.end(), earliest,
            [&](const auto& note, int64_t t) { return start(note) < t; });
        auto release = track.sounding;
        auto end = first;
        for (; end != track.notes.end() && start(*end) < frame; ++end)
            if (audioEngine.tickToFrame(end->endTick, sampleRate) >= frame)
                release[(size_t) end->channel - 1].reset((size_t) end->pitch);
        for (int i = 0; i < 16; ++i)
            if (release[(size_t)i].any())
                for (int pitch = 0; pitch < 128; ++pitch)
                    if (release[(size_t)i][(size_t)pitch])
                        midi.addEvent(juce::MidiMessage::noteOff(i + 1, pitch), 0);
        auto held = track.sounding;
        for (; first != end; ++first)
        {
            auto& keys = held[(size_t)first->channel - 1];
            if (!keys[(size_t)first->pitch] && audioEngine.tickToFrame(first->endTick, sampleRate) > frame)
            {
                const int velocity = velocityPreview.velocity(trackIndex, first->startTick, first->endTick,
                                                               first->pitch, first->velocity);
                midi.addEvent(juce::MidiMessage::noteOn(first->channel, first->pitch, velocity / 127.0f), 0);
                keys.set((size_t)first->pitch);
            }
        }
    }

    void appendAudioEngineNoteEvents(int trackIndex, AudioEngineTrack& track,
                                     juce::MidiBuffer& midi,
                                     int64_t chunkStartFrame,
                                     int chunkSamples,
                                     double sampleRate,
                                     bool bootstrapActive,
                                     bool wrapAfterChunk,
                                     int64_t loopEndFrame,
                                     int64_t firstTick,
                                     int zeroSampleEventOffset = 0)
    {
        if (track.notes.empty())
            return;

        const auto chunkEndFrame = chunkStartFrame + chunkSamples;
        // Both lists are tick-sorted off the audio thread. Schedule exact
        // ends before simultaneous retriggers, even for single-tick notes.
        const auto startFrame = [&](const auto& note) { return audioEngine.tickToFrame(note.startTick, sampleRate); };
        const auto endFrame = [&](const auto& note) { return juce::jmax(startFrame(note) + 1, audioEngine.tickToFrame(note.endTick, sampleRate)); };
        // Search in integer musical time. Only convert events in this buffer,
        // avoiding repeated tempo integrals in both binary searches.
        const auto off = std::lower_bound(track.noteOffs.begin(), track.noteOffs.end(), firstTick,
            [](const auto& note, int64_t tick) { return note.endTick < tick; });
        for (auto it = off; it != track.noteOffs.end() && endFrame(*it) < chunkEndFrame; ++it)
            midi.addEvent(juce::MidiMessage::noteOff(it->channel, it->pitch), static_cast<int>(endFrame(*it) - chunkStartFrame));

        const auto chaseFrom = bootstrapActive ? firstTick - track.longestNoteTicks : firstTick;
        auto on = std::lower_bound(track.notes.begin(), track.notes.end(), chaseFrom,
            [](const auto& note, int64_t tick) { return note.startTick < tick; });
        for (; on != track.notes.end() && startFrame(*on) < chunkEndFrame; ++on)
        {
            if (endFrame(*on) <= chunkStartFrame)
                continue;
            const int offset = juce::jmax(zeroSampleEventOffset, static_cast<int>(juce::jmax<int64_t>(0, startFrame(*on) - chunkStartFrame)));
            const int velocity = velocityPreview.velocity(trackIndex, on->startTick, on->endTick, on->pitch, on->velocity);
            midi.addEvent(juce::MidiMessage::noteOn(on->channel, on->pitch, velocity / 127.0f), offset);
        }
        if (wrapAfterChunk)
        {
            const auto earliest = audioEngine.chaseWindow(loopEndFrame,track.longestNoteTicks,sampleRate);
            auto candidate = std::lower_bound(track.notes.begin(), track.notes.end(), earliest,
                [&](const auto& note, int64_t frame) { return startFrame(note) < frame; });
            for (; candidate != track.notes.end() && startFrame(*candidate) < loopEndFrame; ++candidate)
                if (endFrame(*candidate) >= loopEndFrame)
                    midi.addEvent(juce::MidiMessage::noteOff(candidate->channel, candidate->pitch), chunkSamples - 1);
        }
    }

    void appendAudioEngineTailReleaseEvents(AudioEngineTrack& track, juce::MidiBuffer& midi) const
    {
        for (int channel = 1; channel <= 16; ++channel)
        {
            auto& active = track.sounding[(size_t) channel - 1];
            if (!track.usedChannels[static_cast<size_t>(channel - 1)] && active.none())
                continue;
            midi.addEvent(juce::MidiMessage::controllerEvent(channel, 64, 0), 0);
            midi.addEvent(juce::MidiMessage::allNotesOff(channel), 0);
            // VST3 instruments may ignore CC123. Explicitly release only
            // pitches this sequencer started, without a 128-event burst.
            if (active.any())
                for (int note = 0; note < 128; ++note)
                    if (active[(size_t) note])
                        midi.addEvent(juce::MidiMessage::noteOff(channel, note, 0.0f), 0);
            active.reset();
        }
    }

    int appendAudioEngineTransportSeekFlushEvents(AudioEngineTrack& track,
                                                  juce::MidiBuffer& midi,
                                                  int chunkSamples) const
    {
        if (!track.transportSeekFlushPending)
            return 0;

        appendAudioEngineTailReleaseEvents(track, midi);
        track.transportSeekFlushPending = false;
        juce::ignoreUnused(chunkSamples);
        return 0; // MIDI buffer inserts at the end of an equal-time group.
    }

    void appendAudioEngineControllerEvents(const AudioEngineTrack& track,
                                           juce::MidiBuffer& midi,
                                           int64_t chunkStartFrame,
                                           int chunkSamples,
                                           double sampleRate,
                                           bool bootstrapActive,
                                           int zeroSampleEventOffset = 0)
    {
        if (track.controllerEvents.empty())
            return;

        const auto chunkEndFrame = chunkStartFrame + chunkSamples;
        const auto& events = track.controllerEvents;
        const auto first = std::lower_bound(events.begin(), events.end(), chunkStartFrame, [&](const auto& event, int64_t frame)
        {
            return audioEngine.tickToFrame(event.tick, sampleRate) < frame;
        });
        if (bootstrapActive)
        {
            for (const auto& history : track.controllerHistory)
            {
                const auto next = std::lower_bound(history.begin(), history.end(), chunkStartFrame,
                    [&](const auto& e, int64_t frame) { return audioEngine.tickToFrame(e.tick, sampleRate) < frame; });
                if (next == history.begin()) continue;
                const auto& value = *std::prev(next);
                midi.addEvent(juce::MidiMessage::controllerEvent(value.channel, value.controller, value.value), zeroSampleEventOffset);
            }
        }
        for (auto it = first; it != events.end(); ++it)
        {
            const auto frame = audioEngine.tickToFrame(it->tick, sampleRate);
            if (frame >= chunkEndFrame)
                break;
            midi.addEvent(juce::MidiMessage::controllerEvent(it->channel, it->controller, it->value),
                          juce::jmax(zeroSampleEventOffset, static_cast<int>(frame - chunkStartFrame)));
        }
    }

    static bool audioEngineTrackHasLivePreviewActivity(const AudioEngineTrack& track)
    {
        return track.editorAudition || track.livePreviewActiveNotes > 0
            || track.livePreviewTailActive
            || !track.livePreviewMessages.isEmpty();
    }

    bool audioEngineHasLivePreviewActivity() const
    {
        for (const auto& track : audioEngine.tracks)
        {
            if (audioEngineTrackHasLivePreviewActivity(track))
                return true;
        }

        return false;
    }

    void appendAudioEngineLivePreviewMessages(AudioEngineTrack& track, juce::MidiBuffer& midi)
    {
        if (track.livePreviewMessages.isEmpty())
            return;

        for (const auto metadata : track.livePreviewMessages)
            midi.addEvent(metadata.getMessage(), metadata.samplePosition);
        track.livePreviewMessages.clear();
    }

    juce::Result noteOnAudioEngineTrack(int trackIndex, int note, int channel, float velocity)
    {
        juce::ScopedLock lock(pluginLock);
        if (!juce::isPositiveAndBelow(trackIndex, static_cast<int>(audioEngine.tracks.size())))
            return juce::Result::fail("Invalid audio engine track index");

        auto& track = audioEngine.tracks[static_cast<size_t>(trackIndex)];
        if (track.kind != AudioEngineTrackKind::instrument || track.plugin == nullptr)
            return juce::Result::fail("Audio engine track has no live instrument plugin");

        track.livePreviewMessages.addEvent(juce::MidiMessage::noteOn(clampMidiChannel(channel),
                                                                     clampMidiNote(note),
                                                                     clampMidiVelocity(velocity)),
                                           0);
        track.livePreviewActiveNotes = juce::jmax(0, track.livePreviewActiveNotes) + 1;
        track.livePreviewTailActive = true;
        track.livePreviewTailSilentBlocks = 0;
        return juce::Result::ok();
    }

    juce::Result noteOffAudioEngineTrack(int trackIndex, int note, int channel, float velocity)
    {
        juce::ScopedLock lock(pluginLock);
        if (!juce::isPositiveAndBelow(trackIndex, static_cast<int>(audioEngine.tracks.size())))
            return juce::Result::fail("Invalid audio engine track index");

        auto& track = audioEngine.tracks[static_cast<size_t>(trackIndex)];
        if (track.kind != AudioEngineTrackKind::instrument || track.plugin == nullptr)
            return juce::Result::fail("Audio engine track has no live instrument plugin");

        track.livePreviewMessages.addEvent(juce::MidiMessage::noteOff(clampMidiChannel(channel),
                                                                      clampMidiNote(note),
                                                                      clampMidiVelocity(velocity)),
                                           0);
        track.livePreviewActiveNotes = juce::jmax(0, track.livePreviewActiveNotes - 1);
        track.livePreviewTailActive = true;
        track.livePreviewTailSilentBlocks = 0;
        return juce::Result::ok();
    }

    juce::Result allNotesOffAudioEngineTrack(int trackIndex, int channel)
    {
        juce::ScopedLock lock(pluginLock);
        if (!juce::isPositiveAndBelow(trackIndex, static_cast<int>(audioEngine.tracks.size())))
            return juce::Result::fail("Invalid audio engine track index");

        auto& track = audioEngine.tracks[static_cast<size_t>(trackIndex)];
        if (track.kind != AudioEngineTrackKind::instrument || track.plugin == nullptr)
            return juce::Result::fail("Audio engine track has no live instrument plugin");

        const auto clampedChannel = channel > 0 ? clampMidiChannel(channel) : 0;
        for (int currentChannel = 1; currentChannel <= 16; ++currentChannel)
        {
            if (clampedChannel > 0 && currentChannel != clampedChannel)
                continue;

            track.livePreviewMessages.addEvent(juce::MidiMessage::allNotesOff(currentChannel), 0);
            track.livePreviewMessages.addEvent(juce::MidiMessage::allSoundOff(currentChannel), 0);
        }

        track.livePreviewActiveNotes = 0;
        track.livePreviewTailActive = true;
        track.livePreviewTailSilentBlocks = 0;
        return juce::Result::ok();
    }

    void processAudioEngine(juce::AudioBuffer<float>& buffer, int numSamples)
    {
        const ScopedProfileSample profileSample(HostProfileSection::processAudioEngine);
        applyPendingAudioEngineTransportMutationsLocked();
        const bool transportRunning = audioEngine.running;
        const bool tailStopping = audioEngine.tailStopping;
        const bool livePreviewActive = audioEngineHasLivePreviewActivity();
        if ((!transportRunning && !tailStopping && !livePreviewActive) || numSamples <= 0)
            return;

        applyQueuedAudioEngineTrackParameterUpdates();

        const auto sampleRate = juce::jmax(1.0, currentSampleRate);
        const auto loopStartFrame = audioEngine.tickToFrame(audioEngine.loopStartTick, sampleRate);
        const auto loopEndFrame = audioEngine.tickToFrame(audioEngine.loopEndTick, sampleRate);
        const auto looping = transportRunning && audioEngine.loopEnabled && loopEndFrame > loopStartFrame;
        float tailPeakLevel = 0.0f;

        int samplesRemaining = numSamples;
        int sampleOffset = 0;

        while (samplesRemaining > 0)
        {
            int chunkSamples = samplesRemaining;
            if (looping)
            {
                const auto framesUntilLoopEnd = loopEndFrame - audioEngine.positionFrame;
                if (framesUntilLoopEnd > 0 && framesUntilLoopEnd < chunkSamples)
                    chunkSamples = static_cast<int>(framesUntilLoopEnd);
            }

            const auto chunkStartFrame = audioEngine.positionFrame;
            // Insert timing uses the same prepared map as MIDI. Continue the
            // musical clock during the tail without advancing the UI cursor.
            if (transportRunning || !tailStopping)
                effectTailFrame = static_cast<double>(chunkStartFrame);
            effectClock.start(audioEngine.timing,effectTailFrame,sampleRate,audioEngine.bpm,
                              audioEngine.ticksPerBeat,transportRunning || tailStopping,
                              static_cast<double>(audioEngine.loopStartTick)/audioEngine.ticksPerBeat,
                              static_cast<double>(audioEngine.loopEndTick)/audioEngine.ticksPerBeat,
                              looping ? static_cast<double>(loopEndFrame-loopStartFrame) : 0.);
            effectTailFrame += chunkSamples;
            auto& clock = enginePlayHead.current;
            clock.setTimeInSamples(chunkStartFrame);
            clock.setTimeInSeconds((double) chunkStartFrame / sampleRate);
            const auto musicalTick = audioEngine.frameToTickDouble(chunkStartFrame, sampleRate);
            auto firstTick = static_cast<int64_t>(musicalTick);
            // Resolve floating point and half-sample rounding exactly once.
            while (firstTick > 0 && audioEngine.tickToFrame(firstTick-1, sampleRate) >= chunkStartFrame) --firstTick;
            while (audioEngine.tickToFrame(firstTick, sampleRate) < chunkStartFrame) ++firstTick;
            audioEngine.cachedTicks = 0;
            clock.setBpm(PerformanceMap::at(audioEngine.timing.tempo,audioEngine.timing.warp(musicalTick),audioEngine.bpm));
            clock.setPpqPosition(musicalTick / audioEngine.ticksPerBeat);
            clock.setIsPlaying(transportRunning);
            clock.setIsLooping(looping);
            clock.setLoopPoints(juce::AudioPlayHead::LoopPoints {
                (double) audioEngine.loopStartTick / audioEngine.ticksPerBeat,
                (double) audioEngine.loopEndTick / audioEngine.ticksPerBeat });
            const auto wrapAfterChunk = looping && (chunkStartFrame + chunkSamples) >= loopEndFrame;
            const auto bootstrapActive = transportRunning && audioEngine.bootstrapPending;
            auto& sharedFxBusBuffers = audioEngine.busInputs;
            for (auto& busBuffer : sharedFxBusBuffers)
            {
                busBuffer.setSize(2, chunkSamples, false, false, true);
                busBuffer.clear();
            }
            const auto& sharedFxBusProcessOrder = audioEngine.busOrder;
            auto& dynamics = audioEngine.dynamics;
            dynamics.prepare(sampleRate);
            if (bootstrapActive && !looping) dynamics.reset(audioEngine.masterFxBypassed);
            else if (audioEngine.masterFxBypassed) dynamics.resetGain();
            const auto* key = !audioEngine.masterFxBypassed && dynamics.depth > 0
                    && juce::isPositiveAndBelow(dynamics.key, (int)audioEngine.tracks.size())
                    && audioEngine.tracks[(size_t)dynamics.key].busIndex == -1
                ? &audioEngine.tracks[(size_t)dynamics.key] : nullptr;

            velocityPreview.beginBlock();
            const bool analysing = analyser.begin(chunkSamples,juce::roundToInt(sampleRate));
            const auto processStrip = [this](int index)
            {
                auto& track = audioEngine.tracks[static_cast<size_t>(index)];
                if (track.kind == AudioEngineTrackKind::instrument)
                {
                    auto* plugin = track.plugin.get();
                    const auto pluginProcessStartMicros = runtimeProfiler().isEnabled() ? profileNowMicroseconds() : 0;
                    plugin->processBlock(track.processBuffer, track.blockMidi);
                    if (pluginProcessStartMicros > 0)
                        runtimeProfiler().addSample(HostProfileSection::processAudioEnginePluginBlock,
                                                    profileNowMicroseconds() - pluginProcessStartMicros);
                    extractPluginOutputToStereo(*plugin, track.processBuffer, track.stereoBuffer);
                }
                const auto fxStartMicros = runtimeProfiler().isEnabled() ? profileNowMicroseconds() : 0;
                // The instrument output has been copied to stereoBuffer.
                // Reuse its private scratch for inserts, never a shared bus.
                processAudioEngineEffectChain(track.fxChain, track.fxBypassed, track.stereoBuffer,
                    offlineWorkers ? track.blockMidi : audioEngine.effectMidi,
                    offlineWorkers ? track.processBuffer : audioEngine.effectScratch);
                if (fxStartMicros > 0)
                    runtimeProfiler().addSample(HostProfileSection::processAudioEngineFxChain,
                                                profileNowMicroseconds() - fxStartMicros);
            };

            // Fader automation uses a shared tick cache. Sum into buses and
            // the master in project order to retain the exact floating-point mix.
            const auto mixStrip = [&](int monitorIndex)
            {
                auto& track = audioEngine.tracks[static_cast<size_t>(monitorIndex)];
                const auto mixStartMicros = runtimeProfiler().isEnabled() ? profileNowMicroseconds() : 0;
                applyAudioEngineTrackMixAutomation(audioEngine, track, track.stereoBuffer, chunkStartFrame, sampleRate);
                if (mixStartMicros > 0)
                    runtimeProfiler().addSample(HostProfileSection::processAudioEngineMixAutomation,
                                                profileNowMicroseconds() - mixStartMicros);
                const float target = track.audible ? 1.0f : 0.0f;
                if (track.audibleGain != target)
                {
                    const int ramp = juce::jmin(32, chunkSamples);
                    track.stereoBuffer.applyGainRamp(0, ramp, track.audibleGain, target);
                    if (!track.audible && chunkSamples > ramp)
                        track.stereoBuffer.clear(ramp, chunkSamples - ramp);
                    track.audibleGain = target;
                }
                track.peakLevel = peakLevelForBuffer(track.stereoBuffer);
                if (analysing) analyser.addTrack(monitorIndex,track.stereoBuffer);
                if (track.kind == AudioEngineTrackKind::instrument && track.livePreviewTailActive)
                {
                    if (track.livePreviewActiveNotes <= 0)
                    {
                        if (track.peakLevel <= 1.0e-4f)
                            ++track.livePreviewTailSilentBlocks;
                        else
                            track.livePreviewTailSilentBlocks = 0;

                        if (track.livePreviewTailSilentBlocks >= 6 && track.livePreviewMessages.isEmpty())
                        {
                            track.livePreviewTailActive = false;
                            track.livePreviewTailSilentBlocks = 0;
                        }
                    }
                    else
                    {
                        track.livePreviewTailSilentBlocks = 0;
                    }
                }
                tailPeakLevel = juce::jmax(tailPeakLevel, track.peakLevel);
                const auto sharedFxBusIndex = track.busIndex;
                if (juce::isPositiveAndBelow(sharedFxBusIndex, static_cast<int>(sharedFxBusBuffers.size())))
                {
                    sharedFxBusBuffers[static_cast<size_t>(sharedFxBusIndex)].addFrom(0, 0, track.stereoBuffer, 0, 0, chunkSamples);
                    sharedFxBusBuffers[static_cast<size_t>(sharedFxBusIndex)].addFrom(1, 0, track.stereoBuffer, 1, 0, chunkSamples);
                }
                else if (track.busIndex != -2 && &track != key)
                {
                    buffer.addFrom(0, sampleOffset, track.stereoBuffer, 0, 0, chunkSamples);
                    buffer.addFrom(1, sampleOffset, track.stereoBuffer, 1, 0, chunkSamples);
                }
            };

            // The calling thread owns MIDI chase, parameter changes and
            // the transport. Only independent DSP within this block can run
            // together. Finish every track before advancing the clock.
            if (offlineWorkers) offlineTracks.clear();
            int monitorIndex = -1;
            for (auto& track : audioEngine.tracks)
            {
                ++monitorIndex;
                track.stereoBuffer.setSize(2, chunkSamples, false, false, true);
                track.stereoBuffer.clear();
                if (track.kind == AudioEngineTrackKind::instrument)
                {
                    auto* plugin = track.plugin.get();
                    if (plugin == nullptr)
                        continue;

                    const bool hasMidiOrControllerContent = !track.notes.empty() || !track.controllerEvents.empty();
                    const bool hasParameterAutomation = audioEngineTrackHasParameterAutomation(track);
                    const bool hasLivePreview = audioEngineTrackHasLivePreviewActivity(track);
                    if (!transportRunning && !tailStopping && !hasLivePreview)
                    {
                        track.peakLevel = 0.0f;
                        continue;
                    }

                    if (transportRunning && !hasMidiOrControllerContent && !hasParameterAutomation && !hasLivePreview && !track.transportSeekFlushPending)
                    {
                        track.peakLevel = 0.0f;
                        continue;
                    }

                    const auto trackChannelCount = juce::jmax(
                        2,
                        juce::jmax(plugin->getTotalNumInputChannels(), plugin->getTotalNumOutputChannels())
                    );
                    track.processBuffer.setSize(trackChannelCount, chunkSamples, false, false, true);
                    track.processBuffer.clear();

                    auto& midi = track.blockMidi;
                    midi.clear();
                    const auto zeroSampleEventOffset = transportRunning
                        ? appendAudioEngineTransportSeekFlushEvents(track, midi, chunkSamples)
                        : 0;
                    if (transportRunning)
                    {
                        if (track.pendingNoteEdit && !bootstrapActive && !track.chasePending)
                            reconcileHeldNotes(monitorIndex, track, midi, chunkStartFrame, sampleRate);
                        track.pendingNoteEdit = false;
                        appendAudioEngineNoteEvents(
                            monitorIndex,
                            track,
                            midi,
                            chunkStartFrame,
                            chunkSamples,
                            sampleRate,
                            bootstrapActive || track.chasePending,
                            wrapAfterChunk,
                            loopEndFrame,
                            firstTick,
                            zeroSampleEventOffset
                        );
                        appendAudioEngineControllerEvents(
                            track,
                            midi,
                            chunkStartFrame,
                            chunkSamples,
                            sampleRate,
                            bootstrapActive || track.chasePending,
                            zeroSampleEventOffset
                        );
                    }
                    else if (audioEngine.tailReleasePending)
                    {
                        appendAudioEngineTailReleaseEvents(track, midi);
                    }

                    if (transportRunning)
                    {
                        track.chasePending = false;
                        for (const auto metadata : midi)
                        {
                            const auto message = metadata.getMessage();
                            if (message.isNoteOnOrOff())
                                track.sounding[(size_t) message.getChannel()-1].set((size_t) message.getNoteNumber(), message.isNoteOn());
                        }
                    }
                    appendAudioEngineLivePreviewMessages(track, midi);

                    if (transportRunning)
                        applyAudioEngineTrackParameterAutomation(track, musicalTick);
                }
                else if (transportRunning)
                    renderAudioEngineTrackClips(track, chunkStartFrame, chunkSamples);

                if (offlineWorkers)
                    offlineTracks.push_back(monitorIndex);
                else
                {
                    processStrip(monitorIndex);
                    mixStrip(monitorIndex);
                }
            }
            if (offlineWorkers)
            {
                offlineWorkers->each(static_cast<int>(offlineTracks.size()), [&](int task)
                {
                    const juce::ScopedNoDenormals noDenormals;
                    processStrip(offlineTracks[static_cast<size_t>(task)]);
                });
                for (const int index : offlineTracks) mixStrip(index);
            }

            for (const auto busIndex : sharedFxBusProcessOrder)
            {
                if (!juce::isPositiveAndBelow(busIndex, static_cast<int>(audioEngine.sharedFxBuses.size())))
                    continue;

                auto& bus = audioEngine.sharedFxBuses[static_cast<size_t>(busIndex)];
                auto& busBuffer = sharedFxBusBuffers[static_cast<size_t>(busIndex)];
                processAudioEngineSharedFxBus(bus, busBuffer);
                tailPeakLevel = juce::jmax(tailPeakLevel, bus.peakLevel);

                bool routedToAnything = false;
                for (const int downstreamBusIndex : bus.outputIndices)
                {
                    if (downstreamBusIndex == -2)
                    {
                        buffer.addFrom(0, sampleOffset, busBuffer, 0, 0, chunkSamples);
                        buffer.addFrom(1, sampleOffset, busBuffer, 1, 0, chunkSamples);
                        routedToAnything = true;
                        continue;
                    }

                    if (!juce::isPositiveAndBelow(downstreamBusIndex, static_cast<int>(sharedFxBusBuffers.size()))
                        || downstreamBusIndex == busIndex)
                    {
                        continue;
                    }

                    sharedFxBusBuffers[static_cast<size_t>(downstreamBusIndex)].addFrom(0, 0, busBuffer, 0, 0, chunkSamples);
                    sharedFxBusBuffers[static_cast<size_t>(downstreamBusIndex)].addFrom(1, 0, busBuffer, 1, 0, chunkSamples);
                    routedToAnything = true;
                }

                if (!routedToAnything && !bus.outputTargets.isEmpty())
                {
                    buffer.addFrom(0, sampleOffset, busBuffer, 0, 0, chunkSamples);
                    buffer.addFrom(1, sampleOffset, busBuffer, 1, 0, chunkSamples);
                }
            }

            if (key != nullptr)
                dynamics.blend(buffer, sampleOffset, chunkSamples, key->stereoBuffer);

            if (transportRunning && audioEngine.metronomeEnabled)
                mixAudioEngineMetronomeChunk(buffer, sampleOffset, chunkStartFrame, chunkSamples, sampleRate);

            if (buffer.getNumChannels() >= 2)
            {
                float* channelPointers[] {
                    buffer.getWritePointer(0, sampleOffset),
                    buffer.getWritePointer(1, sampleOffset)
                };
                juce::AudioBuffer<float> masterSlice(channelPointers, 2, chunkSamples);
                processAudioEngineMasterEffectChain(masterSlice);
                if (!audioEngine.masterFxBypassed && dynamics.threshold > 0)
                    dynamics.compress(masterSlice);
                const float master = juce::jmax(0.0f, audioEngine.masterVolume);
                masterSlice.applyGainRamp(0, chunkSamples, lastMaster, master);
                lastMaster = master;
                dynamics.output.process(masterSlice, audioEngine.masterFxBypassed);
                if (!audioEngine.masterFxBypassed)
                    dynamics.limitOutput(masterSlice);
            }
            if (analysing) analyser.end(buffer,sampleOffset);

            if (transportRunning)
            {
                audioEngine.positionFrame += chunkSamples;
                audioEngine.bootstrapPending = false;
            }
            sampleOffset += chunkSamples;
            samplesRemaining -= chunkSamples;

            if (transportRunning && wrapAfterChunk)
            {
                audioEngine.positionFrame = loopStartFrame;
                audioEngine.bootstrapPending = true;
            }
        }

        if (tailStopping)
        {
            audioEngine.tailReleasePending = false;
            audioEngine.tailFramesProcessed += numSamples;
            if (tailPeakLevel <= 1.0e-4f)
                ++audioEngine.tailSilentBlocks;
            else
                audioEngine.tailSilentBlocks = 0;

            // Allow a delayed repeat to cross a short silence. Never deactivate
            // an editor or reset the graph from the real-time callback.
            if ((audioEngine.tailSilentBlocks >= 6 && audioEngine.tailFramesProcessed >= sampleRate * 1.25)
                || (audioEngine.tailMaxFrames > 0 && audioEngine.tailFramesProcessed >= audioEngine.tailMaxFrames))
            {
                clearAudioEngineTailState();
            }
        }
    }

    void openEditorWindow()
    {
        if (pluginInstance == nullptr)
            return;

        if (editorWindow != nullptr)
        {
            editorWindow->forceTopmostFront();
            notifyEditorStateChanged(editorWindow->isVisible());
            updateButtons();
            return;
        }

        auto key = pluginDescription.fileOrIdentifier;
        if (key.isEmpty())
            key = loadedPluginPath.trim();

        key = normaliseVst3PathForSettings(key);

        {
            // Serialize editor lifetime against processBlock. Repeated editor
            // open/close cycles on some plugins are not safe if UI creation or
            // destruction races the realtime processor instance.
            const juce::ScopedLock lock(pluginLock);
            editorWindow = std::make_unique<PluginEditorWindow>(
                *pluginInstance,
                "editor_" + key,
                appSettings,
                [this](const juce::String& command)
                {
                    dispatchShortcutCallback(command);
                });
        }
        editorWindow->onWindowClosed = [safeThis = juce::Component::SafePointer<HostComponent>(this)]
        {
            if (safeThis == nullptr)
                return;

            safeThis->notifyEditorStateChanged(false);
            safeThis->updateButtons();

            juce::MessageManager::callAsync([safeThis]
            {
                if (safeThis == nullptr)
                    return;

                if (safeThis->editorWindow != nullptr && !safeThis->editorWindow->isVisible())
                {
                    const juce::ScopedLock lock(safeThis->pluginLock);
                    safeThis->editorWindow.reset();
                }
            });
        };
        if (bridgeMode)
        {
            editorWindow->showBridgeEditorWindow();
        }
        else
        {
            editorWindow->forceTopmostFront();
            editorWindow->beginTopmostWarmup();
        }

        notifyEditorStateChanged(true);
        refreshRealtimeTransportSnapshot();
    }

    void openGraphEditorWindow(int slotIndex)
    {
        if (!juce::isPositiveAndBelow(slotIndex, static_cast<int>(persistentGraphSlots.size())))
            return;

        auto& slot = persistentGraphSlots[static_cast<size_t>(slotIndex)];
        if (slot.plugin == nullptr)
            return;

        if (graphEditorWindow != nullptr && graphEditorSlotIndex == slotIndex)
        {
            graphEditorWindow->forceTopmostFront();
            return;
        }

        closeGraphEditorWindow();

        auto key = normaliseVst3PathForSettings(slot.pluginPath);
        if (key.isEmpty())
            key = "graph_slot_" + juce::String(slotIndex + 1);

        {
            const juce::ScopedLock lock(pluginLock);
            graphEditorWindow = std::make_unique<PluginEditorWindow>(
                *slot.plugin,
                "graph_editor_" + key + "_" + juce::String(slotIndex + 1),
                appSettings,
                [this](const juce::String& command)
                {
                    dispatchShortcutCallback(command);
                });
        }
        graphEditorSlotIndex = slotIndex;
        graphEditorWindow->onWindowClosed = [safeThis = juce::Component::SafePointer<HostComponent>(this)]
        {
            if (safeThis == nullptr)
                return;

            safeThis->updateButtons();

            juce::MessageManager::callAsync([safeThis]
            {
                if (safeThis == nullptr)
                    return;

                if (safeThis->graphEditorWindow != nullptr && !safeThis->graphEditorWindow->isVisible())
                {
                    const juce::ScopedLock lock(safeThis->pluginLock);
                    safeThis->graphEditorWindow.reset();
                    safeThis->graphEditorSlotIndex = -1;
                }
            });
        };
        if (bridgeMode)
        {
            graphEditorWindow->showBridgeEditorWindow();
        }
        else
        {
            graphEditorWindow->forceTopmostFront();
            graphEditorWindow->beginTopmostWarmup();
        }
    }

    PluginEditorWindow* findAudioEngineTrackEditorWindow(int trackIndex)
    {
        for (auto& entry : audioEngineTrackEditorWindows)
        {
            if (entry.trackIndex == trackIndex)
                return entry.window.get();
        }

        return nullptr;
    }

    const PluginEditorWindow* findAudioEngineTrackEditorWindow(int trackIndex) const
    {
        for (const auto& entry : audioEngineTrackEditorWindows)
        {
            if (entry.trackIndex == trackIndex)
                return entry.window.get();
        }

        return nullptr;
    }

    bool anyEditorWindowVisible() const
    {
        if (editorWindow != nullptr && editorWindow->isVisible())
            return true;

        if (graphEditorWindow != nullptr && graphEditorWindow->isVisible())
            return true;

        for (const auto& entry : audioEngineTrackEditorWindows)
        {
            if (entry.window != nullptr && entry.window->isVisible())
                return true;
        }

        for (const auto& entry : audioEngineEffectEditorWindows)
        {
            if (entry.window != nullptr && entry.window->isVisible())
                return true;
        }

        return false;
    }

    // Caller holds pluginLock. Let any final one-shot drain before sleeping.
    void endEditorAudition(int index)
    {
        if (!juce::isPositiveAndBelow(index, static_cast<int>(audioEngine.tracks.size()))) return;
        auto& track = audioEngine.tracks[static_cast<size_t>(index)];
        if (!track.editorAudition) return;
        track.editorAudition = false;
        track.livePreviewTailActive = true;
        track.livePreviewTailSilentBlocks = 0;
        if (!audioEngine.running)
            for (int ch = 1; ch <= 16; ++ch)
                track.livePreviewMessages.addEvent(juce::MidiMessage::allNotesOff(ch), 0);
    }

    // The message thread owns the window lists and graph lifetimes. Studio
    // controls communicate through parameters, atomics and a spectrum FIFO.
    // Window creation, font loading and native peer teardown can take far
    // longer than one render period. Keep the compatibility lock for external
    // processors whose editor lifetime may affect processBlock.
    void attachEngineEditor(EngineEditorHandle& entry, juce::AudioPluginInstance& plugin,
                            const juce::String& key)
    {
        entry.serialiseWithRender = plugin.getPluginDescription().manufacturerName != "AI Music Studio";
        std::optional<juce::ScopedLock> guard;
        if (entry.serialiseWithRender) guard.emplace(pluginLock);
        entry.window = std::make_unique<PluginEditorWindow>(
            plugin, key, appSettings,
            [this](const juce::String& command) { dispatchShortcutCallback(command); });
    }

    void detachEngineEditor(EngineEditorHandle& entry)
    {
        std::optional<juce::ScopedLock> guard;
        if (entry.serialiseWithRender) guard.emplace(pluginLock);
        entry.window.reset();
    }

    void removeAudioEngineTrackEditorWindow(int trackIndex)
    {
        auto it = std::find_if(audioEngineTrackEditorWindows.begin(), audioEngineTrackEditorWindows.end(),
                               [trackIndex](const auto& entry) { return entry.trackIndex == trackIndex; });
        if (it == audioEngineTrackEditorWindows.end()) return;
        {
            const juce::ScopedLock lock(pluginLock);
            endEditorAudition(trackIndex);
        }
        detachEngineEditor(*it);
        audioEngineTrackEditorWindows.erase(it);
        notifyEditorStateChanged(anyEditorWindowVisible());
    }

    PluginEditorWindow* findAudioEngineEffectEditorWindow(bool isMaster,
                                                          int trackIndex,
                                                          int effectIndex,
                                                          const juce::String& sharedBusId = {})
    {
        for (auto& entry : audioEngineEffectEditorWindows)
        {
            if (entry.isMaster == isMaster
                && entry.trackIndex == trackIndex
                && entry.effectIndex == effectIndex
                && entry.sharedBusId.equalsIgnoreCase(sharedBusId))
            {
                return entry.window.get();
            }
        }

        return nullptr;
    }

    template<class Predicate>
    void detachEffectEditors(Predicate matches)
    {
        const auto before = audioEngineEffectEditorWindows.size();
        for (auto it = audioEngineEffectEditorWindows.begin(); it != audioEngineEffectEditorWindows.end();)
        {
            if (!matches(*it)) { ++it; continue; }
            detachEngineEditor(*it);
            it = audioEngineEffectEditorWindows.erase(it);
        }
        if (before != audioEngineEffectEditorWindows.size())
            notifyEditorStateChanged(anyEditorWindowVisible());
    }

    void removeAudioEngineEffectEditorWindow(bool isMaster, int trackIndex, int effectIndex,
                                             const juce::String& sharedBusId = {})
    {
        detachEffectEditors([&](const auto& entry)
        {
            return entry.isMaster == isMaster && entry.trackIndex == trackIndex
                && entry.effectIndex == effectIndex && entry.sharedBusId.equalsIgnoreCase(sharedBusId);
        });
    }

    juce::Result openAudioEngineTrackEditorWindow(int trackIndex)
    {
        if (!juce::isPositiveAndBelow(trackIndex, static_cast<int>(audioEngine.tracks.size())))
            return juce::Result::fail("Invalid audio engine track index");

        auto& track = audioEngine.tracks[static_cast<size_t>(trackIndex)];
        if (track.plugin == nullptr)
            return juce::Result::fail("Audio engine track has no live plugin instance");

        if (auto* existingWindow = findAudioEngineTrackEditorWindow(trackIndex))
        {
            existingWindow->forceTopmostFront();
            notifyEditorStateChanged(anyEditorWindowVisible());
            return juce::Result::ok();
        }

        auto key = normaliseVst3PathForSettings(track.pluginPath);
        if (key.isEmpty())
            key = "audio_engine_track_" + juce::String(trackIndex + 1);

        AudioEngineTrackEditorWindowEntry entry;
        entry.trackIndex = trackIndex;
        attachEngineEditor(entry, *track.plugin,
                           "audio_engine_editor_" + key + "_" + juce::String(trackIndex + 1));

        entry.window->onWindowClosed = [safeThis = juce::Component::SafePointer<HostComponent>(this), trackIndex]
        {
            if (safeThis == nullptr)
                return;

            juce::MessageManager::callAsync([safeThis, trackIndex]
            {
                if (safeThis == nullptr)
                    return;

                const auto* window = safeThis->findAudioEngineTrackEditorWindow(trackIndex);
                if (window == nullptr || window->isVisible())
                    return;

                safeThis->removeAudioEngineTrackEditorWindow(trackIndex);
            });
        };

        if (bridgeMode)
            entry.window->showBridgeEditorWindow();
        else
        {
            entry.window->forceTopmostFront();
            entry.window->beginTopmostWarmup();
        }

        audioEngineTrackEditorWindows.push_back(std::move(entry));
        // Editor pads and preset audition queue MIDI inside the VST. They cannot
        // wake a sleeping host. Keep just this instrument clocked while open.
        {
            const juce::ScopedLock lock(pluginLock);
            track.editorAudition = true;
        }
        notifyEditorStateChanged(anyEditorWindowVisible());
        return juce::Result::ok();
    }

    juce::Result openAudioEngineTrackEffectEditorWindow(int trackIndex, int effectIndex)
    {
        if (!juce::isPositiveAndBelow(trackIndex, static_cast<int>(audioEngine.tracks.size())))
            return juce::Result::fail("Invalid audio engine track index");

        auto& track = audioEngine.tracks[static_cast<size_t>(trackIndex)];
        if (!juce::isPositiveAndBelow(effectIndex, static_cast<int>(track.fxChain.size())))
            return juce::Result::fail("Invalid track FX index");

        auto& effectSlot = track.fxChain[static_cast<size_t>(effectIndex)];
        if (effectSlot.plugin == nullptr)
            return juce::Result::fail("Track FX slot has no live plugin instance");
        effectSlot.edits.start(*effectSlot.plugin);

        if (auto* existingWindow = findAudioEngineEffectEditorWindow(false, trackIndex, effectIndex))
        {
            existingWindow->forceTopmostFront();
            notifyEditorStateChanged(anyEditorWindowVisible());
            return juce::Result::ok();
        }

        auto key = normaliseVst3PathForSettings(effectSlot.pluginPath);
        if (key.isEmpty())
            key = "audio_engine_track_fx_" + juce::String(trackIndex + 1) + "_" + juce::String(effectIndex + 1);

        AudioEngineEffectEditorWindowEntry entry;
        entry.isMaster = false;
        entry.trackIndex = trackIndex;
        entry.effectIndex = effectIndex;
        attachEngineEditor(entry, *effectSlot.plugin,
                           "audio_engine_fx_editor_" + key + "_" + juce::String(trackIndex + 1) + "_" + juce::String(effectIndex + 1));

        entry.window->onWindowClosed = [safeThis = juce::Component::SafePointer<HostComponent>(this), trackIndex, effectIndex]
        {
            if (safeThis == nullptr)
                return;

            juce::MessageManager::callAsync([safeThis, trackIndex, effectIndex]
            {
                if (safeThis == nullptr)
                    return;

                const auto* window = safeThis->findAudioEngineEffectEditorWindow(false, trackIndex, effectIndex);
                if (window == nullptr || window->isVisible())
                    return;

                safeThis->removeAudioEngineEffectEditorWindow(false, trackIndex, effectIndex);
            });
        };

        if (bridgeMode)
            entry.window->showBridgeEditorWindow();
        else
        {
            entry.window->forceTopmostFront();
            entry.window->beginTopmostWarmup();
        }

        audioEngineEffectEditorWindows.push_back(std::move(entry));
        notifyEditorStateChanged(anyEditorWindowVisible());
        return juce::Result::ok();
    }

    juce::Result openAudioEngineMasterEffectEditorWindow(int effectIndex)
    {
        if (!juce::isPositiveAndBelow(effectIndex, static_cast<int>(audioEngine.masterFxChain.size())))
            return juce::Result::fail("Invalid master FX index");

        auto& effectSlot = audioEngine.masterFxChain[static_cast<size_t>(effectIndex)];
        if (effectSlot.plugin == nullptr)
            return juce::Result::fail("Master FX slot has no live plugin instance");
        effectSlot.edits.start(*effectSlot.plugin);

        if (auto* existingWindow = findAudioEngineEffectEditorWindow(true, -1, effectIndex))
        {
            existingWindow->forceTopmostFront();
            notifyEditorStateChanged(anyEditorWindowVisible());
            return juce::Result::ok();
        }

        auto key = normaliseVst3PathForSettings(effectSlot.pluginPath);
        if (key.isEmpty())
            key = "audio_engine_master_fx_" + juce::String(effectIndex + 1);

        AudioEngineEffectEditorWindowEntry entry;
        entry.isMaster = true;
        entry.trackIndex = -1;
        entry.effectIndex = effectIndex;
        attachEngineEditor(entry, *effectSlot.plugin,
                           "audio_engine_master_fx_editor_" + key + "_" + juce::String(effectIndex + 1));

        entry.window->onWindowClosed = [safeThis = juce::Component::SafePointer<HostComponent>(this), effectIndex]
        {
            if (safeThis == nullptr)
                return;

            juce::MessageManager::callAsync([safeThis, effectIndex]
            {
                if (safeThis == nullptr)
                    return;

                const auto* window = safeThis->findAudioEngineEffectEditorWindow(true, -1, effectIndex);
                if (window == nullptr || window->isVisible())
                    return;

                safeThis->removeAudioEngineEffectEditorWindow(true, -1, effectIndex);
            });
        };

        if (bridgeMode)
            entry.window->showBridgeEditorWindow();
        else
        {
            entry.window->forceTopmostFront();
            entry.window->beginTopmostWarmup();
        }

        audioEngineEffectEditorWindows.push_back(std::move(entry));
        notifyEditorStateChanged(anyEditorWindowVisible());
        return juce::Result::ok();
    }

    juce::Result openAudioEngineSharedFxBusEditorWindow(const juce::String& busId)
    {
        const auto trimmedBusId = busId.trim();
        if (trimmedBusId.isEmpty())
            return juce::Result::fail("Invalid shared FX bus id");

        const auto busIndex = findAudioEngineSharedFxBusIndex(trimmedBusId);
        if (!juce::isPositiveAndBelow(busIndex, static_cast<int>(audioEngine.sharedFxBuses.size())))
            return juce::Result::fail("Shared FX bus not found");

        auto& bus = audioEngine.sharedFxBuses[static_cast<size_t>(busIndex)];
        if (bus.plugin == nullptr)
            return juce::Result::fail("Shared FX bus has no live plugin instance");
        bus.edits.start(*bus.plugin);

        if (auto* existingWindow = findAudioEngineEffectEditorWindow(false, -1, 0, trimmedBusId))
        {
            existingWindow->forceTopmostFront();
            notifyEditorStateChanged(anyEditorWindowVisible());
            return juce::Result::ok();
        }

        auto key = normaliseVst3PathForSettings(bus.pluginPath);
        if (key.isEmpty())
            key = "audio_engine_shared_fx_" + trimmedBusId;

        AudioEngineEffectEditorWindowEntry entry;
        entry.isMaster = false;
        entry.trackIndex = -1;
        entry.effectIndex = 0;
        entry.sharedBusId = trimmedBusId;
        attachEngineEditor(entry, *bus.plugin,
                           "audio_engine_shared_fx_editor_" + key + "_" + trimmedBusId);

        entry.window->onWindowClosed = [safeThis = juce::Component::SafePointer<HostComponent>(this), trimmedBusId]
        {
            if (safeThis == nullptr)
                return;

            juce::MessageManager::callAsync([safeThis, trimmedBusId]
            {
                if (safeThis == nullptr)
                    return;

                const auto* window = safeThis->findAudioEngineEffectEditorWindow(false, -1, 0, trimmedBusId);
                if (window == nullptr || window->isVisible())
                    return;

                safeThis->removeAudioEngineEffectEditorWindow(false, -1, 0, trimmedBusId);
            });
        };

        if (bridgeMode)
            entry.window->showBridgeEditorWindow();
        else
        {
            entry.window->forceTopmostFront();
            entry.window->beginTopmostWarmup();
        }

        audioEngineEffectEditorWindows.push_back(std::move(entry));
        notifyEditorStateChanged(anyEditorWindowVisible());
        return juce::Result::ok();
    }

    void closeAudioEngineTrackEditorWindow(int trackIndex)
    {
        removeAudioEngineTrackEditorWindow(trackIndex);
    }

    void closeAllAudioEngineTrackEditorWindows()
    {
        if (audioEngineTrackEditorWindows.empty()) return;
        {
            const juce::ScopedLock lock(pluginLock);
            for (const auto& entry : audioEngineTrackEditorWindows)
                endEditorAudition(entry.trackIndex);
        }
        for (auto& entry : audioEngineTrackEditorWindows)
            detachEngineEditor(entry);
        audioEngineTrackEditorWindows.clear();
        notifyEditorStateChanged(anyEditorWindowVisible());
    }

    void closeAudioEngineTrackEffectEditorWindows(int trackIndex)
    {
        detachEffectEditors([trackIndex](const auto& entry)
        {
            return !entry.isMaster && entry.trackIndex == trackIndex;
        });
    }

    void closeAudioEngineMasterEffectEditorWindows()
    {
        detachEffectEditors([](const auto& entry) { return entry.isMaster; });
    }

    void closeAllAudioEngineEffectEditorWindows()
    {
        detachEffectEditors([](const auto&) { return true; });
    }

    juce::Result queryAudioEngineTrackEditorOpen(int trackIndex, bool& isOpen) const
    {
        isOpen = false;

        if (!juce::isPositiveAndBelow(trackIndex, static_cast<int>(audioEngine.tracks.size())))
            return juce::Result::fail("Invalid audio engine track index");

        const auto* window = findAudioEngineTrackEditorWindow(trackIndex);
        isOpen = window != nullptr && window->isVisible();
        return juce::Result::ok();
    }

    juce::Result getAudioEngineTrackParameterSnapshot(int trackIndex,
                                                      AimsVstHostParameterSnapshot& snapshot,
                                                      AimsVstHostParameterSnapshotEntry* parameterEntries,
                                                      int parameterEntryCapacity) const
    {
        snapshot = {};

        const auto lockStartMicros = runtimeProfiler().isEnabled() ? profileNowMicroseconds() : 0;
        const juce::ScopedLock lock(pluginLock);
        if (lockStartMicros > 0)
            runtimeProfiler().addSample(HostProfileSection::parameterSnapshotLockWait,
                                        profileNowMicroseconds() - lockStartMicros);

        if (!juce::isPositiveAndBelow(trackIndex, static_cast<int>(audioEngine.tracks.size())))
            return juce::Result::fail("Invalid audio engine track index");

        const auto& track = audioEngine.tracks[static_cast<size_t>(trackIndex)];
        snapshot.editorOpen = 0;
        if (const auto* window = findAudioEngineTrackEditorWindow(trackIndex))
            snapshot.editorOpen = window->isVisible() ? 1 : 0;
        snapshot.stateGeneration = pluginStateGeneration.load(std::memory_order_relaxed);

        if (track.plugin == nullptr || parameterEntries == nullptr || parameterEntryCapacity <= 0)
            return juce::Result::ok();

        const auto& pluginParameters = track.plugin->getParameters();
        const auto count = juce::jmin(parameterEntryCapacity, pluginParameters.size());
        for (int index = 0; index < count; ++index)
        {
            auto* parameter = pluginParameters[index];
            if (parameter == nullptr)
                continue;

            auto parameterName = parameter->getName(256).trim();
            if (parameterName.isEmpty())
                parameterName = "Param " + juce::String(index + 1);

            std::memset(parameterEntries[index].name, 0, sizeof(parameterEntries[index].name));
            parameterName.copyToUTF8(parameterEntries[index].name,
                                     static_cast<int>(sizeof(parameterEntries[index].name)));
            parameterEntries[index].normalizedValue = juce::jlimit(0.0f, 1.0f, parameter->getValue());
            snapshot.parameterCount = index + 1;
        }

        return juce::Result::ok();
    }

    juce::Result saveAudioEngineTrackPluginStateToFile(int trackIndex, const juce::File& stateFile)
    {
        juce::MemoryBlock rawState;
        {
            juce::ScopedLock lock(pluginLock);
            if (!juce::isPositiveAndBelow(trackIndex, static_cast<int>(audioEngine.tracks.size())))
                return juce::Result::fail("Invalid audio engine track index");

            auto& track = audioEngine.tracks[static_cast<size_t>(trackIndex)];
            if (track.plugin == nullptr)
                return juce::Result::fail("Audio engine track has no live plugin instance");

            track.plugin->getStateInformation(rawState);
        }

        if (rawState.getSize() == 0)
            return juce::Result::fail("Could not capture the live audio engine track state");

        const auto parentDir = stateFile.getParentDirectory();
        if (!parentDir.exists() && !parentDir.createDirectory())
            return juce::Result::fail("Could not create the target state folder");

        if (!stateFile.replaceWithData(rawState.getData(), rawState.getSize()))
            return juce::Result::fail("Could not write the live audio engine track state file");

        return juce::Result::ok();
    }

    void closeEditorWindow()
    {
        if (editorWindow != nullptr)
        {
            {
                const juce::ScopedLock lock(pluginLock);
                editorWindow.reset();
            }
            notifyEditorStateChanged(anyEditorWindowVisible());
            refreshRealtimeTransportSnapshot();
        }
    }

    void closeGraphEditorWindow()
    {
        if (graphEditorWindow != nullptr)
        {
            const juce::ScopedLock lock(pluginLock);
            graphEditorWindow.reset();
        }
        graphEditorSlotIndex = -1;
        notifyEditorStateChanged(anyEditorWindowVisible());
        refreshRealtimeTransportSnapshot();
    }

    void dispatchShortcutCallback(const juce::String& command) const
    {
        const auto port = juce::jlimit(0, 65535, shortcutCallbackPort.load());
        if (port <= 0 || command.isEmpty())
            return;

        const auto payload = "{\"command\":" + juce::JSON::toString(juce::var(command), false) + "}\n";
        std::thread([port, payload]
        {
            juce::StreamingSocket socket;
            if (!socket.connect("127.0.0.1", port, 75))
                return;
            socket.write(payload.toRawUTF8(), static_cast<int>(payload.getNumBytesAsUTF8()));
        }).detach();
    }

    juce::OwnedArray<juce::PluginDescription> describePlugin(const juce::File& pluginFile)
    {
        juce::OwnedArray<juce::PluginDescription> results;
        for (auto* format : formatManager.getFormats())
        {
            if (!format->fileMightContainThisPluginType(pluginFile.getFullPathName()))
                continue;
            format->findAllTypesForFile(results, pluginFile.getFullPathName());
            if (!results.isEmpty())
                break;
        }
        return results;
    }

    juce::PropertiesFile& appSettings;
    juce::AudioPluginFormatManager formatManager;
    juce::AudioFormatManager audioFormatManager;
    juce::AudioDeviceManager deviceManager;
    juce::MidiKeyboardState keyboardState;
    juce::CriticalSection songResetGate;
    juce::CriticalSection pluginLock;
    juce::SpinLock pendingAudioEngineTrackParameterLock;
    juce::CriticalSection pendingMidiLock;
    juce::MidiBuffer pendingMidiMessages, pluginMidi;
    juce::CriticalSection scheduledMidiLock;
    juce::Array<ScheduledMidiEvent> scheduledMidiEvents;
    juce::Array<ScheduledMidiEvent> scheduledMidiReady;   // scratch buffer, avoids per-callback alloc
    juce::Array<ScheduledMidiEvent> graphMidiReady;      // scratch buffer for graph MIDI dispatch
    mutable juce::CriticalSection streamAudioLock;
    BufferedOutputStream mainOutputStream;
    BufferedOutputStream previewOutputStream;
    BufferedOutputStream liveMidiOutputStream;
    std::atomic<bool> audioStreamEnabled { false };
    std::atomic<float> pluginOutputGain { 1.0f };
    std::atomic<float> pluginOutputPan { 0.0f };
    std::atomic<bool> graphTransportEnabled { false };
    std::atomic<int> shortcutCallbackPort { 0 };
    juce::SpinLock mixLock;
    std::vector<float> incomingMix, renderMix;
    float pendingMaster = -1.0f, lastMaster = 1.0f;
    std::atomic<bool> mixPending { false };
    juce::SpinLock masterSettingsLock;
    aims::StudioMasterSettings incomingMaster;
    std::atomic<bool> masterSettingsPending { false };
    std::atomic<int> audioEngineTrackCount { 0 };
    std::atomic<int64_t> renderedSampleFrames { 0 };
    std::atomic<int64_t> scheduledMidiSequence { 0 };
    InProcessTransport inProcessTransport;
    // JUCE asks for this context synchronously from VST3 processBlock.
    // Its lifetime spans all instrument, insert, bus and master instances.
    struct EnginePlayHead final : juce::AudioPlayHead
    {
        PositionInfo current;
        juce::Optional<PositionInfo> getPosition() const override { return current; }
    } enginePlayHead;
    mutagen::grid::Clock effectClock;
    double effectTailFrame = 0.;
    // Serializes builders and format changes only. The audio callback never takes it.
    juce::CriticalSection graphBuilderLock;
    AudioEngineState audioEngine;
    using TrackWorkers = mutagen::OfflineWorkers<8>;
    std::unique_ptr<TrackWorkers> offlineWorkers;
    std::vector<int> offlineTracks;
    std::vector<QueuedAudioEngineTrackParameterUpdate> pendingAudioEngineTrackParameterUpdates, retiredParameterUpdates, processingParameterUpdates;

    juce::Label pathLabel;
    juce::TextEditor pathEditor;
    juce::TextButton browseButton;
    juce::TextButton loadButton;
    juce::TextButton unloadButton;
    juce::TextButton editorButton;
    juce::Label statusLabel;
    juce::Label deviceLabel;
    juce::ComboBox deviceTypeBox;
    juce::ComboBox outputDeviceBox;
    juce::ComboBox sampleRateBox;
    juce::ComboBox bufferSizeBox;
    juce::MidiKeyboardComponent keyboardComponent;

    juce::PluginDescription pluginDescription;
    juce::String loadedPluginPath;
    std::unique_ptr<juce::AudioPluginInstance> pluginInstance;
    std::unique_ptr<PluginEditorWindow> editorWindow;
    std::vector<PersistentGraphSlot> persistentGraphSlots;
    std::unique_ptr<PluginEditorWindow> graphEditorWindow;
    std::vector<AudioEngineTrackEditorWindowEntry> audioEngineTrackEditorWindows;
    std::vector<AudioEngineEffectEditorWindowEntry> audioEngineEffectEditorWindows;
    EditorStateCallback editorStateCallback = nullptr;
    void* editorStateUserData = nullptr;
    int graphEditorSlotIndex = -1;
    std::unique_ptr<juce::FileChooser> fileChooser;
    std::unique_ptr<HostCommandServer> commandServer;
    bool bridgeMode = false;
    const bool offlineRender;
    bool audioInitialised = false;
    juce::File managedStateFile;

    double currentSampleRate = 44100.0;
    int currentBlockSize = 512;
    float pluginOutputPeakLevel = 0.0f;
    mutable juce::CriticalSection statusSnapshotLock;
    juce::String cachedAudioDeviceType;
    juce::String cachedAudioDeviceName;
    juce::StringArray cachedAvailableAudioDeviceTypes;
    juce::StringArray cachedAvailableAudioOutputDevices;
    juce::Array<juce::var> cachedAvailableAudioSampleRates;
    juce::Array<juce::var> cachedAvailableAudioBufferSizes;
    mutable std::atomic<int> pluginStateGeneration { 0 };
    mutable uint64_t lastPluginStateChecksum { 0 };
    std::atomic<double> transportSnapshotSampleRate { 44100.0 };
    std::atomic<double> transportSnapshotCpuUsage { 0.0 };
    std::atomic<int> transportSnapshotInProcessRunning { 0 };
    std::atomic<double> transportSnapshotInProcessPositionFrame { 0.0 };
    std::atomic<int> transportSnapshotAudioEngineRunning { 0 };
    std::atomic<int> transportSnapshotAudioEngineTailing { 0 };
    std::atomic<double> transportSnapshotAudioEnginePositionFrame { 0.0 };
    std::atomic<double> pendingAudioEngineTransportBpm { 120.0 };
    std::atomic<int> pendingAudioEngineTransportTicksPerBeat { 480 };
    std::atomic<int> pendingAudioEngineTransportLoopEnabled { 0 };
    std::atomic<int64_t> pendingAudioEngineTransportLoopStartTick { 0 };
    std::atomic<int64_t> pendingAudioEngineTransportLoopEndTick { 0 };
    std::atomic<int> pendingAudioEngineTransportMetronomeEnabled { 0 };
    std::atomic<uint64_t> pendingAudioEngineTransportRevision { 0 };
    std::atomic<int64_t> pendingAudioEngineSeekTick { 0 };
    std::atomic<uint64_t> pendingAudioEngineSeekRevision { 0 };
    std::atomic<float> transportSnapshotPluginOutputPeakLevel { 0.0f };
    std::atomic<float> transportSnapshotMasterPeakLeft { 0.0f };
    std::atomic<float> transportSnapshotMasterPeakRight { 0.0f };
    mutable std::atomic<int> transportSnapshotEditorOpen { 0 };
    mutable juce::SpinLock transportSnapshotTrackPeaksLock;
    std::vector<float> transportSnapshotTrackPeaks;
    uint64_t appliedAudioEngineTransportRevision = 0;
    uint64_t appliedAudioEngineSeekRevision = 0;

    void notifyEditorStateChanged(bool isOpen) const
    {
        transportSnapshotEditorOpen.store(isOpen ? 1 : 0, std::memory_order_release);
        if (editorStateCallback != nullptr)
            editorStateCallback(isOpen ? 1 : 0, editorStateUserData);
    }

    float meterRelease(int frames) const noexcept
    {
        return static_cast<float>(std::exp(-3.45387764 * frames / juce::jmax(1.0,currentSampleRate)));
    }

    void refreshRealtimeTransportSnapshot(int frames = 0, bool rendered = false)
    {
        transportSnapshotSampleRate.store(currentSampleRate, std::memory_order_release);
        transportSnapshotCpuUsage.store(deviceManager.getCpuUsage(), std::memory_order_release);
        transportSnapshotInProcessRunning.store(inProcessTransport.running ? 1 : 0, std::memory_order_release);
        transportSnapshotInProcessPositionFrame.store(static_cast<double>(inProcessTransport.positionFrame),
                                                      std::memory_order_release);
        transportSnapshotAudioEngineRunning.store(audioEngine.running ? 1 : 0, std::memory_order_release);
        transportSnapshotAudioEngineTailing.store(audioEngine.tailStopping ? 1 : 0, std::memory_order_release);
        double effectiveAudioEnginePositionFrame = static_cast<double>(audioEngine.positionFrame);
        const auto pendingSeekRevision = pendingAudioEngineSeekRevision.load(std::memory_order_acquire);
        if (pendingSeekRevision != appliedAudioEngineSeekRevision)
        {
            const auto sampleRate = juce::jmax(1.0, currentSampleRate);
            auto targetFrame = audioEngine.tickToFrame(pendingAudioEngineSeekTick.load(std::memory_order_acquire), sampleRate);
            const auto loopStartFrame = audioEngine.tickToFrame(audioEngine.loopStartTick, sampleRate);
            const auto loopEndFrame = audioEngine.tickToFrame(audioEngine.loopEndTick, sampleRate);
            if (audioEngine.loopEnabled && loopEndFrame > loopStartFrame
                && (targetFrame < loopStartFrame || targetFrame >= loopEndFrame))
            {
                targetFrame = loopStartFrame;
            }

            effectiveAudioEnginePositionFrame = static_cast<double>(juce::jmax<int64_t>(0, targetFrame));
        }

        transportSnapshotAudioEnginePositionFrame.store(effectiveAudioEnginePositionFrame,
                                                        std::memory_order_release);
        transportSnapshotPluginOutputPeakLevel.store(juce::jlimit(0.0f, 1.0f, pluginOutputPeakLevel),
                                                     std::memory_order_release);
        audioEngineTrackCount.store(static_cast<int>(audioEngine.tracks.size()), std::memory_order_release);

        const juce::SpinLock::ScopedTryLockType peakLock(transportSnapshotTrackPeaksLock);
        if (!peakLock.isLocked() || transportSnapshotTrackPeaks.size() != audioEngine.tracks.size()) return;
        if (frames <= 0) return;
        const float fall = meterRelease(frames);
        for (size_t index = 0; index < audioEngine.tracks.size(); ++index)
        {
            auto& peak = transportSnapshotTrackPeaks[index];
            const auto& track = audioEngine.tracks[index];
            if (!track.audible) { peak = 0.f; continue; }
            peak = juce::jmax(peak * fall,rendered ? track.peakLevel : 0.f);
            if (peak < .0001f) peak = 0.f;
        }
    }

    // Pre-allocated scratch buffers for realtime audio callback (avoid heap allocs)
    std::vector<float> deinterleaveLeft;
    std::vector<float> deinterleaveRight;
    juce::AudioBuffer<float> graphProcessBuffer;
    juce::AudioBuffer<float> graphStereoBuffer;

    void ensureScratchBufferSize(int numSamples)
    {
        const auto needed = static_cast<size_t>(juce::jmax(64, numSamples));
        if (deinterleaveLeft.size() < needed)
        {
            deinterleaveLeft.resize(needed, 0.0f);
            deinterleaveRight.resize(needed, 0.0f);
        }
        if (graphStereoBuffer.getNumSamples() < numSamples)
            graphStereoBuffer.setSize(2, numSamples, false, false, true);
    }
};

HostCommandServer::HostCommandServer(HostComponent& ownerIn, int requestedPortIn)
    : juce::Thread("AI Music Studio VST Host Command Server"),
      owner(ownerIn),
      requestedPort(requestedPortIn)
{
}

HostCommandServer::~HostCommandServer()
{
    stopServer();
}

bool HostCommandServer::startServer()
{
    listener = std::make_unique<juce::StreamingSocket>();
    if (!listener->createListener(requestedPort, "127.0.0.1"))
        return false;

    boundPort = listener->getBoundPort();
    startThread();
    return true;
}

void HostCommandServer::stopServer()
{
    signalThreadShouldExit();
    if (listener != nullptr)
        listener->close();
    stopThread(2000);
    listener.reset();
}

int HostCommandServer::getBoundPort() const noexcept
{
    return boundPort.load();
}

void HostCommandServer::run()
{
    while (!threadShouldExit())
    {
        if (listener == nullptr)
            break;

        const auto ready = listener->waitUntilReady(true, 200);
        if (ready <= 0)
            continue;

        std::unique_ptr<juce::StreamingSocket> client(listener->waitForNextConnection());
        if (client == nullptr)
            continue;

        // Disable Nagle's algorithm on the accepted socket so that small
        // responses are sent immediately.  Without this, TCP batches small
        // writes, adding ~15 ms of delayed-ACK latency per round-trip on
        // Windows — far too slow for realtime audio IPC.
        {
            int flag = 1;
#if JUCE_WINDOWS
            // IPPROTO_TCP = 6, TCP_NODELAY = 1
            ::setsockopt(static_cast<int>(client->getRawSocketHandle()),
                         6,
                         1,
                         reinterpret_cast<const char*>(&flag),
                         sizeof(flag));
#else
            ::setsockopt(static_cast<int>(client->getRawSocketHandle()),
                         IPPROTO_TCP,
                         TCP_NODELAY,
                         &flag,
                         static_cast<socklen_t>(sizeof(flag)));
#endif
        }

        handleClient(*client);
    }
}

void HostCommandServer::handleClient(juce::StreamingSocket& client)
{
    // Persistent connection: keep reading newline-delimited commands until
    // the client disconnects or an idle timeout (2 s) expires.  This avoids
    // the ~10-16 ms TCP connection overhead per command on Windows that made
    // realtime VST rendering choppy.
    juce::String incoming;
    char buffer[4096]{};

    for (;;)
    {
        // Try to extract a complete line from any data already buffered.
        while (incoming.containsChar('\n'))
        {
            const auto line = incoming.upToFirstOccurrenceOf("\n", false, false).trim();
            incoming = incoming.fromFirstOccurrenceOf("\n", false, false);

            const auto response = owner.handleRemoteCommandLine(
                line.isNotEmpty() ? line : "{\"command\":\"status\"}");
            const auto responseLine = response + "\n";
            if (client.write(responseLine.toRawUTF8(),
                             static_cast<int>(responseLine.getNumBytesAsUTF8())) < 0)
                return;
        }

        if (threadShouldExit())
            return;

        // Wait for more data.  Use a 2-second idle timeout so that legacy
        // one-shot clients (which close their write-half after sending) are
        // handled promptly, while persistent clients can keep the socket
        // open across many commands.
        const auto ready = client.waitUntilReady(true, 2000);
        if (ready < 0)
            return;

        if (ready == 0)
        {
            // Idle timeout — if there is leftover data without a newline,
            // treat it as a final command (legacy one-shot protocol).
            if (incoming.isNotEmpty())
            {
                const auto line = incoming.trim();
                incoming.clear();
                const auto response = owner.handleRemoteCommandLine(
                    line.isNotEmpty() ? line : "{\"command\":\"status\"}");
                const auto responseLine = response + "\n";
                client.write(responseLine.toRawUTF8(),
                             static_cast<int>(responseLine.getNumBytesAsUTF8()));
            }
            return;
        }

        const auto bytesRead = client.read(buffer, static_cast<int>(std::size(buffer) - 1), false);
        if (bytesRead <= 0)
        {
            // Client disconnected.  Process any remaining buffered data.
            if (incoming.isNotEmpty())
            {
                const auto line = incoming.trim();
                const auto response = owner.handleRemoteCommandLine(
                    line.isNotEmpty() ? line : "{\"command\":\"status\"}");
                const auto responseLine = response + "\n";
                client.write(responseLine.toRawUTF8(),
                             static_cast<int>(responseLine.getNumBytesAsUTF8()));
            }
            return;
        }

        buffer[bytesRead] = '\0';
        incoming << juce::String::fromUTF8(buffer, bytesRead);
    }
}

class HostWindow final : public juce::DocumentWindow
{
public:
    HostWindow(juce::PropertiesFile& settings,
               const juce::String& startupPluginPath,
               const juce::String& startupStatePath,
               bool restoreLastPluginOnStartup,
               bool shouldOpenEditorOnStartup,
               int requestedCommandPort,
               bool bridgeModeEnabled,
               bool startHidden,
               double startupSampleRate,
               int startupBufferSize,
               const juce::String& startupAudioDeviceType,
               const juce::String& startupAudioOutputDeviceName)
        : juce::DocumentWindow("AI Music Studio VST Host",
                               juce::Colour::fromRGB(20, 24, 31),
                               juce::DocumentWindow::allButtons),
          appSettings(settings),
          bridgeMode(bridgeModeEnabled),
          hiddenOnStartup(startHidden)
    {
        setUsingNativeTitleBar(true);
        setResizable(true, true);
        setResizeLimits(760, 520, 1800, 1200);
        setContentOwned(new HostComponent(settings,
                                          startupPluginPath,
                                          startupStatePath,
                                          restoreLastPluginOnStartup,
                                          shouldOpenEditorOnStartup,
                                          requestedCommandPort,
                                          bridgeMode,
                                          startupSampleRate,
                                          startupBufferSize,
                                          startupAudioDeviceType,
                                          startupAudioOutputDeviceName),
                        true);
        restoreBounds();
        if (!hiddenOnStartup)
            setVisible(true);
    }

    ~HostWindow() override
    {
        saveBounds();
    }

private:
    void closeButtonPressed() override
    {
        saveBounds();
        juce::JUCEApplication::getInstance()->systemRequestedQuit();
    }

    void moved() override
    {
        juce::DocumentWindow::moved();
        saveBounds();
    }

    void resized() override
    {
        juce::DocumentWindow::resized();
        saveBounds();
    }

    void restoreBounds()
    {
        const auto saved = appSettings.getValue(bridgeMode ? "host_window_bounds_bridge" : "host_window_bounds");
        if (saved.isNotEmpty())
        {
            const auto rect = juce::Rectangle<int>::fromString(saved);
            if (!rect.isEmpty())
            {
                setBounds(rect);
                return;
            }
        }

        if (bridgeMode)
            centreWithSize(kDefaultWindowWidth, 220);
        else
            centreWithSize(kDefaultWindowWidth, kDefaultWindowHeight);
    }

    void saveBounds() const
    {
        appSettings.setValue(bridgeMode ? "host_window_bounds_bridge" : "host_window_bounds", getBounds().toString());
    }

    juce::PropertiesFile& appSettings;
    bool bridgeMode = false;
    bool hiddenOnStartup = false;
};

#if defined(AIMS_VST_HOST_BUILD_LIBRARY)
namespace
{
   #if JUCE_WINDOWS && defined(AIMS_VST_HOST_SHARED)
    #define AIMS_VST_HOST_API extern "C" __declspec(dllexport)
   #else
    #define AIMS_VST_HOST_API extern "C"
   #endif

    juce::PropertiesFile::Options hostSettingsOptions()
    {
        juce::PropertiesFile::Options options;
        options.applicationName = "AI Music Studio VST Host";
        options.filenameSuffix = "settings";
        options.osxLibrarySubFolder = "Application Support";
        return options;
    }

    void copyUtf8ToBuffer(const juce::String& text, char* destination, int destinationBytes)
    {
        if (destination == nullptr || destinationBytes <= 0)
            return;
        const auto utf8 = text.toRawUTF8();
        const auto sourceBytes = std::strlen(utf8);
        const auto copyBytes = static_cast<size_t>(juce::jmax(0, destinationBytes - 1));
        const auto bytes = juce::jmin(copyBytes, sourceBytes);
        std::memcpy(destination, utf8, bytes);
        destination[bytes] = '\0';
    }

    class LibraryHostInstance final
    {
    public:
        LibraryHostInstance(const juce::String& pluginPath,
                            bool restoreLastPluginOnStartup,
                            bool shouldOpenEditorOnStartup,
                            double startupSampleRate,
                            int startupBufferSize,
                            const juce::String& startupAudioDeviceType,
                            const juce::String& startupAudioOutputDeviceName,
                            bool bridgeModeEnabled)
        {
#if defined(AIMS_VST_HOST_SHARED)
            guiInitializer = std::make_unique<juce::ScopedJuceInitialiser_GUI>();
#endif
            auto options = hostSettingsOptions();
            if (bridgeModeEnabled && startupSampleRate > 0 && startupBufferSize > 0
                && pluginPath.isEmpty() && !restoreLastPluginOnStartup && !shouldOpenEditorOnStartup)
            {
                // Offline sequencing has an explicit rate and block size. Never
                // open the live host's preferences while exporting in parallel.
                options.doNotSave = true;
                offlineSettings = std::make_unique<juce::PropertiesFile>(juce::File{}, options);
            }
            else
            {
                appProperties = std::make_unique<juce::ApplicationProperties>();
                appProperties->setStorageParameters(options);
            }
            auto* settings = offlineSettings ? offlineSettings.get() : appProperties->getUserSettings();
            component = std::make_unique<HostComponent>(*settings,
                                                        pluginPath,
                                                        juce::String(),
                                                        restoreLastPluginOnStartup,
                                                        shouldOpenEditorOnStartup,
                                                        0,
                                                        bridgeModeEnabled,
                                                        startupSampleRate,
                                                        startupBufferSize,
                                                        startupAudioDeviceType,
                                                        startupAudioOutputDeviceName,
                                                        offlineSettings != nullptr);
        }

        juce::String command(const juce::String& requestLine)
        {
            return component != nullptr ? component->handleRemoteCommandLine(requestLine)
                                        : juce::JSON::toString(makeResponse(false, "Host component unavailable"), true);
        }

        void setEditorStateCallback(EditorStateCallback callback, void* userData)
        {
            if (component != nullptr)
                component->setEditorStateCallback(callback, userData);
        }

        juce::Result getTransportSnapshot(AimsVstHostTransportSnapshot& snapshot,
                                          float* trackPeakLevels,
                                          int trackPeakLevelCapacity) const
        {
            return component != nullptr ? component->getTransportSnapshot(snapshot, trackPeakLevels, trackPeakLevelCapacity)
                                        : juce::Result::fail("Host component unavailable");
        }

        juce::Result getParameterSnapshot(AimsVstHostParameterSnapshot& snapshot,
                                          AimsVstHostParameterSnapshotEntry* parameterEntries,
                                          int parameterEntryCapacity) const
        {
            return component != nullptr ? component->getParameterSnapshot(snapshot, parameterEntries, parameterEntryCapacity)
                                        : juce::Result::fail("Host component unavailable");
        }

        juce::Result getPluginSnapshot(AimsVstHostPluginSnapshot& snapshot) const
        {
            return component != nullptr ? component->getPluginSnapshot(snapshot)
                                        : juce::Result::fail("Host component unavailable");
        }

        juce::Result getAudioDeviceSnapshot(AimsVstHostAudioDeviceSnapshot& snapshot,
                                            AimsVstHostStringEntry* availableDeviceTypes,
                                            int availableDeviceTypeCapacity,
                                            AimsVstHostStringEntry* availableOutputDevices,
                                            int availableOutputDeviceCapacity,
                                            double* availableSampleRates,
                                            int availableSampleRateCapacity,
                                            int* availableBufferSizes,
                                            int availableBufferSizeCapacity) const
        {
            return component != nullptr ? component->getAudioDeviceSnapshot(snapshot,
                                                                            availableDeviceTypes,
                                                                            availableDeviceTypeCapacity,
                                                                            availableOutputDevices,
                                                                            availableOutputDeviceCapacity,
                                                                            availableSampleRates,
                                                                            availableSampleRateCapacity,
                                                                            availableBufferSizes,
                                                                            availableBufferSizeCapacity)
                                        : juce::Result::fail("Host component unavailable");
        }

        juce::Result loadPlugin(const juce::String& pluginPath)
        {
            return component != nullptr ? component->loadPluginDirect(pluginPath)
                                        : juce::Result::fail("Host component unavailable");
        }

        juce::Result loadPluginState(const juce::String& statePath)
        {
            return component != nullptr ? component->loadPluginStateDirect(statePath)
                                        : juce::Result::fail("Host component unavailable");
        }

        juce::Result savePluginState(const juce::String& statePath)
        {
            return component != nullptr ? component->savePluginStateDirect(statePath)
                                        : juce::Result::fail("Host component unavailable");
        }

        juce::Result openEditor()
        {
            return component != nullptr ? component->openEditorDirect()
                                        : juce::Result::fail("Host component unavailable");
        }

        juce::Result closeEditor()
        {
            return component != nullptr ? component->closeEditorDirect()
                                        : juce::Result::fail("Host component unavailable");
        }

        juce::Result openAudioEngineTrackEditor(int trackIndex)
        {
            return component != nullptr ? component->openAudioEngineTrackEditorDirect(trackIndex)
                                        : juce::Result::fail("Host component unavailable");
        }

        juce::Result closeAudioEngineTrackEditor(int trackIndex)
        {
            return component != nullptr ? component->closeAudioEngineTrackEditorDirect(trackIndex)
                                        : juce::Result::fail("Host component unavailable");
        }

        juce::Result queryAudioEngineTrackEditorOpen(int trackIndex, bool& isOpen) const
        {
            return component != nullptr ? component->queryAudioEngineTrackEditorOpenDirect(trackIndex, isOpen)
                                        : juce::Result::fail("Host component unavailable");
        }

        juce::Result getAudioEngineTrackParameterSnapshot(int trackIndex,
                                                          AimsVstHostParameterSnapshot& snapshot,
                                                          AimsVstHostParameterSnapshotEntry* parameterEntries,
                                                          int parameterEntryCapacity) const
        {
            return component != nullptr
                ? component->getAudioEngineTrackParameterSnapshotDirect(trackIndex,
                                                                        snapshot,
                                                                        parameterEntries,
                                                                        parameterEntryCapacity)
                : juce::Result::fail("Host component unavailable");
        }

        bool renderBridgeBlock(float* left, float* right, int frames)
        {
            return component && component->renderBridgeBlock(left, right, frames);
        }

        mutagen::analysis::MixFeed* mixAnalyser() noexcept
        {
            return component ? &component->analyser : nullptr;
        }

        mutagen::VelocityPreview* notePreview() noexcept
        {
            return component ? &component->velocityPreview : nullptr;
        }

        bool editInserts(int index, int count, const juce::var& payload, bool bypass)
        {
            return component && component->editInserts(index, count, payload, bypass);
        }

        bool collectInsertEdits(juce::Array<juce::var>& edits, bool detach)
        {
            return component && component->collectInsertEdits(edits, detach);
        }

        bool captureInstrumentState(int index, juce::MemoryBlock& result)
        {
            return component && component->captureInstrumentState(index, result);
        }

        juce::Result saveAudioEngineTrackPluginState(int trackIndex, const juce::String& statePath)
        {
            return component != nullptr ? component->saveAudioEngineTrackPluginStateDirect(trackIndex, statePath)
                                        : juce::Result::fail("Host component unavailable");
        }

        bool expression(int index, int channel, int control, int value)
        {
            return component && component->expressionDirect(index, channel, control, value);
        }

        juce::Result noteOnAudioEngineTrack(int trackIndex, int note, int channel, float velocity)
        {
            return component != nullptr ? component->noteOnAudioEngineTrackDirect(trackIndex, note, channel, velocity)
                                        : juce::Result::fail("Host component unavailable");
        }

        juce::Result noteOffAudioEngineTrack(int trackIndex, int note, int channel, float velocity)
        {
            return component != nullptr ? component->noteOffAudioEngineTrackDirect(trackIndex, note, channel, velocity)
                                        : juce::Result::fail("Host component unavailable");
        }

        juce::Result allNotesOffAudioEngineTrack(int trackIndex, int channel)
        {
            return component != nullptr ? component->allNotesOffAudioEngineTrackDirect(trackIndex, channel)
                                        : juce::Result::fail("Host component unavailable");
        }

        juce::Result setAudioEngineState(const juce::String& tracksJson,
                                         double bpm,
                                         int ticksPerBeat,
                                         bool loopEnabled,
                                         int64_t loopStartTick,
                                         int64_t loopEndTick,
                                         bool metronomeEnabled,
                                         bool preserveTransport)
        {
            return component != nullptr
                ? component->setAudioEngineStateDirect(tracksJson,
                                                       bpm,
                                                       ticksPerBeat,
                                                       loopEnabled,
                                                       loopStartTick,
                                                       loopEndTick,
                                                       metronomeEnabled,
                                                       preserveTransport)
                : juce::Result::fail("Host component unavailable");
        }

        int masterLatencySamples() const
        { return component ? component->audioEngineMasterLatencySamplesDirect() : 0; }
        void setTiming(const PerformanceMap& m) { if(component) component->setTiming(m); }
        juce::Result updateAudioEngineTransport(double bpm,
                                                int ticksPerBeat,
                                                bool loopEnabled,
                                                int64_t loopStartTick,
                                                int64_t loopEndTick,
                                                bool metronomeEnabled)
        {
            return component != nullptr
                ? component->updateAudioEngineTransportDirect(bpm,
                                                              ticksPerBeat,
                                                              loopEnabled,
                                                              loopStartTick,
                                                              loopEndTick,
                                                              metronomeEnabled)
                : juce::Result::fail("Host component unavailable");
        }

        juce::Result setAudioEngineTrackParameters(int trackIndex,
                                                   const AimsVstHostParameterSnapshotEntry* parameterEntries,
                                                   int parameterCount,
                                                   const juce::String& parameterSignature)
        {
            return component != nullptr
                ? component->queueAudioEngineTrackParametersDirect(trackIndex,
                                                                   parameterEntries,
                                                                   parameterCount,
                                                                   parameterSignature)
                : juce::Result::fail("Host component unavailable");
        }

        juce::Result setAudioEngineTrackNotes(int trackIndex,
                                              const AimsVstHostTrackNoteEntry* noteEntries,
                                              int noteCount,
                                              const AimsVstHostTrackControllerEventEntry* controllerEntries,
                                              int controllerCount,
                                              int* appliedNoteCount)
        {
            return component != nullptr
                ? component->setAudioEngineTrackNotesDirect(trackIndex,
                                                            noteEntries,
                                                            noteCount,
                                                            controllerEntries,
                                                            controllerCount,
                                                            appliedNoteCount)
                : juce::Result::fail("Host component unavailable");
        }

        bool setProjectMix(const float* rows, int count, float master = -1.0f)
        {
            return component && component->setProjectMixDirect(rows, count, master);
        }

        bool setMasterSettings(const aims::StudioMasterSettings& settings, int count)
        {
            return component && component->setMasterSettingsDirect(settings, count);
        }

        juce::Result setAudioEngineTrackMixState(int trackIndex,
                                                 float volume,
                                                 float outputGainDb,
                                                 float pan,
                                                 bool audible)
        {
            return component != nullptr
                ? component->setAudioEngineTrackMixStateDirect(trackIndex,
                                                               volume,
                                                               outputGainDb,
                                                               pan,
                                                               audible)
                : juce::Result::fail("Host component unavailable");
        }

        juce::Result startAudioEngine(int64_t startTick)
        {
            return component != nullptr ? component->startAudioEngineDirect(startTick)
                                        : juce::Result::fail("Host component unavailable");
        }

        juce::Result stopAudioEngine(bool allowTail)
        {
            return component != nullptr ? component->stopAudioEngineDirect(allowTail)
                                        : juce::Result::fail("Host component unavailable");
        }

        juce::Result configureAudioDevice(const juce::String& requestedType,
                                          const juce::String& requestedOutputName,
                                          double requestedSampleRate,
                                          int requestedBufferSize)
        {
            return component != nullptr
                ? component->configureAudioDeviceDirect(requestedType,
                                                        requestedOutputName,
                                                        requestedSampleRate,
                                                        requestedBufferSize)
                : juce::Result::fail("Host component unavailable");
        }

        juce::Result noteOn(int note, int channel, float velocity)
        {
            return component != nullptr ? component->noteOn(note, channel, velocity)
                                        : juce::Result::fail("Host component unavailable");
        }

        juce::Result noteOff(int note, int channel, float velocity)
        {
            return component != nullptr ? component->noteOff(note, channel, velocity)
                                        : juce::Result::fail("Host component unavailable");
        }

        juce::Result allNotesOff(int channel)
        {
            return component != nullptr ? component->allNotesOff(channel)
                                        : juce::Result::fail("Host component unavailable");
        }

    private:
        std::unique_ptr<juce::ScopedJuceInitialiser_GUI> guiInitializer;
        std::unique_ptr<juce::ApplicationProperties> appProperties;
        std::unique_ptr<juce::PropertiesFile> offlineSettings;
        std::unique_ptr<HostComponent> component;
    };
}

AIMS_VST_HOST_API void* aims_vst_host_create_ex(const char* pluginPath,
                                                int restoreLastPluginOnStartup,
                                                int openEditor,
                                                double sampleRate,
                                                int bufferSize,
                                                const char* audioDeviceType,
                                                const char* audioOutputDeviceName,
                                                int bridgeModeEnabled,
                                                char* errorBuffer,
                                                int errorBufferBytes);

AIMS_VST_HOST_API void* aims_vst_host_create(const char* pluginPath,
                                             int restoreLastPluginOnStartup,
                                             int openEditor,
                                             double sampleRate,
                                             int bufferSize,
                                             const char* audioDeviceType,
                                             const char* audioOutputDeviceName,
                                             char* errorBuffer,
                                             int errorBufferBytes);

AIMS_VST_HOST_API int aims_vst_host_command(void* handle,
                                            const char* requestLine,
                                            char* responseBuffer,
                                            int responseBufferBytes);

AIMS_VST_HOST_API int aims_vst_host_load_plugin(void* handle,
                                                const char* pluginPath,
                                                char* errorBuffer,
                                                int errorBufferBytes);

AIMS_VST_HOST_API int aims_vst_host_load_plugin_state(void* handle,
                                                      const char* statePath,
                                                      char* errorBuffer,
                                                      int errorBufferBytes);

AIMS_VST_HOST_API int aims_vst_host_save_plugin_state(void* handle,
                                                      const char* statePath,
                                                      char* errorBuffer,
                                                      int errorBufferBytes);

AIMS_VST_HOST_API int aims_vst_host_save_audio_engine_track_plugin_state(void* handle,
                                                                         int trackIndex,
                                                                         const char* statePath,
                                                                         char* errorBuffer,
                                                                         int errorBufferBytes);

AIMS_VST_HOST_API int aims_vst_host_open_editor(void* handle,
                                                char* errorBuffer,
                                                int errorBufferBytes);

AIMS_VST_HOST_API int aims_vst_host_close_editor(void* handle,
                                                 char* errorBuffer,
                                                 int errorBufferBytes);

AIMS_VST_HOST_API int aims_vst_host_open_audio_engine_track_editor(void* handle,
                                                                   int trackIndex,
                                                                   char* errorBuffer,
                                                                   int errorBufferBytes);

AIMS_VST_HOST_API int aims_vst_host_close_audio_engine_track_editor(void* handle,
                                                                    int trackIndex,
                                                                    char* errorBuffer,
                                                                    int errorBufferBytes);

AIMS_VST_HOST_API int aims_vst_host_get_audio_engine_track_editor_state(void* handle,
                                                                        int trackIndex,
                                                                        int* isOpen,
                                                                        char* errorBuffer,
                                                                        int errorBufferBytes);

AIMS_VST_HOST_API int aims_vst_host_note_on(void* handle,
                                            int note,
                                            int channel,
                                            float velocity,
                                            char* errorBuffer,
                                            int errorBufferBytes);

AIMS_VST_HOST_API int aims_vst_host_note_off(void* handle,
                                             int note,
                                             int channel,
                                             float velocity,
                                             char* errorBuffer,
                                             int errorBufferBytes);

AIMS_VST_HOST_API int aims_vst_host_all_notes_off(void* handle,
                                                  int channel,
                                                  char* errorBuffer,
                                                  int errorBufferBytes);

AIMS_VST_HOST_API int aims_vst_host_audio_engine_track_note_on(void* handle,
                                                               int trackIndex,
                                                               int note,
                                                               int channel,
                                                               float velocity,
                                                               char* errorBuffer,
                                                               int errorBufferBytes);

AIMS_VST_HOST_API int aims_vst_host_audio_engine_track_note_off(void* handle,
                                                                int trackIndex,
                                                                int note,
                                                                int channel,
                                                                float velocity,
                                                                char* errorBuffer,
                                                                int errorBufferBytes);

AIMS_VST_HOST_API int aims_vst_host_audio_engine_track_all_notes_off(void* handle,
                                                                     int trackIndex,
                                                                     int channel,
                                                                     char* errorBuffer,
                                                                     int errorBufferBytes);

AIMS_VST_HOST_API int aims_vst_host_set_audio_engine_state_json(void* handle,
                                                                const char* tracksJson,
                                                                double bpm,
                                                                int ticksPerBeat,
                                                                int loopEnabled,
                                                                int64_t loopStartTick,
                                                                int64_t loopEndTick,
                                                                int metronomeEnabled,
                                                                int preserveTransport,
                                                                char* errorBuffer,
                                                                int errorBufferBytes);

AIMS_VST_HOST_API int aims_vst_host_set_audio_engine_transport(void* handle,
                                                               double bpm,
                                                               int ticksPerBeat,
                                                               int loopEnabled,
                                                               int64_t loopStartTick,
                                                               int64_t loopEndTick,
                                                               int metronomeEnabled,
                                                               char* errorBuffer,
                                                               int errorBufferBytes);

AIMS_VST_HOST_API int aims_vst_host_set_audio_engine_track_parameters(void* handle,
                                                                      int trackIndex,
                                                                      const AimsVstHostParameterSnapshotEntry* parameterEntries,
                                                                      int parameterCount,
                                                                      const char* parameterSignature,
                                                                      char* errorBuffer,
                                                                      int errorBufferBytes);

AIMS_VST_HOST_API int aims_vst_host_set_audio_engine_track_notes(void* handle,
                                                                 int trackIndex,
                                                                 const AimsVstHostTrackNoteEntry* noteEntries,
                                                                 int noteCount,
                                                                 const AimsVstHostTrackControllerEventEntry* controllerEntries,
                                                                 int controllerCount,
                                                                 int* appliedNoteCount,
                                                                 char* errorBuffer,
                                                                 int errorBufferBytes);

AIMS_VST_HOST_API int aims_vst_host_set_audio_engine_track_mix_state(void* handle,
                                                                     int trackIndex,
                                                                     float volume,
                                                                     float outputGainDb,
                                                                     float pan,
                                                                     int audible,
                                                                     char* errorBuffer,
                                                                     int errorBufferBytes);

AIMS_VST_HOST_API int aims_vst_host_start_audio_engine(void* handle,
                                                       int64_t startTick,
                                                       char* errorBuffer,
                                                       int errorBufferBytes);

AIMS_VST_HOST_API int aims_vst_host_stop_audio_engine(void* handle,
                                                      int allowTail,
                                                      char* errorBuffer,
                                                      int errorBufferBytes);

AIMS_VST_HOST_API int aims_vst_host_configure_audio_device(void* handle,
                                                           const char* audioDeviceType,
                                                           const char* audioDeviceName,
                                                           double sampleRate,
                                                           int bufferSize,
                                                           char* errorBuffer,
                                                           int errorBufferBytes);

AIMS_VST_HOST_API int aims_vst_host_get_transport_snapshot(void* handle,
                                                           AimsVstHostTransportSnapshot* snapshot,
                                                           float* trackPeakLevels,
                                                           int trackPeakLevelCapacity,
                                                           char* errorBuffer,
                                                           int errorBufferBytes);

AIMS_VST_HOST_API int aims_vst_host_get_parameter_snapshot(void* handle,
                                                           AimsVstHostParameterSnapshot* snapshot,
                                                           AimsVstHostParameterSnapshotEntry* parameterEntries,
                                                           int parameterEntryCapacity,
                                                           char* errorBuffer,
                                                           int errorBufferBytes);

AIMS_VST_HOST_API int aims_vst_host_get_audio_engine_track_parameter_snapshot(void* handle,
                                                                              int trackIndex,
                                                                              AimsVstHostParameterSnapshot* snapshot,
                                                                              AimsVstHostParameterSnapshotEntry* parameterEntries,
                                                                              int parameterEntryCapacity,
                                                                              char* errorBuffer,
                                                                              int errorBufferBytes);

AIMS_VST_HOST_API int aims_vst_host_get_plugin_snapshot(void* handle,
                                                        AimsVstHostPluginSnapshot* snapshot,
                                                        char* errorBuffer,
                                                        int errorBufferBytes);

AIMS_VST_HOST_API int aims_vst_host_get_audio_device_snapshot(void* handle,
                                                              AimsVstHostAudioDeviceSnapshot* snapshot,
                                                              AimsVstHostStringEntry* availableDeviceTypes,
                                                              int availableDeviceTypeCapacity,
                                                              AimsVstHostStringEntry* availableOutputDevices,
                                                              int availableOutputDeviceCapacity,
                                                              double* availableSampleRates,
                                                              int availableSampleRateCapacity,
                                                              int* availableBufferSizes,
                                                              int availableBufferSizeCapacity,
                                                              char* errorBuffer,
                                                              int errorBufferBytes);

AIMS_VST_HOST_API void aims_vst_host_set_editor_state_callback(void* handle,
                                                               void (*callback)(int isOpen, void* userData),
                                                               void* userData);

AIMS_VST_HOST_API void aims_vst_host_destroy(void* handle);

AIMS_VST_HOST_API void* aims_vst_host_create_ex(const char* pluginPath,
                                                int restoreLastPluginOnStartup,
                                                int openEditor,
                                                double sampleRate,
                                                int bufferSize,
                                                const char* audioDeviceType,
                                                const char* audioOutputDeviceName,
                                                int bridgeModeEnabled,
                                                char* errorBuffer,
                                                int errorBufferBytes)
{
    try
    {
        auto instance = std::make_unique<LibraryHostInstance>(juce::String::fromUTF8(pluginPath != nullptr ? pluginPath : ""),
                                                              restoreLastPluginOnStartup != 0,
                                                              openEditor != 0,
                                                              sampleRate,
                                                              bufferSize,
                                                              juce::String::fromUTF8(audioDeviceType != nullptr ? audioDeviceType : ""),
                                                              juce::String::fromUTF8(audioOutputDeviceName != nullptr ? audioOutputDeviceName : ""),
                                                              bridgeModeEnabled != 0);
        copyUtf8ToBuffer("", errorBuffer, errorBufferBytes);
        return instance.release();
    }
    catch (const std::exception& exc)
    {
        copyUtf8ToBuffer(juce::String(exc.what()), errorBuffer, errorBufferBytes);
    }
    catch (...)
    {
        copyUtf8ToBuffer("Unknown error creating in-process VST host", errorBuffer, errorBufferBytes);
    }
    return nullptr;
}

AIMS_VST_HOST_API void* aims_vst_host_create(const char* pluginPath,
                                             int restoreLastPluginOnStartup,
                                             int openEditor,
                                             double sampleRate,
                                             int bufferSize,
                                             const char* audioDeviceType,
                                             const char* audioOutputDeviceName,
                                             char* errorBuffer,
                                             int errorBufferBytes)
{
    return aims_vst_host_create_ex(pluginPath,
                                   restoreLastPluginOnStartup,
                                   openEditor,
                                   sampleRate,
                                   bufferSize,
                                   audioDeviceType,
                                   audioOutputDeviceName,
                                   0,
                                   errorBuffer,
                                   errorBufferBytes);
}

AIMS_VST_HOST_API int aims_vst_host_command(void* handle,
                                            const char* requestLine,
                                            char* responseBuffer,
                                            int responseBufferBytes)
{
    auto* instance = static_cast<LibraryHostInstance*>(handle);
    if (instance == nullptr)
    {
        copyUtf8ToBuffer(juce::JSON::toString(makeResponse(false, "Invalid host handle"), true), responseBuffer, responseBufferBytes);
        return 0;
    }
    const auto response = instance->command(juce::String::fromUTF8(requestLine != nullptr ? requestLine : ""));
    copyUtf8ToBuffer(response, responseBuffer, responseBufferBytes);
    return 1;
}

AIMS_VST_HOST_API int aims_vst_host_load_plugin(void* handle,
                                                const char* pluginPath,
                                                char* errorBuffer,
                                                int errorBufferBytes)
{
    auto* instance = static_cast<LibraryHostInstance*>(handle);
    if (instance == nullptr)
    {
        copyUtf8ToBuffer("Invalid host handle", errorBuffer, errorBufferBytes);
        return 0;
    }

    try
    {
        const auto result = instance->loadPlugin(juce::String::fromUTF8(pluginPath != nullptr ? pluginPath : ""));
        copyUtf8ToBuffer(result.getErrorMessage(), errorBuffer, errorBufferBytes);
        return result.wasOk() ? 1 : 0;
    }
    catch (const std::exception& exc)
    {
        copyUtf8ToBuffer(juce::String(exc.what()), errorBuffer, errorBufferBytes);
    }
    catch (...)
    {
        copyUtf8ToBuffer("Unknown error loading plugin in in-process VST host", errorBuffer, errorBufferBytes);
    }

    return 0;
}

AIMS_VST_HOST_API int aims_vst_host_load_plugin_state(void* handle,
                                                      const char* statePath,
                                                      char* errorBuffer,
                                                      int errorBufferBytes)
{
    auto* instance = static_cast<LibraryHostInstance*>(handle);
    if (instance == nullptr)
    {
        copyUtf8ToBuffer("Invalid host handle", errorBuffer, errorBufferBytes);
        return 0;
    }

    try
    {
        const auto result = instance->loadPluginState(juce::String::fromUTF8(statePath != nullptr ? statePath : ""));
        copyUtf8ToBuffer(result.getErrorMessage(), errorBuffer, errorBufferBytes);
        return result.wasOk() ? 1 : 0;
    }
    catch (const std::exception& exc)
    {
        copyUtf8ToBuffer(juce::String(exc.what()), errorBuffer, errorBufferBytes);
    }
    catch (...)
    {
        copyUtf8ToBuffer("Unknown error loading plugin state in in-process VST host", errorBuffer, errorBufferBytes);
    }

    return 0;
}

AIMS_VST_HOST_API int aims_vst_host_save_plugin_state(void* handle,
                                                      const char* statePath,
                                                      char* errorBuffer,
                                                      int errorBufferBytes)
{
    auto* instance = static_cast<LibraryHostInstance*>(handle);
    if (instance == nullptr)
    {
        copyUtf8ToBuffer("Invalid host handle", errorBuffer, errorBufferBytes);
        return 0;
    }

    try
    {
        const auto result = instance->savePluginState(juce::String::fromUTF8(statePath != nullptr ? statePath : ""));
        copyUtf8ToBuffer(result.getErrorMessage(), errorBuffer, errorBufferBytes);
        return result.wasOk() ? 1 : 0;
    }
    catch (const std::exception& exc)
    {
        copyUtf8ToBuffer(juce::String(exc.what()), errorBuffer, errorBufferBytes);
    }
    catch (...)
    {
        copyUtf8ToBuffer("Unknown error saving plugin state in in-process VST host", errorBuffer, errorBufferBytes);
    }

    return 0;
}

AIMS_VST_HOST_API mutagen::analysis::MixFeed* aims_vst_host_mix_analyser(void* handle)
{
    return handle ? static_cast<LibraryHostInstance*>(handle)->mixAnalyser() : nullptr;
}

AIMS_VST_HOST_API mutagen::VelocityPreview* aims_vst_host_velocity_preview(void* handle)
{
    return handle ? static_cast<LibraryHostInstance*>(handle)->notePreview() : nullptr;
}

AIMS_VST_HOST_API int aims_vst_host_collect_insert_edits(void* handle, void* changes, int detach)
{
    return handle && changes && static_cast<LibraryHostInstance*>(handle)->collectInsertEdits(
        *static_cast<juce::Array<juce::var>*>(changes), detach != 0) ? 1 : 0;
}

AIMS_VST_HOST_API int aims_vst_host_set_project_mix(void* handle, const float* rows, int count)
{
    try { return handle && static_cast<LibraryHostInstance*>(handle)->setProjectMix(rows, count); }
    catch (...) { return 0; }
}

AIMS_VST_HOST_API int aims_vst_host_set_project_mix_v2(void* handle, const float* rows, int count, float master)
{
    try { return handle && static_cast<LibraryHostInstance*>(handle)->setProjectMix(rows, count, master); }
    catch (...) { return 0; }
}

AIMS_VST_HOST_API int aims_vst_host_edit_inserts(void* handle, int index, int count, const juce::var* chain, int bypass)
{
    try { return handle && chain && static_cast<LibraryHostInstance*>(handle)->editInserts(index,count,*chain,bypass!=0); }
    catch (...) { return 0; }
}

AIMS_VST_HOST_API int aims_vst_host_set_master_settings(void* handle, const aims::StudioMasterSettings* settings, int count)
{
    try { return handle && settings && static_cast<LibraryHostInstance*>(handle)->setMasterSettings(*settings, count); }
    catch (...) { return 0; }
}

AIMS_VST_HOST_API int aims_vst_host_render_bridge_block(void* handle, float* left, float* right, int frames)
{
    try { return handle != nullptr && static_cast<LibraryHostInstance*>(handle)->renderBridgeBlock(left, right, frames); }
    catch (...) { return 0; }
}

AIMS_VST_HOST_API int aims_vst_host_track_expression(void* handle, int track, int channel, int control, int value)
{
    try { return handle && static_cast<LibraryHostInstance*>(handle)->expression(track, channel, control, value); }
    catch (...) { return 0; }
}

AIMS_VST_HOST_API int aims_vst_host_capture_instrument(void* handle, int trackIndex, void* context,
                                                     void (*receive)(void*, const void*, size_t))
{
    if (handle == nullptr || receive == nullptr)
        return 0;
    try
    {
        juce::MemoryBlock state;
        if (!static_cast<LibraryHostInstance*>(handle)->captureInstrumentState(trackIndex, state))
            return 0;
        receive(context, state.getData(), state.getSize());
        return 1;
    }
    catch (...) { return 0; }
}

AIMS_VST_HOST_API int aims_vst_host_save_audio_engine_track_plugin_state(void* handle,
                                                                         int trackIndex,
                                                                         const char* statePath,
                                                                         char* errorBuffer,
                                                                         int errorBufferBytes)
{
    auto* instance = static_cast<LibraryHostInstance*>(handle);
    if (instance == nullptr)
    {
        copyUtf8ToBuffer("Invalid host handle", errorBuffer, errorBufferBytes);
        return 0;
    }

    try
    {
        const auto result = instance->saveAudioEngineTrackPluginState(trackIndex, juce::String::fromUTF8(statePath));
        copyUtf8ToBuffer(result.getErrorMessage(), errorBuffer, errorBufferBytes);
        return result.wasOk() ? 1 : 0;
    }
    catch (const std::exception& exc)
    {
        copyUtf8ToBuffer(juce::String(exc.what()), errorBuffer, errorBufferBytes);
    }
    catch (...)
    {
        copyUtf8ToBuffer("Unknown error saving live audio engine track state in in-process VST host",
                         errorBuffer,
                         errorBufferBytes);
    }

    return 0;
}

AIMS_VST_HOST_API int aims_vst_host_open_editor(void* handle,
                                                char* errorBuffer,
                                                int errorBufferBytes)
{
    auto* instance = static_cast<LibraryHostInstance*>(handle);
    if (instance == nullptr)
    {
        copyUtf8ToBuffer("Invalid host handle", errorBuffer, errorBufferBytes);
        return 0;
    }

    try
    {
        const auto result = instance->openEditor();
        copyUtf8ToBuffer(result.getErrorMessage(), errorBuffer, errorBufferBytes);
        return result.wasOk() ? 1 : 0;
    }
    catch (const std::exception& exc)
    {
        copyUtf8ToBuffer(juce::String(exc.what()), errorBuffer, errorBufferBytes);
    }
    catch (...)
    {
        copyUtf8ToBuffer("Unknown error opening plugin editor in in-process VST host", errorBuffer, errorBufferBytes);
    }

    return 0;
}

AIMS_VST_HOST_API int aims_vst_host_close_editor(void* handle,
                                                 char* errorBuffer,
                                                 int errorBufferBytes)
{
    auto* instance = static_cast<LibraryHostInstance*>(handle);
    if (instance == nullptr)
    {
        copyUtf8ToBuffer("Invalid host handle", errorBuffer, errorBufferBytes);
        return 0;
    }

    try
    {
        const auto result = instance->closeEditor();
        copyUtf8ToBuffer(result.getErrorMessage(), errorBuffer, errorBufferBytes);
        return result.wasOk() ? 1 : 0;
    }
    catch (const std::exception& exc)
    {
        copyUtf8ToBuffer(juce::String(exc.what()), errorBuffer, errorBufferBytes);
    }
    catch (...)
    {
        copyUtf8ToBuffer("Unknown error closing plugin editor in in-process VST host", errorBuffer, errorBufferBytes);
    }

    return 0;
}

AIMS_VST_HOST_API int aims_vst_host_open_audio_engine_track_editor(void* handle,
                                                                   int trackIndex,
                                                                   char* errorBuffer,
                                                                   int errorBufferBytes)
{
    auto* instance = static_cast<LibraryHostInstance*>(handle);
    if (instance == nullptr)
    {
        copyUtf8ToBuffer("Invalid host handle", errorBuffer, errorBufferBytes);
        return 0;
    }

    try
    {
        const auto result = instance->openAudioEngineTrackEditor(trackIndex);
        copyUtf8ToBuffer(result.getErrorMessage(), errorBuffer, errorBufferBytes);
        return result.wasOk() ? 1 : 0;
    }
    catch (const std::exception& exc)
    {
        copyUtf8ToBuffer(juce::String(exc.what()), errorBuffer, errorBufferBytes);
    }
    catch (...)
    {
        copyUtf8ToBuffer("Unknown error opening live audio engine track editor in in-process VST host",
                         errorBuffer,
                         errorBufferBytes);
    }

    return 0;
}

AIMS_VST_HOST_API int aims_vst_host_close_audio_engine_track_editor(void* handle,
                                                                    int trackIndex,
                                                                    char* errorBuffer,
                                                                    int errorBufferBytes)
{
    auto* instance = static_cast<LibraryHostInstance*>(handle);
    if (instance == nullptr)
    {
        copyUtf8ToBuffer("Invalid host handle", errorBuffer, errorBufferBytes);
        return 0;
    }

    try
    {
        const auto result = instance->closeAudioEngineTrackEditor(trackIndex);
        copyUtf8ToBuffer(result.getErrorMessage(), errorBuffer, errorBufferBytes);
        return result.wasOk() ? 1 : 0;
    }
    catch (const std::exception& exc)
    {
        copyUtf8ToBuffer(juce::String(exc.what()), errorBuffer, errorBufferBytes);
    }
    catch (...)
    {
        copyUtf8ToBuffer("Unknown error closing live audio engine track editor in in-process VST host",
                         errorBuffer,
                         errorBufferBytes);
    }

    return 0;
}

AIMS_VST_HOST_API int aims_vst_host_get_audio_engine_track_editor_state(void* handle,
                                                                        int trackIndex,
                                                                        int* isOpen,
                                                                        char* errorBuffer,
                                                                        int errorBufferBytes)
{
    auto* instance = static_cast<LibraryHostInstance*>(handle);
    if (instance == nullptr)
    {
        copyUtf8ToBuffer("Invalid host handle", errorBuffer, errorBufferBytes);
        return 0;
    }

    try
    {
        bool open = false;
        const auto result = instance->queryAudioEngineTrackEditorOpen(trackIndex, open);
        if (isOpen != nullptr)
            *isOpen = open ? 1 : 0;
        copyUtf8ToBuffer(result.getErrorMessage(), errorBuffer, errorBufferBytes);
        return result.wasOk() ? 1 : 0;
    }
    catch (const std::exception& exc)
    {
        copyUtf8ToBuffer(juce::String(exc.what()), errorBuffer, errorBufferBytes);
    }
    catch (...)
    {
        copyUtf8ToBuffer("Unknown error querying live audio engine track editor state in in-process VST host",
                         errorBuffer,
                         errorBufferBytes);
    }

    return 0;
}

AIMS_VST_HOST_API int aims_vst_host_note_on(void* handle,
                                            int note,
                                            int channel,
                                            float velocity,
                                            char* errorBuffer,
                                            int errorBufferBytes)
{
    auto* instance = static_cast<LibraryHostInstance*>(handle);
    if (instance == nullptr)
    {
        copyUtf8ToBuffer("Invalid host handle", errorBuffer, errorBufferBytes);
        return 0;
    }

    try
    {
        const auto result = instance->noteOn(note, channel, velocity);
        copyUtf8ToBuffer(result.getErrorMessage(), errorBuffer, errorBufferBytes);
        return result.wasOk() ? 1 : 0;
    }
    catch (const std::exception& exc)
    {
        copyUtf8ToBuffer(juce::String(exc.what()), errorBuffer, errorBufferBytes);
    }
    catch (...)
    {
        copyUtf8ToBuffer("Unknown error sending note-on to in-process VST host", errorBuffer, errorBufferBytes);
    }

    return 0;
}

AIMS_VST_HOST_API int aims_vst_host_note_off(void* handle,
                                             int note,
                                             int channel,
                                             float velocity,
                                             char* errorBuffer,
                                             int errorBufferBytes)
{
    auto* instance = static_cast<LibraryHostInstance*>(handle);
    if (instance == nullptr)
    {
        copyUtf8ToBuffer("Invalid host handle", errorBuffer, errorBufferBytes);
        return 0;
    }

    try
    {
        const auto result = instance->noteOff(note, channel, velocity);
        copyUtf8ToBuffer(result.getErrorMessage(), errorBuffer, errorBufferBytes);
        return result.wasOk() ? 1 : 0;
    }
    catch (const std::exception& exc)
    {
        copyUtf8ToBuffer(juce::String(exc.what()), errorBuffer, errorBufferBytes);
    }
    catch (...)
    {
        copyUtf8ToBuffer("Unknown error sending note-off to in-process VST host", errorBuffer, errorBufferBytes);
    }

    return 0;
}

AIMS_VST_HOST_API int aims_vst_host_all_notes_off(void* handle,
                                                  int channel,
                                                  char* errorBuffer,
                                                  int errorBufferBytes)
{
    auto* instance = static_cast<LibraryHostInstance*>(handle);
    if (instance == nullptr)
    {
        copyUtf8ToBuffer("Invalid host handle", errorBuffer, errorBufferBytes);
        return 0;
    }

    try
    {
        const auto result = instance->allNotesOff(channel);
        copyUtf8ToBuffer(result.getErrorMessage(), errorBuffer, errorBufferBytes);
        return result.wasOk() ? 1 : 0;
    }
    catch (const std::exception& exc)
    {
        copyUtf8ToBuffer(juce::String(exc.what()), errorBuffer, errorBufferBytes);
    }
    catch (...)
    {
        copyUtf8ToBuffer("Unknown error sending all-notes-off to in-process VST host", errorBuffer, errorBufferBytes);
    }

    return 0;
}

AIMS_VST_HOST_API int aims_vst_host_audio_engine_track_note_on(void* handle,
                                                               int trackIndex,
                                                               int note,
                                                               int channel,
                                                               float velocity,
                                                               char* errorBuffer,
                                                               int errorBufferBytes)
{
    auto* instance = static_cast<LibraryHostInstance*>(handle);
    if (instance == nullptr)
    {
        copyUtf8ToBuffer("Invalid host handle", errorBuffer, errorBufferBytes);
        return 0;
    }

    try
    {
        const auto result = instance->noteOnAudioEngineTrack(trackIndex, note, channel, velocity);
        copyUtf8ToBuffer(result.getErrorMessage(), errorBuffer, errorBufferBytes);
        return result.wasOk() ? 1 : 0;
    }
    catch (const std::exception& exc)
    {
        copyUtf8ToBuffer(juce::String(exc.what()), errorBuffer, errorBufferBytes);
    }
    catch (...)
    {
        copyUtf8ToBuffer("Unknown error sending note-on to live audio engine track in in-process VST host",
                         errorBuffer,
                         errorBufferBytes);
    }

    return 0;
}

AIMS_VST_HOST_API int aims_vst_host_audio_engine_track_note_off(void* handle,
                                                                int trackIndex,
                                                                int note,
                                                                int channel,
                                                                float velocity,
                                                                char* errorBuffer,
                                                                int errorBufferBytes)
{
    auto* instance = static_cast<LibraryHostInstance*>(handle);
    if (instance == nullptr)
    {
        copyUtf8ToBuffer("Invalid host handle", errorBuffer, errorBufferBytes);
        return 0;
    }

    try
    {
        const auto result = instance->noteOffAudioEngineTrack(trackIndex, note, channel, velocity);
        copyUtf8ToBuffer(result.getErrorMessage(), errorBuffer, errorBufferBytes);
        return result.wasOk() ? 1 : 0;
    }
    catch (const std::exception& exc)
    {
        copyUtf8ToBuffer(juce::String(exc.what()), errorBuffer, errorBufferBytes);
    }
    catch (...)
    {
        copyUtf8ToBuffer("Unknown error sending note-off to live audio engine track in in-process VST host",
                         errorBuffer,
                         errorBufferBytes);
    }

    return 0;
}

AIMS_VST_HOST_API int aims_vst_host_audio_engine_track_all_notes_off(void* handle,
                                                                     int trackIndex,
                                                                     int channel,
                                                                     char* errorBuffer,
                                                                     int errorBufferBytes)
{
    auto* instance = static_cast<LibraryHostInstance*>(handle);
    if (instance == nullptr)
    {
        copyUtf8ToBuffer("Invalid host handle", errorBuffer, errorBufferBytes);
        return 0;
    }

    try
    {
        const auto result = instance->allNotesOffAudioEngineTrack(trackIndex, channel);
        copyUtf8ToBuffer(result.getErrorMessage(), errorBuffer, errorBufferBytes);
        return result.wasOk() ? 1 : 0;
    }
    catch (const std::exception& exc)
    {
        copyUtf8ToBuffer(juce::String(exc.what()), errorBuffer, errorBufferBytes);
    }
    catch (...)
    {
        copyUtf8ToBuffer("Unknown error sending all-notes-off to live audio engine track in in-process VST host",
                         errorBuffer,
                         errorBufferBytes);
    }

    return 0;
}

AIMS_VST_HOST_API int aims_vst_host_set_audio_engine_state_json(void* handle,
                                                                const char* tracksJson,
                                                                double bpm,
                                                                int ticksPerBeat,
                                                                int loopEnabled,
                                                                int64_t loopStartTick,
                                                                int64_t loopEndTick,
                                                                int metronomeEnabled,
                                                                int preserveTransport,
                                                                char* errorBuffer,
                                                                int errorBufferBytes)
{
    auto* instance = static_cast<LibraryHostInstance*>(handle);
    if (instance == nullptr)
    {
        copyUtf8ToBuffer("Invalid host handle", errorBuffer, errorBufferBytes);
        return 0;
    }

    try
    {
        const auto result = instance->setAudioEngineState(juce::String::fromUTF8(tracksJson != nullptr ? tracksJson : ""),
                                                          bpm,
                                                          ticksPerBeat,
                                                          loopEnabled != 0,
                                                          loopStartTick,
                                                          loopEndTick,
                                                          metronomeEnabled != 0,
                                                          preserveTransport != 0);
        copyUtf8ToBuffer(result.getErrorMessage(), errorBuffer, errorBufferBytes);
        return result.wasOk() ? 1 : 0;
    }
    catch (const std::exception& exc)
    {
        copyUtf8ToBuffer(juce::String(exc.what()), errorBuffer, errorBufferBytes);
    }
    catch (...)
    {
        copyUtf8ToBuffer("Unknown error configuring live audio engine state in in-process VST host",
                         errorBuffer,
                         errorBufferBytes);
    }

    return 0;
}

AIMS_VST_HOST_API void aims_vst_host_timing(void* handle, const PerformanceMap* map)
{
    if (handle && map) static_cast<LibraryHostInstance*>(handle)->setTiming(*map);
}

AIMS_VST_HOST_API int aims_vst_host_audio_engine_master_latency(void* handle)
{
    try { return handle ? static_cast<LibraryHostInstance*>(handle)->masterLatencySamples() : 0; }
    catch (...) { return 0; }
}

AIMS_VST_HOST_API int aims_vst_host_set_audio_engine_transport(void* handle,
                                                               double bpm,
                                                               int ticksPerBeat,
                                                               int loopEnabled,
                                                               int64_t loopStartTick,
                                                               int64_t loopEndTick,
                                                               int metronomeEnabled,
                                                               char* errorBuffer,
                                                               int errorBufferBytes)
{
    auto* instance = static_cast<LibraryHostInstance*>(handle);
    if (instance == nullptr)
    {
        copyUtf8ToBuffer("Invalid host handle", errorBuffer, errorBufferBytes);
        return 0;
    }

    try
    {
        const auto result = instance->updateAudioEngineTransport(bpm,
                                                                 ticksPerBeat,
                                                                 loopEnabled != 0,
                                                                 loopStartTick,
                                                                 loopEndTick,
                                                                 metronomeEnabled != 0);
        copyUtf8ToBuffer(result.getErrorMessage(), errorBuffer, errorBufferBytes);
        return result.wasOk() ? 1 : 0;
    }
    catch (const std::exception& exc)
    {
        copyUtf8ToBuffer(juce::String(exc.what()), errorBuffer, errorBufferBytes);
    }
    catch (...)
    {
        copyUtf8ToBuffer("Unknown error updating live audio engine transport in in-process VST host",
                         errorBuffer,
                         errorBufferBytes);
    }

    return 0;
}

AIMS_VST_HOST_API int aims_vst_host_set_audio_engine_track_parameters(void* handle,
                                                                      int trackIndex,
                                                                      const AimsVstHostParameterSnapshotEntry* parameterEntries,
                                                                      int parameterCount,
                                                                      const char* parameterSignature,
                                                                      char* errorBuffer,
                                                                      int errorBufferBytes)
{
    auto* instance = static_cast<LibraryHostInstance*>(handle);
    if (instance == nullptr)
    {
        copyUtf8ToBuffer("Invalid host handle", errorBuffer, errorBufferBytes);
        return 0;
    }

    try
    {
        const auto result = instance->setAudioEngineTrackParameters(trackIndex,
                                                                    parameterEntries,
                                                                    parameterCount,
                                                                    juce::String::fromUTF8(parameterSignature != nullptr ? parameterSignature : ""));
        copyUtf8ToBuffer(result.getErrorMessage(), errorBuffer, errorBufferBytes);
        return result.wasOk() ? 1 : 0;
    }
    catch (const std::exception& exc)
    {
        copyUtf8ToBuffer(juce::String(exc.what()), errorBuffer, errorBufferBytes);
    }
    catch (...)
    {
        copyUtf8ToBuffer("Unknown error queueing live audio engine track parameters in in-process VST host",
                         errorBuffer,
                         errorBufferBytes);
    }

    return 0;
}

AIMS_VST_HOST_API int aims_vst_host_set_audio_engine_track_notes(void* handle,
                                                                 int trackIndex,
                                                                 const AimsVstHostTrackNoteEntry* noteEntries,
                                                                 int noteCount,
                                                                 const AimsVstHostTrackControllerEventEntry* controllerEntries,
                                                                 int controllerCount,
                                                                 int* appliedNoteCount,
                                                                 char* errorBuffer,
                                                                 int errorBufferBytes)
{
    auto* instance = static_cast<LibraryHostInstance*>(handle);
    if (instance == nullptr)
    {
        copyUtf8ToBuffer("Invalid host handle", errorBuffer, errorBufferBytes);
        return 0;
    }

    try
    {
        const auto result = instance->setAudioEngineTrackNotes(trackIndex,
                                                               noteEntries,
                                                               noteCount,
                                                               controllerEntries,
                                                               controllerCount,
                                                               appliedNoteCount);
        copyUtf8ToBuffer(result.getErrorMessage(), errorBuffer, errorBufferBytes);
        return result.wasOk() ? 1 : 0;
    }
    catch (const std::exception& exc)
    {
        copyUtf8ToBuffer(juce::String(exc.what()), errorBuffer, errorBufferBytes);
    }
    catch (...)
    {
        copyUtf8ToBuffer("Unknown error updating live audio engine track notes in in-process VST host",
                         errorBuffer,
                         errorBufferBytes);
    }

    return 0;
}

AIMS_VST_HOST_API int aims_vst_host_set_audio_engine_track_mix_state(void* handle,
                                                                     int trackIndex,
                                                                     float volume,
                                                                     float outputGainDb,
                                                                     float pan,
                                                                     int audible,
                                                                     char* errorBuffer,
                                                                     int errorBufferBytes)
{
    auto* instance = static_cast<LibraryHostInstance*>(handle);
    if (instance == nullptr)
    {
        copyUtf8ToBuffer("Invalid host handle", errorBuffer, errorBufferBytes);
        return 0;
    }

    try
    {
        const auto result = instance->setAudioEngineTrackMixState(trackIndex,
                                                                  volume,
                                                                  outputGainDb,
                                                                  pan,
                                                                  audible != 0);
        copyUtf8ToBuffer(result.getErrorMessage(), errorBuffer, errorBufferBytes);
        return result.wasOk() ? 1 : 0;
    }
    catch (const std::exception& exc)
    {
        copyUtf8ToBuffer(juce::String(exc.what()), errorBuffer, errorBufferBytes);
    }
    catch (...)
    {
        copyUtf8ToBuffer("Unknown error updating live audio engine track mix in in-process VST host",
                         errorBuffer,
                         errorBufferBytes);
    }

    return 0;
}

AIMS_VST_HOST_API int aims_vst_host_start_audio_engine(void* handle,
                                                       int64_t startTick,
                                                       char* errorBuffer,
                                                       int errorBufferBytes)
{
    auto* instance = static_cast<LibraryHostInstance*>(handle);
    if (instance == nullptr)
    {
        copyUtf8ToBuffer("Invalid host handle", errorBuffer, errorBufferBytes);
        return 0;
    }

    try
    {
        const auto result = instance->startAudioEngine(startTick);
        copyUtf8ToBuffer(result.getErrorMessage(), errorBuffer, errorBufferBytes);
        return result.wasOk() ? 1 : 0;
    }
    catch (const std::exception& exc)
    {
        copyUtf8ToBuffer(juce::String(exc.what()), errorBuffer, errorBufferBytes);
    }
    catch (...)
    {
        copyUtf8ToBuffer("Unknown error starting live audio engine in in-process VST host",
                         errorBuffer,
                         errorBufferBytes);
    }

    return 0;
}

AIMS_VST_HOST_API int aims_vst_host_stop_audio_engine(void* handle,
                                                      int allowTail,
                                                      char* errorBuffer,
                                                      int errorBufferBytes)
{
    auto* instance = static_cast<LibraryHostInstance*>(handle);
    if (instance == nullptr)
    {
        copyUtf8ToBuffer("Invalid host handle", errorBuffer, errorBufferBytes);
        return 0;
    }

    try
    {
        const auto result = instance->stopAudioEngine(allowTail != 0);
        copyUtf8ToBuffer(result.getErrorMessage(), errorBuffer, errorBufferBytes);
        return result.wasOk() ? 1 : 0;
    }
    catch (const std::exception& exc)
    {
        copyUtf8ToBuffer(juce::String(exc.what()), errorBuffer, errorBufferBytes);
    }
    catch (...)
    {
        copyUtf8ToBuffer("Unknown error stopping live audio engine in in-process VST host",
                         errorBuffer,
                         errorBufferBytes);
    }

    return 0;
}

AIMS_VST_HOST_API int aims_vst_host_configure_audio_device(void* handle,
                                                           const char* audioDeviceType,
                                                           const char* audioDeviceName,
                                                           double sampleRate,
                                                           int bufferSize,
                                                           char* errorBuffer,
                                                           int errorBufferBytes)
{
    auto* instance = static_cast<LibraryHostInstance*>(handle);
    if (instance == nullptr)
    {
        copyUtf8ToBuffer("Invalid host handle", errorBuffer, errorBufferBytes);
        return 0;
    }

    try
    {
        const auto result = instance->configureAudioDevice(juce::String::fromUTF8(audioDeviceType != nullptr ? audioDeviceType : ""),
                                                           juce::String::fromUTF8(audioDeviceName != nullptr ? audioDeviceName : ""),
                                                           sampleRate,
                                                           bufferSize);
        copyUtf8ToBuffer(result.getErrorMessage(), errorBuffer, errorBufferBytes);
        return result.wasOk() ? 1 : 0;
    }
    catch (const std::exception& exc)
    {
        copyUtf8ToBuffer(juce::String(exc.what()), errorBuffer, errorBufferBytes);
    }
    catch (...)
    {
        copyUtf8ToBuffer("Unknown error configuring audio device in in-process VST host",
                         errorBuffer,
                         errorBufferBytes);
    }

    return 0;
}

AIMS_VST_HOST_API int aims_vst_host_get_transport_snapshot(void* handle,
                                                           AimsVstHostTransportSnapshot* snapshot,
                                                           float* trackPeakLevels,
                                                           int trackPeakLevelCapacity,
                                                           char* errorBuffer,
                                                           int errorBufferBytes)
{
    auto* instance = static_cast<LibraryHostInstance*>(handle);
    if (instance == nullptr || snapshot == nullptr)
    {
        copyUtf8ToBuffer("Invalid host snapshot request", errorBuffer, errorBufferBytes);
        return 0;
    }

    try
    {
        const auto result = instance->getTransportSnapshot(*snapshot, trackPeakLevels, trackPeakLevelCapacity);
        copyUtf8ToBuffer(result.getErrorMessage(), errorBuffer, errorBufferBytes);
        return result.wasOk() ? 1 : 0;
    }
    catch (const std::exception& exc)
    {
        copyUtf8ToBuffer(juce::String(exc.what()), errorBuffer, errorBufferBytes);
    }
    catch (...)
    {
        copyUtf8ToBuffer("Unknown error getting in-process VST host transport snapshot", errorBuffer, errorBufferBytes);
    }

    return 0;
}

AIMS_VST_HOST_API int aims_vst_host_get_parameter_snapshot(void* handle,
                                                           AimsVstHostParameterSnapshot* snapshot,
                                                           AimsVstHostParameterSnapshotEntry* parameterEntries,
                                                           int parameterEntryCapacity,
                                                           char* errorBuffer,
                                                           int errorBufferBytes)
{
    auto* instance = static_cast<LibraryHostInstance*>(handle);
    if (instance == nullptr || snapshot == nullptr)
    {
        copyUtf8ToBuffer("Invalid host parameter snapshot request", errorBuffer, errorBufferBytes);
        return 0;
    }

    try
    {
        const auto result = instance->getParameterSnapshot(*snapshot, parameterEntries, parameterEntryCapacity);
        copyUtf8ToBuffer(result.getErrorMessage(), errorBuffer, errorBufferBytes);
        return result.wasOk() ? 1 : 0;
    }
    catch (const std::exception& exc)
    {
        copyUtf8ToBuffer(juce::String(exc.what()), errorBuffer, errorBufferBytes);
    }
    catch (...)
    {
        copyUtf8ToBuffer("Unknown error getting in-process VST host parameter snapshot", errorBuffer, errorBufferBytes);
    }

    return 0;
}

AIMS_VST_HOST_API int aims_vst_host_get_audio_engine_track_parameter_snapshot(void* handle,
                                                                              int trackIndex,
                                                                              AimsVstHostParameterSnapshot* snapshot,
                                                                              AimsVstHostParameterSnapshotEntry* parameterEntries,
                                                                              int parameterEntryCapacity,
                                                                              char* errorBuffer,
                                                                              int errorBufferBytes)
{
    auto* instance = static_cast<LibraryHostInstance*>(handle);
    if (instance == nullptr || snapshot == nullptr)
    {
        copyUtf8ToBuffer("Invalid host handle", errorBuffer, errorBufferBytes);
        return 0;
    }

    try
    {
        const auto result = instance->getAudioEngineTrackParameterSnapshot(trackIndex,
                                                                           *snapshot,
                                                                           parameterEntries,
                                                                           parameterEntryCapacity);
        copyUtf8ToBuffer(result.getErrorMessage(), errorBuffer, errorBufferBytes);
        return result.wasOk() ? 1 : 0;
    }
    catch (const std::exception& exc)
    {
        copyUtf8ToBuffer(juce::String(exc.what()), errorBuffer, errorBufferBytes);
    }
    catch (...)
    {
        copyUtf8ToBuffer("Unknown error querying live audio engine track parameter snapshot in in-process VST host",
                         errorBuffer,
                         errorBufferBytes);
    }

    return 0;
}

AIMS_VST_HOST_API int aims_vst_host_get_plugin_snapshot(void* handle,
                                                        AimsVstHostPluginSnapshot* snapshot,
                                                        char* errorBuffer,
                                                        int errorBufferBytes)
{
    auto* instance = static_cast<LibraryHostInstance*>(handle);
    if (instance == nullptr || snapshot == nullptr)
    {
        copyUtf8ToBuffer("Invalid host plugin snapshot request", errorBuffer, errorBufferBytes);
        return 0;
    }

    try
    {
        const auto result = instance->getPluginSnapshot(*snapshot);
        copyUtf8ToBuffer(result.getErrorMessage(), errorBuffer, errorBufferBytes);
        return result.wasOk() ? 1 : 0;
    }
    catch (const std::exception& exc)
    {
        copyUtf8ToBuffer(juce::String(exc.what()), errorBuffer, errorBufferBytes);
    }
    catch (...)
    {
        copyUtf8ToBuffer("Unknown error getting in-process VST host plugin snapshot", errorBuffer, errorBufferBytes);
    }

    return 0;
}

AIMS_VST_HOST_API int aims_vst_host_get_audio_device_snapshot(void* handle,
                                                              AimsVstHostAudioDeviceSnapshot* snapshot,
                                                              AimsVstHostStringEntry* availableDeviceTypes,
                                                              int availableDeviceTypeCapacity,
                                                              AimsVstHostStringEntry* availableOutputDevices,
                                                              int availableOutputDeviceCapacity,
                                                              double* availableSampleRates,
                                                              int availableSampleRateCapacity,
                                                              int* availableBufferSizes,
                                                              int availableBufferSizeCapacity,
                                                              char* errorBuffer,
                                                              int errorBufferBytes)
{
    auto* instance = static_cast<LibraryHostInstance*>(handle);
    if (instance == nullptr || snapshot == nullptr)
    {
        copyUtf8ToBuffer("Invalid host audio snapshot request", errorBuffer, errorBufferBytes);
        return 0;
    }

    try
    {
        const auto result = instance->getAudioDeviceSnapshot(*snapshot,
                                                             availableDeviceTypes,
                                                             availableDeviceTypeCapacity,
                                                             availableOutputDevices,
                                                             availableOutputDeviceCapacity,
                                                             availableSampleRates,
                                                             availableSampleRateCapacity,
                                                             availableBufferSizes,
                                                             availableBufferSizeCapacity);
        copyUtf8ToBuffer(result.getErrorMessage(), errorBuffer, errorBufferBytes);
        return result.wasOk() ? 1 : 0;
    }
    catch (const std::exception& exc)
    {
        copyUtf8ToBuffer(juce::String(exc.what()), errorBuffer, errorBufferBytes);
    }
    catch (...)
    {
        copyUtf8ToBuffer("Unknown error getting in-process VST host audio device snapshot", errorBuffer, errorBufferBytes);
    }

    return 0;
}

AIMS_VST_HOST_API void aims_vst_host_set_editor_state_callback(void* handle,
                                                               void (*callback)(int isOpen, void* userData),
                                                               void* userData)
{
    auto* instance = static_cast<LibraryHostInstance*>(handle);
    if (instance == nullptr)
        return;

    instance->setEditorStateCallback(callback, userData);
}

AIMS_VST_HOST_API void aims_vst_host_destroy(void* handle)
{
    auto* instance = static_cast<LibraryHostInstance*>(handle);
    if (instance == nullptr)
        return;

    if (auto* messageManager = juce::MessageManager::getInstanceWithoutCreating())
    {
        if (!messageManager->isThisTheMessageThread())
        {
            juce::MessageManager::callSync([instance]
            {
                delete instance;
            });
            return;
        }
    }

    delete instance;
}
#else
class HostApplication final : public juce::JUCEApplication
{
public:
    const juce::String getApplicationName() override      { return "AI Music Studio VST Host"; }
    const juce::String getApplicationVersion() override   { return "0.3.4"; }
    bool moreThanOneInstanceAllowed() override            { return true; }

    void initialise(const juce::String&) override
    {
#if JUCE_WINDOWS
        suppressWindowsCrashDialogs();
#endif
        juce::PropertiesFile::Options options;
        options.applicationName = "AI Music Studio VST Host";
        options.filenameSuffix = "settings";
        options.osxLibrarySubFolder = "Application Support";

        appProperties = std::make_unique<juce::ApplicationProperties>();
        appProperties->setStorageParameters(options);
        mainWindow = std::make_unique<HostWindow>(*appProperties->getUserSettings(),
                                                  parseStartupPluginPath(),
                                                  parseStartupStatePath(),
                                                  shouldRestoreLastPluginOnStartup(),
                                                  shouldOpenEditorOnStartup(),
                                                  parseCommandPort(),
                                                  isBridgeModeEnabled(),
                                                  shouldStartHidden(),
                                                  parseStartupSampleRate(),
                                                  parseStartupBufferSize(),
                                                  parseStartupAudioDeviceType(),
                                                  parseStartupAudioOutputDeviceName());
    }

    void shutdown() override
    {
        mainWindow.reset();
        appProperties.reset();
    }

    void systemRequestedQuit() override
    {
        quit();
    }

private:
    juce::String parseStartupPluginPath() const
    {
        const auto args = getCommandLineParameterArray();
        for (int i = 0; i < args.size(); ++i)
        {
            if (args[i] == "--plugin" && i + 1 < args.size())
                return args[i + 1].unquoted();
        }
        return {};
    }

    bool shouldOpenEditorOnStartup() const
    {
        const auto args = getCommandLineParameterArray();
        return args.contains("--open-editor");
    }

    juce::String parseStartupStatePath() const
    {
        const auto args = getCommandLineParameterArray();
        for (int i = 0; i < args.size(); ++i)
        {
            if (args[i] == "--state-file" && i + 1 < args.size())
                return args[i + 1].unquoted();
        }
        return {};
    }

    int parseCommandPort() const
    {
        const auto args = getCommandLineParameterArray();
        for (int i = 0; i < args.size(); ++i)
        {
            if (args[i] == "--port" && i + 1 < args.size())
                return juce::jmax(0, args[i + 1].getIntValue());
        }

        return 0;
    }

    double parseStartupSampleRate() const
    {
        const auto args = getCommandLineParameterArray();
        for (int i = 0; i < args.size(); ++i)
        {
            if (args[i] == "--sample-rate" && i + 1 < args.size())
                return juce::jmax(0.0, args[i + 1].getDoubleValue());
        }

        return 0.0;
    }

    int parseStartupBufferSize() const
    {
        const auto args = getCommandLineParameterArray();
        for (int i = 0; i < args.size(); ++i)
        {
            if (args[i] == "--buffer-size" && i + 1 < args.size())
                return juce::jmax(0, args[i + 1].getIntValue());
        }

        return 0;
    }

    juce::String parseStartupAudioDeviceType() const
    {
        const auto args = getCommandLineParameterArray();
        for (int i = 0; i < args.size(); ++i)
        {
            if (args[i] == "--audio-device-type" && i + 1 < args.size())
                return args[i + 1].unquoted();
        }

        return {};
    }

    juce::String parseStartupAudioOutputDeviceName() const
    {
        const auto args = getCommandLineParameterArray();
        for (int i = 0; i < args.size(); ++i)
        {
            if (args[i] == "--audio-output-device" && i + 1 < args.size())
                return args[i + 1].unquoted();
        }

        return {};
    }

    bool shouldRestoreLastPluginOnStartup() const
    {
        return ! getCommandLineParameterArray().contains("--no-restore-last-plugin");
    }

    bool isBridgeModeEnabled() const
    {
        return getCommandLineParameterArray().contains("--bridge-mode");
    }

    bool shouldStartHidden() const
    {
        return getCommandLineParameterArray().contains("--hidden");
    }

    std::unique_ptr<juce::ApplicationProperties> appProperties;
    std::unique_ptr<HostWindow> mainWindow;
};

START_JUCE_APPLICATION(HostApplication)
#endif
