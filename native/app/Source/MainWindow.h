#pragma once

#include "AIClient.h"
#include "AceStepClient.h"
#include "AutomationEditorComponent.h"
#include "ArrangementOverviewComponent.h"
#include "MidiFileIO.h"
#include "MixerComponent.h"
#include "NativeVstHostSession.h"
#include "PianoRollComponent.h"
#include "ProjectModel.h"
#include "TimingTracks.h"
#include "SampleFileIO.h"
#include "SampleTimelineComponent.h"
#include "../../../plugins/AdvancedVSTi/Source/FrameClock.h"

#include <juce_audio_devices/juce_audio_devices.h>
#include <juce_gui_extra/juce_gui_extra.h>

#include <cstdint>
#include <future>

namespace aims
{

// Offline desktop check. The application's message loop stays active for
// plug-in discovery while the same import worker runs in the background.
void verifyRebuild(const juce::File& source, const juce::File& destination,
                   std::function<void(int)> completed);

enum class AIComposeTargetMode
{
    replaceCurrentTrack,
    replaceAllTracks,
    addToCurrentTrack,
    addToAllTracks
};

class FloatingPanelWindow;
class SpectrumPanel;
class TransportPanelComponent;
class AudioSettingsPanelComponent;
class AudioWorkspaceWindowComponent;
class ActivityLogWindowComponent;
class VstFolderManagerComponent;
class PanelsWindowComponent;
class SampleWorkspaceWindowComponent;
class PianoRollWindowComponent;
class VirtualPianoWindowComponent;
class TracksWorkspaceWindowComponent;
class ModulationMatrixWindowComponent;
class RackBrowserWindowComponent;
class RenderManagerWindowComponent;
class HeaderLcdDisplay;

class StudioShellComponent final : public juce::Component,
                                   private juce::Timer,
                                   private juce::MidiInputCallback,
                                   private juce::AsyncUpdater
{
public:
    explicit StudioShellComponent(bool offlineCheck = false);
    ~StudioShellComponent() override;
    static int verifyLiveEdits(const juce::File& project, const juce::File& report);

    void paint(juce::Graphics& g) override;
    void resized() override;
    bool keyPressed(const juce::KeyPress& key) override;
    void mouseMove(const juce::MouseEvent& event) override;
    void mouseExit(const juce::MouseEvent& event) override;
    void mouseDown(const juce::MouseEvent& event) override;
    void mouseDrag(const juce::MouseEvent& event) override;
    void mouseUp(const juce::MouseEvent& event) override;

    juce::Result openProjectFile(const juce::File& file);
    void showAboutDialog();

private:
    class TrackTableModel final : public juce::TableListBoxModel
    {
    public:
        explicit TrackTableModel(StudioShellComponent& ownerIn);
        int displayRow(int track) const;
        int firstTrackRow() const;
        int trackAt(int row, juce::String* target = nullptr) const;
        void listWasScrolled() override;

        int getNumRows() override;
        void paintRowBackground(juce::Graphics& g, int rowNumber, int width, int height, bool rowIsSelected) override;
        void paintCell(juce::Graphics& g, int rowNumber, int columnId, int width, int height, bool rowIsSelected) override;
        juce::Component* refreshComponentForCell(int, int, bool, juce::Component*) override;
        void cellClicked(int rowNumber, int columnId, const juce::MouseEvent& event) override;
        void backgroundClicked(const juce::MouseEvent& event) override;
        void selectedRowsChanged(int lastRowSelected) override;

    private:
        StudioShellComponent& owner;
        std::vector<TrackDisplayRow> rows;
    };

    class SampleAssetListModel final : public juce::ListBoxModel
    {
    public:
        explicit SampleAssetListModel(StudioShellComponent& ownerIn);

        int getNumRows() override;
        void paintListBoxItem(int rowNumber,
                              juce::Graphics& g,
                              int width,
                              int height,
                              bool rowIsSelected) override;
        void selectedRowsChanged(int lastRowSelected) override;

    private:
        StudioShellComponent& owner;
    };

    struct RackEditorSession
    {
        int trackIndex = -1;
        int lastStateGeneration = -1;
        bool editorOpen = false;
    };

    struct ActiveRealtimeRecordedNote
    {
        int trackIndex = -1;
        juce::String patternId;
        int sectionStartTick = 0;
        int patternNoteStartTick = 0;
        int absoluteStartTick = 0;
        int pitch = 60;
    };

    struct StemSeparationStem
    {
        juce::String name;
        SampleAsset asset;
    };

    struct StemSeparationResult
    {
        bool success = false;
        juce::String processor;
        juce::String errorMessage;
        SampleClip sourceClip;
        juce::String sourceTrackName;
        juce::File outputDirectory;
        std::vector<StemSeparationStem> stems;
    };

    struct AceStepTrackGenerationResult
    {
        bool success = false;
        juce::String errorMessage;
        int trackIndex = -1;
        int insertTick = 0;
        AceStepGenerationResult generation;
    };

    void createToolbarButton(juce::TextButton& button, const juce::String& text);
    void configureInspectorTextEditor(juce::TextEditor& editor, const juce::String& placeholder);
    void configureInspectorSlider(juce::Slider& slider, double minimum, double maximum, double step, const juce::String& suffix);
    void refreshUi();
    void refreshInspector();
    void updateEditorState();
    void refreshMidiEditState();
    void markDirty();
    void clearDirty();

    void createNewProject();
    void promptOpenProject();
    void saveProject();
    void saveProjectAs();
    bool saveProjectTo(const juce::File& destination);
    void saveProjectAsThen(std::function<void()> afterSave);
    void activateProject(ProjectFileData&& loaded, const juce::File& file, const juce::String& unsavedName);
    void replaceWithRebuild(std::shared_ptr<ProjectFileData> rebuilt, juce::String name, juce::String report);
    void jumpPlayheadToStart();
    void editLoop(int left, int right, const juce::String& name);
    void applyMarkers(int left, int right, int cursor);
    void connectRoll(PianoRollComponent&);
    void commitPatternNotes(const MidiPattern&,const juce::String&);
    void updateVelocityAudition();
    void setTransportPlayheadTick(int tick);
    void setTransportLeftLocatorTick(int tick);
    void setTransportRightLocatorTick(int tick);
    void setTransportTempo(int bpm);
    void setTransportLoopEnabled(bool enabled);
    void setTransportMetronomeEnabled(bool enabled);
    void setTransportRecordEnabled(bool enabled);
    void addTrack();
    void promptTrackFolderName(int folderIndex = -1, int trackIndex = -1);
    void showFolderContextMenu(int folderIndex, juce::Point<int> position);
    void editGroupSwitches(int folderIndex, bool solo);
    void refreshGroupSwitches();
    void addSampleTrack();
    void duplicateSelectedTrack();
    void removeSelectedTrack();
    void handleTempoChanged();
    void handleTimeSignatureChanged();
    void handlePatternBarsChanged();
    void handleKeyQuantizeChanged();
    void handleArrangementSnapChanged();
    void handleArrangementZoomChanged();
    void handleArrangementLaneHeightChanged();
    void handlePianoRollZoomChanged();
    void handlePianoRollRowHeightChanged();
    void promptImportJson();
    void promptImportMidi();
    void promptImportCubaseProject();
    void promptRebuildAudio();
    void promptExportJson();
    void promptExportMidi();
    void promptExportMp3();
    void promptExportWav();
    void promptExportSelectedTrackMp3();
    void promptExportSelectedTrackWav();
    void promptExportProjectStems();
    void promptImportSample();
    void promptImportRackPlugin();
    void promptRelinkSelectedTrackRenderedAudio();
    void placeSelectedSampleAtPlayhead();
    void importSelectedTrackRenderToSampleLibrary();
    void placeSelectedTrackRenderAtPlayhead();
    void showTemplateSettingsDialog();
    void showAiSettingsDialog();
    void composeWithAi();
    void generateAudioWithAceStep();
    void openSelectedTrackRackEditor();
    void openTrackRackEditor(int trackIndex);
    void openTrackEffectEditorFromMixer(int trackIndex, int effectIndex);
    void editInserts(int index, const juce::StringArray& chain, const juce::var& values,
                     const std::vector<bool>& bypasses, bool bypass, const juce::String& action);
    void addTrackEffectFromReference(int trackIndex, const juce::String& reference);
    void replaceTrackEffectReference(int trackIndex, int effectIndex, const juce::String& reference);
    void removeTrackEffectFromTrack(int trackIndex, int effectIndex);
    void setTrackEffectSlotBypassed(int trackIndex, int effectIndex, bool bypassed);
    void openSharedEffectBusEditor(const juce::String& busId);
    void openMasterEffectEditorFromMixer(int effectIndex);
    void saveSelectedTrackRackState();
    void playSelectedTrackThroughRack();
    void playFullProjectThroughNativeEngine();
    void stopRackPreview();
    void undo();
    void redo();
    bool selectAllFromFocusedEditor(juce::String* statusTextOut = nullptr);
    void selectAllNotesFromMenu();
    void copyNotesFromMenu();
    void cutNotesFromMenu();
    void deleteNotesFromMenu();
    void duplicateNotesFromMenu();
    void pasteNotesFromMenu();
    void quantizeSelectedNotes();
    void alignImportedClips();
    void setEditorToolMode(EditorToolMode mode);
    void focusArrangementPanel();
    void focusAutomationPanel();
    void focusSamplesPanel();
    void focusTracksPanel();
    void focusModulationMatrixPanel();
    void focusRackBrowserPanel();
    void focusRenderManagerPanel();
    void focusAudioPanel();
    void focusMixerPanel();
    void focusPianoRollPanel();
    void focusVirtualPianoPanel();
    void showAudioSettingsWindow();
    void showVstFolderManagerWindow();
    juce::uint32 lastAudioPanelUpdateMs = 0;
    juce::String lastAudioPanelSignature;
    void refreshAudioSettingsFromHost(bool forceCreate);
    juce::Result applyAudioDeviceSettings(const juce::String& audioDeviceType,
                                          const juce::String& audioDeviceName,
                                          int sampleRate,
                                          int bufferSize);
    juce::Result setPreferredMidiInputDevice(const juce::String& deviceIdentifier);
    void setTransportWindowVisible(bool shouldBeVisible);
    bool isTransportWindowVisible() const noexcept;
    void setMixerWindowVisible(bool shouldBeVisible);
    bool isMixerWindowVisible() const noexcept;
    void showSpectrum(int track, const juce::String& folder = {}, bool masterOnly = false);
    void toggleSpectrum();
    bool isSpectrumWindowVisible() const noexcept;
    void setAudioWindowVisible(bool shouldBeVisible);
    bool isAudioWindowVisible() const noexcept;
    void setPanelsWindowVisible(bool shouldBeVisible);
    bool isPanelsWindowVisible() const noexcept;
    void setTracksWindowVisible(bool shouldBeVisible);
    bool isTracksWindowVisible() const noexcept;
    void setModulationMatrixWindowVisible(bool shouldBeVisible);
    bool isModulationMatrixWindowVisible() const noexcept;
    void setRackBrowserWindowVisible(bool shouldBeVisible);
    bool isRackBrowserWindowVisible() const noexcept;
    void setRenderManagerWindowVisible(bool shouldBeVisible);
    bool isRenderManagerWindowVisible() const noexcept;
    void setArrangementWindowVisible(bool shouldBeVisible);
    bool isArrangementWindowVisible() const noexcept;
    void setAutomationWindowVisible(bool shouldBeVisible);
    bool isAutomationWindowVisible() const noexcept;
    void setSamplesWindowVisible(bool shouldBeVisible);
    bool isSamplesWindowVisible() const noexcept;
    void setPianoRollWindowVisible(bool shouldBeVisible);
    bool isPianoRollWindowVisible() const noexcept;
    void setVirtualPianoWindowVisible(bool shouldBeVisible);
    bool isVirtualPianoWindowVisible() const noexcept;
    void setActivityLogWindowVisible(bool shouldBeVisible);
    bool isActivityLogWindowVisible() const noexcept;

    void replaceTrackStateNoUndo(int trackIndex, const TrackState& updatedTrack);
    void applyTrackStateSyncNoUndo(int trackIndex,
                                   const TrackState& updatedTrack,
                                   bool deferParameterEnginePush = false,
                                   bool skipParameterEnginePush = false);
    void editGain(int index, bool pan, double value, const juce::String& action);
    void toggleTrackSwitch(int index, bool solo);
    void applyTrackStateEdit(int trackIndex, const TrackState& updatedTrack, const juce::String& actionName);
    void applyProjectStateEdit(const ProjectState& updatedProject, const juce::String& actionName);
    void applySelectedTrackMutation(std::function<void(TrackState&)> mutation, const juce::String& actionName);
    void setAiComposeBusy(bool busy, const juce::String& detail = {});
    void pollAiComposeFuture();
    void setAceStepGenerationBusy(bool busy, const juce::String& detail = {});
    void pollAceStepServerOutput();
    void pollAceStepGenerationFuture();
    void updateAiStatusSummary();
    void applyAiComposeResult(const AIComposeResult& result, int requestedBars);
    void syncBundledRackCatalogInProject();
    void refreshRackCatalog();
    juce::String defaultVstFolderPath() const;
    juce::StringArray userManagedVstFolderPaths() const;
    void promptAddUserVstFolder();
    void removeUserVstFolder(const juce::String& folderPath);
    void assignSelectedTrackRackByReference(const juce::String& reference);
    void addInstrumentTrackFromReference(const juce::String& reference);
    juce::PopupMenu soundPresetMenu(int destination = -1);
    juce::Result loadSoundPreset(const juce::File& file, int destination);
    void addSharedEffectBusFromReference(const juce::String& reference, int inputTrackIndex = -1);
    void replaceSharedEffectBusReference(const juce::String& busId, const juce::String& reference);
    void removeSharedEffectBus(const juce::String& busId);
    void ensureModulationMatrixWindowCreated();
    void routeTrackToTarget(int trackIndex, const juce::String& targetId);
    void clearSharedEffectBusOutputTargets(const juce::String& busId);
    void setSharedEffectBusOutputTargetEnabled(const juce::String& busId, const juce::String& targetId, bool enabled);
    void clearSelectedTrackRackAssignment();
    void materialiseSelectedTrackRackAssignment();
    void clearSelectedTrackRenderedAudioPath();
    void refreshPollingTimerState();
    void scheduleSelectedTrackRackPreviewWarmup(int delayMs = 180);
    void setupFloatingWindows();
    void refreshFloatingWindows(bool includeEditorRefresh = true, bool refreshMixer = true);
    void refreshFloatingWindowsForMidiEdit();
    void refreshProjectSummaryLabels();
    void applyEditorViewScaleState();
    void refreshPlaybackToggleButton();
    void repaintTrackVolumeMeters();
    void restorePersistedSessionState();
    void persistSessionState() const;
    void restorePersistedWindowVisibility();
    void persistWindowVisibilityState() const;
    void refreshMidiInputDevices();
    void dispatchPendingMidiInputMessages();
    void handleMidiKeyboardNoteOn(int pitch, int velocity);
    void handleMidiKeyboardNoteOff(int pitch, int velocity);
    int currentAudioEngineTransportTick() const;
    int ensureMidiSectionForTrackAtTick(ProjectState& project, int trackIndex, int tick, bool& createdSection);
    void commitRealtimeRecordedProjectState(ProjectState updatedProject,
                                           const juce::Array<int>& changedTrackIndices,
                                           int preferredTrackIndex,
                                           int preferredSectionIndex);
    void handleRealtimeMidiRecordingNoteOn(int pitch, int velocity);
    void handleRealtimeMidiRecordingNoteOff(int pitch);
    void finishActiveRealtimeRecordedNotes(int endTick = -1);
    void separateSampleClipToStems(int clipIndex);
    void pollStemSeparationFuture();
    void insertLiveMidiNote(int pitch,
                            int velocity = 100,
                            bool flashVirtualKey = false,
                            bool autoStopPreview = false);
    void restorePersistedThemeSelection();
    void restorePersistedFontSelection();
    juce::String buildAboutDetails() const;
    void persistThemeSelection() const;
    void persistFontSelection() const;
    juce::String currentDefaultTemplateIdentifier() const;
    void applyTheme();
    void applyUiFont();
    void appendActivityLog(const juce::String& title, const juce::String& body);
    void appendActivityLogToFile(const juce::String& entry) const;
    juce::String activityLogTextSnapshot() const;
    void clearActivityLog();
    void showTrackContextMenu(int rowNumber, juce::Point<int> screenPosition);
    RackEditorSession* findRackEditorSession(int trackIndex);
    const RackEditorSession* findRackEditorSession(int trackIndex) const;
    bool hasOpenRackEditorSessions() const;
    bool isTrackBeingLiveEdited(int trackIndex) const;
    juce::Result ensureRackEditorSessionReadyForTrack(int trackIndex,
                                                      const TrackState& track,
                                                      RackEditorSession*& outSession);
    void syncOpenRackEditorSessions(bool duringPlayback);
    void syncInsertEditors(bool detach = false);
    void closeRackEditorSession(int trackIndex);
    void closeAllRackEditorSessions();
    juce::Result ensureNativeAudioEnginePrepared(bool preserveTransport = false);
    juce::Result previewSelectedTrackMidiNoteOn(int pitch, int velocity = 100);
    void previewSelectedTrackMidiNoteOff(int pitch, int velocity = 0);
    void stopSelectedTrackMidiPreview();
    void insertVirtualKeyboardNote(int pitch, bool fromShortcut = false);
    bool tryHandleVirtualPianoShortcut(const juce::KeyPress& key);
    bool virtualPianoShortcutsEnabled() const;
    juce::Result ensureSampleAssetForFile(const juce::File& file, int& outAssetIndex);
    juce::Result placeSampleAssetOnTrackAtTick(int assetIndex,
                                               int trackIndex,
                                               int startTick,
                                               const juce::String& actionName,
                                               juce::String& outTrackName);
    juce::Result placeSampleFileOnTrackAtTick(const juce::File& file,
                                              int trackIndex,
                                              int startTick,
                                              const juce::String& actionName,
                                              juce::String& outTrackName);
    juce::Result placeSampleAssetAtPlayhead(int assetIndex,
                                            const juce::String& actionName,
                                            juce::String& outTrackName);
    juce::Result ensureAceStepServerLaunchRequested();
    juce::File suggestAceStepGeneratedAudioFile(int trackIndex, const juce::String& audioFormat) const;
    void resetRackHostTracking();
    bool syncTrackRackParametersFromValues(int trackIndex,
                                           const juce::NamedValueSet& hostParameters,
                                           bool skipParameterEnginePush = false);
    void handleIncomingMidiMessage(juce::MidiInput* source, const juce::MidiMessage& message) override;
    void handleAsyncUpdate() override;
    void timerCallback() override;
    void setTrackStateInternal(int trackIndex,
                               const TrackState& updatedTrack,
                               bool deferParameterEnginePush = false,
                               bool skipParameterEnginePush = false);
    void setProjectStateInternal(const ProjectState& updatedProject);

    juce::File suggestProjectFile() const;
    juce::File suggestTrackStateFile(int trackIndex, const TrackState& track) const;
    juce::File ensureProjectSuffix(const juce::File& file) const;
    int findPreferredSampleTrackIndex() const;
    int getSelectedTrackIndex() const;
    void setSelectedTrackIndex(int row);
    int getSelectedMidiSectionIndex() const noexcept;
    void setSelectedMidiSectionIndex(int sectionIndex, bool bringTrackIntoFocus = true);
    void ensureSelectedMidiSectionForTrack(int trackIndex);
    void focusMidiSectionInPianoRoll(int sectionIndex);
    int getSelectedSampleAssetIndex() const;
    void setSelectedSampleAssetIndex(int row);
    int getCurrentThemeIndex() const noexcept;
    int getThemeCount() const noexcept;
    juce::String getThemeName(int index) const;
    void setThemeIndex(int index);
    int getCurrentFontIndex() const noexcept;
    int getFontCount() const noexcept;
    juce::String getFontName(int index) const;
    void setFontIndex(int index);
    int getCurrentFontSizeIndex() const noexcept;
    int getFontSizeCount() const noexcept;
    juce::String getFontSizeLabel(int index) const;
    void setFontSizeIndex(int index);
    TrackState* getSelectedTrack();
    const TrackState* getSelectedTrack() const;

    ProjectFileData documentState;
    juce::File currentProjectFile;
    juce::String unsavedProjectName;
    bool dirty = false;
    juce::UndoManager undoManager;
    juce::Component::SafePointer<PianoRollComponent> velocityEditor;
    bool velocityPending = false, velocityAudible = false, editUiRefreshed = false;

    TrackTableModel tableModel;
    juce::TableListBox trackTable;
    juce::Viewport inspectorViewport;
    juce::Component inspectorContent;
    SampleAssetListModel sampleAssetListModel;
    juce::ListBox sampleAssetList;

    juce::Image headerLogoImage;
    juce::ImageComponent headerLogo;
    juce::Label headerLabel;
    juce::Label fileLabel;
    std::unique_ptr<HeaderLcdDisplay> headerTimecodeDisplay;
    juce::Label statsLabel;
    juce::Label statusLabel;
    juce::Label aiStatusSummaryLabel;
    juce::Label inspectorLabel;
    juce::TextEditor trackNameEditor;
    juce::TextEditor trackTypeEditor;
    juce::TextEditor instrumentModeEditor;
    juce::TextEditor instrumentEditor;
    juce::TextEditor rackVstEditor;
    juce::Slider midiChannelSlider;
    juce::Slider midiProgramSlider;
    juce::Slider volumeSlider;
    juce::Slider panSlider;
    juce::ToggleButton muteToggle;
    juce::ToggleButton soloToggle;
    juce::ToggleButton liveArmToggle;
    juce::TextEditor inspectorEditor;
    juce::Label mixerLabel;
    MixerViewport mixerViewport;
    std::unique_ptr<MixerComponent> mixerComponent;
    juce::Label samplesLabel;
    juce::Label sampleLibraryLabel;
    juce::Label sampleTimelineLabel;
    juce::Viewport sampleTimelineViewport;
    std::unique_ptr<SampleTimelineComponent> sampleTimeline;
    juce::Label automationLabel;
    std::unique_ptr<AutomationEditorComponent> automationEditor;
    juce::Label pianoRollLabel;
    juce::Label arrangementLabel;
    struct SequenceViewport final : juce::Viewport
    {
        std::function<void(int)> onScroll;
        int lastY = 0;
        void visibleAreaChanged(const juce::Rectangle<int>& area) override
        {
            if (area.getY() == lastY) return;
            lastY = area.getY();
            if (onScroll) onScroll(lastY);
        }
    };
    SequenceViewport arrangementViewport;
    bool syncingScroll = false;
    void syncTrackScroll(bool fromList);
    void refreshSelection();
    juce::Rectangle<int> trackInspectorBounds;
    std::unique_ptr<ArrangementOverviewComponent> arrangementOverview;
    juce::Viewport pianoRollViewport;
    std::unique_ptr<PianoRollComponent> pianoRoll;

    LocatorMode locatorMode = LocatorMode::off;
    void setLocatorMode(LocatorMode mode);
    bool pendingLocatorReset = false;
    void resetStoppedPlaybackViews();
    void scrollPlaybackViews(LocatorMode mode, int previousTick = -1);
    juce::TextButton followPlaybackButton { "Follow" };
    juce::TextButton chasePlaybackButton { "Chase" };
    juce::TextButton muteAllButton { "Mute all" }, soloAllButton { "Solo all" }, addFolderButton { "New folder" };
    juce::TextButton newButton;
    juce::TextButton openButton;
    juce::TextButton saveButton;
    juce::TextButton saveAsButton;
    juce::TextButton importMidiButton;
    juce::TextButton exportWavButton;
    juce::TextButton exportMidiButton;
    juce::TextButton addTrackButton;
    juce::TextButton duplicateTrackButton;
    juce::TextButton removeTrackButton;
    juce::TextButton importSampleButton;
    juce::TextButton placeSampleButton;
    juce::TextButton aiSettingsButton;
    juce::TextButton aiComposeButton;
    juce::TextButton aceStepGenerateButton;
    juce::TextButton openRackEditorButton;
    juce::TextButton saveRackStateButton;
    juce::TextButton playProjectButton;
    juce::TextButton recordToggle;
    juce::TextButton undoButton;
    juce::TextButton redoButton;
    juce::Slider swingSlider;
    juce::Label swingLabel;
    juce::TextButton timingButton { "Timing" };
    TimingTracks timingTracks;
    PerformanceMap timingBefore;
    bool draggingSwing = false;
    void bindSwing(juce::Slider&);
    void applyTiming(const PerformanceMap&);
    void editTiming(const PerformanceMap&,const PerformanceMap&,bool);
    void transportFeedback();
    void editTransport(const juce::String& name, std::function<void(ProjectState&, bool)> update);
    void restorePreviewMix();
    juce::Slider tempoSlider;
    juce::Label tempoLabel;
    juce::Label timeSignatureLabel;
    juce::ComboBox timeSignatureNumeratorBox;
    juce::Label timeSignatureSlashLabel;
    juce::ComboBox timeSignatureDenominatorBox;
    juce::Label patternBarsLabel;
    juce::ComboBox patternBarsBox;
    juce::Label keyQuantizeLabel;
    juce::ComboBox keyQuantizeBox;
    juce::Label arrangementSnapLabel;
    juce::ComboBox arrangementSnapBox;
    juce::Label arrangementZoomLabel;
    juce::Slider arrangementZoomSlider;
    juce::Label arrangementLaneHeightLabel;
    juce::Slider arrangementLaneHeightSlider;
    juce::Label pianoRollZoomLabel;
    juce::Slider pianoRollZoomSlider;
    juce::Label pianoRollRowHeightLabel;
    juce::Slider pianoRollRowHeightSlider;
    juce::TextButton loopToggle;
    juce::TextButton metronomeToggle;
    juce::TextButton midiInsertToggle;
    juce::Label activeToolLabel;
    juce::TextButton mixerShortcut, transportShortcut, fitShortcut, detailsToggle;
    juce::TextButton inspectorInstrument { "Open instrument" }, inspectorMix { "Mixer" };
    juce::Label inspectorChain;
    juce::Label trackSummary, volumeCaption, panCaption, instrumentCaption;
    bool fitActive = false;
    int savedSplitWidth = 0, savedSplitHeight = 0;
    float savedZoom = 0, savedLaneHeight = 0;
    void toggleFitSong();
    std::unique_ptr<juce::FileChooser> activeFileChooser;
    bool cubaseImportInProgress = false;
    AIClient aiClient;
    AceStepClient aceStepClient;
    NativeVstHostSession nativeVstHost;
    std::vector<float> trackMeterLevels;
    double transportCpuUsagePercent = 0.0;
    float transportMasterPeakLeft = 0.0f;
    float transportMasterPeakRight = 0.0f;
    std::future<AIComposeResult> aiComposeFuture;
    std::future<AceStepTrackGenerationResult> aceStepGenerationFuture;
    std::future<StemSeparationResult> stemSeparationFuture;
    juce::String aiComposeBusyDetail;
    juce::String aceStepBusyDetail;
    juce::String aiComposeDefaultPrompt;
    juce::String aceStepDefaultPrompt;
    juce::String aceStepDefaultLyrics;
    int aiComposeDefaultBars = 8;
    int aceStepDefaultBars = 8;
    int aiComposeRequestedBars = 8;
    AIComposeTargetMode aiComposeDefaultMode = AIComposeTargetMode::replaceAllTracks;
    AIComposeTargetMode aiComposeRequestedMode = AIComposeTargetMode::replaceAllTracks;
    juce::String aiComposeDefaultStyle = "Balanced";
    juce::String aiComposeDefaultEnergy = "Medium";
    juce::String aiComposeDefaultDensity = "Balanced";
    juce::String aiComposeDefaultVariation = "Moderate";
    juce::String aiComposeDefaultRegister = "Natural";
    std::vector<int> aiComposeRequestedTargetTracks;
    int aiComposeRequestedInsertTick = 0;
    bool aiComposeBusy = false;
    bool aceStepGenerationBusy = false;
    bool aceStepBootstrapNoticeShown = false;
    bool stemSeparationBusy = false;
    std::unique_ptr<juce::ChildProcess> aceStepServerProcess;
    juce::File aceStepServerLogFile;
    int64_t aceStepServerLogReadPosition = 0;
    juce::String aceStepServerOutputCarry;
    juce::String aceStepLastProgressLogLine;
    juce::uint32 aceStepLastProgressLogMs = 0;
    std::vector<std::unique_ptr<RackEditorSession>> rackEditorSessions;
    bool loadedRackEditorOpen = false;
    bool rackPreviewWarmupPending = false;
    bool rackPreviewRunning = false;
    int rackPreviewTrack = -1;
    bool projectPreviewRunning = false;
    bool syncingInspectorControls = false;
    EditorToolMode editorToolMode = EditorToolMode::selection;
    int selectedMidiSectionIndex = -1;
    bool audioEngineStateDirty = true;
    bool audioEngineStateValid = false;
    int pendingLiveRackParameterEngineSyncTrack = -1;
    float arrangementZoomPixelsPerBar = 108.0f;
    float arrangementLaneHeightPixels = 34.0f;
    float pianoRollZoomPixelsPerBeat = 28.0f;
    float pianoRollRowHeightPixels = 16.0f;
    int currentThemeIndex = 0;
    int currentFontIndex = 0;
    int currentFontSizeIndex = 2;
    juce::StringArray availableUiFonts;
    std::unique_ptr<juce::LookAndFeel_V4> compactHeaderLookAndFeel;
    juce::uint32 lastSharedRackParameterSyncMs = 0;
    juce::uint32 lastRackEditorSessionSyncMs = 0;
    juce::uint32 lastInsertPollMs = 0;
    bool watchingInserts = false;
    juce::uint32 lastDeferredParameterFlushMs = 0;
    int pollingTimerHz = 0;
    mutagen::ui::FrameClock playbackFrames;
    int playbackUiTickCounter = 0;
    int leftPaneWidthPixels = 0;
    int leftPaneDragStartWidth = 0;
    bool leftPaneResizeDragging = false;
    juce::Rectangle<int> leftPaneResizeHandleBounds;
    int leftPaneTrackListHeightPixels = 0;
    int leftPaneTrackListDragStartHeight = 0;
    bool leftPaneTrackListResizeDragging = false;
    juce::Rectangle<int> leftPaneTrackListResizeHandleBounds;
    juce::String preferredMidiInputIdentifier;
    juce::StringArray activeMidiInputNames;
    std::vector<std::unique_ptr<juce::MidiInput>> midiInputs;
    juce::MidiDeviceListConnection midiInputDeviceConnection;
    juce::CriticalSection midiInputQueueLock;
    std::vector<juce::MidiMessage> pendingMidiInputMessages;
    std::vector<ActiveRealtimeRecordedNote> activeRealtimeRecordedNotes;
    juce::Array<int> activeMidiInsertHeldPitches;
    juce::String activeMidiInsertPatternId;
    int activeMidiInsertTrackIndex = -1;
    int activeMidiInsertChordStartTick = -1;
    std::unique_ptr<juce::PropertiesFile> windowStateSettings;
    mutable juce::CriticalSection activityLogLock;
    juce::StringArray activityLogEntries;
    juce::File activityLogFile;
    bool transportWindowVisible = false;
    bool mixerWindowVisible = false;
    bool audioWindowVisible = false;
    bool panelsWindowVisible = false;
    bool tracksWindowVisible = false;
    bool modulationMatrixWindowVisible = false;
    bool rackBrowserWindowVisible = false;
    bool renderManagerWindowVisible = false;
    bool arrangementWindowVisible = false;
    bool automationWindowVisible = false;
    bool samplesWindowVisible = false;
    bool pianoRollWindowVisible = false;
    bool virtualPianoWindowVisible = false;
    bool activityLogWindowVisible = false;
    bool midiInsertEnabled = false;
    bool transportRecordEnabled = false;
    std::unique_ptr<FloatingPanelWindow> transportWindow;
    TransportPanelComponent* transportPanel = nullptr;
    std::unique_ptr<FloatingPanelWindow> mixerWindow;
    std::unique_ptr<FloatingPanelWindow> spectrumWindow;
    SpectrumPanel* spectrumPanel = nullptr;
    MixerComponent* floatingMixerComponent = nullptr;
    std::unique_ptr<FloatingPanelWindow> audioWindow;
    AudioWorkspaceWindowComponent* floatingAudioWorkspace = nullptr;
    std::unique_ptr<FloatingPanelWindow> panelsWindow;
    PanelsWindowComponent* panelsWindowContent = nullptr;
    std::unique_ptr<FloatingPanelWindow> tracksWindow;
    TracksWorkspaceWindowComponent* floatingTracksWorkspace = nullptr;
    std::unique_ptr<FloatingPanelWindow> modulationMatrixWindow;
    ModulationMatrixWindowComponent* floatingModulationMatrix = nullptr;
    std::unique_ptr<FloatingPanelWindow> rackBrowserWindow;
    RackBrowserWindowComponent* floatingRackBrowser = nullptr;
    std::unique_ptr<FloatingPanelWindow> renderManagerWindow;
    RenderManagerWindowComponent* floatingRenderManager = nullptr;
    std::unique_ptr<FloatingPanelWindow> arrangementWindow;
    ArrangementOverviewComponent* floatingArrangementOverview = nullptr;
    std::unique_ptr<FloatingPanelWindow> automationWindow;
    AutomationEditorComponent* floatingAutomationEditor = nullptr;
    std::unique_ptr<FloatingPanelWindow> samplesWindow;
    SampleWorkspaceWindowComponent* floatingSampleWorkspace = nullptr;
    std::unique_ptr<FloatingPanelWindow> pianoRollWindow;
    PianoRollWindowComponent* floatingPianoRollWorkspace = nullptr;
    std::unique_ptr<FloatingPanelWindow> virtualPianoWindow;
    VirtualPianoWindowComponent* virtualPianoWindowContent = nullptr;
    std::unique_ptr<FloatingPanelWindow> activityLogWindow;
    ActivityLogWindowComponent* activityLogWindowContent = nullptr;
    std::unique_ptr<FloatingPanelWindow> audioSettingsWindow;
    AudioSettingsPanelComponent* audioSettingsPanel = nullptr;
    std::unique_ptr<FloatingPanelWindow> vstFolderManagerWindow;
    VstFolderManagerComponent* vstFolderManagerPanel = nullptr;

    friend class MainWindow;
    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR(StudioShellComponent)
};

class MainWindow final : public juce::DocumentWindow,
                         private juce::MenuBarModel
{
public:
    explicit MainWindow(const juce::File& startupProject = {});
    ~MainWindow() override;
    void toggleBorderlessFullscreen();
    bool isBorderlessFullscreenActive() const;

private:
    enum MenuItemId
    {
        menuFileNew = 1,
        menuFileOpen,
        menuFileSave,
        menuFileSaveAs,
        menuFileAddTrack,
        menuFileAddSampleTrack,
        menuFileImportJson,
        menuFileImportMidi,
        menuFileImportSample,
        menuFileExportJson,
        menuFileExportMp3,
        menuFileExportWav,
        menuFileExportTrackMp3,
        menuFileExportTrackWav,
        menuFileExportStems,
        menuFileExportMidi,
        menuEditUndo,
        menuEditRedo,
        menuEditQuantize,
        menuEditAlignImports,
        menuEditSelectAll,
        menuEditCopy,
        menuEditCut,
        menuEditDelete,
        menuEditDuplicate,
        menuEditPaste,
        menuSettingsAudio,
        menuSettingsVstFolders,
        menuSettingsTemplates,
        menuSettingsAi,
        menuGraphicsDirect2D,
        menuGraphicsSoftware,
        menuFileImportCubase = 2098,
        menuFileRebuildAudio = 2099,
        menuWindowsPanels = 2100,
        menuWindowsTransport,
        menuWindowsMixer,
        menuWindowsAudio,
        menuWindowsTracks,
        menuWindowsModulationMatrix,
        menuWindowsRackBrowser,
        menuWindowsRenderManager,
        menuWindowsArrangement,
        menuWindowsAutomation,
        menuWindowsSamples,
        menuWindowsPianoRoll,
        menuWindowsVirtualPiano,
        menuWindowsActivityLog,
        menuWindowsFullscreen,
        menuWindowsSpectrum,
        menuHelpSite = 3000,
        menuHelpOllama,
        menuHelpAbout,
        menuThemeBase = 4000,
        menuFontChoiceBase = 5000,
        menuFontSizeBase = 6000
    };

    juce::StringArray getMenuBarNames() override;
    juce::PopupMenu getMenuForIndex(int topLevelMenuIndex, const juce::String& menuName) override;
    void menuItemSelected(int menuItemID, int topLevelMenuIndex) override;
    void closeButtonPressed() override;
    bool keyPressed(const juce::KeyPress& key) override;

    StudioShellComponent* shell = nullptr;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR(MainWindow)
};

} // namespace aims
