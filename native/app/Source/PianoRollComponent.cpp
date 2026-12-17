#include "PianoRollComponent.h"
#include "NoteCleanup.h"
#include "UiStyle.h"

#include <array>
#include <algorithm>
#include <cmath>
#include <limits>
#include <set>

namespace aims
{
namespace
{
constexpr int kPitchMin = kEditableMidiPitchMin;
constexpr int kPitchMax = kEditableMidiPitchMax;
const char* kClipboardType = "aims.native.piano_roll_notes";
const juce::Colour kBackgroundColour = juce::Colour::fromRGB(15, 17, 22);
const juce::Colour kLaneDark = juce::Colour::fromRGB(24, 28, 34);
const juce::Colour kLaneLight = juce::Colour::fromRGB(31, 35, 42);
const juce::Colour kBlackKeyLane = juce::Colour::fromRGB(20, 23, 28);
const juce::Colour kGridMajor = juce::Colour::fromRGB(76, 87, 105);
const juce::Colour kGridMinor = juce::Colour::fromRGB(47, 54, 66);
const juce::Colour kGridSnap = juce::Colour::fromRGBA(110, 120, 136, 70);
const juce::Colour kPlayheadColour = juce::Colour::fromRGB(255, 102, 102);
const juce::Colour kLeftLocatorColour = juce::Colour::fromRGB(120, 212, 255);
const juce::Colour kRightLocatorColour = juce::Colour::fromRGB(255, 209, 102);
const juce::Colour kSelectionOutline = juce::Colour::fromRGB(244, 248, 255);
const juce::Colour kMarqueeFill = juce::Colour::fromRGBA(128, 176, 255, 46);
const juce::Colour kMarqueeOutline = juce::Colour::fromRGB(144, 196, 255);
const juce::Colour kControllerHeader = juce::Colour::fromRGB(19, 22, 28);
const juce::Colour kControllerLaneBackground = juce::Colour::fromRGB(17, 20, 26);
const juce::Colour kControllerLaneGrid = juce::Colour::fromRGB(42, 48, 58);
const juce::Colour kControllerLaneValue = juce::Colour::fromRGB(110, 190, 255);
const juce::Colour kControllerLaneValueFill = juce::Colour::fromRGBA(110, 190, 255, 42);
const juce::Colour kControllerLanePoint = juce::Colour::fromRGB(232, 242, 255);



bool matchesCommandShortcut(const juce::KeyPress& key, char letter)
{
    if (!key.getModifiers().isCommandDown())
        return false;

    const auto normalisedLetter = juce::CharacterFunctions::toLowerCase(static_cast<wchar_t>(letter));
    const auto normalisedKeyCode = juce::CharacterFunctions::toLowerCase(static_cast<wchar_t>(key.getKeyCode()));
    const auto normalisedTextCharacter = juce::CharacterFunctions::toLowerCase(static_cast<wchar_t>(key.getTextCharacter()));
    return normalisedKeyCode == normalisedLetter || normalisedTextCharacter == normalisedLetter;
}

bool isZoomWheelGesture(const juce::MouseEvent& event, const juce::MouseWheelDetails& wheel)
{
    return (event.mods.isCtrlDown() || event.mods.isCommandDown()) && std::abs(wheel.deltaY) > 0.0001f;
}

bool isRowHeightWheelGesture(const juce::MouseEvent& event, const juce::MouseWheelDetails& wheel)
{
    return event.mods.isAltDown()
        && !event.mods.isCtrlDown()
        && !event.mods.isCommandDown()
        && std::abs(wheel.deltaY) > 0.0001f;
}

float zoomScaleFromWheelDelta(float deltaY)
{
    return std::pow(1.12f, juce::jlimit(-6.0f, 6.0f, deltaY * 4.0f));
}

float rowHeightDeltaFromWheel(float deltaY)
{
    return juce::jlimit(-6.0f, 6.0f, deltaY * 12.0f);
}

bool isBlackPitch(int pitch)
{
    switch (pitch % 12)
    {
        case 1: case 3: case 6: case 8: case 10:
            return true;
        default:
            return false;
    }
}

juce::String pitchLabel(int pitch)
{
    static const char* names[] = { "C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B" };
    return juce::String(names[pitch % 12]) + juce::String((pitch / 12) - 1);
}

juce::String serialiseClipboardNotes(const std::vector<MidiNote>& notes)
{
    if (notes.empty())
        return {};

    int earliestTick = notes.front().startTick;
    for (const auto& note : notes)
        earliestTick = juce::jmin(earliestTick, note.startTick);

    juce::Array<juce::var> noteArray;
    for (const auto& note : notes)
    {
        auto* noteObject = new juce::DynamicObject();
        noteObject->setProperty("startTick", juce::jmax(0, note.startTick - earliestTick));
        noteObject->setProperty("durationTick", juce::jmax(1, note.durationTick));
        noteObject->setProperty("pitch", juce::jlimit(0, 127, note.pitch));
        noteObject->setProperty("velocity", juce::jlimit(1, 127, note.velocity));
        noteArray.add(juce::var(noteObject));
    }

    auto* root = new juce::DynamicObject();
    root->setProperty("type", kClipboardType);
    root->setProperty("notes", juce::var(noteArray));
    return juce::JSON::toString(juce::var(root), true);
}

bool parseClipboardNotes(const juce::String& text, std::vector<MidiNote>& outNotes)
{
    outNotes.clear();
    const auto clipboard = text.trim();
    if (clipboard.isEmpty())
        return false;

    const auto json = juce::JSON::parse(clipboard);
    auto* object = json.getDynamicObject();
    if (object == nullptr)
        return false;

    if (!object->getProperty("type").toString().equalsIgnoreCase(kClipboardType))
        return false;

    const auto notesVar = object->getProperty("notes");
    auto* noteArray = notesVar.getArray();
    if (noteArray == nullptr || noteArray->isEmpty())
        return false;

    outNotes.reserve(static_cast<size_t>(noteArray->size()));
    for (const auto& item : *noteArray)
    {
        auto* noteObject = item.getDynamicObject();
        if (noteObject == nullptr)
            continue;

        MidiNote note;
        note.startTick = juce::jmax(0, static_cast<int>(noteObject->getProperty("startTick")));
        note.durationTick = juce::jmax(1, static_cast<int>(noteObject->getProperty("durationTick")));
        note.pitch = juce::jlimit(0, 127, static_cast<int>(noteObject->getProperty("pitch")));
        note.velocity = juce::jlimit(1, 127, static_cast<int>(noteObject->getProperty("velocity")));
        note.selected = true;
        outNotes.push_back(note);
    }

    return !outNotes.empty();
}

void sortMidiNotes(std::vector<MidiNote>& notes)
{
    std::sort(notes.begin(),
              notes.end(),
              [] (const MidiNote& lhs, const MidiNote& rhs)
              {
                  if (lhs.startTick != rhs.startTick)
                      return lhs.startTick < rhs.startTick;
                  if (lhs.pitch != rhs.pitch)
                      return lhs.pitch > rhs.pitch;
                  return lhs.durationTick < rhs.durationTick;
              });
}

bool noteRangesTouchOrOverlap(const MidiNote& lhs, const MidiNote& rhs)
{
    const auto lhsEndTick = lhs.startTick + lhs.durationTick;
    const auto rhsEndTick = rhs.startTick + rhs.durationTick;
    return lhsEndTick >= rhs.startTick && rhsEndTick >= lhs.startTick;
}

juce::MouseCursor createGlueToolCursor()
{
    constexpr int cursorSize = 24;
    auto image = juce::Image(juce::Image::ARGB, cursorSize, cursorSize, true);
    juce::Graphics g(image);

    const auto bottleColour = juce::Colour::fromRGB(244, 245, 247);
    const auto accentColour = juce::Colour::fromRGB(255, 209, 102);
    const auto outlineColour = juce::Colour::fromRGBA(10, 12, 16, 180);

    juce::Path body;
    body.startNewSubPath(9.0f, 3.0f);
    body.lineTo(14.5f, 3.0f);
    body.lineTo(14.5f, 7.0f);
    body.lineTo(17.4f, 10.2f);
    body.lineTo(15.8f, 12.2f);
    body.lineTo(17.0f, 17.8f);
    body.lineTo(10.0f, 20.8f);
    body.lineTo(6.6f, 13.4f);
    body.lineTo(9.0f, 11.9f);
    body.lineTo(9.0f, 3.0f);
    body.closeSubPath();

    g.setColour(outlineColour);
    g.fillPath(body, juce::AffineTransform::translation(1.0f, 1.0f));
    g.setColour(bottleColour);
    g.fillPath(body);
    g.setColour(outlineColour.withAlpha(0.55f));
    g.strokePath(body, juce::PathStrokeType(1.1f, juce::PathStrokeType::curved, juce::PathStrokeType::rounded));

    juce::Path label;
    label.addRoundedRectangle(8.6f, 10.1f, 5.0f, 5.0f, 1.5f);
    g.setColour(accentColour.withAlpha(0.95f));
    g.fillPath(label);

    juce::Path nozzle;
    nozzle.addTriangle(12.5f, 18.2f, 16.6f, 20.6f, 11.2f, 21.4f);
    g.setColour(accentColour.brighter(0.12f));
    g.fillPath(nozzle);

    juce::Path glueDrop;
    glueDrop.addEllipse(17.2f, 19.6f, 2.8f, 2.8f);
    g.setColour(accentColour.withAlpha(0.8f));
    g.fillPath(glueDrop);

    return juce::MouseCursor(image, 16, 20);
}

juce::MouseCursor createScissorsToolCursor()
{
    constexpr int cursorSize = 24;
    auto image = juce::Image(juce::Image::ARGB, cursorSize, cursorSize, true);
    juce::Graphics g(image);

    const auto handleColour = juce::Colour::fromRGB(255, 171, 145);
    const auto bladeColour = juce::Colour::fromRGB(244, 245, 247);
    const auto outlineColour = juce::Colour::fromRGBA(10, 12, 16, 180);

    juce::Path upperBlade;
    upperBlade.startNewSubPath(8.0f, 10.2f);
    upperBlade.lineTo(18.6f, 4.3f);
    g.setColour(outlineColour.withAlpha(0.45f));
    g.strokePath(upperBlade, juce::PathStrokeType(3.5f, juce::PathStrokeType::curved, juce::PathStrokeType::rounded));
    g.setColour(bladeColour);
    g.strokePath(upperBlade, juce::PathStrokeType(2.2f, juce::PathStrokeType::curved, juce::PathStrokeType::rounded));

    juce::Path lowerBlade;
    lowerBlade.startNewSubPath(8.0f, 11.2f);
    lowerBlade.lineTo(18.7f, 17.4f);
    g.setColour(outlineColour.withAlpha(0.45f));
    g.strokePath(lowerBlade, juce::PathStrokeType(3.5f, juce::PathStrokeType::curved, juce::PathStrokeType::rounded));
    g.setColour(bladeColour);
    g.strokePath(lowerBlade, juce::PathStrokeType(2.2f, juce::PathStrokeType::curved, juce::PathStrokeType::rounded));

    g.setColour(handleColour);
    g.fillEllipse(2.8f, 6.4f, 5.8f, 5.8f);
    g.fillEllipse(2.8f, 12.0f, 5.8f, 5.8f);
    g.setColour(outlineColour.withAlpha(0.6f));
    g.drawEllipse(2.8f, 6.4f, 5.8f, 5.8f, 1.1f);
    g.drawEllipse(2.8f, 12.0f, 5.8f, 5.8f, 1.1f);

    g.setColour(outlineColour.withAlpha(0.75f));
    g.fillEllipse(7.0f, 9.2f, 2.6f, 2.6f);

    return juce::MouseCursor(image, 18, 11);
}

const juce::MouseCursor& glueToolCursor()
{
    static const auto cursor = createGlueToolCursor();
    return cursor;
}

const juce::MouseCursor& scissorsToolCursor()
{
    static const auto cursor = createScissorsToolCursor();
    return cursor;
}

juce::String pencilDrawModeLabel(PianoRollComponent::PencilDrawMode mode)
{
    switch (mode)
    {
        case PianoRollComponent::PencilDrawMode::step: return "Single";
        case PianoRollComponent::PencilDrawMode::brush: return "Brush";
        case PianoRollComponent::PencilDrawMode::line: return "Line";
        case PianoRollComponent::PencilDrawMode::box: return "Box";
        case PianoRollComponent::PencilDrawMode::sine: return "Sine";
        case PianoRollComponent::PencilDrawMode::square: return "Square";
        case PianoRollComponent::PencilDrawMode::saw: return "Saw";
        case PianoRollComponent::PencilDrawMode::triangle: return "Triangle";
        case PianoRollComponent::PencilDrawMode::circle: return "Circle";
        case PianoRollComponent::PencilDrawMode::noise: return "Noise";
    }

    return "Single";
}

juce::String velocityControllerTarget()
{
    return "velocity";
}

int hashedNoiseValue(int seed)
{
    auto value = static_cast<uint32_t>(seed);
    value ^= value >> 16;
    value *= 0x7feb352dU;
    value ^= value >> 15;
    value *= 0x846ca68bU;
    value ^= value >> 16;
    return static_cast<int>(value & 0x7fffffffU);
}
} // namespace

PianoRollComponent::PianoRollComponent(ProjectGetter projectGetterIn,
                                       TrackIndexGetter trackIndexGetterIn,
                                       SelectedSectionIndexGetter selectedSectionIndexGetterIn,
                                       ProjectWriter projectWriterIn)
    : projectGetter(std::move(projectGetterIn)),
      trackIndexGetter(std::move(trackIndexGetterIn)),
      selectedSectionIndexGetter(std::move(selectedSectionIndexGetterIn)),
      projectWriter(std::move(projectWriterIn))
{
    setOpaque(true);
    setWantsKeyboardFocus(true);
    controllerTargetLabel.setText("Lane", juce::dontSendNotification);
    controllerTargetLabel.setColour(juce::Label::textColourId, juce::Colour::fromRGB(210, 218, 228));
    addAndMakeVisible(controllerTargetLabel);

    controllerTargetButton.setClickingTogglesState(false);
    controllerTargetButton.setColour(juce::TextButton::buttonColourId, juce::Colour::fromRGB(35, 40, 48));
    controllerTargetButton.setColour(juce::TextButton::buttonOnColourId, juce::Colour::fromRGB(44, 52, 63));
    controllerTargetButton.setColour(juce::TextButton::textColourOffId, juce::Colour::fromRGB(233, 238, 246));
    controllerTargetButton.setColour(juce::TextButton::textColourOnId, juce::Colour::fromRGB(233, 238, 246));
    controllerTargetButton.onClick = [this]
    {
        showControllerTargetMenu();
    };
    addAndMakeVisible(controllerTargetButton);

    refreshControllerTargetChoices();
    updateContentSize();
}

PianoRollComponent::~PianoRollComponent()
{
    stopPreviewNote();
}

void PianoRollComponent::refreshFromModel()
{
    refreshControllerTargetChoices();
    const auto hasPattern = currentPattern() != nullptr;
    const auto showControllerSelectors = hasPattern && showsControllerEditor();
    controllerTargetLabel.setVisible(showControllerSelectors);
    controllerTargetButton.setVisible(showControllerSelectors);
    if (!previewActive)
        updateContentSize();
    repaint();
}

void PianoRollComponent::setToolMode(EditorToolMode mode)
{
    toolMode = mode;
}

void PianoRollComponent::setSurfaceMode(SurfaceMode mode)
{
    if (surfaceMode == mode)
        return;

    surfaceMode = mode;
    refreshFromModel();
}

void PianoRollComponent::setHorizontalZoom(float pixelsPerBeat)
{
    const auto clamped = juce::jlimit(12.0f, 96.0f, pixelsPerBeat);
    if (std::abs(cellWidth - clamped) < 0.01f)
        return;

    cellWidth = clamped;
    if (!previewActive)
        updateContentSize();
    repaint();
}

float PianoRollComponent::getHorizontalZoom() const noexcept
{
    return cellWidth;
}

void PianoRollComponent::setNoteRowHeight(float height)
{
    const auto clamped = juce::jlimit(8.0f, 32.0f, height);
    if (std::abs(cellHeight - clamped) < 0.01f)
        return;

    cellHeight = clamped;
    if (!previewActive)
        updateContentSize();
    repaint();
}

float PianoRollComponent::getNoteRowHeight() const noexcept
{
    return cellHeight;
}

void PianoRollComponent::setNotePreviewCallbacks(NotePreviewCallback noteOnCallbackIn,
                                                 NotePreviewCallback noteOffCallbackIn,
                                                 PreviewStopCallback stopPreviewCallbackIn)
{
    notePreviewOn = std::move(noteOnCallbackIn);
    notePreviewOff = std::move(noteOffCallbackIn);
    stopPreviewCallback = std::move(stopPreviewCallbackIn);
}

void PianoRollComponent::setToolModeChangeCallback(ToolModeChangeCallback toolModeChangeCallbackIn)
{
    toolModeChangeCallback = std::move(toolModeChangeCallbackIn);
}

void PianoRollComponent::setKeyHandlerCallback(KeyHandlerCallback keyHandlerCallbackIn)
{
    keyHandlerCallback = std::move(keyHandlerCallbackIn);
}

void PianoRollComponent::setZoomChangedCallback(ZoomChangedCallback zoomChangedCallbackIn)
{
    zoomChangedCallback = std::move(zoomChangedCallbackIn);
}

void PianoRollComponent::setRowHeightChangedCallback(RowHeightChangedCallback rowHeightChangedCallbackIn)
{
    rowHeightChangedCallback = std::move(rowHeightChangedCallbackIn);
}

int PianoRollComponent::viewPositionYForPitch(int pitch, int viewportHeight) const
{
    if (!showsNoteEditor() || viewportHeight <= 0)
        return 0;

    const auto targetRow = nearestVisibleRowForPitch(pitch);
    const auto targetCentreY = rulerHeight() + ((static_cast<float>(targetRow) + 0.5f) * cellHeight);
    const auto targetTopY = juce::roundToInt(targetCentreY - (static_cast<float>(viewportHeight) * 0.5f));
    const auto maxScrollY = juce::jmax(0, getHeight() - viewportHeight);
    return juce::jlimit(0, maxScrollY, targetTopY);
}

bool PianoRollComponent::copySelected() const
{
    const auto* pattern = currentPattern();
    if (pattern == nullptr || !hasSelectedNotes(*pattern))
        return false;

    std::vector<MidiNote> notes;
    for (const auto& note : pattern->notes)
    {
        if (note.selected)
            notes.push_back(note);
    }

    sortMidiNotes(notes);

    const auto clipboard = serialiseClipboardNotes(notes);
    if (clipboard.isEmpty())
        return false;

    juce::SystemClipboard::copyTextToClipboard(clipboard);
    return true;
}

bool PianoRollComponent::cutSelected()
{
    return copySelected() && deleteSelected();
}

void PianoRollComponent::writeNotes(const MidiPattern& edited, const juce::String& title)
{
    if (patternEdit)
    {
        patternEdit(edited, title);
        return;
    }
    auto updated = project();
    if (auto* target = findMidiPattern(updated, edited.id))
    {
        target->notes = edited.notes;
        projectWriter(updated, title.isNotEmpty(), title);
    }
}

bool PianoRollComponent::deleteSelected()
{
    const auto* source = currentPattern();
    if (!source) return false;
    auto pattern = *source;
    if (!hasSelectedNotes(pattern))
        return false;

    pattern.notes.erase(std::remove_if(pattern.notes.begin(),
                                        pattern.notes.end(),
                                        [] (const MidiNote& note) { return note.selected; }),
                         pattern.notes.end());
    writeNotes(pattern, "Delete Notes");
    return true;
}

bool PianoRollComponent::pasteClipboard()
{
    const auto* source = currentPattern();
    if (!source) return false;
    auto pattern = *source;

    std::vector<MidiNote> clipboardNotes;
    if (!parseClipboardNotes(juce::SystemClipboard::getTextFromClipboard(), clipboardNotes))
        return false;

    int destinationTick = 0;
    if (hasSelectedNotes(pattern))
    {
        bool sawSelected = false;
        for (const auto& note : pattern.notes)
        {
            if (!note.selected)
                continue;
            destinationTick = sawSelected ? juce::jmin(destinationTick, note.startTick) : note.startTick;
            sawSelected = true;
        }
        destinationTick += gridTick();
    }
    else if (!pattern.notes.empty())
    {
        for (const auto& note : pattern.notes)
            destinationTick = juce::jmax(destinationTick, note.startTick + note.durationTick);

        const auto step = gridTick();
        destinationTick = ((destinationTick + step - 1) / step) * step;
    }

    clearSelection(pattern);
    for (auto note : clipboardNotes)
    {
        note.startTick = juce::jmax(0, destinationTick + note.startTick);
        note.selected = true;
        pattern.notes.push_back(note);
    }

    sortMidiNotes(pattern.notes);

    writeNotes(pattern, "Paste Notes");
    return true;
}

bool PianoRollComponent::removeDuplicateNotes()
{
    const auto index = currentSectionIndex();
    auto updated = project();
    const auto* original = patternForSection(updated, index);
    if (original == nullptr) return false;
    auto pattern = *original;
    if (!mergeDuplicateNotes(pattern, hasSelectedNotes(pattern))) return false;
    replaceEditedPattern(updated, index, std::move(pattern));
    synchronisePatternClipsToTrackNotes(updated);
    projectWriter(updated, true, "Remove Duplicate Notes");
    repaint();
    return true;
}

bool PianoRollComponent::quantizeSelected()
{
    const auto sectionIndex = currentSectionIndex();
    auto updatedProject = project();
    auto* pattern = patternForSection(updatedProject, sectionIndex);
    if (pattern == nullptr || !hasSelectedNotes(*pattern))
        return false;

    const auto step = gridTick();
    auto edited = *pattern;
    const int length = juce::jmax(1,juce::jmin(edited.lengthTicks,updatedProject.midiSections[(size_t)sectionIndex].lengthTicks));
    for (auto& note : edited.notes)
    {
        if (!note.selected) continue;
        note.startTick = juce::jlimit(0,(length-1)/step,juce::roundToInt(note.startTick/double(step))) * step;
        note.durationTick = juce::jmin(length-note.startTick,juce::jmax(step,juce::roundToInt(note.durationTick/double(step))*step));
    }
    replaceEditedPattern(updatedProject,sectionIndex,std::move(edited));
    synchronisePatternClipsToTrackNotes(updatedProject);
    projectWriter(updatedProject, true, "Quantize Notes");
    return true;
}

bool PianoRollComponent::duplicateSelectedByGrid()
{
    const auto* sourcePattern = currentPattern();
    if (sourcePattern == nullptr || !hasSelectedNotes(*sourcePattern))
        return false;

    auto pattern = *sourcePattern;

    const auto step = gridTick();
    for (auto& note : pattern.notes)
        note.selected = false;

    std::vector<MidiNote> duplicates;
    for (const auto& note : sourcePattern->notes)
    {
        if (!note.selected)
            continue;

        auto duplicate = note;
        duplicate.startTick = juce::jmax(0, note.startTick + step);
        duplicate.selected = true;
        duplicates.push_back(std::move(duplicate));
    }

    pattern.notes.insert(pattern.notes.end(), duplicates.begin(), duplicates.end());
    sortMidiNotes(pattern.notes);
    writeNotes(pattern, "Duplicate Notes");
    return true;
}

bool PianoRollComponent::selectAllNotes()
{
    const auto* source = currentPattern();
    if (!source || source->notes.empty()) return false;
    auto pattern = *source;

    bool changed = false;
    for (auto& note : pattern.notes)
    {
        changed = changed || !note.selected;
        note.selected = true;
    }

    if (!changed)
        return false;

    writeNotes(pattern, {});
    return true;
}

void PianoRollComponent::paint(juce::Graphics& g)
{
    g.fillAll(kBackgroundColour);

    const auto contentBounds = getLocalBounds().toFloat();
    const auto pianoWidth = pitchLaneWidth();
    const auto headerHeight = rulerHeight();
    const auto& pitches = visiblePitches();
    const auto pitchCount = static_cast<int>(pitches.size());

    g.setColour(juce::Colour::fromRGB(13, 15, 19));
    g.fillRect(0.0f, 0.0f, pianoWidth, contentBounds.getHeight());

    if (showsNoteEditor())
    {
        for (int row = 0; row < pitchCount; ++row)
        {
            const auto pitch = pitches[(size_t)row];
            const auto y = headerHeight + (static_cast<float>(row) * cellHeight);
            if (y+cellHeight < g.getClipBounds().getY() || y > g.getClipBounds().getBottom()) continue;
            const auto laneColour = isBlackPitch(pitch) ? kBlackKeyLane : ((row % 2) == 0 ? kLaneDark : kLaneLight);

            g.setColour(laneColour);
            g.fillRect(pianoWidth, y, contentBounds.getWidth() - pianoWidth, cellHeight);

            g.setColour(isBlackPitch(pitch) ? juce::Colour::fromRGB(28, 32, 38) : juce::Colour::fromRGB(42, 48, 58));
            g.fillRect((float)playbackScroll.before, y, (float)keyboardWidth, cellHeight);

            g.setColour(juce::Colour::fromRGB(170, 180, 196));
            g.setFont(ui::font());
            g.drawText(pitchLabel(pitch),
                       playbackScroll.before + 4,
                       juce::roundToInt(y),
                       keyboardWidth - 8,
                       juce::roundToInt(cellHeight),
                       juce::Justification::centredLeft);

            g.setColour(juce::Colour::fromRGB(36, 42, 52));
            g.drawHorizontalLine(juce::roundToInt(y), pianoWidth, contentBounds.getWidth());
        }

        g.setColour(juce::Colour::fromRGB(18, 21, 28));
        g.fillRect(pianoWidth, 0.0f, contentBounds.getWidth() - pianoWidth, headerHeight);
    }
    g.setColour(juce::Colour::fromRGB(58, 66, 80));
    g.drawRect(contentBounds.toNearestInt(), 1);

    const auto clip = g.getClipBounds();
    const int firstTick = xToGridStartTick(float(clip.getX() - 40));
    const int totalTicks = juce::jmin(contentTickLength(), xToGridEndTick(float(clip.getRight() + 6)));
    const auto projectBarTicks = ticksPerBar(project());
    const auto projectBeatTicks = ticksPerTimeSignatureBeat(project());
    const auto step = gridTick();

    if (showsNoteEditor())
    {
        for (int tick = firstTick / projectBeatTicks * projectBeatTicks; tick <= totalTicks; tick += projectBeatTicks)
        {
            const auto x = tickToX(tick);
            const auto isBarLine = (tick % projectBarTicks) == 0;
            g.setColour(isBarLine ? kGridMajor : kGridMinor);
            g.drawVerticalLine(juce::roundToInt(x), 0.0f, contentBounds.getHeight());

            if (isBarLine)
            {
                g.setColour(juce::Colour::fromRGB(210, 216, 224));
                g.setFont(ui::font());
                g.drawText(juce::String((tick / projectBarTicks) + 1),
                           juce::roundToInt(x) + 3,
                           0,
                           30,
                           juce::roundToInt(headerHeight),
                           juce::Justification::centredLeft);
            }
        }

        if (step < projectBeatTicks)
        {
            for (int tick = (firstTick/step)*step; tick < totalTicks; tick += step)
            {
                if ((tick % projectBeatTicks) == 0)
                    continue;
                const auto x = tickToX(tick);
                g.setColour(kGridSnap);
                g.drawVerticalLine(juce::roundToInt(x), headerHeight, contentBounds.getHeight());
            }
        }

    }

    if (currentPattern() == nullptr)
    {
        g.setColour(juce::Colour::fromRGB(192, 199, 208));
        g.setFont(ui::sectionFont());
        g.drawFittedText("Select or create a pattern clip in the sequencer.",
                         getLocalBounds().reduced(24),
                         juce::Justification::centred,
                         2);
        return;
    }

    const auto* existingTrack = currentTrack();
    if (!existingTrack) return;
    const auto& track = *existingTrack;
    const auto trackIndex = currentTrackIndex();
    const auto trackColour = trackDisplayColour(track, trackIndex).interpolatedWith(juce::Colours::white, 0.33f);
    if (showsNoteEditor())
    {
        for (const auto& note : drawingPattern().notes)
        {
            if (note.startTick > totalTicks || note.startTick + note.durationTick < firstTick) continue;
            const auto found=std::find(pitches.begin(),pitches.end(),note.pitch);
            if (found==pitches.end()) continue;
            juce::Rectangle<float> rect(tickToX(note.startTick),headerHeight+(float)(found-pitches.begin())*cellHeight,
                                         juce::jmax(1.f,tickToX(note.startTick+note.durationTick)-tickToX(note.startTick)),cellHeight);
            if (!rect.intersects(clip.toFloat())) continue;
            if (rect.isEmpty())
                continue;
            const auto velocityShade = juce::jmap(static_cast<float>(juce::jlimit(1, 127, note.velocity)),
                                                  1.0f,
                                                  127.0f,
                                                  0.48f,
                                                  1.06f);
            const auto shadedColour = trackColour.withMultipliedBrightness(velocityShade);
            const auto fill = note.selected ? shadedColour.brighter(0.18f)
                                            : shadedColour.withAlpha(0.88f);
            const auto outline = note.selected ? kSelectionOutline : shadedColour.darker(0.7f);

            g.setColour(fill);
            g.fillRoundedRectangle(rect.reduced(1.0f, 1.0f), 3.0f);
            g.setColour(outline);
            g.drawRoundedRectangle(rect.reduced(1.0f, 1.0f), 3.0f, note.selected ? 2.0f : 1.0f);
        }
    }

    if (showsControllerEditor())
    {
        const auto controllerHeader = controllerHeaderBounds();
        const auto controllerLane = controllerLaneBounds();
        g.setColour(kControllerHeader);
        g.fillRect(controllerHeader);
        g.setColour(kControllerLaneBackground);
        g.fillRect(controllerLane);
        g.setColour(juce::Colour::fromRGB(40, 46, 56));
        g.drawHorizontalLine(juce::roundToInt(controllerHeader.getY()), 0.0f, static_cast<float>(getWidth()));
        g.drawHorizontalLine(juce::roundToInt(controllerHeader.getBottom()), 0.0f, static_cast<float>(getWidth()));

        const auto controllerBounds = controllerTargetBounds();
        g.setColour(juce::Colour::fromRGB(170, 180, 196));
        g.setFont(ui::font());
        g.drawText(juce::String(controllerBounds.second, controllerTargetEditsVelocity() || controllerTargetEditsPatternLane() ? 0 : 2),
                   playbackScroll.before + 4,
                   juce::roundToInt(controllerLane.getY() + 2.0f),
                   keyboardWidth - 8,
                   18,
                   juce::Justification::centredLeft);
        g.drawText(juce::String(controllerBounds.first, controllerTargetEditsVelocity() || controllerTargetEditsPatternLane() ? 0 : 2),
                   playbackScroll.before + 4,
                   juce::roundToInt(controllerLane.getBottom() - 20.0f),
                   keyboardWidth - 8,
                   18,
                   juce::Justification::centredLeft);

        for (int guideIndex = 0; guideIndex <= 4; ++guideIndex)
        {
            const auto y = juce::jmap(static_cast<float>(guideIndex), 0.0f, 4.0f, controllerLane.getY(), controllerLane.getBottom());
            g.setColour(guideIndex == 0 || guideIndex == 4 ? kGridMajor : kControllerLaneGrid);
            g.drawHorizontalLine(juce::roundToInt(y), pitchLaneWidth(), static_cast<float>(getWidth()));
        }

        for (int tick = firstTick / projectBeatTicks * projectBeatTicks; tick <= totalTicks; tick += projectBeatTicks)
        {
            const auto x = tickToX(tick);
            g.setColour((tick % projectBarTicks) == 0 ? kGridMajor : kGridMinor);
            g.drawVerticalLine(juce::roundToInt(x), controllerHeader.getY(), controllerLane.getBottom());
        }

        if (step < projectBeatTicks)
        {
            for (int tick = (firstTick/step)*step; tick < totalTicks; tick += step)
            {
                if ((tick % projectBeatTicks) == 0)
                    continue;
                const auto x = tickToX(tick);
                g.setColour(kGridSnap);
                g.drawVerticalLine(juce::roundToInt(x), controllerLane.getY(), controllerLane.getBottom());
            }
        }

        if (controllerTargetEditsVelocity())
        {
            for (const auto& note : drawingPattern().notes)
            {
                if (note.startTick > totalTicks || note.startTick + note.durationTick < firstTick) continue;
                auto bar = controllerBarRect(note, controllerLane).getIntersection(controllerLane);
                if (!bar.intersects(clip.toFloat().expanded(2.0f))) continue;
                if (bar.isEmpty())
                    continue;

                g.setColour(note.selected ? trackColour.brighter(0.2f) : trackColour.withAlpha(0.75f));
                if (bar.getWidth() <= 7.0f)
                {
                    // Tiny bars have no room for a separate rounded outline.
                    const auto stem = bar.reduced(0.5f, 0.0f);
                    g.fillRect(stem);
                    if (note.selected)
                    {
                        g.setColour(kSelectionOutline);
                        g.drawRect(stem, 1.0f);
                    }
                    continue;
                }
                g.fillRoundedRectangle(bar.reduced(0.5f, 0.0f), 2.0f);
                g.setColour(note.selected ? kSelectionOutline : trackColour.darker(0.7f));
                g.drawRoundedRectangle(bar.reduced(0.5f, 0.0f), 2.0f, note.selected ? 1.5f : 1.0f);
            }
        }
        else
        {
            const auto points = displayedControllerPoints();
            if (!points.empty())
            {
                juce::Path fillPath;
                juce::Path strokePath;

                const auto firstX = tickToX(points.front().tick);
                const auto firstY = yForControllerValue(points.front().value);
                fillPath.startNewSubPath(firstX, controllerLane.getBottom());
                fillPath.lineTo(firstX, firstY);
                strokePath.startNewSubPath(firstX, firstY);

                for (size_t pointIndex = 1; pointIndex < points.size(); ++pointIndex)
                {
                    const auto x = tickToX(points[pointIndex].tick);
                    const auto y = yForControllerValue(points[pointIndex].value);
                    fillPath.lineTo(x, y);
                    strokePath.lineTo(x, y);
                }

                const auto lastX = tickToX(points.back().tick);
                fillPath.lineTo(lastX, controllerLane.getBottom());
                fillPath.closeSubPath();

                g.setColour(kControllerLaneValueFill);
                g.fillPath(fillPath);
                g.setColour(kControllerLaneValue);
                g.strokePath(strokePath, juce::PathStrokeType(2.0f));

                for (const auto& point : points)
                {
                    const auto x = tickToX(point.tick);
                    const auto y = yForControllerValue(point.value);
                    g.setColour(kControllerLanePoint);
                    g.fillEllipse(x - 3.0f, y - 3.0f, 6.0f, 6.0f);
                    g.setColour(kControllerLaneValue.darker(0.3f));
                    g.drawEllipse(x - 3.0f, y - 3.0f, 6.0f, 6.0f, 1.0f);
                }
            }
        }
    }

    if (previewActive && interaction == Interaction::marqueeSelect && !marqueeRect.isEmpty())
    {
        auto drawRect = marqueeRect.getIntersection(controllerLaneInteraction ? controllerLaneBounds() : noteGridBounds()).reduced(0.5f);
        if (!drawRect.isEmpty())
        {
            g.setColour(kMarqueeFill);
            g.fillRect(drawRect);
            g.setColour(kMarqueeOutline);
            g.drawRect(drawRect, 1.5f);
        }
    }
    if (showsNoteEditor()) drawRuler(g);
    else if (const auto* section = currentSection())
    {
        const int tick = project().playheadTick - section->startTick;
        if (tick >= 0)
        {
            g.setColour(kPlayheadColour);
            g.drawVerticalLine(juce::roundToInt(tickToX(tick)), controllerLaneBounds().getY(), (float)getHeight());
        }
    }
}

void PianoRollComponent::moved()
{
    const int next=juce::jmax(0,-getY());
    if(next==rulerY)return;
    repaint(0,rulerY,getWidth(),26);
    rulerY=next;
    repaint(0,rulerY,getWidth(),26);
}

bool PianoRollComponent::isEditingTimeline() const
{
    if (interaction != Interaction::none || previewActive || pitchLanePreviewActive) return true;
    if (auto* view = findParentComponentOfClass<juce::Viewport>())
        return view->isMouseButtonDown(true);
    return false;
}

void PianoRollComponent::chasePlayhead(bool chase, int sharedCentre)
{
    if (isEditingTimeline()) return;
    const auto* section = chase ? currentSection() : nullptr;
    playbackScroll.update(*this, section ? LocatorMode::chase : LocatorMode::off, keyboardWidth,
                          [this] { updateContentSize(); },
                          [this, section] { return tickToX(project().playheadTick - section->startTick); },
                          sharedCentre);
}

void PianoRollComponent::repaintPlayback(int previousTick)
{
    repaintMarker(previousTick);
    repaintMarker(project().playheadTick);
    if (!showsNoteEditor()) return;
    // Include the ruler's left/right arrows when the cursor leaves the viewport.
    if (auto* viewport=findParentComponentOfClass<juce::Viewport>())
    {
        const auto area=viewport->getViewArea();
        repaint(area.getX(),rulerY,20,26);
        repaint(area.getRight()-20,rulerY,20,26);
    }
}

void PianoRollComponent::repaintMarker(int tick)
{
    if (const auto* section=currentSection())
        repaint(juce::roundToInt(tickToX(juce::jmax(0,tick-section->startTick)))-18,0,37,getHeight());
}

void PianoRollComponent::drawRuler(juce::Graphics& g)
{
    const auto* section=currentSection();
    if (!section) return;
    const auto& song=project();
    const int bar=ticksPerBar(song);
    const auto clip=g.getClipBounds();
    const auto y=(float)rulerY;
    const int start=section->startTick;
    g.setColour(juce::Colour(0xff111820));
    g.fillRect(0,rulerY,getWidth(),(int)rulerHeight());
    g.setFont(ui::font());
    g.setColour(juce::Colour(0xffb4c3d1));
    g.drawText("BAR",playbackScroll.before+5,rulerY,45,24,juce::Justification::centredLeft);
    int skip=1;
    while (durationToWidth(bar*skip)<43.f && skip<64) skip*=2;
    const auto from=juce::jmax(0,(int)((clip.getX()-pitchLaneWidth()-45)*kTicksPerBeat/cellWidth));
    for (int tick=(from/(bar*skip))*bar*skip; tick<=contentTickLength();tick+=bar*skip)
    {
        const int x=juce::roundToInt(tickToX(tick));
        if(x>clip.getRight())break;
        g.setColour(kGridMajor);g.drawVerticalLine(x,y,y+rulerHeight());
        g.setColour(juce::Colour(0xffced5df));
        g.drawText(juce::String(1+(tick+start)/bar),x+5,rulerY,42,24,juce::Justification::centredLeft);
    }
    const auto* vp=findParentComponentOfClass<juce::Viewport>();
    const float edge=vp ? (float)vp->getViewPositionX() : 0.f;
    const float end=vp ? edge+vp->getMaximumVisibleWidth() : (float)getWidth();
    const auto flag=[&](Interaction type,int tick,juce::Colour colour)
    {
        if(interaction==type && markerTick>=0)tick=markerTick;
        const float x=tickToX(tick-start);
        const bool before=tick<start || x<edge;
        const bool after=x>end;
        juce::Path p;
        if(before || after)
        {
            if(type!=Interaction::movePlayhead) return;
            const float side=before ? juce::jmax(edge+2.f,pitchLaneWidth()-13.f) : end-2.f;
            const float base=side+(before?9.f:-9.f);
            p.addTriangle(side,y+13,base,y+6,base,y+20);
        }
        else
        {
            g.setColour(colour);
            g.drawVerticalLine(juce::roundToInt(x),y,(float)getHeight());
            if(type==Interaction::movePlayhead)p.addTriangle(x-8,y+13,x+8,y+13,x,y+24);
            else p.addTriangle(x,y+1,x+(type==Interaction::moveLeftLocator?14.f:-14.f),y+1,x,y+12);
        }
        g.setColour(juce::Colours::black);g.strokePath(p,juce::PathStrokeType(2));
        g.setColour(colour);g.fillPath(p);
    };
    flag(Interaction::moveLeftLocator,song.leftLocatorTick,kLeftLocatorColour);
    flag(Interaction::moveRightLocator,song.rightLocatorTick,kRightLocatorColour);
    flag(Interaction::movePlayhead,song.playheadTick,kPlayheadColour);
}

void PianoRollComponent::resized()
{
    updateContentSize();

    if (showsControllerEditor())
    {
        auto headerBounds = controllerHeaderBounds().toNearestInt().reduced(8, 4);
        controllerTargetLabel.setBounds(headerBounds.removeFromLeft(36));
        controllerTargetButton.setBounds(headerBounds.removeFromLeft(260));
    }
    else
    {
        controllerTargetLabel.setBounds({});
        controllerTargetButton.setBounds({});
    }
}

void PianoRollComponent::mouseMove(const juce::MouseEvent& event)
{
    updateCursorForPosition(event.position);
}

void PianoRollComponent::mouseDown(const juce::MouseEvent& event)
{
    if (event.position.x < playbackScroll.before) return;
    if (!currentPattern()) return;
    if (showsNoteEditor() && event.position.y>=rulerY && event.position.y<rulerY+rulerHeight())
    {
        const auto hit=hitTestTransportMarker(event.position);
        if (event.position.x < pitchLaneWidth()-14.f) return;
        grabKeyboardFocus();
        interaction=event.mods.isShiftDown()?Interaction::moveLeftLocator
            : (event.mods.isAltDown() || event.mods.isRightButtonDown())?Interaction::moveRightLocator
            : hit==Interaction::none?Interaction::movePlayhead:hit;
        const auto& song=project();
        markerTick=interaction==Interaction::moveLeftLocator?song.leftLocatorTick:
                   interaction==Interaction::moveRightLocator?song.rightLocatorTick:song.playheadTick;
        markerOffset=hit==interaction?event.position.x-tickToX(markerTick-currentSection()->startTick):0.f;
        if(hit!=interaction)mouseDrag(event);
        return;
    }
    if (event.mods.isPopupMenu())
    {
        showContextMenu(event.getScreenPosition());
        return;
    }

    if (event.position.x <= pitchLaneWidth()
        && event.position.y > rulerHeight()
        && event.position.y < noteGridBounds().getBottom()
        && event.mods.isLeftButtonDown())
    {
        pitchLanePreviewActive = true;
        startPreviewNote(pitchForY(event.position.y));
        return;
    }

    grabKeyboardFocus();
    pitchLanePreviewActive = false;

    const bool controller = isControllerLanePosition(event.position);
    const bool editLane = controller && !controllerTargetEditsVelocity();
    laneSection = editLane ? currentSectionIndex() : -1;
    if (editLane)
    {
        const auto* lane = currentControllerLane();
        laneStart = lane ? *lane : AutomationLane{};
        laneStart.target = currentControllerTarget();
        lanePreview = laneStart;
    }
    singlePatternGesture = patternEdit || editLane;
    if (singlePatternGesture)
    {
        gestureStart = *currentPattern();
        gesturePreview = gestureStart;
    }
    else
    {
        beforeProject = project();
        previewProject = beforeProject;
    }
    previewActive = true;
    previewDirty = false;
    activeNoteIndex = -1;
    interaction = Interaction::none;
    controllerLaneInteraction = false;
    marqueeRect = {};
    drawPathPoints.clear();
    selectedSnapshots.clear();

    auto* previewPattern = singlePatternGesture ? &gesturePreview : patternForSection(previewProject, currentSectionIndex());
    if (previewPattern == nullptr)
    {
        previewActive = false;
        return;
    }

    juce::String edge;
    const auto noteIndex = controller ? -1 : hitTestNote(event.position, edge);
    anchorGridTick = xToGridStartTick(event.position.x);
    anchorPitchRow = controller ? 0 : pitchRowForY(event.position.y);
    anchorControllerValue = controllerValueForY(event.position.y);

    if (controller
        && event.mods.isLeftButtonDown()
        && event.position.x > pitchLaneWidth())
    {
        controllerLaneInteraction = true;

        if (toolMode == EditorToolMode::selection && controllerTargetEditsVelocity())
        {
            marqueeStart = controllerLaneBounds().getConstrainedPoint(event.position);
            marqueeRect = juce::Rectangle<float>(marqueeStart.x, marqueeStart.y, 0.0f, 0.0f);
            interaction = Interaction::marqueeSelect;
        }
        else if (toolMode == EditorToolMode::pencil)
        {
            interaction = Interaction::drawShape;
            shapeAmplitudeRows = 6;
            shapeFrequencyCycles = 1;
            changedVelocities = 0;
            lastControllerTick = anchorGridTick;
            lastControllerValue = anchorControllerValue;
            rebuildControllerPreview(event.position, false);
            previewDirty = true;
            if (controllerTargetEditsVelocity())
                return;
        }
        else
        {
            previewActive = false;
            previewDirty = false;
            interaction = Interaction::none;
        }

        repaint();
        return;
    }

    if (toolMode == EditorToolMode::eraser
        && event.mods.isLeftButtonDown()
        && noteGridBounds().contains(event.position))
    {
        clearSelection(*previewPattern);
        interaction = Interaction::erase;
        const auto constrainedPoint = noteGridBounds().getConstrainedPoint(event.position);
        drawPathPoints.push_back(constrainedPoint);
        previewDirty = eraseNotesAtPosition(*previewPattern, constrainedPoint);
        repaint();
        return;
    }

    if (noteIndex >= 0)
    {
        if (toolMode == EditorToolMode::scissors && event.mods.isLeftButtonDown())
        {
            previewActive = false;
            previewDirty = false;
            interaction = Interaction::none;
            if (splitClickedNoteAtTick(noteIndex, xToGridStartTick(event.position.x)))
                refreshFromModel();
            else
                repaint();
            return;
        }

        if (toolMode == EditorToolMode::glue && event.mods.isLeftButtonDown())
        {
            previewActive = false;
            previewDirty = false;
            interaction = Interaction::none;
            if (glueSelectedOrClickedNotes(noteIndex))
                refreshFromModel();
            else
                repaint();
            return;
        }

        if (!previewPattern->notes[static_cast<size_t>(noteIndex)].selected)
            selectSingleNote(*previewPattern, noteIndex);

        activeNoteIndex = noteIndex;
        anchorNoteStartTick = previewPattern->notes[static_cast<size_t>(noteIndex)].startTick;
        anchorNoteEndTick = anchorNoteStartTick + previewPattern->notes[static_cast<size_t>(noteIndex)].durationTick;

        for (int index = 0; index < static_cast<int>(previewPattern->notes.size()); ++index)
        {
            const auto& note = previewPattern->notes[static_cast<size_t>(index)];
            if (!note.selected)
                continue;
            selectedSnapshots.push_back({ index, note.startTick, note.pitch, note.durationTick });
        }

        if (edge == "left")
            interaction = Interaction::resizeLeft;
        else if (edge == "right")
            interaction = Interaction::resizeRight;
        else
            interaction = Interaction::drag;
    }
    else if (toolMode == EditorToolMode::pencil
             && event.mods.isLeftButtonDown()
             && event.position.x > pitchLaneWidth()
             && event.position.y > rulerHeight())
    {
        clearSelection(*previewPattern);

        if (pencilDrawMode == PencilDrawMode::step)
        {
            std::vector<int> insertedIndices;
            const auto noteStartTick = xToGridStartTick(event.position.x);
            const auto notePitch = pitchForY(event.position.y);
            insertNotesForCurrentMode(*previewPattern,
                                      noteStartTick,
                                      notePitch,
                                      noteLengthTick(),
                                      100,
                                      true,
                                      &insertedIndices);
            activeNoteIndex = insertedIndices.empty() ? -1 : insertedIndices.front();
            anchorNoteStartTick = noteStartTick;
            anchorNoteEndTick = noteStartTick + noteLengthTick();
            for (const auto index : insertedIndices)
            {
                const auto& note = previewPattern->notes[static_cast<size_t>(index)];
                selectedSnapshots.push_back({ index, note.startTick, note.pitch, note.durationTick });
            }
            interaction = Interaction::create;
            previewDirty = true;
            startPreviewNote(notePitch, 100);
        }
        else
        {
            interaction = Interaction::drawShape;
            shapeAmplitudeRows = 6;
            shapeFrequencyCycles = 1;
            drawPathPoints.push_back(event.position);
            rebuildShapePreview(event.position, false);
            previewDirty = true;
            startPreviewNote(pitchForY(event.position.y), 100);
        }
    }
    else if (toolMode == EditorToolMode::selection
             && event.mods.isLeftButtonDown()
             && event.position.x > pitchLaneWidth()
             && event.position.y > rulerHeight())
    {
        clearSelection(*previewPattern);
        marqueeStart = noteGridBounds().getConstrainedPoint(event.position);
        marqueeRect = juce::Rectangle<float>(marqueeStart.x, marqueeStart.y, 0.0f, 0.0f);
        interaction = Interaction::marqueeSelect;
    }
    else
    {
        clearSelection(*previewPattern);
    }

    repaint();
}

void PianoRollComponent::showContextMenu(juce::Point<int> screenPosition)
{
    juce::PopupMenu menu;

    const auto* pattern = currentPattern();
    const bool hasPattern = pattern != nullptr;
    const bool hasSelection = hasPattern && hasSelectedNotes(*pattern);
    std::vector<MidiNote> clipboardNotes;
    const bool canPaste = parseClipboardNotes(juce::SystemClipboard::getTextFromClipboard(), clipboardNotes);

    enum MenuItemIds
    {
        menuToolPencil = 1,
        menuToolSelect,
        menuToolScissors,
        menuToolGlue,
        menuToolEraser,
        menuDrawSingle,
        menuDrawBrush,
        menuDrawLine,
        menuDrawBox,
        menuDrawSine,
        menuDrawSquare,
        menuDrawSaw,
        menuDrawTriangle,
        menuDrawCircle,
        menuDrawNoise,
        menuInsertSingle,
        menuInsertMajorTriad,
        menuInsertMinorTriad,
        menuInsertMajorFifth,
        menuInsertMinorFifth,
        menuInsertMajorSeventh,
        menuInsertMinorSeventh,
        menuInsertDominantSeventh,
        menuInsertSuspended2,
        menuInsertSuspended4,
        menuInsertResolvedMajor,
        menuInsertResolvedMinor,
        menuEditCut,
        menuEditCopy,
        menuEditPaste,
        menuEditDelete,
        menuEditDuplicate,
        menuEditQuantize,
        menuEditCleanNotes,
        menuEditSelectAll
    };

    menu.addItem(menuToolSelect, "Select", true, toolMode == EditorToolMode::selection);
    menu.addItem(menuToolPencil, "Pencil", true, toolMode == EditorToolMode::pencil);
    menu.addItem(menuToolScissors, "Scissors", true, toolMode == EditorToolMode::scissors);
    menu.addItem(menuToolGlue, "Glue", true, toolMode == EditorToolMode::glue);
    menu.addItem(menuToolEraser, "Eraser", true, toolMode == EditorToolMode::eraser);
    juce::PopupMenu drawMenu;
    drawMenu.addItem(menuDrawSingle, pencilDrawModeLabel(PencilDrawMode::step), true, pencilDrawMode == PencilDrawMode::step);
    drawMenu.addItem(menuDrawBrush, pencilDrawModeLabel(PencilDrawMode::brush), true, pencilDrawMode == PencilDrawMode::brush);
    drawMenu.addItem(menuDrawLine, pencilDrawModeLabel(PencilDrawMode::line), true, pencilDrawMode == PencilDrawMode::line);
    drawMenu.addItem(menuDrawBox, pencilDrawModeLabel(PencilDrawMode::box), true, pencilDrawMode == PencilDrawMode::box);
    drawMenu.addItem(menuDrawSine, pencilDrawModeLabel(PencilDrawMode::sine), true, pencilDrawMode == PencilDrawMode::sine);
    drawMenu.addItem(menuDrawSquare, pencilDrawModeLabel(PencilDrawMode::square), true, pencilDrawMode == PencilDrawMode::square);
    drawMenu.addItem(menuDrawSaw, pencilDrawModeLabel(PencilDrawMode::saw), true, pencilDrawMode == PencilDrawMode::saw);
    drawMenu.addItem(menuDrawTriangle, pencilDrawModeLabel(PencilDrawMode::triangle), true, pencilDrawMode == PencilDrawMode::triangle);
    drawMenu.addItem(menuDrawCircle, pencilDrawModeLabel(PencilDrawMode::circle), true, pencilDrawMode == PencilDrawMode::circle);
    drawMenu.addItem(menuDrawNoise, pencilDrawModeLabel(PencilDrawMode::noise), true, pencilDrawMode == PencilDrawMode::noise);
    menu.addSubMenu("Pencil Shape", drawMenu, true);

    juce::PopupMenu insertMenu;
    insertMenu.addItem(menuInsertSingle, pianoRollInsertModeLabel(PianoRollInsertMode::singleNote), true, insertMode == PianoRollInsertMode::singleNote);
    insertMenu.addItem(menuInsertMajorTriad, pianoRollInsertModeLabel(PianoRollInsertMode::majorTriad), true, insertMode == PianoRollInsertMode::majorTriad);
    insertMenu.addItem(menuInsertMinorTriad, pianoRollInsertModeLabel(PianoRollInsertMode::minorTriad), true, insertMode == PianoRollInsertMode::minorTriad);
    insertMenu.addItem(menuInsertMajorFifth, pianoRollInsertModeLabel(PianoRollInsertMode::majorFifth), true, insertMode == PianoRollInsertMode::majorFifth);
    insertMenu.addItem(menuInsertMinorFifth, pianoRollInsertModeLabel(PianoRollInsertMode::minorFifth), true, insertMode == PianoRollInsertMode::minorFifth);
    insertMenu.addItem(menuInsertMajorSeventh, pianoRollInsertModeLabel(PianoRollInsertMode::majorSeventh), true, insertMode == PianoRollInsertMode::majorSeventh);
    insertMenu.addItem(menuInsertMinorSeventh, pianoRollInsertModeLabel(PianoRollInsertMode::minorSeventh), true, insertMode == PianoRollInsertMode::minorSeventh);
    insertMenu.addItem(menuInsertDominantSeventh, pianoRollInsertModeLabel(PianoRollInsertMode::dominantSeventh), true, insertMode == PianoRollInsertMode::dominantSeventh);
    insertMenu.addItem(menuInsertSuspended2, pianoRollInsertModeLabel(PianoRollInsertMode::suspended2), true, insertMode == PianoRollInsertMode::suspended2);
    insertMenu.addItem(menuInsertSuspended4, pianoRollInsertModeLabel(PianoRollInsertMode::suspended4), true, insertMode == PianoRollInsertMode::suspended4);
    insertMenu.addItem(menuInsertResolvedMajor, pianoRollInsertModeLabel(PianoRollInsertMode::resolvedMajor), true, insertMode == PianoRollInsertMode::resolvedMajor);
    insertMenu.addItem(menuInsertResolvedMinor, pianoRollInsertModeLabel(PianoRollInsertMode::resolvedMinor), true, insertMode == PianoRollInsertMode::resolvedMinor);
    menu.addSubMenu("Chord / Insert", insertMenu, true);
    menu.addSeparator();
    menu.addSectionHeader("Notes");
    menu.addItem(menuEditCut, "Cut", hasSelection);
    menu.addItem(menuEditCopy, "Copy", hasSelection);
    menu.addItem(menuEditPaste, "Paste", canPaste && hasPattern);
    menu.addItem(menuEditDelete, "Delete", hasSelection);
    menu.addItem(menuEditDuplicate, "Duplicate", hasSelection);
    menu.addItem(menuEditQuantize, "Quantize", hasSelection);
    menu.addItem(menuEditCleanNotes, hasSelection ? "Remove Duplicate Notes" : "Remove Duplicate Notes in Pattern",
                 hasPattern && pattern->notes.size() > 1);
    menu.addItem(menuEditSelectAll, "Select All", hasPattern && !pattern->notes.empty());

    menu.showMenuAsync(juce::PopupMenu::Options().withTargetScreenArea(juce::Rectangle<int>(screenPosition.x, screenPosition.y, 1, 1)),
                       [safeThis = juce::Component::SafePointer<PianoRollComponent>(this)] (int result)
                       {
                           if (safeThis == nullptr || result == 0)
                               return;

                           switch (result)
                           {
                                case menuToolPencil:
                                    if (safeThis->toolModeChangeCallback != nullptr)
                                        safeThis->toolModeChangeCallback(EditorToolMode::pencil);
                                    else
                                        safeThis->setToolMode(EditorToolMode::pencil);
                                    safeThis->refreshFromModel();
                                    break;

                                case menuToolSelect:
                                    if (safeThis->toolModeChangeCallback != nullptr)
                                        safeThis->toolModeChangeCallback(EditorToolMode::selection);
                                    else
                                        safeThis->setToolMode(EditorToolMode::selection);
                                    safeThis->refreshFromModel();
                                    break;

                                case menuToolScissors:
                                    if (safeThis->toolModeChangeCallback != nullptr)
                                        safeThis->toolModeChangeCallback(EditorToolMode::scissors);
                                    else
                                        safeThis->setToolMode(EditorToolMode::scissors);
                                    safeThis->refreshFromModel();
                                    break;

                                case menuToolGlue:
                                    if (safeThis->toolModeChangeCallback != nullptr)
                                        safeThis->toolModeChangeCallback(EditorToolMode::glue);
                                    else
                                        safeThis->setToolMode(EditorToolMode::glue);
                                    safeThis->refreshFromModel();
                                    break;

                                case menuToolEraser:
                                    if (safeThis->toolModeChangeCallback != nullptr)
                                        safeThis->toolModeChangeCallback(EditorToolMode::eraser);
                                    else
                                        safeThis->setToolMode(EditorToolMode::eraser);
                                    safeThis->refreshFromModel();
                                    break;

                                case menuDrawSingle: safeThis->pencilDrawMode = PencilDrawMode::step; break;
                                case menuDrawBrush: safeThis->pencilDrawMode = PencilDrawMode::brush; break;
                                case menuDrawLine: safeThis->pencilDrawMode = PencilDrawMode::line; break;
                                case menuDrawBox: safeThis->pencilDrawMode = PencilDrawMode::box; break;
                                case menuDrawSine: safeThis->pencilDrawMode = PencilDrawMode::sine; break;
                                case menuDrawSquare: safeThis->pencilDrawMode = PencilDrawMode::square; break;
                                case menuDrawSaw: safeThis->pencilDrawMode = PencilDrawMode::saw; break;
                                case menuDrawTriangle: safeThis->pencilDrawMode = PencilDrawMode::triangle; break;
                                case menuDrawCircle: safeThis->pencilDrawMode = PencilDrawMode::circle; break;
                                case menuDrawNoise: safeThis->pencilDrawMode = PencilDrawMode::noise; break;

                                case menuInsertSingle: safeThis->insertMode = PianoRollInsertMode::singleNote; break;
                                case menuInsertMajorTriad: safeThis->insertMode = PianoRollInsertMode::majorTriad; break;
                                case menuInsertMinorTriad: safeThis->insertMode = PianoRollInsertMode::minorTriad; break;
                                case menuInsertMajorFifth: safeThis->insertMode = PianoRollInsertMode::majorFifth; break;
                                case menuInsertMinorFifth: safeThis->insertMode = PianoRollInsertMode::minorFifth; break;
                                case menuInsertMajorSeventh: safeThis->insertMode = PianoRollInsertMode::majorSeventh; break;
                                case menuInsertMinorSeventh: safeThis->insertMode = PianoRollInsertMode::minorSeventh; break;
                                case menuInsertDominantSeventh: safeThis->insertMode = PianoRollInsertMode::dominantSeventh; break;
                                case menuInsertSuspended2: safeThis->insertMode = PianoRollInsertMode::suspended2; break;
                                case menuInsertSuspended4: safeThis->insertMode = PianoRollInsertMode::suspended4; break;
                                case menuInsertResolvedMajor: safeThis->insertMode = PianoRollInsertMode::resolvedMajor; break;
                                case menuInsertResolvedMinor: safeThis->insertMode = PianoRollInsertMode::resolvedMinor; break;

                               case menuEditCut:
                                   safeThis->cutSelected();
                                   break;

                               case menuEditCopy:
                                   safeThis->copySelected();
                                   break;

                               case menuEditPaste:
                                   safeThis->pasteClipboard();
                                   break;

                               case menuEditDelete:
                                   safeThis->deleteSelected();
                                   break;

                               case menuEditDuplicate:
                                   safeThis->duplicateSelectedByGrid();
                                   break;

                               case menuEditQuantize:
                                   safeThis->quantizeSelected();
                                   break;

                               case menuEditCleanNotes:
                                   safeThis->removeDuplicateNotes();
                                   break;

                               case menuEditSelectAll:
                                   safeThis->selectAllNotes();
                                   break;

                               default:
                                   break;
                           }
                       });
}

void PianoRollComponent::mouseDrag(const juce::MouseEvent& event)
{
    if (pitchLanePreviewActive)
    {
        updatePreviewNotePitch(pitchForY(event.position.y));
        return;
    }

    if (markerTick >= 0)
    {
        const auto* section=currentSection();
        if (!section) return;
        const auto& song=project();
        int tick=section->startTick+xToGridStartTick(event.position.x-markerOffset+gridWidthPixels()*.5f);
        if(interaction==Interaction::moveLeftLocator)tick=juce::jmin(tick,juce::jmax(0,song.rightLocatorTick-gridTick()));
        else if(interaction==Interaction::moveRightLocator)tick=juce::jmax(song.leftLocatorTick+gridTick(),tick);
        else tick=juce::jlimit(song.leftLocatorTick,song.rightLocatorTick,tick);
        if(tick!=markerTick)
        {
            repaintMarker(markerTick);
            markerTick=tick;
            repaintMarker(tick);
            repaint(0,rulerY,getWidth(),25);
        }
        return;
    }
    if (!previewActive) return;
    auto* previewPattern = singlePatternGesture ? &gesturePreview : patternForSection(previewProject, currentSectionIndex());
    if (previewPattern == nullptr)
        return;

    if (interaction == Interaction::marqueeSelect)
    {
        const auto current = (controllerLaneInteraction ? controllerLaneBounds() : noteGridBounds()).getConstrainedPoint(event.position);
        const auto left = juce::jmin(marqueeStart.x, current.x);
        const auto top = juce::jmin(marqueeStart.y, current.y);
        const auto right = juce::jmax(marqueeStart.x, current.x);
        const auto bottom = juce::jmax(marqueeStart.y, current.y);
        marqueeRect = { left, top, right - left, bottom - top };

        if (controllerLaneInteraction && controllerTargetEditsVelocity())
        {
            const auto lane = controllerLaneBounds();
            for (auto& note : previewPattern->notes)
                note.selected = controllerBarRect(note, lane).intersects(marqueeRect);
        }
        else
        {
            for (auto& note : previewPattern->notes)
                note.selected = noteRect(note).intersects(marqueeRect);
        }

        repaint();
        return;
    }

    if (controllerLaneInteraction)
    {
        if (interaction == Interaction::drawShape)
        {
            rebuildControllerPreview(event.position, event.mods.isShiftDown());
            previewDirty = true;
            if (!controllerTargetEditsVelocity())
                repaint();
        }
        return;
    }

    if (interaction == Interaction::drag)
    {
        const auto deltaTick = xToGridStartTick(event.position.x) - anchorGridTick;
        const auto deltaRows = pitchRowForY(event.position.y) - anchorPitchRow;

        for (const auto& snapshot : selectedSnapshots)
        {
            auto& note = previewPattern->notes[static_cast<size_t>(snapshot.index)];
            note.startTick = juce::jmax(0, snapshot.startTick + deltaTick);
            note.pitch = transposePitchByVisibleRows(snapshot.pitch, deltaRows);
            note.durationTick = juce::jmax(1, snapshot.durationTick);
        }

        previewDirty = true;
        repaint();
        return;
    }

    if (interaction == Interaction::erase)
    {
        const auto currentPoint = noteGridBounds().getConstrainedPoint(event.position);
        const auto startPoint = drawPathPoints.empty() ? currentPoint : drawPathPoints.back();
        previewDirty = eraseNotesAlongPath(*previewPattern, startPoint, currentPoint) || previewDirty;
        drawPathPoints.clear();
        drawPathPoints.push_back(currentPoint);
        repaint();
        return;
    }

    if (interaction == Interaction::drawShape)
    {
        rebuildShapePreview(event.position, event.mods.isShiftDown());
        previewDirty = true;
        repaint();
        return;
    }

    if (interaction == Interaction::resizeLeft && activeNoteIndex >= 0)
    {
        auto& note = previewPattern->notes[static_cast<size_t>(activeNoteIndex)];
        const auto newStart = juce::jmin(anchorNoteEndTick - gridTick(), xToGridStartTick(event.position.x));
        note.startTick = juce::jmax(0, newStart);
        note.durationTick = juce::jmax(gridTick(), anchorNoteEndTick - note.startTick);
        previewDirty = true;
        repaint();
        return;
    }

    if (interaction == Interaction::create && !selectedSnapshots.empty())
    {
        const auto newEnd = juce::jmax(anchorNoteStartTick + gridTick(), xToGridEndTick(event.position.x));
        for (const auto& snapshot : selectedSnapshots)
        {
            auto& note = previewPattern->notes[static_cast<size_t>(snapshot.index)];
            note.startTick = snapshot.startTick;
            note.durationTick = juce::jmax(gridTick(), newEnd - note.startTick);
        }
        previewDirty = true;
        repaint();
        return;
    }

    if (interaction == Interaction::resizeRight && activeNoteIndex >= 0)
    {
        auto& note = previewPattern->notes[static_cast<size_t>(activeNoteIndex)];
        const auto newEnd = juce::jmax(note.startTick + gridTick(), xToGridEndTick(event.position.x));
        note.durationTick = juce::jmax(gridTick(), newEnd - note.startTick);
        previewDirty = true;
        repaint();
    }
}

void PianoRollComponent::mouseExit(const juce::MouseEvent&)
{
    pitchLanePreviewActive = false;
    stopPreviewNote();
}

void PianoRollComponent::mouseWheelMove(const juce::MouseEvent& event, const juce::MouseWheelDetails& wheel)
{
    if (isRowHeightWheelGesture(event, wheel))
    {
        const auto oldCellHeight = cellHeight;
        const auto newCellHeight = oldCellHeight + rowHeightDeltaFromWheel(wheel.deltaY);
        if (std::abs(newCellHeight - oldCellHeight) < 0.01f)
            return;

        const auto mouseYInViewport = [this, &event]() -> float
        {
            if (auto* viewport = findParentComponentOfClass<juce::Viewport>())
                return event.position.y - static_cast<float>(viewport->getViewPositionY());
            return event.position.y;
        }();
        const auto noteAreaTop = rulerHeight();
        const auto noteAreaBottom = noteAreaTop + noteRowsHeight();
        const auto focusRow = event.position.y >= noteAreaTop && event.position.y <= noteAreaBottom
            ? juce::jmax(0.0f, event.position.y - noteAreaTop) / juce::jmax(1.0f, oldCellHeight)
            : -1.0f;

        setNoteRowHeight(newCellHeight);
        if (rowHeightChangedCallback != nullptr)
            rowHeightChangedCallback(getNoteRowHeight());

        if (focusRow >= 0.0f)
        {
            if (auto* viewport = findParentComponentOfClass<juce::Viewport>())
            {
                const auto newContentY = noteAreaTop + (focusRow * cellHeight);
                viewport->setViewPosition(viewport->getViewPositionX(),
                                          juce::jmax(0, juce::roundToInt(newContentY - mouseYInViewport)));
            }
        }
        return;
    }

    if (!isZoomWheelGesture(event, wheel))
    {
        if (auto* viewport = findParentComponentOfClass<juce::Viewport>())
            viewport->mouseWheelMove(event.getEventRelativeTo(viewport), wheel);
        return;
    }

    const auto oldCellWidth = cellWidth;
    const auto mouseXInViewport = [this, &event]() -> float
    {
        if (auto* viewport = findParentComponentOfClass<juce::Viewport>())
            return event.position.x - static_cast<float>(viewport->getViewPositionX());
        return event.position.x;
    }();
    const auto focusTick = juce::jmax(0.0,
                                      (static_cast<double>(juce::jmax(0.0f, event.position.x - pitchLaneWidth()))
                                       / static_cast<double>(juce::jmax(1.0f, oldCellWidth)))
                                          * static_cast<double>(kTicksPerBeat));

    setHorizontalZoom(oldCellWidth * zoomScaleFromWheelDelta(wheel.deltaY));
    if (zoomChangedCallback != nullptr)
        zoomChangedCallback(getHorizontalZoom());

    if (auto* viewport = findParentComponentOfClass<juce::Viewport>())
    {
        const auto newContentX = pitchLaneWidth()
            + (static_cast<float>(focusTick) / static_cast<float>(kTicksPerBeat)) * cellWidth;
        viewport->setViewPosition(juce::jmax(0, juce::roundToInt(newContentX - mouseXInViewport)),
                                  viewport->getViewPositionY());
    }
}

void PianoRollComponent::mouseUp(const juce::MouseEvent&)
{
    if (markerTick>=0)
    {
        const auto which=interaction;
        const int tick=markerTick;
        markerTick=-1;
        interaction=Interaction::none;
        if(which==Interaction::moveLeftLocator && moveLeft)moveLeft(tick);
        if(which==Interaction::moveRightLocator && moveRight)moveRight(tick);
        if(which==Interaction::movePlayhead && seek)seek(tick);
        repaint();
        return;
    }
    if (pitchLanePreviewActive)
    {
        pitchLanePreviewActive = false;
        stopPreviewNote();
        return;
    }

    stopPreviewNote();

    if (!previewActive)
        return;

    const bool editingLane = laneSection >= 0;
    const bool changedLane = editingLane && (laneSection != currentSectionIndex()
        || !lanePreview.target.equalsIgnoreCase(currentControllerTarget()));
    if (singlePatternGesture && (!currentPattern() || currentPattern()->id != gestureStart.id
                                  || changedLane || (!editingLane && !patternEdit)))
    {
        if (controllerLaneInteraction && velocityStrokeChanged) velocityStrokeChanged(nullptr);
        previewActive = false;
        interaction = Interaction::none;
        refreshFromModel();
        return;
    }
    const bool notesOnly = !controllerLaneInteraction || controllerTargetEditsVelocity();
    const bool localEdit = notesOnly && patternEdit && currentPattern();
    const bool velocityStroke = controllerLaneInteraction && controllerTargetEditsVelocity()
                             && interaction == Interaction::drawShape;
    const auto changed = editingLane ? !std::equal(laneStart.points.begin(), laneStart.points.end(),
                                                   lanePreview.points.begin(), lanePreview.points.end(),
                                                   [](const AutomationPoint& a, const AutomationPoint& b)
                                                   { return a.tick == b.tick && a.value == b.value; })
                       : velocityStroke ? changedVelocities != 0
                                        : localEdit || fingerprint(previewProject) != fingerprint(beforeProject);
    if (previewDirty && changed)
    {
        juce::String actionName = "Edit Notes";
        switch (interaction)
        {
            case Interaction::drag: actionName = "Move Notes"; break;
            case Interaction::resizeLeft:
            case Interaction::resizeRight: actionName = "Resize Notes"; break;
            case Interaction::create: actionName = "Add Note"; break;
            case Interaction::erase: actionName = "Erase Notes"; break;
            case Interaction::moveLeftLocator: actionName = "Move Left Locator"; break;
            case Interaction::moveRightLocator: actionName = "Move Right Locator"; break;
            case Interaction::movePlayhead: actionName = "Move Playhead"; break;
            case Interaction::drawShape:
                if (controllerLaneInteraction)
                {
                    if (controllerTargetEditsVelocity())
                        actionName = pencilDrawMode == PencilDrawMode::brush ? "Brush Velocity" : "Draw Velocity";
                    else
                        actionName = pencilDrawMode == PencilDrawMode::brush ? "Brush Controller" : "Draw Controller";
                }
                else
                {
                    actionName = pencilDrawMode == PencilDrawMode::brush ? "Brush Notes" : "Draw Notes";
                }
                break;
            case Interaction::none: break;
            case Interaction::marqueeSelect: break;
        }
        if (editingLane) writeControllerLane(actionName);
        else if(localEdit)patternEdit(drawingPattern(),actionName);
        else if (interaction == Interaction::movePlayhead)
            applyPreviewNoUndo();
        else
            commitPreviewUndoable(actionName);
    }
    else if (changed)
    {
        if(localEdit)patternEdit(drawingPattern(),{});
        else applyPreviewNoUndo();
    }

    previewActive = false;
    previewDirty = false;
    interaction = Interaction::none;
    controllerLaneInteraction = false;
    activeNoteIndex = -1;
    marqueeRect = {};
    selectedSnapshots.clear();
    if (velocityStroke && velocityStrokeChanged) velocityStrokeChanged(nullptr);
    if (!velocityStroke)
    {
        updateCursorForPosition({ -1.0f, -1.0f });
        refreshFromModel();
    }
}

void PianoRollComponent::startPreviewNote(int pitch, int velocity)
{
    const auto clampedPitch = juce::jlimit(kPitchMin, kPitchMax, pitch);
    const auto clampedVelocity = juce::jlimit(1, 127, velocity);

    if (activePreviewPitch == clampedPitch && activePreviewVelocity == clampedVelocity)
        return;

    stopPreviewNote();

    activePreviewPitch = clampedPitch;
    activePreviewVelocity = clampedVelocity;

    if (notePreviewOn != nullptr)
        notePreviewOn(activePreviewPitch, activePreviewVelocity);
}

void PianoRollComponent::updatePreviewNotePitch(int pitch, int velocity)
{
    const auto clampedPitch = juce::jlimit(kPitchMin, kPitchMax, pitch);
    const auto clampedVelocity = juce::jlimit(1, 127, velocity);

    if (activePreviewPitch == clampedPitch)
        return;

    startPreviewNote(clampedPitch, clampedVelocity);
}

void PianoRollComponent::stopPreviewNote()
{
    if (activePreviewPitch < 0)
        return;

    const auto pitch = activePreviewPitch;
    const auto velocity = activePreviewVelocity;
    activePreviewPitch = -1;
    activePreviewVelocity = 0;

    if (notePreviewOff != nullptr)
        notePreviewOff(pitch, velocity);
    else if (stopPreviewCallback != nullptr)
        stopPreviewCallback();
}

bool PianoRollComponent::keyPressed(const juce::KeyPress& key)
{
    const auto tryExternalKeyHandler = [this, &key]
    {
        return keyHandlerCallback != nullptr ? keyHandlerCallback(key) : false;
    };

    if (matchesCommandShortcut(key, 'c'))
        return copySelected();

    if (matchesCommandShortcut(key, 'x'))
        return cutSelected();

    if (matchesCommandShortcut(key, 'v'))
        return pasteClipboard();

    if (matchesCommandShortcut(key, 'a'))
        return selectAllNotes();

    if (key == juce::KeyPress::deleteKey || key == juce::KeyPress::backspaceKey)
        return deleteSelected();

    if (matchesCommandShortcut(key, 'q'))
        return quantizeSelected();

    if (matchesCommandShortcut(key, 'd'))
        return duplicateSelectedByGrid();

    const auto tickStep = gridTick();
    int deltaTick = 0;
    int deltaRows = 0;

    if (key.getKeyCode() == juce::KeyPress::leftKey)
        deltaTick = -tickStep;
    else if (key.getKeyCode() == juce::KeyPress::rightKey)
        deltaTick = tickStep;
    else if (key.getKeyCode() == juce::KeyPress::upKey)
        deltaRows = -1;
    else if (key.getKeyCode() == juce::KeyPress::downKey)
        deltaRows = 1;
    else
        return tryExternalKeyHandler();

    const auto* source = currentPattern();
    if (!source || !hasSelectedNotes(*source))
        return tryExternalKeyHandler();

    auto edited = *source;
    for (auto& note : edited.notes)
    {
        if (!note.selected) continue;
        note.startTick = juce::jmax(0, note.startTick + deltaTick);
        if (deltaRows != 0) note.pitch = transposePitchByVisibleRows(note.pitch, deltaRows);
    }
    writeNotes(edited, "Nudge Notes");
    return true;
}

const ProjectState& PianoRollComponent::project() const
{
    return projectGetter();
}

const ProjectState& PianoRollComponent::displayedProject() const
{
    return previewActive && !singlePatternGesture ? previewProject : project();
}

int PianoRollComponent::currentTrackIndex() const
{
    if (const auto* section = currentSection())
        return juce::jmax(0, section->trackIndex);
    return trackIndexGetter != nullptr ? trackIndexGetter() : -1;
}

int PianoRollComponent::currentSectionIndex() const
{
    return selectedSectionIndexGetter != nullptr ? selectedSectionIndexGetter() : -1;
}

const MidiSection* PianoRollComponent::currentSection() const
{
    const auto sectionIndex = currentSectionIndex();
    if (!juce::isPositiveAndBelow(sectionIndex, static_cast<int>(project().midiSections.size())))
        return nullptr;
    return &project().midiSections[static_cast<size_t>(sectionIndex)];
}

const MidiPattern* PianoRollComponent::currentPattern() const
{
    const auto* section = currentSection();
    if (section == nullptr)
        return nullptr;
    return findMidiPattern(project(), section->patternId);
}

const TrackState* PianoRollComponent::currentTrack() const
{
    const auto trackIndex = currentTrackIndex();
    if (!juce::isPositiveAndBelow(trackIndex, static_cast<int>(project().tracks.size())))
        return nullptr;
    return &project().tracks[static_cast<size_t>(trackIndex)];
}

const MidiPattern& PianoRollComponent::drawingPattern() const
{
    if (previewActive)
    {
        if (singlePatternGesture) return gesturePreview;
        if (auto* pattern = patternForSection(previewProject, currentSectionIndex()))
            return *pattern;
    }
    else if (const auto* pattern = patternForSection(project(), currentSectionIndex()))
    {
        return *pattern;
    }

    static const MidiPattern emptyPattern;
    return emptyPattern;
}

MidiPattern* PianoRollComponent::patternForSection(ProjectState& state, int sectionIndex) const
{
    if (!juce::isPositiveAndBelow(sectionIndex, static_cast<int>(state.midiSections.size())))
        return nullptr;
    return findMidiPattern(state, state.midiSections[static_cast<size_t>(sectionIndex)].patternId);
}

const MidiPattern* PianoRollComponent::patternForSection(const ProjectState& state, int sectionIndex) const
{
    if (!juce::isPositiveAndBelow(sectionIndex, static_cast<int>(state.midiSections.size())))
        return nullptr;
    return findMidiPattern(state, state.midiSections[static_cast<size_t>(sectionIndex)].patternId);
}

void PianoRollComponent::updateContentSize()
{
    const auto pitchCount = static_cast<int>(visiblePitches().size());
    const auto width = juce::roundToInt(tickToX(contentTickLength() + ticksPerBar(project())));
    auto height = 0.0f;
    if (showsNoteEditor())
        height += rulerHeight() + (static_cast<float>(pitchCount) * cellHeight);
    if (showsControllerEditor())
        height += controllerHeaderHeight() + controllerLaneHeight();
    const auto minimumHeight = surfaceMode == SurfaceMode::controllerOnly
        ? juce::roundToInt(controllerHeaderHeight() + controllerLaneHeight())
        : 240;
    setSize(juce::jmax(width + playbackScroll.after, 800), juce::jmax(juce::roundToInt(height), minimumHeight));
}

bool PianoRollComponent::showsNoteEditor() const noexcept
{
    return surfaceMode != SurfaceMode::controllerOnly;
}

bool PianoRollComponent::showsControllerEditor() const noexcept
{
    return surfaceMode != SurfaceMode::notesOnly;
}

float PianoRollComponent::noteRowsHeight() const
{
    return static_cast<float>(visiblePitches().size()) * cellHeight;
}

int PianoRollComponent::contentTickLength() const
{
    int lastTick = juce::jmax(ticksPerBar(project()),
                              minimumBeats * ticksPerTimeSignatureBeat(project()));
    if (const auto* pattern = currentPattern())
        lastTick = juce::jmax(lastTick, patternLengthTicks(*pattern));
    else
        lastTick = juce::jmax(lastTick, defaultPatternLengthTicks(project()));

    if (const auto* section = currentSection())
    {
        lastTick = juce::jmax(lastTick, juce::jmax(0, project().rightLocatorTick - section->startTick));
        lastTick = juce::jmax(lastTick, juce::jmax(0, project().playheadTick - section->startTick));
    }

    return lastTick;
}

float PianoRollComponent::pitchLaneWidth() const
{
    return static_cast<float>(keyboardWidth + playbackScroll.before);
}

float PianoRollComponent::rulerHeight() const
{
    return 24.0f;
}

float PianoRollComponent::controllerHeaderHeight() const
{
    return 28.0f;
}

float PianoRollComponent::controllerLaneHeight() const
{
    return 132.0f;
}

float PianoRollComponent::tickToX(int tick) const
{
    const auto* clip=currentSection();
    const auto start=clip?clip->startTick:0;
    const auto& map=project().timing;
    return pitchLaneWidth() + (float)((map.warp(start+juce::jmax(0,tick))-map.warp(start))/kTicksPerBeat)*cellWidth;
}

float PianoRollComponent::durationToWidth(int durationTick) const
{
    return juce::jmax(1.0f, (static_cast<float>(juce::jmax(1, durationTick)) / static_cast<float>(kTicksPerBeat)) * cellWidth);
}

const std::vector<int>& PianoRollComponent::visiblePitches() const
{
    // Building the scale involves testing up to 128 pitches. Cache it across
    // hit tests, marquee selection, drawing and moving a selection as a group.
    const auto& state = displayedProject();
    if (pitchRows.empty() || pitchRoot != state.keyQuantizeRoot || pitchScale != state.keyQuantizeScale
        || pitchLow != state.pianoRollVisiblePitchMin || pitchHigh != state.pianoRollVisiblePitchMax)
    {
        pitchRoot = state.keyQuantizeRoot;
        pitchScale = state.keyQuantizeScale;
        pitchLow = state.pianoRollVisiblePitchMin;
        pitchHigh = state.pianoRollVisiblePitchMax;
        pitchRows = visiblePitchesForProjectScale(state, pitchLow, pitchHigh);
        int row = 0;
        for (int pitch = 127; pitch >= 0; --pitch)
        {
            while (row + 1 < (int)pitchRows.size()
                && std::abs(pitchRows[(size_t)row + 1] - pitch) < std::abs(pitchRows[(size_t)row] - pitch))
                ++row;
            nearestPitchRow[(size_t)pitch] = row;
        }
    }
    return pitchRows;
}

int PianoRollComponent::pitchToRow(int pitch) const
{
    const auto& pitches = visiblePitches();
    const int key = juce::jlimit(kPitchMin, kPitchMax, pitch);
    const int row = nearestPitchRow[(size_t)key];
    return !pitches.empty() && pitches[(size_t)row] == key ? row : -1;
}

int PianoRollComponent::nearestVisibleRowForPitch(int pitch) const
{
    visiblePitches();
    return nearestPitchRow[(size_t)juce::jlimit(kPitchMin, kPitchMax, pitch)];
}

int PianoRollComponent::rowToPitch(int row) const
{
    const auto& pitches = visiblePitches();
    if (pitches.empty())
        return juce::jlimit(kPitchMin, kPitchMax, kPitchMax - row);

    return pitches[static_cast<size_t>(juce::jlimit(0, static_cast<int>(pitches.size()) - 1, row))];
}

int PianoRollComponent::pitchRowForY(float y) const
{
    const auto& pitches = visiblePitches();
    const auto pitchCount = juce::jmax(1, static_cast<int>(pitches.size()));
    const auto row = static_cast<int>(std::floor((juce::jmax(rulerHeight(), y) - rulerHeight()) / cellHeight));
    return juce::jlimit(0, pitchCount - 1, row);
}

int PianoRollComponent::pitchForY(float y) const
{
    return rowToPitch(pitchRowForY(y));
}

int PianoRollComponent::transposePitchByVisibleRows(int pitch, int deltaRows) const
{
    if (!deltaRows) return pitch;
    const auto& pitches = visiblePitches();
    if (pitches.empty())
        return juce::jlimit(kPitchMin, kPitchMax, pitch - deltaRows);

    const auto originalRow = nearestPitchRow[(size_t)juce::jlimit(kPitchMin, kPitchMax, pitch)];
    const auto targetRow = juce::jlimit(0, static_cast<int>(pitches.size()) - 1, originalRow + deltaRows);
    return pitches[static_cast<size_t>(targetRow)];
}

int PianoRollComponent::gridTick() const
{
    const auto quantizeDiv = juce::jmax(1, project().quantizeDiv);
    auto beats = 4.0 / static_cast<double>(quantizeDiv);
    if (project().quantizeTriplet)
        beats *= (2.0 / 3.0);
    return juce::jmax(1, static_cast<int>(std::round(beats * static_cast<double>(kTicksPerBeat))));
}

int PianoRollComponent::noteLengthTick() const
{
    return gridTick();
}

float PianoRollComponent::gridWidthPixels() const
{
    return durationToWidth(gridTick());
}

PianoRollComponent::Interaction PianoRollComponent::hitTestTransportMarker(juce::Point<float> pos) const
{
    const auto* section=currentSection();
    const float dy=pos.y-rulerY;
    if(!showsNoteEditor() || !section || dy<0 || dy>=rulerHeight())return Interaction::none;
    const auto delta=[&](int tick){return tick<section->startTick ? 1.0e8f : pos.x-tickToX(tick-section->startTick);};
    const auto& song=project();
    const float left=delta(song.leftLocatorTick),right=delta(song.rightLocatorTick);
    bool play=std::abs(delta(song.playheadTick))<=10;
    if(play && dy>=12)return Interaction::movePlayhead;
    bool l=left>=-4 && left<=16,r=right>=-16 && right<=4;
    if(l && (!r || std::abs(left)<std::abs(right))) return Interaction::moveLeftLocator;
    if(r) return Interaction::moveRightLocator;
    return play ? Interaction::movePlayhead : Interaction::none;
}

int PianoRollComponent::xToGridStartTick(float x) const
{
    const auto relative = juce::jmax(0.0f, x - pitchLaneWidth());
    const auto* clip=currentSection();
    const auto start=clip?clip->startTick:0;
    const auto& map=project().timing;
    const auto raw=map.warp(map.warp(start)+relative*kTicksPerBeat/cellWidth,true)-start;
    const auto cell=static_cast<int>(std::floor((raw+.0001)/gridTick()));
    return juce::jmax(0, cell * gridTick());
}

int PianoRollComponent::xToGridEndTick(float x) const
{
    return xToGridStartTick(x) + gridTick();
}

juce::Rectangle<float> PianoRollComponent::noteRect(const MidiNote& note) const
{
    const auto row = pitchToRow(note.pitch);
    if (row < 0)
        return {};

    return { tickToX(note.startTick),
             rulerHeight() + (static_cast<float>(row) * cellHeight),
             juce::jmax(1.f,tickToX(note.startTick+note.durationTick)-tickToX(note.startTick)),
             cellHeight };
}

juce::Rectangle<float> PianoRollComponent::controllerBarRect(const MidiNote& note, juce::Rectangle<float> lane) const
{
    const auto x = tickToX(note.startTick);
    const auto width = juce::jmax(3.0f, tickToX(note.startTick + note.durationTick) - x);
    const auto height = lane.getHeight() * (float(note.velocity) / 127.0f);
    return { x, lane.getBottom() - height, width, juce::jmax(1.0f, height) };
}


juce::Rectangle<float> PianoRollComponent::noteGridBounds() const
{
    if (!showsNoteEditor())
        return {};

    const auto noteHeight = noteRowsHeight();
    return { pitchLaneWidth(),
             rulerHeight(),
             static_cast<float>(getWidth()) - pitchLaneWidth(),
             noteHeight };
}

juce::Rectangle<float> PianoRollComponent::controllerHeaderBounds() const
{
    if (!showsControllerEditor())
        return {};

    const auto notesBounds = noteGridBounds();
    return { pitchLaneWidth(),
             showsNoteEditor() ? notesBounds.getBottom() : 0.0f,
             static_cast<float>(getWidth()) - pitchLaneWidth(),
             controllerHeaderHeight() };
}

juce::Rectangle<float> PianoRollComponent::controllerLaneBounds() const
{
    if (!showsControllerEditor())
        return {};

    const auto headerBounds = controllerHeaderBounds();
    return { pitchLaneWidth(),
             headerBounds.getBottom(),
             static_cast<float>(getWidth()) - pitchLaneWidth(),
             controllerLaneHeight() };
}

bool PianoRollComponent::isControllerLanePosition(juce::Point<float> position) const
{
    return controllerLaneBounds().contains(position);
}

void PianoRollComponent::refreshControllerTargetChoices()
{
    juce::StringArray targets;
    targets.add(velocityControllerTarget());
    targets.addArray(defaultMidiControllerTargets());

    if (const auto* track = currentTrack())
        targets.addArray(availableAutomationTargets(*track));

    targets.removeDuplicates(true);
    if (!targets.contains(selectedControllerTarget, true))
        selectedControllerTarget = velocityControllerTarget();
    controllerTargetButton.setButtonText(controllerTargetDisplayText(selectedControllerTarget) + "  v");
}

juce::String PianoRollComponent::currentControllerTarget() const
{
    return selectedControllerTarget.trim().isNotEmpty() ? selectedControllerTarget : velocityControllerTarget();
}

bool PianoRollComponent::controllerTargetEditsVelocity() const
{
    return currentControllerTarget().equalsIgnoreCase(velocityControllerTarget());
}

bool PianoRollComponent::controllerTargetEditsPatternLane() const
{
    return controllerTargetIsMidiCc(currentControllerTarget());
}

int PianoRollComponent::controllerStoredTickFromLocalTick(int localTick) const
{
    if (controllerTargetEditsPatternLane() || controllerTargetEditsVelocity())
        return juce::jmax(0, localTick);

    const auto baseTick = currentSection() != nullptr ? currentSection()->startTick : 0;
    return juce::jmax(0, baseTick + localTick);
}

int PianoRollComponent::controllerLocalTickFromStoredTick(int storedTick) const
{
    if (controllerTargetEditsPatternLane() || controllerTargetEditsVelocity())
        return juce::jmax(0, storedTick);

    const auto baseTick = currentSection() != nullptr ? currentSection()->startTick : 0;
    return juce::jmax(0, storedTick - baseTick);
}

std::pair<double, double> PianoRollComponent::controllerTargetBounds() const
{
    if (controllerTargetEditsVelocity() || controllerTargetEditsPatternLane())
        return { 0.0, 127.0 };

    const auto& state = displayedProject();
    const auto trackIndex = currentTrackIndex();
    if (juce::isPositiveAndBelow(trackIndex, static_cast<int>(state.tracks.size())))
        return automationTargetBounds(state.tracks[static_cast<size_t>(trackIndex)], currentControllerTarget());

    return { 0.0, 1.0 };
}

double PianoRollComponent::controllerDefaultValue() const
{
    if (controllerTargetEditsVelocity())
        return 100.0;
    if (controllerTargetEditsPatternLane())
        return 0.0;
    const auto& state = displayedProject();
    const auto trackIndex = currentTrackIndex();
    if (juce::isPositiveAndBelow(trackIndex, static_cast<int>(state.tracks.size())))
        return automationTargetDefaultValue(state.tracks[static_cast<size_t>(trackIndex)], currentControllerTarget());
    return 0.0;
}

double PianoRollComponent::controllerValueForY(float y) const
{
    const auto laneBounds = controllerLaneBounds();
    if (laneBounds.isEmpty())
        return controllerDefaultValue();

    const auto bounds = controllerTargetBounds();
    const auto clampedY = juce::jlimit(laneBounds.getY(), laneBounds.getBottom(), y);
    const auto progress = 1.0 - juce::jlimit(0.0, 1.0, static_cast<double>((clampedY - laneBounds.getY()) / juce::jmax(1.0f, laneBounds.getHeight())));
    return juce::jmap(progress, bounds.first, bounds.second);
}

float PianoRollComponent::yForControllerValue(double value) const
{
    const auto laneBounds = controllerLaneBounds();
    const auto bounds = controllerTargetBounds();
    const auto span = juce::jmax(0.0001, bounds.second - bounds.first);
    const auto progress = juce::jlimit(0.0, 1.0, (value - bounds.first) / span);
    return laneBounds.getBottom() - static_cast<float>(progress) * laneBounds.getHeight();
}

const AutomationLane* PianoRollComponent::currentControllerLane() const
{
    if (previewActive && laneSection >= 0)
        return &lanePreview;
    const auto target = currentControllerTarget();
    if (controllerTargetEditsVelocity())
        return nullptr;

    if (controllerTargetEditsPatternLane())
    {
        const auto* pattern = patternForSection(displayedProject(), currentSectionIndex());
        if (pattern == nullptr)
            return nullptr;

        for (const auto& lane : pattern->controllerLanes)
        {
            if (lane.target.equalsIgnoreCase(target))
                return &lane;
        }
        return nullptr;
    }

    const auto& state = displayedProject();
    const auto trackIndex = currentTrackIndex();
    if (!juce::isPositiveAndBelow(trackIndex, static_cast<int>(state.tracks.size())))
        return nullptr;

    const auto& track = state.tracks[static_cast<size_t>(trackIndex)];
    for (const auto& lane : track.automationLanes)
    {
        if (lane.target.equalsIgnoreCase(target))
            return &lane;
    }

    return nullptr;
}

AutomationLane* PianoRollComponent::editableControllerLane(ProjectState& state, bool createIfMissing)
{
    const auto target = currentControllerTarget();
    if (controllerTargetEditsVelocity())
        return nullptr;

    auto* lanes = [&]() -> std::vector<AutomationLane>*
    {
        if (controllerTargetEditsPatternLane())
        {
            auto* pattern = patternForSection(state, currentSectionIndex());
            return pattern != nullptr ? &pattern->controllerLanes : nullptr;
        }

        const auto trackIndex = currentTrackIndex();
        if (!juce::isPositiveAndBelow(trackIndex, static_cast<int>(state.tracks.size())))
            return nullptr;
        return &state.tracks[static_cast<size_t>(trackIndex)].automationLanes;
    }();

    if (lanes == nullptr)
        return nullptr;

    for (auto& lane : *lanes)
    {
        if (lane.target.equalsIgnoreCase(target))
            return &lane;
    }

    if (!createIfMissing)
        return nullptr;

    AutomationLane lane;
    lane.target = target;
    lane.enabled = true;
    lanes->push_back(std::move(lane));
    return &lanes->back();
}

std::vector<AutomationPoint> PianoRollComponent::displayedControllerPoints() const
{
    std::vector<AutomationPoint> points;
    const auto* lane = currentControllerLane();
    if (lane == nullptr)
        return points;

    const auto localLength = contentTickLength();
    for (const auto& point : lane->points)
    {
        AutomationPoint local = point;
        local.tick = controllerLocalTickFromStoredTick(point.tick);
        if (local.tick < 0 || local.tick > localLength)
            continue;
        points.push_back(local);
    }

    std::sort(points.begin(),
              points.end(),
              [] (const AutomationPoint& lhs, const AutomationPoint& rhs)
              {
                  return lhs.tick < rhs.tick;
              });
    return points;
}

juce::String PianoRollComponent::controllerTargetDisplayText(const juce::String& target) const
{
    if (target.equalsIgnoreCase(velocityControllerTarget()))
        return "Velocity";
    if (controllerTargetIsMidiCc(target))
        return midiControllerTargetLabel(target);
    const auto& state = displayedProject();
    const auto trackIndex = currentTrackIndex();
    if (juce::isPositiveAndBelow(trackIndex, static_cast<int>(state.tracks.size())))
        return automationTargetLabel(state.tracks[static_cast<size_t>(trackIndex)], target);
    return target;
}

void PianoRollComponent::showControllerTargetMenu()
{
    juce::PopupMenu menu;
    constexpr int menuVelocity = 1;
    int nextMidiCcId = 100;
    int nextTrackAutomationId = 200;
    int nextVstAutomationId = 300;

    std::vector<std::pair<int, juce::String>> midiCcTargets;
    std::vector<std::pair<int, juce::String>> trackAutomationTargets;
    std::vector<std::pair<int, juce::String>> vstAutomationTargets;

    menu.addItem(menuVelocity,
                 "Velocity",
                 true,
                 selectedControllerTarget.equalsIgnoreCase(velocityControllerTarget()));

    juce::PopupMenu midiCcMenu;
    for (const auto& target : defaultMidiControllerTargets())
    {
        const auto itemId = nextMidiCcId++;
        midiCcMenu.addItem(itemId,
                           midiControllerTargetLabel(target),
                           true,
                           selectedControllerTarget.equalsIgnoreCase(target));
        midiCcTargets.emplace_back(itemId, target);
    }
    menu.addSubMenu("MIDI CC", midiCcMenu, !midiCcTargets.empty());

    juce::PopupMenu trackAutomationMenu;
    juce::PopupMenu vstAutomationMenu;
    if (const auto* track = currentTrack())
    {
        const auto targets = availableAutomationTargets(*track);
        for (const auto& target : targets)
        {
            if (automationTargetIsVstParameter(target))
            {
                const auto itemId = nextVstAutomationId++;
                vstAutomationMenu.addItem(itemId,
                                          automationTargetLabel(*track, target),
                                          true,
                                          selectedControllerTarget.equalsIgnoreCase(target));
                vstAutomationTargets.emplace_back(itemId, target);
                continue;
            }

            const auto itemId = nextTrackAutomationId++;
            trackAutomationMenu.addItem(itemId,
                                        automationTargetLabel(*track, target),
                                        true,
                                        selectedControllerTarget.equalsIgnoreCase(target));
            trackAutomationTargets.emplace_back(itemId, target);
        }
    }

    if (trackAutomationTargets.empty())
        trackAutomationMenu.addItem(nextTrackAutomationId, "No Track Automation", false);
    if (vstAutomationTargets.empty())
        vstAutomationMenu.addItem(nextVstAutomationId, "No VST Parameters", false);

    menu.addSubMenu("Track Automation", trackAutomationMenu, true);
    menu.addSubMenu("VST Automation", vstAutomationMenu, true);

    menu.showMenuAsync(juce::PopupMenu::Options().withTargetComponent(&controllerTargetButton),
                       [safeThis = juce::Component::SafePointer<PianoRollComponent>(this),
                        menuVelocity,
                        midiCcTargets = std::move(midiCcTargets),
                        trackAutomationTargets = std::move(trackAutomationTargets),
                        vstAutomationTargets = std::move(vstAutomationTargets)] (int result)
                       {
                           if (safeThis == nullptr || result == 0)
                               return;

                           if (result == menuVelocity)
                           {
                               safeThis->selectedControllerTarget = velocityControllerTarget();
                               safeThis->refreshControllerTargetChoices();
                               safeThis->repaint();
                               return;
                           }

                           const auto applySelection = [safeThis, result] (const std::vector<std::pair<int, juce::String>>& targets) -> bool
                           {
                               for (const auto& [itemId, target] : targets)
                               {
                                   if (itemId != result)
                                       continue;

                                   safeThis->selectedControllerTarget = target;
                                   safeThis->refreshControllerTargetChoices();
                                   safeThis->repaint();
                                   return true;
                               }

                               return false;
                           };

                           if (applySelection(midiCcTargets))
                               return;
                           if (applySelection(trackAutomationTargets))
                               return;
                           applySelection(vstAutomationTargets);
                       });
}

void PianoRollComponent::clearSelection(MidiPattern& pattern) const
{
    for (auto& note : pattern.notes)
        note.selected = false;
}

void PianoRollComponent::selectSingleNote(MidiPattern& pattern, int noteIndex) const
{
    clearSelection(pattern);
    if (juce::isPositiveAndBelow(noteIndex, static_cast<int>(pattern.notes.size())))
        pattern.notes[static_cast<size_t>(noteIndex)].selected = true;
}

bool PianoRollComponent::hasSelectedNotes(const MidiPattern& pattern) const
{
    return std::any_of(pattern.notes.begin(), pattern.notes.end(), [] (const MidiNote& note) { return note.selected; });
}

bool PianoRollComponent::eraseNotesAtPosition(MidiPattern& pattern, juce::Point<float> position) const
{
    const auto bounds = noteGridBounds();
    if (bounds.isEmpty() || pattern.notes.empty())
        return false;

    const auto constrained = bounds.getConstrainedPoint(position);
    const auto brushWidth = juce::jmax(8.0f, gridWidthPixels() * 0.9f);
    const auto brushHeight = juce::jmax(8.0f, cellHeight * 0.9f);
    const juce::Rectangle<float> brushBounds(constrained.x - (brushWidth * 0.5f),
                                             constrained.y - (brushHeight * 0.5f),
                                             brushWidth,
                                             brushHeight);

    const auto originalSize = pattern.notes.size();
    pattern.notes.erase(std::remove_if(pattern.notes.begin(),
                                       pattern.notes.end(),
                                       [this, brushBounds] (const MidiNote& note)
                                       {
                                           return noteRect(note).intersects(brushBounds);
                                       }),
                        pattern.notes.end());
    return pattern.notes.size() != originalSize;
}

bool PianoRollComponent::eraseNotesAlongPath(MidiPattern& pattern,
                                             juce::Point<float> startPosition,
                                             juce::Point<float> endPosition) const
{
    const auto bounds = noteGridBounds();
    if (bounds.isEmpty())
        return false;

    const auto start = bounds.getConstrainedPoint(startPosition);
    const auto end = bounds.getConstrainedPoint(endPosition);
    const auto tickDistance = std::abs(xToGridStartTick(end.x) - xToGridStartTick(start.x));
    const auto rowDistance = std::abs(pitchRowForY(end.y) - pitchRowForY(start.y));
    const auto sampleCount = juce::jmax(1, juce::jmax(tickDistance / juce::jmax(1, gridTick()), rowDistance));

    bool changed = false;
    for (int sample = 0; sample <= sampleCount; ++sample)
    {
        const auto progress = static_cast<float>(sample) / static_cast<float>(sampleCount);
        const juce::Point<float> samplePoint(juce::jmap(progress, start.x, end.x),
                                             juce::jmap(progress, start.y, end.y));
        changed = eraseNotesAtPosition(pattern, samplePoint) || changed;
    }

    return changed;
}

bool PianoRollComponent::splitClickedNoteAtTick(int noteIndex, int splitTick)
{
    const auto sectionIndex = currentSectionIndex();
    auto updatedProject = project();
    auto* pattern = patternForSection(updatedProject, sectionIndex);
    if (pattern == nullptr || !juce::isPositiveAndBelow(noteIndex, static_cast<int>(pattern->notes.size())))
        return false;

    const auto sourceNote = pattern->notes[static_cast<size_t>(noteIndex)];
    const auto noteEndTick = sourceNote.startTick + sourceNote.durationTick;
    if (splitTick <= sourceNote.startTick || splitTick >= noteEndTick)
        return false;

    clearSelection(*pattern);

    auto leftNote = sourceNote;
    leftNote.durationTick = juce::jmax(1, splitTick - sourceNote.startTick);
    leftNote.selected = false;

    auto rightNote = sourceNote;
    rightNote.startTick = splitTick;
    rightNote.durationTick = juce::jmax(1, noteEndTick - splitTick);
    rightNote.selected = true;

    pattern->notes[static_cast<size_t>(noteIndex)] = std::move(leftNote);
    pattern->notes.push_back(std::move(rightNote));
    sortMidiNotes(pattern->notes);
    projectWriter(updatedProject, true, "Split Note");
    return true;
}

bool PianoRollComponent::glueSelectedOrClickedNotes(int noteIndex)
{
    const auto sectionIndex = currentSectionIndex();
    auto updatedProject = project();
    auto* pattern = patternForSection(updatedProject, sectionIndex);
    if (pattern == nullptr || !juce::isPositiveAndBelow(noteIndex, static_cast<int>(pattern->notes.size())))
        return false;

    std::vector<int> candidateIndices;
    const auto clickedNote = pattern->notes[static_cast<size_t>(noteIndex)];
    const auto findNextRightIndex = [&]() -> int
    {
        int nextIndex = -1;
        int nextStartTick = std::numeric_limits<int>::max();
        int nextEndTick = std::numeric_limits<int>::max();

        for (int index = 0; index < static_cast<int>(pattern->notes.size()); ++index)
        {
            if (index == noteIndex)
                continue;

            const auto& candidate = pattern->notes[static_cast<size_t>(index)];
            if (candidate.pitch != clickedNote.pitch)
                continue;

            if (candidate.startTick <= clickedNote.startTick)
                continue;

            const auto candidateEndTick = candidate.startTick + candidate.durationTick;
            if (candidate.startTick < nextStartTick
                || (candidate.startTick == nextStartTick && candidateEndTick < nextEndTick)
                || (candidate.startTick == nextStartTick && candidateEndTick == nextEndTick
                    && (nextIndex < 0 || index < nextIndex)))
            {
                nextIndex = index;
                nextStartTick = candidate.startTick;
                nextEndTick = candidateEndTick;
            }
        }

        return nextIndex;
    };

    int selectedCount = 0;
    for (const auto& note : pattern->notes)
    {
        if (note.selected)
            ++selectedCount;
    }

    const bool clickedWasSelected = clickedNote.selected && selectedCount > 0;

    if (clickedWasSelected && selectedCount > 1)
    {
        for (int index = 0; index < static_cast<int>(pattern->notes.size()); ++index)
        {
            if (pattern->notes[static_cast<size_t>(index)].selected)
                candidateIndices.push_back(index);
        }
    }
    else
    {
        candidateIndices.push_back(noteIndex);
        const auto nextIndex = findNextRightIndex();

        if (nextIndex >= 0)
            candidateIndices.push_back(nextIndex);
    }

    if (candidateIndices.size() < 2)
        return false;

    std::array<std::vector<int>, 128> groupsByPitch;
    for (const auto index : candidateIndices)
    {
        const auto pitch = juce::jlimit(0, 127, pattern->notes[static_cast<size_t>(index)].pitch);
        groupsByPitch[static_cast<size_t>(pitch)].push_back(index);
    }

    std::vector<bool> shouldRemove(pattern->notes.size(), false);
    std::vector<MidiNote> mergedNotes;
    int mergeCount = 0;

    for (size_t pitchIndex = 0; pitchIndex < groupsByPitch.size(); ++pitchIndex)
    {
        const auto& group = groupsByPitch[pitchIndex];
        if (group.size() < 2)
            continue;

        MidiNote merged;
        merged.pitch = static_cast<int>(pitchIndex);
        merged.velocity = 1;
        merged.selected = true;
        int minStartTick = std::numeric_limits<int>::max();
        int maxEndTick = 0;

        for (const auto index : group)
        {
            const auto& note = pattern->notes[static_cast<size_t>(index)];
            minStartTick = juce::jmin(minStartTick, note.startTick);
            maxEndTick = juce::jmax(maxEndTick, note.startTick + note.durationTick);
            merged.velocity = juce::jmax(merged.velocity, note.velocity);
            shouldRemove[static_cast<size_t>(index)] = true;
        }

        merged.startTick = juce::jmax(0, minStartTick);
        merged.durationTick = juce::jmax(1, maxEndTick - merged.startTick);
        mergedNotes.push_back(merged);
        ++mergeCount;
    }

    if (mergeCount == 0)
    {
        const auto nextIndex = findNextRightIndex();
        if (nextIndex < 0)
            return false;

        std::fill(shouldRemove.begin(), shouldRemove.end(), false);
        mergedNotes.clear();

        const auto& nextNote = pattern->notes[static_cast<size_t>(nextIndex)];
        const auto clickedEndTick = clickedNote.startTick + clickedNote.durationTick;
        const auto nextEndTick = nextNote.startTick + nextNote.durationTick;

        MidiNote merged;
        merged.pitch = clickedNote.pitch;
        merged.velocity = juce::jmax(clickedNote.velocity, nextNote.velocity);
        merged.selected = true;
        merged.startTick = juce::jmax(0, juce::jmin(clickedNote.startTick, nextNote.startTick));
        merged.durationTick = juce::jmax(1, juce::jmax(clickedEndTick, nextEndTick) - merged.startTick);

        shouldRemove[static_cast<size_t>(noteIndex)] = true;
        shouldRemove[static_cast<size_t>(nextIndex)] = true;
        mergedNotes.push_back(merged);
        mergeCount = 1;
    }

    std::vector<MidiNote> replacementNotes;
    replacementNotes.reserve(pattern->notes.size() - static_cast<size_t>(mergeCount) + mergedNotes.size());
    for (size_t index = 0; index < pattern->notes.size(); ++index)
    {
        if (!shouldRemove[index])
            replacementNotes.push_back(pattern->notes[index]);
    }

    replacementNotes.insert(replacementNotes.end(), mergedNotes.begin(), mergedNotes.end());
    sortMidiNotes(replacementNotes);
    pattern->notes = std::move(replacementNotes);
    projectWriter(updatedProject, true, "Glue Notes");
    return true;
}

std::vector<int> PianoRollComponent::insertIntervals() const
{
    switch (insertMode)
    {
        case PianoRollInsertMode::singleNote: return { 0 };
        case PianoRollInsertMode::majorTriad: return { 0, 4, 7 };
        case PianoRollInsertMode::minorTriad: return { 0, 3, 7 };
        case PianoRollInsertMode::majorFifth: return { 0, 7 };
        case PianoRollInsertMode::minorFifth: return { 0, 6 };
        case PianoRollInsertMode::majorSeventh: return { 0, 4, 7, 11 };
        case PianoRollInsertMode::minorSeventh: return { 0, 3, 7, 10 };
        case PianoRollInsertMode::dominantSeventh: return { 0, 4, 7, 10 };
        case PianoRollInsertMode::suspended2: return { 0, 2, 7 };
        case PianoRollInsertMode::suspended4: return { 0, 5, 7 };
        case PianoRollInsertMode::resolvedMajor: return { 0, 4, 7, 12 };
        case PianoRollInsertMode::resolvedMinor: return { 0, 3, 7, 12 };
    }

    return { 0 };
}

void PianoRollComponent::insertNotesForCurrentMode(MidiPattern& pattern,
                                                   int startTick,
                                                   int basePitch,
                                                   int durationTick,
                                                   int velocity,
                                                   bool select,
                                                   std::vector<int>* insertedIndices) const
{
    const auto intervals = insertIntervals();
    for (const auto interval : intervals)
    {
        MidiNote note;
        note.startTick = juce::jmax(0, startTick);
        note.durationTick = juce::jmax(gridTick(), durationTick);
        note.pitch = juce::jlimit(kPitchMin, kPitchMax, basePitch + interval);
        note.velocity = juce::jlimit(1, 127, velocity);
        note.selected = select;
        pattern.notes.push_back(note);
        if (insertedIndices != nullptr)
            insertedIndices->push_back(static_cast<int>(pattern.notes.size()) - 1);
    }
}

int PianoRollComponent::rowForProgress(float progress, int targetRow) const
{
    progress = juce::jlimit(0.0f, 1.0f, progress);

    switch (pencilDrawMode)
    {
        case PencilDrawMode::step:
        case PencilDrawMode::brush:
        case PencilDrawMode::line:
        case PencilDrawMode::box:
            return juce::roundToInt(juce::jmap(progress,
                                               static_cast<float>(anchorPitchRow),
                                               static_cast<float>(targetRow)));

        case PencilDrawMode::sine:
        {
            const auto angle = progress * juce::MathConstants<float>::twoPi * static_cast<float>(shapeFrequencyCycles)
                - juce::MathConstants<float>::halfPi;
            return juce::roundToInt(static_cast<float>(anchorPitchRow) + std::sin(angle) * static_cast<float>(shapeAmplitudeRows));
        }

        case PencilDrawMode::square:
        {
            const auto phase = std::fmod(progress * static_cast<float>(shapeFrequencyCycles), 1.0f);
            const auto offset = phase < 0.5f ? -shapeAmplitudeRows : shapeAmplitudeRows;
            return anchorPitchRow + offset;
        }

        case PencilDrawMode::saw:
        {
            const auto phase = std::fmod(progress * static_cast<float>(shapeFrequencyCycles), 1.0f);
            return juce::roundToInt(static_cast<float>(anchorPitchRow - shapeAmplitudeRows)
                                    + (phase * static_cast<float>(shapeAmplitudeRows * 2)));
        }

        case PencilDrawMode::triangle:
        {
            const auto phase = std::fmod(progress * static_cast<float>(shapeFrequencyCycles), 1.0f);
            const auto triangle = phase < 0.5f ? (phase * 2.0f) : (2.0f - (phase * 2.0f));
            return juce::roundToInt(static_cast<float>(anchorPitchRow - shapeAmplitudeRows)
                                    + (triangle * static_cast<float>(shapeAmplitudeRows * 2)));
        }

        case PencilDrawMode::circle:
        {
            const auto angle = progress * juce::MathConstants<float>::twoPi * static_cast<float>(shapeFrequencyCycles);
            const auto circleProgress = 0.5f - (0.5f * std::cos(angle));
            const auto vertical = std::sin(angle);
            juce::ignoreUnused(circleProgress);
            return juce::roundToInt(static_cast<float>(anchorPitchRow) + vertical * static_cast<float>(shapeAmplitudeRows));
        }

        case PencilDrawMode::noise:
        {
            const auto range = juce::jmax(1, shapeAmplitudeRows);
            const auto seed = hashedNoiseValue(anchorGridTick
                                               + juce::roundToInt(progress * 4096.0f)
                                               + (shapeFrequencyCycles * 131)
                                               + (anchorPitchRow * 17));
            const auto offset = (seed % ((range * 2) + 1)) - range;
            return anchorPitchRow + offset;
        }
    }

    return targetRow;
}

double PianoRollComponent::valueForProgress(float progress, double targetValue) const
{
    progress = juce::jlimit(0.0f, 1.0f, progress);
    const auto bounds = controllerTargetBounds();
    const auto lowValue = juce::jmin(anchorControllerValue, targetValue);
    const auto highValue = juce::jmax(anchorControllerValue, targetValue);

    auto clampValueToBounds = [&bounds] (double value)
    {
        return juce::jlimit(bounds.first, bounds.second, value);
    };

    switch (pencilDrawMode)
    {
        case PencilDrawMode::step:
        case PencilDrawMode::box:
            return clampValueToBounds(targetValue);

        case PencilDrawMode::brush:
        case PencilDrawMode::line:
            return clampValueToBounds(juce::jmap(static_cast<double>(progress), anchorControllerValue, targetValue));

        case PencilDrawMode::sine:
        {
            const auto angle = progress * juce::MathConstants<float>::twoPi * static_cast<float>(shapeFrequencyCycles)
                - juce::MathConstants<float>::halfPi;
            return clampValueToBounds(anchorControllerValue + std::sin(angle) * (targetValue - anchorControllerValue));
        }

        case PencilDrawMode::square:
        {
            const auto phase = std::fmod(progress * static_cast<float>(shapeFrequencyCycles), 1.0f);
            return clampValueToBounds(phase < 0.5f ? lowValue : highValue);
        }

        case PencilDrawMode::saw:
        {
            const auto phase = std::fmod(progress * static_cast<float>(shapeFrequencyCycles), 1.0f);
            return clampValueToBounds(lowValue + (phase * (highValue - lowValue)));
        }

        case PencilDrawMode::triangle:
        {
            const auto phase = std::fmod(progress * static_cast<float>(shapeFrequencyCycles), 1.0f);
            const auto triangle = phase < 0.5f ? (phase * 2.0f) : (2.0f - (phase * 2.0f));
            return clampValueToBounds(lowValue + (triangle * (highValue - lowValue)));
        }

        case PencilDrawMode::circle:
        {
            const auto angle = progress * juce::MathConstants<float>::twoPi * static_cast<float>(shapeFrequencyCycles);
            const auto vertical = std::sin(angle);
            return clampValueToBounds(anchorControllerValue + vertical * (targetValue - anchorControllerValue));
        }

        case PencilDrawMode::noise:
        {
            const auto seed = hashedNoiseValue(juce::roundToInt(progress * 4096.0f)
                                               + juce::roundToInt(anchorControllerValue * 13.0)
                                               + juce::roundToInt(targetValue * 7.0)
                                               + (shapeFrequencyCycles * 97));
            const auto ratio = static_cast<double>(seed % 10000) / 9999.0;
            return clampValueToBounds(lowValue + ((highValue - lowValue) * ratio));
        }
    }

    return clampValueToBounds(targetValue);
}

void PianoRollComponent::rebuildShapePreview(juce::Point<float> currentPosition, bool adjustFrequency)
{
    auto* pattern = singlePatternGesture ? &gesturePreview : patternForSection(previewProject, currentSectionIndex());
    if (singlePatternGesture)
        gesturePreview = gestureStart;
    else if (pattern)
        if (const auto* source=patternForSection(beforeProject,currentSectionIndex())) *pattern=*source;
    if (pattern == nullptr)
        return;

    clearSelection(*pattern);

    const auto currentTick = xToGridStartTick(currentPosition.x);
    const auto currentRow = pitchRowForY(currentPosition.y);
    const auto minTick = juce::jmin(anchorGridTick, currentTick);
    const auto maxTick = juce::jmax(anchorGridTick, currentTick);
    const auto leftToRight = currentTick >= anchorGridTick;
    const auto lineStartRow = leftToRight ? anchorPitchRow : currentRow;
    const auto lineEndRow = leftToRight ? currentRow : anchorPitchRow;
    const auto step = gridTick();

    if (pencilDrawMode == PencilDrawMode::noise)
    {
        shapeAmplitudeRows = juce::jlimit(1, 36, std::abs(currentRow - anchorPitchRow));
        shapeFrequencyCycles = adjustFrequency
            ? juce::jlimit(2, 8, 2 + (std::abs(currentTick - anchorGridTick) / juce::jmax(1, step * 4)))
            : 1;
    }
    else if (adjustFrequency
        && pencilDrawMode != PencilDrawMode::line
        && pencilDrawMode != PencilDrawMode::box
        && pencilDrawMode != PencilDrawMode::brush)
        shapeFrequencyCycles = juce::jlimit(1, 16, std::abs(currentRow - anchorPitchRow) + 1);
    else
        shapeAmplitudeRows = juce::jlimit(1, 36, std::abs(currentRow - anchorPitchRow));

    const auto rootVelocity = 100;
    std::set<juce::int64> insertedKeys;
    std::vector<std::pair<int, int>> placements;

    const auto appendPlacement = [&placements, &insertedKeys] (int tick, int pitch)
    {
        const auto key = (static_cast<juce::int64>(tick) << 8) | static_cast<juce::int64>(juce::jlimit(0, 127, pitch));
        if (insertedKeys.insert(key).second)
            placements.emplace_back(juce::jmax(0, tick), juce::jlimit(0, 127, pitch));
    };

    if (pencilDrawMode == PencilDrawMode::brush)
    {
        if (drawPathPoints.empty())
            drawPathPoints.push_back({ tickToX(anchorGridTick), rulerHeight() + (static_cast<float>(anchorPitchRow) * cellHeight) });
        drawPathPoints.push_back(currentPosition);

        for (size_t pointIndex = 1; pointIndex < drawPathPoints.size(); ++pointIndex)
        {
            const auto startPoint = drawPathPoints[pointIndex - 1];
            const auto endPoint = drawPathPoints[pointIndex];
            const auto sampleCount = juce::jmax(1,
                                                juce::jmax(std::abs(xToGridStartTick(endPoint.x) - xToGridStartTick(startPoint.x)) / juce::jmax(1, step),
                                                           std::abs(pitchRowForY(endPoint.y) - pitchRowForY(startPoint.y))));

            for (int sample = 0; sample <= sampleCount; ++sample)
            {
                const auto progress = static_cast<float>(sample) / static_cast<float>(sampleCount);
                const auto x = juce::jmap(progress, startPoint.x, endPoint.x);
                const auto y = juce::jmap(progress, startPoint.y, endPoint.y);
                appendPlacement(xToGridStartTick(x), pitchForY(y));
            }
        }
    }
    else if (pencilDrawMode == PencilDrawMode::box)
    {
        const auto rowMin = juce::jmin(anchorPitchRow, currentRow);
        const auto rowMax = juce::jmax(anchorPitchRow, currentRow);
        for (int tick = minTick; tick <= maxTick; tick += step)
        {
            for (int row = rowMin; row <= rowMax; ++row)
                appendPlacement(tick, rowToPitch(row));
        }
    }
    else if (pencilDrawMode == PencilDrawMode::noise)
    {
        const auto density = juce::jmax(1, shapeFrequencyCycles);
        const auto noiseStep = juce::jmax(1, step / density);
        for (int tick = minTick; tick <= maxTick; tick += noiseStep)
        {
            const auto progress = maxTick == minTick
                ? 0.0f
                : static_cast<float>(tick - minTick) / static_cast<float>(juce::jmax(1, maxTick - minTick));
            appendPlacement(tick, rowToPitch(rowForProgress(progress, currentRow)));
        }
    }
    else
    {
        const auto stepCount = juce::jmax(1, ((maxTick - minTick) / juce::jmax(1, step)) + 1);
        for (int stepIndex = 0; stepIndex < stepCount; ++stepIndex)
        {
            const auto progress = stepCount <= 1 ? 0.0f : static_cast<float>(stepIndex) / static_cast<float>(stepCount - 1);
            const auto tick = minTick + (stepIndex * step);
            const auto row = pencilDrawMode == PencilDrawMode::line
                ? juce::roundToInt(juce::jmap(progress,
                                              static_cast<float>(lineStartRow),
                                              static_cast<float>(lineEndRow)))
                : rowForProgress(progress, currentRow);
            appendPlacement(tick, rowToPitch(row));
        }
    }

    std::vector<int> insertedIndices;
    for (const auto& placement : placements)
        insertNotesForCurrentMode(*pattern, placement.first, placement.second, noteLengthTick(), rootVelocity, true, &insertedIndices);

    sortMidiNotes(pattern->notes);
    selectedSnapshots.clear();
    for (int index = 0; index < static_cast<int>(pattern->notes.size()); ++index)
    {
        const auto& note = pattern->notes[static_cast<size_t>(index)];
        if (!note.selected)
            continue;
        selectedSnapshots.push_back({ index, note.startTick, note.pitch, note.durationTick });
    }
}

const MidiPattern* PianoRollComponent::velocityStrokePattern() const
{
    if (!singlePatternGesture || !previewActive || !controllerLaneInteraction
        || interaction != Interaction::drawShape || !controllerTargetEditsVelocity())
        return nullptr;
    const auto* pattern = currentPattern();
    return pattern && pattern->id == gesturePreview.id ? &gesturePreview : nullptr;
}

void PianoRollComponent::updateVelocityPreview(int tick, double value)
{
    // Notes don't move during a velocity gesture. Reuse both snapshots and
    // visit only the new brush segment, or the old and new shape bounds.
    auto* current = singlePatternGesture ? &gesturePreview : patternForSection(previewProject, currentSectionIndex());
    const auto* original = singlePatternGesture ? &gestureStart : patternForSection(beforeProject, currentSectionIndex());
    if (!current || !original || current->notes.size() != original->notes.size())
        return;

    const bool brush = pencilDrawMode == PencilDrawMode::brush;
    const auto from = brush ? lastControllerTick : anchorGridTick;
    const auto step = gridTick();
    const auto lo = juce::jmin(from, tick);
    const auto hi = juce::jmax(from, tick);
    const auto visitLo = juce::jmin(lo, lastControllerTick);
    const auto visitHi = juce::jmax(hi, lastControllerTick);
    auto& notes = current->notes;
    auto it = std::lower_bound(notes.begin(), notes.end(), visitLo,
                               [] (const MidiNote& note, int start) { return note.startTick < start; });
    int dirtyLeft = std::numeric_limits<int>::max(), dirtyRight = -1;
    for (; it != notes.end() && it->startTick / step * step <= visitHi; ++it)
    {
        // Humanised notes and chords belong to the cell containing their onset.
        const int cell = it->startTick / step * step;
        const auto initial = original->notes[static_cast<size_t>(it - notes.begin())].velocity;
        int next = initial;
        if (cell >= lo && cell <= hi)
        {
            const double progress = from == tick ? 1.0 : (cell - from) / double(tick - from);
            const auto point = from == tick ? value
                             : brush ? juce::jmap(progress, lastControllerValue, value)
                                     : valueForProgress(static_cast<float>(progress), value);
            next = juce::jlimit(1, 127, juce::roundToInt(point));
        }

        if (next == it->velocity)
            continue;
        changedVelocities += int(next != initial) - int(it->velocity != initial);
        it->velocity = next;
        dirtyLeft = juce::jmin(dirtyLeft, it->startTick);
        dirtyRight = juce::jmax(dirtyRight, it->startTick + it->durationTick);
    }
    lastControllerTick = tick;
    lastControllerValue = value;
    if (dirtyRight < dirtyLeft)
        return;

    if (velocityStrokeChanged) velocityStrokeChanged(this);
    const auto x = (int)std::floor(tickToX(dirtyLeft)) - 3;
    repaint(x, 0, (int)std::ceil(tickToX(dirtyRight)) + 6 - x, getHeight());
}

void PianoRollComponent::rebuildControllerPreview(juce::Point<float> currentPosition, bool adjustFrequency)
{
    const auto currentTick = xToGridStartTick(currentPosition.x);
    const auto targetValue = controllerValueForY(currentPosition.y);
    const auto step = gridTick();

    if (adjustFrequency
        && pencilDrawMode != PencilDrawMode::line
        && pencilDrawMode != PencilDrawMode::box
        && pencilDrawMode != PencilDrawMode::brush)
    {
        const auto bounds = controllerTargetBounds();
        const auto span = juce::jmax(1.0, bounds.second - bounds.first);
        shapeFrequencyCycles = juce::jlimit(1,
                                            16,
                                            1 + juce::roundToInt((std::abs(targetValue - anchorControllerValue) / span) * 12.0));
    }

    if (controllerTargetEditsVelocity())
    {
        updateVelocityPreview(currentTick, targetValue);
        return;
    }

    // CC and track automation stay in a single lane until mouse-up. Brush
    // strokes keep earlier segments, while retracting a shape restores its tail.
    const bool brush = pencilDrawMode == PencilDrawMode::brush;
    const int from = brush ? lastControllerTick : anchorGridTick;
    if (!brush) lanePreview.points = laneStart.points;
    const int first = juce::jmin(from, currentTick);
    const int last = juce::jmax(from, currentTick);
    const int storedFirst = controllerStoredTickFromLocalTick(first);
    const int storedLast = controllerStoredTickFromLocalTick(last);
    auto& points = lanePreview.points;
    const auto begin = std::lower_bound(points.begin(), points.end(), storedFirst,
        [](const AutomationPoint& p, int tick) { return p.tick < tick; });
    const auto end = std::upper_bound(begin, points.end(), storedLast,
        [](int tick, const AutomationPoint& p) { return tick < p.tick; });
    const auto insert = points.erase(begin, end);
    const bool endpoints = pencilDrawMode == PencilDrawMode::box || pencilDrawMode == PencilDrawMode::step;
    const int count = endpoints ? (last == first ? 1 : 2) : 1 + (last - first) / step;
    auto dest = points.insert(insert, (size_t)count, AutomationPoint{});
    for (int i = 0; i < count; ++i)
    {
        const auto tick = endpoints && i == 1 ? last : first + step * i;
        const auto progress = from == currentTick ? 1.0 : (tick - from) / double(currentTick - from);
        const auto value = from == currentTick || endpoints ? targetValue
                         : brush ? juce::jmap(progress, lastControllerValue, targetValue)
                                 : valueForProgress((float)progress, targetValue);
        *dest++ = { storedFirst + tick - first, value };
    }
    lastControllerValue = targetValue;
    lastControllerTick = currentTick;
}

void PianoRollComponent::writeControllerLane(const juce::String& action)
{
    auto updated = project();
    auto* lane = editableControllerLane(updated, true);
    if (!lane) return;
    *lane = lanePreview;
    if (controllerTargetEditsPatternLane())
    {
        auto* pattern = patternForSection(updated, currentSectionIndex());
        if (!pattern) return;
        sanitisePatternControllerLanes(*pattern);
    }
    else
    {
        const auto index = currentTrackIndex();
        if (!juce::isPositiveAndBelow(index, (int)updated.tracks.size())) return;
        sanitiseAutomationLanes(updated.tracks[(size_t)index]);
    }
    projectWriter(updated, true, action);
}

int PianoRollComponent::hitTestNote(juce::Point<float> position, juce::String& edgeOut) const
{
    const auto resizeMargin = 5.0f;
    const auto& notes = drawingPattern().notes;
    for (int index = static_cast<int>(notes.size()) - 1; index >= 0; --index)
    {
        const auto& note = notes[(size_t)index];
        if (position.x < tickToX(note.startTick) || position.x > tickToX(note.startTick)+juce::jmax(1.f,tickToX(note.startTick+note.durationTick)-tickToX(note.startTick)))continue;
        const auto rect = noteRect(note);
        if (!rect.contains(position))
            continue;

        if (position.x <= rect.getX() + resizeMargin)
            edgeOut = "left";
        else if (position.x >= rect.getRight() - resizeMargin)
            edgeOut = "right";
        else
            edgeOut = "body";
        return index;
    }

    edgeOut.clear();
    return -1;
}

void PianoRollComponent::updateCursorForPosition(juce::Point<float> position)
{
    if (hitTestTransportMarker(position) != Interaction::none)
    {
        setMouseCursor(juce::MouseCursor::PointingHandCursor);
        return;
    }

    if (isControllerLanePosition(position))
    {
        setMouseCursor(toolMode == EditorToolMode::pencil ? juce::MouseCursor::CrosshairCursor
                                                          : juce::MouseCursor::NormalCursor);
        return;
    }

    if (toolMode == EditorToolMode::eraser)
    {
        setMouseCursor(juce::MouseCursor::CrosshairCursor);
        return;
    }

    juce::String edge;
    const auto hit = hitTestNote(position, edge);
    if (hit < 0)
    {
        setMouseCursor(toolMode == EditorToolMode::pencil ? juce::MouseCursor::CrosshairCursor
                                                          : juce::MouseCursor::NormalCursor);
        return;
    }

    if (toolMode == EditorToolMode::glue)
    {
        setMouseCursor(glueToolCursor());
        return;
    }

    if (toolMode == EditorToolMode::scissors)
    {
        setMouseCursor(scissorsToolCursor());
        return;
    }

    if (edge == "left" || edge == "right")
        setMouseCursor(juce::MouseCursor::LeftRightResizeCursor);
    else
        setMouseCursor(juce::MouseCursor::DraggingHandCursor);
}

void PianoRollComponent::applyPreviewNoUndo()
{
    projectWriter(previewProject, false, {});
}

void PianoRollComponent::commitPreviewUndoable(const juce::String& actionName)
{
    projectWriter(previewProject, true, actionName);
}

} // namespace aims
