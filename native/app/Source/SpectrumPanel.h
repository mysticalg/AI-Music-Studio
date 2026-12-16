#pragma once
#include "../../analysis/Spectrum.h"
#include "../../../plugins/AdvancedVSTi/Source/FrameClock.h"
#include "ProjectModel.h"
#include <juce_gui_basics/juce_gui_basics.h>
#include <functional>

namespace aims
{
// Non-destructive comparison of one channel, a folder sum and the master.
// The provider is borrowed only for the duration of a message-thread call.
class SpectrumPanel final : public juce::Component
{
public:
    using Feed=mutagen::analysis::MixFeed;
    using Source=std::function<Feed*()>;
    using Project=std::function<const ProjectState&()>;
    SpectrumPanel(Project,Source);
    ~SpectrumPanel() override;
    void inspect(int track, const juce::String& folder={}, bool masterOnly=false);
    void stop();
    void refresh();
    void paint(juce::Graphics&) override;
    void resized() override;
    void mouseMove(const juce::MouseEvent&) override;
    void mouseExit(const juce::MouseEvent&) override;
    void mouseDown(const juce::MouseEvent&) override;
    void mouseDrag(const juce::MouseEvent&) override;
    void mouseDoubleClick(const juce::MouseEvent&) override;
    void mouseWheelMove(const juce::MouseEvent&,const juce::MouseWheelDetails&) override;

private:
    using Band=mutagen::analysis::Spectrum<13>;
    using Rect=juce::Rectangle<float>;
    using Point=juce::Point<float>;
    static constexpr int samples=240, rows=54;
    struct Lane
    {
        juce::String title;
        juce::Colour colour;
        juce::TextButton button;
        Band trace;
        std::array<std::array<float,samples>,rows> history {};
        Lane(const juce::String&,juce::Colour);
        void clear();
    };
    Lane track {"Track",juce::Colour(0xff70b7ff)};
    Lane group {"Folder",juce::Colour(0xffc29bff)};
    Lane master {"Master",juce::Colour(0xff65e4c6)};
    Lane* lanes[3] {&track,&group,&master};
    Project getProject;
    Source source;
    juce::ComboBox trackNames,groupNames,channel,range,waterSource;
    juce::TextButton view{"3D history"}, freeze{"Freeze"}, peak{"Peak hold"}, reset{"Reset"};
    juce::String folderId;
    std::vector<unsigned char> membership;
    int selected=-1, rate=48000, historyIndex=0, idle=0, choiceTick=0;
    std::array<double,rows> times {};
    unsigned generation=0;
    bool subscribed=false, frozen=false;
    float bottom=-84, ceiling=0, low=0, high=1;
    float slope=.44f, perspective=.18f;
    Rect plot;
    Point cursor{-1,-1}, start;
    float startLow=0,startHigh=1,startSlope=0,startPerspective=0;
    double lastFrame=0, lastHistory=-100.;
    mutagen::ui::FrameClock displayClock;
    void updateFrame();
    void updateChoices(bool force);
    void connect();
    void clear();
    void resetView();
    void updateView();
    void drawSpectrum(juce::Graphics&);
    void drawHistory(juce::Graphics&);
    void drawCursor(juce::Graphics&);
    void drawLegend(juce::Graphics&);
    void appendHistory();
    float hz(float position) const;
    float dbY(float db) const;
    float logX(float freq) const;
    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR(SpectrumPanel)
};
} // namespace aims
