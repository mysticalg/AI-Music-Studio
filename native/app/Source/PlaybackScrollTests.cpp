// Use JUCE's real scrollbars, transforms, and painting offscreen.
#include "ArrangementOverviewComponent.h"
#include "PianoRollComponent.h"
#include <algorithm>
#include <iostream>
#include <stdexcept>

namespace aims
{
struct PlaybackScrollChecks
{
    static void check(bool condition, const char* why)
    {
        if (!condition) throw std::runtime_error(why);
    }

    static void line(juce::Component& editor, juce::Viewport& vp, int centre)
    {
        const auto image = editor.createComponentSnapshot(vp.getViewArea());
        const auto colour = image.getPixelAt(centre, image.getHeight() - 12);
        check(colour.getARGB() == 0xffff6666, "Painted locator is off centre");
    }

    static void run(const juce::File& input, const juce::File& frames)
    {
        ProjectFileData file;
        auto& song = file.project;
        song.tracks.resize(22);
        song.timing.amount = 65;
        auto& pattern = song.midiPatterns.emplace_back();
        pattern.id = "phrase";
        pattern.lengthTicks = 1920;
        pattern.notes = {{0, 210, 64, 94}, {240, 200, 66, 111}};
        auto& clip = song.midiSections.emplace_back();
        clip.trackIndex = 0;
        clip.startTick = 1920 + 60;
        clip.patternId = pattern.id;
        clip.lengthTicks = 1920;
        song.rightLocatorTick = 550 * 1920;
        song.recalculateTimeFields();
        const auto get = [&]() -> const ProjectState& { return song; };
        const auto noEdit = [](const ProjectState&, bool, const juce::String&)
        {
            check(false, "Scrolling modified the song");
        };
        const auto first = [] { return 0; };
        ArrangementOverviewComponent grid(get, noEdit, first, {}, {}, {});
        juce::Viewport vp;
        vp.setScrollBarThickness(11);
        vp.setViewedComponent(&grid, false);
        const int end = song.rightLocatorTick;
        int positions = 0;
        for (bool docked : {true, false})
        {
            grid.hasTrackList = docked;
            grid.refreshFromModel();
            for (auto width : {943, 430, 1480, 195})
            {
                vp.setSize(width, 315);
                vp.setViewPosition(0, 137);
                for (float scale : {1.f, 25.5f, 147.f, 639.f})
                {
                    grid.setHorizontalZoom(scale);
                    for (const int tick : {0, 60, 1008, 14153, end - 1, end, 1920, 0, 93233})
                    {
                        song.playheadTick = tick;
                        grid.followPlayhead(LocatorMode::chase);
                        const auto centre = vp.getMaximumVisibleWidth() / 2;
                        check(juce::roundToInt(grid.tickToX(tick)) - vp.getViewPositionX() == centre,
                              "Arrangement reset, loop, resize or seek");
                        check(vp.getViewPositionY() == 137 && grid.rulerY == 137, "Vertical position changed");
                        if (tick == 0 || tick == end) line(grid, vp, centre);
                        ++positions;
                    }
                }
            }
            const auto origin = vp.getViewPositionX();
            grid.dragMode = ArrangementOverviewComponent::DragMode::moveSection;
            song.playheadTick = 200;
            grid.followPlayhead(LocatorMode::chase);
            check(vp.getViewPositionX() == origin, "Chase moved during clip edit");
            grid.dragMode = ArrangementOverviewComponent::DragMode::none;
            grid.followPlayhead(LocatorMode::chase);
            check(vp.getViewPositionX() < origin, "Did not resume after clip edit");
            vp.setSize(801, 331);
            song.playheadTick = 12 * 1920;
            grid.followPlayhead(LocatorMode::chase);
            const int old = juce::roundToInt(grid.tickToX(song.playheadTick)) - vp.getViewPositionX();
            grid.followPlayhead(LocatorMode::off);
            check(juce::roundToInt(grid.tickToX(song.playheadTick)) - vp.getViewPositionX() == old
                  && grid.playbackScroll.before == 0 && grid.playbackScroll.after == 0,
                  "Disabling chase lost anchor or left extra scroll space");
            const int still = vp.getViewPositionX();
            song.playheadTick += 60;
            grid.followPlayhead(LocatorMode::follow);
            check(still == vp.getViewPositionX(), "Follow paged too soon");
            song.playheadTick += 1920;
            grid.followPlayhead(LocatorMode::off);
            check(still == vp.getViewPositionX(), "Manual scrolling overridden");
            grid.followPlayhead(LocatorMode::follow);
            check(vp.getViewPositionX() == juce::roundToInt(grid.tickToX(song.playheadTick))
                    - vp.getMaximumVisibleWidth() / 5, "Edge paging failed");
        }

        {
            PianoRollComponent notes(get, first, first, noEdit), velocity(get, first, first, noEdit);
            notes.setSurfaceMode(PianoRollComponent::SurfaceMode::notesOnly);
            velocity.setSurfaceMode(PianoRollComponent::SurfaceMode::controllerOnly);
            juce::Viewport upper, lower;
            upper.setViewedComponent(&notes, false);
            lower.setViewedComponent(&velocity, false);
            lower.setScrollBarsShown(false, true);
            upper.setSize(770, 210);
            lower.setSize(770, 154);
            upper.setViewPosition(0, 92);
            const int centre = upper.getMaximumVisibleWidth() / 2;
            const int start = clip.startTick;
            for (int tick : {start - 1, start, start + 180, start + 240, start + 8010, end, start + 3840})
            {
                song.playheadTick = tick;
                notes.chasePlayhead(true);
                velocity.chasePlayhead(true, centre);
                check(juce::roundToInt(notes.tickToX(tick - start)) - upper.getViewPositionX() == centre,
                      "Piano roll lost centre with swing or clip offset");
                check(upper.getViewPositionX() == lower.getViewPositionX() && upper.getViewPositionY() == 92,
                      "Note and velocity scroll diverged");
                check(notes.tickToX(tick - start) == velocity.tickToX(tick - start), "Split lane time mismatch");
                if (tick >= start)
                {
                    line(notes, upper, centre);
                    line(velocity, lower, centre);
                }
            }
            velocity.interaction = PianoRollComponent::Interaction::drawShape;
            const int old = lower.getViewPositionX();
            song.playheadTick = end;
            velocity.chasePlayhead(true, centre);
            check(velocity.isEditingTimeline() && lower.getViewPositionX() == old, "Moved under velocity brush");
            velocity.interaction = PianoRollComponent::Interaction::none;
            notes.chasePlayhead(false);
            velocity.chasePlayhead(false);
            check(upper.getViewPositionX() == lower.getViewPositionX(), "Lanes lost sync on stop");
        }
        check(song.rightLocatorTick == end && clip.startTick == 1980, "Transport or clip moved");
        std::cout << positions << " centred positions, painted lines, loops, vertical scroll, edits, swing, "
                     "linked lanes, Follow and Off passed" << std::endl;

        if (input == juce::File{}) return;
        check(loadProjectFile(input, file).wasOk(), "Could not load chase benchmark");
        grid.hasTrackList = true;
        grid.setLaneHeight(56.f);
        grid.setHorizontalZoom(297.f);
        grid.refreshFromModel();
        vp.setSize(1051, 491);
        vp.setViewPosition(0, 0);
        std::vector<double> paintMs, scrollMs;
        const auto area = vp.getViewArea();
        // Reuse a software framebuffer. Creating a fresh native texture and
        // reading it back for each frame measures the driver transfer as well.
        juce::Image image(juce::Image::ARGB, area.getWidth(), area.getHeight(), true,
                          juce::SoftwareImageType{});
        if (frames != juce::File{}) check(frames.createDirectory().wasOk(), "Frame directory");
        const int count = frames == juce::File{} ? 120 : 360;
        for (int i = 0; i < count; ++i)
        {
            const auto start = juce::Time::getMillisecondCounterHiRes();
            const int old = song.playheadTick;
            song.playheadTick = secondsToTick(song, 20.0 + i / 60.0);
            grid.followPlayhead(LocatorMode::chase);
            grid.repaintPlayhead(old);
            scrollMs.push_back(juce::Time::getMillisecondCounterHiRes() - start);
            {
                juce::Graphics graphics(image);
                graphics.setOrigin(-vp.getViewPositionX(), -vp.getViewPositionY());
                grid.paint(graphics);
            }
            paintMs.push_back(juce::Time::getMillisecondCounterHiRes() - start);
            check(image.getPixelAt(vp.getMaximumVisibleWidth()/2, 190).getARGB() == 0xffff6666,
                  "Playback locator moved");
            if (frames != juce::File{})
            {
                auto path = frames.getChildFile(juce::String(i) + ".png");
                juce::MemoryOutputStream stream;
                check(juce::PNGImageFormat().writeImageToStream(image, stream)
                      && path.replaceWithData(stream.getData(), stream.getDataSize()), "Frame write");
            }
        }
        std::sort(paintMs.begin(), paintMs.end());
        std::sort(scrollMs.begin(), scrollMs.end());
        std::cout << song.tracks.size() << " tracks, " << song.midiSections.size() << " clips, "
                  << count << " positions at 60 Hz, scroll p95 " << scrollMs[count*95/100]
                  << " ms, scroll + software paint median " << paintMs[count/2]
                  << " ms, p95 " << paintMs[count*95/100] << " ms" << std::endl;
    }
};
}
void checkPlaybackScroll(const juce::File& project, const juce::File& frames)
{
    aims::PlaybackScrollChecks::run(project, frames);
}
