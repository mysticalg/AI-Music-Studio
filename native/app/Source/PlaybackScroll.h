#pragma once

#include <juce_gui_basics/juce_gui_basics.h>

namespace aims
{
enum class LocatorMode { off, follow, chase };

// The start of a JUCE viewport cannot scroll past zero. While chasing, give
// the timeline real space at both ends. Keep that space in view coordinates
// only, so playback, snapping, and the saved project retain their timing.
struct PlaybackScroll
{
    int before = 0, after = 0;

    template <typename Resize, typename PlayheadX>
    void update(juce::Component& timeline, LocatorMode mode, int headerWidth,
                Resize resize, PlayheadX playheadX, int sharedCentre = -1)
    {
        if (mode == LocatorMode::off && before == 0 && after == 0)
            return;

        auto* view = timeline.findParentComponentOfClass<juce::Viewport>();
        if (view == nullptr) return;
        const bool chase = mode == LocatorMode::chase;
        const auto oldX = view->getViewPositionX() - before;
        const auto y = view->getViewPositionY();
        // A new horizontal scrollbar can also make the vertical one appear.
        // Resolve that change immediately, then leave the size alone per frame.
        for (int pass = 0; pass < 2; ++pass)
        {
            const int width = view->getMaximumVisibleWidth();
            if (width <= 0 && mode != LocatorMode::off) return;
            const int centre = sharedCentre >= 0 ? sharedCentre : width / 2;
            const int left = chase ? juce::jmax(0, centre - headerWidth) : 0;
            const int right = chase ? juce::jmax(0, width - centre) : 0;
            if (before == left && after == right) break;
            before = left;
            after = right;
            resize();
            timeline.repaint();
        }

        int target = oldX + before;
        if (mode != LocatorMode::off)
        {
            const int width = view->getMaximumVisibleWidth();
            const int x = juce::roundToInt(playheadX());
            const int margin = juce::jmin(48, width / 8);
            if (chase)
                target = x - (sharedCentre >= 0 ? sharedCentre : width / 2);
            else if (x < target + margin || x > target + width - margin)
                target = x - width / 5;
        }
        target = juce::jmax(0, target);
        if (target != view->getViewPositionX())
            view->setViewPosition(target, y);
    }
};
} // namespace aims
