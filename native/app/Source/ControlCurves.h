#pragma once
#include "GrooveFeatures.h"
#include "GrooveCurve.h"

namespace aims::rebuild::groove
{
// Estimate editable control trajectories from short neighbourhoods, with no
// absolute time, file name or source audio in the stored model.
struct Controls
{
    std::vector<Vec<curve::count>> values;
    explicit Controls(const Scan &scan)
    {
        std::vector<Vec<48>> input(scan.frames.size());
        for (int i = 0; i < scan.size(); ++i)
            input[size_t(i)] = dense(inputs(scan.at(i)), curve::frame);
        values.resize(input.size());
        for (int i = 0; i < scan.size(); ++i)
        {
            Vec<48 * std::size(curve::context)> history;
            auto dest = history.begin();
            for (int offset : curve::context)
            {
                const auto &frame = input[size_t(std::clamp(i + offset, 0, scan.size() - 1))];
                dest = std::copy(frame.begin(), frame.end(), dest);
            }
            auto state = dense(dense(history, curve::neighbours), curve::parts);
            values[size_t(i)] = dense(state, curve::controls, false, true);
        }
    }
    double operator()(int frame, int index) const
    {
        frame = std::clamp(frame, 0, int(values.size()) - 1);
        return curve::centre[index] + curve::spread[index] * limit(values[size_t(frame)][size_t(index)], -3.2, 3.2);
    }
};
} // namespace aims::rebuild::groove
