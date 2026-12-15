#pragma once
#include <algorithm>
#include <cmath>

namespace aims::mix
{
// Existing projects store absolute automation points. Their original fader
// and pan positions must leave every point (including a fade to zero) intact.
inline float volumeReference(float reference) noexcept
{
    return std::isfinite(reference) && reference >= 1.0e-6f && reference <= 2.f ? reference : 1.f;
}

inline float volumeAt(float point, float trim) noexcept
{
    return std::clamp(point * trim, 0.f, 2.f);
}

inline float panAt(float point, float offset) noexcept
{
    return std::clamp(point + offset, -1.f, 1.f);
}

// Smooth the manual control only. Preserve the timing and shape of the
// automation underneath it, even if a new point falls during a drag.
struct FaderRamp
{
    FaderRamp(float previous, float target, int samples) noexcept
        : start(previous), end(target),
          length(previous == target ? 0 : std::clamp(samples, 1, 64)),
          step((target - previous) / (float) std::max(1, length)) {}

    float at(int i) const noexcept { return i < length ? start + step * (float) i : end; }
    bool moving() const noexcept { return length != 0; }
private:
    float start, end;
    int length;
    float step;
};
}
