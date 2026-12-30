#pragma once

#include "ProjectModel.h"

namespace aims
{
// Selects the factory programs chosen by the CPR mapper and embeds playable
// VST3 state in the imported project. Never attempts to load VST2 state.
juce::Result applyImportedCubasePresets(ProjectState& project, juce::StringArray& audit);
}
