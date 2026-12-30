#pragma once

#include "ProjectModel.h"

namespace aims
{
// Imports the supported Cubase RIFF/NUND arrangement into an independent
// Mutagen project. The source CPR and its media are never modified.
juce::Result importCprFileToProject(const juce::File& file,
                                    ProjectState& project,
                                    juce::StringArray& warnings);
}
