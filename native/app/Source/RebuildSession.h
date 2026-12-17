#pragma once
#include "cli/Edit.h"

namespace aims::rebuild
{
// Keep the live session untouched while building and validating the new one.
// VST3 discovery and preset instantiation run on JUCE's message thread. The
// much longer audio analysis is performed separately on the import worker.
inline juce::Result makeSession(const juce::Array<juce::var>& operations, ProjectFileData& destination)
{
    jassert(juce::MessageManager::getInstance()->isThisTheMessageThread());
    try
    {
        cli::Library library;
        ProjectFileData next;
        auto& project = next.project;
        project.bpm = 120;
        for (const auto& operation : operations)
            cli::apply(project, library, operation);
        project.recalculateTimeFields();
        cli::validate(project, library);
        destination = std::move(next);
        return juce::Result::ok();
    }
    catch (const cli::Failure& e)
    {
        return juce::Result::fail(e.message);
    }
    catch (const std::exception& e)
    {
        return juce::Result::fail(juce::String::fromUTF8(e.what()));
    }
}
} // namespace aims::rebuild
