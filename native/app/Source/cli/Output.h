#pragma once
#include "Edit.h"
#if JUCE_WINDOWS
#include <windows.h>
#elif JUCE_MAC
#include <stdio.h>
#elif JUCE_LINUX
#include <fcntl.h>
#include <stdio.h>
#endif

namespace cli
{
// Stage on the same volume. Never replace another writer's output, including in a race.
struct Destination
{
    File finalFile, stage;
    Destination(String value, String extension)
    {
        require(value.isNotEmpty(), "Provide --out with a new destination", 2);
        finalFile = path(value);
        require(extension.isEmpty() || finalFile.hasFileExtension(extension), "Expected " + extension + " output", 2);
        require(!finalFile.exists(), "Destination exists. Choose a new --out path.", 3);
        check(finalFile.getParentDirectory().createDirectory(), 3);
        stage = finalFile.getSiblingFile(".mutagen-" + Uuid().toString() + extension);
    }
    ~Destination()
    {
        stage.deleteRecursively();
    }
    void commit()
    {
        auto src = stage.getFullPathName(), dst = finalFile.getFullPathName();
#if JUCE_WINDOWS
        bool ok = MoveFileW(src.toWideCharPointer(), dst.toWideCharPointer()) != 0;
#elif JUCE_MAC
        bool ok = renamex_np(src.toRawUTF8(), dst.toRawUTF8(), RENAME_EXCL) == 0;
#elif JUCE_LINUX
        bool ok = renameat2(AT_FDCWD, src.toRawUTF8(), AT_FDCWD, dst.toRawUTF8(), RENAME_NOREPLACE) == 0;
#else
        bool ok = false;
#endif
        require(ok, "Cannot publish output. Check destination permissions and choose a fresh name.", 3);
    }
};

inline var writeProject(Args& args, Library& library, const Array<var>* generated = nullptr)
{
    bool create = args.command == "create", dry = args.take("--dry-run");
    auto source = args.option("--ops"), out = args.option("--out");
    int bpm = create ? args.index("--bpm", 120) : 120;
    auto input = args.finish(!create);
    require(create || source.isNotEmpty(), "edit requires --ops FILE or --ops -", 2);
    require(dry || out.isNotEmpty(), "Specify --dry-run or --out NEW.aims", 2);
    ProjectFileData doc;
    auto& p = doc.project;
    if (create)
    {
        p.bpm = integer(bpm, "bpm", 20, 300);
        if (generated != nullptr)
        {
            for (const auto& operation : *generated)
                apply(p, library, operation);
        }
        else if (source.isEmpty())
            apply(p, library, obj({{"op", "track"}, {"instrument", "AI Piano"}}));
    }
    else
        doc = load(path(input));
    if (source.isNotEmpty())
        edit(p, library, source);
    p.recalculateTimeFields();
    validate(p, library);
    auto result = summary(p, library.warnings);
    put(result, "dry_run", dry);
    if (!dry)
    {
        Destination dest(out, ".aims");
        for (auto& entry : p.vstRack)
            entry.path = "@bundled/" + File(entry.path).getFileName();
        check(saveProjectFile(dest.stage, doc), 3);
        auto saved = load(dest.stage);
        validate(saved.project, library);
        require(p.getTotalNoteCount() == saved.project.getTotalNoteCount(), "Note count changed on reload", 3);
        dest.commit();
        put(result, "out", dest.finalFile.getFullPathName());
    }
    return result;
}

inline var render(Args& args, Library& library)
{
    bool stems = args.command == "stems";
    bool strict = args.take("--check-signal");
    int only = stems ? -1 : args.index("--track", -1);
    int rate = args.index("--rate", 48000);
    int start = args.index("--start", -1), end = args.index("--end", -1);
    auto out = args.option("--out");
    require(rate == 44100 || rate == 48000 || rate == 96000, "--rate must be 44100, 48000 or 96000", 2);
    auto doc = load(path(args.finish(true)));
    auto& p = doc.project;
    if (start >= 0)
        p.leftLocatorTick = start;
    if (end >= 0)
        p.rightLocatorTick = end;
    validate(p, library);
    p.recalculateTimeFields();
    int count = (int)p.tracks.size();
    require(only < count, "No such track");
    require((p.rightLocatorSec - p.leftLocatorSec) * rate <= 96000000 && p.rightLocatorSec <= 7200,
            "Range too long. Use --start/--end (max 96M output frames, 2 hours with pre-roll).");
    Destination dest(out, stems ? "" : ".wav");
    if (stems)
        check(dest.stage.createDirectory(), 3);
    Array<var> files;
    for (int i = 0; i < (stems ? count : 1); ++i)
    {
        int index = stems ? i : only;
        if (index >= 0)
            for (auto& folder : p.trackFolders) folder.mute = folder.solo = false;
        if (index >= 0)
            for (int k = 0; k < count; ++k)
            {
                auto& t = p.tracks[(size_t)k];
                t.mute = k != index;
                t.solo = false;
            }
        auto name = String(index).paddedLeft('0', 3) + ".wav";
        File wav = stems ? dest.stage.getChildFile(name) : dest.stage;
        AudioExportSummary stats;
        NativeVstHostSession host(true);
        check(exportProjectRangeToAudioFile(wav, p, host, stats, rate, true), 6);
        WavAudioFormat format;
        std::unique_ptr<AudioFormatReader> reader(format.createReaderFor(wav.createInputStream().release(), true));
        require(reader && reader->lengthInSamples == stats.frameCount && reader->numChannels == 2 &&
                    reader->sampleRate == rate && reader->bitsPerSample == 24,
                "Incomplete WAV output", 3);
        reader.reset();
        if (stats.peak < 1.e-6f)
            stats.warnings.add("Silent range. Check notes, locators, mute, routing and levels.");
        if (stats.overFullScale)
            stats.warnings.add("PCM overload. Lower master volume or set ceiling_db to -1.");
        if (strict && !stats.warnings.isEmpty())
            throw Failure{6, (index < 0 ? String("Mix") : "Track " + String(index)) + ": " +
                                 stats.warnings.joinIntoString(" ")};
        auto db = [](double v) { return v > 0 ? var(20. * std::log10(v)) : var(); };
        files.add(obj({{"track", index >= 0 ? var(index) : var()},
                       {"name", index >= 0 ? p.tracks[(size_t)index].name : "Mix"},
                       {"path", (stems ? dest.finalFile.getChildFile(name) : dest.finalFile).getFullPathName()},
                       {"frames", stats.frameCount},
                       {"peak", stats.peak},
                       {"peak_dbfs", db(stats.peak)},
                       {"rms_dbfs", db(stats.rms)},
                       {"over_samples", (juce::int64)stats.overFullScale},
                       {"warnings", stats.warnings}}));
    }
    dest.commit();
    return obj({{"rate", rate},
                {"start", p.leftLocatorTick},
                {"end", p.rightLocatorTick},
                {"files", files},
                {"warnings", library.warnings}});
}
} // namespace cli
