#include "../AudioRebuild.h"
#include "Output.h"
namespace cli
{
constexpr auto helpText = R"(mutagen-cli [--json] COMMAND    Offline Mutagen studio. Zero-based tracks and presets.
  doctor | --version             Check offline setup or report version
  plugins                        List exact bundled IDs and kinds
  presets ID | params ID         Show program indexes or parameter names (0..100)
    Lists accept --search TEXT --offset N --limit N (default 100)
  inspect FILE.aims [--track N | --pattern ID | --raw]
  validate FILE.aims             Check structure, references, snapshots and plugins
  rebuild AUDIO_FILE --out NEW.aims [--bpm N] [--no-drums] [--no-harmony]
    Audio To VST/Midi estimates MIDI parts and VST instruments from a recording.
    [--delay KEY] [--chorus KEY] [--reverb KEY]  auto, off, astral, galaxy, thriller, firestarter
    [--flanger KEY] [--phaser KEY] [--dynamics KEY]  See CLI.md for hardware profiles. Quoted menu names also work.
    Delay also accepts roland and korg. See fx_fingerprints in the JSON result.
    Reads MP3, WAV, FLAC and AIFF. Estimates editable tracks and FX offline. Use --dry-run instead of --out for analysis.
  create [--bpm N] [--ops FILE|-] --out NEW.aims
  edit FILE.aims --ops FILE|- --out NEW.aims
    Use --dry-run instead of --out to preview. See 'operations' for batch syntax.
  render FILE.aims --out NEW.wav [--track N]
  stems FILE.aims --out NEW_FOLDER
    Audio accepts --start TICK --end TICK --rate 44100|48000|96000 (default locators, 48000).
    --check-signal rejects silent or overloaded output.
    Stems isolate each track including FX and master. 480 ticks per quarter note.
  operations                     Batch examples and fields
  --help                         Show this reference
All outputs must be new. JSON schema 1. Exit 0 success, 2 usage, 3 I/O,
4 invalid project or operation, 5 plugin, 6 engine or signal, 1 internal.)";

var execute(Args& args)
{
    auto cmd = args.command;
    if (args.help && (cmd == "edit" || cmd == "create" || cmd == "operations"))
        return obj({{"help", String(helpText) + "\n\n" + operations}});
    if (args.help || cmd == "help")
        return obj({{"help", helpText}});
    if (cmd == "--version" || cmd == "version")
    {
        args.finish();
        return obj({{"version", MUTAGEN_APP_VERSION}, {"project_version", kProjectFileVersion}});
    }
    if (cmd == "operations")
    {
        args.finish();
        auto example =
            String(operations).fromFirstOccurrenceOf("\n[", true, false).upToFirstOccurrenceOf("\n]", true, false);
        return obj({{"help", operations}, {"example", parse(example)}});
    }
    Library library;
    if (cmd == "rebuild")
    {
        aims::rebuild::Settings options;
        options.drums = !args.take("--no-drums");
        options.harmony = !args.take("--no-harmony");
        try
        {
            using aims::rebuild::fingerprint::parse;
            options.delay = parse(mutagenFX::delays, args.option("--delay"));
            options.chorus = parse(mutagenFX::choruses, args.option("--chorus"));
            options.flanger = parse(mutagenFX::flangers, args.option("--flanger"));
            options.phaser = parse(mutagenFX::phasers, args.option("--phaser"));
            options.dynamics = parse(mutagenFX::dynamics, args.option("--dynamics"));
            options.space = parse(mutagenFX::spaces, args.option("--reverb"));
        }
        catch (const std::runtime_error& e)
        {
            throw Failure{2, String::fromUTF8(e.what())};
        }
        auto bpm = args.option("--bpm");
        if (bpm.isNotEmpty())
        {
            require(bpm.containsOnly("0123456789.") && bpm.indexOf(".") == bpm.lastIndexOf(".")
                    && bpm.getDoubleValue() >= 40 && bpm.getDoubleValue() <= 240, "Use 40 to 240 BPM", 2);
            options.bpm = bpm.getDoubleValue();
        }
        auto out = args.option("--out");
        bool dry = args.take("--dry-run");
        require(dry == out.isEmpty(), "Specify --dry-run or --out NEW.aims", 2);
        auto input = path(args.finish(true));
        aims::rebuild::Estimate analysis;
        try
        {
            analysis = aims::rebuild::analyse(input, options);
        }
        catch (const std::runtime_error& e)
        {
            throw Failure{3, String::fromUTF8(e.what())};
        }
        StringArray writerArgs{"create"};
        if (dry)
            writerArgs.add("--dry-run");
        else
            writerArgs.addArray(StringArray{"--out", out});
        Args writer(writerArgs);
        auto result = writeProject(writer, library, &analysis.operations);
        put(result, "estimated_bpm", analysis.bpm);
        put(result, "beat_confidence", analysis.confidence);
        put(result, "fx_fingerprints", var(analysis.matches));
        put(result, "dynamics_fingerprints", var(analysis.dynamics));
        put(result, "arrangement_style", analysis.style);
        put(result, "kit_fallbacks", analysis.kitFallbacks);
        put(result, "motion_match", analysis.sweepMatch);
        put(result, "room_match", analysis.tailMatch);
        return result;
    }
    if (cmd == "create" || cmd == "edit")
        return writeProject(args, library);
    if (cmd == "render" || cmd == "stems")
        return render(args, library);
    if (cmd == "doctor")
    {
        args.finish();
        require(library.missing.isEmpty(),
                "Missing bundles in " + bundledInstrumentsDirectory().getFullPathName() + ": "
                    + library.missing.joinIntoString(", "), 5);
        auto probe = library.names.contains("AI Piano") ? String("AI Piano") : library.names[0];
        library.open(probe)->releaseResources();
        return obj({{"offline", true},
                    {"auth_required", false},
                    {"audio_device", false},
                    {"plugins", library.names.size()},
                    {"probe", probe},
                    {"version", MUTAGEN_APP_VERSION}});
    }
    if (cmd == "plugins" || cmd == "params" || cmd == "presets")
        return library.discover(args);
    if (cmd == "inspect")
        return inspect(args);
    if (cmd == "validate")
    {
        auto doc = load(path(args.finish(true)));
        validate(doc.project, library);
        return summary(doc.project, library.warnings);
    }
    throw Failure{2, "Unknown command '" + cmd + "'. Run mutagen-cli --help."};
}

int run(StringArray argv)
{
    Args args(argv);
    int code = 0;
    var result;
    try
    {
        ScopedJuceInitialiser_GUI juce;
        result = execute(args);
    }
    catch (const Failure& error)
    {
        code = error.code;
        result = obj({{"code", code}, {"message", error.message}});
    }
    catch (const std::exception& error)
    {
        code = 1;
        result = obj({{"code", code}, {"message", String::fromUTF8(error.what())}});
    }
    if (args.json)
        std::cout << JSON::toString(obj({{"schema", 1}, {"ok", code == 0}, {code ? "error" : "data", result}}), true)
                         .toRawUTF8()
                  << std::endl;
    else if (code)
        std::cerr << result["message"].toString().toRawUTF8() << std::endl;
    else
        std::cout << (result.hasProperty("help") ? result["help"].toString() : JSON::toString(result)).toRawUTF8()
                  << std::endl;
    return code;
}
} // namespace cli
#if JUCE_WINDOWS
int wmain(int argc, wchar_t** argv)
#else
int main(int argc, char** argv)
#endif
{
    juce::StringArray args;
    for (int i = 1; i < argc; ++i)
    {
#if JUCE_WINDOWS
        args.add(juce::String(argv[i]));
#else
        // Narrow argv carries UTF-8 paths. JUCE's plain char* constructor assumes ASCII.
        args.add(juce::String::fromUTF8(argv[i]));
#endif
    }
    return cli::run(args);
}
