#include "../AudioRebuild.h"
#include "../CprFileIO.h"
#include "../CprPresetCapture.h"
#include "Output.h"
namespace cli
{
constexpr auto helpText = R"(mutagen-cli [--json] COMMAND    Offline Mutagen studio. Zero-based tracks and presets.
  doctor | --version             Check offline setup or report version
  plugins                        List exact bundled IDs and kinds
  presets ID | params ID         Show program indexes or parameter names (0..100)
  fingerprints [--source ID]     Browse tone fingerprints and measured factory responses
  fingerprint-pads               Measure one-shots in the private pad library
  learn-tone AUDIO_FILE --source ID --name NAME --out NEW.json
    Save a reusable tone from a solo recording. No audio or note sequence is retained.
    Lists accept --search TEXT --offset N --limit N (default 100)
  inspect FILE.aims [--track N | --pattern ID | --raw]
  validate FILE.aims             Check structure, references, snapshots and plugins
  import-cpr FILE.cpr --out NEW.aims [--dry-run]
    Import Cubase tracks, MIDI and linked audio; match legacy instruments to bundled VST3s.
  rebuild AUDIO_FILE --out NEW.aims [--bpm N] [--no-drums] [--no-harmony]
    Audio To VST/Midi estimates MIDI parts and VST instruments from a recording.
    [--source auto|solo|drums|"AI Piano"]  Auto separates parts. Any bundled instrument name locks the source.
    [--fingerprint NAME|FILE.json] Choose a solo voicing or drum kit.
    [--tone-library DIR] Include additional tone JSON files in automatic matching.
    [--separation auto|off|native|demucs-4|demucs-6]  Separate a mix before analysing each part.
    [--skip-vocals]  Omit the isolated vocals stem when available.
    [--stem-folder DIR] Use existing aligned drums/bass/vocals/other/guitar/piano WAV or FLAC files.
    [--quick]  Skip automatic separation, extra preset auditions and spectral mix fit.
    [--progress]  Write stages and elapsed time to stderr during analysis.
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
    if(cmd=="fingerprint-pads")
    {
        args.finish();
        const auto summary=aims::rebuild::personal::index();
        return obj({{"sounds",summary.sounds},{"slots",summary.slots},{"skipped",summary.skipped}});
    }
    if(cmd=="fingerprints")
    {
        using namespace aims::rebuild;
        using namespace aims::rebuild::performance;
        const auto source=args.option("--source");
        const auto search=args.option("--search");
        const auto offset=args.index("--offset",0),limitRows=args.index("--limit",100);
        args.finish();
        Array<var> items;
        bool known=source.isEmpty();
        for(const auto& f:palette())
        {
            const auto family=programFamily(f.program);
            const String id=instrumentName(family);
            if(source.isNotEmpty()&&!id.equalsIgnoreCase(source))continue;
            known=true;
            auto label=id+" / "+String(f.name);
            if(!label.containsIgnoreCase(search))continue;
            auto item=obj({{"name",String(f.name)},{"instrument",id},{"preset",programName(f.program)},
                           {"selector",label},{"origin",f.recordings?"recorded":f.examples?"measured":"modelled"},
                           {"notes",f.examples}});
            if(family<machine)
            {
                if(f.examples && !f.recordings)
                {
                    Array<var> registers;
                    for(const int key:{36,60,84})
                    {
                        auto response=describeTone(measured(f.program,key));
                        put(response,"requested_key",key);
                        registers.add(response);
                    }
                    put(item,"registers",var(registers));
                }
                else put(item,"tone",describeTone(f));
            }
            items.add(item);
        }
        require(known,"Choose a bundled instrument ID for --source.",2);
        return page(offset,limitRows,items);
    }
    Library library;
    if (cmd == "import-cpr")
    {
        const bool dry = args.take("--dry-run");
        const auto out = args.option("--out");
        require(dry == out.isEmpty(), "Specify --dry-run or --out NEW.aims", 2);
        const auto source = path(args.finish(true));
        require(source.existsAsFile() && source.hasFileExtension(".cpr"),
                "Choose a readable .cpr project", 3);

        auto doc = makeDefaultProjectFile();
        auto& project = doc.project;
        project.tracks.clear();
        StringArray warnings;
        check(importCprFileToProject(source, project, warnings), 4);
        for (const auto& track : project.tracks)
        {
            if (track.trackType.equalsIgnoreCase("instrument") && track.rackVst.isNotEmpty())
                addRack(project, library, track.rackVst, true);
        }
        check(applyImportedCubasePresets(project, warnings), 5);
        project.recalculateTimeFields();
        validate(project, library);
        auto result = summary(project, warnings);
        put(result, "source", source.getFullPathName());
        put(result, "dry_run", dry);
        if (!dry)
        {
            Destination dest(out, ".aims");
            for (auto& entry : project.vstRack)
                entry.path = "@bundled/" + File(entry.path).getFileName();
            check(saveProjectFile(dest.stage, doc), 3);
            auto saved = load(dest.stage);
            validate(saved.project, library);
            require(project.getTotalNoteCount() == saved.project.getTotalNoteCount(),
                    "Note count changed on reload", 3);
            dest.commit();
            put(result, "out", dest.finalFile.getFullPathName());
        }
        return result;
    }
    if (cmd == "rebuild" || cmd=="learn-tone")
    {
        aims::rebuild::Settings options;
        const bool capture=cmd=="learn-tone";
        const auto name=capture?args.option("--name").trim():String();
        options.drums = !args.take("--no-drums");
        options.harmony = !args.take("--no-harmony");
        options.audition = !args.take("--quick");
        const bool showProgress=args.take("--progress");
        try
        {
            using aims::rebuild::fingerprint::parse;
            options.source = aims::rebuild::sourceIndex(args.option("--source"));
            if(capture)
            {
                require(options.source>=3 && options.source<3+aims::rebuild::performance::machine,
                        "Choose a pitched instrument with --source for this solo recording.",2);
                require(name.isNotEmpty() && name.length()<=80 && !name.containsAnyOf("\r\n\t"),
                        "Provide a one-line --name up to 80 characters.",2);
            }
            else
            {
                using namespace aims::rebuild;
                options.separation=stems::parse(args.option("--separation"));
                options.skipVocals=args.take("--skip-vocals");
                auto stemsDir=args.option("--stem-folder");
                if(stemsDir.isNotEmpty())options.stemFolder=path(stemsDir);
                auto selector=args.option("--fingerprint");
                if(selector.isNotEmpty())
                    selectTone(options,selector.endsWithIgnoreCase(".json") ? readTone(path(selector)) :
                               findTone(selector,options.source-3));
                auto folder=args.option("--tone-library");
                if(folder.isNotEmpty())
                {
                    auto location=path(folder);
                    require(location.isDirectory(),"Choose a tone library folder.",3);
                    auto files=location.findChildFiles(File::findFiles,false,"*.json");
                    require(!files.isEmpty() && files.size()<=256,"Choose a folder of 1 to 256 tone JSON files.",3);
                    files.sort();
                    for(auto& file:files)options.library.push_back(readTone(file));
                }
            }
            require(options.stemFolder==File() || options.separation==aims::rebuild::stems::Mode::automatic,
                    "Use either --stem-folder or a separation mode.",2);
            require(!options.source || (options.stemFolder==File() &&
                        (options.separation==aims::rebuild::stems::Mode::automatic ||
                         options.separation==aims::rebuild::stems::Mode::direct)),
                    "Separate a full arrangement with --source auto. A single source uses direct analysis.",2);
            require(options.drums || (options.source != 2 && options.source < 3 + aims::rebuild::performance::machine),
                    "A drums-only source cannot be combined with --no-drums.", 2);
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
        require(dry == out.isEmpty(),capture?"Specify --dry-run or --out NEW.json":"Specify --dry-run or --out NEW.aims",2);
        auto input = path(args.finish(true));
        aims::rebuild::Estimate analysis;
        try
        {
            aims::rebuild::Progress report;
            const auto started=Time::getMillisecondCounterHiRes();
            String previous;
            double last=-1;
            if(showProgress)
                report=[&](double portion,const String& stage){
                    const auto at=(Time::getMillisecondCounterHiRes()-started)*.001;
                    if(previous!=stage || at>=last+.8)
                    {
                        std::cerr<<String(at,2)<<"s "<<String(100.*portion,1)<<"% "
                                 <<stage.toRawUTF8()<<std::endl;
                        previous=stage;
                        last=at;
                    }
                    return true;
                };
            analysis = aims::rebuild::analyse(input, options, report);
        }
        catch (const std::runtime_error& e)
        {
            throw Failure{3, String::fromUTF8(e.what())};
        }
        if(capture)
        {
            require(analysis.instruments.size()==1 && analysis.instruments[0]["fingerprint"].isObject(),
                    "Choose a recording of one pitched instrument.",3);
            auto tone=analysis.instruments[0]["fingerprint"];
            put(tone,"name",name);
            if(!dry)
            {
                Destination dest(out,".json");
                require(dest.stage.replaceWithText(JSON::toString(tone,false,8)),
                        "Cannot write the tone file.",3);
                try { (void)aims::rebuild::readTone(dest.stage); }
                catch(const std::exception& e) { throw Failure{3,String::fromUTF8(e.what())}; }
                dest.commit();
            }
            return obj({{"tone",tone},{"out",out},{"dry_run",dry}});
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
        put(result, "time_signature", String(analysis.beatsPerBar) + "/4");
        put(result, "fx_fingerprints", var(analysis.matches));
        put(result, "dynamics_fingerprints", var(analysis.dynamics));
        put(result, "arrangement_style", analysis.style);
        put(result, "genre_hint", analysis.genre);
        put(result, "genre_support", analysis.genreSupport);
        put(result, "separation", analysis.separation);
        put(result, "separation_detail", analysis.separationNote);
        put(result, "source_parts", var(analysis.stemInfo));
        put(result, "instrument_matches", var(analysis.instruments));
        put(result, "audition_fit", analysis.similarity);
        if(!analysis.feedback.isVoid())put(result, "render_feedback", analysis.feedback);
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
