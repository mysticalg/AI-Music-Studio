#pragma once

#include "PerformanceAnalysis.h"
#include "../../../plugins/AdvancedVSTi/Source/ToneProfiles.h"
#include <string>
#include <map>

namespace aims::rebuild::performance
{
namespace presets {struct Survey;}
enum Family
{
    piano, organ, guitar, flute, bassGuitar, violin, saxophone, strings,
    bassSynth, lead, pad, pluck, acid, sampler, stringSynth, virus,
    brass, mallets, choir, reeds, harp, electricPiano, uprightBass,
    machine, eightOhEight, pads
};
static_assert(machine == pitchedFamilies);
inline bool isBass(int family)
{
    return family==bassGuitar || family==bassSynth || family==acid || family==uprightBass;
}
inline bool isWind(int family)
{
    return family==flute || family==saxophone || family==reeds || family==brass;
}
inline bool isKeyboard(int family)
{
    return family==piano || family==organ || family==electricPiano;
}
inline bool isStruck(int family)
{
    return family==piano || family==electricPiano || family==mallets || family==harp || family==pluck;
}
// Families sharing the same acoustic role are disambiguated by the more
// detailed per-note and preset classifiers after spectral separation.
inline int sourceGroup(int family)
{
    switch(family)
    {
        case acid:return bassSynth;
        case sampler:case virus:return lead;
        case stringSynth:return pad;
        case brass:case mallets:case choir:return family-4;
        case reeds:return saxophone;
        case harp:return pluck;
        case electricPiano:return piano;
        case uprightBass:return bassGuitar;
        case machine:case eightOhEight:case pads:return 15;
        default:return family;
    }
}

// A sound description can be saved and reused on a new performance.
// Magnitudes correspond to 1/2, 1 ... 12, 16, 20 times the fundamental.
struct Fingerprint : mutagen::tone::Profile
{
    int program = -1, examples = 0;
    bool custom = false;
};

struct Played
{
    struct SourceTouch
    {
        std::array<float,pitchedFamilies> identity{};
        float velocity=0,pan=0,weight=0;
    } touch;
    int key = 0, start = 0, end = 0; // MIDI key and milliseconds from decoded frame zero
    float strength = 0, level = 0, velocity = 0, confidence = 0;
    float pan = 0, width = 0, tuning = 0, attack = 0, sustain = 0;
    float onset = 0, clarity = 0;
    bool proposal = false;
    bool slide = false;
    struct Crossing {int key,start,end;float onset,confidence,clarity;};
    std::vector<Crossing> crossings;
    std::array<float, detectedFamilies+1> timbre{};
    ColourEvidence colours{};
    PlayerScores player{};
    FactoryEvidence factory;
    EnsembleEvidence ensemble;
    std::array<float, 10> partials{};
    std::array<float, 5> additional{};
    float decay = 0, damping = 0, strike = 0, air = 0, stretch = 0, beating = 0;
    std::array<float, pitchedFamilies> family{};
    std::array<float, pitchedPrograms> votes{};
    // Optional exact pad for an articulation within a drum family.
    int padKey = -1;
    int padProgram = -1;
};

struct Choice
{
    int program = 0;
    float score = 0;
    // Level-independent matching of this preset with the whole assigned
    // stem before EQ or further edits. Negative until actually rendered.
    float audition = -1;
};
struct ProfileTrial
{
    std::string name;
    int program=-1;
    float distance=0,similarity=0;
};
struct Insert
{
    std::string id;
    std::map<std::string,float> controls;
};
struct Line
{
    std::vector<Played> notes;
    std::vector<Choice> choices;
    std::vector<ProfileTrial> profiles;
    PlayerScores character{};
    float characterTrust=0;
    int family = 0, program = 0;
    float pan = 0, width = 0, trim = 0, confidence = 0;
    float gain = .6f, dynamics = 0, similarity = 0;
    std::map<std::string, float> parameters;
    std::map<std::string, float> voicing;
    std::array<float, 7> eqDb{};
    std::vector<std::pair<int, float>> contour;
    std::vector<float> referencePower;
    // Transient measurements for matching a monophonic bowed voice.
    struct BowFrame
    {
        std::array<float,6> power{};
        int key=0;
        float pitch=0,trust=0;
    };
    std::vector<BowFrame> bowTarget;
    using Curve = std::vector<std::pair<int, float>>;
    Curve bends;
    // Instrument controls use host units (0..100), keyed by parameter
    // name. Times are absolute milliseconds, including rests.
    std::map<std::string,Curve> motion;
    std::vector<Insert> inserts;
    std::vector<Insert> presetInserts;
    float responseSupport = 0;
    int responseVotes = 0;
    int recovered=0, aligned=0, excluded=0;
    float waveformFit = 0; // energy explained by verified personal samples
    bool isolatedContour = false; // simultaneous partials identify the same source through a level dip
    bool backbeatLayer = false; // spare snare pad recovered from measured attacks
    bool resonantFills = false; // multiple independently repeating tom pitches
    // Marginal reduction of the full comparison error when this part
    // is enabled, after balancing the other parts without it.
    float contribution = -1.f;
    Fingerprint fingerprint;
    std::string variant;
    std::string stem;
    int previews = 0;
    int spectralTrials = 0;
    float spectralBefore = 0, spectralAfter = 0;
    bool drums = false;
    // A source-specific guide must be corroborated on the isolated audio.
    bool traced = false;
    bool chords = false;
    bool steadyPulse = false;
    bool resonantPhrase = false; // Velocity and filter envelope were fitted together.
};
struct Arrangement
{
    std::vector<Line> lines;
    std::string style, genre;
    float genreSupport = 0;
    double tempo = 0, beatSupport = 0;
    int beatsPerBar = 4;
    bool pureTone = false;
    bool layered = false;
    bool individual = false;
    bool adagio = false;
    // Fraction of acoustic energy inside the bowed section's range.
    std::vector<float> bowedFraction;
    float width = 1, master = 1, similarity = 0;
};
struct Selection
{
    const SpatialParts* field=nullptr;
    size_t position=0;
    bool wideSource=false;
    const SourceMap* sources=nullptr;
    const Signal* original=nullptr;
    const presets::Survey* survey=nullptr;
    std::vector<Line> (*localRacks)()=nullptr;
    bool compareRacks=true;
    bool autoInserts=true;
    // Confidence in a dance pulse heard on all of the separated drums.
    float dance=0;
    bool drums = true;
    bool harmony = true;
    bool solo = false;
    bool separateBass = false;
    bool guided = false;
    bool drumsOnly = false;
    bool audition = true;
    int instrument = -1;
    Fingerprint requested;
    std::vector<Fingerprint> library;
    double bpm = 120;
    double beatSupport = 0;
    bool tempoLocked = false;
    std::string stem;
};
SourceBalance attribution(const Played&,const SourceMap&);

const char* instrumentName(int family);
int programCount();
using PadSpectrum = std::array<std::array<float,bands>,5>;
PadSpectrum padSpectrum(int program,int midiKey);
Fingerprint measured(int program, int key);
const std::vector<Fingerprint>& palette();
float distance(const Fingerprint&, const Fingerprint&);
std::map<std::string,float> programControls(int program);
std::map<std::string,float> voiceParameters(const Fingerprint&, float percent);
const char* programName(int program);
int programIndex(int program);
int programFamily(int program);
int drumKey(int program, int kind);
inline int triggerKey(const Played& note,int program,bool drums)
{
    if(!drums)return note.key;
    if(note.padKey>=36 && note.padKey<=58 && programFamily(program)==pads &&
       (note.padProgram<0 || program==note.padProgram))return note.padKey;
    return drumKey(program,note.key);
}
int velocityFor(const Played&, int program, double trim = 1.);
Arrangement match(const Signal&, const Analysis&, const Selection& options);
void describeArrangement(Arrangement&, double tempo);
void removeDrumBleed(Line&,const Analysis&);
void checkLoopTempo(Arrangement&, const Selection&, double seconds, bool sustainedAtEnd);
void checkIndividual(const Signal&,const Analysis&,const Selection&,Arrangement&,const Report&);
float dancePulse(const Arrangement&,double tempo);
void selectVoice(Line&, int family,const Selection&);
int relatedVoice(const std::vector<Played>&,int family);
void auditionChoices(Line&, const Selection&, size_t limit);
bool traceParts(Arrangement&,const SourceMap&,const Selection&);
// Lifetime of the offline plugin catalogue and factory state snapshots.
// A desktop import and a CLI import never borrow a live track's processor.
class AuditionSession
{
public:
    AuditionSession();
    ~AuditionSession();
    AuditionSession(const AuditionSession&)=delete;
    AuditionSession& operator=(const AuditionSession&)=delete;
};
void refine(const Signal&, const Analysis&, const Selection&, Arrangement&, const Report&,
            const Arrangement* passages=nullptr);
float phraseFit(const Analysis&,const Line&,const std::vector<Insert>&);
bool matchChoir(const Signal&,const Analysis&,const Selection&,Arrangement&,const Report&);
bool matchEnsemble(const Signal&,const Analysis&,const Selection&,const Arrangement&,Arrangement&,const Report&);
bool matchCymbals(const Signal&,const Signal&,const Analysis&,const Selection&,Arrangement&,const Report&);
bool matchKeyboard(const Signal&,const Analysis&,const Selection&,Arrangement&,const Report&);
bool matchTexture(const Signal&,const Selection&,Arrangement&,const Report&);
bool matchSustains(const Signal&,const Analysis&,const Selection&,Arrangement&,const Report&);
namespace adagio { bool arrange(const Signal&,const Selection&,Arrangement&,const Report&); }
void master(const Analysis&, Arrangement&, const Report&);
void refineAmbience(const Signal&,const Analysis&,const Selection&,Arrangement&,bool room,bool chorus,const Report&);
void recheck(const Analysis&,const Selection&,Arrangement&,const Report&,const Arrangement* phrases=nullptr,bool direct=false);
} // namespace aims::rebuild::performance
