#pragma once

#include <array>
#include <cstdint>
#include <functional>
#include <vector>

// Acoustics only. This module never opens a plug-in or touches a project,
// and is safe to use on the desktop import worker as well as in the CLI.
namespace aims::rebuild::performance
{
constexpr int rate = 16000;
constexpr int hop = 320;
constexpr int firstKey = 21;
constexpr int keys = 88;
// The factory detector retains its trained output dimensions. Additional
// acoustic instruments use their own classifier and measured response bank.
constexpr int detectedFamilies = 16;
constexpr int pitchedFamilies = detectedFamilies + 7;
constexpr int acousticClasses = 18;
using ColourEvidence = std::array<float, acousticClasses>;
constexpr int pitchedPrograms = 171;
constexpr int kitPrograms = 17;
constexpr int drumVoices = 12;
constexpr int bands = 16;
constexpr int mixBands = bands + 2;

struct Signal
{
    Signal(double seconds, double sourceRate, bool stereo, bool detail=false);
    void append(const float* left, const float* right, int first, int count);
    std::vector<float> mid, side;
    // Mid, side, two high-frequency bands and the fraction of stereo
    // power arriving in the first 10 ms of each analysis frame.
    std::vector<std::array<float,5>> fullBand;
    // Original-rate power measurements every 2 ms for short metal
    // attacks. A 20 ms frame can put the whole hit in a single bin.
    struct Top {float level=0,brightness=0,position=0;};
    std::vector<Top> treble;
    struct PeakLevel { float hz=0,level=0; };
    using Highlights=std::array<PeakLevel,12>;
    std::vector<Highlights> upper;
    double sourceRate;
private:
    int radius;
    std::vector<float> phases;
};

struct Vote
{
    int program = 0;
    float weight = 0;
};
struct FactoryEvidence
{
    // The final class is a sound outside the measured factory bank.
    std::array<float,pitchedFamilies+1> family{};
    std::array<Vote,5> candidates{};
};
struct EnsembleEvidence : FactoryEvidence
{
    // Processed responses have their own namespace. They must never
    // index the dry VSTi program table.
    std::array<Vote,5> variations{}; // Zero-based rack slots, independent of factory program count.
    float pan = 0;
};
struct Observation
{
    int frame = 0;
    float activity = 0, onset = 0, release = 0, strength = 0;
    float pan = 0, width = 0, tuning = 0;
    std::array<float, 10> partials{};
    std::array<float, detectedFamilies> family{};
    std::array<Vote, 5> programs{};
    std::array<float, 5> additional{};
    float transient = 0, high = 0, noise = 0;
};
struct Percussion
{
    std::array<float, drumVoices> hit{};
    std::array<float, kitPrograms> kit{};
    std::array<float, 3> machine{};
};
constexpr int kitPieces=17;
constexpr int rhythmKits=17;
struct StrikeFrame
{
    struct Hit
    {
        std::uint8_t likelihood=0,velocity=0;
        std::int8_t timing=0,pan=0,pitch=0;
    };
    std::array<Hit,kitPieces> hits{};
    std::array<std::uint8_t,23> pads{};
    std::array<std::uint8_t,rhythmKits> programs{};
};
struct Response
{
    std::array<float, mixBands> energy{};
    std::array<float, 96> pitches{};
    float rms = 0, side = 0, firstHalf = .5f;
};
// Magnitudes at a shared bin centre preserve the relative phase between
// channels. Compand to one byte per measurement after frame calibration.
struct ImageFrame
{
    struct Partial
    {
        std::uint8_t longLevel=0,shortLevel=0;
        std::int8_t pan=0;
        std::uint8_t width=0;
    };
    std::array<Partial,108> partials{};
    float longPeak=0,shortPeak=0;
};
// Relative energy through a 96 ms window. The floor and slope of each
// overtone carry information which the semitone lattice alone loses.
struct ColourFrame
{
    std::array<std::uint8_t,224> levels{};
    float peak=0;
};
enum class Player
{
    piano, tines, organ, nylon, steel, electric, finger, picked, upright,
    flute, clarinet, oboe, bassoon, sax, accordion, trumpet, trombone, horn, tuba,
    violin, viola, cello, arco, section, pizzicato, voice, marimba, vibes,
    bells, xylophone, harp, synthBass, lead, pad, pluck, synth, count
};
using PlayerScores=std::array<float,size_t(Player::count)>;
struct Analysis
{
    using Spectrum = std::array<std::array<float, 2>,108>;
    std::vector<Spectrum> timbre;
    std::array<std::vector<Observation>, keys> series;
    std::vector<Percussion> drums;
    std::vector<StrikeFrame> strikes;
    std::vector<Response> spectrum;
    int availableBands = bands;
    std::vector<float> positions;
    bool stereoAccompaniment=false;
    std::array<float,pitchedFamilies> individual{};
    std::vector<ImageFrame> image;
    std::vector<ColourFrame> colour;
};
PlayerScores hearPlayer(const Analysis&,int key,int startMs,int endMs);

// Normalised keyboard spectra. Multiple velocity and articulation phases
// share a key. No waveform is carried in the comparison dictionary.
struct Probe
{
    int key = 0;
    std::array<float,108> response{};
};
using ProbeBook=std::vector<std::vector<Probe>>;
const ProbeBook& keyboard();
std::vector<float> comparePrograms(const Analysis&);
constexpr int responseSteps=14;
struct KeyResponse
{
    int key=0,velocity=0;
    std::array<std::array<std::uint8_t,108>,responseSteps> magnitudes{};
};
struct Articulation
{
    std::array<int,responseSteps> offsets{};
    std::vector<KeyResponse> keys;
};
Articulation articulation(int program);

using Report = std::function<void(double)>;
// Performed pitches at one stable stereo position as heard in the
// original mix. Kept only during the corresponding set of stem imports.
struct SpatialEvidence
{
    struct Pitch
    {
        std::uint8_t held=0,attack=0,release=0,touch=0;
    };
    float pan=0;
    std::vector<std::array<Pitch,108>> frames;
};
using SpatialParts=std::vector<SpatialEvidence>;
SpatialParts hearPositions(const Signal&,const std::vector<float>& positions,const Report&);
Analysis detect(const Signal&, const Report&);
Analysis detectIndividual(const Signal&,const Report&);
std::vector<StrikeFrame> detectStrikes(const Signal&,const Report&);
// Per-semitone soft ownership for separating overlapping voices. Store at
// most two independently activated sources at a pitch. Keeping the masks
// in bytes bounds the memory cost on long songs.
constexpr int maskGroups=16;
using SourceBalance=std::array<float,maskGroups>;
struct SourceNote
{
    std::uint8_t group=0, activity=0, onset=0;
};
struct SourceFrame
{
    std::array<std::array<std::uint8_t,maskGroups>,108> shares{};
    std::array<std::array<SourceNote,2>,108> notes{};
    // Stereo context disambiguates instruments in a common pitch range.
    // Keep the three likeliest voices for active pitches and one local
    // presence estimate per instrument over the surrounding second.
    struct Identity
    {
        std::array<std::uint8_t,3> family{},probability{};
        std::int8_t pan=0;
        std::uint8_t velocity=0;
    };
    std::array<Identity,108> voices{};
    std::array<std::uint8_t,pitchedFamilies+1> context{};
};
struct FocusFrame
{
    struct Key
    {
        std::uint8_t share=0,held=0,onset=0,release=0,velocity=0;
    };
    std::array<Key,keys> pitches{};
    std::array<std::uint8_t,maskGroups+pitchedFamilies+1> identity{};
};
// Each secondary reading is conditioned on one independently detected
// direction or instrumental role. Keep it local to the analysed passage.
struct Reading
{
    int first=0,role=-1;
    float pan=0,mass=0;
    std::vector<FocusFrame> frames;
};
struct SourceMap
{
    std::vector<SourceFrame> frames;
    std::vector<Reading> readings;
    SourceBalance presence{},power{},activity{};
};
SourceMap identifySources(const Signal&,const Report&,bool focus=false);
// High-resolution long-window peaks for stable chords with octave stops.
std::array<float,128> sustainedPeaks(const Signal&, int startMs, int endMs);
struct Peak
{
    float ratio = 0, amplitude = 0;
};
// Resolve pitched energy between the semitone bins. Unlike the ordinary
// harmonic series, a free bar or a bell need not vibrate at integer ratios.
std::vector<Peak> resonances(const Signal&, int key, int startMs, int endMs);
// Family evidence followed by the probability of a spurious pitch.
std::array<float, detectedFamilies+1> classify(const Analysis&, int key, int startMs, int endMs,
                                               ColourEvidence&,FactoryEvidence&);
EnsembleEvidence inContext(const Analysis&, int key, int startMs, int endMs);
// The post-render fit uses the same windows and band edges as the detector.
std::vector<Response> measure(const Signal&);
} // namespace aims::rebuild::performance
