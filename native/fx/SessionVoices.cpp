// Mutagen Studio • clean guitar with optional nylon, steel and bridge recordings.
// A pluck propagates around a dispersive string. Each pickup listens to the
// difference between two points on that string, giving real position nulls.
#include <juce_audio_processors/juce_audio_processors.h>
#include "ConsoleHardware.h"
#include "FrameClock.h"
#include "GuitarPerformance.h"
#include <cmath>
#include <array>

namespace
{
using namespace juce;
using State = AudioProcessorValueTreeState;
namespace gt = mutagen::guitar;

using Rect = Rectangle<int>;
constexpr float tau = MathConstants<float>::twoPi;
enum Control
{
    pickup, position, hardness, palm, wear, ring, releaseTime, fret,
    tone, body, drive, spread, fine, vibrato, vibratoRate, output,
    wahMix, wahPosition, wahQ, wahSweep, numKnobs
};
struct ControlSpec { const char* id; const char* label; const char* info; };
constexpr ControlSpec controls[] = {
    { "PICKUP", "Pickup", "Move the pickup mix from warm neck to bright bridge." },
    { "PICKPOINT", "Pick point", "Move the pick from the bridge towards the middle of the string." },
    { "HARDNESS", "Hardness", "Pick stiffness, from finger attack to rigid plectrum." },
    { "PALM", "Palm mute", "Rest a hand on the strings to shorten and soften each stroke." },
    { "WEAR", "String age", "Control the loss of upper partials on each pass around the string." },
    { "RING", "Sustain", "Lengthen the natural decay while a note is held." },
    { "RELEASE", "Release", "Time to damp the string after lifting a finger." },
    { "FRET", "Fret noise", "Add a little pick scrape and the tick when releasing a note." },
    { "TONE", "Tone", "Adjust treble at the pickup and in the cabinet." },
    { "BODY", "Body", "Blend in the low-mid resonance of the body." },
    { "DRIVE", "Drive", "Softly saturate the preamplifier." },
    { "WIDTH", "Width", "Pan different strings across the stereo image." },
    { "FINE", "Fine tune", "Fine tuning in cents, relative to A = 440 Hz." },
    { "VIBDEPTH", "Vibrato", "Vibrato depth in cents. CC1 adds up to 45 cents." },
    { "VIBRATE", "Rate", "Vibrato speed in Hz. The pitch wheel bends up and down two semitones." },
    { "LEVEL", "Level", "Instrument output level before the mixer inserts." },
    { "WAHMIX", "Wah mix", "Blend the resonant pickup filter with the direct amplifier sound." },
    { "WAHPOS", "Pedal", "Heel to toe. Automate the centre from 350 Hz to 2.8 kHz." },
    { "WAHRES", "Resonance", "Narrow the resonant band around the pedal frequency." },
    { "WAHSWEEP", "Touch", "Open the pedal further on a strong attack, then settle back." }
};
static_assert (std::size(controls) == numKnobs);
constexpr ControlSpec handControls[] {
    {"VARIATION", "Variation", "Vary pick direction, contact point, pitch and finger pressure. Repeats are reproducible."},
    {"LEGATO", "Legato", "Connect close, softer notes with a hammer-on or pull-off. At zero, Auto always picks."},
    {"SLIDETIME", "Slide time", "Time to travel from the previous fret in Slide mode, in milliseconds."},
    {"CABINET", "Cabinet", "Blend the fitted body and speaker resonances into the selected guitar sound."},
    {"STRUM", "Strum", "Milliseconds between adjacent strings in a simultaneous chord. Zero plays the notes together."},
    {"PITCHOFFSET", "Pitch Offset", "Automate bends and slides in semitones. Works alongside fine tuning and the MIDI pitch wheel."}
};
constexpr float handDefaults[]{64.f,62.f,76.f,88.f,5.6f,0.f};
constexpr int handSize=(int)std::size(handControls);
constexpr int pitchControl=5;
static_assert(std::size(handDefaults)==handSize);
using Settings = std::array<float,numKnobs>;
struct Patch { const char* name; Settings p; };
constexpr Patch patches[] {
    { "Midnight sixteenths",  { 63,30,68,43,28,44,14,33,76,35,18,32,0, 2,5.34f, 63, 0,57,46,32 } },
    { "Upstroke",              { 82,17,74,28,17,52,19,48,83,26,21,44,0, 4,5.48f, 63, 0,57,46,32 } },
    { "Velvet neck",          { 14,61,33, 8,37,80,39,13,50,58,17,26,0,10,4.93f, 62, 0,57,46,32 } },
    { "Ghost stroke",         { 77,24,81,95,62,20, 4,78,73,32,19,31,0, 0,5.10f, 70, 0,57,46,32 } },
    { "Glass harmonics",      { 47,46,61, 4,13,93,62,11,85,22, 6,66,0, 9,4.51f, 62, 0,57,46,32 } },
    { "Pocket octave",        { 30,38,48,60,38,55,21,17,61,76,23,23,0, 3,5.65f, 67, 0,57,46,32 } },
    { "Bridge lead",          { 94,27,66, 2,24,84,37,18,65,54,44,10,0,17,5.67f, 62, 0,57,46,32 } },
    { "Damped chords",        { 42,57,52,72,71,46,12,32,47,38,25,59,0, 0,4.85f, 65, 0,57,46,32 } },
    { "Filter answers",       { 81,19,83,23,13,56,13,17,72,24,30,27,0, 2,5.53f, 64,96,76,82,27 } },
    { "Single coil funk",     { 52,38,76,42,29,36,10,29,69,44,29,45,0, 1,5.02f, 65,65,61,59,63 } }
};
static constexpr int patchCount = (int) std::size(patches);
static float decay(float seconds, float sampleRate) noexcept
{
    return std::exp(-6.9077553f / (seconds*sampleRate));
}
static float pickupCut(float hz, float rate) noexcept
{
    return -std::expm1(-tau*jmin(rate*.44f,hz)/rate);
}

// Fixed storage, even for very low notes at 192 kHz. The age bound on reads
// discards the previous pluck without clearing thousands of samples at note-on.
struct StringVoice
{
    static constexpr int size = 8192, mask = size - 1;
    std::array<float,size> memory {};
    int age = 0, key = -1, channel = 0, counter = 0, string = 0;
    bool held = false, pedal = false;
    uint32_t rng = 1;
    float rate = 48000.f, frequency = 440.f, level = 0.f, damp = 1.f, gain = 0.f, rel = 1.f;
    float vibration = 0, period = 0, target = 0, delta = 0;
    float loopState = 0, filterLag = 0, phaseComp = 0, fb = 0, pole = 0;
    float pickCut = 0, pickPos = 0, pickSmooth = 0, scratch = 0, scratchLoss = 0;
    float neck = 0, bridge = 0, left = 0, right = 0, tick = 0, lastNoise = 0;
    float excitePeriod = 1, brightness = 0, initialBend = 0, bendLoss = 0;
    float lastSample = 0, settle = 0, pluckEnergy=0, pluckLoss=0;
    float neckDiff=0,bridgeDiff=0,click=0,grain=0,pickForce=0, pickVelocity=0;
    float touchLoss=0, touchEnvelope=0;
    mutagen::recital::Voice recording;
    mutagen::harmonic::Voice equalizer;

    float noise() noexcept
    {
        rng ^= rng<<13; rng ^= rng>>17; rng ^= rng<<5;
        return (float)(rng>>8) * (1.f/8388608.f) - 1.f;
    }
    void off(float intensity) noexcept
    {
        if (held) tick += .044f*intensity;
        held = pedal = false;
    }
    void pluck(int note, int ch, float velocity, float sr, const Settings& p, float bend, uint32_t ordinal)
    {
        equalizer.start();
        const auto mute = p[palm]*.01f;
        const auto strike = p[hardness]*.01f;
        const auto old = p[wear]*.01f;
        settle = key >= 0 ? lastSample : 0.f;
        rate = sr; key = note; channel = ch; age = counter = 0; held = true; pedal = false;
        rng = 147311u ^ (ordinal*173489u + note*720773u);
        if (!rng) rng = 1;
        string = jlimit(0,5, (note-38)/5);
        const float pan = p[spread]*.00132f * (string - 2.5f);
        left = std::sqrt(1.f-pan); right = std::sqrt(1.f+pan);
        frequency = jlimit(sr/(size-8.f)*1.19f,sr*.185f,440.f*std::exp2((note-69.f)/12.f));
        initialBend = (.0053f+.016f*strike)*velocity*(.79f+.28f*noise());
        bendLoss = std::exp(-1.f/(.018f*sr));
        period = target = jlimit(4.f,size-6.f, sr/frequency * std::exp2(-(p[fine]+bend)/1200.f)*(1.f-initialBend));
        excitePeriod = period;
        pickPos = jlimit(.048f,.48f,.076f+.00372f*p[position]+.027f*noise());
        pickCut = pickupCut((2860.f + 13900.f*strike*strike)*(.47f+.63f*velocity),sr);
        // Decay at the fundamental is independent of note pitch. Loss in the
        // loop's one-pole damper is compensated in gain and phase at that note.
        const auto cycle = tau / period;
        pole = 1.f - pickupCut((18200.f - 14300.f*old)*(.97f-.53f*mute),sr);
        const float phase = std::atan2(pole*std::sin(cycle),1.f-pole*std::cos(cycle));
        phaseComp = phase / cycle;
        const auto t60 = (.096f+(.64f+12.8f*.01f*p[ring])*std::pow(1.f-.967f*mute,2.27f))*(1.f+.062f*noise());
        const auto correction = std::sqrt(1.f+pole*pole-2.f*pole*std::cos(cycle))/(1.f-pole);
        fb = jmin(.99994f, decay(t60,frequency)*correction);
        damp = decay(t60*1.82f,rate);
        rel = decay(.023f+.0017f*p[releaseTime]+.000102f*p[releaseTime]*p[releaseTime],rate);
        const float fretStretch = jlimit(.98f,2.f,frequency / (82.407f*std::exp2((string*5.f-(string>3?1.f:0.f))/12.f)));
        bridge = .093f*fretStretch;
        neck = .258f*fretStretch;
        level = 1.f;
        gain = (.074f+.285f*velocity)*std::sqrt(velocity)*(.77f+.8f*mute);
        scratch = p[fret]*.0043f*(.24f+strike)*(.71f+.87f*mute);
        scratchLoss = std::exp(-1.f/(sr*(.004f+.0057f*mute)));
        brightness = 1.f+.002f*p[hardness];
        pluckEnergy = (.22f+.75f*strike)*(.56f+.76f*velocity);
        pluckLoss = std::exp(-1.f/(sr*(.024f+.048f*(1.f-mute))));
        pickVelocity = pickupCut(1260.f+velocity*1187.f,sr);
        pickForce = pickupCut(5400.f+noise()*1197.f,sr);
        touchLoss = std::exp(-1.f/(sr*.00172f));
        touchEnvelope = 1.f;
        neckDiff=bridgeDiff=click=grain=0.f;
        loopState = filterLag = tick = pickSmooth = lastNoise = lastSample = 0;
        vibration = noise();
    }

    float delayed(float lag) const noexcept
    {
        const int offset = (int)lag;
        if (offset > age) return 0;
        const auto a = memory[(age-offset)&mask];
        const auto b = offset==age ? 0.f : memory[(age-offset-1)&mask];
        return a + (lag-offset)*(b-a);
    }
    float next(float touch, float phase, float pitch, float mix, float recordedMix,
               const mutagen::harmonic::Bank& spectrum) noexcept
    {
        if (!counter)
        {
            const float depth = touch*jlimit(0.f,1.f,(age/rate-.078f)*7.f);
            target = jlimit(4.f,size-6.f, rate / frequency * std::exp2(-(pitch+depth*std::sin(phase+vibration))/1200.f)
                                          * (1.f - initialBend));
            delta = (target-period)/16.f;
            counter = 16;
        }
        --counter; period += delta; initialBend *= bendLoss;
        float y = 0.f;
        if (age < excitePeriod)
        {
            // One pass of the travelling wave, with a velocity discontinuity
            // at the pick. The other half comes from the reflected pickup tap.
            const float q = (float)age / excitePeriod;
            const float edge = jlimit(0.f,1.f,.5f + (pickPos-q)*excitePeriod);
            const float force = edge-pickPos;
            pickSmooth += pickCut*(force-pickSmooth);
            y = pickSmooth + scratch*noise()*.7f;
            loopState = y;
        }
        else
        {
            // Interpolate the fractional part with a first-order allpass to
            // avoid the pitch-dependent loss of a linear interpolator in a loop.
            const float lag = jmax(2.f,period-phaseComp);
            const int n = (int)(lag-.5f);
            const float frac = lag-n;
            const float c = (1.f-frac)/(1.f+frac);
            const float x = n<=age ? memory[(age-n)&mask] : 0.f;
            const float q = c*x+filterLag;
            filterLag = x-c*q;
            loopState = q + pole*(loopState-q);
            y = loopState*fb;
        }
        memory[age&mask] = y;
        const float nearBridge = y-delayed(bridge*period);
        const float nearNeck = y-delayed(neck*period);
        const auto stringWave = nearNeck*(1.f-mix) + nearBridge*(mix*1.31f);
        neckDiff += pickVelocity*(stringWave-neckDiff);
        bridgeDiff += pickForce*(stringWave-bridgeDiff);
        // The pick initially sends much more energy into high partials
        // than a string in free vibration. Its contact lasts only a few ms.
        const float sparkle = (bridgeDiff-neckDiff)*(1.4f+2.6f*pluckEnergy);
        float out = (stringWave*(.71f+.74f*pluckEnergy)+sparkle)*brightness;
        pluckEnergy *= pluckLoss;
        if (scratch > .00002f || tick > .00002f)
        {
            const float hiss = noise();
            grain += pickVelocity*(hiss-grain);
            click += pickForce*(hiss-click);
            out += (hiss-.37f*lastNoise+(click-grain)*2.7f)*(scratch+tick);
            lastNoise = hiss;
            scratch *= scratchLoss;
            tick *= scratchLoss;
        }
        level *= held ? damp : rel;
        touchEnvelope*=touchLoss;
        if(recording.enabled)out=recording.render(out,rate/period,recordedMix,2.45f);
        out=equalizer.apply(spectrum,out,rate/period);
        const auto sound = out*gain*level*(1.f-.76f*touchEnvelope);
        settle *= .969f;
        lastSample = sound+settle;
        if (level < .00017f || ++age > rate*24.f) key = -1;
        return lastSample;
    }
};


// Topology-preserving band-pass. Each pickup channel has two integrator
// states. The stereo pair shares one smoothed, velocity-driven pedal.
struct PedalFilter
{
    float s1=0, s2=0;
    float process(float x, float g, float h, float mix, float makeup) noexcept
    {
        float band=(s1+g*(x-s2))*h;
        float low=s2+g*band;
        s1=2.f*band-s1;
        s2=2.f*low-s2;
        float wet=band*makeup;
        return x+mix*(wet/std::sqrt(1.f+wet*wet)-x);
    }
};

struct Cabinet
{
    float dc=0, mid=0, low=0, y=0, z=0;
    float process(float x,float dcCut,float midCut,float loCut,float colour,float wood,float gain) noexcept
    {
        dc += dcCut*(x-dc);
        x -= dc;
        mid += midCut*(x-mid);
        low += loCut*(x-low);
        x += wood*(mid-low);
        x *= gain;
        x = x / std::sqrt(1.f+x*x);
        y += colour * (x-y);
        z += colour * (y-z);
        return z;
    }
};

class Electric final : public AudioProcessor, private State::Listener, private Timer
{
public:
    State params {*this,nullptr,"ELECTRIC",layout()};
    std::array<std::atomic<float>*,numKnobs> controlsRaw {};
    std::atomic<int> program {0}, finger {-1}, sounding {-1}, pending {-1};
    std::atomic<bool> restoring {false};
    std::array<StringVoice,18> pool;
    gt::Hand hand;
    gt::Stack stack[2];
    gt::Touch response;
    mutagen::harmonic::Bank harmonicEQ;
    std::atomic<float>* profileRaw=nullptr;
    std::atomic<float>* gestureRaw=nullptr;
    std::atomic<float>* recordingRaw=nullptr;
    std::atomic<float>* recordedMixRaw=nullptr;
    std::array<std::atomic<float>*,handSize> handRaw{};
    std::array<std::atomic<int>,6> frets{};
    std::atomic<int> stroke{gt::automatic}, pressedCourse{-1};
    bool warm=false;
    int tail=0;
    Cabinet cabinet[2];
    PedalFilter wah[2];
    float touch=0, touchDecay=0, pedalMix=0, damping=1, positionG=0;
    uint32_t serial = 0;
    std::array<float,17> bend {}, wheel {};
    std::array<bool,17> pedal {};
    float hz=48000.f, phase=0, dcCut=.01f, midCut=.15f, loCut=.02f;
    float currentVolume=0, currentMix=.5f, currentTone=.4f, sm=.01f;
    float pitchCents=0, pitchSmooth=0;
    int lastFinger=-1;
    bool initial=true;
    static State::ParameterLayout layout()
    {
        State::ParameterLayout list;
        StringArray names;
        for (const auto& item: patches) names.add(item.name);
        list.add(std::make_unique<AudioParameterChoice>(ParameterID{"PRESET",1},"Preset",names,0));
        for (int i=0;i<numKnobs;++i)
        {
            auto r = i==fine ? NormalisableRange<float>(-100,100,.1f) :
                     i==vibratoRate ? NormalisableRange<float>(.1f,12.f,.01f) :
                     NormalisableRange<float>(0.f,i==vibrato?60.f:100.f,.1f);
            const auto& d=controls[i];
            list.add(std::make_unique<AudioParameterFloat>(ParameterID{d.id,1},d.label,r,patches[0].p[i]));
        }
        list.add(std::make_unique<AudioParameterBool>(ParameterID{"AUTOMATIONBYPASS",1},"Automation Bypass",false));
        // Append controls after the original 22 entries. Old VST3 indices and
        // programme numbers don't move, and absent controls select Original.
        StringArray voices, gestures;
        for(auto name:gt::profiles) voices.add(name);
        for(auto name:gt::gestures) gestures.add(name);
        list.add(std::make_unique<AudioParameterChoice>(ParameterID{"PROFILE",1},"Tone profile",voices,0));
        list.add(std::make_unique<AudioParameterChoice>(ParameterID{"GESTURE",1},"Technique",gestures,0));
        for(int j=0;j<handSize;++j)
        {
            const auto& spec=handControls[j];
            auto range=j==2?NormalisableRange<float>(6.f,230.f,.1f):NormalisableRange<float>(0,j==4?18.f:100.f,.1f);
            if(j==pitchControl)range=NormalisableRange<float>(-12.f,12.f);
            list.add(std::make_unique<AudioParameterFloat>(ParameterID{spec.id,1},spec.label,range,handDefaults[j]));
        }
        list.add(std::make_unique<AudioParameterChoice>(ParameterID{"RECVOICE",1},"Recorded Voice",
                                                       mutagen::recital::Bank::shared().names,0));
        list.add(std::make_unique<AudioParameterFloat>(ParameterID{"RECMIX",1},"Recorded Mix",
                                                      NormalisableRange<float>(0.f,100.f,.1f),100.f));
        for(const auto& item:mutagen::harmonic::controls)list.add(mutagen::harmonic::parameter(item));
        return list;
    }
    Electric() : AudioProcessor(BusesProperties().withOutput("Output",AudioChannelSet::stereo(),true))
    {
        for(int i=0;i<numKnobs;++i) controlsRaw[i]=params.getRawParameterValue(controls[i].id);
        profileRaw=params.getRawParameterValue("PROFILE");
        gestureRaw=params.getRawParameterValue("GESTURE");
        recordingRaw=params.getRawParameterValue("RECVOICE");
        recordedMixRaw=params.getRawParameterValue("RECMIX");
        response.bank=&mutagen::recital::Bank::shared();
        for(int j=0;j<handSize;++j)handRaw[j]=params.getRawParameterValue(handControls[j].id);
        for(auto& f:frets)f.store(-1);
        params.addParameterListener("PRESET",this);
        startTimerHz(30);
    }
    ~Electric() override
    {
        stopTimer();
        params.removeParameterListener("PRESET",this);
    }
    const String getName() const override { return "AI Clean Guitar"; }
    bool acceptsMidi() const override { return true; }
    bool producesMidi() const override { return false; }
    bool isMidiEffect() const override { return false; }
    double getTailLengthSeconds() const override { return 1.3; }
    int getNumPrograms() override { return patchCount; }
    int getCurrentProgram() override { return program.load(); }
    const String getProgramName(int n) override { return isPositiveAndBelow(n,patchCount)?patches[n].name:""; }
    void setCurrentProgram(int n) override
    {
        if (!isPositiveAndBelow(n,patchCount)) return;
        auto* preset=params.getParameter("PRESET");
        preset->setValueNotifyingHost(preset->convertTo0to1((float)n));
    }
    void parameterChanged(const String&,float value) override
    {
        if(restoring.load())return;
        const auto n=jlimit(0,patchCount-1,roundToInt(value));
        program.store(n);
        pending.store(n);
        if (auto* mm=MessageManager::getInstanceWithoutCreating(); mm && mm->isThisTheMessageThread())
            timerCallback();
    }
    void timerCallback() override
    {
        const int n=pending.load();
        if(n<0 || restoring.load())return;
        // Publish knob moves only on the UI thread. The render path uses the
        // selected preset directly until all controls have caught up.
        for(int i=0;i<numKnobs;++i)
        {
            auto* control=params.getParameter(controls[i].id);
            control->setValueNotifyingHost(control->convertTo0to1(patches[n].p[i]));
        }
        int expected=n;
        pending.compare_exchange_strong(expected,-1);
    }
    void changeProgramName(int,const String&) override {}
    bool isBusesLayoutSupported(const BusesLayout& layout) const override
    {
        return layout.getMainOutputChannelSet()==AudioChannelSet::stereo();
    }
    void getStateInformation(MemoryBlock& dest) override
    {
        auto tree=params.copyState();
        if (const int n=pending.load(); isPositiveAndBelow(n,patchCount))
            for(int i=0;i<numKnobs;++i)
                tree.getChildWithProperty("id",controls[i].id).setProperty("value",patches[n].p[i],nullptr);
        tree.setProperty("patch",program.load(),nullptr);
        if (auto xml=tree.createXml()) copyXmlToBinary(*xml,dest);
    }
    void setStateInformation(const void* bytes,int length) override
    {
        if (auto xml=getXmlFromBinary(bytes,length); xml && xml->hasTagName("ELECTRIC"))
        {
            auto tree=ValueTree::fromXml(*xml);
            restoring.store(true);
            pending.store(-1);
            // Reset the extension explicitly when recalling an old state
            // into a running instrument which may have a different profile.
            auto supply=[&](const char* id,float value)
            {
                if(tree.getChildWithProperty("id",id).isValid())return;
                ValueTree control("PARAM");
                control.setProperty("id",id,nullptr);
                control.setProperty("value",value,nullptr);
                tree.addChild(control,-1,nullptr);
            };
            supply("PROFILE",0);supply("GESTURE",0);
            mutagen::recital::migrate(tree);
            mutagen::harmonic::migrate(tree);
            for(int j=0;j<handSize;++j)supply(handControls[j].id,handDefaults[j]);
            params.replaceState(tree);
            program.store(jlimit(0,patchCount-1,(int)tree.getProperty("patch",0)));
            restoring.store(false);
        }
    }
    void reset() override
    {
        for(auto& v:pool) v.key=-1;
        for(auto& c:cabinet)c={};
        hand.reset(hz);
        for(auto& s:stack)s.prepare(hz);
        warm=false;tail=0;
        for(auto& f:frets)f.store(-1);
        stroke.store(gt::automatic);pressedCourse.store(-1);
        for(auto& filter:wah) filter={};
        touch=0;
        bend.fill(0); wheel.fill(0); pedal.fill(false);
        serial=0; phase=0; initial=true;
        sounding.store(-1); finger.store(-1); lastFinger=-1;
    }
    void prepareToPlay(double sr,int) override
    {
        hz=jmax(1000.f,(float)sr); reset();
        harmonicEQ.prepare(params,hz);
        dcCut=pickupCut(51,hz); midCut=pickupCut(543,hz); loCut=pickupCut(157,hz);
        sm=-std::expm1(-1.f/(.006f*hz));
        pitchSmooth=-std::expm1(-1.f/(.002f*hz));
        touchDecay=std::exp(-1.f/(.064f*hz));
    }
    void releaseResources() override { reset(); }

    void startNote(int n,int ch,float vel,const Settings& p)
    {
        if(response.profile!=gt::original)
        {
            hand.start(n,ch,vel,response,bend[(size_t)ch]+pitchCents,ch==0?pressedCourse.load():-1);
            touch=jmax(touch,vel);
            warm=true;
            return;
        }
        auto* candidate=&pool[0];
        for(auto& v:pool)
        {
            if(v.key==n && v.channel==ch) v.off(0);
            if(candidate->key<0) continue;
            if(v.key<0 || v.level<candidate->level || (v.level==candidate->level && v.age>candidate->age))
                candidate=&v;
        }
        candidate->pluck(n,ch,vel,hz,p,bend[(size_t)ch]+pitchCents,++serial);
        candidate->recording.start(*response.bank,response.recording,n,vel,response.recordedMix,hz);
        touch=jmax(touch,vel);
    }
    void receive(const MidiMessage& msg,const Settings& p)
    {
        const int ch=msg.getChannel();
        if(ch<1||ch>16) return;
        if(msg.isNoteOn()) startNote(msg.getNoteNumber(),ch,msg.getFloatVelocity(),p);
        else if(msg.isNoteOff())
        {
            hand.stop(ch,msg.getNoteNumber(),pedal[ch]);
            for (auto& v:pool)
                if(v.channel==ch && v.key==msg.getNoteNumber() && v.held)
                {
                    if(pedal[ch])v.pedal=true;
                    else v.off(.01f*p[fret]);
                }
        }
        else if(msg.isPitchWheel()) bend[ch]=(msg.getPitchWheelValue()-8192)*(200.f/8192.f);
        else if(msg.isControllerOfType(1)) wheel[ch]=msg.getControllerValue()*(45.f/127.f);
        else if(msg.isControllerOfType(64) || msg.isResetAllControllers())
        {
            pedal[ch]=msg.isSustainPedalOn();
            if(!pedal[ch])hand.releasePedal(ch);
            if(!pedal[ch]) for(auto& v:pool) if(v.channel==ch && v.pedal) v.off(0);
            if(msg.isResetAllControllers()) wheel[ch]=bend[ch]=0;
        }
        else if(msg.isAllNotesOff() || msg.isAllSoundOff())
        {
            pedal[ch]=false;
            hand.silence(ch,msg.isAllSoundOff());
            if(msg.isAllSoundOff() && !hand.active())
            {
                tail=0;warm=false;
                for(auto& s:stack){s.prepare(hz);s.setup(response,hz);}
            }
            for(auto& v:pool)
                if (v.channel==ch && v.key>=0)
                {
                    if(msg.isAllSoundOff()) v.key=-1;
                    else { v.off(0); v.rel=decay(.021f,hz); }
                }
        }
    }

    void processBlock(AudioBuffer<float>& buffer,MidiBuffer& midi) override
    {
        ScopedNoDenormals guard;
        buffer.clear();
        if(buffer.getNumChannels()<2) return;
        harmonicEQ.read();
        Settings p;
        for(int i=0;i<numKnobs;++i) p[i]=controlsRaw[i]->load(std::memory_order_relaxed);
        if (const int n=pending.load(); isPositiveAndBelow(n,patchCount)) p=patches[n].p;
        const auto snapshot=[](const std::atomic<float>* raw){return raw->load(std::memory_order_relaxed);};
        auto& r0=response;
        r0.profile=jlimit(0,(int)gt::profileCount-1,roundToInt(snapshot(profileRaw)));
        r0.gesture=jlimit(0,(int)gt::gestureCount-1,roundToInt(snapshot(gestureRaw)));
        r0.recording=roundToInt(snapshot(recordingRaw));
        r0.recordedMix=.01f*snapshot(recordedMixRaw);
        r0.variation=snapshot(handRaw[0])*.01f;
        r0.legato=snapshot(handRaw[1])*.01f;
        r0.slideMs=snapshot(handRaw[2]);r0.cabinet=snapshot(handRaw[3])*.01f;
        r0.strumMs=snapshot(handRaw[4]);
        r0.point=.01f*p[position];r0.hard=.01f*p[hardness];r0.mute=.01f*p[palm];
        r0.wear=.01f*p[wear];r0.sustain=.01f*p[ring];r0.release=.01f*p[releaseTime];r0.fret=.01f*p[fret];
        r0.width=.01f*p[spread];r0.bridge=.01f*p[pickup];r0.tone=.01f*p[tone];
        r0.body=.01f*p[body];r0.drive=.01f*p[drive];
        for(auto& s:stack)s.setup(r0,hz);
        const auto mix=p[pickup]*.01f;
        const auto colour=pickupCut(1240.f+p[tone]*p[tone]*1.01f,hz);
        const auto wood=p[body]*.014f, gain=1.f+.021f*p[drive];
        const auto vol=p[output]*.0121f/std::sqrt(gain);
        const float wet=.01f*p[wahMix], inverseQ=1.f/(1.05f+.088f*p[wahQ]);
        const float centre=jmin(.31f*hz,350.f*std::exp2(p[wahPosition]*.03f));
        const float baseG=std::tan(MathConstants<float>::pi*centre/hz);
        const float swingG=jmin(2.f*baseG,baseG*(.014f*p[wahSweep]));
        const float targetCents=100.f*snapshot(handRaw[pitchControl]);
        if (initial)
        {
            pitchCents=targetCents;
            currentMix=mix; currentTone=colour; currentVolume=vol;
            pedalMix=wet; damping=inverseQ; positionG=baseG;
            initial=false;
        }
        const int pressed=finger.load();
        if(pressed!=lastFinger)
        {
            if(lastFinger>=0)hand.stop(0,lastFinger,false);
            for(auto& v:pool)if(!v.channel && v.key>=0)v.off(.01f*p[fret]);
            if(pressed>=0)startNote(pressed,0,.8f,p);
            lastFinger=pressed;
        }
        const auto increment=tau*p[vibratoRate]/hz;
        auto* l=buffer.getWritePointer(0);auto* r=buffer.getWritePointer(1);
        auto it=midi.cbegin();
        const auto end=midi.cend();
        int newest=-1;
        for(int i=0;i<buffer.getNumSamples();++i)
        {
            pitchCents+=pitchSmooth*(targetCents-pitchCents);
            while(it!=end && (*it).samplePosition<=i)
            {
                // Ignore long messages without constructing a heap-backed SysEx.
                if((*it).numBytes<=3)receive((*it).getMessage(),p);
                ++it;
            }
            phase+=increment;
            if(phase>tau)phase-=tau;
            currentVolume+=sm*(vol-currentVolume);
            currentMix+=sm*(mix-currentMix);
            currentTone+=sm*(colour-currentTone);
            float left=0,right=0;
            for(auto& v:pool)
                if(v.key>=0)
                {
                    auto y=v.next(p[vibrato]+wheel[v.channel],phase,p[fine]+bend[v.channel]+pitchCents,
                                  currentMix,r0.recordedMix,harmonicEQ);
                    left+=y*v.left;right+=y*v.right;
                    if (v.held) newest=v.key;
                }
            left=cabinet[0].process(left,dcCut,midCut,loCut,currentTone,wood,gain);
            right=cabinet[1].process(right,dcCut,midCut,loCut,currentTone,wood,gain);
            if(warm || tail>0)
            {
                float a=0,b=0,force=0;
                bool on=false;
                for(auto& v:hand.strings)
                    if(v.note>=0)
                    {
                        on=true;
                        auto value=v.next(p[fine]+bend[v.channel]+pitchCents,p[vibrato]+wheel[v.channel],
                                          phase,r0.recordedMix,&harmonicEQ);
                        a+=value*v.left;b+=value*v.right;
                        force+=v.touchEnergy*v.touchEnergy;
                    }
                if(on)tail=(int)(hz*.035f);
                else { warm=false; if(tail>0)--tail; }
                force=std::sqrt(force);
                left+=stack[0].next(a,r0.cabinet,sm,force);
                right+=stack[1].next(b,r0.cabinet,sm,force);
            }
            ++hand.frame;
            pedalMix+=sm*(wet-pedalMix);
            damping+=sm*(inverseQ-damping);
            positionG+=sm*(baseG+swingG*touch-positionG);
            touch*=touchDecay;
            if(pedalMix>1.e-6f)
            {
                const float g=positionG, h=1.f/(1.f+g*(g+damping)), makeup=.24f+1.67f*damping;
                left=wah[0].process(left,g,h,pedalMix,makeup);
                right=wah[1].process(right,g,h,pedalMix,makeup);
            }
            l[i]=left*currentVolume;
            r[i]=right*currentVolume;
        }
        midi.clear();
        std::array<int,6> display{-1,-1,-1,-1,-1,-1};
        int minAge=std::numeric_limits<int>::max();
        for(const auto& v:hand.strings)if(v.note>=0 && v.held && v.age>0)
        {
            display[(size_t)v.course]=v.note;
            if(v.age<minAge){minAge=v.age;newest=v.note;}
        }
        for(int j=0;j<6;++j)frets[j].store(display[j],std::memory_order_relaxed);
        stroke.store(minAge==std::numeric_limits<int>::max()?gt::automatic:hand.lastMove);
        sounding.store(newest);
    }
    bool hasEditor() const override { return true; }
    AudioProcessorEditor* createEditor() override;
};



struct GuitarHarmonics final : Component
{
    static constexpr auto count=mutagen::harmonic::count;
    State& state;
    TextButton reset{"Reset EQ"};
    std::array<Slider,count> knobs;
    std::array<std::unique_ptr<State::SliderAttachment>,count> links;
    explicit GuitarHarmonics(State& tree):state(tree)
    {
        setOpaque(true);
        setName("Harmonic EQ");
        reset.onClick=[this]
        {
            for(const auto& item:mutagen::harmonic::controls)
            {
                auto* p=state.getParameter(item.id);
                p->beginChangeGesture();
                p->setValueNotifyingHost(p->getDefaultValue());
                p->endChangeGesture();
            }
        };
        addAndMakeVisible(reset);
        for(size_t i=0;i<count;++i)
        {
            auto& s=knobs[i];
            const auto& item=mutagen::harmonic::controls[i];
            s.setName(item.name);
            s.setTooltip(i<12?String(item.name)+" in dB, following each string as it bends.":i==12?
                "Blend the equalized sound with the original.":i==13?"Adjust the width around each partial.":
                i==14?"Let the pick attack through before applying the EQ.":"Tilt in dB per octave above the root.");
            s.setSliderStyle(Slider::RotaryHorizontalVerticalDrag);
            s.setTextBoxStyle(Slider::TextBoxBelow,false,86,22);
            s.setColour(Slider::textBoxOutlineColourId,Colours::transparentBlack);
            s.setColour(Slider::textBoxTextColourId,Colour(0xffe2eeee));
            s.setScrollWheelEnabled(false);
            addAndMakeVisible(s);
            links[i]=std::make_unique<State::SliderAttachment>(tree,item.id,s);
            s.setNumDecimalPlacesToDisplay(1);
            s.setTextValueSuffix(i<12 || i==15?" dB":i==14?" ms":"%");
            s.setDoubleClickReturnValue(true,item.initial);
        }
    }
    void resized() override
    {
        auto frame=getLocalBounds().reduced(17,10);
        reset.setBounds(frame.removeFromTop(35).removeFromRight(117));
        frame.removeFromTop(12);
        for(int j=0;j<16;++j)
        {
            const auto body=frame.withSize(frame.getWidth()/8,frame.getHeight()/2);
            auto tile=body.translated((j%8)*body.getWidth(),(j/8)*body.getHeight());
            knobs[j].setBounds(tile.withTrimmedTop(38).withTrimmedBottom(15).reduced(3,2));
        }
    }
    void paint(Graphics& g) override
    {
        g.fillAll(Colour(0xff0d1316));
        mutagenConsole::panel(g,getLocalBounds().reduced(3));
        g.setColour(Colour(0xff7ed7c9));
        g.setFont(Font(FontOptions(15,Font::bold)));
        g.drawText("PITCH-TRACKING EQ",20,11,182,32,Justification::centredLeft);
        g.setColour(Colour(0xffb3c2ca));
        g.setFont(Font(FontOptions(14)));
        g.drawText("Adjust the overtones of each string. Double-click a dial to reset it.",
                   198,11,getWidth()-355,32,Justification::centredLeft);
        for(int j=0;j<16;++j)
        {
            g.setColour(j<12?Colour(0xffedf1f4):Colour(0xff7ed7c9));
            g.setFont(Font(FontOptions(14,Font::bold)));
            const auto& eq=mutagen::harmonic::controls[j];
            g.drawText(j==14?"Rise":eq.caption,knobs[j].getBounds().withHeight(20).translated(0,-23),
                       Justification::centred);
        }
    }
};

struct GuitarPanel final : AudioProcessorEditor
{
    mutagen::ui::FrameClock frames;
    Electric& guitar;
    mutagenConsole::Feel look;
    TooltipWindow tips {this,580};
    ComboBox patch,profiles,techniques,recordings;
    Slider recordedMix;
    using Selection=State::ComboBoxAttachment;
    std::unique_ptr<Selection> profileLink,gestureLink,recordingLink;
    std::unique_ptr<State::SliderAttachment> recordedMixLink;
    std::array<Slider,handSize> touchControls;
    std::array<std::unique_ptr<State::SliderAttachment>,handSize> handLinks;
    Rect handPanel,profileArea,pickingPanel;
    std::array<int,6> pressed{-1,-1,-1,-1,-1,-1};
    int moving=gt::automatic;
    bool original=true;
    TextButton previous {"<"}, next {">"}, suspend {"Bypass automation"};
    TextButton spectrum {"Harmonics"};
    GuitarHarmonics equalizer;
    std::unique_ptr<State::ButtonAttachment> bypass;
    std::array<Slider,numKnobs> knobs;
    std::array<std::unique_ptr<State::SliderAttachment>,numKnobs> links;
    std::array<Rect,5> groups;
    Rect top,board,neckArea;
    int played=-1,dragged=-1,displayedPatch=-1;
    Colour accent {0xff7ed7c9}, ink {0xffedf1f4}, muted {0xffb3c2ca};
    static constexpr int strings[6] {64,59,55,50,45,40};
    explicit GuitarPanel(Electric& instrument) : AudioProcessorEditor(instrument),guitar(instrument),equalizer(instrument.params)
    {
        look.setColour(ComboBox::backgroundColourId,Colour(0xff0e1519));
        look.setColour(ComboBox::outlineColourId,Colour(0xff466366));
        look.setColour(ComboBox::arrowColourId,accent);
        look.setColour(PopupMenu::backgroundColourId,Colour(0xff1e282e));
        look.setColour(PopupMenu::highlightedBackgroundColourId,Colour(0xff335855));
        look.setColour(TextButton::buttonColourId,Colour(0xff2d3437));
        look.setColour(TextButton::textColourOffId,ink);
        look.setColour(TextButton::textColourOnId,accent);
        setLookAndFeel(&look);
        setOpaque(true);
        for(int j=0;j<patchCount;++j)patch.addItem(patches[j].name,j+1);
        patch.setName("Guitar preset");
        patch.setScrollWheelEnabled(false);
        patch.setSelectedItemIndex(guitar.getCurrentProgram(),dontSendNotification);
        patch.onChange=[this]{guitar.setCurrentProgram(patch.getSelectedItemIndex());};
        previous.onClick=[this]{choose(-1);};
        next.onClick=[this]{choose(1);};
        previous.setTooltip("Previous sound"); next.setTooltip("Next sound");
        addAndMakeVisible(patch);addAndMakeVisible(previous);addAndMakeVisible(next);
        addAndMakeVisible(suspend);
        suspend.setClickingTogglesState(true);
        suspend.setTooltip("Suspend Mutagen automation on this instrument.");
        bypass=std::make_unique<State::ButtonAttachment>(guitar.params,"AUTOMATIONBYPASS",suspend);
        for(int j=0;j<numKnobs;++j)
        {
            auto& s=knobs[j];auto& spec=controls[j];
            s.setName(spec.label); s.setTooltip(spec.info);
            s.setSliderStyle(Slider::RotaryHorizontalVerticalDrag);
            s.setRotaryParameters(MathConstants<float>::pi*1.23f,MathConstants<float>::pi*2.77f,true);
            s.setTextBoxStyle(Slider::TextBoxBelow,false,78,19);
            s.setColour(Slider::rotarySliderFillColourId,accent);
            s.setColour(Slider::textBoxOutlineColourId,Colours::transparentBlack);
            s.setColour(Slider::textBoxBackgroundColourId,Colour(0xff13191d));
            s.setColour(Slider::textBoxTextColourId,ink);
            addAndMakeVisible(s);
            links[j]=std::make_unique<State::SliderAttachment>(guitar.params,spec.id,s);
            s.setNumDecimalPlacesToDisplay(j==vibratoRate?2:1);
            s.setTextValueSuffix(j==fine || j==vibrato?" ct":j==vibratoRate?" Hz":"%");
            s.setDoubleClickReturnValue(true,patches[guitar.getCurrentProgram()].p[j]);
        }
        for(auto name:gt::profiles) profiles.addItem(name,profiles.getNumItems()+1);
        for(auto name:gt::gestures) techniques.addItem(name,techniques.getNumItems()+1);
        recordings.addItemList(mutagen::recital::Bank::shared().names,1);
        for(auto* menu:{&profiles,&techniques,&recordings})
        {
            menu->setScrollWheelEnabled(false);
            addAndMakeVisible(*menu);
        }
        profiles.setName("Tone profile");techniques.setName("Technique");
        profiles.setTooltip("Choose a guitar response. Original recalls the earlier string model.");
        techniques.setTooltip("Auto picks and connects close notes. Use a MIDI automation lane to change a stroke or slide.");
        profileLink=std::make_unique<Selection>(guitar.params,"PROFILE",profiles);
        gestureLink=std::make_unique<Selection>(guitar.params,"GESTURE",techniques);
        recordings.setName("Recorded Voice");
        recordings.setTooltip("Layer a recorded instrument on new notes. Off plays the string model alone.");
        recordingLink=std::make_unique<Selection>(guitar.params,"RECVOICE",recordings);
        recordedMix.setName("Recorded Mix");
        recordedMix.setTooltip("Blend the string model and recording. 100% uses the recorded strings.");
        recordedMix.setSliderStyle(Slider::LinearHorizontal);
        recordedMix.setTextBoxStyle(Slider::TextBoxRight,false,62,21);
        recordedMix.setScrollWheelEnabled(false);
        addAndMakeVisible(recordedMix);
        recordedMixLink=std::make_unique<State::SliderAttachment>(guitar.params,"RECMIX",recordedMix);
        recordedMix.setTextValueSuffix("%");
        for(int j=0;j<handSize;++j)
        {
            auto& s=touchControls[j];const auto& spec=handControls[j];
            s.setName(spec.label);s.setTooltip(spec.info);
            s.setSliderStyle(Slider::RotaryHorizontalVerticalDrag);
            s.setRotaryParameters(MathConstants<float>::pi*1.23f,MathConstants<float>::pi*2.77f,true);
            s.setTextBoxStyle(Slider::TextBoxBelow,false,78,19);
            s.setColour(Slider::rotarySliderFillColourId,accent);
            s.setColour(Slider::textBoxOutlineColourId,Colours::transparentBlack);
            s.setColour(Slider::textBoxBackgroundColourId,Colour(0xff13191d));
            s.setColour(Slider::textBoxTextColourId,ink);
            addAndMakeVisible(s);
            handLinks[j]=std::make_unique<State::SliderAttachment>(guitar.params,spec.id,s);
            s.setNumDecimalPlacesToDisplay(j==pitchControl?2:1);
            if(j==pitchControl)s.textFromValueFunction=[](double v){return String(v,2);};
            s.setTextValueSuffix(j==pitchControl?" st":j==2 || j==4?" ms":"%");
            s.setDoubleClickReturnValue(true,handDefaults[j]);
        }
        profiles.onChange=[this]{showProfile();};
        spectrum.setClickingTogglesState(true);
        spectrum.setTooltip("Adjust the partials of the model or recorded strings.");
        spectrum.onClick=[this]
        {
            const bool show=spectrum.getToggleState();
            equalizer.setVisible(show);
            spectrum.setButtonText(show?"Back":"Harmonics");
            if(show)equalizer.toFront(false);
        };
        addAndMakeVisible(spectrum);
        addChildComponent(equalizer);
        techniques.onChange=[this]{repaint(handPanel);};
        showProfile();
        setResizable(true,true);
        setResizeLimits(800,574,1230,875);
        setSize(934,636);
        updateFrame();
        frames.start(*this,[this] { if (isShowing()) updateFrame(); });
    }
    ~GuitarPanel() override {frames.stop();guitar.finger.store(-1);setLookAndFeel(nullptr);}
    void showProfile()
    {
        original=guitar.profileRaw->load()<.5f;
        techniques.setEnabled(!original);
        for(int j=0;j<handSize;++j)touchControls[j].setEnabled(j==pitchControl || !original);
        repaint(handPanel);repaint(pickingPanel);repaint(board);
    }
    void choose(int delta)
    {
        patch.setSelectedItemIndex((patch.getSelectedItemIndex()+delta+patchCount)%patchCount,sendNotificationSync);
    }
    void updateFrame()
    {
        const auto current=guitar.getCurrentProgram(), note=guitar.sounding.load();
        if(displayedPatch!=current || patch.getSelectedItemIndex()!=current)
        {
            displayedPatch=current;
            patch.setSelectedItemIndex(current,dontSendNotification);
            for(int i=0;i<numKnobs;++i)knobs[i].setDoubleClickReturnValue(true,patches[current].p[i]);
        }
        const auto move=guitar.stroke.load();
        bool dirty=move!=moving || note!=played;
        for(int i=0;i<6;++i)
        {
            auto v=guitar.frets[i].load(std::memory_order_relaxed);
            if(pressed[i]!=v){dirty=true;pressed[i]=v;}
        }
        if(original!=(guitar.profileRaw->load()<.5f))showProfile();
        if(dirty){moving=move;played=note;repaint(board);}
    }
    void resized() override
    {
        auto b=getLocalBounds();
        top=b.removeFromTop(64);
        auto row=top.reduced(24,14);row.removeFromLeft(211);
        previous.setBounds(row.removeFromLeft(38));row.removeFromLeft(5);
        patch.setBounds(row.removeFromLeft(jmin(266,row.getWidth()-310)));row.removeFromLeft(5);
        next.setBounds(row.removeFromLeft(38));
        suspend.setBounds(row.removeFromRight(157));
        row.removeFromRight(6);
        spectrum.setBounds(row.removeFromRight(103));
        b.reduce(10,6);
        equalizer.setBounds(b);
        auto bottom=b.removeFromBottom(b.getHeight()/4);
        handPanel=bottom.removeFromLeft(bottom.getWidth()/2).reduced(3,3);
        pickingPanel=bottom.reduced(3,3);
        profileArea=handPanel.reduced(14,5);
        auto second=profileArea;
        auto choices=second.removeFromTop(second.getHeight()/2).withTrimmedTop(20);
        auto left=choices.removeFromLeft(choices.getWidth()/2);
        profiles.setBounds(left.reduced(0,1).withTrimmedRight(4));
        techniques.setBounds(choices.reduced(0,1).withTrimmedLeft(4));
        second.removeFromTop(20);
        recordings.setBounds(second.removeFromLeft(second.getWidth()/2).reduced(0,1).withTrimmedRight(4));
        recordedMix.setBounds(second.reduced(0,1).withTrimmedLeft(4));
        auto strip=pickingPanel.reduced(11,7).withTrimmedTop(34);
        const int knobWidth=strip.getWidth()/handSize;
        for(auto& knob:touchControls)
        {
            knob.setTextBoxStyle(Slider::TextBoxBelow,false,jmin(78,knobWidth-3),19);
            knob.setBounds(strip.removeFromLeft(knobWidth));
        }
        for(int index=0;index<6;++index)
        {
            int gx=index%2, gy=index/2;
            auto area=b.withSize(b.getWidth()/2,b.getHeight()/3);
            auto tile=area.translated(gx*area.getWidth(),gy*area.getHeight()).reduced(3,3);
            if(index==5)
            {
                board=tile;
                neckArea=board.reduced(10,11).withTrimmedLeft(108);
                continue;
            }
            groups[index]=tile;
            auto line=groups[index].reduced(11,7).withTrimmedTop(34);
            int w=line.getWidth()/4;
            for(int j=0;j<4;++j)knobs[index*4+j].setBounds(line.removeFromLeft(w));
        }
    }
    void paint(Graphics& g) override
    {
        g.fillAll(Colour(0xff0d1316));
        auto label=[&](String s,Rect b,Colour c,float size,int justify=Justification::centred,bool bold=false)
        {
            g.setColour(c);g.setFont(Font(FontOptions(size, bold?Font::bold:Font::plain)));g.drawText(s,b,justify,true);
        };
        mutagenConsole::panel(g,top);
        g.setColour(accent);g.fillRoundedRectangle(15,13,3,37,1.5f);
        label("M U T A G E N",Rect(29,8,173,18),accent,12,Justification::centredLeft,true);
        label("Clean Guitar",Rect(28,26,178,29),ink,22,Justification::centredLeft,true);
        constexpr const char* names[]{"PICK & PICKUPS","STRINGS","AMPLIFIER","PERFORMANCE","TOUCH WAH"};
        for(int j=0;j<5;++j)
        {
            mutagenConsole::panel(g,groups[j]);
            label(names[j],groups[j].reduced(14,3).removeFromTop(18),accent,12,Justification::centredLeft,true);
            for(int i=4*j;i<4*j+4;++i)
                label(controls[i].label,knobs[i].getBounds().withHeight(19).translated(0,-19),ink,14);
        }
        mutagenConsole::panel(g,handPanel);
        mutagenConsole::panel(g,pickingPanel);
        label("TONE PROFILE",profiles.getBounds().withHeight(20).translated(0,-21),accent,12,Justification::centredLeft,true);
        label("TECHNIQUE",techniques.getBounds().withHeight(20).translated(0,-21),original?muted:accent,12,Justification::centredLeft,true);
        label("RECORDED VOICE",recordings.getBounds().withHeight(20).translated(0,-21),accent,12,Justification::centredLeft,true);
        label("RECORDED MIX",recordedMix.getBounds().withHeight(20).translated(0,-21),accent,12,Justification::centredLeft,true);
        label("PLAYING STYLE",pickingPanel.reduced(14,3).removeFromTop(18),original?muted:accent,12,Justification::centredLeft,true);
        for(int i=0;i<handSize;++i)
            label(i==pitchControl?"Pitch":handControls[i].label,touchControls[i].getBounds().withHeight(19).translated(0,-19),original && i!=pitchControl?muted:ink,14);
        mutagenConsole::panel(g,board);
        auto caption=board.reduced(17,11).withWidth(108);
        caption.removeFromTop(3);
        label("FRETBOARD",caption.removeFromTop(20),accent,12,Justification::centredLeft,true);
        label(played<0?"Play a note":MidiMessage::getMidiNoteName(played,true,true,4),
              caption.removeFromTop(26),ink,16,Justification::centredLeft,true);
        if(!original && moving!=gt::automatic)
            label(gt::gestures[moving],caption.removeFromTop(22),accent,13,Justification::centredLeft,true);
        else label("Click or drag",caption.removeFromTop(22),muted,13,Justification::centredLeft);
        if(original || moving==gt::automatic)label("across frets",caption.removeFromTop(16),muted,13,Justification::centredLeft);
        auto frets=neckArea;
        g.setColour(Colour(0xff151c20));g.fillRoundedRectangle(frets.toFloat(),5);
        for(int i=0;i<13;++i)
        {
            auto col=frets.withTrimmedLeft(i*frets.getWidth()/13).withRight(frets.getX()+(i+1)*frets.getWidth()/13);
            g.setColour(Colour(0xff77888b).withAlpha(i==0?.88f:.33f));
            g.fillRect(col.getRight()-3,col.getY()+3,i==0?3:1,col.getHeight()-6);
            if(i==3 || i==5 || i==7 || i==9 || i==12)
            {
                g.setColour(Colour(0xffa6bbb9).withAlpha(.43f));
                for(int l=0;l<(i==12?2:1);++l)
                    g.fillEllipse(float(col.getCentreX()-3),float(col.getCentreY()-3+(i==12?(l?16:-16):0)),6,6);
            }
        }
        for(int j=0;j<6;++j)
        {
            const float y=frets.getY()+(j+.5f)*frets.getHeight()/6;
            g.setColour(Colour(0xffbec3ca).withAlpha(.56f));
            g.drawLine((float)frets.getX()+3,y,(float)frets.getRight()-4,y,.7f+.187f*j);
            int fretIndex=(original?played:pressed[5-j])-strings[j];
            if(!original && fretIndex>=13)
            {
                const auto f=Rect(frets.getRight()-32,roundToInt(y)-8,29,16);
                g.setColour(accent);g.fillRoundedRectangle(f.toFloat(),4);
                label(String(fretIndex),f,Colour(0xff123735),12,Justification::centred,true);
            }
            if(isPositiveAndBelow(fretIndex,13))
            {
                g.setColour(accent);
                const float x=frets.getX()+(fretIndex+.5f)*frets.getWidth()/13;
                g.fillEllipse(x-5.5f,y-5.5f,11,11);
            }
        }
    }
    void mouseDown(const MouseEvent& e) override { mouseDrag(e); }
    void mouseDrag(const MouseEvent& e) override
    {
        const auto p=e.getPosition();int note=-1;
        if(neckArea.contains(p))
        {
            auto row=(p.y-neckArea.getY())*6/neckArea.getHeight();
            auto col=(p.x-neckArea.getX())*13/neckArea.getWidth();
            note=strings[row]+col;
            guitar.pressedCourse.store(5-row);
        }
        if (dragged!=note){dragged=note;guitar.finger.store(note);}
    }
    void mouseUp(const MouseEvent&)override {dragged=-1;guitar.finger.store(-1);}
};

AudioProcessorEditor* Electric::createEditor() { return new GuitarPanel(*this); }
}
juce::AudioProcessor* createSessionInstrument(int, const char*) {return new Electric;}
