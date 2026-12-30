// Mutagen Studio inserts. Parameter IDs, ranges and timing divisions follow the
// AI Music Studio VST pack (AI-Music-Studio-VST f11e050). Instruments and their
// unused sample banks are deliberately absent from these processors.
#include <juce_audio_processors/juce_audio_processors.h>
#include <juce_dsp/juce_dsp.h>
#include "../vst3host/Source/EffectsView.h"
#include "../analysis/Spectrum.h"
#include "../analysis/GrooveClock.h"
#include <numeric>
#include "ConsoleHardware.h"
#include "FrameClock.h"
#include "GatedRoom.h"
#include "ButterworthCut.h"
#include <optional>

namespace
{
using namespace juce;
#include "InsertPresets.h"
#include "RhythmicSync.h"
#include "RackCircuit.h"
#include "Dynamics.h"

constexpr double beats[] {8., 6., 4., 8./3., 3., 2., 4./3., 1.5, 1., 2./3., .75,
                           .5, 1./3., .375, .25, 1./6., .1875, .125, 1./12.};
static StringArray divisions()
{
    return {"2/1","1/1D","1/1","1/1T","1/2D","1/2","1/2T","1/4D","1/4","1/4T",
            "1/8D","1/8","1/8T","1/16D","1/16","1/16T","1/32D","1/32","1/32T"};
}

#include "EffectVisualiser.h"

// Stereo transposed direct form II. A mode change only alters the active
// bands. Coefficient calculation uses a stack array, including under automation.
struct PeakBand
{
    std::array<float, 5> coeff {1,0,0,0,0}, target {1,0,0,0,0}, step {};
    float z1[2]{}, z2[2]{};
    float previousHz = -1, previousQ = 0, previousGain = 0;
    int remaining = 0;

    void retune(double rate, float hz, float q, float gain)
    {
        hz = jmin(hz, (float)rate * .475f);
        if (hz == previousHz && q == previousQ && gain == previousGain) return;
        const bool first = previousHz < 0;
        previousHz = hz;
        previousQ = q;
        previousGain = gain;
        if (gain == 0)
            target = {1,0,0,0,0};
        else
        {
            const auto c = dsp::IIR::ArrayCoefficients<float>::makePeakFilter(
                rate, hz, q, Decibels::decibelsToGain(gain));
            const auto scale = 1.f / c[3];
            target = {c[0]*scale, c[1]*scale, c[2]*scale, c[4]*scale, c[5]*scale};
        }
        if (first) { coeff = target; return; }
        remaining = 96;
        for (size_t j=0; j<step.size(); ++j) step[j] = (target[j] - coeff[j]) / remaining;
    }

    void process(float* l, float* r, int n)
    {
        if (!remaining && previousGain == 0) return;
        auto filter = [this](float x, int ch)
        {
            const float y = x*coeff[0] + z1[ch];
            z1[ch] = x*coeff[1] + z2[ch] - y*coeff[3];
            z2[ch] = x*coeff[2] - y*coeff[4];
            return y;
        };
        for (int i=0; i<n; ++i)
        {
            if (remaining > 0)
            {
                for (size_t j=0; j<step.size(); ++j) coeff[j] += step[j];
                if (--remaining == 0)
                {
                    coeff = target;
                    if (previousGain == 0)
                    {
                        z1[0] = z1[1] = z2[0] = z2[1] = 0;
                        break;
                    }
                }
            }
            l[i] = filter(l[i],0);
            r[i] = filter(r[i],1);
        }
    }
};

class Insert final : public AudioProcessor, private VST3ClientExtensions
{
    const mutagen::grid::Clock* songClock = nullptr;
    SyncedModulation beatModulation;
    VST3ClientExtensions* getVST3ClientExtensions() override { return this; }
    int32_t queryIAudioProcessor(const Steinberg::TUID key, void** out) override
    {
        *out = nullptr;
        if (std::memcmp(key,mutagen::grid::id,sizeof(mutagen::grid::id))) return Steinberg::kNoInterface;
        *out = static_cast<mutagen::grid::Connection*>(new mutagen::grid::Endpoint(songClock));
        return Steinberg::kResultOk;
    }
    using Float = AudioParameterFloat;
    using Choice = AudioParameterChoice;
    using Integer = AudioParameterInt;
    const Effect effect;
    const String name;
    AudioParameterBool* bypass = nullptr;
    Float *input = nullptr, *output = nullptr, *mix = nullptr, *rate = nullptr, *spread = nullptr,
          *colour = nullptr, *depth = nullptr, *time = nullptr, *damping = nullptr,
          *threshold = nullptr, *ratio = nullptr, *attack = nullptr, *release = nullptr,
          *makeup = nullptr, *drive = nullptr, *tone = nullptr, *presence = nullptr, *floorGain = nullptr;
    Choice *clockMode = nullptr, *division = nullptr, *shape = nullptr, *model = nullptr, *eqMode = nullptr;
    Integer *bits = nullptr, *hold = nullptr;
    std::array<Float*,48> gain {};
    std::array<Float*,7> hz {}, q {}, onset {};
    std::array<PeakBand,7> attacks {};
    float fastEnergy = 0.f, slowEnergy = 0.f, transient = 0.f;
    float riseStep = 0.f, fallStep = 0.f, bodyStep = 0.f;
    std::array<PeakBand,48> bands {};
    Float *eqLowCut = nullptr, *eqHighCut = nullptr;
    ButterworthCut<2, true> rumble;
    ButterworthCut<4, false> treble;
    int activeBands = 0;
    struct Echo
    {
        Float *time = nullptr, *feedback = nullptr, *cutoff = nullptr, *fine = nullptr;
        Choice *division = nullptr, *filter = nullptr;
        std::vector<float> ring;
        int pos = 0;
        float low = 0;
        SmoothedValue<float> distance, astral;
        float early = 0, late = 0;
    };
    Echo echoes[2];
    Choice *delayPattern = nullptr, *delayTaps = nullptr;
    Float *delayCross = nullptr, *syncOffset = nullptr;
    SmoothedValue<float> repeatDistance, stagger, crossfeed;
    float repeatLow = 0;
    double sampleRateHz = 48000;
    float envelope = 0, lpf[2]{}, dc[2]{}, held[2]{};
    int holdRemaining = 0;
    double phase = 0;
    uint32_t noise = 1;
    Reverb reverb;
    Choice* circuit = nullptr;
    RackCircuit rack;
    DynamicsEngine dynamics;
    std::unique_ptr<GatedRoom> shortRoom;
    Float *preDelay = nullptr, *tailHold = nullptr, *lowCut = nullptr, *bloom = nullptr;
    dsp::Chorus<float> delays[2];
    dsp::Phaser<float> phases[2];
    AudioBuffer<float> wet;
    SmoothedValue<float> trim, level, blend, enabled;
    bool initialise = true;
    mutagen::analysis::InsertFeed monitor;
    std::unique_ptr<InsertPresets> presets;

    template<typename T> T* add(T* p) { addParameter(p); return p; }
    Float* knob(const String& id, const String& caption, float lo, float hi, float value)
    {
        // Converted additive delay mixes need their exact linear coefficients.
        // The convenience float constructor otherwise snaps to 0.01 units.
        if (effect == delay && (id == "FXMIX" || id == "OUTPUTGAIN"))
            return add(new Float(ParameterID(id,1), caption, NormalisableRange<float>(lo,hi,0.f), value,
                AudioParameterFloatAttributes().withStringFromValueFunction(
                    [](float v,int){return String(v,2);})));
        return add(new Float(ParameterID(id,1), caption, lo, hi, value));
    }
    Choice* menu(const String& id, const String& caption, const StringArray& options, int selected)
    {
        return add(new Choice(ParameterID(id,1), caption, options, selected));
    }
    bool isEq() const { return effect == graphic || effect == parametric; }

    void makeControls()
    {
        input = knob("INPUTGAIN","Input Gain",-24,24,0);
        output = knob("OUTPUTGAIN","Output Gain",-24,24,0);
        if (!isEq())
        {
            constexpr float defaults[] {.34f,.3f,.45f,.48f,.46f,.7f,.78f,1,1,.75f,1};
            mix = knob("FXMIX","FX Mix",0,1,effect == gatedRoom ? .33f : defaults[effect-delay]);
        }
        if (effect <= phaser || effect == gate)
        {
            constexpr int lengths[] {11,2,2,1,3};
            clockMode = menu("TIMEMODE","Timing Mode",{"Free","Sync"},0);
            division = menu("TIMEDIV","Timing Division",divisions(),effect == gate ? 14 : lengths[effect-delay]);
        }
        switch (effect)
        {
            case graphic:
                eqMode = menu("GRAPHICEQMODE","Graphic EQ Mode",{"3 Band","6 Band","12 Band","24 Band","48 Band"},2);
                for (int i=0; i<48; ++i)
                    gain[i] = knob("GRAPHICEQGAIN"+String(i+1),"Graphic EQ Gain "+String(i+1),-18,18,0);
                break;
            case parametric:
                eqMode = menu("PARAMETRICEQMODE","Parametric EQ Mode",{"3 Band","5 Band","7 Band"},1);
                for (int i=0; i<7; ++i)
                {
                    constexpr float freqs[] {90,220,600,1400,3200,7200,12000};
                    constexpr float widths[] {.7f,.85f,1.f,1.1f,1.f,.85f,.7f};
                    const String s(i+1);
                    gain[i] = knob("PARAMEQGAIN"+s,"Param EQ Gain "+s,-18,18,0);
                    hz[i] = add(new Float(ParameterID("PARAMEQFREQ"+s,1),"Param EQ Freq "+s,
                                          NormalisableRange<float>(20,20000,.01f,.28f),freqs[i]));
                    q[i] = knob("PARAMEQQ"+s,"Param EQ Q "+s,.3f,12,widths[i]);
                }
                break;
            case delay:
                for (int c=0; c<2; ++c)
                {
                    auto& e = echoes[c];
                    e.division = c ? menu("DELAYDIVRIGHT","Delay Right Division",divisions(),10) : division;
                    e.time = knob(c?"DELAYTIMERIGHT":"DELAYTIME",c?"Delay Right Time":"Delay Time",.05f,1.2f,c?.52f:.38f);
                    e.feedback = knob(c?"DELAYFEEDBACKRIGHT":"DELAYFEEDBACK",c?"Delay Right Feedback":"Delay Feedback",
                                      0,.92f,c?.36f:.42f);
                    e.filter = menu(c?"DELAYFILTERRIGHT":"DELAYFILTERLEFT",c?"Delay Right Filter":"Delay Left Filter",
                                    {"Off","LP","HP"},1);
                    e.cutoff = add(new Float(ParameterID(c?"DELAYCUTOFFRIGHT":"DELAYCUTOFFLEFT",1),
                                       c?"Delay Right Cutoff":"Delay Left Cutoff",
                                       NormalisableRange<float>(80,18000,.01f,.35f),c?6200.f:8500.f));
                }
                break;
            case gatedRoom:
                shortRoom = std::make_unique<GatedRoom>();
                threshold = knob("GATETHRESHOLD","Threshold",-72,-6,-23);
                tailHold = knob("GATEHOLD","Gate Hold",12,700,152);
                release = knob("GATERELEASE","Gate Release",4,450,73);
                preDelay = knob("GATEPRE","Pre Delay",0,100,7);
                bloom = knob("ROOMBLOOM","Room Bloom",0,1,.37f);
                time = knob("ROOMRT60","Room Decay",.09f,2,.68f);
                depth = knob("DIFFUSION","Diffusion",0,1,.74f);
                lowCut = knob("LOWCUT","Low Cut",20,650,97);
                damping = knob("REVERBDAMP","Reverb Damping",0,1,.20f);
                spread = knob("FXSPREAD","FX Spread",0,1,.71f);
                break;
            case room:
                time = knob("REVERBTIME","Reverb Time",.1f,1,.58f);
                damping = knob("REVERBDAMP","Reverb Damping",0,1,.34f);
                spread = knob("FXSPREAD","FX Spread",0,1,.62f);
                break;
            case chorus: case flanger: case phaser:
            {
                constexpr float speeds[] {.55f,.48f,.42f}, tones[] {.56f,.52f,.50f};
                constexpr float depths[] {.36f,.42f,.38f}, widths[] {.52f,.58f,.44f};
                rate = knob("FXRATE","FX Rate",.02f,12,speeds[effect-chorus]);
                colour = knob("FXCOLOUR","FX Colour",0,1,tones[effect-chorus]);
                depth = knob("FXINTENSITY","FX Intensity",0,1,depths[effect-chorus]);
                spread = knob("FXSPREAD","FX Spread",0,1,widths[effect-chorus]);
                break;
            }
            case compressor:
                threshold = knob("THRESHOLD","Threshold",-48,0,-20);
                ratio = knob("RATIO","Ratio",1,20,4);
                attack = knob("COMPATTACK","Comp Attack",.1f,200,18);
                release = knob("COMPRELEASE","Comp Release",5,500,140);
                makeup = knob("MAKEUPGAIN","Makeup Gain",0,24,2);
                break;
            case overdrive: case distortion: case amplifier:
                if (effect == amplifier)
                {
                    model = menu("AMPMODEL","Amp Model",{"Clean","Crunch","Stack","Bass"},1);
                    presence = knob("PRESENCE","Presence",0,1,.46f);
                }
                else spread = knob("FXSPREAD","FX Spread",0,1,effect == distortion ? .3f : .4f);
                shape = menu("SATURATIONTYPE","Saturation Type",{"Soft","Warm","Drive","Fold"},
                             effect == distortion ? 2 : effect == amplifier ? 1 : 0);
                drive = knob("DRIVE","Drive",0,1,effect == overdrive ? .38f : effect == distortion ? .58f : .42f);
                tone = knob("TONE","Tone",0,1,effect == overdrive ? .54f : effect == distortion ? .48f : .56f);
                break;
            case crusher:
                bits = add(new Integer(ParameterID("BITDEPTH",1),"Bit Depth",2,16,8));
                hold = add(new Integer(ParameterID("SAMPLEREDUCE",1),"Sample Reduce",1,32,6));
                break;
            case gate:
                rate = knob("RHYTHMGATE_RATE","Rhythm Gate Rate",.25f,32,8);
                depth = knob("RHYTHMGATE_DEPTH","Rhythm Gate Depth",0,1,.8f);
                floorGain = knob("GATEFLOOR","Gate Floor",0,1,.06f);
                spread = knob("FXSPREAD","FX Spread",0,1,.18f);
                shape = menu("LFO3SHAPE","LFO3 Shape",{"Sine","Triangle","Saw","Noise","Square"},4);
                break;
        }
        bypass = add(new AudioParameterBool(ParameterID("STUDIOBYPASS",1),"Studio Bypass",false));
        // Append new controls. Earlier sessions automate Gate Hold in ms,
        // with the existing parameter indices and the same default sound.
        if (effect == gatedRoom)
        {
            clockMode = menu("TIMEMODE","Timing Mode",{"Free","Sync"},0);
            division = menu("TIMEDIV","Timing Division",divisions(),14);
        }
        if (effect == delay)
        {
            delayPattern = menu("DELAYPATTERN","Delay Pattern",{"Dual","Staggered"},0);
            // Retain the original 10 ms control steps and saved values. A fine
            // offset spans the gap between adjacent steps on each channel.
            for (int c=0; c<2; ++c)
                echoes[c].fine = add(new Float(ParameterID(c?"DELAYFINERIGHT":"DELAYFINELEFT",1),
                    c?"Delay Right Fine":"Delay Left Fine", NormalisableRange<float>(-5.f,5.f,.01f),
                    0.f, AudioParameterFloatAttributes().withLabel("ms")));
            // Append a separate layout. Dual and Staggered keep their numeric values.
            delayTaps = menu("DELAYTAPS","Delay Taps",{"Classic","Astral"},0);
            delayCross = knob("DELAYCROSS","Delay Crossfeed",0.f,1.f,0.f);
            // Keep an intentional push or lag while changing tempo. Append
            // after existing controls so old automation retains its indices.
            syncOffset = add(new Float(ParameterID("DELAYSYNCOFFSET",1),"Delay Sync Offset",
                NormalisableRange<float>(-20.f,20.f,.01f),0.f,AudioParameterFloatAttributes().withLabel("ms")));
        }
        if (effect == compressor)
            circuit = menu("DYNMODEL","Dynamics Model",{"Classic","FET","Optical","Vari-Mu","RMS VCA",
                           "Bus VCA","Dual","Clean","Adaptive","Tilt VCA","Diode",
                           "Dist 3","3-band"},0);
        // Circuit is appended. Index 0 and sessions without this field always use Classic.
        if (effect == chorus)
            circuit = menu("FXCIRCUIT","FX Circuit",{"Classic","Stereo BBD","Pedal BBD","Ensemble"},0);
        if (effect == flanger)
            circuit = menu("FXCIRCUIT","FX Circuit",{"Classic","BBD","Digital"},0);
        if (effect == phaser)
            circuit = menu("FXCIRCUIT","FX Circuit",{"Classic","2-stage","4-stage","12-stage"},0);
        if (effect == room)
            circuit = menu("FXCIRCUIT","FX Circuit",{"Classic","Plate","Hall B","Room","Vocal"},0);
        // Append both parameters to preserve index-based automation in existing sessions.
        if (effect == parametric)
        {
            auto cut = [this](const String& id, const String& label, float lo, float hi, float skew, float off)
            {
                auto attrs = AudioParameterFloatAttributes()
                    .withStringFromValueFunction([off](float f, int)
                    {
                        return f == off ? String("Off") : String(f, f < 100.f ? 1 : 0) + " Hz";
                    })
                    .withValueFromStringFunction([off](const String& text)
                    {
                        if (text.trim().equalsIgnoreCase("off")) return off;
                        return text.getFloatValue() * (text.containsIgnoreCase("k") ? 1000.f : 1.f);
                    });
                return add(new Float(ParameterID(id,1), label, NormalisableRange<float>(lo,hi,.1f,skew), off, attrs));
            };
            eqLowCut = cut("PARAMEQLOWCUT","EQ Low Cut",10.f,2000.f,.38f,10.f);
            eqHighCut = cut("PARAMEQHIGHCUT","EQ High Cut",500.f,22000.f,.70f,22000.f);
            // Keep every existing index, including Studio Bypass and both cuts.
            for (int i=0; i<7; ++i)
            {
                const String s(i+1);
                onset[i] = knob("PARAMEQATTACK"+s,"Param EQ Attack "+s,-12,12,0);
            }
        }
    }

    void shapeAttack(float* l, float* r, int n, int count)
    {
        bool active = false;
        for (int j=0; j<count; ++j)
        {
            const float amount = onset[j]->get();
            attacks[j].retune(sampleRateHz,hz[j]->get(),q[j]->get(),amount);
            active |= amount != 0.f || attacks[j].remaining > 0;
        }

        // A single stereo detector keeps the attack in place on a panned
        // instrument. Filter the extra attack curve in parallel so that
        // coefficient changes only depend on parameter automation.
        auto* a = wet.getWritePointer(5);
        auto* b = wet.getWritePointer(6);
        if (active)
        {
            FloatVectorOperations::copy(a,l,n);
            FloatVectorOperations::copy(b,r,n);
            for (int j=0; j<count; ++j) attacks[j].process(a,b,n);
        }
        for (int i=0; i<n; ++i)
        {
            const float power = .5f * (l[i]*l[i]+r[i]*r[i]);
            fastEnergy += (power > fastEnergy ? riseStep : fallStep) * (power-fastEnergy);
            slowEnergy += bodyStep * (fastEnergy-slowEnergy);
            // Smooth the edge of a hit. A fixed floor keeps very quiet
            // tails and noise around digital silence from opening the gate.
            const auto gate = jlimit(0.f,1.f,(fastEnergy-1.55f*slowEnergy)/(.64f*fastEnergy+1.e-9f));
            transient += (gate > transient ? riseStep : fallStep) * (gate-transient);
            if (active && transient > 0.f)
            {
                l[i] += transient*(a[i]-l[i]);
                r[i] += transient*(b[i]-r[i]);
            }
        }
    }

    void equalise(float* l, float* r, int n)
    {
        const bool fixed = effect == graphic;
        if (!fixed)
        {
            const auto low = eqLowCut->get(), high = eqHighCut->get();
            rumble.process(l,r,n,low <= 10.f ? 0.f : low,sampleRateHz);
            treble.process(l,r,n,high >= 22000.f ? 0.f : high,sampleRateHz);
        }
        const int count = fixed ? 3 << eqMode->getIndex() : 3 + 2*eqMode->getIndex();
        if (count != activeBands)
        {
            activeBands = count;
            for (int i=count; i<48; ++i) bands[i] = {};
            for (int i=count; i<7; ++i) attacks[i] = {};
        }
        const auto ratioHz = fixed ? std::pow(400.,1./(count-1)) : 1.;
        const float width = fixed ? jlimit(.45f,8.f,float(std::sqrt(ratioHz)/(ratioHz-1))) : 1.f;
        double currentHz = 40.;
        for (int i=0; i<count; ++i)
        {
            const auto amount = gain[i]->get();
            bands[i].retune(sampleRateHz, fixed ? float(currentHz) : hz[i]->get(),
                            fixed ? width : q[i]->get(), amount);
            bands[i].process(l,r,n);
            currentHz *= ratioHz;
        }
        if (!fixed) shapeAttack(l,r,n,count);
    }

    double seconds(Choice* option, double bpm) const
    {
        return 60. * beats[option->getIndex()] / bpm;
    }
    float lowPass(float frequency) const
    {
        return 1.f - std::exp(-MathConstants<float>::twoPi * frequency / (float)sampleRateHz);
    }
    float tapTrim(const Echo& e,double bpm) const
    {
        return e.fine->get()+(bpm>0. ? syncOffset->get() : 0.f);
    }
    float echoDistance(const Echo& e, double bpm) const
    {
        double duration = bpm > 0 ? seconds(e.division,bpm) : e.time->get();
        duration += .001 * tapTrim(e,bpm);
        return jlimit(1.f,float(e.ring.size()-2),float(duration*sampleRateHz));
    }
    void echo(float* l,float* r,double bpm,int n,int offset,const mutagen::grid::Clock* map)
    {
        // Read both returns before writing either history. This also works
        // when a synced delay is shorter than a single host block.
        auto tap = [&](Echo& e,bool left)
        {
            const int size = (int)e.ring.size();
            const auto repeatGrid = left && delayPattern->getIndex()==1 ? beats[echoes[1].division->getIndex()] : 0.;
            RhythmicTap mainTap(map,beats[e.division->getIndex()],tapTrim(e,bpm),repeatGrid);
            RhythmicTap repeatTap(map,beats[echoes[1].division->getIndex()],tapTrim(echoes[1],bpm));
            const auto base=beats[e.division->getIndex()];
            const double lateRatio=left?4./3.:5./6.;
            RhythmicTap earlyTap(map,base/3.,tapTrim(e,bpm)/3.f);
            RhythmicTap lateTap(map,base*lateRatio,float(tapTrim(e,bpm)*lateRatio));
            const float target = echoDistance(e,bpm);
            const float mode = delayTaps->getIndex() ? 1.f : 0.f;
            if (initialise) e.astral.setCurrentAndTargetValue(mode);
            else e.astral.setTargetValue(mode);
            if (initialise) e.distance.setCurrentAndTargetValue(target);
            else e.distance.setTargetValue(target);
            const float feedback = e.feedback->get(), coef = lowPass(e.cutoff->get());
            const int filter = e.filter->getIndex();
            return [this,&e,size,map,offset,left,mainTap,repeatTap,earlyTap,lateTap,
                    lateRatio,filter,coef,feedback](float& channel,int i) mutable
            {
                auto read = [&](float delayInFrames)
                {
                    const float d=jlimit(1.f,float(size-2),delayInFrames);
                    const int whole = int(d);
                    int p = e.pos - whole;
                    if (p < 0) p += size;
                    return jmap(d - whole,e.ring[p],e.ring[p == 0 ? size-1 : p-1]);
                };
                auto filtered = [&](float delayed, float& low)
                {
                    low += coef * (delayed - low);
                    return filter == 1 ? low : filter == 2 ? delayed-low : delayed;
                };
                const float distance = e.distance.getNextValue();
                const float y = filtered(map ? mainTap.sample(offset+i,read) : read(distance), e.low);
                auto loop = y;
                if (left)
                {
                    // Staggered keeps the first tap at L, then repeats it every R.
                    // Read the left history at R for feedback before routing.
                    const auto repeat = filtered(map ? repeatTap.sample(offset+i,read) : read(repeatDistance.getNextValue()), repeatLow);
                    loop += stagger.getNextValue() * (repeat-y);
                }
                float wetSample = y;
                const auto amount = e.astral.getNextValue();
                if (amount > 0.f)
                {
                    // With dotted eighth / dotted quarter timing the quieter taps
                    // fall on sixteenths 1 and 4 (L), 2 and 5 (R), around 3 and 6.
                    const auto early = filtered(map ? earlyTap.sample(offset+i,read) : read(distance/3.f), e.early);
                    const auto late = filtered(map ? lateTap.sample(offset+i,read) : read(float(distance*lateRatio)), e.late);
                    wetSample += amount * (.21f*early + .12f*late - .23f*y);
                    // Saturate only the return. Unity small-signal slope preserves
                    // the feedback decay, while loud recirculating peaks round off.
                    loop += amount * (std::tanh(2.4f*loop)/2.4f - loop);
                }
                const float send=channel+loop*feedback;
                channel=wetSample;
                return send;
            };
        };
        auto left=tap(echoes[0],true),right=tap(echoes[1],false);
        for(int i=0;i<n;++i)
        {
            const float a=left(l[i],i),b=right(r[i],i);
            const float cross=crossfeed.getNextValue();
            // At full crossfeed each echo travels to the opposite speaker.
            // A convex sum keeps the feedback loop bounded at every setting.
            const auto pos=echoes[0].pos;
            echoes[0].ring[pos]=(1.f-cross)*a+cross*b;
            echoes[1].ring[pos]=(1.f-cross)*b+cross*a;
            echoes[0].pos=echoes[1].pos=pos+1==int(echoes[0].ring.size())?0:pos+1;
        }
    }
    void modulate(double period, int n)
    {
        const float speed = period > 0 ? jlimit(.02f,12.f,float(1./period)) : rate->get();
        const float toneValue = colour->get(), w = spread->get(), d = depth->get();
        dsp::AudioBlock<float> block(wet);
        for (int c=0; c<2; ++c)
        {
            auto mono = block.getSingleChannelBlock(c).getSubBlock(0,(size_t)n);
            dsp::ProcessContextReplacing<float> context(mono);
            if (effect == phaser)
            {
                auto& fx = phases[c];
                fx.setRate(period > 0 ? speed : speed*(c ? .75f+w*.05f : .72f));
                fx.setDepth(c ? .21f+d*.66f : .18f+d*.7f);
                fx.setCentreFrequency((180.f+toneValue*2400.f)*(c ? 1.04f+w*.08f : 1.f));
                fx.setFeedback(jlimit(-.55f,.78f,c ? w*.92f-.1f : w*.95f-.12f));
                fx.process(context);
            }
            else
            {
                auto& fx = delays[c];
                if (effect == chorus)
                {
                    fx.setRate(period > 0 || !c ? speed : speed*(1.02f+w*.06f));
                    fx.setDepth(c ? .20f+d*.68f : .18f+d*.72f);
                    fx.setCentreDelay((c ? 5.7f+w*1.8f : 5.f)+toneValue*12.f);
                    fx.setFeedback(c ? -.02f+w*.38f : -.04f+w*.4f);
                }
                else
                {
                    fx.setRate(period > 0 ? speed : speed*(c ? .58f+w*.08f : .55f));
                    fx.setDepth(c ? .25f+d*.7f : .22f+d*.74f);
                    fx.setCentreDelay(c ? .95f+toneValue*4.4f+w : .7f+toneValue*4.8f);
                    fx.setFeedback(c ? w*1.3f-.62f : w*1.35f-.65f);
                }
                fx.process(context);
            }
        }
    }
    // One detector for the stereo pair avoids image shifts on asymmetric hits.
    void compress(float* l, float* r, int n)
    {
        if (rack.mode != 0)
        {
            dynamics.process(l,r,n,rack.mode,float(sampleRateHz),threshold->get(),ratio->get(),
                             attack->get(),release->get(),makeup->get());
            if (monitor.watching.load(std::memory_order_relaxed))
                monitor.reduction.store(dynamics.reduction,std::memory_order_relaxed);
            return;
        }
        const float thresholdGain = Decibels::decibelsToGain(threshold->get());
        const float power = 1.f/ratio->get() - 1.f;
        const float trimGain = Decibels::decibelsToGain(makeup->get());
        const auto coefficient = [this](float ms)
        {
            return 1.f - std::exp(-1000.f / (ms*(float)sampleRateHz));
        };
        const auto a = coefficient(attack->get()), b = coefficient(release->get());
        for (int i=0; i<n; ++i)
        {
            const auto x = jmax(std::abs(l[i]),std::abs(r[i]));
            envelope += (x - envelope) * (x > envelope ? a : b);
            const float multiplier = trimGain*(envelope > thresholdGain ? std::pow(envelope/thresholdGain,power) : 1.f);
            l[i] *= multiplier;
            r[i] *= multiplier;
        }
        if (monitor.watching.load(std::memory_order_relaxed))
            monitor.reduction.store(envelope>thresholdGain ? -power*Decibels::gainToDecibels(envelope/thresholdGain) : 0.f,
                                    std::memory_order_relaxed);
    }
    void colourSignal(float* l, float* r, int n)
    {
        const int style = shape->getIndex(), amp = model ? model->getIndex() : 0;
        const float intensity = drive->get();
        const float warmth = tone->get();
        const float preamp = effect == amplifier ?
            (amp==0 ? 1.2f : amp==1 ? 3.f : amp==2 ? 8.f : 2.f) * (1.f+4.f*intensity)
            : effect == distortion ? 4.f+28.f*intensity : 1.4f+14.f*intensity;
        const float toneCoef = lowPass(850.f + 8150.f*warmth);
        const float dcCoef = lowPass(effect == amplifier && amp!=3 ? 65.f : 18.f);
        const float width = spread != nullptr ? spread->get()*.7f-.35f : 0.f;
        const float air = presence ? presence->get()*.86f : 0.f;
        const auto saturate = [style](float v)
        {
            switch (style)
            {
                case 0: return std::tanh(v);
                case 1: return v/(1.f+std::abs(v));
                case 2: return jlimit(-1.f,1.f,v);
                default: return std::sin(v);
            }
        };
        const float normalise = 1.f/std::sqrt(preamp);
        for (int c=0; c<2; ++c)
        {
            auto* x = c == 0 ? l : r;
            const float bias = c == 0 ? width : -width;
            const float zero = saturate(bias);
            for (int i=0; i<n; ++i)
            {
                const auto y = (saturate(x[i]*preamp + bias)-zero)*normalise;
                dc[c] += dcCoef*(y - dc[c]);
                const auto clean = y - dc[c];
                lpf[c] += toneCoef*(clean - lpf[c]);
                x[i] = jmap(air,lpf[c],clean);
            }
        }
    }
    void rhythm(float* l, float* r, int n, double period, double ppq,
                const mutagen::grid::Clock* map, int offsetInBlock)
    {
        const auto speed = period > 0 ? 1./period : rate->get();
        if (period > 0 && std::isfinite(ppq))
        {
            const auto cycles = ppq / beats[division->getIndex()];
            phase = cycles - std::floor(cycles);
        }
        const auto offset = spread->get()*.35, step = speed/sampleRateHz;
        const auto range = depth->get()*(1.f-floorGain->get());
        const int mode = shape->getIndex();
        const auto wave = [this, mode](double p)
        {
            if (p >= 1.) p -= 1.;
            switch (mode)
            {
                case 0: return .5f + .5f*std::sin((float)p*MathConstants<float>::twoPi);
                case 1: return 1.f-std::abs(2.f*float(p)-1.f);
                case 2: return float(p);
                case 3: return float(noise>>8)*(1.f/16777216.f);
                default: return float(p < .5);
            }
        };
        const auto smooth = lowPass(420.f);
        const auto length = beats[division->getIndex()];
        for (int i=0; i<n; ++i)
        {
            if (map)
            {
                double cycles = map->beatAt(offsetInBlock+i)/length;
                // Boundary samples are rounded to the same nearest frame as MIDI events.
                const auto next = std::ceil(cycles);
                if (next-cycles<1.e-3 && map->sampleAt(next*length)<=map->frame+offsetInBlock+i+.5)
                    cycles=next;
                phase = cycles-std::floor(cycles);
                if (mode==3)
                {
                    auto cycle=uint32_t(std::max(0.,std::floor(cycles)));
                    cycle^=cycle>>16;cycle*=0x7feb352du;cycle^=cycle>>15;
                    noise=cycle*0x846ca68bu+1013904223u;
                }
            }
            for (int c=0; c<2; ++c)
            {
                const float amp = 1.f-range*(1.f-wave(phase+c*offset));
                lpf[c] += smooth*(amp - lpf[c]);
                (c ? r : l)[i] *= lpf[c];
            }
            phase += step;
            if (phase >= 1.)
            {
                phase -= 1.;
                noise = noise*1664525u+1013904223u;
            }
        }
    }


    void run(AudioBuffer<float>& buffer, bool off)
    {
        const ScopedNoDenormals guard;
        if (buffer.getNumChannels() < 2 || wet.getNumSamples() == 0 || buffer.getNumSamples() == 0) return;
        const auto set = [this](SmoothedValue<float>& param, float v)
        {
            if (initialise) param.setCurrentAndTargetValue(v);
            else param.setTargetValue(v);
        };
        set(trim, Decibels::decibelsToGain(input->get()));
        set(level, Decibels::decibelsToGain(output->get()));
        set(blend, mix ? mix->get() : 1.f);
        set(enabled, off ? 0.f : 1.f);
        double bpm = 0, ppq = std::numeric_limits<double>::quiet_NaN(), period = 0;
        if (clockMode && clockMode->getIndex() != 0)
        {
            bpm = 120;
            if (auto* head = getPlayHead())
                if (const auto pos = head->getPosition())
                {
                    if (auto value = pos->getBpm(); value && std::isfinite(*value))
                        bpm = jlimit(20.,320.,*value);
                    if (auto value = pos->getPpqPosition(); value && pos->getIsPlaying()) ppq = *value;
                }
            period = seconds(division,bpm);
        }
        const auto* grid = bpm>0. && songClock && songClock->playing ? songClock : nullptr;
        const auto* curved = grid && grid->curved ? grid : nullptr;
        int count = 0;
        for (int pos=0; pos<buffer.getNumSamples(); pos+=count)
        {
            count = jmin(wet.getNumSamples(),buffer.getNumSamples()-pos);
            if (curved)
            {
                const auto length = beats[division->getIndex()];
                const auto here = curved->beatAt(pos+.5);
                period = curved->duration(here,length);
                // Split at the actual grid boundary, independent of host buffer size.
                if (effect==room)
                {
                    const auto end = (std::floor(here/length+1.e-10)+1.)*length;
                    count = jlimit(1,count,roundToInt(curved->sampleAt(end)-curved->frame-pos));
                }
            }
            auto* left = buffer.getWritePointer(0,pos);
            auto* right = buffer.getWritePointer(1,pos);
            auto* l = wet.getWritePointer(0);
            auto* r = wet.getWritePointer(1);
            auto* trimCurve = wet.getWritePointer(2);
            const bool watching = monitor.watching.load(std::memory_order_relaxed);
            if (watching)
            {
                wet.copyFrom(3,0,left,count);
                wet.copyFrom(4,0,right,count);
            }
            for (int i=0; i<count; ++i)
            {
                const float scale = trimCurve[i] = trim.getNextValue();
                l[i] = left[i]*scale;
                r[i] = right[i]*scale;
            }
            if (circuit && rack.select(circuit->getIndex(),initialise))
            {
                if (effect == compressor) { dynamics = {}; envelope = 0; }
                if (effect == room) reverb.reset();
                if (effect == chorus || effect == flanger) for (auto& d : delays) d.reset();
                if (effect == phaser) for (auto& p : phases) p.reset();
            }
            switch (effect)
            {
                case graphic: case parametric:
                    equalise(l,r,count);
                    break;
                case delay:
                    set(repeatDistance, echoDistance(echoes[1],bpm));
                    set(stagger, delayPattern->getIndex() == 1 ? 1.f : 0.f);
                    set(crossfeed,delayCross->get());
                    echo(l,r,bpm,count,pos,curved);
                    break;
                case room:
                {
                    if (rack.mode != 0)
                    {
                        const float seconds = period > 0 ? float(jlimit(.08,8.,period))
                                                        : mutagenFX::decaySeconds(time->get());
                        rack.processRoom(l,r,count,seconds,damping->get(),spread->get());
                        break;
                    }
                    Reverb::Parameters params;
                    params.roomSize = period > 0 ? float(.08+.92*std::log(jlimit(.08,8.,period)/.08)/std::log(100.))
                                                 : time->get();
                    params.damping = damping->get();
                    params.wetLevel = 1; params.dryLevel = 0;
                    params.width = .35f+spread->get()*.65f;
                    reverb.setParameters(params);
                    reverb.processStereo(l,r,count);
                    break;
                }
                case chorus: case flanger: case phaser:
                    if (rack.mode == 0)
                    {
                        if (grid)
                            beatModulation.render(wet,effect,*grid,beats[division->getIndex()],pos,count,
                                                  colour->get(),spread->get(),depth->get(),phase);
                        else modulate(period,count);
                    }
                    else
                    {
                        const float hz = period > 0 ? jlimit(.02f,12.f,float(1./period)) : rate->get();
                        rack.processMotion(effect,l,r,count,hz,colour->get(),depth->get(),spread->get(),
                                           grid, grid ? beats[division->getIndex()] : 1., pos);
                    }
                    break;
                case compressor: compress(l,r,count); break;
                case distortion: case overdrive: case amplifier: colourSignal(l,r,count); break;
                case crusher:
                {
                    const auto steps = float(1 << (bits->get()-1));
                    const auto samples = hold->get();
                    for (int i=0; i<count; ++i)
                    {
                        if (holdRemaining <= 0)
                        {
                            held[0] = std::round(l[i]*steps)/steps;
                            held[1] = std::round(r[i]*steps)/steps;
                            holdRemaining = samples;
                        }
                        l[i] = held[0]; r[i] = held[1];
                        --holdRemaining;
                    }
                    break;
                }
                case gate: rhythm(l,r,count,period,ppq+pos*bpm/(60.*sampleRateHz),grid,pos); break;
                case gatedRoom:
                    shortRoom->render(l,r,count,{threshold->get(),period>0 ? float(period*1000.) : tailHold->get(),release->get(),
                        preDelay->get(),bloom->get(),time->get(),depth->get(),lowCut->get(),
                        damping->get(),spread->get(),curved,beats[division->getIndex()],pos});
                    break;
            }
            for (int i=0; i<count; ++i)
            {
                const float amount = blend.getNextValue() * (circuit ? rack.crossfade.getNextValue() : 1.f);
                const float out = level.getNextValue(), on = enabled.getNextValue();
                const float wetGain = on*out*amount;
                const float dryGain = 1.f-on + on*out*trimCurve[i]*(1.f-amount);
                left[i] = left[i]*dryGain + l[i]*wetGain;
                right[i] = right[i]*dryGain + r[i]*wetGain;
            }
            if (watching)
            {
                if (bpm>0.) monitor.tempo.store((float)bpm,std::memory_order_relaxed);
                monitor.songSync.store(grid!=nullptr,std::memory_order_relaxed);
                if (grid)
                {
                    const auto here=grid->beatAt(pos);
                    monitor.seconds[0].store(float(period),std::memory_order_relaxed);
                    if (effect==delay)
                        monitor.seconds[1].store(float(grid->duration(here,beats[echoes[1].division->getIndex()])),
                                                 std::memory_order_relaxed);
                }
                monitor.phase.store((float)phase,std::memory_order_relaxed);
                monitor.send(wet.getReadPointer(3),wet.getReadPointer(4),left,right,count);
            }
            initialise = false;
        }
    }
public:
    Insert(Effect type, const char* product)
        : AudioProcessor(BusesProperties().withInput("Input", AudioChannelSet::stereo(), true)
                                          .withOutput("Output", AudioChannelSet::stereo(), true)),
          effect(type), name(product)
    {
        makeControls();
        presets = std::make_unique<InsertPresets>(*this,effect);
    }

    const String getName() const override { return name; }
    bool acceptsMidi() const override { return false; }
    bool producesMidi() const override { return false; }
    bool isMidiEffect() const override { return false; }
    double getTailLengthSeconds() const override
    {
        if (effect == room || effect == delay) return 12.;
        if (effect == gatedRoom) return 1.25;
        return (effect >= chorus && effect <= phaser) ? 1. : .1;
    }
    int getNumPrograms() override { return (int)presets->factory.size(); }
    int getCurrentProgram() override { return presets->program.load(); }
    void setCurrentProgram(int n) override
    {
        if (isPositiveAndBelow(n,getNumPrograms())) presets->apply(presets->factory[(size_t)n],n,false);
    }
    const String getProgramName(int n) override
    {
        return isPositiveAndBelow(n,getNumPrograms()) ? presets->factory[(size_t)n].title : String();
    }
    void changeProgramName(int,const String&) override {}
    AudioProcessorParameter* getBypassParameter() const override { return bypass; }
    bool isBusesLayoutSupported(const BusesLayout& layout) const override
    {
        return layout.getMainInputChannelSet() == AudioChannelSet::stereo()
            && layout.getMainOutputChannelSet() == AudioChannelSet::stereo();
    }
    void prepareToPlay(double sampleRate, int blockSize) override
    {
        sampleRateHz = jmax(1.,sampleRate);
        const int frames = jmax(64,blockSize);
        wet.setSize(effect == parametric ? 7 : 5,frames);
        const auto filterStep = [this](double seconds) {return float(-std::expm1(-1./(seconds*sampleRateHz)));};
        riseStep = filterStep(.0008);
        fallStep = filterStep(.009);
        bodyStep = filterStep(.047);
        const dsp::ProcessSpec spec { sampleRateHz, (uint32_t)frames, 1 };
        if (effect == room) reverb.setSampleRate(sampleRateHz);
        if (circuit) rack.prepare(effect,sampleRateHz);
        if (shortRoom) shortRoom->prepare(sampleRateHz);
        if (effect == delay)
        {
            repeatDistance.reset(sampleRateHz,.025);
            stagger.reset(sampleRateHz,.01);
            crossfeed.reset(sampleRateHz,.012);
            for (auto& e : echoes)
            {
                // 2/1 at 20 BPM is 24 seconds. Allocate it once, never in processBlock.
                e.ring.resize(size_t(26*sampleRateHz)+4);
                e.distance.reset(sampleRateHz,.025);
                e.astral.reset(sampleRateHz,.018);
            }
        }
        if (effect == chorus || effect == flanger)
            for (auto& d : delays) d.prepare(spec);
        if (effect == phaser)
            for (auto& p : phases) p.prepare(spec);
        if (effect == chorus || effect == flanger || effect == phaser)
            beatModulation.prepare(sampleRateHz,effect == phaser);
        monitor.sampleRate.store((int)sampleRateHz,std::memory_order_relaxed);
        for (auto* control : {&trim,&level,&blend,&enabled}) control->reset(sampleRateHz,.003);
        reset();
    }
    void releaseResources() override {}
    void reset() override
    {
        initialise = true;
        phase = 0; noise = 1; envelope = 0; holdRemaining = 0; repeatLow = 0;
        for (int c=0; c<2; ++c) held[c] = lpf[c] = dc[c] = 0;
        activeBands = 0;
        if (isEq()) for (auto& band : bands) band = {};
        if (effect == parametric)
        {
            rumble.reset();
            treble.reset();
            fastEnergy = slowEnergy = transient = 0.f;
            attacks = {};
        }
        if (effect == room) reverb.reset();
        if (circuit) rack.reset();
        dynamics = {};
        if (shortRoom) shortRoom->reset();
        if (effect == delay)
            for (auto& e : echoes)
            {
                e.pos = 0; e.low = e.early = e.late = 0;
                std::fill(e.ring.begin(),e.ring.end(),0.f);
            }
        if (effect == chorus || effect == flanger) for (auto& d : delays) d.reset();
        if (effect == phaser) for (auto& p : phases) p.reset();
        beatModulation.reset();
        monitor.songSync.store(false,std::memory_order_relaxed);
    }
    void processBlock(AudioBuffer<float>& buffer, MidiBuffer&) override { run(buffer,bypass->get()); }
    void processBlockBypassed(AudioBuffer<float>& buffer, MidiBuffer&) override { run(buffer,true); }
    // Keep the original APVTS XML schema. Unrelated legacy instrument values
    // are ignored, and neither path runs on the realtime render thread.
    void getStateInformation(MemoryBlock& dest) override
    {
        XmlElement xml("PARAMETERS");
        xml.setAttribute("program",getCurrentProgram());
        for (auto* item : getParameters())
        {
            auto* p = static_cast<RangedAudioParameter*>(item);
            auto* child = xml.createNewChildElement("PARAM");
            child->setAttribute("id",p->paramID);
            child->setAttribute("value",p->convertFrom0to1(p->getValue()));
        }
        copyXmlToBinary(xml,dest);
    }
    void setStateInformation(const void* bytes, int size) override
    {
        auto root = getXmlFromBinary(bytes,size);
        if (!root || !root->hasTagName("PARAMETERS")) return;
        presets->program.store(jlimit(0,getNumPrograms()-1,root->getIntAttribute("program",0)));
        // Old states lack the cut parameters. Recall them with transparent edges
        // even if this instance was previously used with an active cut.
        bool sawCircuit = false;
        std::array<bool,7> sawAttack {};
        bool sawLow = false, sawHigh = false, sawPattern = false, sawTaps = false, sawCross = false, sawLeft = false, sawRight = false;
        bool sawClock = false, sawDivision = false, sawSyncOffset = false;
        for (auto* child : root->getChildWithTagNameIterator("PARAM"))
        {
            const auto id = child->getStringAttribute("id");
            const auto value = (float)child->getDoubleAttribute("value",std::numeric_limits<double>::quiet_NaN());
            if (!std::isfinite(value)) continue;
            for (auto* item : getParameters())
            {
                auto* p = static_cast<RangedAudioParameter*>(item);
                if (id == p->paramID)
                {
                    if (p == circuit) sawCircuit = true;
                    if (p == eqLowCut) sawLow = true;
                    if (p == eqHighCut) sawHigh = true;
                    if (eqLowCut)
                        for (size_t j=0; j<onset.size(); ++j)
                            if (p == onset[j]) sawAttack[j] = true;
                    if (p == clockMode) sawClock = true;
                    if (p == division) sawDivision = true;
                    if (p == delayPattern) sawPattern = true;
                    if (p == delayTaps) sawTaps = true;
                    if (p == delayCross) sawCross = true;
                    if (p == syncOffset) sawSyncOffset = true;
                    if (p == echoes[0].fine) sawLeft = true;
                    if (p == echoes[1].fine) sawRight = true;
                    p->setValueNotifyingHost(jlimit(0.f,1.f,p->convertTo0to1(value)));
                    break;
                }
            }
        }
        if (circuit && !sawCircuit) circuit->setValueNotifyingHost(0.f);
        if (eqLowCut && !sawLow) eqLowCut->setValueNotifyingHost(0.f);
        if (eqHighCut && !sawHigh) eqHighCut->setValueNotifyingHost(1.f);
        if (eqLowCut)
            for (size_t j=0; j<onset.size(); ++j)
                if (!sawAttack[j]) onset[j]->setValueNotifyingHost(.5f);
        if (delayCross && !sawCross) delayCross->setValueNotifyingHost(0.f);
        if (syncOffset && !sawSyncOffset) syncOffset->setValueNotifyingHost(.5f);
        if (delayTaps && !sawTaps) delayTaps->setValueNotifyingHost(0.f);
        if (delayPattern && !sawPattern) delayPattern->setValueNotifyingHost(0.f);
        if (delayPattern && !sawLeft) echoes[0].fine->setValueNotifyingHost(.5f);
        if (delayPattern && !sawRight) echoes[1].fine->setValueNotifyingHost(.5f);
        if (effect == gatedRoom && !sawClock) clockMode->setValueNotifyingHost(0.f);
        if (effect == gatedRoom && !sawDivision) division->setValueNotifyingHost(division->convertTo0to1(14.f));
    }

    struct Editor final : AudioProcessorEditor
    {
        mutagenConsole::Feel surface;
        std::unique_ptr<EffectsView> controls;
        PresetSelector selector;
        EffectVisualiser graph;
        explicit Editor(Insert& fx) : AudioProcessorEditor(fx), controls(EffectsView::forInsert(fx)),
                                      selector(*fx.presets),graph(fx,*fx.presets,fx.effect,fx.monitor)
        {
            jassert(controls);
            setLookAndFeel(&surface);
            addAndMakeVisible(*controls);
            addAndMakeVisible(graph);
            addAndMakeVisible(selector);
            setSize(controls->getWidth(),controls->getHeight()+(fx.isEq()?244:224));
        }
        ~Editor() override { setLookAndFeel(nullptr); }
        void resized() override
        {
            auto area = getLocalBounds();
            graph.setBounds(area.removeFromBottom(graph.preferredHeight()));
            controls->setBounds(area);
            selector.setBounds(getWidth()-454,12,338,30);
        }
    };
    bool hasEditor() const override { return true; }
    AudioProcessorEditor* createEditor() override { return new Editor(*this); }
};
}

juce::AudioProcessor* createStudioEffect(int flavor, const char* name)
{
    return new Insert(static_cast<Effect>(flavor),name);
}
