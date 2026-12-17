#pragma once

// Six-string performance model for AI Clean Guitar. Optional embedded
// strings follow the same fretting, vibrato, pedal and release envelopes.
#include "Recital.h"
#include "HarmonicEQ.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace mutagen::guitar
{
enum Profile { original, electric, nylon, stack, rhythm, lead, profileCount };
enum Gesture { automatic, down, up, hammer, pull, slide, harmonic, dead, gestureCount };
inline constexpr const char* profiles[] {"Original", "Studio electric", "Nylon strings",
                                          "Arena stack", "Tight rhythm", "Singing lead"};
inline constexpr const char* gestures[] {"Auto", "Downstroke", "Upstroke", "Hammer-on", "Pull-off",
                                         "Slide", "Harmonic", "Dead note"};
inline constexpr int openNote[] {40,45,50,55,59,64};
constexpr float pi=3.141592653589793f;
constexpr float twoPi=2*pi;

struct Touch
{
    int profile=original, gesture=automatic;
    float variation=.64f, legato=.62f, slideMs=76.f, cabinet=.88f, strumMs=5.6f;
    float point=.25f, hard=.64f, mute=0, wear=.22f, sustain=.78f, release=.3f, fret=.21f;
    float width=.26f, bridge=.67f, tone=.7f, body=.46f, drive=.23f;
    const recital::Bank* bank=nullptr;
    int recording=0;
    float recordedMix=1;
};

inline float unit(float x) noexcept { return std::clamp(x,0.f,1.f); }
inline float gain60(float t, float sr) noexcept { return std::exp(-6.9077553f/(t*sr)); }
inline float pole(float hz,float sr) noexcept { return -std::expm1(-twoPi*hz/sr); }

struct Model
{
    float riseMs, decay, pickNoise, softness, pitchDrop, stiffness, drag, vibrato;
};
// Different sets of measured attacks, held-note slopes and spectral
// envelopes. The clean and nylon profiles preserve a short hand impact,
// while the three driven profiles retain energy on sustained notes.
inline constexpr Model voices[] {
    {}, {3.5f,1.f,.79f,.16f,1.f,1.f,.48f,.65f}, {2.8f,.73f,.63f,.73f,.71f,.36f,.33f,.52f},
    {5.2f,1.42f,.91f,.04f,1.14f,.98f,.92f,.94f},
    {1.95f,.81f,1.22f,.10f,1.45f,1.13f,.76f,.45f},
    {6.3f,1.62f,.54f,.22f,.8f,.94f,1.11f,1.35f}
};

struct String
{
    // Modes rotate at the harmonics of the fretted string. Each has its own
    // damping and stiffness. The second polarisation beats against the first.
    struct Mode { float x=0,y=0,c=0,s=0,loss=0,stretch=0; };
    static constexpr int partials=30, twins=6;
    std::array<Mode,partials+twins> modes{};
    int note=-1, channel=0, course=0, gesture=down, nModes=0;
    bool pedal=false, held=false;
    int age=0, released=0, slideFrames=0, tick=0, wait=0;
    uint64_t onset=0;
    uint32_t state=1;
    float rate=48000, amp=0, envelope=0, rise=0, damp=0, endDamp=0;
    float velocity=0, mute=0, initialCents=0, drift=0, driftRate=0, vibratoBias=0;
    float fromPitch=0, basePitch=0, travel=0, fretLift=0, fretClick=0;
    float low=0, rasp=0, hiss=0, rub=0, rubLoss=0, scrape=0, scrapeLoss=0;
    float thump=0,thumpDecay=0,thumpX=0,thumpY=0,thumpC=0,thumpS=0;
    float colour=0, lowColour=0, releaseTexture=0, previous=0, carry=0;
    float touchEnergy=0;
    float left=0,right=0,brightness=0,shake=0,strike=0,pickLoss=0;
    float bridge=0, lastWire=0, buzz=0, buzzLoss=0, wirePole=0;
    float fretOsc=0,fretSpeed=0,scratchMod=0,scratchTime=0;
    float pitchHand=0, pitchSpeed=0, pitchRamp=0, pitchShift=0;
    recital::Voice recording;
    harmonic::Voice equalizer;
    float recordedHz=440, recordedDamp=1, recordedLevel=1;
    int source=0;

    // A second, travelling wave carries the part of the pick attack
    // that is not periodic. Each reflection passes under the pickup,
    // loses high frequencies and dissipates at the bridge.
    static constexpr int wireSize=4096,wireMask=wireSize-1;
    std::array<float,wireSize> wire{};
    int written=0,fill=0;
    float loop=0, period=0, lag=0, loopLoss=0, fall=0;
    float strikeAt=0, mixWire=0, looping=0, excitation=0, readAt=0;
    float readWire(float d) const noexcept
    {
        const int j=(int)d;
        if(j>=written)return 0;
        const float a=wire[(written-j)&wireMask];
        const float b=j+1<written?wire[(written-j-1)&wireMask]:0;
        return a+(d-j)*(b-a);
    }

    float noise() noexcept
    {
        state^=state<<13; state^=state>>17; state^=state<<5;
        return float(state>>8)*(1.f/8388608.f)-1.f;
    }
    void stop(float speed=1.f) noexcept
    {
        if(note<0 || (!held && speed==1.f))return;
        if(wait>0){clear();return;}
        if(held)
        {
            released=0;
            fretLift=releaseTexture*(.5f+.5f*noise());
        }
        held=pedal=false;
        endDamp=speed==1.f?damp:gain60(speed,rate);
    }
    void clear() noexcept { note=-1;held=pedal=false;previous=0;wait=0;touchEnergy=0; }
    void tune(float pitch) noexcept
    {
        const float fundamental=std::min(.45f*rate,440.f*std::exp2((pitch-69.f)/12.f));
        recordedHz=fundamental;
        const float theta=twoPi*fundamental/rate;
        // Subtract the group delay of the bridge low-pass from the
        // round trip, so the short wave and the modes agree in pitch.
        period=std::clamp(rate/fundamental-lag/(1.f-lag),2.f,float(wireSize-3));
        const float ct=std::cos(theta),st=std::sin(theta);
        float c=1.f,s=0.f;
        for(int k=0;k<nModes;++k)
        {
            const float x=c*ct-s*st;
            s=c*st+s*ct;c=x;
            auto rotate=[&](Mode& m)
            {
                // Small-angle correction accounts for stiffness and beating.
                const float a=std::min(.08f,m.stretch*theta);
                const float q=1.f-a*a*(.5f+.1251f*a*a);
                const float radius=theta*float(k+1)>.966f*pi?.896f:std::min(.999998f,m.loss);
                m.c=radius*(c*q-s*a);m.s=radius*(s*q+c*a);
            };
            rotate(modes[k]);
            if(k<twins)rotate(modes[partials+k]);
        }
    }

    void excite(int next,int ch,int string,int move,float force,float sr,const Touch& p,
                uint32_t order,bool connected,float bend) noexcept
    {
        const auto model=voices[p.profile];
        const auto oldPitch=basePitch;
        const int oldCount=nModes;
        state=((p.variation>0?order:1U)*2654435761U)^((next+1)*6719U)^((string+1)*7247U);
        if(!state)state=77;
        const float feel=p.variation;
        const float direction=move==up?-1.f:1.f;
        const bool ghost=move==dead;
        const bool nylonString=p.profile==nylon;
        velocity=unit(force*(1.f+feel*(.05f*noise()+(direction<0?-.026f:.014f))));
        const float squeeze=unit(p.mute+feel*.04f*noise());
        mute=ghost?.995f:(p.profile==rhythm?squeeze*.78f+.22f:squeeze);
        const float hardness=unit(p.hard*.56f+.44f*velocity+(.097f*direction+.09f*noise())*feel);
        const float attack=unit(hardness-.38f*model.softness);
        const float stretch=std::exp2(float(next-openNote[string])/12.f);
        const float pick=std::clamp((.066f+.392f*p.point+feel*(.028f*noise()+direction*.012f))*
                                    (1.f+.12f*(stretch-1.f)),.043f,.48f);
        const float clip=1.f-.91f*mute;
        const float t60=ghost?.069f:.105f+model.decay*(.68f+11.1f*p.sustain)*clip*clip*(.24f+.76f*clip)*(1.f+feel*.084f*noise());
        const float rel=.024f+.184f*p.release+.89f*p.release*p.release;
        damp=gain60(ghost?.036f:rel*(1.f-.22f*mute),sr);
        endDamp=damp;
        rate=sr;course=string;channel=ch;gesture=move;
        if(!connected)equalizer.start();
        fromPitch=connected?oldPitch:float(next);
        basePitch=fromPitch;
        travel=connected?float(next)-fromPitch:0;
        slideFrames=connected?std::max(2,int(sr*.001f*(move==slide?p.slideMs:
                         (move==hammer?6.4f:10.5f)*(1.f+.18f*feel*noise())))):0;
        driftRate=2.f*pi*(1.43f+.41f*noise())/sr;
        drift=feel*(1.49f*noise()+.34f*(float(string)-2.5f));
        initialCents=model.pitchDrop*(2.5f+15.f*velocity*velocity+7.f*mute)*(1.f+.31f*feel*noise())*
                       (connected?(move==pull?-.3f:.23f):1.f);
        vibratoBias=(connected?vibratoBias:pi*noise()*feel);
        shake=1.f+feel*(model.vibrato-1.f+.16f*noise());
        const float pos=p.width*.147f*(float(string)-2.5f);
        left=std::sqrt(1.f-pos);right=std::sqrt(1.f+pos);
        // Preserve the old oscillator state on fretting changes. Re-excite a
        // small part of the wave near the new fret, without another pick.
        const float fraction=!connected?0.f:move==slide?.946f:move==pull?.78f:.76f;
        const float newAmp=(.08f+.28f*velocity)*std::sqrt(velocity);
        amp=connected?(.68f*amp+.32f*newAmp):newAmp;
        // A slide or hammer-on should move the playing string, without
        // introducing another pick. Harmonics and dead strokes are modelled.
        const int wanted=(p.bank && !ghost && move!=harmonic)?p.recording:0;
        if(!connected || source!=wanted)
        {
            source=wanted;
            if(source)recording.start(*p.bank,source,next,velocity,p.recordedMix,sr);
            else recording.enabled=false;
            recordedLevel=2.8f;
        }
        recordedDamp=gain60(t60*2.f,sr);
        const float pitchMax=std::max(float(next),fromPitch)+std::abs(bend)*.01f+.16f;
        const float maxHz=440.f*std::exp2((pitchMax-69.f)/12.f);
        nModes=std::clamp(int(.478f*sr/maxHz),1,partials);
        std::array<float,partials> power{};
        float energy=.00001f;
        const float bridgeTap=std::clamp(.046f*stretch,.034f,.185f);
        const float neckTap=std::clamp(.147f*stretch,.08f,.46f);
        const float pickup=nylonString?.24f*p.bridge:p.bridge;
        const float slope=.585f+.37f*(1.f-attack)+.37f*p.wear+.13f*model.softness;
        const float stiffness=.000011f*model.stiffness*(1.f+.51f*(5-string))*(1.f+.18f*noise()*feel);
        const float chorus=(.00113f+.00067f*noise()*feel)*(.51f+feel*.94f);
        // A wound string usually makes more intermittent contact with
        // the frets at the start of a loud low note.
        const float wound=1.f-float(string)*.153f;
        buzz=p.fret*wound*(.49f+velocity*velocity)*(.56f+hardness)*(connected?.46f:.83f);
        buzzLoss=std::exp(-1.f/(sr*(.044f+.073f*wound)));
        wirePole=pole(2800.f+1730.f*attack,sr);
        if(!connected)bridge=lastWire=0;
        fretOsc=0;
        fretSpeed=twoPi*(1480.f+620.f*noise()*feel+120.f*string)/sr;
        scratchMod=twoPi*(92.f+38.f*noise()*feel)/sr;scratchTime=0;
        pitchHand=.014f*feel*(.32f+velocity);
        pitchSpeed=(2.9f+.67f*noise()*feel)*twoPi/sr;
        pitchRamp=feel*(.24f+.76f*velocity)*model.pitchDrop;
        pitchShift=noise()*feel;
        for(int k=0;k<nModes;++k)
        {
            const float n=float(k+1);
            const float listen=(1.f-pickup)*std::sin(pi*neckTap*n)+pickup*1.41f*std::sin(pi*bridgeTap*n);
            const float strikePosition=connected?.874f:pick;
            const float pulse=std::sin(pi*n*strikePosition)+.066f*noise()*feel;
            float a=(.095f+.96f*listen)*pulse*std::pow(n,-slope)/(1.f+n*n*(.0009f+.0028f*mute+.0014f*model.softness));
            if(k==0)a*=(p.profile==nylon?1.01f:p.profile>=stack?1.81f:1.18f)+.84f*mute;
            if(k==1)a*=p.profile>=stack?1.18f:1.3f;
            if(move==harmonic)a*=k%2==0?.031f:(k==1?2.52f:1.f);
            power[k]=a;energy+=a*a;
        }
        const auto scale=direction*std::min(5.f,1.f/std::sqrt(energy));
        for(int k=0;k<nModes;++k)
        {
            const float n=float(k+1);
            auto seed=[&](Mode& m,bool paired)
            {
                const float depth=paired?.205f:(k<twins?.82f:1.f);
                const float kick=scale*power[k]*depth*(connected?(move==slide?.095f:move==pull?.39f:.47f):1.f);
                const float jitter=noise()*feel*.91f*n/(n+3.f)+.09f*n*direction+(paired?.81f:0);
                float keep=k<oldCount?fraction:0;
                m.x=(keep==0?0:m.x*keep)+kick*std::cos(jitter);
                m.y=(keep==0?0:m.y*keep)+kick*std::sin(jitter);
                m.stretch=.5f*stiffness*n*(n*n-1.f)+(paired?n*chorus:0);
                float loss=(1.f+.023f*k+(.008f+.039f*p.wear+.013f*mute+.008f*model.softness)*k*k);
                m.loss=gain60(t60/((paired?1.22f:1.f)*loss),sr);
            };
            seed(modes[k],false);
            if(k<twins)seed(modes[partials+k],true);
        }
        if(!connected)
        {
            carry=note>=0?previous:0;
            envelope=0;low=rasp=hiss=0;
        }
        else carry=previous*(1.f-fraction);
        rise=pole(382.f/(model.riseMs*(1.16f-.48f*velocity)*(1.f+.26f*noise()*feel)),sr);
        scrape=(connected?.115f:.76f)*model.pickNoise*p.fret*(.54f+attack)*(1.f+1.18f*mute);
        if(ghost)scrape+=.42f;
        // A damped stroke also pushes the bridge. This low knock falls
        // away quickly, with the pitch and weight set by hand pressure.
        const float knock=twoPi*(99.f+43.f*mute+18.f*noise()*feel)/rate;
        thumpX=1.f;thumpY=0;
        thumpC=std::cos(knock);thumpS=std::sin(knock);
        thump=(connected?.015f:.028f+(p.profile==rhythm?.47f:.31f)*mute)*(.6f+.49f*velocity);
        thumpDecay=std::exp(-1.f/(sr*(.027f+.017f*mute)));
        scrapeLoss=std::exp(-1.f/(sr*(.0079f+.0036f*mute)));
        rub=(connected?(move==slide?.44f:.15f):.022f)*p.fret*model.drag;
        rubLoss=std::exp(-1.f/(sr*.012f));
        releaseTexture=p.fret*(.047f+.050f*feel)*(1.f-.44f*mute);
        colour=pole(1900.f+3650.f*attack,sr);
        lowColour=pole(660.f+680.f*velocity,sr);
        brightness=.56f+.62f*attack;
        strike=.52f*attack*(connected?.31f:1.f);
        pickLoss=std::exp(-1.f/(sr*(.017f+.015f*velocity)));
        held=true;pedal=false;age=released=tick=wait=0;touchEnergy=0;
        fretLift=fretClick=0;note=next;
        lag=1.f-pole((15120.f-8130.f*p.wear)*(1.f-.32f*mute-.24f*model.softness),sr);
        tune(basePitch+(bend+initialCents+drift)*.01f);
        const bool rock=p.profile>=stack;
        if(!connected)
        {
            written=0;fill=(int)period;
            loop=excitation=0;
            strikeAt=pick;
            readAt=(1.f-pickup)*neckTap+pickup*bridgeTap;
            mixWire=(rock?(p.profile==rhythm?.95f:.89f):nylonString?.59f:.56f)*(.54f+.67f*attack);
        }
        loopLoss=std::exp(-period/(sr*(.21f+model.decay*.36f*p.sustain)*(.038f+.962f*clip*(.58f+.42f*clip))));
        fall=pole((1900.f+10400.f*attack)*(.82f+.18f*clip),sr);
        if(ghost)loopLoss*=.24f;
        looping=.74f*mixWire;
    }

    float next(float cents,float amount,float phase,float recordedMix=1.f,
               const harmonic::Bank* response=nullptr) noexcept
    {
        if(wait>0){--wait;return 0;}
        if(tick==0)
        {
            const float seconds=age/rate;
            float vibrato=unit((seconds-.073f)*5.35f)*amount*shake;
            const float hand=std::sin(age*driftRate);
            if(age<slideFrames)
            {
                const float u=float(age)/slideFrames;
                const float arc=u*u*(3.f-2.f*u);
                const float motion=travel*arc;
                const float step=std::round(motion);
                if(gesture==slide && step!=fretClick)rub+=releaseTexture*.72f;
                fretClick=step;
                basePitch=fromPitch+motion+(gesture==slide?.116f*(step-motion):0);
                if(gesture==slide)rub=std::max(rub,releaseTexture*(.18f+std::abs(travel)*.057f));
            }
            else basePitch=float(note);
            const float sway=std::sin(float(age)*pitchSpeed+pitchShift);
            // Small changes of finger pressure keep a long bend moving.
            const float finger=vibrato*(1.f+.16f*sway)*std::sin(phase+vibratoBias+.27f*hand+.13f*sway)
                              +pitchRamp*(1.9f*sway+1.36f*hand);
            brightness=1.f+pitchHand*(hand+.77f*sway);
            const float settle=initialCents*std::exp(-seconds*53.f);
            tune(basePitch+.01f*(cents+finger+drift*(.74f+.64f*hand)+settle));
            tick=16;
        }
        --tick;
        float y=0;
        const auto stepMode=[&](Mode& m)
        {
            const auto x=m.x*m.c-m.y*m.s;
            m.y=m.x*m.s+m.y*m.c;
            m.x=x;
            y+=m.y;
        };
        for(int k=0;k<nModes;++k)stepMode(modes[k]);
        for(int k=0;k<std::min(twins,nModes);++k)stepMode(modes[partials+k]);
        const float wood=noise();
        if(mixWire>1.e-5f)
        {
            if(written<fill)
            {
                excitation+=fall*(wood-excitation);
                loop=excitation-.77f*readWire(std::max(1.f,period*strikeAt));
            }
            else loop+=(1.f-lag)*(loopLoss*readWire(period)-loop);
            const float bridgeTap=readWire(std::max(1.f,period*readAt));
            wire[written&wireMask]=loop;
            ++written;
            y+=loop*mixWire-bridgeTap*looping;
        }
        rasp+=colour*(wood-rasp);
        hiss+=lowColour*(rasp-hiss);
        low+=lowColour*(y-low);
        // Short-lived bridge rattle and the uneven scrape of windings.
        // Both respond to the actual motion and decay of the string.
        float x=y*brightness+(y-low)*strike;
        if(buzz>1.e-5f || rub>1.e-5f)
        {
            const float v=y-lastWire;
            lastWire=y;
            const float contact=std::max(0.f,std::abs(y)-.63f)*std::clamp(v*21.f,-1.f,1.f);
            bridge+=wirePole*(contact-bridge);
            x+=(contact-bridge)*buzz;
            buzz*=buzzLoss;
            if(rub>1.e-5f)
            {
                scratchTime+=scratchMod;
                fretOsc+=fretSpeed*(1.f+.18f*rasp+.22f*std::sin(scratchTime));
                if(fretOsc>=twoPi)fretOsc-=twoPi;
                x+=rub*std::sin(fretOsc)*(.44f+.28f*wood);
            }
        }
        if(thump>.00001f)
        {
            const float q=thumpX*thumpC-thumpY*thumpS;
            thumpY=thumpX*thumpS+thumpY*thumpC;thumpX=q;
            x+=thumpY*thump;thump*=thumpDecay;
        }
        x+=(rasp-hiss)*(scrape+rub+fretLift)+.12f*(wood-rasp)*scrape;
        scrape*=scrapeLoss;strike*=pickLoss;rub*=rubLoss;fretLift*=rubLoss;
        if(held)envelope+=rise*(1.f-envelope);
        else {envelope*=endDamp;++released;}
        carry*=.956f;
        touchEnergy=velocity*(held?1.f:std::sqrt(envelope));
        if(recording.enabled)
        {
            x=recording.render(x,recordedHz,recordedMix,recordedLevel);
            recordedLevel*=recordedDamp;
        }
        if(response)x=equalizer.apply(*response,x,recordedHz);
        const auto out=x*amp*envelope+carry;
        previous=out;
        if(envelope<.0001f && !held)clear();
        else if(++age>rate*24.f)clear();
        return out;
    }
};

struct Hand
{
    // Two voices per string leave room for a damped note to die away.
    std::array<String,12> strings{};
    struct Stroke { int index=-1; uint64_t start=0; bool upward=false; };
    std::array<Stroke,17> history{};
    uint64_t frame=0;
    uint32_t serial=0;
    int lastMove=automatic;
    float rate=48000;

    void reset(float sr) noexcept
    {
        for(auto& v:strings)v=String{};
        history={};frame=0;serial=0;rate=sr;lastMove=automatic;
    }
    void start(int n,int ch,float velocity,const Touch& p,float bend,int forced=-1) noexcept
    {
        auto& h=history[ch];
        String* prior=h.index>=0?&strings[h.index]:nullptr;
        if(prior && (prior->channel!=ch || prior->note<0))prior=nullptr;
        const float gap=float(frame-h.start)/rate;
        int move=p.gesture;
        int other=0;
        for(auto& v:strings)if(v.channel==ch && v.held && !v.pedal && &v!=prior)++other;
        const int interval=prior?n-prior->note:0;
        const int distance=std::abs(interval);
        const bool sameString=prior && (forced<0 || forced==prior->course)
                                  && (n>=openNote[prior->course] || (move==slide && n>=openNote[prior->course]-4))
                                  && n<=openNote[prior->course]+24;
        const bool linkable=sameString && prior->wait==0 && distance>0 && gap>=.016f && !prior->pedal &&
                            (prior->held || prior->released<rate*.053f);
        if(move==automatic)
        {
            const bool fretDrag=(ch==0 && linkable);
            if(fretDrag && p.legato>.01f)move=slide;
            else if(linkable && !other && p.legato>.01f && !prior->held &&
                    prior->released<rate*(.002f+.027f*p.legato) &&
                    gap<.12f+.27f*p.legato && distance<=1.f+5.f*p.legato &&
                    velocity<prior->velocity*(.84f+.28f*p.legato) && p.mute<.61f)
                move=interval>0?hammer:pull;
        }
        bool link=linkable && (move==hammer || move==pull || move==slide);
        if(!link && (move==automatic || move==hammer || move==pull || move==slide))
            move=(p.variation>.01f && prior && gap<=.34f && (gap<.023f?h.upward:!h.upward))?up:down;
        // Prefer an open or nearby free string, with a small penalty for
        // moving the hand. Never steal another held pitch to simulate legato.
        std::array<bool,6> busy{};
        for(auto& v:strings)if(v.held)
        {
            if(v.channel==ch && v.note==n)v.stop(.023f);
            else busy[v.course]=true;
        }
        int course=std::clamp(forced,0,5);
        if(link)course=prior->course;
        else if(forced<0)
        {
            float best=1.e6f;
            for(int k=0;k<6;++k)
            {
                const int f=n-openNote[k];
                float cost=f<0?1500.f-12.f*f:f>24?200.f+f:float(f)*.51f;
                if(busy[k])cost+=54;
                if(prior && gap<.52f)
                {
                    cost+=.72f*std::abs(prior->course-k);
                    if(k==prior->course && n==prior->note)cost-=2.8f;
                    if(k==prior->course && gap<.023f)cost+=9;
                }
                if(cost<best){best=cost;course=k;}
            }
        }
        int index=link?h.index:0;
        if(!link)
        {
            for(auto& v:strings)if(v.channel==ch && v.note>=0 && !v.held && v.course==course)
                v.stop(.033f);
            float lowest=1.e6f;
            for(int j=0;j<(int)strings.size();++j)
            {
                auto& v=strings[j];
                if(v.note<0){index=j;break;}
                const float cost=(v.held?4.f:0.f)+v.envelope*v.amp-.001f*v.age/rate;
                if(cost<lowest){index=j;lowest=cost;}
            }
        }
        strings[index].excite(n,ch,course,move,velocity,rate,p,++serial,link,bend);
        strings[index].onset=frame;
        if(h.index>=0 && h.start==frame && p.strumMs>0 && !link)
        {
            // Only notes on the very same MIDI sample share a stroke.
            // Already humanised chord timing and held notes pass through.
            for(auto& v:strings)if(v.held && v.channel==ch && v.onset==frame)
            {
                int rank=0;
                for(auto& u:strings)if(u.held && u.channel==ch && u.onset==frame)
                    if(move==up ? u.note>v.note : u.note<v.note)++rank;
                const float offset=rank>0?p.variation*.18f*(v.velocity-.72f):0.f;
                v.wait=int((rank+offset)*rate*.001f*p.strumMs+.5f);
            }
        }
        h.index=index;h.start=frame;
        if(move==up || move==down)h.upward=(move==up);
        lastMove=move;
    }
    void stop(int ch,int key,bool sustain) noexcept
    {
        for(auto& v:strings)
            if(v.channel==ch && v.note==key && v.held)
            {
                if(sustain)v.pedal=true;else v.stop();
            }
    }
    void releasePedal(int ch) noexcept
    {
        for(auto& v:strings)if(v.channel==ch && v.pedal)v.stop();
    }
    void silence(int ch,bool hard) noexcept
    {
        for(auto& v:strings)if(v.channel==ch)
        {
            if(hard)v.clear();else v.stop(.022f);
        }
        history[ch]={};
    }
    bool active() const noexcept
    {
        for(auto& v:strings)if(v.note>=0)return true;
        return false;
    }
};

struct Band
{
    float a0=1,a1=0,a2=0,b1=0,b2=0,z1=0,z2=0;
    enum Type { highPass,lowPass,peak };
    void setup(Type type,float hz,float q,float db,float rate) noexcept
    {
        float w=twoPi*std::clamp(hz/rate,.00005f,.449f);
        float c=std::cos(w),alpha=std::sin(w)/(2.f*q);
        float amp=type==peak?std::exp2(db*.08304820237f):1.f;
        const float f=1.f/(1.f+alpha/amp);
        if(type==peak){a0=(1+alpha*amp)*f;a1=-2*c*f;a2=(1-alpha*amp)*f;}
        else
        {
            const float sign=type==lowPass?1.f:-1.f;
            a0=a2=(1.f-sign*c)*.5f*f;a1=sign*2.f*a0;
        }
        b1=-2.f*c*f;b2=(1.f-alpha/amp)*f;
    }
    float filter(float x) noexcept
    {
        float y=a0*x+z1;
        z1=a1*x-b1*y+z2;
        z2=a2*x-b2*y;
        return y;
    }
};

// Broad resonances fitted to the reference spectra, independent of pitch.
// The first section is a coupling high-pass before the gain stages.
struct Colour
{
    float hp,low,body,scoopHz,scoop,biteHz,bite,airHz,top,amp,level;
};
inline constexpr Colour cabinets[] {
    {}, {82,262,2.45f,896,1.85f,2320,2.12f,3960,5220,1.74f,.885f},
    {70,191,7.8f,951,-1.1f,2010,-1.8f,6190,9040,1.02f,1.19f},
    {63,286,1.86f,1020,-5.72f,3340,6.42f,6160,7560,11.2f,.441f},
    {71,239,3.82f,956,-9.86f,2980,3.97f,4740,5840,10.97f,.408f},
    {67,335,1.5f,953,-5.18f,3260,6.28f,5550,6840,13.46f,.391f}
};

struct Stack
{
    std::array<Band,10> sections{};
    // First reflections at the speaker and floor. Distances are defined
    // in time so a sample-rate change leaves the cabinet colour intact.
    std::array<float,2048> reflections{};
    int head=0,tap1=0,tap2=0,tap3=0,tap4=0;
    float fb=0,fbRate=0,pressure=0,loosen=0,grip=0;
    float bloom=0;
    Band presence, cone;
    static constexpr int mask=2047;
    float prev=0,previousStage=0,air=0,bass=0,env=0,dc=0;
    float dark=.3f,edge=.1f,release=.0001f,attack=.01f,dcRate=0;
    float voltage=0,gain=1,mix=0,cutoff=-1,wood=-1,drive=-1;
    int profile=-1;
    void prepare(float sr) noexcept
    {
        for(auto& section:sections)section=Band{};
        reflections.fill(0);
        head=0;
        prev=previousStage=air=bass=env=dc=fb=0;
        mix=0;profile=-1;
        fbRate=pole(143,sr);
        grip=pole(32.f,sr);
        loosen=pole(14.f,sr);
        pressure=bloom=0;
        presence=cone=Band{};
        release=pole(2.9f,sr);attack=pole(63,sr);dcRate=pole(28,sr);
        edge=pole(720,sr);
    }
    void setup(const Touch& p,float sr) noexcept
    {
        if(p.profile==original)return;
        if(profile==p.profile && p.tone==cutoff && p.body==wood && p.drive==drive)return;
        profile=p.profile;cutoff=p.tone;wood=p.body;drive=p.drive;
        const auto c=cabinets[profile];
        const float space=profile==rhythm?.83f:profile==nylon?.65f:profile==lead?1.1f:1.f;
        const auto tap=[&](float ms){return std::clamp(int(sr*ms*space*.001f+.5f),1,mask);};
        tap1=tap(.301f);tap2=tap(1.33f);tap3=tap(3.89f);tap4=tap(7.12f);
        presence.setup(Band::peak,632.f,1.24f,profile==stack?4.95f:profile==lead?2.4f:0,sr);
        cone.setup(Band::peak,136.f,1.32f,profile==stack?-3.32f:profile==lead?-1.65f:0,sr);
        sections[0].setup(Band::highPass,c.hp,.74f,0,sr);
        sections[1].setup(Band::peak,c.low,1.24f,c.body+9.f*(p.body-.5f),sr);
        sections[2].setup(Band::peak,c.scoopHz,.96f,c.scoop,sr);
        sections[3].setup(Band::peak,c.biteHz,1.26f,c.bite+6.f*(p.tone-.68f),sr);
        sections[4].setup(Band::lowPass,c.airHz*(.7f+.45f*p.tone),.83f,0,sr);
        sections[5].setup(Band::lowPass,c.top,.66f,0,sr);
        sections[6].setup(Band::peak,profile==electric?157.f:profile==rhythm?124.f:133.f,1.68f,profile==rhythm?4.93f:profile>=stack?-1.36f:profile==electric?4.38f:0,sr);
        sections[7].setup(Band::peak,profile==nylon?1510.f:profile==electric?580.f:profile==lead?590.f:437.f,1.72f,profile==rhythm?.46f:profile>=stack?2.55f:profile==nylon?3.3f:-2.08f,sr);
        sections[8].setup(Band::peak,profile==rhythm?86.f:196.f,1.84f,profile==rhythm?-2.98f:profile>=stack?-1.22f:profile==electric?2.6f:1.56f,sr);
        sections[9].setup(Band::peak,profile==nylon?3790.f:profile==rhythm?3750.f:5400.f,1.64f,profile==rhythm?-2.11f:profile==nylon?4.7f:profile==electric?-2.36f:2.08f,sr);
        voltage=c.amp*(.68f+2.83f*p.drive*p.drive);
        gain=c.level*(profile>=stack?1.f:.99f/(.88f+.51f*p.drive));
        dark=pole(2300.f+7800.f*p.tone,sr);
    }
    float next(float x,float amount,float speed,float force) noexcept
    {
        // Model the speaker after the nonlinear stage. Interpolating the
        // mid-sample and averaging the two half-steps reduces high-gain fizz.
        auto y=sections[0].filter(x);
        bass+=edge*(y-bass);
        y+=((profile>=stack?.31f:.21f)*(y-bass));
        const bool driven=profile>=stack;
        if(driven)y-=.013f*fb;
        const auto a=std::abs(y);
        env+=(a>env?attack:release)*(a-env);
        float driveNow=voltage/(1.f+env*(profile>=stack?1.85f:.57f));
        auto clip=[driven](float u)
        {
            // The first stage clips asymmetrically. A driven second
            // stage compresses the pick and adds odd partials.
            float v=u+.136f;
            float s=v/std::sqrt(1.f+v*v)-.136f/std::sqrt(1.f+.136f*.136f);
            if(driven)s*=1.67f/std::sqrt(1.f+1.79f*s*s);
            return s;
        };
        const float middle=clip((prev+y)*.5f*driveNow);
        prev=y;
        const float full=clip(y*driveNow);
        float s=.25f*(full+previousStage+middle+middle)*gain;
        previousStage=full;
        fb+=fbRate*(full-fb);
        // Keep the player's accents after the limiter in the valve stage.
        // The time constants also stop a note-off chopping the cabinet tail.
        if(driven)
        {
            pressure+=(force>pressure?grip:loosen)*(force-pressure);
            s*=.12f+.94f*std::min(1.07f,pressure);
            bloom+=release*(unit((1.31f-force)*2.32f)-bloom);
        }
        dc+=dcRate*(s-dc);
        s-=dc;
        air+=dark*(s-air);
        float z=air;
        for(int k=1;k<10;++k)z=sections[k].filter(z);
        if(profile==stack || profile==lead)
        {
            const float solo=presence.filter(cone.filter(z));
            z+=bloom*(solo-z);
        }
        reflections[head]=z;
        float early=.139f*reflections[(head-tap1)&mask]+.113f*reflections[(head-tap2)&mask]
                   -.093f*reflections[(head-tap3)&mask]+.079f*reflections[(head-tap4)&mask];
        head=(head+1)&mask;
        z+=early*(driven?1.f:.56f);
        mix+=speed*(amount-mix);
        return air+(z-air)*mix;
    }
};
}
