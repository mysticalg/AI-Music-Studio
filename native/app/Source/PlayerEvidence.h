#pragma once

#include "InstrumentMatch.h"
#include <algorithm>
#include <cmath>
#include <numeric>

// The colour model is calibrated across independent performers. The
// program model describes the installed keyboard. Keep these as separate
// witnesses so one unfamiliar attack cannot replace a recognised patch.
namespace aims::rebuild::performance::players
{
using P=Player;
using Roles=std::array<float,pitchedFamilies>;
inline float unit(float x){return std::clamp(x,0.f,1.f);}
inline float at(const PlayerScores& a,P tone){return a[size_t(tone)];}
inline const char* label(P player)
{
    static constexpr const char* names[]={
        "Acoustic piano","Electric piano","Organ","Nylon guitar","Steel guitar","Electric guitar",
        "Fingered bass","Picked bass","Plucked upright bass","Flute","Clarinet","Oboe","Bassoon",
        "Saxophone","Accordion","Trumpet","Trombone","French horn","Tuba","Violin","Viola","Cello",
        "Bowed bass","String section","Pizzicato","Voice","Marimba","Vibraphone","Bells",
        "Xylophone","Harp","Synth bass","Synth lead","Pad","Pluck","Synthesizer"};
    static_assert(std::size(names)==size_t(P::count));
    return names[size_t(player)];
}

inline Roles roles(const PlayerScores& a)
{
    Roles out{};
    auto add=[&](int family,std::initializer_list<P> parts)
    {
        for(auto voice:parts)out[size_t(family)]+=at(a,voice);
    };
    add(piano,{P::piano}); add(electricPiano,{P::tines});
    add(organ,{P::organ}); add(guitar,{P::nylon,P::steel,P::electric});
    add(bassGuitar,{P::finger,P::picked}); add(uprightBass,{P::arco,P::upright});
    add(flute,{P::flute}); add(reeds,{P::clarinet,P::oboe,P::bassoon});
    add(saxophone,{P::sax}); add(brass,{P::trumpet,P::trombone,P::horn,P::tuba});
    add(violin,{P::violin,P::pizzicato}); add(strings,{P::viola,P::cello,P::section});
    add(harp,{P::harp}); add(choir,{P::voice});
    add(mallets,{P::marimba,P::vibes,P::bells,P::xylophone});
    add(bassSynth,{P::synthBass}); add(lead,{P::lead}); add(pad,{P::pad});
    add(pluck,{P::pluck}); add(virus,{P::synth});
    return out;
}

// The low registers of the brass and bowed families overlap. Give the
// playing range weight when the colour of a single note is inconclusive.
inline void registerPrior(PlayerScores& a,float key,bool chord)
{
    auto move=[&](P from,P to,float share)
    {
        const auto amount=at(a,from)*unit(share);
        a[size_t(from)]-=amount;
        a[size_t(to)]+=amount;
    };
    const float low=unit((50.f-key)/10.f);
    move(P::trombone,P::tuba,.80f*low);
    move(P::horn,P::tuba,.83f*low);
    move(P::trumpet,P::trombone,.85f*unit((56.f-key)/9.f));
    move(P::viola,P::cello,.92f*unit((60.f-key)/9.f));
    move(P::viola,P::violin,.92f*unit((key-63.f)/10.f));
    if(!chord && key<50)move(P::violin,P::cello,.91f);
    if(key>72)move(P::cello,P::violin,.75f);
    if(key<44)move(P::cello,P::arco,.79f*low);
}

// Absolute formant position complements the pitch-relative response.
// A low-register trumpet and a high trombone share several notes. The
// broad area in which their partials radiate most strongly is different.
inline void resonancePrior(PlayerScores& a,const Fingerprint& profile,int family,float key)
{
    auto shift=[&](P from,P to,float amount)
    {
        const float v=unit(amount)*at(a,from);
        a[size_t(from)]-=v;
        a[size_t(to)]+=v;
    };
    const auto& h=profile.partials;
    const float f=440.f*std::exp2((key-69.f)/12.f);
    float energy=0,centroid=0;
    for(size_t j=1;j<h.size();++j)
    {
        const auto gain=h[j]*h[j];
        energy+=gain;
        centroid+=gain*f*float(j==13?16:j==14?20:j);
    }
    if(energy<.11f)return;
    centroid/=energy;
    if(family==brass)
    {
        const float radiance=unit((centroid-432.f)/152.f)*unit((1030.f-centroid)/212.f);
        const float dark=unit((677.f-centroid)/146.f)*unit((h[1]-.52f)*3.14f);
        const auto low=unit((60.f-key)*.21f)*unit((460.f-centroid)/86.f);
        shift(P::horn,P::tuba,.84f*low);
        shift(P::trombone,P::tuba,.86f*low);
        shift(P::trumpet,P::trombone,.91f*radiance*unit((66.f-key)/6.f));
        shift(P::trombone,P::horn,.75f*dark*unit((key-55.f)*.32f));
        shift(P::trumpet,P::horn,.83f*dark);
    }
    if(family==mallets && key>=70 && h[1]>.93f && h[2]+h[3]<.089f)
    {
        // Bell strikes have a largely sinusoidal pitched body with a
        // high, non-harmonic attack. Keep a definite vibraphone vote.
        const auto amount=unit((at(a,P::bells)-.11f)*4.f)*unit((key-68.f)*.176f);
        shift(P::vibes,P::bells,.82f*amount);
    }
}

struct Profile
{
    PlayerScores tone{};
    Roles score{};
    float known=0,panSpread=0,centre=60,polyphony=0;
    int size=0;

    explicit Profile(const std::vector<Played>& notes)
    {
        float mass=0,key=0,pan=0,pan2=0;
        int simultaneous=0,previous=-100;
        float agreement=0;
        std::vector<float> presets(size_t(programCount()),0.f);
        for(const auto& e:notes)
        {
            if(e.proposal || std::none_of(e.player.begin(),e.player.end(),[](float x){return x>0;}))continue;
            const auto w=(.38f+.62f*unit(e.confidence))*(.38f+.62f*unit(e.clarity));
            for(size_t i=0;i<tone.size();++i)tone[i]+=e.player[i]*w;
            for(const auto& c:e.factory.candidates)
                if(size_t(c.program)<presets.size())
                {
                    auto& amount=presets[size_t(c.program)];
                    amount+=c.weight*w;
                    agreement=std::max(agreement,amount);
                }
            if(e.start-previous<43)++simultaneous;
            previous=e.start;
            pan+=e.pan*w;
            pan2+=e.pan*e.pan*w;
            key+=e.key*w;
            mass+=w;
            ++size;
        }
        if(size<1)return;
        centre=key/mass;
        polyphony=float(simultaneous)/size;
        known=agreement/mass;
        panSpread=std::sqrt(std::max(0.f,pan2/mass-(pan/mass)*(pan/mass)));
        for(auto& v:tone)v/=mass;
        registerPrior(tone,centre,polyphony>.28f);
        score=roles(tone);
    }

    int candidate()const
    {
        if(size<4 || known>.50f || panSpread>.108f)return -1;
        const auto bows=score[violin]+score[strings];
        const float threshold=polyphony>.28f?.48f:.41f;
        if(bows>threshold && at(tone,P::section)<.47f)
        {
            // Solo viola is hosted with the other orchestral strings.
            // In the shared register, allow a consistent viola vote to
            // take precedence over the centre of the phrase.
            if(polyphony>.29f || centre<64 || at(tone,P::cello)>.29f ||
               (centre<71 && at(tone,P::viola)>.4f && at(tone,P::viola)>2.f*at(tone,P::violin)))
                return strings;
            return violin;
        }
        const auto winner=std::max_element(score.begin(),score.end());
        const auto which=int(winner-score.begin());
        if(which==uprightBass && at(tone,P::arco)>.38f && centre<53)return which;
        if(which==guitar && *winner>threshold+.063f && centre>45 &&
           score[piano]+score[electricPiano]<.32f)return which;
        if(which==reeds && *winner>threshold && polyphony<.32f)return which;
        if(which==brass && *winner>threshold && polyphony<.31f)return which;
        if(which==mallets && *winner>threshold+.17f && polyphony<.24f)return which;
        if(which==flute && *winner>.55f && polyphony<.26f)return which;
        if(which==harp && *winner>.61f)return which;
        return -1;
    }
};

// Instrument sub-types stay meaningful when a close or distant microphone,
// room or amp has moved the spectrum away from a particular recording.
inline float affinity(const PlayerScores& a,int program)
{
    auto get=[&](P p){return at(a,p);};
    switch(program)
    {
        case 189:case 276:return get(P::nylon);
        case 277:return get(P::steel);
        case 278:return get(P::electric);
        case 22:case 25:case 279:return get(P::finger);
        case 23:case 280:return get(P::picked);
        case 219:case 223:case 258:return get(P::clarinet);
        case 220:case 222:case 259:return get(P::oboe);
        case 221:case 260:return get(P::bassoon);
        case 204:case 207:case 269:case 270:return get(P::trumpet);
        case 205:case 272:return get(P::horn);
        case 206:case 271:return get(P::trombone);
        case 273:return get(P::tuba);
        case 208:return .36f*(get(P::trumpet)+get(P::trombone)+get(P::horn));
        case 250:return get(P::violin)+.24f*get(P::viola);
        case 246:return get(P::violin)+.28f*get(P::section);
        case 247:return get(P::viola)+.28f*get(P::section);
        case 248:return get(P::cello)+.28f*get(P::section);
        case 36:case 249:case 251:return get(P::pizzicato);
        case 237:case 268:return get(P::arco);
        case 209:case 263:return get(P::marimba);
        case 210:case 265:return get(P::vibes);
        case 211:case 266:return get(P::xylophone);
        case 212:case 213:case 264:return get(P::bells);
        default:break;
    }
    switch(programFamily(program))
    {
        case piano:return get(P::piano);
        case electricPiano:return get(P::tines);
        case organ:return get(P::organ);
        case flute:return get(P::flute);
        case saxophone:return get(P::sax);
        case choir:return get(P::voice);
        case harp:return get(P::harp);
        case guitar:return .82f*get(P::electric);
        case violin:return get(P::violin)+.59f*get(P::viola);
        case strings:return get(P::section)+.35f*(get(P::violin)+get(P::cello)+get(P::viola));
        case uprightBass:return get(P::upright);
        default:return 0;
    }
}

inline void apply(std::vector<Played>& notes,const Profile& profile,bool ensemble)
{
    if(profile.size<3 || profile.known>.66f)return;
    const float room=unit((.66f-profile.known)*3.1f);
    for(auto& note:notes)
    {
        auto a=note.player;
        registerPrior(a,note.key,profile.polyphony>.24f);
        auto evidence=roles(a);
        const auto strongest=std::max_element(evidence.begin(),evidence.end());
        const int family=int(strongest-evidence.begin());
        if(*strongest<.24f || (family>=bassSynth && family<=virus))continue;
        if(family==electricPiano || family==piano || family==organ)continue;
        const float local=room*unit((*strongest-.20f)*1.65f);
        const float agreement=unit((profile.score[size_t(family)]-.04f)*3.2f);
        const float amount=local*(ensemble?.22f+.28f*agreement:.21f+.42f*agreement);
        const float sum=std::accumulate(evidence.begin(),evidence.end(),0.f);
        for(size_t j=0;j<evidence.size();++j)
            note.family[j]+=amount*(evidence[j]/sum-note.family[j]);
    }
}
} // namespace aims::rebuild::performance::players
