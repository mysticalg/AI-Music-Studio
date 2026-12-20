#pragma once
#include "../../../plugins/AdvancedVSTi/Source/ToneFiles.h"
#include "PlayerEvidence.h"

// Named source voicings and saved measurements share the same portable
// description. The only executable choice is a known, bundled program.
// No project operations, VST paths or audio data are accepted here.
namespace aims::rebuild
{
using Tone = performance::Fingerprint;

inline var describeTone(const Tone& f)
{
    using namespace performance;
    Array<var> levels;
    for(auto y:f.partials)levels.add(y);
    Array<var> resonances;
    for(const auto& mode:f.modes)
        resonances.add(object({{"ratio",mode.ratio},{"level",mode.amplitude}}));
    return object({{"format","Mutagen tone 1"},{"name",String(f.name)},
        {"instrument",instrumentName(programFamily(f.program))},{"preset",programName(f.program)},
        {"notes",f.examples},{"partials",var(levels)},{"attack_ms",f.attackMs},
        {"hold",f.sustain},{"release_ms",f.releaseMs},{"width",f.width},
        {"decay",f.decay},{"damping",f.damping},{"strike",f.strike},
        {"air",f.air},{"stretch",f.stretch},{"beating",f.beating},
        {"touch",f.touch},{"key_tilt",f.keyTilt},{"choir_depth",f.choirDepth},
        {"vowel",f.vowel},{"recorded_voice",f.recordedVoice},{"section_bowing",f.bowing},
        {"adagio_voice",f.adagioVoice},
        {"solo_voice",f.soloVoice},
        {"resonances",var(resonances)}});
}

inline Tone readTone(const juce::File& file)
{
    using namespace performance;
    Tone f;
    var data;
    const auto result = mutagen::tone::readProfile(file,f,data);
    if (result.failed())throw std::runtime_error(result.getErrorMessage().toStdString());
    f.examples=int(data["notes"]);
    f.custom=true;
    for(int p=0;p<programCount();++p)
        if(data["instrument"].toString()==instrumentName(programFamily(p)) &&
           data["preset"].toString()==programName(p) && programFamily(p)<machine)
            f.program=p;
    expect(f.program>=0,"This tone needs a recognised pitched Mutagen instrument and preset.");
    return f;
}

inline Tone findTone(String name,int family=-1)
{
    using namespace performance;
    Tone answer;
    for(const auto& f:palette())
    {
        if(family>=0 && programFamily(f.program)!=family)continue;
        if(name.equalsIgnoreCase(String(f.name)) ||
           name.equalsIgnoreCase(String(instrumentName(programFamily(f.program)))+" / "+String(f.name)))
        {
            expect(answer.program<0,"Specify the instrument as well, for example AI Violin / Studio Section.");
            answer=f;
        }
    }
    expect(answer.program>=0,"Unknown tone. Use fingerprints to list the available sounds.");
    return answer;
}

inline void selectTone(Settings& s,const Tone& tone)
{
    using namespace performance;
    const auto family=programFamily(tone.program);
    expect(s.source==0 || (s.source==1 && family<machine) || (s.source==2 && family>=machine)
           || s.source==family+3,"The specified tone conflicts with the source instrument.");
    s.source=family+3;
    s.tone=tone;
}

inline var toneList(const performance::Line& line)
{
    using namespace performance;
    Array<var> matches;
    for(size_t k=0;k<line.choices.size() && k<16;++k)
    {
        const auto item=line.choices[k];
        auto candidate=object({{"instrument",instrumentName(programFamily(item.program))},
             {"preset",programName(item.program)},{"response_score",limit(item.score)}});
        if(item.audition>=0)
            candidate.getDynamicObject()->setProperty("audition_fit",limit(item.audition));
        matches.add(candidate);
    }
    return var(matches);
}

inline var playerList(const performance::Line& line)
{
    using namespace performance;
    auto votes=line.character;
    Array<var> scores;
    for(int i=0;i<4;++i)
    {
        auto strongest=std::max_element(votes.begin(),votes.end());
        if(*strongest<.04f)break;
        scores.add(object({{"voice",players::label(Player(strongest-votes.begin()))},
                           {"support",limit(*strongest)}}));
        *strongest=0;
    }
    return var(scores);
}
} // namespace aims::rebuild
