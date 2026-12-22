#pragma once
// Bridge the independent performance analysis to the sequencer's ordinary
// edit operations. Both the CLI and the desktop use these same operations.
namespace aims::rebuild
{
inline juce::StringArray sourceNames()
{
    juce::StringArray names{"Auto", "Solo instrument", "Drums only"};
    for(int i=0;i<performance::pitchedFamilies+3;++i)
        names.add(performance::instrumentName(i));
    return names;
}
inline int sourceIndex(String name)
{
    if(name.isEmpty())return 0;
    if(name.equalsIgnoreCase("solo"))return 1;
    if(name.equalsIgnoreCase("drums"))return 2;
    const auto index=sourceNames().indexOf(name,true);
    if(index<0)throw std::runtime_error("Unknown source. Use auto, solo, drums or a bundled instrument name.");
    return index;
}
inline bool automaticInserts(const Settings& settings)
{
    return settings.chorus==fingerprint::automatic && settings.space==fingerprint::automatic &&
        settings.delay==fingerprint::automatic && settings.phaser==fingerprint::automatic &&
        settings.flanger==fingerprint::automatic && settings.dynamics==fingerprint::automatic;
}
inline performance::Selection sourceSelection(const Settings& settings,double bpm)
{
    performance::Selection s;
    s.bpm=bpm;
    s.tempoLocked=settings.bpm>0;
    s.instrument=settings.source>=3 ? settings.source-3 : -1;
    s.requested=settings.tone;
    s.library=settings.library;
    s.solo=settings.source==1 || (s.instrument>=0 && s.instrument<performance::machine);
    s.drumsOnly=settings.source==2 || s.instrument>=performance::machine;
    s.harmony=settings.harmony;
    s.drums=settings.drums;
    s.audition=settings.audition;
    s.autoInserts=automaticInserts(settings);
    return s;
}
inline bool preferPulse(const performance::Arrangement& a, const Estimate& result)
{
    if (a.lines.size()<2 || !a.lines.front().drums || result.seconds<24.) return false;
    int kicks=0, pitched=0, rapid=0;
    std::complex<double> phase{};
    for(auto& line:a.lines)
    {
        if(line.drums)
        {
            for(auto& e:line.notes)
                if(e.key==0)
                {
                    ++kicks;
                    phase+=std::polar(1.,2.*pi*e.start*result.bpm/60000.);
                }
            continue;
        }
        if(line.family<=performance::strings && line.confidence>.65f) return false;
        for(auto& e:line.notes)
        {
            ++pitched;
            rapid+=e.end-e.start<175;
        }
    }
    return kicks>=32 && std::abs(phase)>.74*kicks && pitched>result.seconds*3.1 && rapid>.69*pitched;
}

inline var correctiveEq(const performance::Line& part)
{
    auto values=object({{"Parametric EQ Mode",100.}});
    constexpr double hz[]{55,125,300,700,1700,3900,9600};
    for(size_t i=0;i<part.eqDb.size();++i)
    {
        const auto suffix=String(int(i+1));
        auto* v=values.getDynamicObject();
        v->setProperty("Param EQ Freq "+suffix,100.*std::pow((hz[i]-20.)/19980.,.28));
        v->setProperty("Param EQ Gain "+suffix,50.+part.eqDb[i]*100./36.);
        v->setProperty("Param EQ Q "+suffix,100.*(.97-.3)/11.7);
    }
    return values;
}

struct SourceEffects
{
    fingerprint::Fingerprint scene;
    std::vector<fingerprint::Frame> levels;
};
using StemEffects=std::map<std::string,SourceEffects>;
inline performance::Insert readInsert(const var& effect)
{
    performance::Insert slot;
    slot.id=effect["id"].toString().toStdString();
    if(auto* values=effect["values"].getDynamicObject())
        for(auto& item:values->getProperties())
            slot.controls[item.name.toString().toStdString()]=float(double(item.value));
    return slot;
}

inline void identifyEffects(Settings& settings,const fingerprint::Fingerprint& scene)
{
    auto match=[](int& setting,int choice) {
        if(setting==fingerprint::automatic && choice>=0)setting=choice;
    };
    match(settings.chorus,scene.chorusProfile);
    match(settings.space,scene.spaceProfile);
    match(settings.flanger,scene.flangeProfile);
    match(settings.phaser,scene.phaseProfile);
    if(settings.chorus==fingerprint::automatic && (scene.flangeProfile>=0 || scene.phaseProfile>=0))
        settings.chorus=fingerprint::off;
}

inline bool needsMixCheck(const Settings& requested)
{
    return requested.audition && requested.source==0 && !requested.tone.custom &&
           automaticInserts(requested);
}

constexpr double mixCheckStart=.87, mixCheckEnd=.89;
inline void writeArrangement(Estimate& result,performance::Arrangement& a,Settings settings,
                             const Settings& requested,const fingerprint::Fingerprint& mixScene,
                             const std::vector<fingerprint::Frame>& mixLevels,const performance::Analysis& analysis,
                             const performance::Signal* reference,const Progress& fn,double start,
                             const String& label,const StemEffects& effects={})
{
    using namespace performance;
    using fingerprint::automatic;
    using fingerprint::off;
    const auto tps=result.bpm*8;
    const auto length=int(std::lround(tps*result.seconds));
    auto ticks=[&](int ms){return int(limit(std::round(ms*tps/1000.),0,length));};
    auto& ops=result.operations;
    result.style=String(a.style);
    result.genre=String(a.genre);
    result.genreSupport=limit(a.genreSupport);
    result.similarity=a.similarity;
    result.beatsPerBar=a.beatsPerBar;
    ops.add(object({{"op","tempo"},{"bpm",int(std::round(result.bpm))},{"numerator",a.beatsPerBar},
                    {"points",array({array({0,result.bpm}),array({length,result.bpm})})}}));
    juce::StringArray folders;
    juce::StringArray membership;
    for(auto& part:a.lines)
    {
        const auto instrument=String(instrumentName(part.family));
        const auto preset=String(programName(part.program));
        const bool low=isBass(part.family) || part.stem=="bass";
        const bool sustained=part.family==pad || part.family==strings || part.family==stringSynth || part.family==choir;
        const auto folder=String(part.stem=="vocals" ? "Vocal melody" : part.family==choir ? "Choir" :
                part.family==brass ? "Brass" : part.family==mallets ? "Mallets" :
                part.drums ? "Rhythm" : low ? "Bass" :
                isKeyboard(part.family) ? "Keys" : part.family==guitar?"Guitars":
                part.family==violin||part.family==strings||part.family==harp?"Strings":isWind(part.family)?"Winds":"Synths");
        Voice line;
        line.label=instrument.fromFirstOccurrenceOf("AI ",false,false)+" / "+preset;
        if(!instrument.startsWith("AI ")) line.label=instrument+" / "+preset;
        if(part.stem=="vocals")line.label="Vocal melody / "+preset;
        if(!part.variant.empty() && String(part.variant)!=preset)
            line.label=String(part.variant)+" / "+preset;
        line.pan=part.pan;
        line.stereo=part.width;
        line.held=sustained?1.:.35;
        // Several detector classes can resolve to the very same VEC1 pad.
        // Combine only coincident triggers, keeping flams and layers distinct.
        std::map<std::pair<int,int>,size_t> strikes;
        const bool kit=part.drums && part.family==pads && part.waveformFit<=0.f &&
                       part.voicing.empty() && !part.fingerprint.custom && !part.traced;
        for(const auto& e:part.notes)
        {
            const auto start=std::min(length-1,ticks(e.start));
            const auto duration=std::max(1,ticks(e.end)-start);
            const auto key=triggerKey(e,part.program,part.drums);
            const int velocity=std::clamp(int(std::lround(e.velocity)),1,127);
            if(kit && key>=38 && key<=43)
            {
                const auto [at,first]=strikes.try_emplace(std::make_pair(start,key),line.notes.size());
                if(!first)
                {
                    auto& hit=line.notes[at->second];
                    hit.duration=std::max(hit.duration,duration);
                    hit.velocity=std::min(127,int(std::lround(std::hypot(hit.velocity,velocity))));
                    ++part.excluded;
                    continue;
                }
            }
            line.notes.push_back({start,duration,key,velocity});
        }
        if(line.notes.empty())continue;
        if(!folders.contains(folder))
        {
            ops.add(object({{"op","folder"},{"id",folder},{"name",folder}}));
            folders.add(folder);
        }
        const int track=result.tracks++;
        auto addTrack=object({{"op","track"},{"name",line.label},{"instrument",instrument}});
        // A real factory program restores hidden controls and sample banks as
        // well as the visible knobs. VEC1 exposes its kit as a parameter.
        if(part.family!=pads)addTrack.getDynamicObject()->setProperty("preset",programIndex(part.program));
        ops.add(addTrack);
        auto params=object({});
        for(auto& [key,value]:part.parameters)
            params.getDynamicObject()->setProperty(String(key),limit(value,0.,100.));
        if(!part.parameters.empty())ops.add(object({{"op","params"},{"track",track},{"values",params}}));
        membership.add(folder);
        groove::patterns(result,line,track,length);
        const auto role=part.drums?fingerprint::Role::drums:low?fingerprint::Role::bass:
            sustained?fingerprint::Role::pad:fingerprint::Role::melody;
        const auto found=effects.find(part.stem);
        const auto& scene=found==effects.end()?mixScene:found->second.scene;
        const auto& levels=found==effects.end()?mixLevels:found->second.levels;
        const auto local=fingerprint::measure(levels,&line,tps);
        auto fx=found==effects.end()?settings:requested;
        if(found!=effects.end())identifyEffects(fx,scene);
        const auto similarity=part.similarity>0?part.similarity:a.similarity;
        // The factory patch can already include a room or modulation.
        // Do not double those effects unless an independent return is
        // measured. Explicit user overrides take precedence over inference.
        if(requested.delay==automatic && (!scene.measured || similarity>.94f || part.drums || low)) fx.delay=off;
        if(requested.space==automatic && (scene.spaceProfile<0 || similarity>.88f || part.drums || low))fx.space=off;
        if(requested.chorus==automatic && (scene.chorusProfile<0 || similarity>.88f || part.drums || low))fx.chorus=off;
        if(requested.phaser==automatic && (scene.phaseProfile<0 || similarity>.88f || part.drums || low))fx.phaser=off;
        if(requested.flanger==automatic && (scene.flangeProfile<0 || similarity>.88f || part.drums || low))fx.flanger=off;
        if(requested.dynamics==automatic && part.dynamics<.07f)fx.dynamics=off;
        if(a.adagio || part.parameters.count("Lead Expression") || part.resonantPhrase)
        {
            // Desk spread and measured texture already include the source ambience.
            if(requested.delay==automatic)fx.delay=off;
            if(requested.chorus==automatic)fx.chorus=off;
            if(requested.space==automatic)fx.space=off;
            if(requested.flanger==automatic)fx.flanger=off;
            if(requested.phaser==automatic)fx.phaser=off;
        }
        // Keep the auditioned inserts in signal-flow order. Profile
        // selection for an absent effect must not delete a measured
        // compressor, gated room or non-linear stage in the preset.
        Array<var> chain,extra;
        bool hasEq=false,hasCompressor=false;
        for(auto& original:part.presetInserts)
        {
            const auto name=String(original.id);
            auto knobs=object({});
            for(auto& [id,value]:original.controls)
                knobs.getDynamicObject()->setProperty(String(id),limit(value,0.,100.));
            chain.add(object({{"id",name},{"values",knobs}}));
            if(name=="AI Parametric EQ")hasEq=true;
            if(name=="AI Compressor"){hasCompressor=true;fx.dynamics=off;}
            if(name=="AI Delay")fx.delay=off;
            if(name=="AI Reverb" || name=="AI Gated Room")fx.space=off;
            if(name=="AI Chorus")fx.chorus=off;
            if(name=="AI Flanger")fx.flanger=off;
            if(name=="AI Phaser")fx.phaser=off;
        }
        if(!hasEq)extra.add(object({{"id","AI Parametric EQ"},{"values",correctiveEq(part)}}));
        auto reportFX=fingerprint::apply(extra,fx,scene,local,line,track);
        for(auto& insert:chain)
        {
            const auto id=insert["id"].toString();
            auto& details=*reportFX.getDynamicObject();
            if(id=="AI Delay")
            {
                details.setProperty("delay","Preset delay");
                details.setProperty("timing","preset");
                details.setProperty("left_ms",50.+11.5*double(insert["values"]["Delay Time"]));
                details.setProperty("right_ms",50.+11.5*double(insert["values"]["Delay Right Time"]));
            }
            if(id=="AI Chorus")details.setProperty("chorus","Preset chorus");
            if(id=="AI Reverb" || id=="AI Gated Room")details.setProperty("reverb",id.substring(3));
            if(id=="AI Flanger")details.setProperty("flanger","Preset flanger");
            if(id=="AI Phaser")details.setProperty("phaser","Preset phaser");
        }
        result.matches.add(reportFX);
        if(fx.dynamics==automatic)
            extra.add(object({{"id","AI Compressor"},{"values",object({{"Threshold",71.-19.*part.dynamics},
                            {"FX Mix",15.+54.*part.dynamics},{"Makeup Gain",.5}})}}));
        if(hasCompressor)
            result.dynamics.add(object({{"track",track},{"model","Preset compressor"},{"mode","preset"}}));
        else
            fingerprint::compress(extra,fx,result,track,local,role);
        chain.addArray(extra);
        for(auto& effect:chain)part.inserts.push_back(readInsert(effect));
        ops.add(object({{"op","fx"},{"track",track},{"chain",var(chain)}}));
        auto entry=object({{"track",track},{"instrument",instrument},{"preset",preset},
                          {"notes",int(line.notes.size())},{"support",limit(part.confidence)},
                          {"auditions",part.previews},{"adjustments",params},{"gain_db",db(part.gain)},
                          {"candidates",toneList(part)},{"stem",part.stem.empty()?String("mix"):String(part.stem)},
                          {"source_fit",limit(part.similarity)}});
        if(part.spectralTrials>0)
            entry.getDynamicObject()->setProperty("spectral_search",object({
                {"trials",part.spectralTrials},{"before_loss",part.spectralBefore},
                {"after_loss",part.spectralAfter}}));
        if(part.contribution>=0)
            entry.getDynamicObject()->setProperty("mix_error_reduction",part.contribution);
        if(part.responseVotes)
        {
            auto& info=*entry.getDynamicObject();
            info.setProperty("response_support",part.responseSupport);
            info.setProperty("response_hits",part.responseVotes);
            if(!part.variant.empty())info.setProperty("response_patch",String(part.variant));
        }
        if(!part.drums)
        {
            if(!part.profiles.empty())
            {
                Array<var> auditions;
                for(auto& q:part.profiles)
                    auditions.add(object({{"name",String(q.name)},{"preset",String(programName(q.program))},
                                          {"distance",q.distance},{"audition_fit",limit(q.similarity)},
                                          {"selected",part.variant==q.name && part.program==q.program}}));
                entry.getDynamicObject()->setProperty("profile_auditions",auditions);
            }
            auto f=part.fingerprint;
            f.program=part.program;
            f.name=part.variant.empty()?programName(part.program):part.variant;
            entry.getDynamicObject()->setProperty("fingerprint",describeTone(f));
            if(auto evidence=playerList(part);evidence.size())
                entry.getDynamicObject()->setProperty("timbre",evidence);
        }
        result.instruments.add(entry);
    }
    expect(result.notes>0,"No clear notes or drum hits detected.");
    const bool verify=needsMixCheck(requested) && a.similarity>0.f;
    if(settings.audition)
        performance::master(analysis,a,[&](double p){
            progress(fn,start+((verify?mixCheckStart:mixCheckEnd)-start)*p,label);
        });
    result.similarity=a.similarity;
    for(int i=0;i<result.tracks;++i)
    {
        const auto& part=a.lines[size_t(i)];
        double high=1.;
        for(auto& point:part.contour)high=std::max(high,double(point.second));
        const double fader=limit(part.gain,.16,std::min(1.18,1.5/high));
        const auto gainDb=limit(db(part.gain/fader),-48.,24.);
        ops.add(object({{"op","mix"},{"track",i},{"volume",fader},{"gain_db",gainDb},
                        {"pan",part.pan},{"folder",membership[i]}}));
        auto* info=result.instruments.getReference(i).getDynamicObject();
        info->setProperty("gain_db",db(part.gain));
        info->setProperty("volume_points",int(part.contour.size()));
        info->setProperty("pitch_points",int(part.bends.size()));
        if(part.recovered)info->setProperty("recovered_onsets",part.recovered);
        if(part.aligned)info->setProperty("aligned_onsets",part.aligned);
        if(part.excluded)info->setProperty("excluded_onsets",part.excluded);
        auto lane=[&](const auto& curve,const String& target,double scale,double maximum)
        {
            if(curve.size()<2)return;
            Array<var> points;
            int previous=-1;
            for(auto [ms,value]:curve)
            {
                const auto time=ticks(ms);
                if(time==previous)points.removeLast();
                points.add(array({time,limit(value*scale,0.,maximum)}));
                previous=time;
            }
            ops.add(object({{"op","automation"},{"track",i},{"target",target},{"points",var(points)}}));
        };
        lane(part.contour,"volume",fader,1.5);
        lane(part.bends,"vsti_parameter:Pitch Offset",1.,100.);
        if(!part.motion.empty())
        {
            auto counts=object({});
            for(const auto& [name,curve]:part.motion)
            {
                lane(curve,"vsti_parameter:"+String(name),1.,100.);
                counts.getDynamicObject()->setProperty(String(name),int(curve.size()));
            }
            info->setProperty("instrument_motion",counts);
        }
    }
    ops.add(object({{"op","master"},{"volume",a.master},{"ceiling_db",-1.},
                    {"stereo_width",settings.masterWidth?a.width:1.f}}));
    ops.add(object({{"op","range"},{"start",0},{"end",length}}));
    if(verify)
    {
        result.feedback=matchMix(ops,analysis,a,reference,result.bpm,settings.masterWidth,[&](double p,const String& message){
            progress(fn,mixCheckStart+(mixCheckEnd-mixCheckStart)*p,message);
        });
        if(bool(result.feedback["accepted"]))
            for(auto& op:ops)
            {
                if(op["op"].toString()=="automation" && op["target"].toString()=="volume")
                    result.instruments.getReference(int(op["track"])).getDynamicObject()->setProperty(
                        "volume_points",op["points"].getArray()->size());
                if(op["op"].toString()=="params")
                    result.instruments.getReference(int(op["track"])).getDynamicObject()->setProperty(
                        "adjustments",op["values"]);
            }
    }
}
} // namespace aims::rebuild
