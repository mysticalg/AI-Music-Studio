#pragma once

// A repeated kick provides another time reference, particularly when
// the bass plays between the kicks. Use the existing rhythm specialists
// to propose notes and controls. The separated players still have to
// outperform the general transcription on the same passages of audio.
namespace aims::rebuild::stems
{
struct PatternAlternatives
{
    performance::Arrangement kit,bass,keys;
    String genre;
    float evidence=0;
    int substitutions=0;

    static void effect(performance::Line& line,const String& name,const var& parameters)
    {
        auto& insert=line.presetInserts.emplace_back();
        insert.id=name.toStdString();
        if(auto* knobs=parameters.getDynamicObject())
            for(auto& pair:knobs->getProperties())
                insert.controls[pair.name.toString().toStdString()]=float(double(pair.value));
    }

    static void automate(performance::Line& line,const String& parameter,
                         const std::map<int,double>& points,double tps)
    {
        if(points.size()<2 || line.drums)return;
        auto& out=parameter=="Pitch Offset"?line.bends:line.motion[parameter.toStdString()];
        for(auto [tick,value]:points)
        {
            const int ms=int(std::round(tick*1000./tps));
            if(!out.empty() && ms==out.back().first)out.pop_back();
            out.emplace_back(ms,float(limit(value,0.,100.)));
        }
    }

    static performance::Line performanceLine(const Part& src,double tps,const String& instrument,
                                              const String& colour,const var& parameters,double pan,
                                              float confidence,bool drums,bool low)
    {
        using namespace performance;
        Line line;
        line.family=-1;
        if(src.notes.empty())return line;
        const auto index=drums?int(std::lround(double(parameters["Drum Kit"])*.1)):0;
        int program=-1;
        for(int i=0;i<programCount();++i)
        {
            if(instrument!=instrumentName(programFamily(i)))continue;
            if(programIndex(i)==index && program<0)program=i;
            if(!drums && colour.equalsIgnoreCase(programName(i))){program=i;break;}
        }
        if(program<0)return line;
        line.family=programFamily(program);
        line.program=program;
        line.stem=drums?"drums":low?"bass":"other";
        line.drums=drums;
        line.variant=colour.toStdString();
        line.confidence=confidence;
        line.pan=float(limit(pan,-.9,.9));
        line.choices.push_back({program,confidence});
        if(auto* values=parameters.getDynamicObject())
            for(const auto& item:values->getProperties())
                line.voicing[item.name.toString().toStdString()]=float(double(item.value));
        for(const auto& n:src.notes)
        {
            if(n.duration<=0 || n.key<0 || n.key>127)continue;
            Played e;
            e.key=n.key;
            if(drums)
            {
                constexpr int kinds[]{0,0,2,2,3,1,4,5,10,9,13,14,11,6,6,7,8,8,15,15,15,15,15};
                if(n.key<36 || n.key>=36+int(std::size(kinds)))continue;
                e.key=kinds[n.key-36];
                e.padKey=n.key;
                e.padProgram=program;
            }
            e.start=int(std::lround(1000.*n.start/tps));
            e.end=e.start+std::max(1,int(std::lround(1000.*n.duration/tps)));
            e.velocity=float(n.velocity);
            e.confidence=confidence;
            e.pan=line.pan;
            line.notes.push_back(e);
        }
        return line;
    }

    void add(performance::Line line)
    {
        if(line.notes.empty())return;
        auto& group=line.drums?kit:line.stem=="bass"?bass:keys;
        group.lines.push_back(std::move(line));
    }

    // Require coincidence with real anchors in the isolated rhythm.
    bool anchored(const performance::Line& isolated) const
    {
        int total=0,same=0;
        for(const auto& line:kit.lines)
            for(const auto& e:line.notes)
            {
                if(e.key!=0 && e.key!=2)continue;
                ++total;
                auto at=std::lower_bound(isolated.notes.begin(),isolated.notes.end(),e.start-41,
                                          [](const auto& n,int t){return n.start<t;});
                for(;at!=isolated.notes.end() && at->start<=e.start+41;++at)
                    if(at->key==e.key || (e.key==2 && at->key==3)){++same;break;}
            }
        return same>=3 && same*5>=total*2;
    }

    void grooved(const Audio& pcm,const std::vector<Slice>& raw,const performance::Line& isolated,
                 Estimate& details,const Progress& fn,bool autoInserts)
    {
        groove::Scan scan;
        scan.analyse(pcm,raw,fn);
        if(scan.genre<0)return;
        scan.accents(fn);
        const bool funk=scan.genre==1;
        groove::Parts layers(scan,details,true);
        if(funk)
        {
            layers.funkParts();
            layers.details();
        }
        else layers.breaksParts(pcm);
        std::optional<PadMap> padMap;
        if(!funk)padMap.emplace();
        genre=funk ? "Synth funk" : "Electronic breakbeat";
        evidence=float(scan.confidence);
        for(auto& src:layers.lines)
        {
            if(src.notes.empty())continue;
            src.clean();
            const bool drums=src.role==groove::Role::drums,low=src.role==groove::Role::bass;
            auto params=src.patch["values"];
            if(drums && padMap)padMap->resolve(params,details);
            auto part=performanceLine(src,src.tps,src.patch["instrument"].toString(),
                                      src.patch["caption"].toString(),params,double(src.patch["pan"]),
                                      evidence,drums,low);
            for(const auto& [name,points]:src.envelopes)
                if(name.startsWith("vsti_parameter:"))
                    automate(part,name.fromFirstOccurrenceOf(":",false,false),points,src.tps);
            if(autoInserts)
                if(auto* chain=src.patch["chain"].getArray())
                    for(auto& item:*chain)
                        effect(part,item["id"].toString(),item["values"]);
            add(std::move(part));
        }
        if(kit.lines.size()<2 || !anchored(isolated))*this={};
    }

    void sequenced(const Audio& pcm,const std::vector<Slice>& raw,const performance::Line& isolated,
                   const std::vector<float>& pulseAudio,double rms,Estimate& details,const Progress& fn,
                   bool autoInserts)
    {
        if(details.seconds<24. || details.bpm<94. || details.bpm>196.)return;
        const auto count=int(std::count_if(isolated.notes.begin(),isolated.notes.end(),
                                          [](const auto& note){return note.key==0;}));
        const auto tps=details.bpm*8;
        const int length=int(std::lround(tps*details.seconds));
        const auto kicks=recurringKicks(pulseAudio,std::max(count,int(details.seconds*details.bpm/60)),fn);
        const pulse::Clock clock(tps,kicks,details.seconds);
        if(clock.ms.empty() || clock.strength<.53 || kicks.size()<details.seconds*.87)return;
        Part drums;
        for(const auto ms:kicks)
        {
            const auto at=int(std::lround(ms*tps*.001));
            drums.add(at,std::min(length,at+85),36,.95,true);
        }
        pulse::percussion(drums,raw,clock,tps,length);
        if(drums.notes.empty())return;
        evidence=float(clock.strength);
        auto params=pulse::kitParameters();
        PadMap().resolve(params,details);
        add(performanceLine(drums,tps,"AI VEC1 Drum Pads","Sequenced kit",params,0.,evidence,true,false));
        if(!anchored(isolated)){*this={};return;}
        // This transcription removes a measured pulse in place, so keep
        // the full input available for all subsequent comparisons.
        auto copy=pcm;
        auto voices=transcribe(copy,kicks,rms,true,tps,length,fn,true);
        if(voices.empty()){*this={};return;}
        for(auto& src:voices)
        {
            const bool low=src.label.contains("Bass /");
            auto line=performanceLine(src,tps,"Virus Synth",src.label.fromLastOccurrenceOf(" / ",false,false),
                                      src.patch,src.pan,evidence,false,low);
            auto copyLane=[&](const String& name,const Array<var>& points)
            {
                std::map<int,double> values;
                for(auto& point:points)values[int(point[0])]=double(point[1]);
                automate(line,name,values,tps);
            };
            copyLane("Pitch Offset",src.bends);
            copyLane("Cutoff",src.filter);
            copyLane("LFO1 Rate",src.rates);
            copyLane("LFO1 Amount",src.depths);
            if(double(src.patch["FX Mix"])>.1)
            {
                copyLane("FX Mix",src.wet);
                copyLane("FX Intensity",src.texture);
            }
            if(src.seed>=0 && autoInserts)
                pulse::design([&](String id,var values){effect(line,id,values);},src,details.bpm);
            line.width=float(src.stereo);
            add(std::move(line));
        }
        genre="Trance / electronic sequence";
    }

    void analyse(const Audio& pcm,const std::vector<Slice>& raw,const performance::Line& isolated,
                 const std::vector<float>& pulseAudio,double rms,double seconds,double bpm,const Progress& fn,
                 bool autoInserts)
    {
        Estimate details;
        details.seconds=seconds;
        details.bpm=bpm;
        grooved(pcm,raw,isolated,details,fn,autoInserts);
        if(kit.lines.empty())
        {
            details.kitFallbacks=0;
            sequenced(pcm,raw,isolated,pulseAudio,rms,details,fn,autoInserts);
        }
        if(!kit.lines.empty())substitutions=details.kitFallbacks;
    }

    performance::Arrangement* candidate(const String& source)
    {
        if(source=="drums" && !kit.lines.empty())return &kit;
        if(source=="bass" && !bass.lines.empty())return &bass;
        if(source=="other" && !keys.lines.empty())return &keys;
        return nullptr;
    }

    // Short bass articulations may be too brief for the fundamental to
    // settle. Reconcile the independently decoded subdivision and pitch
    // against the isolated attack, preserving the measured sound.
    performance::Arrangement bassPhrases(const performance::Arrangement& measured,float& agreement) const
    {
        using namespace performance;
        if(bass.lines.empty() || bass.lines.size()>2 || measured.lines.size()!=1 || evidence<.58f)return {};
        const auto& lead=measured.lines.front();
        const auto& pattern=bass.lines.front();
        if(std::any_of(lead.notes.begin(),lead.notes.end(),[](const auto& e){return e.slide && e.end-e.start>400;}) ||
           lead.notes.size()<7 || pattern.notes.size()<7 ||
           lead.notes.size()*2<pattern.notes.size() || pattern.notes.size()*2<lead.notes.size())return {};
        auto matched=[&](const Played& e)
        {
            const Played* best=nullptr;
            auto at=std::lower_bound(lead.notes.begin(),lead.notes.end(),e.start-46,
                                     [](auto& a,int t){return a.start<t;});
            int distance=56;
            for(;at!=lead.notes.end() && at->start<=e.start+46;++at)
            {
                const int d=std::abs(at->start-e.start)+std::min(44,7*std::abs(at->key-e.key));
                if(d<distance){distance=d;best=&*at;}
            }
            return best;
        };
        std::vector<int> offsets;
        int common=0;
        for(auto& e:pattern.notes)
            if(auto near=matched(e);near && near->key==e.key)
            {
                ++common;
                offsets.push_back(near->start-e.start);
            }
        agreement=2.f*common/float(lead.notes.size()+pattern.notes.size());
        if(common<5 || agreement<.59f)return {};
        std::sort(offsets.begin(),offsets.end());
        const int shift=std::clamp(offsets[offsets.size()/2],-16,16);
        Arrangement result;
        result.lines.push_back(lead);
        auto& part=result.lines.front();
        part.choices={{lead.program,lead.confidence}};
        part.voicing=lead.parameters;
        part.parameters.clear();
        part.referencePower.clear();
        part.contour.clear();
        part.eqDb.fill(0);
        part.aligned=part.excluded=part.recovered=0;
        // Two players can double one line. Their gates, timbres and
        // transient offsets are independent even at the same pitch.
        const bool doubling=bass.lines.size()==2 && agreement>.73f;
        if(!doubling)
        {
            part.bends.clear();
            part.notes.clear();
            for(auto note:pattern.notes)
            {
                const auto* near=matched(note);
                auto delta=shift;
                if(near && std::abs(near->start-note.start-shift)<22)
                {
                    delta=near->start-note.start;
                    if(near->key==note.key)++part.aligned;
                    note.velocity=.72f*near->velocity+.28f*note.velocity;
                }
                const auto gate=note.end-note.start;
                note.start=std::max(0,note.start+delta);
                note.end=note.start+gate;
                if(near && std::abs(near->end-note.end)<41)note.end=std::max(note.start+22,near->end);
                if(!part.notes.empty())
                {
                    auto& previous=part.notes.back();
                    if(note.start<=previous.start+2)continue;
                    previous.end=std::min(previous.end,note.start-1);
                }
                part.notes.push_back(note);
            }
            part.recovered=int(part.notes.size())-part.aligned;
            part.excluded=int(lead.notes.size())-part.aligned;
            return result;
        }
        auto second=bass.lines.back();
        second.choices={{second.program,second.confidence}};
        second.voicing=second.parameters;
        second.parameters.clear();
        second.referencePower.clear();
        second.contour.clear();
        second.eqDb.fill(0);
        for(auto& note:second.notes)
        {
            if(auto near=matched(note);near && std::abs(near->start-note.start)<24 && near->key==note.key)
            {
                const auto gate=std::clamp(note.end-note.start,14,near->end-near->start+14);
                note.start=near->start+2;
                note.end=note.start+gate;
            }
        }
        result.lines.push_back(std::move(second));
        return result;
    }

    // Match independently transcribed parts to recorded pad responses.
    // The attack measurement is more precise, while a trained player can
    // still hear some quiet articulations under a louder coincident hit.
    performance::Arrangement reinforce(const performance::Arrangement& measured, float& overlap) const
    {
        using namespace performance;
        if(kit.lines.empty() || measured.lines.empty() || evidence<.6f)return {};
        auto result=measured;
        auto find=[](const Line& part,const Played& e,int tolerance)
        {
            auto at=std::lower_bound(part.notes.begin(),part.notes.end(),e.start-tolerance,
                                     [](const auto& a,int t){return a.start<t;});
            for(;at!=part.notes.end() && at->start<=e.start+tolerance;++at)
                if(at->padKey==e.padKey)return &*at;
            return static_cast<const Played*>(nullptr);
        };
        size_t seen=0,shared=0,added=0;
        std::vector<bool> used(measured.lines.size());
        for(auto& voice:kit.lines)
        {
            seen+=voice.notes.size();
            size_t winner=measured.lines.size(),common=0;
            float best=0;
            for(size_t j=0;j<measured.lines.size();++j)
            {
                auto& part=measured.lines[j];
                if(used[j] || !part.responseVotes || part.voicing.empty() || part.program!=voice.program)continue;
                size_t match=0;
                for(auto& e:voice.notes)if(find(part,e,24))++match;
                const float score=2.f*match/(part.notes.size()+voice.notes.size())/
                    (1.f+.64f*std::abs(part.pan-voice.pan));
                if(score>best){winner=j;best=score;common=match;}
            }
            if(best<.44f || common<3)continue;
            used[winner]=true;
            const auto& part=measured.lines[winner];
            auto& revoiced=result.lines[winner];
            shared+=common;
            if(common*2<voice.notes.size() || std::abs(part.pan-voice.pan)>.42f)continue;
            std::array<int,128> notes{},matches{};
            for(auto& e:voice.notes)
            {
                if(e.padKey<36 || e.padKey>58)continue;
                ++notes[size_t(e.padKey)];
                if(find(part,e,24))++matches[size_t(e.padKey)];
            }
            for(auto e:voice.notes)
            {
                if(e.padKey<36 || e.padKey>58 || find(part,e,39))continue;
                const auto k=size_t(e.padKey);
                if(matches[k]<3 || matches[k]*3<notes[k])continue;
                e.pan=part.pan;
                e.velocity*=.91f;
                e.confidence*=.78f;
                revoiced.notes.push_back(e);
                ++added;
            }
            std::stable_sort(revoiced.notes.begin(),revoiced.notes.end(),
                             [](auto& a,auto& b){return a.start<b.start;});
        }
        overlap=float(shared)/std::max<size_t>(1,seen);
        if(overlap<.54f || added<3)return {};
        for(auto& part:result.lines)
        {
            part.parameters.clear();
            part.referencePower.clear();
            part.contour.clear();
            part.eqDb.fill(0);
        }
        if(result.lines.size()==1 && overlap>.67f && result.lines.front().notes.size()>=48)
        {
            // Quantised and loose layers can strike both hats at once.
            // Use separate players to avoid a closed hat choking an
            // independent open one and to fit their velocities separately.
            constexpr const char* names[]{"Kick","Backbeat","Closed hat","Open hat","Cymbals and percussion"};
            const auto& performance=result.lines.front();
            Arrangement split;
            for(int group=0;group<5;++group)
            {
                Line piece=performance;
                std::erase_if(piece.notes,[&](const Played& e){
                    const auto id=e.key==0?0:e.key<4?1:e.key==4?2:e.key==5?3:4;
                    return id!=group;
                });
                if(piece.notes.empty())continue;
                piece.recovered=piece.responseVotes=int(piece.notes.size());
                piece.variant+=" / ";
                piece.variant+=names[group];
                split.lines.push_back(std::move(piece));
            }
            if(split.lines.size()>=3)return split;
        }
        return result;
    }

    // When a private drum slot is absent the substitute sound will have
    // a different attack and level. Audition a fresh kit per section of
    // the percussion using the same onsets as the sequencer detected.
    performance::Arrangement remapKit(const performance::Line& isolated) const
    {
        using namespace performance;
        Arrangement result;
        if(kit.lines.size()!=1 || isolated.choices.empty())return result;
        const auto& part=kit.lines.front();
        constexpr const char* titles[]{"Kick","Backbeat","Hi-hats","Cymbals"};
        for(int k=0;k<int(std::size(titles));++k)
        {
            Line line;
            line.family=isolated.family;
            line.drums=true;
            line.program=isolated.program;
            line.confidence=isolated.confidence;
            line.stem="drums";
            line.variant=titles[k];
            line.choices=isolated.choices;
            for(auto note:part.notes)
            {
                const int section=note.key==0?0:note.key<4?1:note.key<=5?2:3;
                if(k!=section)continue;
                note.padKey=note.padProgram=-1;
                line.notes.push_back(note);
            }
            if(!line.notes.empty())result.lines.push_back(std::move(line));
        }
        if(result.lines.size()<2)return {};
        return result;
    }
};
} // namespace aims::rebuild::stems
