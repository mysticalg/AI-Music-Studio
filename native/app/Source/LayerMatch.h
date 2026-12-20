#pragma once

// Included alongside the offline audition helpers in RenderMatch.cpp.
// Render and compare the independent parts against the accompaniment
// itself. A loud kick or bass must not vote on the timbre of the strings.
bool matchEnsemble(const Signal& pcm,const Analysis& a,const Selection& options,
                   const Arrangement& rhythm,Arrangement& song,const Report& report)
{
    if(!options.audition || options.instrument>=0 || options.solo || options.drumsOnly ||
       options.requested.custom || !options.library.empty() || !options.harmony ||
       pcm.fullBand.size()<270 || a.spectrum.empty() || song.lines.empty())return false;
    const int n=int(a.spectrum.size());
    ensemble::Spectrum spectrum;
    ensemble::Parts parts;
    parts.duration=int(pcm.mid.size()*1000LL/rate);
    if(options.bpm>=50. && options.bpm<=220.)
    {
        const auto beat=60000./options.bpm;
        double x=0,y=0;
        int count=0;
        for(const auto& line:rhythm.lines)if(line.drums)
            for(const auto& note:line.notes)if(triggerKey(note,line.program,true)==36)
            {
                const auto phase=2.*std::numbers::pi*note.start/beat;
                x+=std::cos(phase);
                y+=std::sin(phase);
                ++count;
            }
        if(count>=8 && std::hypot(x,y)>.72*count)
        {
            parts.pulseFrames=float(beat/20.);
            parts.phaseFrames=float(std::atan2(y,x)/(2.*std::numbers::pi)*parts.pulseFrames);
        }
    }
    if(!spectrum.measure(pcm,[&](double p){if(report)report(.09*p);}) ||
       !ensemble::melody(spectrum,parts) || !ensemble::harmony(spectrum,parts))return false;
    ensemble::resonances(spectrum,parts);
    if(parts.chimes.notes.empty() && parts.chordDecay<.25f)return false;
    if(report)report(.14);

    // Compare complete short passages. On a longer arrangement make
    // sure the audition includes a real entry for every proposed voice.
    std::vector<Segment> regions;
    if(n<=1620)regions.push_back({0,n});
    else
    {
        auto include=[&](int t)
        {
            const int start=std::clamp(t-30,0,n-206);
            for(auto& region:regions)if(std::abs(region.start-start)<137)return;
            regions.push_back({start,206});
        };
        for(auto* part:{&parts.bowed,&parts.chimes,&parts.bed})
            if(!part->notes.empty())
            {
                include(part->notes.front().start/20);
                include(part->notes[part->notes.size()/2].start/20);
            }
        for(int j=1;j<=6 && regions.size()<7;++j)include(n*j/7);
        std::sort(regions.begin(),regions.end(),[](auto x,auto y){return x.start<y.start;});
    }
    const auto spread=float(ambience::diffuse(pcm,regions));
    const bool wide=options.autoInserts && spread>.26f;
    Objective target(a,regions,1,wide);
    Comparisons batch;
    for(auto& part:song.lines)batch.add(part,part.program,part.parameters,&part.presetInserts);
    struct Group {int role;const std::vector<Insert>* effects;};
    std::vector<Group> groups;
    std::array<Line*,3> voices{&parts.bowed,&parts.bed,&parts.chimes};
    std::vector<Insert> sweep{{"AI Phaser",{{"FX Mix",15.f+27.f*parts.motion},
        {"FX Rate",.97f+1.15f*parts.motion},{"FX Intensity",64.f},
        {"FX Colour",24.f},{"FX Spread",46.f}}}};
    const std::vector<Insert> stringsRack{ambience::ensemble(cap(88.f*spread,20.f,69.f))};
    const std::vector<Insert> bellsRack{ambience::ensemble(cap(57.f*spread,10.f,44.f))};
    if(wide)sweep.push_back(ambience::ensemble(cap(82.f*spread,17.f,66.f)));
    auto add=[&](int role,int family,std::initializer_list<std::string_view> programs,
                 const Parameters& edits,const std::vector<Insert>* rack=nullptr)
    {
        if(voices[role]->notes.empty())return;
        for(int i=0;i<programCount();++i)
        {
            if(programFamily(i)!=family ||
               std::find(programs.begin(),programs.end(),programName(i))==programs.end())continue;
            batch.add(*voices[role],i,edits,rack);
            groups.push_back({role,rack});
        }
    };
    Parameters arco{{"Amp Attack",.28f},{"Amp Sustain",96.f},{"Amp Release",.91f},
                    {"Reverb Mix",0.f},{"Delay Send",0.f},{"FX Mix",3.5f}};
    add(0,strings,{"Recorded Violin Section","Recorded Viola Section","Chamber Ensemble"},arco,
        wide?&stringsRack:nullptr);
    add(0,violin,{"Recorded Solo Bow","Solo Legato","Expressive Vibrato","Studio Section"},arco,
        wide?&stringsRack:nullptr);

    Parameters padEdits{{"Amp Attack",.90f},{"Amp Sustain",91.f},{"Amp Release",1.6f},
                        {"Amp Decay",3.2f},{"Reverb Mix",0.f},{"Delay Send",0.f},
                        {"Resonance",8.f},{"Cutoff",4.6f},{"FX Mix",3.f}};
    add(1,pad,{"Warm Pad","Analog Pad","Slow Sweep"},padEdits);
    const bool moving=options.autoInserts && parts.motion>.19f;
    if(moving)add(1,pad,{"Warm Pad","Analog Pad","Slow Sweep"},padEdits,&sweep);
    // A phased tine piano can look like a pad once the short contact
    // sound is masked. Test the actual decay through a moving filter.
    Parameters tines{{"Amp Attack",.094f},{"Amp Release",1.45f},
                      {"Amp Decay",10.5f},{"Amp Sustain",91.f-26.f*parts.chordDecay},
                      {"Cutoff",8.3f},{"FX Mix",0.f},{"Reverb Mix",0.f},{"Delay Send",0.f}};
    add(1,electricPiano,{"Stage Tines","Reed Combo","Mellow Suitcase","Recorded FM Tines","Bright Dyno"},
        tines,moving?&sweep:wide?&stringsRack:nullptr);
    if(moving)add(1,electricPiano,{"Stage Tines","Mellow Suitcase"},tines);
    if(!parts.chimes.notes.empty())
    {
        Parameters bar{{"Amp Attack",.024f},{"Amp Sustain",82.f},
            {"Mallet Hardness",88.f},{"Bar Damping",22.f},{"Cutoff",47.f},
            {"Amp Decay",1.6f+2.2f*parts.ring},{"Amp Release",1.1f+2.7f*parts.ring},
            {"Reverb Mix",0.f},{"FX Mix",0.f},{"Delay Send",0.f},{"Tremolo",2.f}};
        // The detector has already established a fourth harmonic
        // and a detached upper mode. Compare bars with those ratios.
        add(2,mallets,{"Recorded Vibes","Concert Vibraphone"},bar,wide?&bellsRack:nullptr);
        for(const auto& tone:references())if(tone.name=="Chime Bars")
        {
            auto f=tone;
            f.modes.front().ratio=parts.barRatio;
            f.modes.front().amplitude=.49f;
            f.partials[4]=.38f;
            f.damping=.52f;
            f.decay=.22f;
            auto edits=voiceParameters(f,87.f);
            edits.insert(bar.begin(),bar.end());
            add(2,mallets,{"Concert Vibraphone"},edits,wide?&bellsRack:nullptr);
        }
    }
    const auto count=song.lines.size();
    auto takes=batch.listen(regions,[&](double p){if(report)report(.14+.8*p);});
    Trials old,proposed(voices.size());
    std::array<std::vector<const std::vector<Insert>*>,3> racks;
    for(size_t i=0;i<takes.size();++i)
    {
        auto& take=takes[i];
        target.evaluate(take);
        if(take.power<1.e-10)continue;
        if(i<count){old.emplace_back().push_back(std::move(take));continue;}
        const auto [role,rack]=groups[i-count];
        if(rack==&sweep)take.preference=-.006*parts.motion;
        if(role==1 && programFamily(take.program)==electricPiano)
            take.preference+=.10*(.20-parts.chordDecay);
        if(role==1 && programFamily(take.program)==pad)
            take.preference+=.075*std::max(0.f,parts.chordDecay-.17f);
        if(role==2 && take.adjustments.count("Mode 1 Ratio"))
        {
            take.profile="Chime Bars";
            take.preference=-.009;
        }
        proposed[role].push_back(std::move(take));
        racks[role].push_back(rack);
    }
    if(proposed.back().empty())proposed.pop_back();
    if(old.empty() || proposed[0].empty() || proposed[1].empty())return false;
    const auto prior=compare(target,old);
    const auto mix=compare(target,proposed);
    if(mix.error+.005>=prior.error || mix.error>.73)return false;
    std::vector<Line> selected;
    for(size_t i=0;i<proposed.size();++i)
    {
        auto& line=*voices[i];
        auto& chosen=proposed[i][mix.indices[i]];
        const float share=float(square(mix.gain[i])*chosen.power/target.norm);
        if(share<.0008f){if(i<2)return false;continue;}
        line.family=programFamily(chosen.program);
        line.stem=options.stem;
        line.previews=int(proposed[i].size());
        line.confidence=.81f;
        line.isolatedContour=true;
        for(auto& test:proposed[i])
        {
            const auto score=cap(float(dot(test.features,target.source)/std::sqrt(test.power*target.norm)));
            line.choices.push_back({test.program,score,score});
        }
        trackMix(line,chosen,residual(target,proposed,mix,i),mix.gain[i],mix.error);
        if(auto* rack=racks[i][mix.indices[i]])line.presetInserts=*rack;
        line.fingerprint=measured(line.program,line.notes[line.notes.size()/2].key);
        if(!chosen.profile.empty())
            for(const auto& f:references())if(f.name==chosen.profile)
            {
                line.fingerprint=f;
                line.fingerprint.modes.front().ratio=parts.barRatio;
            }
        addControls(line);
        selected.push_back(std::move(line));
    }
    song.lines=std::move(selected);
    song.layered=true;
    song.similarity=cap(float(1.-mix.error));
    if(report)report(1.);
    return true;
}
