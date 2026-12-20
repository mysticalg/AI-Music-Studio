#pragma once

// A stem separator can remove a sampled vowel ensemble from an otherwise
// instrumental score. Only consider sustained, simultaneous, slowly changing
// harmonies in what is missing. Never open a disabled stem, transcribe a lead
// singer, or feed the difference signal into playback.
namespace vowel
{
inline bool harmonies(const ensemble::Spectrum& s, Line& out)
{
    const int n=s.size();
    if(n<270 || s.scale<1.e-6f)return false;
    double total=0,treble=0;
    std::vector<std::array<float,91>> smooth(n);
    for(int t=0;t<n;++t)
    {
        for(int j=0;j<ensemble::bins;++j)
        {
            const double e=square(s[t][j]);
            total+=e;
            if(j>=100)treble+=e;
        }
        const int begin=std::max(0,t-7),end=std::min(n,t+8);
        for(int frame=begin;frame<end;++frame)
            for(int j=36;j<=90;++j)smooth[t][j]+=s[frame][j];
        for(auto& value:smooth[t])value/=s.scale*(end-begin);
    }
    if(treble>.023*total || total<1.e-8)return false;
    std::vector<float> peak(n);
    std::vector<int> strongest(n),classes(n);
    int stable=0,active=0;
    for(int t=0;t<n;++t)
    {
        const auto it=smooth[t].begin();
        peak[t]=*std::max_element(it+54,it+91);
        strongest[t]=int(std::max_element(it+54,it+87)-it);
        if(t>=6 && peak[t]>.132f)
        {
            ++active;
            if(std::abs(strongest[t]-strongest[t-6])<2)++stable;
        }
    }
    if(active<144 || stable<.65*active)return false;
    ensemble::Parts parts;
    parts.duration=20*n;
    int duration=0;
    std::vector<int> votes(n+1);
    for(int k=55;k<=85;++k)
    {
        // Suppress octave and fifth overtones before counting independent
        // voices. Bridge vibrato and brief dropouts around legato changes.
        for(int t=0;t<n;++t)
        {
            const auto& row=smooth[t];
            const float v=row[k];
            const bool supported=v>std::max(.071f,.275f*peak[t]) &&
                v>.84f*std::max(row[k-1],row[k+1]) && v>1.25f*row[k-12] &&
                (v>.52f*peak[t] || v>1.2f*row[k-19]);
            votes[t+1]=votes[t]+int(supported);
        }
        int start=-1;
        float level=0;
        for(int t=0;t<=n;++t)
        {
            const int lo=std::max(0,t-6),hi=std::min(n,t+7);
            if(t<n && (votes[hi]-votes[lo])>.43f*(hi-lo))
            {
                if(start<0)start=t;
                level=std::max(level,smooth[t][k]);
                continue;
            }
            if(start<0)continue;
            if(t-start>=19 && level>=.14f)
            {
                for(int u=start;u<t;++u)classes[u]|=1<<(k%12);
                duration+=t-start;
                parts.note(out,start*20,t*20,k,level*s.scale,32.f+73.f*std::sqrt(level),85.f);
            }
            start=-1;
            level=0;
        }
    }
    int covered=0,chords=0;
    for(auto v:classes)
    {
        if(v)++covered;
        if(v&(v-1))++chords;
    }
    if(out.notes.size()<4 || duration<41*int(out.notes.size()) ||
       covered<.50*n || chords<.37*n)return false;
    std::sort(out.notes.begin(),out.notes.end(),[](const auto& a,const auto& b){
        return std::tie(a.start,a.key)<std::tie(b.start,b.key);
    });
    return true;
}
// Give independent swells their own editable lanes. Greedily continue the
// closest resting voice. Very short overlaps stay with the previous note.
inline std::vector<Line> sections(const ensemble::Spectrum& s,const Line& line,
                                  bool lower,bool tuning)
{
    const int n=s.size();
    std::vector<int> polyphony(n);
    for(const auto& note:line.notes)
        for(int t=note.start/20;t<note.end/20 && t<n;++t)++polyphony[t];
    const bool three=std::count_if(polyphony.begin(),polyphony.end(),[](int v){return v>=3;})>.09*n;
    std::vector<Line> result(three?3:2,line);
    for(auto& part:result)
    {
        part.notes.clear();
        part.referencePower.assign(n,0.f);
    }
    for(const auto& note:line.notes)
    {
        auto cost=[&](const Line& part){
            if(part.notes.empty())return 7.f;
            const auto& previous=part.notes.back();
            return .14f*std::max(0,previous.end-note.start-40)+
                    std::abs(note.key-previous.key)+.001f*std::max(0,note.start-previous.end);
        };
        auto& chosen=*std::min_element(result.begin(),result.end(),[&](const auto& a,const auto& b){
            return cost(a)<cost(b);
        });
        chosen.notes.push_back(note);
    }
    std::erase_if(result,[](const Line& part){return part.notes.empty();});
    for(size_t i=0;i<result.size();++i)
    {
        auto& part=result[i];
        part.variant=(line.variant.empty()?std::string(programName(line.program)):line.variant)+
                     " / Choir "+std::to_string(i+1);
        std::vector<float> changes(n);
        bool solo=true;
        int previous=0;
        for(const auto& note:part.notes)
        {
            const int k=note.key+(lower?12:0);
            const int start=note.start/20,end=std::min(n,note.end/20);
            if(start+3<previous)solo=false;
            previous=end;
            for(int t=start;t<end;++t)
            {
                const auto root=s[t][k],overtone=s[t][k+12];
                part.referencePower[t]+=square(root)+.55f*square(overtone);
                const float hz=s.frames[t].hz[k];
                if(hz>0 && root>.055f*s.scale)
                    changes[t]=cap(12.f*std::log2(hz/ensemble::frequency(k)),-.36f,.36f);
            }
        }
        if(solo && tuning)
        {
            auto gentle=changes;
            for(int t=1;t<n-1;++t)
                gentle[t]=.21f*changes[t-1]+.46f*changes[t]+.21f*changes[t+1];
            writeCurve(part.bends,gentle,.036f,50.f,100.f/24.f);
        }
    }
    return result;
}
} // namespace vowel

bool matchChoir(const Signal& kept,const Analysis& mix,const Selection& options,
                Arrangement& song,const Report& report)
{
    if(!options.original || !options.drums || !options.harmony || !options.audition ||
       !options.autoInserts || options.instrument>=0 || options.solo || options.drumsOnly ||
       options.requested.custom || options.requested.program>=0 || !options.library.empty() ||
       kept.fullBand.size()<270 || kept.mid.size()!=options.original->mid.size() ||
       kept.side.size()!=kept.mid.size() || mix.spectrum.size()!=kept.fullBand.size() ||
       song.lines.empty() || song.lines.size()>=18 ||
       std::any_of(song.lines.begin(),song.lines.end(),[](const Line& l){return l.family==choir;}))
        return false;
    const auto& full=*options.original;
    Signal missing=kept;
    double omitted=0,energy=0;
    for(size_t t=0;t<missing.fullBand.size();++t)
    {
        const size_t first=t*hop,end=std::min(first+hop,missing.mid.size());
        double mid=0,side=0,early=0;
        for(size_t i=first;i<end;++i)
        {
            const auto l=missing.mid[i]=full.mid[i]-kept.mid[i];
            const auto r=missing.side[i]=(i<full.side.size()?full.side[i]:0.f)-kept.side[i];
            energy+=square(kept.mid[i])+square(kept.side[i]);
            mid+=square(l);
            side+=square(r);
            if(i-first<hop/2)early+=square(l)+square(r);
        }
        omitted+=mid+side;
        missing.fullBand[t]={float(std::sqrt(mid/(end-first))),float(std::sqrt(side/(end-first))),
                             0,0,float(early/(mid+side+1.e-14))};
    }
    if(energy<1.e-8 || omitted<.009*energy || omitted>2.*energy)return false;
    Line line;
    ensemble::Spectrum spectrum;
    if(!spectrum.measure(missing,[&](double p){if(report)report(.10*p);}) ||
       !vowel::harmonies(spectrum,line))return false;
    line.family=choir;
    line.stem="choir";
    line.confidence=.77f;
    line.isolatedContour=true;
    Analysis isolated;
    isolated.spectrum=measure(missing);
    for(const auto& frame:isolated.spectrum)
        line.referencePower.push_back(square(frame.rms)+square(frame.side));
    Arrangement candidate;
    candidate.lines.push_back(std::move(line));
    auto& part=candidate.lines.front();
    const auto regions=selectSegments(isolated,candidate);
    Objective target(isolated,regions);
    if(target.norm<1.e-8)return false;
    const float spread=float(ambience::diffuse(missing,regions));
    // The dominant formant may correspond to a singer's second harmonic.
    // Audition both registers with the same note timing and expression.
    Line lower=part;
    for(auto& note:lower.notes)note.key-=12;
    Comparisons voices;
    std::vector<std::string> names;
    for(auto* proposed:{&part,&lower})
        for(int p=0;p<programCount();++p)if(programFamily(p)==choir)
        {
            Parameters edits{{"Amp Attack",.76f},{"Amp Sustain",97.f},{"Amp Release",1.26f},
                {"Breath",22.f},{"Voice Spread",cap(107.f*spread,24.f,85.f)},
                {"FX Mix",cap(spread*23.f,0.f,14.f)},{"Reverb Mix",0.f},{"Delay Send",0.f}};
            voices.add(*proposed,p,edits);
            names.emplace_back();
            for(const auto& tone:references())if(tone.program==p &&
                (tone.choirDepth>0 || tone.recordedVoice>.9f || (tone.recordedVoice>0 && tone.recordedVoice<.4f)))
            {
                auto shaped=edits;
                if(tone.recordedVoice>0)shaped["Amp Attack"]=.17f;
                auto values=voiceParameters(tone,86.f);
                shaped.insert(values.begin(),values.end());
                voices.add(*proposed,p,shaped);
                names.push_back(tone.name);
                if(tone.recordedVoice>.9f)
                {
                    shaped["Recorded Mix"]=65.f;
                    shaped["Vowel"]=7.f;
                    shaped["Choir Depth"]=61.f;
                    voices.add(*proposed,p,shaped);
                    names.push_back(tone.name);
                }
            }
        }
    auto takes=voices.listen(regions,[&](double p){if(report)report(.10+.38*p);});
    Trials auditions(1);
    for(size_t i=0;i<takes.size();++i)
    {
        auto& trial=takes[i];
        target.evaluate(trial);
        if(trial.power<1.e-10)continue;
        if(&voices.takes[i].part==&lower)trial.performance=std::make_shared<Line>(lower);
        trial.profile=names[i];
        const float score=cap(float(dot(trial.features,target.source)/std::sqrt(trial.power*target.norm)));
        part.choices.push_back({trial.program,score,score});
        auditions.front().push_back(std::move(trial));
    }
    if(auditions.front().empty())return false;
    const auto best=compare(target,auditions);
    if(best.error>.69)return false;
    const auto& chosen=auditions[0][best.indices[0]];
    part.previews=int(auditions.front().size());
    trackMix(part,chosen,residual(target,auditions,best,0),best.gain[0],best.error);
    part.fingerprint=measured(part.program,part.notes[part.notes.size()/2].key);
    for(const auto& tone:references())if(tone.name==chosen.profile)part.fingerprint=tone;
    addControls(part);
    spectral::refine(missing,isolated,options,candidate,[&](double p){if(report)report(.48+.32*p);});

    // Confirm that the proposed voice contributes to the unseparated mix
    // after letting the other instruments rebalance without it.
    Objective original(mix,regions);
    Comparisons together;
    for(const auto& old:song.lines)together.add(old,old.program,old.parameters,&old.presetInserts);
    together.add(part,part.program,part.parameters,&part.presetInserts);
    auto sounds=together.listen(regions,[&](double p){if(report)report(.80+.20*p);});
    Trials ensemble;
    for(size_t i=0;i<song.lines.size();++i)
    {
        original.evaluate(sounds[i]);
        if(sounds[i].power>1.e-10)ensemble.emplace_back().push_back(std::move(sounds[i]));
    }
    original.evaluate(sounds.back());
    if(ensemble.empty() || sounds.back().power<1.e-10)return false;
    const auto before=compare(original,ensemble);
    ensemble.emplace_back().push_back(std::move(sounds.back()));
    const auto improved=compare(original,ensemble);
    if(improved.error+.003>=before.error)return false;
    part.contribution=float(before.error-improved.error);
    auto sections=vowel::sections(spectrum,part,chosen.performance!=nullptr,
                                  chosen.controls.count("Pitch Offset")>0);
    for(auto& section:sections)song.lines.push_back(std::move(section));
    song.layered=true;
    song.similarity=cap(1.f-float(improved.error));
    if(report)report(1.);
    return true;
}
