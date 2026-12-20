#pragma once

// A stereo keyboard may distribute its chord across fixed locations.
// With each player auditioned alone a moving harmonic can look like a
// new note, or even an extra instrument. Test a common patch only when
// independent locations agree on both the attacks and the decays.
namespace keyboardParts
{
struct Phrase
{
    std::vector<Line> voices;
    float rise=0.f,hold=0.f,edge=0.f,spacing=0.f;
    float fade=0.f,ring=0.f,octave=0.f;
    bool sustained=false;
};

inline float median(std::vector<float> v)
{
    if(v.empty())return 0;
    auto centre=v.begin()+v.size()/2;
    std::nth_element(v.begin(),centre,v.end());
    return *centre;
}

inline bool analyse(const Analysis& a,const Arrangement& song,Phrase& phrase)
{
    const auto count=song.lines.size();
    if(count<2 || count>6 || a.positions.size()<count || a.stereoAccompaniment ||
       a.image.size()!=a.spectrum.size() || a.image.size()<55)return false;
    const int end=int(a.image.size());
    std::vector<std::vector<int>> starts(count);
    size_t leader=0;
    for(size_t i=0;i<count;++i)
    {
        const auto& line=song.lines[i];
        if((!line.stem.starts_with("position ") && !line.stem.starts_with("other / position ")) ||
           line.drums || line.notes.size()<4)return false;
        for(const auto& n:line.notes)
            if(starts[i].empty() || n.start>starts[i].back()+72)starts[i].push_back(n.start);
        if(starts[i].size()<starts[leader].size())leader=i;
    }
    if(starts[leader].size()<4)return false;
    std::vector<float> span;
    for(size_t i=1;i<starts[leader].size();++i)
        span.push_back(float(starts[leader][i]-starts[leader][i-1]));
    phrase.spacing=median(span);
    if(phrase.spacing<145)return false;
    const int slack=std::clamp(int(.14f*phrase.spacing),45,97);
    std::vector<int> times;
    for(int start:starts[leader])
    {
        size_t together=0;
        for(auto& lane:starts)
        {
            auto hit=std::lower_bound(lane.begin(),lane.end(),start-slack);
            if(hit!=lane.end() && *hit<=start+slack)++together;
        }
        if(together==count && start+110<20*end)times.push_back(start);
    }
    if(times.size()<4 || times.size()*10<starts[leader].size()*9)return false;

    std::vector<float> rise,hold,colour,fade,ring,octave;
    std::vector<float> timbre;
    for(const auto& original:song.lines)
    {
        // The stored image uses a linear stereo difference. The MIDI
        // track uses the corresponding equal-power pan angle.
        const float position=std::tan(.78539816f*original.pan);
        auto level=[&](int frame,int key)
        {
            if(frame<0 || frame>=end || key<12 || key>=120)return 0.f;
            const auto& f=a.image[size_t(frame)];
            const auto& p=f.partials[size_t(key-12)];
            const float d=(p.pan/127.f-position)*22.f;
            return f.longPeak*float(p.longLevel*p.longLevel)/(65025.f*(1.f+d*d+.052f*p.width));
        };
        Line part;
        part.pan=original.pan;
        part.stem=original.stem;
        part.confidence=.77f;
        part.isolatedContour=true;
        part.referencePower=original.referencePower;
        std::vector<float> levels;
        int independent=0;
        for(size_t i=0;i<times.size();++i)
        {
            const int start=times[i],first=(start+10)/20;
            const int next=i+1<times.size() ? times[i+1] : std::min(end*20,start+int(phrase.spacing));
            const int last=std::min(end,(next+10)/20);
            if(last<first+5)return false;
            // Estimate ownership on the body. Rapid high-frequency
            // modulation at the contact point can be louder than the key.
            const Played* chosen=nullptr;
            double strongest=0;
            auto it=std::lower_bound(original.notes.begin(),original.notes.end(),start-slack,
                                     [](const Played& n,int t){return n.start<t;});
            for(;it!=original.notes.end() && it->start<=start+slack;++it)
            {
                double evidence=0;
                for(int t=first+2;t<last;++t)
                {
                    const auto value=level(t,it->key);
                    evidence+=value*(value+.18*level(t,it->key+12)+.11*level(t,it->key+19));
                }
                if(evidence>strongest){chosen=&*it;strongest=evidence;}
            }
            if(!chosen || strongest<1.e-14)return false;
            auto note=*chosen;
            const int k=note.key;
            float peak=0,front=0,body=0,second=0,third=0;
            int above=0,tail=0;
            for(int j=first;j<last;++j)
            {
                const auto v=level(j,k);
                peak=std::max(peak,v);
                if(j<first+4)
                {
                    second+=level(j,k+12);
                    third+=level(j,k+19);
                    front+=v;
                }
                if(j>=first+(last-first)*3/5 && j<last-1){body+=v;++tail;}
            }
            if(peak<1.e-7f)return false;
            int reach=first,stop=first;
            while(reach<last && level(reach,k)<.53f*peak)++reach;
            for(int j=first;j<last;++j)
                if(level(j,k)>.225f*peak){++above;stop=j;}
            const float sustain=body/(peak*std::max(1,tail));
            rise.push_back(float(reach-first)*20);
            colour.push_back(third/(front+peak*.35f));
            octave.push_back(second/(front+peak*.35f));
            hold.push_back(sustain);
            // An impact resonance normally fades independently of the
            // fundamental. Estimate its time constant from the upper sideband
            // instead of using the distance to the next key as a proxy.
            if(front>peak && third>.05f*front && last>=first+7)
            {
                const float edge=std::max(level(first,k+19),level(first+1,k+19));
                if(edge>.05f*peak)
                {
                    for(int j=first+2;j<std::min(last-1,first+13);++j)
                        if(.5f*(level(j,k+19)+level(j+1,k+19))<.368f*edge)
                        {
                            fade.push_back(20.f*(j-first));
                            break;
                        }
                }
                float strongestRing=.012f*peak;
                int interval=0;
                for(int h=28;h<=43;++h)
                {
                    const auto impact=.5f*(level(first+1,k+h)+level(first+2,k+h));
                    const auto body=.5f*(level(first+5,k+h)+level(first+6,k+h));
                    if(impact-body>strongestRing){strongestRing=impact-body;interval=h;}
                }
                if(interval>0)ring.push_back(std::exp2(interval/12.f));
            }
            if(above<2)return false;
            // Independent notes need to be retained. An interior
            // fundamental with a different pitch and substantial level
            // cannot be explained by the modulation of a held key.
            for(;it!=original.notes.end() && it->start<next-slack;++it)
            {
                if(it->key==k || it->end-it->start<94)continue;
                float power=0;
                const int t=(it->start+10)/20;
                for(int j=t+1;j<std::min(t+6,last);++j)power=std::max(power,level(j,it->key));
                if(power>.39f*peak)++independent;
            }
            if((sustain>.34f || reach-first>5) && last-first>22)
                note.end=std::min(next-14,std::max(note.end,stop*20-
                    std::clamp((reach-first)*9,40,212)));
            else
            {
                // The detector follows residual tone past the key lift.
                // Leave the last part of a rapid decay to the instrument.
                const int release=sustain<.58f?std::min(27,(note.end-note.start)/8):0;
                note.end=std::clamp(note.end-release,note.start+46,std::max(note.start+46,next-4));
            }
            note.velocity=std::clamp(note.velocity,38.f,115.f);
            note.strength=peak;
            note.confidence=std::max(.70f,note.confidence);
            part.notes.push_back(note);
            levels.push_back(peak);
        }
        if(independent>int(times.size()/5))return false;
        const float reference=median(levels);
        for(auto& note:part.notes)
        {
            const auto v=std::clamp(89.f*std::sqrt(note.strength/reference),41.f,119.f);
            note.velocity=.31f*note.velocity+.69f*v;
        }
        timbre.push_back(median(std::vector<float>(hold.end()-part.notes.size(),hold.end())));
        phrase.voices.push_back(std::move(part));
    }
    if(*std::max_element(timbre.begin(),timbre.end())-
       *std::min_element(timbre.begin(),timbre.end())>.38f)return false;
    phrase.rise=median(rise);
    phrase.hold=median(hold);
    phrase.edge=median(colour);
    phrase.octave=median(octave);
    if(fade.size()>=4)phrase.fade=median(fade);
    if(ring.size()>=4)phrase.ring=median(ring);
    phrase.sustained=(phrase.hold>.47f || phrase.rise>115.f) && phrase.spacing>460.f;
    // Two identical melodies at fixed different angles may be a
    // double or a delayed signal. Do not change their independent parts.
    int harmony=0;
    for(size_t j=0;j<times.size();++j)
        for(size_t i=1;i<count;++i)
            if(phrase.voices[i].notes[j].key!=phrase.voices[0].notes[j].key){++harmony;break;}
    return harmony*4>=int(times.size())*3;
}

// A second instrument may be present at another angle. Look for
// matching attack trains without assuming that it uses the same patch.
inline std::vector<size_t> commonStarts(const Arrangement& song)
{
    std::vector<size_t> members;
    const auto count=song.lines.size();
    if(count<3 || count>6)return {};
    std::vector<std::vector<int>> times(count);
    for(size_t i=0;i<count;++i)
        for(const auto& n:song.lines[i].notes)
            if(times[i].empty() || times[i].back()+72<n.start)times[i].push_back(n.start);
    float best=.84f;
    for(size_t i=0;i<count;++i)
        for(size_t j=0;j<i;++j)
        {
            if(std::min(times[i].size(),times[j].size())<6)continue;
            int matches=0;
            size_t k=0;
            for(const auto t:times[i])
            {
                while(k<times[j].size() && times[j][k]<t-50)++k;
                if(k<times[j].size() && times[j][k]<=t+50){++k;++matches;}
            }
            const float fraction=2.f*matches/float(times[i].size()+times[j].size());
            if(fraction>best){best=fraction;members={j,i};}
        }
    return members;
}

// Track the relative upper spectrum over a sustained chord. Only use a
// shared sweep if all the spatial sources are part of the instrument.
inline Line::Curve cutoffSweep(const Analysis& a)
{
    Line::Curve result;
    const int end=int(a.spectrum.size());
    if(a.availableBands<14 || end>15000)return result;
    std::vector<float> tilt,profile;
    float peak=0;
    for(const auto& f:a.spectrum)peak=std::max(peak,f.rms);
    if(peak<1.e-8f)return result;
    for(int i=0;i<end;i+=3)
    {
        float low=0,high=0;
        for(int j=std::max(0,i-2);j<=std::min(end-1,i+2);++j)
            for(int b=3;b<15 && b<a.availableBands;++b)
                (b<10?low:high)+=square(a.spectrum[size_t(j)].energy[b]);
        const float floor=.0001f*square(peak);
        const float value=10.f*std::log10((high+floor)/(low+floor));
        tilt.push_back(value);
        if(a.spectrum[size_t(i)].rms>.12f*peak)profile.push_back(value);
    }
    if(profile.size()<35)return result;
    const float centre=median(profile);
    for(float& v:profile)v=std::abs(v-centre);
    if(median(profile)<1.f)return result;
    for(size_t i=0;i<tilt.size();++i)
        result.emplace_back(int(60*i),8.f*std::exp2(cap((tilt[i]-centre)*.085f,-1.25f,1.1f)));
    return result;
}

inline void offerPatch(Comparisons& batch,const Phrase& phrase,int family,
                       std::initializer_list<std::string_view> names,const Parameters& settings)
{
    for(int p=0;p<programCount();++p)
    {
        if(programFamily(p)!=family ||
           std::find(names.begin(),names.end(),programName(p))==names.end())continue;
        for(const auto& v:phrase.voices)batch.add(v,p,settings);
    }
}

inline void patches(Comparisons& batch,const Phrase& phrase,Parameters& sweep)
{
    const bool bed=phrase.sustained;
    const auto rise=cap(phrase.rise*.012f-.11f,.017f,4.7f);
    Parameters dry{{"Reverb Mix",0.f},{"Delay Send",0.f},{"FX Mix",0.f}};
    Parameters dynamics=dry;
    dynamics["Amp Attack"]=rise;
    dynamics["Amp Sustain"]=bed?96.f:cap(phrase.hold*78.f,9.f,69.f);
    dynamics["Amp Release"]=bed?2.75f:1.35f;
    dynamics["Amp Decay"]=bed?5.f:cap(.008f*phrase.spacing,1.9f,8.3f);
    if(bed)
    {
        offerPatch(batch,phrase,organ,{"Soft Stops","Church Organ","Recorded Church Diapason"},dynamics);
        offerPatch(batch,phrase,strings,{"Recorded Violin Section","Chamber Ensemble"},dynamics);
        offerPatch(batch,phrase,stringSynth,{"Vintage Solina","Detuned Wash","Silk Pad"},dynamics);
        offerPatch(batch,phrase,pad,{"Warm Pad","Analog Pad","Slow Sweep"},dynamics);
        auto moving=dynamics;
        moving["Detune"]=14.f;
        moving["Cutoff"]=12.f;
        moving["Amp Release"]=4.6f;
        moving["Amp Attack"]=cap(1.35f*rise,.55f,5.5f);
        offerPatch(batch,phrase,pad,{"Warm Pad","Analog Pad"},moving);
        // Match a detuned saw with very little low octave and an
        // independently moving cutoff. A long swell can otherwise
        // sound like a series of new notes at the beat frequency.
        moving["Osc Type"]=25.f;
        moving["Osc 2 Type"]=25.f;
        moving["Osc 2 Detune"]=50.f;
        moving["Osc 2 Mix"]=29.f;
        moving["Sub Body"]=0.f;
        moving["Filter Env Amount"]=0.f;
        moving["Amp Attack"]=cap(phrase.rise*.009f,.09f,6.5f);
        moving["Amp Sustain"]=86.f;
        moving["Amp Release"]=cap(phrase.spacing*.0027f,1.7f,7.1f);
        moving["Air"]=69.f;
        for(float depth:{0.f,12.f,21.f})
        {
            moving["Detune"]=depth;
            moving["Cutoff"]=depth>0 ? 7.5f : 11.f;
            moving["LFO2 -> Filter"]=depth>0 ? 25.f : 0.f;
            moving["LFO2 Rate"]=cap(2500.f/phrase.spacing-.12f,.15f,3.5f);
            offerPatch(batch,phrase,pad,{"Warm Pad"},moving);
            if(depth==0.f)sweep=moving;
        }
    }
    // Sustained electric keys can still have a fast, rich strike.
    // Audition both families when the onset and tail point in different directions.
    if(!bed || (phrase.rise<70.f && phrase.edge>.04f))
    {
        offerPatch(batch,phrase,piano,{"Concert Grand","Recorded Studio Grand","Recorded Upright"},dry);
        offerPatch(batch,phrase,guitar,{"Recorded Nylon strings","Recorded Steel strings"},dry);
        offerPatch(batch,phrase,mallets,{"Concert Vibraphone","Marimba","Xylophone"},dry);
        offerPatch(batch,phrase,pluck,{"Glass Pluck","Bell Pluck","Soft Pluck"},dry);
        offerPatch(batch,phrase,electricPiano,{"Stage Tines","Mellow Suitcase","Digital Bell Keys","Recorded FM Tines"},dry);
        dynamics["Amp Attack"]=.026f;
        dynamics["Amp Sustain"]=cap(phrase.hold*57.f,11.f,52.f);
        dynamics["Tremolo"]=0.f;
        offerPatch(batch,phrase,electricPiano,{"Stage Tines","Digital Bell Keys"},dynamics);
        // A fading third harmonic over a quiet second is consistent
        // with a near-octave modulator. Compare it with the original
        // recorded and physical keyboard models at the measured gates.
        const float index=cap(2.65f*std::sqrt(phrase.edge+.04f),.65f,3.f);
        for(float scale:{.68f,1.f,1.65f})
        {
            auto fm=dynamics;
            fm["FM Blend"]=100.f;
            fm["FM Ratio"]=20.f;
            fm["FM Index"]=cap(index*scale*12.5f,5.f,61.f);
            fm["FM Decay"]=cap(phrase.spacing*.015f,2.6f,8.5f);
            fm["Amp Decay"]=cap(.015f*phrase.spacing,3.5f,9.f);
            fm["Amp Release"]=2.1f;
            fm["FM Velocity"]=18.f;
            fm["FM Sustain"]=0.f;
            fm["FM Bell Level"]=cap(phrase.edge*22.f,5.f,31.f);
            fm["FM Bell Ratio"]=100.f*((phrase.ring>0?std::round(phrase.ring):6.25f)-1.f)/14.f;
            offerPatch(batch,phrase,electricPiano,{"Stage Tines"},fm);
            if(phrase.fade>0 && scale>=1.f)
            {
                fm["FM Decay"]=cap((phrase.fade-5.f)/15.f,1.f,16.f);
                fm["FM Bell Ratio"]=100.f*((phrase.ring>0?phrase.ring:6.25f)-1.f)/14.f;
                fm["FM Bell Level"]=cap(phrase.edge*100.f,6.f,35.f);
                fm["Amp Sustain"]=cap(phrase.hold*62.f,14.f,36.f);
                fm["Amp Decay"]=cap(phrase.fade*.067f,2.5f,7.f);
                offerPatch(batch,phrase,electricPiano,{"Stage Tines"},fm);
            }
            if(scale>1.4f && phrase.edge>.065f)
            {
                fm["FM Index"]=cap(25.f+10.f*phrase.edge,20.f,42.f);
                fm["FM Decay"]=4.f;
                fm["FM Bell Ratio"]=100.f*6.f/14.f;
                fm["FM Bell Level"]=14.f;
                fm["Amp Sustain"]=25.f;
                fm["Amp Decay"]=4.6f;
                offerPatch(batch,phrase,electricPiano,{"Stage Tines"},fm);
                // Repeated chord changes can mask a damper-clipped
                // release. Audition the short key-off separately.
                fm["Amp Release"]=cap(phrase.spacing*.00155f,.36f,1.35f);
                fm["Amp Decay"]=cap(phrase.spacing*.008f,2.3f,6.4f);
                fm["Amp Sustain"]=cap(phrase.hold*58.f,16.f,45.f);
                fm["FM Index"]=cap(index*18.f,16.f,40.f);
                fm["FM Bell Level"]=cap(phrase.edge*90.f,9.f,32.f);
                offerPatch(batch,phrase,electricPiano,{"Stage Tines"},fm);
            }
        }
    }
}
} // namespace keyboardParts

bool matchKeyboard(const Signal& source,const Analysis& a,const Selection& options,
                   Arrangement& song,const Report& report)
{
    if(!options.audition || !options.autoInserts || options.instrument>=0 ||
       !options.library.empty() || options.requested.custom || options.requested.program>=0)return false;
    if(a.positions.size()!=song.lines.size() || a.stereoAccompaniment || a.image.empty())return false;
    keyboardParts::Phrase phrase;
    std::vector<size_t> members;
    if(keyboardParts::analyse(a,song,phrase))
    {
        for(size_t i=0;i<song.lines.size();++i)members.push_back(i);
    }
    else
    {
        members=keyboardParts::commonStarts(song);
        if(members.empty())return false;
        Arrangement group;
        for(auto i:members)group.lines.push_back(song.lines[i]);
        phrase={};
        if(!keyboardParts::analyse(a,group,phrase))return false;
    }
    const auto count=members.size();
    const auto regions=selectSegments(a,song);
    Objective target(a,regions);
    if(target.norm<1.e-9)return false;
    Comparisons batch;
    auto unchanged=[&](size_t i)
    {
        const auto& line=song.lines[i];
        batch.add(line,line.program,line.parameters,&line.presetInserts);
    };
    for(auto i:members)unchanged(i);
    Parameters sweep;
    keyboardParts::patches(batch,phrase,sweep);
    keyboardParts::Phrase moving;
    const auto motionIndex=batch.takes.size()/count;
    if(!sweep.empty() && count==song.lines.size())
    {
        const auto curve=keyboardParts::cutoffSweep(a);
        if(!curve.empty())
        {
            moving=phrase;
            for(auto& l:moving.voices)l.motion["Cutoff"]=curve;
            sweep["Cutoff"]=8.f;
            keyboardParts::offerPatch(batch,moving,pad,{"Warm Pad"},sweep);
        }
    }
    const auto alternatives=batch.takes.size();
    for(size_t i=0;i<song.lines.size();++i)
        if(std::find(members.begin(),members.end(),i)==members.end())unchanged(i);
    auto renders=batch.listen(regions,[&](double p){if(report)report(.66*p);});
    Trials trials(song.lines.size());
    for(size_t j=0;j<renders.size();++j)
    {
        auto& take=renders[j];
        target.evaluate(take);
        if(take.features.size()!=target.source.size() && (j<count || j>=alternatives))return false;
        const auto lane=j<alternatives ? j%count : count+j-alternatives;
        trials[lane].push_back(std::move(take));
    }
    std::vector<size_t> selection(trials.size(),0);
    auto best=balance(target,trials,selection);
    const auto initial=best.error;
    // On a long swell a cascade of retriggers can approximate beating.
    // Penalise that explanation only for verified held fundamentals and
    // only in proportion to the number of unsupported attacks it creates.
    size_t attacks=0;
    for(auto i:members)attacks+=song.lines[i].notes.size();
    const auto keys=phrase.voices.front().notes.size()*count;
    const double retriggers=phrase.sustained && phrase.rise>70.f && attacks>keys
                            ? .065*double(attacks-keys)/attacks : 0.;
    const double baseline=initial+retriggers;
    double score=baseline;
    for(size_t j=1;j<trials[0].size();++j)
    {
        if(std::any_of(trials.begin(),trials.begin()+count,[&](const auto& lane){return lane[j].power<1.e-12;}))continue;
        std::fill_n(selection.begin(),count,j);
        auto test=balance(target,trials,selection);
        if(test.error>initial+.078 || test.error>.54)continue;
        // A rapidly decaying odd sideband with very little octave is
        // diagnostic of a near-2:1 FM strike. Use it to break near-ties
        // with mallets, never to excuse a poor acoustic match.
        const auto& trial=trials[0][j];
        const bool tines=phrase.rise<55.f && phrase.fade>0 && phrase.edge>.095f &&
            phrase.octave<.52f*phrase.edge && trial.adjustments.count("FM Blend") &&
            test.error<initial+.002;
        const auto fit=test.error-(tines?.004:0.);
        if(fit<score){score=fit;best=std::move(test);}
    }
    if(best.indices[0]==0 || score+.002>baseline)return false;
    if(best.indices[0]==motionIndex)phrase.voices=std::move(moving.voices);
    for(size_t i=0;i<count;++i)
    {
        auto& line=phrase.voices[i];
        const auto& chosen=trials[i][best.indices[i]];
        if(square(best.gain[i])*chosen.power<.002*target.norm)return false;
        line.family=programFamily(chosen.program);
        line.previews=int(trials[i].size());
        line.fingerprint=measured(chosen.program,line.notes[line.notes.size()/2].key);
        for(const auto& t:trials[i])
        {
            if(t.power<1.e-12)continue;
            const auto fit=cap(float(dot(t.features,target.source)/std::sqrt(t.power*target.norm)));
            line.choices.push_back({t.program,fit,fit});
        }
        trackMix(line,chosen,residual(target,trials,best,i),best.gain[i],best.error);
        if(chosen.adjustments.count("FM Blend"))line.variant="FM keys";
        addControls(line);
    }
    for(size_t i=0;i<count;++i)song.lines[members[i]]=std::move(phrase.voices[i]);
    song.similarity=cap(float(1.-best.error));
    spectral::refine(source,a,options,song,[&](double p){if(report)report(.66+.34*p);});
    return true;
}
