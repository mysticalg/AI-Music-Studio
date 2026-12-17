#pragma once

// Use per-key responses from the selected VST to apportion a simultaneous
// attack. A cymbal should not become louder because it landed with a kick.
// Only measurements in the bounded audition passages participate in the fit.
struct PadBalance
{
    static constexpr auto& controls=personal::controls;
    struct Estimate
    {
        PadSpectrum probe{};
        float db=0,mass=0,pan=0,positionMass=0,direction=0;
        float colour=0,colourMass=0;
        int count=0;
    };
    std::array<Estimate,std::size(controls)> pads{};
    explicit PadBalance(int program)
    {
        for(size_t i=0;i<pads.size();++i)pads[i].probe=padSpectrum(program,36+int(i));
    }

    void measure(const Analysis& audio,const Line& part,const Trial& trial,float gain,
                 const Objective& fit,const std::vector<Segment>& segments)
    {
        constexpr int times[]{0,1,2,4,6};
        int offset=0;
        for(const auto& region:segments)
        {
            std::vector<std::array<float,bands>> power(size_t(region.frames));
            auto visit=[&](bool estimate)
            {
                for(const auto& note:part.notes)
                {
                    const auto pad=triggerKey(note,trial.program,true)-36;
                    if(pad<0 || size_t(pad)>=pads.size())continue;
                    const auto at=(note.start+10)/20-region.start;
                    if(at<0 || at>=region.frames)continue;
                    auto& result=pads[size_t(pad)];
                    const float velocity=note.velocity/100.f;
                    if(estimate)
                    {
                        ++result.count;
                        if(note.onset>.53f)
                        {
                            const auto confidence=square(note.onset);
                            result.colour+=note.tuning*confidence;
                            result.colourMass+=confidence;
                            result.direction+=note.pan*confidence;
                        }
                    }
                    for(size_t j=0;j<std::size(times);++j)
                    {
                        const auto t=at+times[j];
                        if(t>=region.frames)break;
                        const auto frame=size_t(offset+t);
                        if(fit.weights[frame]<.5f)continue;
                        const auto& shape=result.probe[j];
                        auto& total=power[size_t(t)];
                        if(!estimate)
                        {
                            for(size_t k=0;k<bands;++k)total[k]+=square(shape[k]*velocity);
                            continue;
                        }
                        float pan=0,mass=0;
                        const auto idx=size_t(region.start+t);
                        for(size_t k=0;k<size_t(std::min(fit.available,bands));++k)
                        {
                            const float expected=square(shape[k]*velocity);
                            const auto share=expected/(total[k]+1.e-8f);
                            if(share<.25f)continue;
                            const auto y=gain*trial.frames[frame].energy[k];
                            const auto x=fit.target[frame].energy[k];
                            const auto floor=.009f*fit.peak+floorLevel;
                            if(y<floor)continue;
                            const float relevance=std::min(y,x+floor)*square(share)*shape[k]*note.confidence;
                            const float delta=cap(decibels((x+floor)/(y+floor)),-9.f,9.f);
                            result.db+=relevance*delta;
                            result.mass+=relevance;
                            if(idx>=audio.image.size() || j>=3)continue;
                            const auto& image=audio.image[idx];
                            // Each half octave spans six semitones, starting
                            // with the band above 31.25 Hz. Include sub bass.
                            for(size_t b=k?11+6*k:0;b<std::min(image.partials.size(),17+6*k);++b)
                            {
                                const auto& bin=image.partials[b];
                                if(bin.longLevel<28 || bin.width>109)continue;
                                const float w=relevance*square(bin.longLevel/255.f)*square(1.f-bin.width/145.f);
                                pan+=w*(bin.pan/127.f);
                                mass+=w;
                            }
                        }
                        result.pan+=pan;
                        result.positionMass+=mass;
                    }
                }
            };
            visit(false);
            visit(true);
            offset+=region.frames;
        }
    }

    Parameters edits(const Trial& trial,bool pitch) const
    {
        Parameters values;
        for(size_t k=0;k<pads.size();++k)
        {
            const auto& stats=pads[k];
            if(!stats.count)continue;
            const std::string name=controls[k];
            auto edit=[&](const char* suffix,float amount,bool ratio)
            {
                const auto key=name+suffix;
                auto p=trial.controls.find(key);
                if(p==trial.controls.end())return;
                values[key]=cap(ratio?p->second*amount:p->second+amount,0.f,100.f);
            };
            const auto shrink=float(stats.count)/(1.8f+stats.count);
            if(stats.mass>1.e-8f)
            {
                const auto db=cap(stats.db/stats.mass*(.36f+.44f*shrink),-5.f,3.4f);
                if(std::abs(db)>.28f)edit(" Level",std::pow(10.f,db*.05f),true);
            }
            if(stats.positionMass>1.e-9f)
            {
                const auto pan=stats.pan/stats.positionMass;
                const auto neural=stats.direction/(stats.colourMass+1.e-6f);
                const auto agree=stats.colourMass>.5f && neural*pan>0 && std::abs(neural-pan)<.21f;
                const auto pos=cap(agree?.76f*pan+.24f*neural:pan,-.88f,.88f);
                if(std::abs(pos)>.032f)edit(" Pan",pos*48.f,false);
            }
            if(pitch && stats.colourMass>1.1f)
            {
                const auto semitones=cap(stats.colour/stats.colourMass,-3.7f,3.7f);
                if(std::abs(semitones)>.28f)edit(" Tune",semitones*(100.f/24.f)*(.52f+.4f*shrink),false);
            }
        }
        return values;
    }

    // Compare the tails and alternate takes of the recorded pads on
    // their own MIDI performances. Then fit the gains together, since a
    // quiet ride and a loud kick often share the same beat. The caller
    // auditions the resulting settings through one real kit afterwards.
    static Parameters microphones(const Trial& source,Line& part,const Objective& objective,
                                  const std::vector<Segment>& segments,const Parameters& positions,
                                  const Report& report)
    {
        const auto program=source.program;
        if((program!=275 && program!=202) || part.notes.size()<5 || part.waveformFit>.24f ||
           source.performance || !source.adjustments.empty())return {};
        std::array<Line,std::size(controls)> hits;
        for(auto& e:part.notes)
        {
            const auto pad=triggerKey(e,program,true)-36;
            if(pad<0 || pad>=int(hits.size()))continue;
            const bool inRange=std::any_of(segments.begin(),segments.end(),[&](auto& region){
                return e.start>=region.start*20 && e.start<(region.start+region.frames)*20;
            });
            if(inRange)hits[size_t(pad)].notes.push_back(e);
        }
        std::vector<size_t> active;
        for(size_t k=0;k<hits.size();++k)if(!hits[k].notes.empty())active.push_back(k);
        if(active.size()<2)return {};
        Comparisons tests;
        std::vector<size_t> group;
        for(size_t j=0;j<active.size();++j)
        {
            const auto k=active[j];
            auto& line=hits[k];
            line.drums=true;
            line.family=programFamily(program);
            line.program=program;
            const std::string name=controls[k];
            const auto key=line.notes.front().key;
            const bool resonant=key==0 || key==5 || (key>=6 && key<=10) || key==15;
            const float ring=key==9?3.5f:key==10?2.4f:key==0?1.8f:resonant?.94f:.56f;
            auto add=[&](float seconds,float semitones=0,int take=0)
            {
                Parameters values;
                if(positions.count(name+" Pan"))values[name+" Pan"]=positions.at(name+" Pan");
                if(seconds>0)values[name+" Release"]=100.f*std::pow(seconds/12.f,.4f);
                if(semitones!=0)values[name+" Tune"]=50.f+semitones*(100.f/24.f);
                if(take)values[name+" Sample"]=take*(100.f/4095.f);
                tests.add(line,program,values);
                group.push_back(j);
            };
            add(0);
            add(ring);
            if(part.resonantFills && key>=6 && key<=8)
            {
                // A tuned tom can be well outside the normal two
                // semitone adjustment. Include shorter, damped versions.
                for(float pitch:{-7.f,-4.f,0.f,3.f,7.f})add(.13f,pitch);
            }
            if(part.resonantFills && (key==0 || key==2))
                for(float pitch:{-3.f,0.f,3.f})add(.095f,pitch);
            // Bound the number of previews even for a very large kit.
            if(active.size()<=10 && (line.notes.size()>1 || resonant))
            {
                add(ring,-2.f);
                add(ring,2.f);
                add(ring,0,1);
                add(ring,0,2);
                if(key==0 || key==2 || key==10 || key==9)
                {
                    add(ring,0,3);
                    add(ring,0,4);
                }
            }
        }
        auto rendered=tests.listen(segments,report);
        Trials trials(active.size());
        for(size_t j=0;j<rendered.size();++j)
        {
            ++part.previews;
            auto& t=rendered[j];
            objective.evaluate(t);
            if(t.power<1.e-11)continue;
            const std::string name=controls[active[group[j]]];
            if(t.adjustments.count(name+" Sample"))t.preference=.0011;
            else if(t.adjustments.count(name+" Tune"))t.preference=.00053;
            trials[group[j]].push_back(std::move(t));
        }
        if(std::any_of(trials.begin(),trials.end(),[](auto& t){return t.empty();}))return {};
        const auto result=compare(objective,trials);
        auto gains=result.gain;
        std::sort(gains.begin(),gains.end());
        const auto reference=std::max(gains[gains.size()/2],.58f*gains.back());
        Parameters settings;
        for(size_t j=0;j<active.size();++j)
        {
            const auto k=active[j];
            const auto& t=trials[j][result.indices[j]];
            const std::string name=controls[k];
            settings.insert(t.adjustments.begin(),t.adjustments.end());
            const float relative=cap(result.gain[j]/reference,.24f,1.72f);
            settings[name+" Level"]=cap(64.f*std::pow(relative,.81f),14.f,100.f);
        }
        return settings;
    }
};
