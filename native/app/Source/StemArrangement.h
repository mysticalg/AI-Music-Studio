#pragma once
#include "PatternAlternatives.h"
#include "LeadContour.h"
#include "BassTracking.h"

// This pass is deliberately upstream of preset selection and effects. Each
// stem gets a fresh pitch/hit detector, sound classifier, plugin audition,
// level and ambience reference. All note times stay on the mix's clock.
namespace aims::rebuild::stems
{
// A polyphonic performance can initially look like one ambiguous
// keyboard, especially when the upper line and bass start together.
// Ask for a second opinion on an independently sustained low register.
inline bool ambiguous(const Settings& settings,const performance::Arrangement& guide,
                      const performance::Analysis& analysis)
{
    if(settings.source || !settings.audition || !settings.harmony || guide.pureTone || guide.individual ||
       settings.separation!=Mode::automatic || guide.lines.size()!=1)return false;
    const auto& line=guide.lines.front();
    if(line.drums || line.notes.size()<6)return false;
    // A string or brass section can have a very confident single
    // *family* while still containing several independent musicians.
    if(analysis.positions.size()>=2)return true;
    if(line.confidence>.52f)return false;
    int low=0,high=0;
    for(auto& note:line.notes)
    {
        if(note.confidence<.56f || note.end-note.start<100)continue;
        if(note.key<=47 && note.sustain>.70f)++low;
        if(note.key>=54)++high;
    }
    return low>=4 && high>=6 && size_t(low)*18>=line.notes.size();
}

inline bool wanted(const Settings& settings,const performance::Arrangement& guide)
{
    if(settings.source || settings.separation==Mode::direct)return false;
    if(settings.stemFolder!=juce::File() || settings.separation!=Mode::automatic)return true;
    if(!settings.audition || guide.pureTone || guide.lines.size()<2)return false;
    size_t present=0;
    for(const auto& line:guide.lines)
        if(line.notes.size()>1 || (line.notes.size()==1 && line.notes[0].end-line.notes[0].start>=330))
            ++present;
    return present>1;
}

inline double power(const std::vector<Slice>& frames)
{
    double total=0;
    for(const auto& s:frames)total+=s.energy*s.energy+s.side*s.side;
    return total/std::max(size_t(1),frames.size());
}

inline bool shared(const performance::Played& note,const performance::Line& line,int threshold=75)
{
    auto near=std::lower_bound(line.notes.begin(),line.notes.end(),note.start-threshold,
                              [](const auto& a,int time){return a.start<time;});
    for(;near!=line.notes.end() && near->start<=note.start+threshold;++near)
        if(near->key==note.key)return true;
    return false;
}

inline size_t agreement(const performance::Line& part,const performance::Line& guide)
{
    if(part.drums!=guide.drums)return 0;
    return size_t(std::count_if(part.notes.begin(),part.notes.end(),[&](auto& note){return shared(note,guide);}));
}

inline bool bassFamily(int family)
{
    return performance::isBass(family);
}

inline void reconcileKit(performance::Line& isolated,const performance::Line& guide)
{
    if (!guide.drums || !isolated.drums || guide.notes.empty())return;
    // Separation can shorten the end of a hat, or put a piece of a clap
    // into a nearby snare. Compare like voices at the same instant. Keep
    // the clean stem's timing, with the full mix supplying the decay cue.
    const auto same=[](int a,int b) {
        return a==b || (a>=2 && a<=5 && a/2==b/2);
    };
    std::vector<performance::Played> confirmed;
    for(auto& e:isolated.notes)
    {
        const auto first=std::lower_bound(guide.notes.begin(),guide.notes.end(),e.start-39,
                                         [](auto& n,int t){return n.start<t;});
        const performance::Played* best=nullptr;
        for(auto it=first;it!=guide.notes.end() && it->start<e.start+40;++it)
            if(same(e.key,it->key) && (!best || it->confidence>best->confidence))best=&*it;
        if(best)
        {
            if(best->key!=e.key && best->confidence>e.confidence*.81f)e.key=best->key;
            e.confidence=std::max(best->confidence,e.confidence);
        }
        else if(e.confidence<.61f && guide.notes.size()>.66*isolated.notes.size())continue;
        confirmed.push_back(e);
    }
    if(!confirmed.empty())isolated.notes=std::move(confirmed);
}

inline void recoverNotes(performance::Line& part,const performance::Line& guide,bool native,
                         const performance::Selection& options)
{
    using namespace performance;
    const auto fraction=double(agreement(part,guide))/std::max(size_t(1),guide.notes.size());
    if(part.drums){reconcileKit(part,guide);return;}
    if(!native && fraction<.27)return;
    // The built-in masks start from guide notes. Mask edges can themselves
    // look like new attacks, so require corroboration for an extra note.
    if(native && guide.traced)
    {
        auto detected=std::move(part.notes);
        std::vector<bool> used(detected.size());
        part.notes.clear();
        const bool sparse=guide.notes.size()>=3 && guide.notes.size()<detected.size()*.63;
        const bool sustained=guide.family==strings || guide.family==pad || guide.family==organ ||
                             guide.family==stringSynth || guide.family==choir;
        for(auto& seed:guide.notes)
        {
            auto next=std::lower_bound(detected.begin(),detected.end(),seed.start-97,
                [](const auto& e,int time){return e.start<time;});
            size_t best=detected.size();
            float quality=0;
            for(;next!=detected.end() && next->start<=seed.start+97;++next)
            {
                if(next->key!=seed.key)continue;
                const auto j=size_t(next-detected.begin());
                float q=next->confidence-.0035f*std::abs(next->start-seed.start);
                if(!used[j] && q>quality){quality=q;best=j;}
            }
            if(best==detected.size())
            {
                if(!seed.proposal && (seed.confidence>.65f || seed.onset>.45f ||
                                      seed.family[size_t(guide.family)]>.55f))
                    part.notes.push_back(seed);
                continue;
            }
            used[best]=true;
            // Keep the more precise transient in the original recording.
            // Measure velocity, spectrum and articulation on the stem itself.
            auto& e=detected[best];
            if(!seed.proposal && (seed.onset>.38f || std::abs(seed.start-e.start)<32))
                e.start=seed.start;
            if(sustained && seed.end-seed.start>440 && seed.sustain>.54f)
                e.end=guide.chords?seed.end:std::max(e.end,seed.end);
            if(!seed.proposal)
            {
                e.confidence=std::max(e.confidence,seed.confidence);
                for(size_t k=0;k<e.family.size();++k)e.family[k]=.62f*e.family[k]+.38f*seed.family[k];
                for(size_t k=0;k<e.ensemble.family.size();++k)
                    e.ensemble.family[k]=.58f*e.ensemble.family[k]+.42f*seed.ensemble.family[k];
            }
            if(e.end-e.start>=26)part.notes.push_back(e);
        }
        for(size_t j=0;!guide.chords && j<detected.size();++j)
        {
            auto& n=detected[j];
            if(used[j] || n.end-n.start<65 || n.confidence<.71f || n.onset<.47f)continue;
            if(n.family[size_t(guide.family)]>(sparse?.58f:.71f) && n.clarity>.41f && !shared(n,guide,90))
                part.notes.push_back(n);
        }
    }
    else if(native && guide.confidence>.23f)
    {
        const auto local=std::move(part.notes);
        part.notes=guide.notes;
        for(auto& n:local)
            if(n.confidence>.82f && n.onset>.77f && n.clarity>.64f && n.end-n.start>132 &&
               n.family[size_t(guide.family)]>.69f && !shared(n,guide,96))part.notes.push_back(n);
    }
    else if(guide.confidence>.42f && part.family==guide.family)
    {
        auto low=bassFamily(part.family);
        std::vector<Played> retained;
        for(auto& e:part.notes)
        {
            if(!shared(e,guide,90))
            {
                // An octave move confined to a single split can be a
                // missing fundamental. Compare the simultaneous mix vote.
                auto first=std::lower_bound(guide.notes.begin(),guide.notes.end(),e.start-53,
                                            [](auto& n,int t){return n.start<t;});
                bool replaced=false;
                for(auto it=first;it!=guide.notes.end() && it->start<=e.start+53;++it)
                {
                    if(std::abs(it->key-e.key)==12 && it->onset>.44f && it->confidence>.71f &&
                       !shared(*it,part,85) && it->family[size_t(part.family)]>.32f &&
                       it->confidence+.17f>e.confidence)
                    {
                        auto copy=*it;
                        copy.start=e.start;
                        copy.end=std::max(copy.start+20,copy.end);
                        retained.push_back(copy);
                        replaced=true;
                        break;
                    }
                }
                if(replaced)continue;
                if(fraction>.77 && ((e.confidence<.71f && e.onset<.44f) ||
                   (low && e.key>=53 && e.family[size_t(part.family)]<.45f) ||
                   (e.end-e.start<75 && e.onset<.73f)))continue;
            }
            retained.push_back(e);
        }
        if(!retained.empty())part.notes=std::move(retained);
        std::vector<Played> additions;
        for(auto& n:guide.notes)
        {
            if(n.confidence<.81f || n.onset<.61f || n.end-n.start<76 || shared(n,part,85) ||
               n.family[size_t(guide.family)]<.57f)continue;
            if(low && part.confidence>.81f && n.family[size_t(guide.family)]<.9f)continue;
            additions.push_back(n);
        }
        part.notes.insert(part.notes.end(),additions.begin(),additions.end());
    }
    std::stable_sort(part.notes.begin(),part.notes.end(),[](auto& a,auto& b){return a.start<b.start;});
    const int role=native?guide.family:part.family;
    part.traced=native && guide.traced;
    selectVoice(part,relatedVoice(part.notes,role),options);
}

inline void checkVoicing(performance::Arrangement& local,const performance::Arrangement& guide,
                         const performance::Selection& options,const Stem& source,double relative,
                         const performance::Arrangement& combined,bool native)
{
    using namespace performance;
    for(auto& line:local.lines)
    {
        line.stem=source.name.toStdString();
        if(line.notes.empty())continue;
        double highest=0;
        const Line* best=nullptr;
        for(auto& candidate:guide.lines)
        {
            if(candidate.drums!=line.drums)continue;
            if(native && source.hint>=0 && source.hint!=candidate.family)continue;
            const auto score=2.*agreement(line,candidate)/(line.notes.size()+candidate.notes.size());
            if(score>highest || (native && candidate.traced && candidate.family==source.hint && best==nullptr))
            {best=&candidate;highest=score;}
        }
        if(line.drums)
        {
            if(best && highest>.24)reconcileKit(line,*best);
            continue;
        }
        if(source.spatial)continue;
        if(best && best->family!=line.family && highest>.54 && best->confidence>.36f
           && best->confidence>line.confidence+.14f)
            selectVoice(line,best->family,options);
        else if(source.hint>=0 && source.hint!=line.family && line.confidence<.34f)
            selectVoice(line,source.hint,options);
        if(native && best && best->traced && highest==0 &&
           std::all_of(best->notes.begin(),best->notes.end(),[](auto& n){return n.proposal;}))
        {
            line.notes.clear();
            continue;
        }
        if(best && (line.family==best->family || native) && (highest>.20 || native))
            recoverNotes(line,*best,native,options);
        if(!native)
            for(const auto& prior:combined.lines)
            {
                if(prior.drums)continue;
                const bool same=prior.family==line.family;
                const auto fraction=double(agreement(line,prior))/std::max(size_t(1),line.notes.size());
                if((same && fraction>.58 && relative< -15) || (fraction>.84 && relative< -22))
                {
                    line.notes.clear();
                    break;
                }
                // Bass harmonics in "other" often have the same onset
                // and key as the bass part, but much lower confidence.
                if(((prior.stem=="bass" || bassFamily(prior.family)) && fraction>.04) || (same && fraction>.18))
                    std::erase_if(line.notes,[&](auto& n){
                        return shared(n,prior,57) && (same || n.key<53 || n.confidence<.68f);
                    });
            }
    }
    std::erase_if(local.lines,[&](const auto& line){
        if(line.notes.empty())return true;
        if(line.drums)return false;
        if(!native && relative< -25 && line.confidence<.31f)return true;
        if(!native && relative< -14 && line.confidence<.21f && source.name!="vocals")return true;
        if(!native && source.name=="guitar" && line.family!=guitar &&
           relative< -17 && line.confidence<.42f)return true;
        if(relative< -15 && line.notes.size()<2 && line.notes[0].end-line.notes[0].start<140)return true;
        return false;
    });
}

// The stereo groove classifiers can hear stacked hats, ghost snares and
// hand percussion that a single drum machine cannot voice. Propose these
// articulations only when the separated kit agrees on the main pulse.
inline bool rebuild(Estimate& result,const juce::File& input,ImportTiming timing,
                    const Settings& settings,const Settings& requested,const Audio& stereo,
                    const std::vector<Slice>& frames,const std::vector<float>& pulseAudio,double rms,
                    const fingerprint::Fingerprint& scene,const std::vector<fingerprint::Frame>& levels,
                    const performance::Selection& selected,const performance::Analysis& mix,
                    const performance::Arrangement& guide,const Progress& fn)
{
    const bool automatic=settings.separation==Mode::automatic && settings.stemFolder==juce::File();
    Session session,details;
    performance::Arrangement traced=guide,secondary;
    if(selected.sources)performance::traceParts(traced,*selected.sources,selected);
    session.prepare(input,timing,result.seconds,settings.separation,settings.stemFolder,traced,selected.sources,
                    [&](double p,const String& status){progress(fn,.32+.25*p,status);},mix.positions,
                    selected.original,mix.stereoAccompaniment);
    const auto pair=session.method=="stereo-pair";
    result.separationNote=session.detail;
    if(session.files.empty())return false;
    performance::SpatialParts mainField,innerField;
    // Remember the intact accompaniment only for a spatial subdivision.
    // A child by itself cannot distinguish a pair of keys from a pair of players.
    std::unique_ptr<performance::Signal> accompaniment;
    performance::Analysis sceneImage;
    if(!pair && selected.original && session.files.front().spatial)
        mainField=performance::hearPositions(*selected.original,mix.positions,[&](double p){
            progress(fn,.57+.018*p,"Checking pitches in the original stereo mix");
        });
    const auto reference=power(frames);
    performance::Arrangement combined;
    combined.tempo=result.bpm;
    combined.beatsPerBar=guide.beatsPerBar;
    combined.beatSupport=result.confidence;
    StemEffects effects;
    juce::AudioFormatManager formats;
    formats.registerBasicFormats();
    struct Work
    {
        Stem stem;
        double from=0,to=1;
        bool child=false;
    };
    std::vector<Work> queue;
    for(size_t i=0;i<session.files.size();++i)
        queue.push_back({session.files[i],double(i)/session.files.size(),double(i+1)/session.files.size(),false});
    double fit=0,mass=0;
    bool skippedVocal=false,matchedEnsemble=false;
    // The rejected vocal stem and drum attacks must not seed pitches
    // in the harmonic comparison. Sum each original tonal stem once,
    // before any further subdivision of the accompaniment.
    std::unique_ptr<performance::Signal> instrumental,other;
    std::vector<float> kitGuide;
    const auto wantsTexture=settings.audition && !pair && session.method!="native" &&
        selected.drums && selected.harmony && !selected.solo && selected.instrument<0 &&
        !selected.requested.custom && selected.library.empty() && result.seconds<=1800.;
    // A muted singer must not make the instrumental faders follow a
    // sung phrase. Sum the retained parent stems on their common clock.
    // Never open a disabled stem or count its children a second time.
    std::unique_ptr<performance::Signal> kept;
    if(!pair && session.method!="native" && settings.audition &&
       std::any_of(session.files.begin(),session.files.end(),[&](const auto& stem){
           return (settings.skipVocals && stem.name=="vocals") || (!selected.drums && stem.name=="drums");
       }))kept=std::make_unique<performance::Signal>(result.seconds,performance::rate,true);
    PatternAlternatives patterns;
    std::string grooveStyle;
    float grooveSupport=0;
    for(size_t position=0;position<queue.size();++position)
    {
        const auto task=queue[position];
        const auto& source=task.stem;
        const auto native=task.child || session.method=="native";
        const auto& referenceGuide=task.child?secondary:native?traced:guide;
        double progressInPart=0.;
        auto update=[&](double fraction,const String& action)
        {
            const double extra=mainField.empty()?0.:.018;
            progressInPart=std::max(progressInPart,double(limit(fraction)));
            progress(fn,.57+extra+(.204-extra)*(task.from+progressInPart*(task.to-task.from)),
                action+" / "+source.name+" ("+String(int(position+1))+" of "+String(int(queue.size()))+")");
        };
        auto record=object({{"stem",source.name},{"tracks",0},{"notes",0}});
        auto set=[&](const juce::Identifier& key,var v){record.getDynamicObject()->setProperty(key,v);};
        result.stemInfo.add(record);
        const bool wide=source.name.endsWith("stereo accompaniment");
        if(source.spatial)set(wide?"stereo_accompaniment":"stereo_position",true);
        const bool kit=source.name=="drums";
        if(kit && !selected.drums){set("status","disabled");continue;}
        if(settings.skipVocals && source.name=="vocals")
        {
            skippedVocal=true;
            set("status","disabled");
            continue;
        }
        update(0,"Measuring dynamics");
        std::unique_ptr<juce::AudioFormatReader> reader(formats.createReaderFor(source.path));
        expect(reader!=nullptr,"Cannot reopen a separated instrument.");
        auto clock=importTiming(source.path,*reader);
        const double seconds=clock.length/reader->sampleRate;
        Audio audio;
        audio.init(seconds,reader->numChannels==2);
        performance::Signal signal(seconds,reader->sampleRate,reader->numChannels==2);
        std::vector<float> transients;
        auto slices=scan(*reader,clock,seconds,[&](double p,const auto& message){
            update(.41*p,message);
            return true;
        },transients,audio,signal);
        reader.reset();
        const double energy=power(slices);
        expect(std::isfinite(energy),"Invalid audio in one or more source parts.");
        const auto relative=10.*std::log10(energy/std::max(1.e-15,reference)+1.e-14);
        set("relative_db",relative);
        if(energy<1.e-12 || relative< -35.)
        {
            set("status","quiet");
            continue;
        }
        if(kit && !native && !pair)kitGuide=performance::low::guide(signal);
        // Keep the original accompaniment as the comparison target even
        // if the first arrangement divides it by estimated instrument.
        if(wantsTexture && !task.child && source.name=="other" && relative>=-23. &&
           std::any_of(combined.lines.begin(),combined.lines.end(),[](const auto& line){return line.drums;}))
            other=std::make_unique<performance::Signal>(signal);
        if(kept && !task.child)
        {
            for(size_t j=0;j<std::min(kept->mid.size(),signal.mid.size());++j)
                kept->mid[j]+=signal.mid[j];
            for(size_t j=0;j<std::min(kept->side.size(),signal.side.size());++j)
                kept->side[j]+=signal.side[j];
            for(size_t j=0;j<std::min(kept->fullBand.size(),signal.fullBand.size());++j)
            {
                auto& dst=kept->fullBand[j];
                const auto& inputBand=signal.fullBand[j];
                const float power=inputBand[0]*inputBand[0]+inputBand[1]*inputBand[1];
                dst[4]+=inputBand[4]*power;
                for(int b=0;b<4;++b)dst[b]=std::hypot(dst[b],inputBand[b]);
            }
        }
        if(automatic && !pair && !native && !kit && settings.audition && selected.harmony &&
           selected.instrument<0 && !selected.solo && !selected.drumsOnly && source.name!="vocals")
        {
            if(!instrumental)
                instrumental=std::make_unique<performance::Signal>(result.seconds,signal.sourceRate,false);
            for(size_t j=0;j<std::min(instrumental->mid.size(),signal.mid.size());++j)
                instrumental->mid[j]+=signal.mid[j];
            for(size_t j=0;j<std::min(instrumental->fullBand.size(),signal.fullBand.size());++j)
                for(int b=2;b<4;++b)
                    instrumental->fullBand[j][b]=std::hypot(instrumental->fullBand[j][b],signal.fullBand[j][b]);
        }
        auto opts=selected;
        if(!kit && !pair)
            opts.dance=std::max(performance::dancePulse(combined,result.bpm),
                                .62f*performance::dancePulse(guide,result.bpm));
        if(source.spatial && !pair)
        {
            opts.field=task.child?&innerField:&mainField;
            opts.position=source.position;
            opts.wideSource=wide;
            if(source.position<opts.field->size())
                set("measured_pan",(*opts.field)[source.position].pan);
        }
        if(pair){opts.survey=nullptr;opts.original=&signal;}
        opts.guided=native && !source.spatial && source.hint>=0;
        if(source.name!="other" || task.child)opts.sources=nullptr;
        opts.stem=source.name.toStdString();
        opts.separateBass=std::any_of(combined.lines.begin(),combined.lines.end(),[](const auto& line){
            return line.stem=="bass" || performance::isBass(line.family);
        });
        opts.bpm=result.bpm;
        opts.tempoLocked=!kit || selected.tempoLocked || guide.beatSupport>0.;
        opts.drums=opts.drumsOnly=kit;
        opts.solo=!kit && (source.name!="other" || task.child);
        if(source.name=="vocals")opts.harmony=false;
        auto analysis=performance::detect(signal,[&](double p){update(.11+.225*p,"Detecting notes and attacks");});
        if(kit)analysis.strikes=performance::detectStrikes(signal,[&](double p){
            update(.335+.11*p,"Resolving percussion articulations");
        });
        const bool layered=!native && source.name=="other" && opts.sources && opts.harmony;
        performance::SourceMap residual;
        if(layered)
        {
            residual=performance::identifySources(signal,[&](double p){
                update(.34+.085*p,"Tracing instruments in the accompaniment");
            },analysis.positions.empty());
            opts.sources=&residual;
            // A bass-and-keys duet often leaves only a keyboard in the
            // accompaniment. Check the mix guide against the isolated
            // part before dividing its harmonics among more instruments.
            const performance::Line* single=nullptr;
            size_t count=0;
            for(auto& line:traced.lines)
            {
                if(line.drums || (performance::isBass(line.family) && opts.separateBass))continue;
                if(line.notes.size()>=2 && (line.confidence>=.28f || (line.traced && line.notes.size()>=6)))
                {++count;single=&line;}
            }
            if(count==1 && single->confidence>.47f && analysis.positions.empty())
            {
                const auto g=size_t(performance::sourceGroup(single->family));
                const auto amount=residual.activity[g]+residual.power[g];
                if(residual.presence[g]>.34f && amount>.93f)opts.solo=true;
            }
        }
        auto local=performance::match(signal,analysis,opts);
        if(kit && !opts.tempoLocked && local.beatSupport>0.)
        {
            result.bpm=opts.bpm=combined.tempo=local.tempo;
            result.confidence=combined.beatSupport=local.beatSupport;
        }
        checkVoicing(local,referenceGuide,opts,source,relative,combined,native);
        if(!native && !pair && source.name=="bass" && relative>=-30. &&
           performance::low::recover(signal,kitGuide,opts,combined,local,[&](double p){
               update(.34+.09*p,"Checking sustained bass fundamentals");
           }))
            set("recovered_bass",true);
        if(local.lines.empty())
        {
            set("status","no independent notes");
            continue;
        }
        const bool comparePatterns=kit && !pair && selected.audition && settings.harmony && !stereo.side.empty() &&
            result.seconds>=3. && guide.lines.size()>1 && local.lines.size()==1 &&
            local.lines.front().notes.size()>=8;
        if(comparePatterns)
        {
            patterns.analyse(stereo,frames,local.lines.front(),pulseAudio,rms,result.seconds,result.bpm,
                             [&](double p,const String& message){
                update(.45+.036*limit((p-.35)/.55),message);return true;
            },selected.autoInserts);
        }
        const auto alternative=patterns.candidate(source.name);
        bool fitted=false,accepted=false;
        auto measureEffects=[&]() -> SourceEffects& {
            auto& fx=effects[opts.stem];
            if(fx.levels.empty())
            {
                fx.levels=fingerprint::envelopes(audio);
                fx.scene=fingerprint::measure(fx.levels,nullptr,result.bpm*8);
                fingerprint::reflections(audio,fx.scene);
                fingerprint::identify(audio,fx.scene);
            }
            return fx;
        };
        if(layered && !pair && !opts.solo && opts.audition)
        {
            auto selection=opts;
            selection.autoInserts=sourceSelection(requested,result.bpm).autoInserts;
            if(performance::matchEnsemble(signal,analysis,selection,combined,local,[&](double p){
                update(.44+.5*p,"Comparing sustained melody, chords and ringing attacks");
            }))
            {
                accepted=fitted=matchedEnsemble=true;
                set("independent_layers",true);
            }
        }
        if(!accepted && alternative)
        {
            const auto passages=local;
            update(.49,"Testing the rhythm and phrasing against the isolated part");
            performance::refine(signal,analysis,opts,local,[&](double p){
                update(.49+(layered?.102:.20)*p,"Auditioning instrument tones");
            });
            performance::refine(signal,analysis,opts,*alternative,[&](double p){
                update(layered?.595+.11*p:.70+.22*p,"Comparing alternative layers against this part");
            },&passages);
            fitted=true;
            set("alternative_style",patterns.genre);
            set("layered_fit",alternative->similarity);
            set(kit?"isolated_kit_fit":"direct_fit",local.similarity);
            if(kit)
            {
                float overlap=0;
                auto unionKit=patterns.reinforce(local,overlap);
                if(overlap>.54f)
                {
                    set("hit_agreement",overlap);
                    grooveStyle=patterns.genre.toStdString();
                    grooveSupport=patterns.evidence*std::min(1.f,.36f+.72f*overlap);
                }
                if(!unionKit.lines.empty())
                {
                    performance::refine(signal,analysis,opts,unionKit,[&](double p){
                        update(.92+.034*p,"Checking quiet strokes in the drum layers");
                    },&passages);
                    set("combined_fit",unionKit.similarity);
                    if(unionKit.similarity>local.similarity-.007f*overlap)
                    {
                        local=std::move(unionKit);
                        set("combined_selected",true);
                    }
                }
            }
            if(source.name=="bass")
            {
                float agreement=0;
                auto bass=patterns.bassPhrases(local,agreement);
                if(agreement>0)set("note_agreement",agreement);
                if(!bass.lines.empty())
                {
                    const bool doubled=bass.lines.size()>1;
                    performance::refine(signal,analysis,opts,bass,[&](double p){
                        update(.92+.034*p,"Checking bass articulation against the beat");
                    },&passages);
                    set("combined_fit",bass.similarity);
                    // Extra voices need a real reduction in error. At
                    // equal fit, prefer a pitch and attack corroborated
                    // by both the beat and the continuous spectrum.
                    if(bass.similarity>local.similarity+(doubled?.001f:-.005f*agreement))
                    {
                        local=std::move(bass);
                        set("combined_selected",true);
                    }
                }
            }
            if(kit && (patterns.substitutions || alternative->similarity<local.similarity))
            {
                auto voices=patterns.remapKit(local.lines.front());
                if(!voices.lines.empty())
                {
                    performance::refine(signal,analysis,opts,voices,[&](double p){
                        update(.92+.034*p,"Balancing individual kit pieces");
                    },&passages);
                    set("individual_fit",voices.similarity);
                    if(voices.similarity>alternative->similarity)
                    {
                        *alternative=std::move(voices);
                        patterns.substitutions=0;
                    }
                }
            }
            // A style label alone never replaces the isolated performance.
            const bool confirmKeys=layered && selected.survey && !pair && !opts.solo;
            if(!confirmKeys && alternative->similarity>local.similarity+(kit?.0015f:.012f))
            {
                accepted=true;
                if(kit)result.kitFallbacks+=patterns.substitutions;
                grooveStyle=patterns.genre.toStdString();
                grooveSupport=patterns.evidence;
                local=std::move(*alternative);
            }
            set("alternative_selected",accepted);
        }
        if(!accepted && layered && !opts.solo && details.files.empty())
        {
            float overlap=0;
            auto lead=performance::melody::candidate(signal,local,referenceGuide,opts,overlap,[&](double p){
                update((fitted?.71:.43)+.018*p,"Checking for a single lead instrument");
            });
            if(!lead.lines.empty())
            {
                const auto passages=local;
                if(!fitted)
                    performance::refine(signal,analysis,opts,local,[&](double p){
                        update(.45+.12*p,"Auditioning instrument tones");
                    });
                auto strings=opts;
                strings.instrument=performance::guitar;
                performance::refine(signal,analysis,strings,lead,[&](double p){
                    update((fitted?.73:.57)+.11*p,"Comparing the lead and its overtones");
                },&passages);
                fitted=true;
                set("lead_fit",lead.similarity);
                set("accompaniment_fit",local.similarity);
                set("lead_overlap",overlap);
                if(local.lines.size()==1)
                {
                    const auto& echoes=measureEffects().scene;
                    auto listen=[&](const performance::Line& line){
                        auto chain=line.presetInserts;
                        Array<var> extra;
                        extra.add(object({{"id","AI Parametric EQ"},{"values",correctiveEq(line)}}));
                        if(opts.autoInserts && requested.delay!=fingerprint::off && echoes.measured)
                        {
                            auto preview=requested;
                            preview.space=preview.chorus=preview.flanger=preview.phaser=fingerprint::off;
                            fingerprint::apply(extra,preview,echoes,echoes,Voice{},0);
                        }
                        for(const auto& effect:extra)chain.push_back(readInsert(effect));
                        return performance::phraseFit(analysis,line,chain);
                    };
                    const auto direct=listen(local.lines.front());
                    const auto single=listen(lead.lines.front());
                    set("lead_pitch_fit",single);
                    set("accompaniment_pitch_fit",direct);
                    accepted=single>direct+.018f-.032f*overlap;
                }
                else accepted=lead.similarity>local.similarity+.012f;
                set("lead_selected",accepted);
                if(accepted)local=std::move(lead);
            }
        }
        if(!accepted && layered && !opts.solo && details.files.empty())
        {
            // Demucs can put several independent performances in "other".
            // Split the actual accompaniment, then repeat note, patch and
            // effects analysis on each individual stereo signal.
            secondary=local;
            auto& lines=secondary.lines;
            const auto fromMix=std::count_if(traced.lines.begin(),traced.lines.end(),[&](const auto& p){
                return !p.drums && (!performance::isBass(p.family) || !opts.separateBass) &&
                       (p.confidence>.26f || (p.notes.size()>=6 && p.traced));
            });
            const auto* map=&residual;
            performance::traceParts(secondary,residual,opts);
            if(fromMix>=2 &&
               std::any_of(traced.lines.begin(),traced.lines.end(),[](const auto& p){return p.traced;}))
            {
                std::vector<performance::Line> supported;
                for(auto& line:traced.lines)
                {
                    if(line.drums || (performance::isBass(line.family) && opts.separateBass))continue;
                    const auto g=size_t(performance::sourceGroup(line.family));
                    if(residual.activity[g]<.004f && residual.presence[g]<.065f &&
                       selected.sources->presence[g]<.12f)continue;
                    supported.push_back(line);
                }
                const auto addition=std::any_of(lines.begin(),lines.end(),[&](const auto& part){
                    const auto g=size_t(performance::sourceGroup(part.family));
                    if(std::any_of(supported.begin(),supported.end(),[&](const auto& known){
                        return size_t(performance::sourceGroup(known.family))==g;
                    }))return false;
                    return part.notes.size()>=3 && residual.presence[g]>.26f &&
                           (residual.activity[g]>.115f || residual.power[g]>.113f) &&
                           (selected.sources->presence[g]>.14f || part.confidence>.54f);
                });
                if(supported.size()>=2 && (supported.size()>=lines.size() || !addition))
                {
                    // The low register or drums can mask a quiet melody
                    // during the first pass. Retain an independently
                    // articulated line revealed in the accompaniment.
                    for(const auto& extra:lines)
                    {
                        using namespace performance;
                        if(!isWind(extra.family) || extra.notes.size()<4 || extra.confidence<.20f)continue;
                        const auto g=size_t(sourceGroup(extra.family));
                        const bool conditional=extra.traced && std::all_of(extra.notes.begin(),extra.notes.end(),
                            [](auto& n){return n.proposal;});
                        if(!conditional && (residual.presence[g]<.12f || residual.activity[g]<.016f ||
                           selected.sources->presence[g]<.068f))continue;
                        if(std::any_of(supported.begin(),supported.end(),[](auto& l){return isWind(l.family);}))continue;
                        int independent=0;
                        for(auto& n:extra.notes)
                            if((conditional || !n.proposal) && n.confidence>.51f && n.end>n.start+115 &&
                               std::none_of(supported.begin(),supported.end(),[&](auto& l){return shared(n,l,76);}))
                                ++independent;
                        if(independent>=3 && (conditional || independent*2>=int(extra.notes.size())))supported.push_back(extra);
                    }
                    lines=std::move(supported);
                    map=selected.sources;
                }
            }
            if((lines.size()>=2 && lines.size()<=7) || !analysis.positions.empty())
            {
                const auto offset=std::max(progressInPart,fitted?.71:.43);
                details.prepare(source.path,clock,seconds,Mode::native,{},secondary,map,
                                [&](double p,const String& action){update(offset+.065*p,action);},analysis.positions,
                                nullptr,analysis.stereoAccompaniment);
                if(details.files.size()>=2)
                {
                    if(details.files.front().spatial)
                        innerField=performance::hearPositions(signal,analysis.positions,[&](double p){
                            update(offset+.065+.005*p,"Checking pitches across the accompaniment");
                        });
                    std::vector<Work> layers;
                    const auto begin=task.from+(offset+.07)*(task.to-task.from);
                    const auto width=(task.to-begin)/details.files.size();
                    for(auto stem:details.files)
                    {
                        stem.name="other / "+stem.name;
                        layers.push_back({std::move(stem),begin+width*layers.size(),begin+width*(layers.size()+1),true});
                    }
                    if(details.files.front().spatial && selected.audition && selected.autoInserts &&
                       !analysis.stereoAccompaniment && !analysis.image.empty() &&
                       analysis.positions.size()==layers.size() && layers.size()<=6)
                    {
                        accompaniment=std::make_unique<performance::Signal>(std::move(signal));
                        sceneImage.spectrum=std::move(analysis.spectrum);
                        sceneImage.image=std::move(analysis.image);
                        sceneImage.positions=std::move(analysis.positions);
                        sceneImage.availableBands=analysis.availableBands;
                    }
                    queue.insert(queue.begin()+position+1,layers.begin(),layers.end());
                    effects.erase(opts.stem);
                    set("status","subdivided");
                    set("layers",int(layers.size()));
                    continue;
                }
            }
        }
        update(fitted?.96:.52,"Matching effects");
        auto& fx=measureEffects();
        if(!fitted)
        {
            const auto trial=performance::melody::compareSustain(signal,analysis,opts,local,[&](double p){
                update(.52+.41*p,"Comparing sustained melody notes");
            });
            if(trial.compared)
            {
                set("melody_pitch_fit",trial.originalPitch);
                set("sustained_pitch_fit",trial.pitch);
                set("sustained_fit",trial.revised);
                set("sustained_selected",trial.selected);
                fitted=true;
            }
        }
        if(!fitted)
            performance::refine(signal,analysis,opts,local,[&](double p){
                update(.56+.37*p,"Auditioning instrument tones");
            });
        if(kit)
        {
            if(selected.original && performance::matchCymbals(*selected.original,signal,analysis,opts,local,
                [&](double p){update(.957+.012*p,"Checking bright strokes against the original kit");}))
                set("closed_hat_response",true);
            // Alternate racks detect hits independently. A later audition
            // must not put the separator's quiet leakage back into a rest.
            for(auto& part:local.lines)performance::removeDrumBleed(part,analysis);
            std::erase_if(local.lines,[](const auto& line){return line.notes.empty();});
            if(local.lines.empty())
            {
                set("status","no independent notes");
                continue;
            }
        }
        if(settings.audition)
            performance::refineAmbience(signal,analysis,sourceSelection(requested,result.bpm),local,
                requested.space==fingerprint::automatic && fx.scene.spaceProfile<0 &&
                !(fx.scene.measured && requested.delay==fingerprint::automatic &&
                  local.lines.size()==1 && local.lines.front().family==performance::guitar),
                requested.chorus==fingerprint::automatic && fx.scene.motionScore<=0,
                [&](double p){update((fitted?.96:.93)+.03*p,p<.55?"Comparing stereo width and note tails":
                                                           "Matching synth controls to the spectrogram");});
        auto count=0;
        for(auto& part:local.lines)
        {
            count+=int(part.notes.size());
            combined.lines.push_back(std::move(part));
        }
        fit+=local.similarity*energy;
        mass+=energy;
        set("tracks",int(local.lines.size()));
        set("notes",count);
        set("source_fit",local.similarity);
        set("status","analysed");
        update(1,"Matched");
    }
    if(skippedVocal && combined.lines.empty())
        throw std::runtime_error("No instrumental notes or drum hits found in the remaining stems.");
    if(combined.lines.empty() || (automatic && !skippedVocal && combined.lines.size()<2 && guide.lines.size()>1))
    {
        if(!automatic)throw std::runtime_error("No independent notes or hits found in the separated parts.");
        result.separationNote=session.method+" could not isolate independent sources. Used the complete signal.";
        return false;
    }
    result.separation=session.method;
    combined.similarity=float(fit/std::max(mass,1.e-16));
    combined.layered=combined.lines.size()>1;
    if(matchedEnsemble)result.separationNote+=" Matched independent sustained and struck layers.";
    performance::Analysis retained;
    if(kept)
    {
        double error=0,energy=0;
        if(selected.original && selected.original->mid.size()==kept->mid.size())
        {
            for(size_t j=0;j<kept->mid.size();++j)
            {
                const auto side=j<selected.original->side.size()?selected.original->side[j]:0.f;
                const double midDiff=kept->mid[j]-selected.original->mid[j],sideDiff=kept->side[j]-side;
                error+=midDiff*midDiff+sideDiff*sideDiff;
                energy+=double(kept->mid[j])*kept->mid[j]+double(kept->side[j])*kept->side[j];
            }
        }
        if(energy>0 && error<.00032*energy)kept.reset();
    }
    if(kept)
    {
        for(auto& frame:kept->fullBand)
        {
            const auto all=frame[0]*frame[0]+frame[1]*frame[1];
            frame[4]=all>1.e-12f?std::clamp(frame[4]/all,0.f,1.f):.5f;
        }
        retained.spectrum=performance::measure(*kept);
        retained.availableBands=mix.availableBands;
        result.separationNote+=" Balanced against the enabled stems.";
    }
    const auto& target=kept?retained:mix;
    auto selection=selected;
    if(kept)selection.original=kept.get();
    bool keyboard=session.method=="native" && !kept && !matchedEnsemble && selected.original &&
        performance::matchKeyboard(*selected.original,target,selection,combined,[&](double p){
            progress(fn,.774+.033*p,"Comparing shared keyboard articulations across stereo positions");
        });
    if(!keyboard && accompaniment && !matchedEnsemble)
    {
        performance::Arrangement field;
        field.tempo=combined.tempo;
        field.beatSupport=combined.beatSupport;
        field.beatsPerBar=combined.beatsPerBar;
        std::vector<size_t> members;
        for(size_t i=0;i<combined.lines.size();++i)
            if(combined.lines[i].stem.starts_with("other / position "))
            {
                members.push_back(i);
                field.lines.push_back(combined.lines[i]);
            }
        auto fieldOptions=selection;
        fieldOptions.original=accompaniment.get();
        fieldOptions.sources=nullptr;
        if(performance::matchKeyboard(*accompaniment,sceneImage,fieldOptions,field,[&](double p){
            progress(fn,.774+.033*p,"Comparing shared keyboard sounds in the accompaniment");
        }))
        {
            keyboard=true;
            for(size_t i=0;i<members.size();++i)combined.lines[members[i]]=std::move(field.lines[i]);
        }
        accompaniment.reset();
        sceneImage={};
    }
    if(keyboard)
    {
        result.separationNote+=" Matched simultaneous attacks and releases to a common patch.";
        for(auto& info:result.stemInfo)
            for(const auto& line:combined.lines)
                if(info["stem"].toString()==String(line.stem))
                    info.getDynamicObject()->setProperty("notes",int(line.notes.size()));
    }
    if(selected.survey && combined.layered && !pair && !matchedEnsemble && !keyboard)
        performance::recheck(target,selection,combined,[&](double p){
            progress(fn,.807+.033*p,"Checking the instruments together in the original mix");
        },patterns.evidence>.58f && !patterns.keys.lines.empty()?&patterns.keys:nullptr);
    performance::describeArrangement(combined,result.bpm);
    if(!grooveStyle.empty())
    {
        combined.genre=grooveStyle;
        combined.genreSupport=grooveSupport;
    }
    const bool sustained=instrumental && !matchedEnsemble && performance::matchSustains(*instrumental,target,selection,combined,[&](double p){
        progress(fn,.84+.008*p,"Checking sustained layers against the original mix");
    });
    if(sustained)result.separationNote+=" Matched sustained harmonies across instrumental stems.";
    if(other && !sustained && !matchedEnsemble && !keyboard &&
       performance::matchTexture(*other,selection,combined,[&](double p){
           progress(fn,.848+.004*p,"Auditioning pitched and noise layers against the accompaniment");
       }))
    {
        const bool sweeps=std::any_of(combined.lines.begin(),combined.lines.end(),
            [](const auto& line){return line.resonantPhrase;});
        result.separationNote+=sweeps?" Matched resonant attacks with velocity-controlled synth envelopes.":
            " Matched moving tones and noise with editable synth layers.";
        for(auto& info:result.stemInfo)
        {
            const auto name=info["stem"].toString();
            if(!name.startsWith("other / ") && name!="other")continue;
            int count=0,notes=0;
            for(const auto& line:combined.lines)if(line.stem==name.toStdString())
            {
                ++count;
                notes+=int(line.notes.size());
                if(line.similarity>0)info.getDynamicObject()->setProperty("source_fit",line.similarity);
            }
            info.getDynamicObject()->setProperty("tracks",count);
            info.getDynamicObject()->setProperty("notes",notes);
            info.getDynamicObject()->setProperty("status",count?"analysed":"alternative");
            if(name!="other")continue;
            if(sweeps)info.getDynamicObject()->setProperty("resonant_phrases",true);
            info.getDynamicObject()->setProperty("texture_selected",true);
        }
    }
    other.reset();
    const bool choirLayer=automatic && skippedVocal && kept && !matchedEnsemble &&
        performance::matchChoir(*kept,mix,selected,combined,[&](double p){
            progress(fn,.852+.006*p,"Checking for sustained choir chords");
        });
    if(choirLayer)result.separationNote+=" Restored a pitched choir layer from sustained chords in the mix.";
    writeArrangement(result,combined,settings,requested,scene,levels,choirLayer?mix:target,
                     choirLayer?selected.original:selection.original,[&](double p){
        progress(fn,.858+.032*p,"Balancing the reconstructed instruments against the original mix");
    },effects);
    progress(fn,.90,"Building editable tracks");
    return true;
}
} // namespace aims::rebuild::stems
