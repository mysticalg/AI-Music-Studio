// Included by InstrumentMatch.cpp. An independent pass trained on single
// players, including chords, overlapping releases and delayed room returns.
// A plausible label alone cannot collapse a multi-instrument arrangement.
namespace individual
{
inline float periodicity(const Signal& pcm,const Played& e)
{
    const float period=float(rate/440.)*std::exp2((69-e.key)/12.f);
    const auto first=std::max(0,e.start*16+128);
    const auto end=std::min({int(pcm.mid.size()),(e.end+8)*16,first+1856});
    if(end-first<period*1.65f)return 0;
    float best=0;
    for(int lag=int(period*.98f);lag<=int(period*1.02f+1);++lag)
    {
        double sum=1.e-10,cross=0;
        for(int i=first;i<end-lag;i+=2)
        {
            const auto x=pcm.mid[size_t(i)],y=pcm.mid[size_t(i+lag)];
            sum+=x*x+y*y;
            cross+=x*y;
            if(!pcm.side.empty())
            {
                const auto u=pcm.side[size_t(i)],v=pcm.side[size_t(i+lag)];
                sum+=u*u+v*v;
                cross+=u*v;
            }
        }
        best=std::max(best,float(2*cross/sum));
    }
    return best;
}

inline bool unifiedBass(const Signal& pcm,const Notes& notes)
{
    if(notes.size()<5)return false;
    int primary=0,same=0,upper=0;
    double agreement=0;
    const auto stride=std::max<size_t>(1,notes.size()/158);
    for(size_t i=0;i<notes.size();i+=stride)
    {
        const auto& e=notes[i];
        if(e.key>58){++upper;continue;}
        if(i && e.start-notes[i-1].start<51){++same;continue;}
        agreement+=periodicity(pcm,e);
        ++primary;
    }
    return primary>=5 && agreement>primary*.66 && upper<primary*.062 && same<primary*.18;
}

inline float flux(const Played& e,const Analysis& a)
{
    if(a.timbre.empty() || e.start<72)return 1;
    const auto frame=e.start/20;
    double before=0,after=0,rise=0;
    for(const auto partial:{0,12,19,24,28,31})
    {
        const auto k=e.key+partial-12;
        if(k<0 || k>=108)continue;
        float left=0,right=0;
        for(int t=std::max(0,frame-5);t<=frame-2;++t)
            left=std::max(left,a.timbre[size_t(t)][size_t(k)][1]);
        for(int t=frame;t<std::min(int(a.timbre.size()),frame+4);++t)
            right=std::max(right,a.timbre[size_t(t)][size_t(k)][1]);
        const auto weight=partial?1.f:.72f;
        before+=weight*left;
        after+=weight*right;
        rise+=weight*std::max(right-1.12f*left,0.f);
    }
    return float(rise/(.82*after+.18*before+1.e-10));
}

inline Notes attacks(Notes notes,const Analysis& reference,bool bass)
{
    Notes kept;
    std::array<int,128> previous;
    previous.fill(-1);
    for(auto& e:notes)
    {
        const auto key=size_t(e.key);
        auto& pos=previous[key];
        const int gap=pos<0?100000:e.start-kept[size_t(pos)].start;
        const float onset=flux(e,reference);
        if(e.start>39)
        {
            if(e.onset<.265f && (onset<.33f || e.confidence<.71f))continue;
            // A lingering pitch can reappear when the next note excites
            // a shared partial. Require a local attack on the original key.
            if(!bass && gap<2200 && onset<.19f && e.onset<.88f)continue;
            if(!bass && gap<920 && onset<.37f && e.onset<.66f)continue;
            if(!bass && gap<435 && onset<.49f && e.onset<.78f)continue;
        }
        if(bass && !kept.empty())
        {
            auto& prior=kept.back();
            const int d=e.start-prior.start;
            if(d<45)
            {
                if((e.key<prior.key && e.confidence>.54f) || e.confidence>prior.confidence+.22f)
                {
                    previous[size_t(prior.key)]=-1;
                    prior=std::move(e);
                    pos=int(kept.size())-1;
                }
                continue;
            }
            if(prior.end>=e.start)prior.end=e.start-1;
        }
        else if(pos>=0 && kept[size_t(pos)].end>=e.start)
            kept[size_t(pos)].end=e.start-1;
        pos=int(kept.size());
        kept.push_back(std::move(e));
    }
    return kept;
}
// Follow a repeated bass pulse through a moving low-pass filter. Accents
// can expose the octave, and low-velocity notes can disappear completely
// from the onset model. The pulse only proposes times for a new measurement.
inline bool stepBass(Notes& notes,const Attacks& signal,const Analysis& a,const Analysis& dry)
{
    if(notes.size()<16 || a.timbre.empty() || a.spectrum.size()<48)return false;
    std::vector<int> gaps;
    for(size_t i=1;i<notes.size();++i)
    {
        const int delta=notes[i].start-notes[i-1].start;
        if(delta>65 && delta<235)gaps.push_back(delta);
    }
    if(gaps.size()<notes.size()*.51)return false;
    std::sort(gaps.begin(),gaps.end());
    // Fit a pulse even when the onset model only hears the louder half
    // of a line. The penalty favours a single long interval over two short
    // steps unless there is also evidence for regularly divided beats.
    int median=gaps[gaps.size()/2];
    double best=-1;
    for(int pulse=std::max(65,gaps.front()-4);pulse<=gaps.back()+4;++pulse)
    {
        double score=0;
        for(auto gap:gaps)
        {
            const int multiple=int(std::round(double(gap)/pulse));
            if(multiple<1 || multiple>3)continue;
            const double error=std::abs(gap-pulse*multiple)/double(pulse);
            if(error<.136)score+=(1.-2*error)/(1.+.14*(multiple-1));
        }
        if(score>best){best=score;median=pulse;}
    }
    std::vector<float> steps;
    for(size_t i=1;i<notes.size();++i)
    {
        const int delta=notes[i].start-notes[i-1].start;
        const int count=int(std::round(double(delta)/median));
        if(count>0 && count<=5 && std::abs(delta-median*count)<median*.136f)
            steps.push_back(float(delta)/count);
    }
    if(steps.size()<notes.size()*.67)return false;
    const float beat=std::accumulate(steps.begin(),steps.end(),0.f)/steps.size();
    const int span=int(std::round(.84f*beat));
    const auto length=int(signal.signal.mid.size()/16);
    // A short Hann projection avoids measuring the preceding key on
    // sixteenths. Learn the balance of the sub oscillator from this player.
    auto fundamental=[&](int start,int key)
    {
        const auto& pcm=signal.signal.mid;
        const int first=std::max(0,start*16);
        const int length=std::min(std::min(1840,span*16),int(pcm.size())-first);
        if(length<300)return 0.f;
        const double tau=std::numbers::pi*2;
        const double r=tau*440./rate*std::exp2(double(key-69)/12.);
        const auto c=std::cos(r),s=std::sin(r),cw=std::cos(tau/length),sw=std::sin(tau/length);
        double x=1,y=0,u=1,v=0,re=0,im=0;
        for(int t=0;t<length;++t)
        {
            const auto a=pcm[size_t(first+t)]*(1-u);
            re+=a*x;im+=a*y;
            const auto xx=x*c-y*s; y=y*c+x*s;x=xx;
            const auto uu=u*cw-v*sw;v=v*cw+u*sw;u=uu;
        }
        return float(std::hypot(re,im));
    };
    auto strength=[&](int t,int key)
    {
        float sum=0;
        for(int partial:{0,12,19,24,28,31,34,36})
        {
            const int k=key+partial-12;
            if(k<0 || k>=108)continue;
            const auto& v=a.timbre[size_t(t)][size_t(k)];
            const float weight=partial==0?1.27f:partial==12?1.f:.84f;
            sum+=weight*(.71f*v[0]+.29f*v[1]);
        }
        return sum;
    };
    auto pitchOf=[&](int start,int expected)
    {
        const int at=std::clamp((start+span/2+10)/20,0,int(a.timbre.size())-1);
        const auto old=strength(at,expected);
        int chosen=expected;
        float high=old*1.07f+.000001f;
        for(int k=std::max(firstKey,expected-14);k<=std::min(61,expected+14);++k)
        {
            if(std::abs(k-expected)>2 && std::abs(std::abs(k-expected)-12)>1)continue;
            const auto current=strength(at,k);
            if(current<high)continue;
            if(std::abs(k-expected)>2 && current<old*1.24f)continue;
            if(k<expected-2 && a.timbre[size_t(at)][size_t(k-12)][0]<.061f*current)continue;
            if(k<expected-2 && fundamental(start,k)<.68f*fundamental(start,expected))continue;
            chosen=k;
            high=current;
        }
        return chosen;
    };
    int stable=0;
    for(auto& e:notes)
    {
        const auto key=pitchOf(e.start,e.key);
        auto tone=pitch::measure(signal.signal,(e.start+span/2)*16,key);
        if(tone.reliability>.14f && std::abs(tone.offset)<.325f)++stable;
    }
    if(stable<notes.size()*(beat<100?.45f:.60f))return false;
    float peak=0;
    for(const auto& e:notes)peak=std::max(peak,signal.amplitude(e.start,span,-1));
    Notes out;
    out.reserve(notes.size()+notes.size()/2);
    for(size_t j=0;j<notes.size();++j)
    {
        auto& e=notes[j];
        const bool last=j+1==notes.size();
        const int stop=last?length:notes[j+1].start;
        const auto gap=stop-e.start;
        const int count=last?int(gap/beat+.32f):int(std::round(gap/beat));
        const bool measured=count>=2 && count<=5 && (last || std::abs(gap-count*beat)<.20f*beat);
        e.key=pitchOf(e.start,e.key);
        out.push_back(std::move(e));
        if(!measured)continue;
        const int first=out.back().start;
        for(int i=1;i<count;++i)
        {
            const int t=first+int(std::round(i*(last?beat:float(gap)/count)));
            const int snap=signal.snap(t);
            const int on=std::abs(snap-t)<beat*.15f?snap:t;
            if(stop-on<span*.76f || on<out.back().start+span/2)continue;
            const float energy=signal.amplitude(on,span,-1);
            if(energy<peak*.093f)continue;
            const int key=pitchOf(on,out.back().key);
            if(key<firstKey || key>=firstKey+keys)continue;
            const auto& trace=dry.series[size_t(key-firstKey)];
            const auto pos=std::lower_bound(trace.begin(),trace.end(),on/20-1,
                [](auto& f,int time){return f.frame<time;});
            float attack=0;
            for(auto it=pos;it!=trace.end() && it->frame<on/20+3;++it)attack=std::max(attack,it->onset);
            auto ratio=[&](int group){
                return signal.amplitude(on,24,group)/(signal.amplitude(on-23,21,group)+.00003f);
            };
            const auto impulse=std::max(ratio(-1),ratio(4));
            const float gated=energy/(signal.amplitude(on+span, int(beat)-span,-1)+.00002f);
            if(attack<.083f && impulse<1.15f && gated<1.35f)continue;
            Played n=out.back();
            n.start=on;
            n.end=std::min(stop-2,on+span);
            n.key=key;
            if(periodicity(signal.signal,n)<(beat<100?.32f:.43f))continue;
            const auto amount=energy/(signal.amplitude(out.back().start,span,-1)+.00001f);
            n.strength=cap(n.strength*std::sqrt(amount),.18f,.99f);
            n.level*=cap(amount,.19f,3.f);
            n.confidence=cap(.48f+.38f*attack);
            n.onset=attack;
            n.tuning=0;
            n.slide=false;
            n.proposal=true;
            if(out.back().end>=on)out.back().end=on-1;
            out.push_back(std::move(n));
        }
    }
    // A quiet sub oscillator is common in a synthesiser. Compare the
    // balance with the player's own register before changing octaves.
    // Leave a real leap intact when its harmonic structure moves too.
    auto balance=[&](int t,int key)
    {
        const auto low=fundamental(t,key-12),centre=fundamental(t,key),high=fundamental(t,key+12);
        const auto sum=low+centre+high+1.e-6f;
        return std::array<float,2>{low/sum,high/sum};
    };
    std::vector<std::array<float,2>> colours;
    colours.reserve(out.size());
    for(const auto& e:out)colours.push_back(balance(e.start,e.key));
    for(size_t j=0;j<out.size();++j)
    {
        auto& n=out[j];
        int first=int(j),last=int(j);
        while(first>0 && first>int(j)-8 &&
              (out[size_t(first-1)].key-n.key)%12==0 &&
              out[size_t(first)].start-out[size_t(first-1)].start<2.6f*beat)--first;
        while(last+1<int(out.size()) && last<int(j)+8 &&
              (out[size_t(last+1)].key-n.key)%12==0 &&
              out[size_t(last+1)].start-out[size_t(last)].start<2.6f*beat)++last;
        if(last-first<5)continue;
        for(int revised:{n.key-12,n.key+12})
        {
            if(revised<firstKey || revised>61)continue;
            int support=0;
            float sub=0,octave=0;
            for(int i=first;i<=last;++i)
                if(out[size_t(i)].key==revised)
                {
                    ++support;
                    sub+=colours[size_t(i)][0];
                    octave+=colours[size_t(i)][1];
                }
            if(support<.68f*(last-first+1))continue;
            sub/=support;
            octave/=support;
            auto distance=[&](const auto& v){return std::abs(v[0]-sub)+std::abs(v[1]-octave);};
            const auto proposed=balance(n.start,revised);
            if(distance(proposed)+.075f<distance(colours[j]) && distance(proposed)<.41f)
            {
                colours[j]=proposed;
                n.key=revised;
                break;
            }
        }
    }
    notes=std::move(out);
    return true;
}

} // namespace individual

void checkIndividual(const Signal& pcm,const Analysis& a,const Selection& rules,
                     Arrangement& guide,const Report& report)
{
    if(!rules.audition || !rules.stem.empty() || guide.pureTone || guide.lines.empty() ||
       guide.lines.size()>3 || rules.drumsOnly || rules.requested.custom ||
       rules.requested.program>=0 || pcm.mid.size()<size_t(rate)*3/4)return;
    bool keys=false,bass=false;
    size_t pitches=0;
    for(const auto& part:guide.lines)
    {
        if(part.drums || !part.voicing.empty())return;
        pitches+=part.notes.size();
        keys|=part.family==piano || part.family==electricPiano;
        bass|=isBass(part.family);
    }
    if(pitches<4)return;
    const auto& lead=guide.lines.front();
    if(!keys && !bass && lead.family!=violin && lead.family!=organ &&
       lead.family!=guitar && lead.family!=strings)return;
    const bool multi=guide.lines.size()>1;
    if(!multi && lead.confidence>.76f && lead.fingerprint.width<.15f && !bass)return;
    auto trial=detectIndividual(pcm,report);
    const auto& hearing=trial.individual;
    const auto low=hearing[bassSynth]+hearing[acid]+hearing[bassGuitar]+hearing[uprightBass];
    const auto keyboard=hearing[piano]+.63f*hearing[electricPiano];
    const bool lowLine=bass && low>.51f;
    const bool keyboardLine=(keys && keyboard>.26f) ||
        (hearing[piano]>.34f && hearing[piano]>hearing[guitar]+.114f && hearing[piano]>hearing[violin]+.14f);
    if(!lowLine && !keyboardLine)return;
    if(!rules.solo && (a.positions.size()>1 ||
       (!lowLine && multi && (!keys || bass || keyboard<.45f))))return;
    if(!lowLine && !keys && lead.confidence>.6f)return;
    Attacks measured(pcm);
    auto notes=trackPitches(trial,measured,int((pcm.mid.size()+15)/16),&a);
    if(notes.size()<3)return;
    if(lowLine && (multi || low<.66f) && !individual::unifiedBass(pcm,notes))return;
    auto kept=individual::attacks(std::move(notes),a,lowLine);
    if(lowLine && !multi && lead.notes.size()>=kept.size() && lead.confidence>.43f)
    {
        Notes monophonic;
        for(auto& e:lead.notes)
        {
            if(e.key>65)continue;
            if(!monophonic.empty() && e.start-monophonic.back().start<45)
            {
                if(e.confidence>monophonic.back().confidence)monophonic.back()=e;
                continue;
            }
            monophonic.push_back(e);
        }
        if(monophonic.size()>=kept.size() && monophonic.size()>=lead.notes.size()*.90)
            kept=std::move(monophonic);
        else
        {
            // Confirm a quiet onset with the polyphonic model, leaving
            // its accidental partial and octave layers behind.
            Notes additional;
            for(const auto& e:monophonic)
            {
                auto it=std::lower_bound(kept.begin(),kept.end(),e.start-45,
                    [](auto& n,int t){return n.start<t;});
                if(it!=kept.end() && it->start<=e.start+45)continue;
                if(e.key>55 || e.confidence<.36f || individual::periodicity(pcm,e)<.52f)continue;
                additional.push_back(e);
            }
            const auto old=kept.size();
            kept.insert(kept.end(),additional.begin(),additional.end());
            std::inplace_merge(kept.begin(),kept.begin()+old,kept.end(),
                [](auto& x,auto& y){return x.start<y.start;});
        }
    }
    if(kept.size()<3 || (!lowLine && kept.size()<pitches*.46))return;
    const bool clocked=lowLine && individual::stepBass(kept,measured,a,trial);
    if(!multi && kept.size()>pitches*1.45+3)return;
    // Retain the generalist on confident dry voices. On less familiar
    // recordings compare the two sets of attacks before changing a part.
    size_t agree=0;
    for(auto& n:kept)
    {
        for(auto& line:guide.lines)
        {
            auto it=std::lower_bound(line.notes.begin(),line.notes.end(),n.start-54,
                [](auto& e,int ms){return e.start<ms;});
            bool matched=false;
            for(;it!=line.notes.end() && it->start<n.start+55;++it)
                if(it->key==n.key)
                {
                    n.votes=it->votes;
                    matched=true;
                    ++agree;
                    break;
                }
            if(matched)break;
        }
    }
    if(!lowLine && agree<.59*kept.size())return;
    if(!multi && !lowLine && keys && lead.confidence>.44f &&
       (lead.fingerprint.width<.14f || kept.size()>pitches+1) && agree>.91*pitches)return;
    Selection focus=rules;
    focus.solo=true;
    if(focus.instrument<0)
    {
        if(lowLine)
        {
            focus.instrument=lead.family;
            for(auto& part:guide.lines)
                if(isBass(part.family)){focus.instrument=part.family;break;}
        }
        else if(keys && lead.family==electricPiano)focus.instrument=electricPiano;
        else focus.instrument=piano;
    }
    const auto family=focus.instrument;
    if(lowLine?!isBass(family):(family!=piano && family!=electricPiano))return;
    if(!clocked && !multi && lead.family==family && agree==kept.size() && agree==pitches &&
       lead.fingerprint.width<.16f)return;
    if(!lowLine)rejectResonances(kept,&a);
    auto groups=allocate(kept,focus,nullptr,pcm,a);
    if(groups.size()!=1 || groups.front().notes.empty())return;
    guide.lines=std::move(groups);
    guide.lines.front().steadyPulse=clocked;
    guide.layered=false;
    guide.individual=true;
    followChanges(guide,rules);
    describeStyle(guide,guide.tempo);
}
