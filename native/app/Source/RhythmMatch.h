#pragma once

// Merge the general pitch-and-hit detector with the faster percussion
// detector. Use hit probabilities and kit identity independently: hearing a
// snare does not imply a fixed drum machine, velocity or sequence of hits.
struct StrikeEvidence
{
    static constexpr int programs[]{171,172,173,174,175,176,178,179,181,182,183,184,185,186,203,202,275};
    static_assert(std::size(programs)==rhythmKits);
    static constexpr int regular[]{0,0,2,2,3,1,4,5,10,9,13,14,11,6,6,7,8,8,15,15,15,15,15};
    static constexpr int live[]{0,0,2,2,2,1,4,5,10,9,4,13,11,6,8,2,2,10,15,15,12,14,14};
    static constexpr int concert[]{0,0,2,2,16,1,4,5,10,9,4,13,11,6,7,8,7,8,15,15,12,14,3};
    std::array<float,rhythmKits> sound{};
    const std::vector<StrikeFrame>& frames;
    int candidate=0;
    int confident=0,main=0;
    float confidence=0;

    struct Peak
    {
        int frame=0,key=0,start=0;
        float score=0;
    };
    std::vector<Peak> peaks;

    StrikeEvidence(const Analysis& a,const Attacks& attacks)
        :frames(a.strikes)
    {
        float mass=0;
        for(int t=0;t<int(frames.size());++t)
        {
            auto& f=frames[size_t(t)];
            float weight=0;
            for(int key=0;key<kitPieces;++key)
            {
                const auto k=size_t(key);
                const auto& hit=f.hits[k];
                if(hit.likelihood<67)continue;
                bool peak=true;
                for(int j=std::max(0,t-2);j<=std::min(int(frames.size())-1,t+2);++j)
                {
                    const auto q=frames[size_t(j)].hits[k].likelihood;
                    if(q>hit.likelihood || (q==hit.likelihood && j<t)){peak=false;break;}
                }
                if(!peak)continue;
                const float p=hit.likelihood/255.f;
                const int offset=int(std::lround(hit.timing*10.f/127.f));
                auto start=attacks.snap(t*10+offset,key);
                peaks.push_back({t,key,start,p});
                if(p>.67f)
                {
                    ++confident;
                    if(key==0 || key==2 || key==4 || key==5)++main;
                }
                weight=std::max(weight,p*p);
            }
            if(weight==0)continue;
            for(size_t k=0;k<sound.size();++k)sound[k]+=weight*f.programs[k]/255.f;
            mass+=weight;
        }
        if(mass>0)
        {
            for(auto& value:sound)value/=mass;
            const auto best=size_t(bestIndex(sound));
            candidate=programs[best];
            confidence=sound[best];
        }
        std::stable_sort(peaks.begin(),peaks.end(),[](auto& x,auto& y){return x.start<y.start;});
    }

    float preference(int program) const
    {
        for(size_t j=0;j<sound.size();++j)
            if(programs[j]==program)return sound[j];
        return 0;
    }

    const Peak* nearest(int key,int ms,int range=41) const
    {
        const Peak* best=nullptr;
        auto from=std::lower_bound(peaks.begin(),peaks.end(),ms-range,[](auto& n,int pos){return n.start<pos;});
        for(;from!=peaks.end() && from->start<=ms+range;++from)
            if(from->key==key && (!best || best->score<from->score))best=&*from;
        return best;
    }

    void express(Played& e,const Peak& p) const
    {
        const auto& f=frames[size_t(p.frame)];
        const auto& hit=f.hits[size_t(p.key)];
        e.velocity=hit.velocity*.5f;
        e.pan=hit.pan/127.f;
        e.tuning=hit.pitch*4.f/127.f;
        e.onset=p.score;
        if(candidate<178 || confidence<.22f)return;
        const auto* keys=candidate==202?live:candidate==275?concert:regular;
        const auto k=size_t(std::max_element(f.pads.begin(),f.pads.end())-f.pads.begin());
        int pad=-1;
        for(int i=0;i<int(f.pads.size());++i)
            if(keys[i]==e.key && (pad<0 || f.pads[size_t(i)]>f.pads[size_t(pad)]))pad=i;
        if(pad<0 || f.pads[size_t(pad)]<85)return;
        if(pad!=int(k) && f.pads[size_t(pad)]<109)return;
        e.padKey=pad+36;
        e.padProgram=candidate;
    }

    static int rollLength(const Attacks& attacks,int start,int length)
    {
        const auto onset=attacks.amplitude(start,67,16);
        if(onset<1.e-6f || attacks.amplitude(start+123,82,16)<onset*.30f ||
           attacks.amplitude(start+210,76,16)<onset*.19f)return 0;
        int duration=285;
        while(duration<2220 && start+duration<length)
        {
            if(attacks.amplitude(start+duration,82,16)<onset*.13f)break;
            duration+=43;
        }
        return std::min(duration,length-start);
    }

    void merge(Notes& detected,const Attacks& attacks,int length,bool force) const
    {
        if(peaks.empty() || (detected.empty() && !force && (confident<4 || confidence<.54f)))return;
        const bool auxiliary=confident>=7 && main*3<confident;
        const bool hall=candidate==275 && confidence>.64f;
        const bool acoustic=(candidate==202 && confidence>.49f) || hall;
        const bool measured=candidate>=178 && confidence>.71f && confident>=7;
        const bool sparse=detected.size()*3<size_t(confident)*2;
        const bool kit=auxiliary || acoustic || sparse || measured;
        // A bright hat can also excite the ride, crash and shaker outputs.
        // Estimate whether the player actually uses that second piece on
        // its own. Keep independent directions and sparse accents.
        std::array<int,kitPieces> strokes{},together{};
        auto hatAt=[&](int ms)
        {
            const auto* closed=nearest(4,ms,31);
            const auto* open=nearest(5,ms,31);
            return (!closed || (open && open->score>closed->score))?open:closed;
        };
        for(const auto& p:peaks)
            if(p.score>.48f && (p.key==9 || p.key==10 || p.key==14))
            {
                ++strokes[size_t(p.key)];
                if(auto* hat=hatAt(p.start);hat && hat->score>.395f)++together[size_t(p.key)];
            }
        const bool ridePattern=strokes[10]>=6 && together[10]*2<strokes[10];
        auto sharedCymbal=[&](const Peak& p)
        {
            if(p.key!=9 && p.key!=10 && p.key!=14)return false;
            if(p.key==10 && ridePattern)return false;
            const auto* hat=hatAt(p.start);
            if(!hat)return false;
            const auto k=size_t(p.key);
            const int n=strokes[k];
            const auto delta=std::abs(frames[size_t(p.frame)].hits[k].pan-
                                      frames[size_t(hat->frame)].hits[size_t(hat->key)].pan);
            if(n>=5 && together[k]*4>=n*3 && delta<35 && hat->score>.385f)
                return p.score<.931f || p.score<hat->score+.092f;
            return hall && hat->score>.63f && delta<25 && p.score<hat->score-.07f;
        };
        Notes out;
        out.reserve(detected.size());
        for(auto& e:detected)
        {
            if(hall && e.key!=0)continue;
            if(auto* p=nearest(e.key,e.start))
            {
                if(e.confidence<.66f && sharedCymbal(*p))continue;
                if(acoustic && e.key!=0 && p->score<.46f && confident>=7)continue;
                if(p->score>.54f && std::abs(p->start-e.start)<25 && p->score>e.confidence)e.start=p->start;
                e.confidence=std::max(e.confidence,p->score);
                express(e,*p);
            }
            else if(hall && e.key==0 && e.confidence<.72f)continue;
            else if(kit && (auxiliary || e.confidence<(acoustic?.87f:measured?.76f:.62f)) && confident>=7)continue;
            out.push_back(e);
        }
        const auto count=out.size();
        std::stable_sort(out.begin(),out.end(),[](auto& a,auto& b){return a.start<b.start;});
        std::array<int,kitPieces> last{};
        last.fill(-1000);
        for(auto& p:peaks)
        {
            const auto key=p.key;
            const bool hat=key==4 || key==5;
            bool same=false,rival=false;
            const auto end=out.begin()+std::ptrdiff_t(count);
            auto it=std::lower_bound(out.begin(),end,p.start-49,[](auto& e,int pos){return e.start<pos;});
            for(;it!=end && it->start<=p.start+49;++it)
            {
                if(it->key==key || (hat && (it->key==4 || it->key==5)))same=true;
                if((it->key==3 && key==2) || (it->key==2 && key==3))rival=true;
            }
            if(same || last[size_t(key)]+(hat?44:57)>p.start)continue;
            const auto threshold=hall ? (key==0?.63f:key==10?(ridePattern?.35f:.47f):key==4?.47f:key==16?.49f:key==2?.65f:key==1?.59f:.56f) :
                acoustic ? .54f : kit ? (key==0?.61f:rival?.72f:key>=6?.55f:.66f) :
                key==0?.77f:rival?.81f:key==2?.82f:hat?.84f:.81f;
            if(p.score<threshold || sharedCymbal(p))continue;
            if(key==9 && strokes[9]>=6 && together[9]*2>=strokes[9] && !acoustic)
            {
                // Fast offbeat open hats can resemble repeated crashes.
                // Check the independent hit detector at this exact attack.
                auto hit=std::lower_bound(out.begin(),end,p.start-30,[](auto& e,int pos){return e.start<pos;});
                for(;hit!=end && hit->start<=p.start+30;++hit)
                    if(hit->key==5 && hit->confidence>.58f)break;
                if(hit!=end && hit->start<=p.start+30 && p.score<.96f)continue;
            }
            if(key==16 && (!hall || !rollLength(attacks,p.start,length)))continue;
            if(hall)
            {
                // Sustained snare articulations often contain several
                // high-confidence sub-attacks. Keep one playable roll.
                if(key==2 || key==1 || key==4 || key==5)
                    if(auto* roll=nearest(16,p.start,50);roll && roll->score>.49f &&
                       rollLength(attacks,roll->start,length))continue;
                if(key==2)
                {
                    if(auto* rim=nearest(1,p.start);rim && rim->score>.54f)continue;
                    if(auto* kick=nearest(0,p.start);kick && kick->score>.65f && p.score<.85f)continue;
                }
                if(key==11)
                    if(auto* sticks=nearest(12,p.start);sticks && sticks->score>.56f)continue;
                if(key==15)
                    if(auto* tom=nearest(7,p.start);tom && tom->score>.48f && p.score<.7f)continue;
            }
            if(hat && last[size_t(9-key)]+39>p.start)continue;
            if(hat)
            {
                const auto* other=nearest(9-key,p.start);
                if(other && other->score>p.score)continue;
            }
            if(key>=6 && key<=8)
            {
                bool strongest=true;
                for(int k=6;k<=8;++k)
                    if(k!=key)
                        if(const auto* other=nearest(k,p.start);other && other->score>p.score)strongest=false;
                if(!strongest)continue;
            }
            Played note;
            note.start=p.start;
            note.key=key;
            note.level=attacks.amplitude(note.start,key==0?70:33,key);
            if(note.level<1.e-6f)continue;
            note.end=std::min(length,note.start+100);
            note.confidence=note.strength=p.score;
            express(note,p);
            out.push_back(note);
            last[size_t(key)]=note.start;
        }
        for(auto& e:out)
        {
            int duration=100;
            if(e.key==16)duration=rollLength(attacks,e.start,length);
            else if(e.key==5)duration=184;
            else if(e.key==9 || e.key==10)duration=342;
            else if(e.key==0 || (e.key>=6 && e.key<=8))duration=154;
            e.end=std::min(length,e.start+duration);
        }
        if(hall)
        {
            std::stable_sort(out.begin(),out.end(),[](const auto& a,const auto& b){return a.start<b.start;});
            int until=-1;
            std::erase_if(out,[&](const auto& hit){
                if(hit.key==16 && hit.start>=until-100)
                {
                    until=hit.end;
                    return false;
                }
                if(hit.start>=until-80)return false;
                if(hit.key==16)return true;
                return (hit.key==2 || hit.key==4 || hit.key==5) && hit.confidence<.79f;
            });
        }
        detected=std::move(out);
    }
};

// A resonating kick or hand drum can produce a stable pitch, especially in
// a concert hall. Avoid generating instrumental tracks for these modes if
// strong, independently sustained pitches are absent.
inline bool ringingKit(const Line& drums,const Notes& notes,float seconds)
{
    if(drums.notes.size()<std::max(8,int(1.1f*seconds)) || notes.empty())return false;
    int both=0,clear=0,held=0;
    for(auto& e:drums.notes)both+=e.onset>.53f;
    if(both<int(.43f*drums.notes.size()))return false;
    for(auto& e:notes)
    {
        if(e.confidence>.88f && e.end>e.start+132)++clear;
        if(e.confidence>.74f && e.end>e.start+620)++held;
    }
    const auto certainty=quantile(notes,[](const auto& e){return e.confidence;});
    const auto upper=quantile(notes,[](const auto& e){return e.confidence;},.90f);
    return certainty<.73f && upper<.875f && clear<=std::max(2,int(.062f*notes.size())) &&
        held<=std::max(3,int(.08f*notes.size()));
}
