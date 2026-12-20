// Included inside RenderMatch.cpp. An instrument's amplitude envelope and
// the length of a key press are distinct. Compare both through the chosen
// patch, including any compressor, delay and room on its audition rack.
namespace envelope
{
struct Window
{
    size_t note,offset;
    int key,frames,gate;
    float weight;
};

inline float level(const Response& frame,int key)
{
    const auto& p=frame.pitches;
    return std::sqrt(square(p[key])+.32f*(square(p[key-1])+square(p[key+1]))+
                     .36f*square(p[key+12])+.19f*square(p[key+19]));
}

struct Trace
{
    // Measure the falling edge beyond note-off. Two consecutive low
    // frames are required so a trough in vibrato cannot close the gate.
    std::array<float,105> curve{};
    int top=0,fall=0;
    float peak=0,body=0,tail=0;
    Trace(const std::vector<Response>& sound,const Window& w)
    {
        const int head=std::clamp(w.gate+2,4,9);
        for(int t=0;t<w.frames;++t)
        {
            curve[t]=level(sound[w.offset+t],w.key);
            if(t<head && curve[t]>peak){top=t;peak=curve[t];}
        }
        for(int t=0;t<w.frames;++t)curve[t]=std::min(1.35f,curve[t]/(peak+1.e-9f));
        fall=w.frames;
        for(int t=top+1;t+1<w.frames;++t)
            if(curve[t]<.35f && curve[t+1]<.36f){fall=t;break;}
        const int bodyEnd=std::min({w.frames,w.gate,15});
        if(bodyEnd>4)body=std::accumulate(curve.begin()+4,curve.begin()+bodyEnd,0.f)/(bodyEnd-4);
        const int left=std::min(w.frames,w.gate+1),right=std::min(w.frames,w.gate+9);
        if(left<right)tail=std::accumulate(curve.begin()+left,curve.begin()+right,0.f)/(right-left);
    }
};

struct Listening
{
    std::vector<Window> regions;
    std::vector<Trace> original;
    Listening(const Line& line,const Objective& source,const std::vector<Segment>& segments)
    {
        size_t offset=0;
        for(const auto& section:segments)
        {
            for(size_t i=0;i<line.notes.size();++i)
            {
                const auto& note=line.notes[i];
                const int start=(note.start+10)/20-section.start;
                if(start>=section.frames)break;
                if(start<(section.start?9:0) || note.slide || note.key<25 || note.key>100)continue;
                const int gate=(note.end-note.start+10)/20;
                if(gate<2 || gate>86)continue;
                int n=std::min(section.frames-start,gate+19);
                for(size_t j=i+1;j<line.notes.size();++j)
                {
                    const auto& next=line.notes[j];
                    if(next.start>=note.start+n*20)break;
                    if(std::abs(next.key-note.key)<=1){n=(next.start-note.start)/20;break;}
                }
                if(n<7 || n<std::min(15,gate))continue;
                Window region{i,offset+size_t(start),note.key-24,n,gate,1.f};
                Trace trace(source.target,region);
                if(trace.peak<std::max(1.e-7f,.035f*source.peak))continue;
                const auto before=start>=2?level(source.target[region.offset-2],region.key):0.f;
                if(before>.86f*trace.peak)continue;
                region.weight=std::sqrt(trace.peak/(source.peak+1.e-9f))*
                              cap(1.f-before/trace.peak,.2f,1.f);
                regions.push_back(region);
                original.push_back(trace);
            }
            offset+=size_t(section.frames);
        }
    }

    double loss(const Trial& take)const
    {
        double score=0,mass=0;
        for(size_t i=0;i<regions.size();++i)
        {
            const auto& w=regions[i];
            const auto& src=original[i];
            const Trace heard(take.frames,w);
            double cost=0;
            for(int j=0;j<w.frames;++j)
            {
                const auto delta=heard.curve[j]-src.curve[j];
                // Penalise a wash over a genuine gap more heavily than
                // small beats in a tone sustained on both sides.
                cost+=square(delta)*(src.curve[j]<.23f && delta>0?1.8:1.);
            }
            score+=w.weight*(cost/w.frames+.32*square(src.tail-heard.tail));
            mass+=w.weight;
        }
        return score/(mass+1.e-9);
    }
};

inline void refine(const Analysis& a,const Selection& options,Arrangement& song,const Report& report)
{
    if(song.lines.size()!=1 || a.spectrum.size()<40 || !options.autoInserts ||
       options.requested.custom || options.requested.program>=0)return;
    auto& part=song.lines.front();
    if(part.drums || part.stem=="vocals" || part.notes.size()<4 ||
       part.fingerprint.custom || !part.bends.empty())return;
    const auto segments=selectSegments(a,song);
    const Objective target(a,segments);
    const Listening ears(part,target,segments);
    if(ears.regions.size()<4)return;
    if(report)report(.03);
    Comparisons batch;
    batch.add(part,part.program,part.parameters,&part.presetInserts);
    auto current=std::move(batch.listen(segments).front());
    ++part.previews;
    target.evaluate(current);
    if(current.power<1.e-11)return;
    const auto startLoss=ears.loss(current);
    const auto family=part.family;
    const bool choral=family==choir && current.controls.count("Choir Depth");
    if(startLoss<.006 && !choral)return;

    float body=0,tail=0,mass=0;
    int early=0,late=0;
    for(size_t i=0;i<ears.regions.size();++i)
    {
        const auto& w=ears.regions[i];
        const auto& source=ears.original[i];
        const Trace played(current.frames,w);
        if(played.peak<1.e-7f)continue;
        body+=w.weight*(source.body-played.body);
        tail+=w.weight*(source.tail-played.tail);
        if(source.fall+1<played.fall)++early;
        if(played.fall+1<source.fall)++late;
        mass+=w.weight;
    }
    if(mass<=0)return;
    body/=mass;
    tail/=mass;
    const bool shorter=early>=2 || tail<-.06f || body<-.08f;
    const bool longer=late>=2 || tail>.07f || body>.09f;
    if(!shorter && !longer && !choral)return;
    Line gated=part;
    int changed=0;
    const float release=current.controls.count("Amp Release")?current.controls.at("Amp Release"):1.f;
    if(part.voicing.empty() && !part.responseVotes && !part.steadyPulse)
    {
        for(size_t i=0;i<gated.notes.size();++i)
        {
            auto& e=gated.notes[i];
            if(e.key<25 || e.key>100 || e.slide || e.end-e.start<110)continue;
            const int first=(e.start+10)/20;
            const int gate=(e.end-e.start+10)/20;
            if(first<0 || first>=int(a.spectrum.size()) || gate>86)continue;
            int frames=std::min(gate+14,int(a.spectrum.size())-first);
            for(size_t j=i+1;j<gated.notes.size();++j)
            {
                const auto& next=gated.notes[j];
                if(next.start>=e.start+frames*20)break;
                if(std::abs(next.key-e.key)<=1){frames=(next.start-e.start)/20;break;}
            }
            if(frames<7)continue;
            const Trace src(a.spectrum,{i,size_t(first),e.key-24,frames,gate,1.f});
            if(src.peak<.035f*target.peak || src.fall>=frames || src.fall<4)continue;
            int next=e.end;
            if(shorter && src.fall+1<gate)
                next=e.start+std::max(57,src.fall*20-int(cap(release*39.f,12.f,92.f)));
            else if(longer && !isStruck(family) && src.fall>gate+4 && src.body>.63f && src.tail>.59f)
                next=e.start+std::min(gate*30,src.fall*20-52);
            if(std::abs(e.end-next)>34){e.end=next;++changed;}
        }
    }
    struct Option
    {
        bool gated;
        std::vector<Insert> rack;
    };
    // Keep the rack addresses stable until all worker renders finish.
    std::deque<Option> tests;
    Comparisons variants;
    auto propose=[&](const Parameters& settings,bool edit,bool dry)
    {
        auto& test=tests.emplace_back(Option{edit,part.presetInserts});
        if(dry)
            for(auto& fx:test.rack)
                if(fx.id=="AI Delay" || fx.id=="AI Reverb" || fx.id=="AI Gated Room")
                    if(auto it=fx.controls.find("FX Mix");it!=fx.controls.end())it->second*=.42f;
        variants.add(edit?gated:part,part.program,settings,&test.rack);
    };
    auto adjust=[&](Parameters& parameters,const char* key,float value)
    {
        if(current.controls.count(key))parameters[key]=cap(value,0.f,100.f);
    };
    const bool edits=changed>=2;
    if(edits)propose(part.parameters,true,false);
    if(shorter)
    {
        auto snap=part.parameters;
        adjust(snap,"Amp Release",std::min(release*.52f,.79f));
        adjust(snap,"Release",7.5f);
        if(body<-.045f)
        {
            const auto sustain=current.controls.count("Amp Sustain")?current.controls.at("Amp Sustain"):85.f;
            adjust(snap,"Amp Sustain",std::max(6.f,sustain+108.f*body));
            adjust(snap,"Amp Decay",cap(1.7f+3.f*body,.34f,1.55f));
        }
        propose(snap,false,false);
        if(edits)propose(snap,true,false);
        auto close=part.parameters;
        for(auto key:{"Reverb Mix","Delay Send"})
            if(auto v=current.controls.find(key);v!=current.controls.end())close[key]=.26f*v->second;
        propose(close,false,true);
        if(tail<-.04f || early>late)
        {
            adjust(close,"Amp Release",std::min(.55f,release*.4f));
            propose(close,edits,true);
        }
    }
    if(longer)
    {
        auto sustain=part.parameters;
        adjust(sustain,"Amp Release",std::min(5.6f,release*1.32f+.39f));
        if(body>.06f)adjust(sustain,"Amp Sustain",91.f);
        propose(sustain,false,false);
    }
    if(choral)
        for(const auto& f:references())if(f.choirDepth>0)
        {
            auto colour=part.parameters;
            for(const auto& [id,v]:voiceParameters(f,86.f))colour[id]=v;
            adjust(colour,"Amp Attack",f.attackMs*.01f);
            adjust(colour,"Amp Release",f.releaseMs*.01f);
            propose(colour,false,false);
        }
    auto heard=variants.listen(segments,[&](double p){if(report)report(.16+.84*p);});
    part.previews+=int(heard.size());
    auto distance=[&](const Trial& take){return 1.-dot(take.features,target.source)/std::sqrt(target.norm*take.power);};
    const auto prior=distance(current);
    const auto reference=ambience::Shape(target.target);
    auto cost=[&](const Trial& t,double loss){
        return distance(t)+.37*loss+.21*reference.difference(ambience::Shape(t.frames));
    };
    double best=cost(current,startLoss);
    size_t chosen=heard.size();
    for(size_t i=0;i<heard.size();++i)
    {
        auto& test=heard[i];
        target.evaluate(test);
        if(test.power<1.e-11 || distance(test)>prior+.007)continue;
        const auto loss=ears.loss(test);
        if(loss>startLoss+.003)continue;
        const double score=cost(test,loss);
        if(score+.0017<best){best=score;chosen=i;}
    }
    if(chosen>=heard.size())return;
    part.parameters=std::move(heard[chosen].adjustments);
    part.presetInserts=std::move(tests[chosen].rack);
    if(tests[chosen].gated)part.notes=std::move(gated.notes);
}
} // namespace envelope
