#pragma once

// Included next to the source model so the two readers share the exact
// same input samples, phase convention, note bins and linear algebra.
using Request=Vec<4+maskGroups>;
using FocusField=std::array<Vec<64>,bins>;

// A complex ratio near the real axis is a coherent stereo image. Use
// unrelated peaks across time and pitch, since single partials often
// move through the stereo field as a result of chorus and reflections.
std::vector<Request> locateSources(const std::vector<PhaseImage>& image)
{
    struct Mark
    {
        float pan,spread,gain,power;
        int t;
    };
    std::vector<Mark> marks;
    constexpr int half=160,count=half*2+1;
    Vec<count> broad{},fine{},h{},narrow{};
    float total=0,power=0,peak=0;
    for(const auto& scene:image)
        for(size_t k=16;k<bins;++k)
            peak=std::max(peak,std::sqrt(std::norm(scene.mid[k])+.55f*std::norm(scene.side[k])));
    if(peak<.00001f)return {};
    for(int t=0;t<int(image.size());++t)
    {
        const auto& scene=image[size_t(t)];
        Vec<bins> level{};
        float top=0;
        for(size_t k=0;k<bins;++k)
        {
            level[k]=std::sqrt(std::norm(scene.mid[k])+.55f*std::norm(scene.side[k]));
            top=std::max(level[k],top);
        }
        for(int k=16;k<bins;++k)
        {
            const auto i=size_t(k);
            if(level[i]<std::max(.002f*peak,.018f*top) ||
               level[i]<*std::max_element(level.begin()+k-2,level.begin()+std::min(k+3,bins)))continue;
            const auto direction=-scene.side[i]/(scene.mid[i]+PhaseImage::Bin(1.e-9f,0));
            const float w=std::pow(level[i],.43f);
            total+=w;
            power+=level[i];
            if(!(std::abs(direction.real())<.8f))continue;
            const auto j=size_t(std::clamp(int(std::lround(direction.real()*200.f))+half,0,count-1));
            const float spread=direction.imag()*direction.imag();
            broad[j]+=w/(1.f+spread/(.076f*.076f));
            fine[j]+=w/(1.f+spread/(.021f*.021f));
            marks.push_back({direction.real(),spread,w,level[i],t});
        }
    }
    if(total<.0001f || marks.size()<24)return {};
    for(int k=0;k<count;++k)
        for(int j=std::max(0,k-6);j<=std::min(count-1,k+6);++j)
        {
            const auto scale=212.f*std::exp(float(-(k-j)*(k-j))/(2.f*1.88f*1.88f))/total;
            h[size_t(k)]+=scale*broad[size_t(j)];
            narrow[size_t(k)]+=scale*fine[size_t(j)];
        }
    std::vector<int> peaks;
    for(int k=0;k<count;++k)
        if(h[size_t(k)]>1.61f && narrow[size_t(k)]>.30f*h[size_t(k)] &&
           std::max_element(h.begin()+std::max(0,k-12),h.begin()+std::min(k+13,count))==h.begin()+k)
            peaks.push_back(k);
    std::stable_sort(peaks.begin(),peaks.end(),[&](int a,int b){return h[size_t(a)]>h[size_t(b)];});
    std::vector<Request> found;
    std::vector<float> presence(image.size());
    for(int k:peaks)
    {
        float bed=0;
        int qty=0;
        for(int j=10;j<18;++j)
            for(int index:{k-j,k+j})
                if(index>=0 && index<count){bed+=h[size_t(index)];++qty;}
        if(h[size_t(k)]<1.17f*(bed/std::max(1,qty)+.089f))continue;
        const float centre=(k-half)*.005f;
        std::fill(presence.begin(),presence.end(),0.f);
        float mass=0,weighted=0,sum=0;
        for(auto& m:marks)
        {
            const float d=(m.pan-centre)*(m.pan-centre)+m.spread;
            mass+=m.power/(1.f+d/(.052f*.052f));
            const float support=d/(.037f*.037f);
            presence[size_t(m.t)]+=1.f/(1.f+support*support);
            const float w=m.gain/(1.f+d/(.023f*.023f));
            weighted+=w*m.pan;
            sum+=w;
        }
        if(mass<.022f*power || sum<1.e-6f || std::count_if(presence.begin(),presence.end(),
                [](float v){return v>.36f;})<int(.17f*image.size()))continue;
        const float position=weighted/sum;
        if(std::any_of(found.begin(),found.end(),[&](auto& q){return std::abs(q[0]-position)<.061f;}))continue;
        found.push_back({position,1.f,1.f,1.f});
        if(found.size()>=5)break;
    }
    for(auto& p:found)
        for(auto& other:found)
        {
            const auto d=other[0]-p[0];
            if(d>.061f)p[3]=std::min(p[3],d);
            if(d<-.061f)p[2]=std::min(p[2],-d);
        }
    return found;
}

FocusField listenAt(const Projection& projection,const Frame& frame,const PhaseImage& scene,
                    const Request& request,const Vec<48>& instruction)
{
    namespace fw=focusWeights;
    static const Layer region(fw::region,fw::regionUnit);
    static const Layer lens(fw::lens,fw::lensUnit);
    static const Layer bloom(fw::bloom,fw::bloomUnit);
    std::array<Vec<16>,bins> cues{};
    for(size_t i=0;i<bins;++i)
    {
        auto& row=cues[i];
        auto detail=[&](int first,PhaseImage::Bin mid,PhaseImage::Bin side,float pan,float level)
        {
            row[size_t(first+5)]=level;
            if(request[1]==0)return;
            const auto distance=std::abs(side+mid*request[0])/(std::abs(mid)+1.e-8f);
            const float near=1.f/(1.f+distance*32.f);
            const float shift=pan-request[0];
            const auto other=std::abs(std::abs(shift)-(shift>0?request[3]:request[2]));
            row[size_t(first)]=near;
            row[size_t(first+1)]=1.f/(1.f+distance*6.f);
            row[size_t(first+2)]=near*level;
            row[size_t(first+3)]=std::clamp(shift*5.f,-1.f,1.f);
            row[size_t(first+4)]=1.f/(1.f+other*25.f);
        };
        detail(0,scene.mid[i],scene.side[i],frame.centrePan[i],scene.level[i]);
        detail(6,scene.shortMid[i],scene.shortSide[i],scene.shortPan[i],scene.shortLevel[i]);
        row[12]=scene.width[i];row[13]=scene.shortWidth[i];
        row[14]=scene.inPhase[i];row[15]=scene.quadrature[i];
    }
    Projection stage;
    std::array<Vec<8>,bins> lower;
    for(int k=0;k<bins;++k)
    {
        Vec<80> input{};
        for(int i=std::max(0,k-2);i<=std::min(bins-1,k+2);++i)
            std::copy_n(cues[size_t(i)].begin(),16,input.begin()+16*(2+i-k));
        auto& row=stage[size_t(k)];
        row=add(add(projection[size_t(k)],region(input,true)),instruction);
        for(auto& x:row)x=std::max(0.f,x);
        lower[size_t(k)]=lens(row);
    }
    FocusField out;
    for(int k=0;k<bins;++k)
    {
        Vec<208> x{};
        auto it=std::copy_n(stage[size_t(k)].begin(),48,x.begin());
        for(int shift:sourceHarmonics)
        {
            if(size_t(k+shift)<bins)std::copy_n(lower[size_t(k+shift)].begin(),8,it);
            it+=8;
        }
        out[size_t(k)]=bloom(x);
    }
    return out;
}

void focusRelations(FocusField& field)
{
    namespace fw=focusWeights;
    static const Layer compare(fw::compare,fw::compareUnit);
    static const Layer update(fw::update,fw::updateUnit);
    std::array<Vec<8>,bins> reduced;
    for(size_t k=0;k<bins;++k)reduced[k]=compare(field[k]);
    for(int k=0;k<bins;++k)
    {
        Vec<144> x{};
        auto it=std::copy_n(field[size_t(k)].begin(),64,x.begin());
        for(int shift:{-24,-19,-12,-7,-1,1,7,12,19,24})
        {
            if(size_t(k+shift)<bins)std::copy_n(reduced[size_t(k+shift)].begin(),8,it);
            it+=8;
        }
        field[size_t(k)]=add(field[size_t(k)],update(x));
    }
}

void focusSection(SourceMap& map,int start,int end,int begin,const std::vector<Projection>& projections,
                  const std::vector<Frame>& frames,const std::vector<PhaseImage>& image,
                  AnalysisWorkers& workers,const Report& report)
{
    namespace fw=focusWeights;
    static const Layer question(fw::question,fw::questionUnit);
    static const Layer quick(fw::quick,fw::quickUnit);
    static const Layer brief(fw::brief,fw::briefUnit);
    static const Layer wide(fw::wide,fw::wideUnit);
    static const Layer slow(fw::slow,fw::slowUnit);
    static const Layer phrase(fw::phrase,fw::phraseUnit);
    static const Layer collect(fw::collect,fw::collectUnit);
    static const Layer identity(fw::identity,fw::identityUnit);
    static const Layer bias(fw::bias,fw::biasUnit);
    static const Layer play(fw::play,fw::playUnit);
    static const Layer output(fw::output,fw::outputUnit);
    const auto n=frames.size();
    auto prompts=locateSources(image);
    SourceBalance activity{};
    for(int t=start;t<end;++t)
        for(auto& notes:map.frames[size_t(t)].notes)
            for(auto& note:notes)
            {
                const float v=note.activity/255.f;
                activity[note.group]+=v*v*v;
            }
    activity.back()=0;
    const auto strongest=*std::max_element(activity.begin(),activity.end());
    if(strongest<.14f)return;
    // A lone narrow direction may just be the centre. Also listen for
    // the strongest musical roles, including in a monophonic downmix.
    const auto limit=map.frames.size()>30000?4u:map.frames.size()>5000?5u:7u;
    if(prompts.size()>limit-1)prompts.resize(limit-1);
    while(prompts.size()<limit)
    {
        auto best=std::max_element(activity.begin(),activity.end());
        if(*best<std::max(.10f,strongest*.022f))break;
        Request q{};
        q[4+size_t(best-activity.begin())]=1;
        prompts.push_back(q);
        *best=0;
    }
    std::vector<FocusField> x(n),buffer(n);
    std::vector<Vec<64>> summary(n);
    for(size_t index=0;index<prompts.size();++index)
    {
        if(report)report((start+(end-start)*(.34+.64*index/prompts.size()))/map.frames.size());
        const auto& q=prompts[index];
        const auto instruction=question(q,true);
        workers.each(int(n),[&](size_t i){x[i]=listenAt(projections[i],frames[i],image[i],q,instruction);});
        auto time=[&](int stride,const auto& layer,bool compare=false)
        {
            workers.each(int(n),[&](size_t t)
            {
                for(int k=0;k<bins;++k)
                    buffer[t][size_t(k)]=add(x[t][size_t(k)],layer(context<64>(x,int(t),stride,k)));
                if(compare)focusRelations(buffer[t]);
            });
            x.swap(buffer);
        };
        time(1,quick);
        time(2,brief);
        time(5,wide,true);
        time(10,slow);
        time(19,phrase);
        workers.each(int(n),[&](size_t i){summary[i]=poolSources<32>(x[i],collect);});
        Reading reading;
        reading.first=start;
        reading.pan=q.front();
        if(!q[1])reading.role=int(std::max_element(q.begin()+4,q.end())-q.begin())-4;
        reading.frames.resize(size_t(end-start));
        const auto byte=[](float p){return std::uint8_t(255.f*std::clamp(p,0.f,1.f)+.5f);};
        double mass=0,total=1.e-10;
        for(int t=start;t<end;++t)
        {
            const size_t i=size_t(t-begin);
            const auto from=i>25?i-25:0,to=std::min(n,i+26);
            Vec<64> state{};
            for(auto j=from;j<to;++j)
                for(size_t k=0;k<state.size();++k)state[k]+=summary[j][k];
            for(auto& v:state)v/=float(to-from);
            const auto b=bias(state,true);
            auto id=identity(state,true);
            auto& frame=reading.frames[size_t(t-start)];
            for(size_t j=0;j<id.size();++j)frame.identity[j]=byte(sigmoid(id[j]));
            for(size_t j=0;j<keys;++j)
            {
                const auto k=j+firstKey-12;
                auto features=add(play(x[i][k],true),b);
                for(auto& v:features)v=std::max(0.f,v);
                const auto y=output(features,true);
                const auto relative=sigmoid(y[0]);
                frame.pitches[j]={byte(relative),byte(sigmoid(y[1])),byte(sigmoid(y[2])),
                                  byte(sigmoid(y[3])),byte(y[4])};
                const auto& level=frames[i].spectrum[k];
                const auto p=std::max({level[3],level[4],level[5]});
                mass+=p*p*relative;
                total+=p*p;
            }
        }
        reading.mass=float(mass/total);
        if(reading.mass>.004f)map.readings.push_back(std::move(reading));
    }
}
