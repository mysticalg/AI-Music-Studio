// Implementation detail of PresetMatch.cpp. A factory probe has just
// one set of dynamics. When a part is repeatedly heard through a dense
// mix, audition the actual rack at several note lengths and velocities.
std::vector<Attack> probesFor(const Signal& pcm,const Patch& patch,
                              const std::vector<Played>& probes,const std::vector<float>& rendered,
                              const Report& report)
{
    std::vector<Attack> result;
    if(rendered.empty() || probes.empty())return result;
    const auto& book=catalog();
    if(patch.id<0 || patch.id>=book.count)return result;
    Signal note(.24,rate,false);
    Reader reader;
    Set extra;
    extra.reserve(probes.size());
    attacks::Index index;
    std::array<bool,128> known{};
    for(const auto& e:probes)
    {
        if(e.key<firstKey || e.key>=firstKey+keys || e.start<0)continue;
        if(!known[size_t(e.key)])
        {
            known[size_t(e.key)]=true;
            for(const auto& response:book.registers[size_t(e.key-firstKey)].read())
                if(response.id==patch.id)index.emplace_back(response,e.key);
        }
        const auto start=size_t(e.start)*16;
        if(start+note.mid.size()>rendered.size())continue;
        std::copy_n(rendered.begin()+start,note.mid.size(),note.mid.begin());
        if(!reader.analyse(note,0))continue;
        std::array<int,half> orderByLevel;
        std::iota(orderByLevel.begin(),orderByLevel.end(),0);
        std::nth_element(orderByLevel.begin(),orderByLevel.begin()+cells,orderByLevel.end(),[&](int i,int j){
            return reader.volume[size_t(i)]>reader.volume[size_t(j)];
        });
        std::sort(orderByLevel.begin(),orderByLevel.begin()+cells);
        float peak=0;
        for(size_t j=0;j<cells;++j)
        {
            auto v=reader.spectrum[size_t(orderByLevel[j])];
            peak=std::max(peak,std::max(std::abs(v.real()),std::abs(v.imag())));
        }
        if(peak<.0001f)continue;
        Template test;
        test.id=patch.id;
        test.velocity=int(e.velocity);
        test.gate=e.end-e.start;
        float power=0;
        for(size_t j=0;j<cells;++j)
        {
            auto& here=test.samples[j];
            here.bin=uint16_t(orderByLevel[j]);
            auto v=reader.spectrum[here.bin]*(125.f/peak);
            here.re=std::int8_t(std::round(v.real()));
            here.im=std::int8_t(std::round(v.imag()));
            power+=here.re*here.re+here.im*here.im;
        }
        test.norm=1.f/std::sqrt(power);
        extra.push_back(test);
        index.emplace_back(extra.back(),e.key);
    }
    if(index.empty())return result;
    // All shortlisted keys are tested through the whole performance,
    // including the gaps between the initial discovery passages.
    std::vector<int> positions;
    for(int j=0;j<int(pcm.mid.size());j+=928)positions.push_back(j);
    auto hits=searchFrames(pcm,index,positions,true,report);
    result.reserve(hits.size());
    for(auto& item:hits)result.push_back(item.attack);
    std::sort(result.begin(),result.end(),[](auto& a,auto& b){
        if(a.sample!=b.sample)return a.sample<b.sample;
        if(a.key!=b.key)return a.key<b.key;
        return a.velocity<b.velocity;
    });
    return result;
}
