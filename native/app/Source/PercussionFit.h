#pragma once

// For each recurring pad, estimate the pitched body independently of
// the filtered noise. A kick underneath the backbeat is not a low snare.
// Audition the resulting mixture before enabling it in the project.
inline Parameters percussionPatch(const Analysis& a,const Line& line,const Parameters& controls,
                                   bool cymbals,float mix)
{
    namespace model=mutagen::percussion;
    Parameters edits;
    if(line.family!=pads || !line.drums)return edits;
    for(int pad=model::first;pad<=model::last;++pad)
    {
        const bool metal=pad>=6 && pad<=10;
        if(metal!=cymbals)continue;
        const std::string name=personal::controls[pad];
        if(!controls.count(name+" Synth Mix"))continue;
        std::vector<int> hits;
        for(auto& note:line.notes)
            if(triggerKey(note,line.program,true)==36+pad &&
               note.start/20+5<int(a.spectrum.size()))hits.push_back((note.start+10)/20);
        if(hits.size()<3)continue;
        auto percentile=[](std::vector<float>& values){
            const auto middle=values.begin()+values.size()*2/5;
            std::nth_element(values.begin(),middle,values.end());
            return *middle;
        };
        // Remove the floor immediately before the strike. Across repeated
        // hits use the lower middle of the distribution to resist fills.
        auto typical=[&](int t,int width,auto level)
        {
            std::vector<float> values;
            values.reserve(hits.size());
            for(int i:hits)
            {
                if(i+t+width>int(a.spectrum.size()))continue;
                float noise=0,peak=0;
                if(i>=4)noise=std::min(level(a.spectrum[i-4]),level(a.spectrum[i-3]));
                for(int j=0;j<width;++j)peak=std::max(peak,level(a.spectrum[i+t+j]));
                values.push_back(std::max(0.f,peak-.74f*noise));
            }
            return values.empty()?0.f:percentile(values);
        };
        const int lower=metal?42:pad==11?18:29;
        const int split=metal?75:pad==11?56:48;
        int root=lower;
        float maximum=0,low=0;
        for(int k=lower;k<split;++k)
        {
            const float value=typical(1,3,[&](const Response& f){return f.pitches[k];});
            low+=square(value);
            if(value>maximum){maximum=value;root=k;}
        }
        const int start=std::max(8,split/6);
        float high=0,mean=0,variance=0;
        for(int k=start;k<a.availableBands;++k)
        {
            const auto level=typical(0,3,[&](const Response& f){return f.energy[k];});
            const float hz=k<bands?31.25f*std::exp2(.5f*(k+.5f)):k==bands?9100.f:13700.f;
            const float octaves=std::log2(hz);
            const float energy=square(level);
            high+=energy;
            mean+=energy*octaves;
            variance+=energy*square(octaves);
        }
        if(high<1.e-11f)continue;
        mean/=high;
        const float width=std::sqrt(std::max(0.f,variance/high-square(mean)));
        auto decay=[&](auto level)
        {
            const float peak=typical(0,3,level);
            const float quiet=typical(4,2,level);
            if(peak<1.e-8f)return 60.f;
            const float loss=-decibels((quiet+.001f*peak)/peak);
            return cap(2800.f/std::max(loss,3.f),32.f,metal?880.f:490.f);
        };
        const float ring=decay([&](const Response& f){return f.pitches[root];});
        const float tail=decay([&](const Response& f){
            float sum=0;
            for(int k=start;k<a.availableBands;++k)sum+=square(f.energy[k]);
            return std::sqrt(sum);
        });
        const float tone=cap(square(maximum)/(high+.25f*low),0.f,metal?.075f:.75f);
        const auto tuning=controls.find(name+" Tune");
        const float correction=tuning==controls.end()?1.f:std::exp2((50.f-tuning->second)*.02f);
        const float hz=31.25f*std::exp2((root+.5f)/12.f)*correction;
        const float values[]{mix,hz,100.f*tone,ring,std::exp2(mean)*correction,
                             cap(84.f*width,7.f,98.f),tail};
        static_assert(std::size(values)==std::size(model::controls));
        for(size_t i=0;i<std::size(values);++i)
        {
            const auto& control=model::controls[i];
            edits[name+" "+control.suffix]=control.normalised(values[i]);
        }
    }
    return edits;
}
