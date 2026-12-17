#pragma once
// Optional, algorithmic interpretations of characteristic modulation and reverb
// topologies. This file is included inside StudioEffect.cpp after InsertPresets.
// Time constants, panel mappings and circuit numbers are shared with the plots.
struct RackCircuit
{
    static constexpr float tau = 6.28318530718f;
    static float triangle(float t)
    {
        t -= std::floor(t);
        return 1.f - 4.f*std::abs(t-.5f);
    }
    static float wave(int type,int mode,float t)
    {
        if ((type==chorus && mode==3) || (type==flanger && mode==2))
            return std::sin(tau*t);
        return triangle(t);
    }
    static float offset(int type,int mode,float width)
    {
        if (type==chorus) return .5f*width;
        if (type==flanger) return mode==2?.25f:.055f*width;
        return (mode==3?.24f:.065f)*width;
    }
    static float delayMs(int type,int mode,float tone,float d,float lfo)
    {
        if(type==flanger)
        {
            if (mode==1) return .5f+6.f*jlimit(0.f,1.f,tone+.5f*d*lfo);
            return jmax(.06f,.1f+2.5f*tone*(1.f+d*lfo));
        }
        if (mode==1) return 3.505f+(tone-.5f)*1.65f+2.25f*d*lfo;
        if (mode==2) return 5.7f+6.5f*tone+3.25f*d*lfo;
        return 9.f+tone*10.f+5.f*d*lfo;
    }
    static int stages(int mode) {return mode==1?2:mode==2?4:12;}
    static float centre(int mode,float tone,float d,float lfo)
    {
        return (mode==3?210.f:125.f)*std::exp2(4.1f*tone+1.62f*d*lfo);
    }
    struct Line
    {
        std::vector<float> data;
        int head=0, valid=0;
        void init(int n) {data.resize(size_t(n));clear();}
        void clear(){head=valid=0;}
        float at(int delay) const
        {
            if(delay>valid || delay<1)return 0.f;
            const int i=head-delay;
            return data[size_t(i<0?int(data.size())+i:i)];
        }
        float tap(float delay) const
        {
            const float z=jmax(1.f,delay);
            const int k=int(z);
            const float a=at(k);
            return a+(z-float(k))*(at(k+1)-a);
        }
        void push(float x)
        {
            data[size_t(head)]=x;
            head=(head+1==int(data.size()))?0:head+1;
            if(valid<int(data.size()))++valid;
        }
        float diffuse(float x,int lag,float g)
        {
            const float y=at(lag)-g*x;
            push(x+g*y);
            return y;
        }
    };
    struct Lane
    {
        Line delay;
        float high=0, low=0, filter=0, previous=0;
        std::array<float,12> state{};
        void clear(){delay.clear(); high=low=filter=previous=0;state.fill(0);}
    };
    struct Tank
    {
        std::array<Line,8> loop;
        std::array<Line,6> diffuser;
        std::array<float,8> lows{};
        void init(float hz)
        {
            for(auto& line:loop) line.init(int(hz*.105f)+4);
            for(auto& line:diffuser) line.init(int(hz*.015f)+4);
        }
        void clear()
        {
            for(auto& line:loop) line.clear();
            for(auto& line:diffuser) line.clear();
            lows.fill(0);
        }
    };
    Lane lane[2];
    std::unique_ptr<Tank> tank;
    float fs=44100;
    double cycle=0;
    int mode=0;
    SmoothedValue<float> speed, depth, colour, spread, crossfade;
    bool first=true;
    void prepare(int type,double rate)
    {
        fs=float(rate);
        for(auto& a:lane)if(type==chorus || type==flanger || type==room)a.delay.init(int(.075f*fs)+4);
        if(type==room){tank=std::make_unique<Tank>();tank->init(fs);}
        for(auto* p:{&speed,&depth,&colour,&spread})p->reset(rate,.025);
        crossfade.reset(rate,.008);
        reset();
    }
    void reset()
    {
        first=true;
        mode=0;
        cycle=0;
        for(auto& a:lane)a.clear();
        if(tank)tank->clear();
        crossfade.setCurrentAndTargetValue(1.f);
    }
    // Fade to dry on a switch. Old delay history becomes inaccessible in
    // constant time. No buffer resizing, clearing long rings or locks here.
    bool select(int requested,bool initial)
    {
        if(initial){mode=requested;return false;}
        if(requested==mode){crossfade.setTargetValue(1);return false;}
        if(crossfade.getCurrentValue()>0.f){crossfade.setTargetValue(0);return false;}
        reset();mode=requested;crossfade.setCurrentAndTargetValue(0);crossfade.setTargetValue(1);
        return true;
    }
    float lp(float hz) const {return 1.f-std::exp(-tau*jmin(hz,.45f*fs)/fs);}
    void processMotion(int type,float* l,float* r,int count,float hz,float tone,float d,float width,
                       const mutagen::grid::Clock* grid, double beatsPerCycle, int blockOffset)
    {
        auto set=[&](auto& p,float v){if(first)p.setCurrentAndTargetValue(v);else p.setTargetValue(v);};
        set(speed,hz);set(depth,d);set(colour,tone);set(spread,width);first=false;
        const float hp=lp(type==chorus && mode==2 ? 48.f : 24.f);
        const float limitHz=type==flanger?(mode==1?8100.f:12000.f):(mode==1?9800.f:mode==2?6600.f:12000.f);
        const float roll=lp(limitHz);
        for(int i=0;i<count;++i)
        {
            if (grid)
            {
                double position=grid->beatAt(blockOffset+i)/beatsPerCycle;
                cycle=position-std::floor(position);
            }
            const float w=spread.getNextValue(),amount=depth.getNextValue(),clr=colour.getNextValue();
            for(int c=0;c<2;++c)
            {
                Lane& a=lane[c];
                float& x=c?r[i]:l[i];
                const float t=float(cycle)+(c?offset(type,mode,w):0.f);
                const float mod=wave(type,mode,t);
                if(type==phaser)
                {
                    // One all-pass per stage. Each pair adds a cancellation
                    // notch at equal dry and wet levels.
                    const float f=jmin(.43f*fs,centre(mode,clr,amount,mod));
                    const float g=std::tan(.5f*tau*f/fs),k=(g-1.f)/(g+1.f);
                    float y=x+(.75f*w)*(a.previous/(1.f+.35f*std::abs(a.previous)));
                    for(int j=0;j<stages(mode);++j)
                    {
                        float u=k*y+a.state[size_t(j)];
                        a.state[size_t(j)]=y-k*u;
                        y=u;
                    }
                    a.previous=x=y;
                }
                else
                {
                    float y=a.delay.tap(.001f*fs*delayMs(type,mode,clr,amount,mod));
                    if(type==chorus && mode==3)
                    {
                        // Three independent, non-coincident pitch sweeps.
                        float b=a.delay.tap(.001f*fs*(11.f+amount*3.6f*std::sin(tau*(t+.33333f))));
                        float z=a.delay.tap(.001f*fs*(21.f+amount*4.9f*std::sin(tau*(t+.66667f))));
                        y=.52f*y+.36f*b+.34f*z;
                    }
                    a.high+=hp*(x-a.high);
                    a.low+=roll*(y-a.low);
                    a.filter+=roll*(a.low-a.filter);
                    float regen=type==flanger?(mode==1?.84f*w:jmin(w,.85f)):0.f;
                    float input=x-a.high+regen*a.filter;
                    if(mode==1 || (type==chorus && mode==2))
                        input=input/(1.f+.105f*std::abs(input));
                    a.delay.push(input);
                    x=a.filter;
                }
            }
            cycle+=double(speed.getNextValue())/fs;
            if(cycle>=1.)cycle-=1.;
        }
    }
    // Eight incommensurate delay lines with an orthogonal reflection.
    // Set band decay from the length of each line, independent of sample rate.
    void processRoom(float* l,float* r,int count,float seconds,float damp,float width)
    {
        auto& v=*tank;
        const int predelay=int(.001f*fs*mutagenFX::predelayMs[mode]+.5f);
        const bool plate=mode==1,hall=mode==2,small=mode==3;
        const float density=plate?.74f:hall?.55f:small?.61f:.67f;
        const float diffuseScale=plate?.68f:hall?1.27f:small?.52f:.94f;
        const float scale=plate?.70f:hall?1.38f:small?.49f:.86f;
        const float hpf=lp(plate?80.f:hall?39.f:small?26.f:80.f);
        const float lpf=lp(plate?14700.f:hall?10200.f:8000.f);
        const float band=lp(plate?4400.f:hall?3300.f:2150.f);
        const float lengths[]={29.7f,33.1f,37.9f,40.3f,43.7f,47.9f,53.1f,59.9f};
        constexpr float diffusionMs[]={2.31f,3.17f,4.67f,5.53f,7.39f,9.47f};
        int lag[8],ap[6];float gain[8],dark[8];
        for(int k=0;k<6;++k)ap[k]=jmax(1,int(.001f*fs*diffuseScale*diffusionMs[k])|1);
        for(int k=0;k<8;++k)
        {
            lag[k]=jmax(1,int(.001f*fs*scale*lengths[k])|1);
            const float exponent=-6.907755f*float(lag[k])/(fs*seconds);
            gain[k]=std::exp(exponent);
            dark[k]=std::exp(exponent/jmax(.095f,1.f-damp));
        }
        if(first)spread.setCurrentAndTargetValue(width);else spread.setTargetValue(width);
        first=false;
        for(int i=0;i<count;++i)
        {
            float excite[2];
            for(int c=0;c<2;++c)
            {
                auto& a=lane[c];
                const float x=c?r[i]:l[i];
                a.high+=hpf*(x-a.high);a.low+=lpf*((x-a.high)-a.low);
                float input=predelay>0?a.delay.at(predelay):a.low;
                a.delay.push(a.low);
                for(int j=c;j<6;j+=2)input=v.diffuser[size_t(j)].diffuse(input,ap[j],density);
                excite[c]=input;
            }
            float sum=0,tail[8];
            for(int k=0;k<8;++k)
            {
                const float y=v.loop[size_t(k)].at(lag[k]);
                float& z=v.lows[size_t(k)];
                z+=band*(y-z);
                tail[k]=z*gain[k]+(y-z)*dark[k];
                sum+=tail[k];
            }
            float a=0,b=0;
            for(int k=0;k<8;++k)
            {
                // Permute the reflected channels to disperse consecutive echoes.
                float feedback=tail[(k+3)&7]-.25f*sum;
                float inject=excite[k&1]*((k&2)?.38f:-.38f);
                v.loop[size_t(k)].push(inject+feedback);
                a+=((k&4)?1.f:-1.f)*tail[k];
                b+=((k&5)==1||(k&5)==4?1.f:-1.f)*tail[k];
            }
            const float early=plate?.7f:hall?.29f:small?.62f:.49f;
            float left=early*excite[0]+.39f*a,right=early*excite[1]+.39f*b;
            float m=(left+right)*.5f,s=(left-right)*.5f*spread.getNextValue();
            l[i]=m+s;r[i]=m-s;
        }
    }
};
