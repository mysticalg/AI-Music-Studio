#pragma once

inline void EffectVisualiser::paintEQ(Graphics& g,Rect r)
{
    const bool fixed=type==graphic;
    title=fixed?"Graphic EQ":"Parametric EQ";
    caption=fixed?"Drag bands   /   Input + output spectrum":"Drag frequency and gain   /   Wheel adjusts Q";
    r.reduce(17,0);
    for (int d=-18;d<=18;d+=9)
    {
        const auto y=r.getCentreY()-r.getHeight()*d/36.f;
        line(g,r.getX(),y,r.getRight(),y,quiet.withAlpha(d==0?.42f:.14f));
        text(g,{r.getX()-32,y-7,25,14},d>0?"+"+String(d):String(d),quiet,10.5f,Justification::centredRight);
    }
    for (int hz:{20,50,100,200,500,1000,2000,5000,10000,20000})
    {
        const float x=r.getX()+xHz((float)hz)*r.getWidth();
        line(g,x,r.getY(),x,r.getBottom(),quiet.withAlpha(.14f));
        text(g,{x-20,r.getBottom()+8,40,15},hz<1000?String(hz):String(hz/1000)+"k",quiet,11,Justification::centred);
    }
    trace(g,r,before,blue,.71f);
    trace(g,r,after,aqua,.88f);
    const auto count=fixed?3<<roundToInt(v("GRAPHICEQMODE")):3+2*roundToInt(v("PARAMETRICEQMODE"));
    const double spacing=std::pow(400.,1./(count-1));
    const double fixedQ=jlimit(.45,8.,std::sqrt(spacing)/(spacing-1));
    std::array<std::array<double,6>,48> coeff {};
    std::array<std::array<double,6>,7> attack {};
    int active=0, accents=0;
    for (int i=0;i<count;++i)
    {
        const String id(i+1);
        auto* width=fixed?nullptr:find("PARAMEQQ"+id);
        auto* freq=fixed?nullptr:find("PARAMEQFREQ"+id);
        auto* gain=find((fixed?"GRAPHICEQGAIN":"PARAMEQGAIN")+id);
        const auto hz=fixed?float(40.*std::pow(spacing,i)):value(freq);
        node(horizontal(freq,r,logHz),vertical(gain,r),{r.getX()+r.getWidth()*xHz(hz),0},
             id,gold,width,fixed && count>=24);
        if (!fixed)
        {
            const float amount=v("PARAMEQATTACK"+id);
            if (amount!=0.f)
                attack[(size_t)accents++]=dsp::IIR::ArrayCoefficients<double>::makePeakFilter(
                    rate,jmin(hz,.475f*rate),value(width),Decibels::decibelsToGain((double)amount));
        }
        if (value(gain)!=0.f)
            coeff[(size_t)active++]=dsp::IIR::ArrayCoefficients<double>::makePeakFilter(
                rate,jmin(hz,.475f*rate),fixed?fixedQ:value(width),Decibels::decibelsToGain((double)value(gain)));
    }
    const double lo=v("PARAMEQLOWCUT"), hi=v("PARAMEQHIGHCUT");
    if (!fixed)
    {
        node(horizontal(find("PARAMEQLOWCUT"),r,logHz),{},{0,r.getBottom()-7},"LC",blue);
        node(horizontal(find("PARAMEQHIGHCUT"),r,logHz),{},{0,r.getBottom()-7},"HC",violet);
    }
    const auto warped=[&](double f) {return std::tan(MathConstants<double>::pi*jmin(.475,f/rate));};
    const double low=warped(lo),high=warped(hi);
    Path curve, strike;
    const int points=roundToInt(r.getWidth()/2);
    for (int i=0;i<=points;++i)
    {
        const double x=(double)i/points, hz=20.*std::pow(1000.,x);
        const double w=MathConstants<double>::twoPi*jmin(.499,hz/rate);
        const double c=std::cos(w),s=std::sin(w),c2=2*c*c-1,s2=2*s*c;
        const auto power=[&](const double* a) {
            const double re=a[0]+c*a[1]+c2*a[2],im=s*a[1]+s2*a[2];
            return re*re+im*im;
        };
        double response=1.;
        for(int k=0;k<active;++k)
        {
            const auto* a=coeff[(size_t)k].data();
            response*=power(a)/jmax(1.e-28,power(a+3));
        }
        if (!fixed)
        {
            const auto f=warped(hz);
            if (lo>10.) response/=1.+std::pow(low/f,8.);
            if (hi<22000.) response/=1.+std::pow(f/high,16.);
        }
        const auto point=r.getRelativePoint((float)x,unit(.5f-float(10.*std::log10(jmax(1.e-30,response)))/36.f));
        if(i==0) curve.startNewSubPath(point);
        else curve.lineTo(point);
        if (accents)
        {
            for(int k=0;k<accents;++k)
            {
                const auto* a=attack[(size_t)k].data();
                response*=power(a)/jmax(1.e-28,power(a+3));
            }
            const auto hit=r.getRelativePoint((float)x,unit(.5f-float(10.*std::log10(jmax(1.e-30,response)))/36.f));
            if(i==0) strike.startNewSubPath(hit);
            else strike.lineTo(hit);
        }
    }
    if (accents)
    {
        caption="Gold   /   Sustain       Violet   /   Attack";
        stroke(g,strike,violet,1.6f);
    }
    stroke(g,curve,gold.withAlpha(.14f),5);
    stroke(g,curve,gold,1.8f);
}

inline void EffectVisualiser::paintDelay(Graphics& g,Rect r)
{
    title="Stereo delay";
    const bool astral=v("DELAYTAPS")>.5f;
    caption=astral?"Astral   /   Ghost taps + saturated feedback":"Drag time and feedback   /   Wheel adjusts filter";
    const float cross=v("DELAYCROSS");
    if(cross>0.f)caption="Crossfeed "+String(roundToInt(100.f*cross))+"%   /   Alternating stereo returns";
    const bool sync=synced(),staggered=v("DELAYPATTERN")>.5f;
    const auto duration=[&](bool right) {
        return (sync?beatSeconds(right?"DELAYDIVRIGHT":"TIMEDIV"):v(right?"DELAYTIMERIGHT":"DELAYTIME"))
                +(v(right?"DELAYFINERIGHT":"DELAYFINELEFT")+(sync?v("DELAYSYNCOFFSET"):0.f))*.001f;
    };
    const float periodR=duration(true);
    // Preserve the non-linear musical division grid in Sync. In Free mode
    // both lanes share a seconds axis, including the first staggered echo.
    auto mapTime=[&](float t)
    {
        if(!sync) return (t-.05f)/1.15f;
        const auto b=t*tempo()/60.f;
        if(b>8.f)return 1.1f;
        for (int i=1;i<19;++i) if(b>=beats[i])
            return 1.f-(i-1+float((beats[i-1]-b)/(beats[i-1]-beats[i])))/18.f;
        return 0.f;
    };
    r.removeFromLeft(80);
    for (int i=0;i<= (sync?6:5);++i)
    {
        const auto fraction=float(i)/(sync?6:5);
        const float x=r.getX()+fraction*r.getWidth();
        line(g,x,r.getY(),x,r.getBottom(),quiet.withAlpha(.18f));
        const auto label=sync?divisions()[18-i*3]:String(50+i*230)+" ms";
        text(g,{x-26,r.getBottom()+5,52,17},label,quiet,10.5f,Justification::centred);
    }
    for(int channel=0;channel<2;++channel)
    {
        auto lane=r.withHeight((r.getHeight()-12)*.5f);
        if(channel) lane.setY(r.getBottom()-lane.getHeight());
        const auto c=channel?aqua:blue;
        auto* time=clock(channel?"DELAYTIMERIGHT":"DELAYTIME",channel?"DELAYDIVRIGHT":"TIMEDIV");
        auto* feedback=find(channel?"DELAYFEEDBACKRIGHT":"DELAYFEEDBACK");
        const float first=duration(channel!=0), step=staggered?periodR:first;
        const auto bottom=lane.getBottom()+2;
        text(g,{r.getX()-78,lane.getCentreY()-18,68,16},channel?"RIGHT":"LEFT",c,11,Justification::centredLeft,true);
        text(g,{r.getX()-78,lane.getCentreY(),74,17},String(first*1000,1)+" ms",ink,11);
        line(g,lane.getX(),bottom,lane.getRight(),bottom,c.withAlpha(.34f));
        float height=1;
        for(int j=0;j<48;++j)
        {
            const float other=staggered?periodR:duration(channel==0);
            const float elapsed=step*j+cross*(other-step)*((j+1)/2);
            const auto t=first+elapsed, norm=mapTime(t);
            if(norm>1.005f || height<.01f) break;
            const float x=lane.getX()+norm*lane.getWidth();
        const float energy=previous(jmin(memory-1,roundToInt(t*60.f))).pre;
            const float h=(.15f+feedback->getValue()*.78f)*height;
            const float y=bottom-lane.getHeight()*h;
            const float alpha=unit(.27f+height*.45f+.35f*scaled(energy));
            const float width=j>0?3.f:5.f;
            g.setGradientFill(ColourGradient(c.withAlpha(alpha),x,y,c.withAlpha(.06f),x,bottom,false));
            g.fillRect(x-width,y,2*width,bottom-y);
            line(g,x,y,x,bottom,c.withAlpha(alpha),1.6f);
            dot(g,{x,y},c,2.3f);
            if (astral)
                for (float ratio : {1.f/3.f,channel?5.f/6.f:4.f/3.f})
                {
                    const auto ghost=mapTime(first*ratio+elapsed);
                    if (ghost<0 || ghost>1) continue;
                    const float gx=lane.getX()+ghost*lane.getWidth();
                    const float gy=bottom-lane.getHeight()*h*(ratio<.5f?.27f:.16f);
                    line(g,gx,gy,gx,bottom,c.withAlpha(.6f),1.2f);
                    dot(g,{gx,gy},c.withAlpha(.8f),1.6f);
                }
            const float opposite=value(find(channel?"DELAYFEEDBACK":"DELAYFEEDBACKRIGHT"));
            height*=j%2==0?jmap(cross,value(feedback),opposite):value(feedback);
        }
        xy(lane,time,feedback,channel?"R":"L",c,find(channel?"DELAYCUTOFFRIGHT":"DELAYCUTOFFLEFT"),sync?reverse:linear);
        // Moving dots represent recent dry transients travelling to each tap.
        for(int i=0;i<memory;++i)
        {
            const auto level=scaled(previous(i).pre);
            if(level<.075f)continue;
        const float pos=mapTime(i/60.f);
            if(pos<0 || pos>1)continue;
            dot(g,lane.getRelativePoint(pos,.94f-.23f*level),c.withAlpha(.7f*level),1.f+level*1.5f);
        }
    }
}

inline void EffectVisualiser::paintSpace(Graphics& g,Rect r)
{
    const bool gated=type==gatedRoom;
    title=gated?"Gated reflections":"Reverb space";
    if (!gated && v("FXCIRCUIT")>.5f)
    {
        const int mode=jlimit(1,4,int(v("FXCIRCUIT")));
        title=display(find("FXCIRCUIT"))+"   "+String(synced()?beatSeconds():mutagenFX::decaySeconds(v("REVERBTIME")),2)
              +" s   /   "+String(mutagenFX::predelayMs[mode])+" ms";
    }
    caption=gated?"Drag hold and threshold   /   Tail sets decay and bloom":"Drag time and damping   /   Wheel adjusts width";
    auto* length=gated?find("ROOMRT60"):clock("REVERBTIME");
    const float longTail=!gated&&synced()?1-length->getValue():length->getValue();
    const float damp=v("REVERBDAMP"),width=v("FXSPREAD");
    const float extent=.38f+.62f*longTail;
    const auto project=[&](float u,float z,float height) {
        const float scale=1.f-.38f*z;
        return r.getRelativePoint(.5f+(u-.5f)*scale*(.52f+.48f*width),
                                  .96f-z*.6f-height*scale*.44f);
    };
    for (int i=0;i<=12;++i)
    {
        g.setColour(quiet.withAlpha(.13f));
        g.drawLine(Line<float>(project(i/12.f,0,0),project(i/12.f,1,0)));
    }
    for (int row=25;row>=0;--row)
    {
        const float z=row/25.f;
        const float energy=scaled(previous(row*2).post);
        const auto paint=aqua.interpolatedWith(violet,z);
        const float decay=std::exp(-z*(1.2f+2.3f*damp)/extent);
        const float amp=decay*(.45f+.55f*energy);
        Path p;
        for(int i=0;i<=85;++i)
        {
            const float x=i/85.f;
            const auto sample=after.fromEnd((i*11+row*97)%Trace::samples);
            const float signal=jmin(1.f,(sample.peak()*3.3f));
            const float a=std::sin(MathConstants<float>::pi*x);
            const auto h=amp*a*(.26f+.32f*signal+.11f*std::sin((x*3+z*2+movement)*tau));
            const auto pos=project(x,z*extent,h);
            if(i==0)p.startNewSubPath(pos);else p.lineTo(pos);
        }
        stroke(g,p,paint.withAlpha(.31f+.53f*(1-z)),1.15f);
        p.lineTo(project(1,z*extent,0));p.lineTo(project(0,z*extent,0));p.closeSubPath();
        g.setColour(paint.withAlpha(.055f));g.fillPath(p);
    }
    if (gated)
    {
        const auto hold=r.withWidth(.48f*r.getWidth());
        auto* holdParam=clock("GATEHOLD");
        const auto t=hold.getRelativePoint(synced()?1-holdParam->getValue():holdParam->getValue(),1-find("GATETHRESHOLD")->getValue());
        const auto release=jmin(r.getRight(),t.x+20.f+find("GATERELEASE")->getValue()*r.getWidth()*.45f);
        line(g,r.getX(),t.y,t.x,t.y,gold,1.7f);line(g,t.x,t.y,release,r.getBottom(),gold,1.7f);
        xy(hold,holdParam,find("GATETHRESHOLD"),"Hold",gold,find("GATERELEASE"),synced()?reverse:linear);
        xy(r.withTrimmedLeft(.53f*r.getWidth()),length,find("ROOMBLOOM"),"Tail",aqua,find("DIFFUSION"));
        auto holdText = display(holdParam);
        if (synced()) holdText += " ("+String(roundToInt(beatSeconds()*1000))+" ms)";
        text(g,{r.getX(),r.getBottom()+4,r.getWidth(),16},display(find("GATEPRE"))+" pre-delay     "+holdText+
            " hold     "+display(find("GATERELEASE"))+" release",quiet,11);
    }
    else
    {
        xy(r.reduced(14,5),length,find("REVERBDAMP"),"Tail",aqua,find("FXSPREAD"),synced()?reverse:linear);
        text(g,{r.getX(),r.getBottom()+4,r.getWidth(),16},"Width "+display(find("FXSPREAD"))+"     Damping "+display(find("REVERBDAMP")),quiet,11);
    }
}

inline void EffectVisualiser::paintModulation(Graphics& g,Rect r)
{
    const bool voice=type==chorus;
    title=voice?"Chorus voices":type==flanger?"Flanger comb":"Phaser notches";
    const int mode=int(v("FXCIRCUIT"));
    if (mode>0) title=display(find("FXCIRCUIT"))+"   "+title;
    caption="Drag rate and depth   /   Wheel adjusts colour";
    auto* speed=clock("FXRATE");
    const float intensity=v("FXINTENSITY"),spread=v("FXSPREAD"),tone=v("FXCOLOUR");
    const float hz=synced()?1.f/beatSeconds():value(speed);
    grid(g,r);
    if (!voice)
    {
        trace(g,r,before,blue,.5f);trace(g,r,after,aqua,.6f);
    }
    for(int c=voice?2:1;c>=0;--c)
    {
        const auto tint=c==0?aqua:c==1?blue:violet;
        const float phaseLfo=movement+c*(mode?RackCircuit::offset(type,mode,spread):.21f*spread);
        const float mod=mode?RackCircuit::wave(type,mode,phaseLfo):std::sin(phaseLfo*tau);
        Path p;
        for(int i=0;i<=360;++i)
        {
            const float x=i/360.f;
            float y=0;
            if(voice)
            {
                const auto wave=std::sin(tau*(phaseLfo+x*(.57f+1.5f*tone)));
                const auto audio=after.fromEnd(i*5);
                const auto valueNow=c==1?audio.r:audio.l;
                y=.5f+.09f*(c-1)*spread+(.06f+.27f*intensity)*wave+.06f*std::tanh(valueNow*2.f);
            }
            else
            {
                const auto freq=20.f*std::pow(1000.f,x);
                if(type==flanger)
                {
                    const auto centre=c?.95f+4.4f*tone+spread:.7f+4.8f*tone;
                    const auto ms=mode?RackCircuit::delayMs(type,mode,tone,intensity,mod)
                                      :jmax(.15f,centre+(1.1f+3.8f*intensity)*mod);
                    const float comb=.5f+.5f*std::cos(tau*freq*ms*.001f);
                    const float fade=unit(14.f/(freq*ms*.001f));
                    y=.18f+.12f*c+(.35f+.23f*spread)*fade*(1.f-comb);
                }
                else
                {
                    const float centre=mode?RackCircuit::centre(mode,tone,intensity,mod)
                                           :(180+tone*2400)*(c?1.04f+spread*.08f:1.f)*std::pow(2.f,1.6f*mod*intensity);
                    const float phase=(mode?2.f*RackCircuit::stages(mode):12.f)*std::atan(freq/centre);
                    y=.12f+.105f*c+(.51f+.2f*spread)*std::pow(std::sin(phase*.5f),2.f);
                }
            }
            const auto pt=r.getRelativePoint(x,unit(y));
            if (!i)p.startNewSubPath(pt);else p.lineTo(pt);
        }
        stroke(g,p,tint.withAlpha(.12f),4.8f);stroke(g,p,tint.withAlpha(.87f),1.4f);
        const auto at=p.getPointAlongPath(p.getLength()*(.5f+.43f*std::sin(phaseLfo*tau)));
        dot(g,at,tint.withAlpha(.18f),6.f);dot(g,at,tint,2.8f);
    }
    xy(r,speed,find("FXINTENSITY"),"Rate",gold,find("FXCOLOUR"),synced()?reverse:linear);
    text(g,{r.getX(),r.getBottom()+5,r.getWidth(),15},String(hz,2)+" Hz     Depth "+display(find("FXINTENSITY"))+
        "     Spread "+display(find("FXSPREAD")),quiet,11);
    text(g,{r.getX(),r.getBottom()+5,r.getWidth(),15},voice?"Voice motion":"Sweep guide + live spectrum",quiet,11,Justification::centredRight);
}

inline void EffectVisualiser::paintDrive(Graphics& g,Rect r)
{
    const bool amp=type==amplifier;
    title=amp?"Amp response":type==overdrive?"Overdrive transfer":"Distortion transfer";
    caption=amp?"Drag drive and tone   /   Wheel adjusts presence":"Drag drive and tone   /   Wheel adjusts spread";
    const int style=roundToInt(v("SATURATIONTYPE")),model=roundToInt(v("AMPMODEL"));
    const float drive=v("DRIVE");
    const float gain=amp?(model==0?1.2f:model==1?3.f:model==2?8.f:2.f)*(1.f+4*drive):
                      type==distortion?4.f+28*drive:1.4f+14*drive;
    auto main=r.withWidth(r.getWidth()*.5f);
    auto live=r.withTrimmedLeft(main.getWidth()+18);
    grid(g,main,8);grid(g,live,6);
    line(g,main.getX(),main.getBottom(),main.getRight(),main.getY(),quiet.withAlpha(.31f));
    for (int c=1;c>=0;--c)
    {
        const auto bias=amp?0.f:(c?-1.f:1.f)*(.7f*v("FXSPREAD")-.35f);
        const auto sat=[&](float a){return style==0?std::tanh(a):style==1?a/(1+std::abs(a)):style==2?jlimit(-1.f,1.f,a):std::sin(a);};
        Path p;
        for(int i=0;i<=384;++i)
        {
            const float x=i/384.f;
            const float y=(sat((2*x-1)*gain+bias)-sat(bias))/std::sqrt(gain);
            auto pt=main.getRelativePoint(x,unit(.5f-.49f*y));
            if(!i)p.startNewSubPath(pt);else p.lineTo(pt);
        }
        stroke(g,p,c?blue:aqua,1.65f);
    }
    // The dots include tone filtering, the output trim and the actual wet/dry blend.
    for(int i=0;i<384;++i)
    {
        const auto a=before.fromEnd(3*i),b=after.fromEnd(3*i);
        dot(g,main.getRelativePoint(unit(.5f+.5f*a.l),unit(.5f-.5f*b.l)),gold.withAlpha(.36f),1.35f);
    }
    if(amp) {trace(g,live,before,blue);trace(g,live,after,aqua);}
    else
    {
        for(int j=0;j<2;++j)
        {
            Path p;
            for(int i=0;i<360;++i)
            {
                const auto f=(j?after:before).fromEnd((359-i)*2);
                const auto pt=live.getRelativePoint(i/359.f,unit(.5f-.45f*f.l));
                if(!i)p.startNewSubPath(pt);else p.lineTo(pt);
            }
            stroke(g,p,j?aqua:blue,j?1.5f:1.f);
        }
    }
    xy(main,find("DRIVE"),find("TONE"),"Drive",gold,find(amp?"PRESENCE":"FXSPREAD"));
    text(g,{main.getX(),main.getBottom()+4,main.getWidth(),16},display(find("SATURATIONTYPE"))+"   /   "+(amp?display(find("AMPMODEL")):"Stereo transfer"),quiet,11);
    text(g,{live.getX(),live.getBottom()+4,live.getWidth(),16},amp?"Input and output spectra":"Input and output waveforms",quiet,11);
}

inline void EffectVisualiser::paintCompressor(Graphics& g,Rect r)
{
    const int mode = roundToInt(v("DYNMODEL"));
    title=mode ? "Compression   /   " + display(find("DYNMODEL")) : String("Compression");
    caption="Drag threshold and ratio   /   Wheel adjusts makeup";
    const auto panel=r.withWidth(.49f*r.getWidth());
    const auto times=r.withTrimmedLeft(panel.getWidth()+23);
    grid(g,panel,6);grid(g,times,8);
    history(g,times,true);
    const float threshold=v("THRESHOLD"),ratio=v("RATIO"),makeup=v("MAKEUPGAIN");
    const auto map=[&](float d){return unit((d+48.f)/48.f);};
    const auto transfer=[&](float x){return x-DynamicsEngine::curve(mode,x-threshold,ratio)+makeup;};
    Path curve;
    for(int i=0;i<=150;++i)
    {
        const auto f=i/150.f;
        const auto pt=panel.getRelativePoint(f,1.f-map(transfer(48*f-48)));
        if (!i)curve.startNewSubPath(pt);else curve.lineTo(pt);
    }
    line(g,panel.getX(),panel.getBottom(),panel.getRight(),panel.getY(),quiet.withAlpha(.4f));
    stroke(g,curve,aqua,2);
    const auto level=map(db(inMeter));
    dot(g,panel.getRelativePoint(level,1.f-map(db(outMeter))),gold.withAlpha(.2f),9);
    dot(g,panel.getRelativePoint(level,1.f-map(db(outMeter))),gold,3);
    const auto x=panel.getX()+map(threshold)*panel.getWidth();
    line(g,x,panel.getY(),x,panel.getBottom(),gold.withAlpha(.6f));
    node(horizontal(find("THRESHOLD"),panel),{},{0,panel.getY()+panel.getHeight()*(1-map(threshold+makeup))},"T",gold,find("MAKEUPGAIN"));
    node({},vertical(find("RATIO"),panel.reduced(0,6)),{panel.getRight(),0},"R",violet,find("MAKEUPGAIN"));
    text(g,{panel.getX(),panel.getBottom()+4,panel.getWidth(),16},display(find("THRESHOLD"))+"     "+display(find("RATIO"))+
          "     Makeup "+display(find("MAKEUPGAIN")),quiet,11);
    text(g,{times.getX(),times.getBottom()+4,times.getWidth(),16},"Gain reduction   "+String(previous(0).gr,1)+" dB",gold,11);
}

inline void EffectVisualiser::paintCrusher(Graphics& g,Rect r)
{
    title="Bit depth and hold";
    caption="Drag horizontally for hold, vertically for bits";
    grid(g,r);
    const int bits=roundToInt(v("BITDEPTH")), hold=roundToInt(v("SAMPLEREDUCE"));
    const float n=float(1<<(bits-1));
    const bool signal=idle<=5 && inMeter>1.e-5f;
    const int size=192;
    for (int c=0;c<2;++c)
    {
        Path p;
        for(int i=0;i<size;++i)
        {
            const float f=i/float(size-1);
            float wave;
            if(signal) wave=(c?after:before).fromEnd(size-1-i).l;
            else
            {
                wave=.78f*std::sin(2.25f*tau*(c?float(i-i%hold)/size:f));
                if(c)wave=std::round(wave*n)/n;
            }
            const auto pt=r.getRelativePoint(f,unit(.5f-.49f*wave));
            if(!i)p.startNewSubPath(pt);
            else
            {
                if(c)p.lineTo(pt.x,p.getCurrentPosition().y);
                p.lineTo(pt);
            }
        }
        stroke(g,p,c?aqua:blue,c?1.8f:1.2f);
    }
    xy(r,find("SAMPLEREDUCE"),find("BITDEPTH"),"Bits",gold);
    text(g,{r.getX(),r.getBottom()+4,r.getWidth(),16},String(bits)+" bit     Hold "+String(hold)+
        " samples     "+String(rate/hold*.001f,2)+" kHz",quiet,11);
    text(g,{r.getX(),r.getBottom()+4,r.getWidth(),16},signal?"Input and output":"Sine preview",quiet,11,Justification::centredRight);
}

inline void EffectVisualiser::paintGate(Graphics& g,Rect r)
{
    title="Rhythm gate";
    caption="Drag rate and depth   /   Wheel adjusts floor";
    const int shape=roundToInt(v("LFO3SHAPE"));
    const auto param=clock("RHYTHMGATE_RATE");
    const float depth=v("RHYTHMGATE_DEPTH")*(1-v("GATEFLOOR")),spread=v("FXSPREAD")*.35f;
    const float phase=feed.phase.load(std::memory_order_relaxed);
    const auto hz=synced()?1.f/beatSeconds():value(param);
    const float cycles=jlimit(.5f,16.f,hz*.65f);
    grid(g,r,8,2);
    for(int c=0;c<2;++c)
    {
        const auto tint=c?aqua:blue;
        const auto lane=r.withHeight(r.getHeight()*.43f).translated(0,c*r.getHeight()*.55f);
        Path p;
        for(int i=0;i<=500;++i)
        {
            const float t=i/500.f;
            const float x=phase+c*spread+cycles*(t-.65f);
            const auto a=x-std::floor(x);
            const float wave=shape==0?.5f+.5f*std::sin(tau*a):shape==1?1-std::abs(2*a-1):
                             shape==2?a:shape==3?.5f+.44f*std::sin(7.f+19.f*std::floor(x)):float(a<.5f);
            const auto point=lane.getRelativePoint(t,.13f+.84f*depth*(1-wave));
            if(!i)p.startNewSubPath(point);else p.lineTo(point);
        }
        stroke(g,p,tint);
        p.lineTo(lane.getBottomRight());p.lineTo(lane.getBottomLeft());p.closeSubPath();
        g.setColour(tint.withAlpha(.105f));g.fillPath(p);
        for(int i=0;i<68;++i)
        {
            const auto& h=previous(67-i);
            const auto amount=unit(.6f*std::sqrt(h.post));
            const auto x=lane.getX()+lane.getWidth()*.65f*i/67.f;
            line(g,x,lane.getBottom(),x,lane.getBottom()-amount*lane.getHeight(),tint.withAlpha(.5f),2);
        }
    }
    const auto x=r.getX()+.65f*r.getWidth();
    line(g,x,r.getY(),x,r.getBottom(),ink.withAlpha(.7f));
    xy(r,param,find("RHYTHMGATE_DEPTH"),"Gate",gold,find("GATEFLOOR"),synced()?reverse:linear);
    text(g,{r.getX(),r.getBottom()+4,r.getWidth(),16},display(find("LFO3SHAPE"))+"     "+String(hz,2)+" Hz     Floor "+
        display(find("GATEFLOOR")),quiet,11);
}
