#pragma once

// A damped acoustic kick can end before ten zero crossings. Measure the
// pitch change of its low band across several hits, then audition the
// resulting oscillator and decay against the full drum sound.
namespace shortKick
{
struct Strike
{
    static constexpr int slices=12;
    std::array<float,slices> rms{},hz{};
    float level=0;
};

inline std::vector<Parameters> candidates(const Signal& pcm,const Line& kit,const Parameters& dials)
{
    if(!kit.drums || kit.family!=pads || kit.waveformFit>0.f ||
       !dials.count("Bassdrum C Level") || !dials.count("Kick Synth Mix") || dials.at("Kick Synth Mix")>0.f ||
       !kit.voicing.empty() || kit.motion.count("Kick Synth Mix"))return {};
    std::vector<int> hits;
    for(auto& note:kit.notes)
        if(triggerKey(note,kit.program,true)==36 &&
           (hits.empty() || note.start>hits.back()+60))hits.push_back(note.start);
    if(hits.size()<5)return {};

    // Retain positive frequencies from 23 to 372 Hz. Complex phase
    // increments follow the fundamental while the beater is sounding.
    constexpr int order=11,n=1<<order,step=rate/125,margin=3*step,lag=4;
    static_assert(margin+step*Strike::slices<=n);
    using Complex=std::complex<float>;
    juce::dsp::FFT fft(order);
    std::vector<Complex> time(n),bands(n);
    std::vector<Strike> strikes;
    std::vector<float> levels;
    const int size=std::min(48,int(hits.size()));
    for(int i=0;i<size;++i)
    {
        const int start=hits[size_t(i)*hits.size()/size]*(rate/1000)-margin;
        for(int j=0;j<n;++j)
            time[j]=start+j>=0 && start+j<int(pcm.mid.size())?pcm.mid[size_t(start+j)]:0.f;
        fft.perform(time.data(),bands.data(),false);
        for(int j=0;j<n;++j)
        {
            const float hz=float(j)*rate/n;
            bands[j]*=cap(std::min((hz-23.f)/15.f,(372.f-hz)/78.f));
        }
        fft.perform(bands.data(),time.data(),true);
        Strike s;
        for(int t=0;t<Strike::slices;++t)
        {
            Complex phase{};
            float power=0;
            for(int j=margin+t*step;j<margin+(t+1)*step;++j)
            {
                phase+=time[j]*std::conj(time[j-lag]);
                power+=std::norm(time[j]);
            }
            s.hz[t]=std::arg(phase)*float(rate/(2.*std::numbers::pi*lag));
            s.rms[t]=std::sqrt(power/step);
            if(t<3)s.level=std::max(s.level,s.rms[t]);
        }
        strikes.push_back(s);
        levels.push_back(s.level);
    }
    const auto minimum=.67f*striking::quantile(levels,.80f);
    std::erase_if(strikes,[&](auto& s){return s.level<minimum || s.level<.0001f;});
    if(strikes.size()<4 || strikes.size()*2<size_t(size))return {};

    Strike body;
    for(int t=0;t<Strike::slices;++t)
    {
        std::vector<float> frequencies,amplitudes;
        for(auto& s:strikes)
        {
            frequencies.push_back(s.hz[t]);
            amplitudes.push_back(s.rms[t]);
        }
        body.hz[t]=striking::quantile(frequencies,.5f);
        body.rms[t]=striking::quantile(amplitudes,.5f);
    }
    // Exclude long electronic kicks and pitched material under the kit.
    const auto& f=body.hz;
    const auto& a=body.rms;
    const auto root=.5f*(f[2]+f[3]);
    if(root<32.f || root>128.f || f[0]<root+15.f || f[0]>300.f ||
       a[0]<.5f*a[1] || a[4]>.48f*a[0] || a[6]>.32f*a[0])return {};
    const auto agreeing=std::count_if(strikes.begin(),strikes.end(),[&](auto& s){
        return std::abs(s.hz[2]-f[2])<std::max(14.f,.21f*root);
    });
    if(agreeing<.60f*strikes.size())return {};
    const auto fall=cap(-8.f/std::log(cap((f[1]-root)/(f[0]-root),.08f,.68f)),3.5f,18.f);
    const auto excursion=cap((f[0]-root)*std::exp(4.f/fall),18.f,465.f);
    const auto decay=cap(decibels(a[1]/std::max(.000001f,a[3]))/.024f,90.f,250.f);
    int gate=3;
    while(gate<Strike::slices-1 && a[gate]>.23f*a[0])++gate;
    const auto hold=cap(8.f*(gate-1),16.f,60.f);

    std::vector<Parameters> result;
    for(auto [blend,fast]:{std::pair{.59f,false},std::pair{.94f,false},std::pair{.97f,true}})
    {
        sweep::Body oscillator;
        oscillator.root=root;
        oscillator.drop=excursion*(fast?1.24f:1.f);
        oscillator.fall=.001*fall*(fast?.86f:1.f);
        oscillator.decay=decay*(fast?.69f:1.f);
        oscillator.hold=hold*.001;
        oscillator.release=hold*.00125;
        oscillator.edge=3800.;
        auto values=oscillator.parameters();
        // Pad envelope law is shared by all pads. Keep the user's setting.
        values.erase("Log Envelope");
        values["Kick Synth Mix"]=100.f*blend;
        values["Bassdrum C Tune"]=50.f;
        values["Bassdrum C Level"]=cap(dials.at("Bassdrum C Level")*1.18f,45.f,100.f);
        result.push_back(std::move(values));
    }
    return result;
}
} // namespace shortKick
