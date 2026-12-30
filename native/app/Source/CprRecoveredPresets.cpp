#include "CprRecoveredPresets.h"
#include <juce_cryptography/juce_cryptography.h>
#include <algorithm>
#include <cstring>
#include <cmath>
#include <map>
#include <stdexcept>

namespace
{
struct Reader
{
    const unsigned char* b = nullptr;
    size_t n = 0, p = 0, nodes = 0;
    void require(size_t count) const
    { if (p > n || count > n - p) throw std::runtime_error("short CPR record"); }
    unsigned u16() { require(2); auto x = (unsigned(b[p]) << 8) | b[p + 1]; p += 2; return x; }
    uint32_t u32() { require(4); uint32_t x = 0; for (int i=0;i<4;++i) x=(x<<8)|b[p++]; return x; }
    uint64_t u64() { require(8); uint64_t x = 0; for (int i=0;i<8;++i) x=(x<<8)|b[p++]; return x; }
    juce::String string(size_t limit)
    {
        const auto count = size_t(u32());
        if (count > limit) throw std::runtime_error("long CPR string");
        require(count);
        size_t textCount = count;
        if (textCount >= 3 && b[p+textCount-3]==0xef && b[p+textCount-2]==0xbb && b[p+textCount-1]==0xbf) textCount-=3;
        if (textCount && b[p+textCount-1]==0) --textCount;
        auto text = juce::String::fromUTF8(reinterpret_cast<const char*>(b+p), int(textCount)); p += count; return text;
    }
    juce::var children(unsigned count, unsigned depth)
    {
        if (count > 250000) throw std::runtime_error("long CPR object");
        auto* obj = new juce::DynamicObject(); juce::var out(obj);
        for (unsigned i=0;i<count;++i) { juce::String key; auto value=record(key,depth+1); obj->setProperty(key,value); }
        return out;
    }
    juce::var instance(unsigned depth)
    { auto type=string(128); juce::ignoreUnused(type); u32();u32();return children(u32(),depth); }
    juce::var record(juce::String& name, unsigned depth=0)
    {
        if (++nodes > 250000 || depth > 40) throw std::runtime_error("complex CPR object");
        name=string(128); const auto type=u16();
        if (type==1) return juce::var(juce::int64(u64()));
        if (type==4) { const auto bits=u64(); double v; std::memcpy(&v,&bits,8); return v; }
        if (type==8) return string(64*1024*1024);
        if (type!=2) throw std::runtime_error("unsupported CPR record");
        const auto sub=u16();
        if (sub==6) return children(u32(),depth);
        if (sub==7)
        { auto count=size_t(u32()); require(count); juce::MemoryBlock block(b+p,count); p+=count; return juce::var(block); }
        if (sub==0x14) return instance(depth);
        juce::Array<juce::var> values;
        const auto count=u32(); if (count>250000) throw std::runtime_error("long CPR array");
        for (unsigned i=0;i<count;++i)
        {
            if (sub==5) values.add(children(u32(),depth));
            else if (sub==2) values.add(juce::var(juce::int64(u64())));
            else if (sub==4)
            {
                values.add(string(64*1024*1024));
                if (p+3<=n && b[p]==0xef && b[p+1]==0xbb && b[p+2]==0xbf) p+=3;
            }
            else if (sub==0xc9)
            { auto tag=u16(); if (tag==0x14) values.add(instance(depth)); else if(tag==0)values.add(juce::var()); else throw std::runtime_error("unsupported CPR instance"); }
            else throw std::runtime_error("unsupported CPR array");
        }
        return juce::var(values);
    }
};

uint32_t be32(const unsigned char* b) { return (uint32_t(b[0])<<24)|(uint32_t(b[1])<<16)|(uint32_t(b[2])<<8)|b[3]; }
juce::String stateHash(const juce::MemoryBlock& component)
{
    auto* b=static_cast<const unsigned char*>(component.getData()); const auto n=component.getSize();
    if (n<16+28 || std::memcmp(b,"VstW",4)!=0 || std::memcmp(b+16,"CcnK",4)!=0) return {};
    b+=16; const size_t bankLength=size_t(be32(b+4))+8;
    if (bankLength != n-16 || bankLength < 28) return {};
    size_t offset=0,length=bankLength;
    if (std::memcmp(b+8,"FBCh",4)==0)
    { if(bankLength<160)return {};offset=160;length=be32(b+156); }
    else if (std::memcmp(b+8,"FPCh",4)==0)
    { if(bankLength<60)return {};offset=60;length=be32(b+56); }
    else if(std::memcmp(b+8,"FxBk",4)!=0 && std::memcmp(b+8,"FxCk",4)!=0) return {};
    if (offset>bankLength || length!=bankLength-offset) return {};
    return juce::SHA256(b+offset,length).toHexString().toLowerCase();
}

struct Span { size_t header=0, body=0,length=0; };
std::vector<Span> classSpans(const unsigned char* b,size_t n,const char* className)
{
    std::vector<Span> out; const size_t nameLen=std::strlen(className)+1; size_t symbol=n;
    for(size_t p=8;p+nameLen+6<=n;++p)
        if(std::memcmp(b+p,className,nameLen)==0 && be32(b+p-8)==0xffffffff && be32(b+p-4)==nameLen) { symbol=p-8; break; }
    if(symbol==n)return out;
    const auto add=[&](size_t header,size_t sizeAt)
    { if(sizeAt+4>n)return;auto length=size_t(be32(b+sizeAt));if(length<=n-sizeAt-4)out.push_back({header,sizeAt+4,length}); };
    add(symbol,symbol+8+nameLen+2);
    const uint32_t ref=0x80000000u|uint32_t(symbol);
    for(size_t p=0;p+8<=n;++p) if(be32(b+p)==ref)add(p,p+4);
    std::sort(out.begin(),out.end(),[](auto& x,auto& y){return x.header<y.header;});return out;
}

juce::String routingUid(const unsigned char* b,size_t n)
{
    for(size_t p=0;p+34<=n;++p)
    {
        if(std::memcmp(b+p,"565354",6)!=0)continue;
        size_t end=p+6;while(end<n && ((b[end]>='0' && b[end]<='9') || (b[end]>='A' && b[end]<='F') || (b[end]>='a' && b[end]<='f')))++end;
        if(end-p!=32 || end>=n || b[end]!='-')continue;
        ++end;const auto digits=end;while(end<n && b[end]>='0' && b[end]<='9')++end;
        if(end==digits || end>=n || b[end]!=0)continue;
        return juce::String::fromUTF8(reinterpret_cast<const char*>(b+p),int(end-p)).toUpperCase();
    }
    return {};
}

double cubaseOutputDb(double raw)
{
    // Cubase stores its untouched unity fader as this historical sentinel.
    if(std::abs(raw-25856.0)<0.01)return 0.0;
    return raw>0.0?40.0*std::log10(raw/26432.0):-120.0;
}

juce::File deriveMultiOutputMap(const juce::File& original,const std::vector<double>& gains,
                               const juce::String& stateSha,juce::StringArray& warnings)
{
    const auto measurementsFile=original.getSiblingFile("samples.json");
    if(!measurementsFile.existsAsFile() || measurementsFile.getSize()>8*1024*1024 || original.getSize()>1024*1024)return {};
    const auto measurements=juce::JSON::parse(measurementsFile.loadFileAsString());
    const auto* rows=measurements["rows"].getArray();if(!rows)return {};
    std::map<int,int> routes;juce::Array<juce::var> routeAudit;
    for(const auto& row:*rows)
    {
        const auto key=int(row["key"]);const auto* peaks=row["output_pair_peaks"].getArray();
        if(key<0 || key>127 || !peaks || size_t(peaks->size())!=gains.size())return {};
        int route=-1;double largest=0.0,other=0.0;
        for(int i=0;i<peaks->size();++i)
        {
            const double peak=(*peaks)[i];if(!std::isfinite(peak) || peak<0.0)return {};
            if(peak>largest){other=largest;largest=peak;route=i;}else other=juce::jmax(other,peak);
        }
        // A sample already sums several outputs cannot be rebalanced from a stereo capture.
        if(route<0 || largest<=0.0 || other>largest*0.000001)return {};
        const auto prior=routes.find(key);if(prior!=routes.end() && prior->second!=route)return {};
        routes[key]=route;
    }
    juce::StringArray lines;lines.addLines(original.loadFileAsString());int matched=0;
    for(auto& line:lines)
    {
        if(!line.contains("<region>"))continue;
        juce::StringArray tokens;tokens.addTokens(line," \t", "\"");int key=-1;
        for(const auto& token:tokens)if(token.startsWith("key="))key=token.substring(4).getIntValue();
        const auto route=routes.find(key);if(route==routes.end())return {};
        line+=" volume="+juce::String(gains[size_t(route->second)],6);++matched;
        auto* record=new juce::DynamicObject();record->setProperty("key",key);record->setProperty("output_pair",route->second+1);
        record->setProperty("gain_db",gains[size_t(route->second)]);routeAudit.add(juce::var(record));
    }
    if(matched==0)return {};
    juce::Array<juce::var> gainsJson;for(const auto gain:gains)gainsJson.add(gain);
    const auto text="// Separate derived map: Cubase return faders, original recordings retained.\n"+lines.joinIntoString("\n")+"\n";
    const auto hashText=text+stateSha;const auto signature=juce::SHA256(hashText.toRawUTF8(),size_t(hashText.getNumBytesAsUTF8())).toHexString();
    const auto destination=original.getSiblingFile(original.getFileNameWithoutExtension()+"-CubaseMix-"+signature.substring(0,16)+".sfz");
    if(destination.existsAsFile() && destination.loadFileAsString()!=text)
    { warnings.add("A derived Cubase sample-map filename already has different contents; original map retained.");return {}; }
    if(!destination.existsAsFile() && !destination.replaceWithText(text))
    { warnings.add("Could not create a separate Cubase return-gain sample map; original map retained.");return {}; }
    auto* audit=new juce::DynamicObject();juce::var metadata(audit);
    audit->setProperty("schema",1);audit->setProperty("source_map",original.getFullPathName());audit->setProperty("chunk_sha256",stateSha);
    audit->setProperty("derived_sha256",signature);audit->setProperty("output_gain_db",juce::var(gainsJson));audit->setProperty("regions",juce::var(routeAudit));
    audit->setProperty("gain_basis","Saved Cubase return faders; db=40log10(raw/26432), untouched raw25856 treated as unity. Recorded output_pair_peaks establishes each key's return.");
    const auto provenance=destination.withFileExtension(".json");
    if(!provenance.existsAsFile())provenance.replaceWithText(juce::JSON::toString(metadata,true));
    return destination;
}
}

std::vector<CprRecoveredPreset> findRecoveredCprPresets(const juce::File& cpr,juce::StringArray& warnings)
{
    std::vector<CprRecoveredPreset> out;
    const auto localAppData=juce::SystemStats::getEnvironmentVariable("LOCALAPPDATA",{});
    const auto folder=(localAppData.isNotEmpty()?juce::File(localAppData):juce::File::getSpecialLocation(juce::File::userApplicationDataDirectory))
        .getChildFile("Mutagen Music Studio").getChildFile("Recovered Presets");
    const auto indexFile=folder.getChildFile("index.json");
    if(!indexFile.existsAsFile())return out;
    const auto index=juce::JSON::parse(indexFile.loadFileAsString());
    const auto* presets=index["presets"].getArray();
    if(!presets || int(index["schema"])!=1)return out;
    juce::MemoryBlock source;
    if(cpr.getSize()<=0 || cpr.getSize()>64*1024*1024 || !cpr.loadFileAsData(source))return out;
    const auto* b=static_cast<const unsigned char*>(source.getData());const size_t n=source.getSize();
    if(n<20 || std::memcmp(b,"RIFF",4)!=0 || std::memcmp(b+8,"NUND",4)!=0)return out;
    std::map<juce::String,std::pair<juce::String,juce::String>> slots;
    std::map<juce::String,double> singleOutputGains;
    std::map<juce::String,std::vector<double>> multiOutputGains;
    // The named Synth Rack record has a bounded object grammar. Each Plugin's IDString
    // is the same serialized UID stored by its MIDI track's output port.
    for(size_t p=12;p+22<n;++p)
    {
        if(be32(b+p)!=11 || std::memcmp(b+p+4,"Synth Rack\0",11)!=0)continue;
        try
        {
            Reader reader{b,n,p,0};juce::String key;const auto rack=reader.record(key);
            if(const auto* items=rack["Slot"].getArray()) for(const auto& item:*items)
            {
                const auto plugin=item["Plugin"];const auto uid=plugin["IDString"].toString().toUpperCase();
                const auto* state=plugin["audioComponent"].getBinaryData();
                if(uid.isEmpty() || !state)continue;
                const auto hash=stateHash(*state);
                if(hash.isNotEmpty())
                {
                    slots[uid]={hash,plugin["Plugin Name"].toString()};
                    // The saved Cubase control value is not a linear audio gain.
                    // This taper is calibrated against the project's displayed faders.
                    // Multi-output instruments need a separate gain for each return.
                    if(const auto* channels=item["Output Channels"].getArray(); channels && !channels->isEmpty())
                    {
                        std::vector<double> gains;
                        for(const auto& channel:*channels)
                        {
                            const auto volume=channel["Output Channel"]["Volume"]["Value"];
                            if(!volume.isDouble() && !volume.isInt() && !volume.isInt64()){gains.clear();break;}
                            const double raw=volume;if(!std::isfinite(raw) || raw<0.0 || raw>65535.0){gains.clear();break;}
                            gains.push_back(cubaseOutputDb(raw));
                        }
                        if(gains.size()==1)singleOutputGains[uid]=gains.front();
                        else if(gains.size()>1)multiOutputGains[uid]=std::move(gains);
                    }
                }
            }
        }
        catch(const std::exception&) { continue; }
    }
    if(slots.empty())return out;
    size_t arch=0,archLength=0;
    std::vector<Span> tracks;
    for(size_t p=12;p+8<=n;)
    {
        const auto length=size_t(be32(b+p+4));if(length>n-p-8)return out;
        if(std::memcmp(b+p,"ARCH",4)==0)
        {
            auto candidates=classSpans(b+p+8,length,"MMidiTrackEvent");
            const auto instrumentTracks=classSpans(b+p+8,length,"MInstrumentTrackEvent");
            candidates.insert(candidates.end(),instrumentTracks.begin(),instrumentTracks.end());
            if(!candidates.empty()){arch=p+8;archLength=length;tracks=std::move(candidates);break;}
        }
        p+=8+length;
    }
    if(!arch)return out;
    juce::ignoreUnused(archLength);
    std::sort(tracks.begin(),tracks.end(),[](auto& x,auto& y){return x.header<y.header;});
    for(size_t t=0;t<tracks.size();++t)
    {
        const auto& track=tracks[t];const auto uid=routingUid(b+arch+track.body,track.length);const auto slot=slots.find(uid);
        if(slot==slots.end())continue;
        for(const auto& preset:*presets)
        {
            if(preset["chunk_sha256"].toString().trim().toLowerCase()!=slot->second.first)continue;
            const auto indexedPlugin=preset["source_plugin"].toString();
            if(indexedPlugin.isNotEmpty() && !indexedPlugin.equalsIgnoreCase(slot->second.second))continue;
            const auto path=preset["sfz"].toString();auto sfz=juce::File::isAbsolutePath(path)?juce::File(path):folder.getChildFile(path);
            const auto legacyPath=preset["legacy_state_path"].toString();
            auto legacy=legacyPath.isEmpty()?juce::File():juce::File::isAbsolutePath(legacyPath)?juce::File(legacyPath):folder.getChildFile(legacyPath);
            if(!legacy.existsAsFile())legacy=juce::File();
            if(!sfz.existsAsFile() && !legacy.existsAsFile())
            { warnings.add("Recovered preset sample map and original-plugin snapshot are unavailable: "+slot->second.second);continue; }
            auto label=preset["label"].toString();if(label.isEmpty())label=slot->second.second+" recovered patch";
            const auto gain=singleOutputGains.find(uid);
            bool derived=false;
            std::vector<double> outputGains;
            if(const auto multi=multiOutputGains.find(uid);multi!=multiOutputGains.end())
            {
                outputGains=multi->second;
                if(sfz.existsAsFile())
                {
                    const auto map=deriveMultiOutputMap(sfz,multi->second,slot->second.first,warnings);
                    if(map.existsAsFile()){sfz=map;derived=true;}
                }
            }
            else if(gain!=singleOutputGains.end())outputGains.push_back(gain->second);
            out.push_back({int(t),sfz,label,slot->second.second,slot->second.first,
                           gain!=singleOutputGains.end()?gain->second:0.0,derived || gain!=singleOutputGains.end(),
                           uid,legacy,std::move(outputGains)});break;
        }
    }
    return out;
}

std::vector<CprRecoveredMasterEffect> findRecoveredCprMasterEffects(const juce::File& cpr,
                                                                  juce::StringArray& warnings)
{
    std::vector<CprRecoveredMasterEffect> out;
    const auto localAppData=juce::SystemStats::getEnvironmentVariable("LOCALAPPDATA",{});
    const auto folder=(localAppData.isNotEmpty()?juce::File(localAppData):juce::File::getSpecialLocation(juce::File::userApplicationDataDirectory))
        .getChildFile("Mutagen Music Studio").getChildFile("Recovered Effects");
    const auto indexFile=folder.getChildFile("index.json");
    if(!indexFile.existsAsFile() || indexFile.getSize()>8*1024*1024)return out;
    const auto index=juce::JSON::parse(indexFile.loadFileAsString());
    const auto* effects=index["effects"].getArray();
    if(!effects || int(index["schema"])!=1)return out;
    juce::MemoryBlock source;
    if(cpr.getSize()<=0 || cpr.getSize()>64*1024*1024 || !cpr.loadFileAsData(source))return out;
    const auto* b=static_cast<const unsigned char*>(source.getData());const auto n=source.getSize();
    if(n<20 || std::memcmp(b,"RIFF",4)!=0 || std::memcmp(b+8,"NUND",4)!=0)return out;
    for(size_t p=12;p+20<n;++p)
    {
        if(be32(b+p)!=10 || std::memcmp(b+p+4,"VST Mixer\0",10)!=0)continue;
        juce::var mixer;
        try
        {
            Reader reader{b,n,p,0};juce::String key;mixer=reader.record(key);
        }
        catch(const std::exception&) { continue; }
        const auto* outputs=mixer["Output Channels"].getArray();
        if(!outputs || outputs->isEmpty())continue;
        const auto defaultOutput=mixer["Default Output"];
        int selected=0;
        if(defaultOutput.isInt() || defaultOutput.isInt64())selected=int(defaultOutput);
        if(selected<0 || selected>=outputs->size())
        { warnings.add("Cubase default output bus is outside its saved output-channel list; master-effect recovery was skipped.");return out; }
        const auto inserts=(*outputs)[selected]["InsertFolder"];
        if(int(inserts["Bypass"])!=0)return out;
        const auto* slots=inserts["Slot"].getArray();if(!slots)return out;
        for(const auto& slot:*slots)
        {
            const auto plugin=slot["Plugin"];
            if(int(slot["State"])!=1 || int(plugin["Active"])!=1)continue;
            const auto sourcePlugin=plugin["Plugin Name"].toString();
            const auto* component=plugin["audioComponent"].getBinaryData();
            if(sourcePlugin.isEmpty() || !component)continue;
            const auto hash=stateHash(*component);if(hash.isEmpty())continue;
            for(const auto& effect:*effects)
            {
                auto expected=effect["state_sha256"].toString();
                if(expected.isEmpty())expected=effect["fxb_sha256"].toString();
                if(expected.trim().toLowerCase()!=hash)continue;
                const auto indexedPlugin=effect["source_plugin"].toString();
                if(indexedPlugin.isNotEmpty() && !indexedPlugin.equalsIgnoreCase(sourcePlugin))continue;
                const auto path=effect["state_path"].toString();
                if(path.isEmpty())continue;
                const auto state=juce::File::isAbsolutePath(path)?juce::File(path):folder.getChildFile(path);
                if(!state.existsAsFile())
                { warnings.add(sourcePlugin+": recovered master-effect state file is missing: "+state.getFullPathName());continue; }
                auto label=effect["label"].toString();if(label.isEmpty())label=sourcePlugin+" recovered master setting";
                out.push_back({label,sourcePlugin,state});break;
            }
        }
        return out;
    }
    return out;
}

std::vector<CprPluginAutomation> findCprPluginAutomation(const juce::File& cpr,
                                                       juce::StringArray& warnings)
{
    std::vector<CprPluginAutomation> out;
    juce::MemoryBlock source;
    if(cpr.getSize()<=0 || cpr.getSize()>64*1024*1024 || !cpr.loadFileAsData(source))return out;
    const auto* b=static_cast<const unsigned char*>(source.getData());const auto n=source.getSize();
    if(n<20 || std::memcmp(b,"RIFF",4)!=0 || std::memcmp(b+8,"NUND",4)!=0)return out;
    const auto readDouble=[](const unsigned char* p)
    {uint64_t bits=0;for(int i=0;i<8;++i)bits=(bits<<8)|p[i];double value;std::memcpy(&value,&bits,8);return value;};
    for(size_t archive=12;archive+8<=n;)
    {
        const auto length=size_t(be32(b+archive+4));if(length>n-archive-8)return out;
        const auto* bytes=b+archive+8;
        if(std::memcmp(b+archive,"ARCH",4)==0)
        {
            const auto devices=classSpans(bytes,length,"MDeviceTrackEvent");
            const auto curves=classSpans(bytes,length,"MAutomationTrackEvent");
            const auto points=classSpans(bytes,length,"MParamEvent");
            for(const auto& curve:curves)
            {
                std::vector<Span> members;
                for(const auto& point:points)
                    if(point.header>=curve.body && point.header<curve.body+curve.length)members.push_back(point);
                if(members.empty())continue;
                const Span* owner=nullptr;
                for(const auto& device:devices)
                    if(curve.header>=device.body && curve.header<device.body+device.length
                       && (!owner || device.length<owner->length))owner=&device;
                if(!owner)
                { warnings.add("A Cubase automation curve has no supported plug-in owner; it was not imported.");continue; }
                const auto uid=routingUid(bytes+owner->body,curve.header-owner->body);
                if(uid.isEmpty())
                { warnings.add("A Cubase automation curve has no supported serialized plug-in route; it was not imported.");continue; }
                if(curve.length<34)
                { warnings.add("A Cubase plug-in automation curve is shorter than its supported header.");continue; }
                const auto* tail=bytes+curve.body+curve.length-8;
                const auto tag=(unsigned(tail[0])<<8)|tail[1];
                const auto flags=be32(tail+4);
                if(tag<0x1069 || tag>=0x1069+4096)
                { warnings.add(uid+": unsupported Cubase automation parameter tag "+juce::String(tag)+" was not imported.");continue; }
                if(flags!=0 && flags!=4)
                { warnings.add(uid+": unsupported Cubase automation curve flags "+juce::String(flags)+" were not imported.");continue; }
                const auto start=readDouble(bytes+curve.body+2);
                const auto offset=readDouble(bytes+curve.body+18);
                if(!std::isfinite(start) || !std::isfinite(offset) || std::abs(start)>1e8 || std::abs(offset)>1e8)
                { warnings.add(uid+": Cubase automation timing is outside the supported range.");continue; }
                CprPluginAutomation lane;lane.serializedUid=uid;lane.originalVst2ParameterIndex=int(tag-0x1069);lane.curveFlags=flags;
                bool valid=true;
                for(const auto& point:members)
                {
                    if(point.length!=16 || point.body+point.length>curve.body+curve.length){valid=false;break;}
                    const auto* raw=bytes+point.body;
                    const auto tick=start+readDouble(raw)-offset;
                    const auto bits=be32(raw+8);float value;std::memcpy(&value,&bits,4);
                    if(!std::isfinite(tick) || std::abs(tick)>1e8 || !std::isfinite(value) || value<0.0f || value>1.0f || be32(raw+12)!=0)
                    {valid=false;break;}
                    lane.points.emplace_back(juce::roundToInt(tick),double(value));
                }
                if(!valid)
                { warnings.add(uid+": a Cubase automation point has unsupported timing, value, or interpolation flags; the curve was not imported.");continue; }
                std::stable_sort(lane.points.begin(),lane.points.end(),[](const auto& a,const auto& c){return a.first<c.first;});
                out.push_back(std::move(lane));
            }
        }
        archive+=8+length;
    }
    return out;
}

namespace
{
juce::var convertedDoubleDelay(const juce::MemoryBlock& component,juce::String& failure,
                              juce::String& description)
{
    const auto* wrapper=static_cast<const unsigned char*>(component.getData());
    const auto size=component.getSize();
    if(size<16+160 || std::memcmp(wrapper,"VstW",4)!=0)
    {failure="unrecognized saved VST2 wrapper";return {};}
    const auto* bank=wrapper+16;const auto bankSize=size_t(be32(bank+4))+8;
    if(std::memcmp(bank,"CcnK",4)!=0 || std::memcmp(bank+8,"FBCh",4)!=0
       || std::memcmp(bank+16,"DDLY",4)!=0 || bankSize!=size-16
       || be32(bank+12)!=2 || be32(bank+20)!=1 || be32(bank+24)!=8
       || be32(bank+156)!=960 || bankSize!=160+960)
    {failure="unrecognized DoubleDelay bank version or program layout";return {};}
    const auto program=be32(bank+28);
    if(program>=8){failure="invalid saved DoubleDelay program number";return {};}
    const auto* row=bank+160+120*program;float p[14]{};
    for(int i=0;i<14;++i)
    {
        const auto bits=be32(row+4*i);std::memcpy(&p[i],&bits,4);
        if(!std::isfinite(p[i]) || (i<12 && (p[i]<0.0f || p[i]>1.0f))
           || (i>=12 && (p[i]<=0.0f || p[i]>60.0f)))
        {failure="saved DoubleDelay controls are outside their supported range";return {};}
    }
    const auto close=[](double a,double b){return std::abs(a-b)<0.00001;};
    if(!close(p[1],0.) || !close(p[2],1.))
    {failure="the saved delay pans need independent pan controls that AI Delay does not expose";return {};}
    if(!close(p[4],1.) || !close(p[5],1.))
    {failure="free delay times need an additional legacy time conversion";return {};}
    if(p[0]>.92f)
    {failure="the saved feedback exceeds AI Delay's supported 92 percent range";return {};}
    int sourceDivision[2]{},targetDivision[2]{};
    // Verified from the original DoubleDelay beat table. AI Delay has one
    // additional two-bar option, so the numeric choice indices differ.
    constexpr double legacyBeats[18]{4.,2.,1.,.5,.25,.125,8./3.,4./3.,2./3.,1./3.,1./6.,1./12.,6.,3.,1.5,.75,.375,.1875};
    constexpr double targetBeats[19]{8.,6.,4.,8./3.,3.,2.,4./3.,1.5,1.,2./3.,.75,.5,1./3.,.375,.25,1./6.,.1875,.125,1./12.};
    double effectiveBeats[2]{};
    for(int side=0;side<2;++side)
    {
        const auto encoded=17.0*p[8+side];sourceDivision[side]=juce::roundToInt(encoded);
        if(std::abs(encoded-sourceDivision[side])>.0001 || sourceDivision[side]<0 || sourceDivision[side]>=18)
        {failure="the saved tempo-division selector is not an exact recognized choice";return {};}
        const auto multiplierEncoded=9.0*p[10+side];
        const auto multiplierChoice=juce::roundToInt(multiplierEncoded);
        if(std::abs(multiplierEncoded-multiplierChoice)>.0001 || multiplierChoice<0 || multiplierChoice>9)
        {failure="the saved tempo multiplier is not an exact recognized choice";return {};}
        effectiveBeats[side]=legacyBeats[sourceDivision[side]]*(1+multiplierChoice);
        if(std::abs(double(p[12+side])-effectiveBeats[side])>juce::jmax(1.0,effectiveBeats[side])*.00001)
        {failure="the saved derived delay length disagrees with its tempo selectors";return {};}
        targetDivision[side]=-1;
        for(int choice=0;choice<19;++choice)
            if(std::abs(targetBeats[choice]-effectiveBeats[side])<.00001)
            {targetDivision[side]=choice;break;}
        if(targetDivision[side]<0)
        {failure="the saved beat length including its multiplier has no exact AI Delay sync division";return {};}
    }
    const double dry=juce::jmin(1.0,2.0*(1.0-double(p[3])));
    const double wet=juce::jmin(1.0,2.0*double(p[3]));
    const double sum=dry+wet;
    auto* values=new juce::DynamicObject();juce::var settings(values);
    const auto set=[&](const char* name,double value){values->setProperty(name,value);};
    set("Input Gain",50.0);
    set("Output Gain",100.0*(20.0*std::log10(sum)+24.0)/48.0);
    set("FX Mix",100.0*wet/sum);
    set("Timing Mode",100.0);
    set("Timing Division",100.0*targetDivision[0]/18.0);
    set("Delay Right Division",100.0*targetDivision[1]/18.0);
    set("Delay Time",0.0);set("Delay Right Time",0.0);
    set("Delay Feedback",100.0*p[0]/.92);
    set("Delay Right Feedback",100.0*p[0]/.92);
    set("Delay Left Filter",0.0);set("Delay Right Filter",0.0);
    set("Studio Bypass",0.0);set("Delay Pattern",0.0);
    set("Delay Left Fine",50.0);set("Delay Right Fine",50.0);set("Delay Taps",0.0);
    description="left "+juce::String(effectiveBeats[0],6)+" beats"
        +", right "+juce::String(effectiveBeats[1],6)+" beats"
        +", feedback "+juce::String(100.0*p[0],1)+"%, original dry/wet gains "
        +juce::String(dry,3)+"/"+juce::String(wet,3);
    return settings;
}
}

std::vector<CprAudioChannelInsert> findCprAudioChannelInserts(const juce::File& cpr,
                                                           juce::StringArray& warnings)
{
    std::vector<CprAudioChannelInsert> out;juce::MemoryBlock source;
    if(cpr.getSize()<=0 || cpr.getSize()>64*1024*1024 || !cpr.loadFileAsData(source))return out;
    const auto* b=static_cast<const unsigned char*>(source.getData());const auto n=source.getSize();
    if(n<20 || std::memcmp(b,"RIFF",4)!=0 || std::memcmp(b+8,"NUND",4)!=0)return out;
    for(size_t archive=12;archive+8<=n;)
    {
        const auto length=size_t(be32(b+archive+4));if(length>n-archive-8)return out;
        if(std::memcmp(b+archive,"ARCH",4)!=0){archive+=8+length;continue;}
        const auto* bytes=b+archive+8;
        auto tracks=classSpans(bytes,length,"MAudioTrackEvent");
        if(tracks.empty()){archive+=8+length;continue;}
        const auto channelStates=classSpans(bytes,length,"MAudioTrack");
        for(size_t audioIndex=0;audioIndex<tracks.size();++audioIndex)
        {
            const auto& track=tracks[audioIndex];const Span* state=nullptr;
            for(const auto& candidate:channelStates)
                if(candidate.header>=track.body && candidate.header<track.body+track.length)
                {if(state){state=nullptr;break;}state=&candidate;}
            if(!state)continue;
            juce::var channel;
            for(size_t start=state->body;start+9<=state->body+juce::jmin(size_t(512),state->length);++start)
            {
                if(be32(bytes+start)!=5 || std::memcmp(bytes+start+4,"Name\0",5)!=0)continue;
                try
                {
                    Reader reader{bytes,state->body+state->length,start,0};
                    auto* properties=new juce::DynamicObject();juce::var parsed(properties);
                    for(int count=0;count<32;++count)
                    {
                        juce::String name;auto value=reader.record(name);
                        if(properties->hasProperty(name))break;
                        properties->setProperty(name,value);
                        if(properties->hasProperty("InsertFolder") && properties->hasProperty("EQPosition") && properties->hasProperty("EQ"))break;
                    }
                    if(int(parsed["Type"])==1 && parsed["Name"]["String"].toString().isNotEmpty()
                       && parsed["InsertFolder"].isObject())channel=parsed;
                }
                catch(const std::exception&) {}
                if(channel.isObject())break;
            }
            if(!channel.isObject())continue;
            const auto name=channel["Name"]["String"].toString();
            const auto folder=channel["InsertFolder"];
            if(int(folder["Bypass"])!=0)continue;
            const auto* slots=folder["Slot"].getArray();if(!slots)continue;
            bool converted=false;juce::StringArray unsupportedActive;
            for(int slot=0;slot<slots->size();++slot)
            {
                const auto entry=(*slots)[slot];const auto plugin=entry["Plugin"];
                if(int(entry["State"])!=1 || int(plugin["Active"])!=1)continue;
                const auto sourcePlugin=plugin["Plugin Name"].toString();
                if(!sourcePlugin.equalsIgnoreCase("DoubleDelay"))
                {unsupportedActive.add("slot "+juce::String(slot+1)+" "+sourcePlugin);continue;}
                if(slot>=6)
                {warnings.add(name+": post-fader DoubleDelay needs a post-fader insert path; it was not converted.");continue;}
                const auto* component=plugin["audioComponent"].getBinaryData();
                juce::String failure,description;
                const auto settings=component?convertedDoubleDelay(*component,failure,description):juce::var();
                if(!settings.isObject())
                {warnings.add(name+": DoubleDelay was not converted: "+(failure.isNotEmpty()?failure:"missing saved state")+".");continue;}
                out.push_back({int(audioIndex),slot,sourcePlugin,"AI Delay",settings});converted=true;
                warnings.add(name+": converted source DoubleDelay insert "+juce::String(slot+1)
                             +" to AI Delay ("+description+"); independent stereo returns, no crossfeed or added filtering.");
            }
            if(converted && !unsupportedActive.isEmpty())
                warnings.add(name+": other active source inserts were not converted ("+unsupportedActive.joinIntoString(", ")+"); review their original chain order.");
            if(converted && int(channel["EQ"]["Bypass"])==0)
                if(const auto* bands=channel["EQ"]["Band"].getArray())
                    for(const auto& band:*bands)if(int(band["Enable"])!=0)
                    {warnings.add(name+": enabled Cubase channel EQ at insert position "+channel["EQPosition"].toString()
                                  +" was not converted; append a recovered EQ preset in its source order and review its filter types and Q.");break;}
        }
        return out;
    }
    return out;
}
