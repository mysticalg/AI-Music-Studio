#pragma once

namespace aims::rebuild
{
// Reuse the same knob positions that the rhythm experts make available
// to the arranger. A personal slot is only safe after resolving its
// content ID on this machine. Missing hits are never probed or imported.
inline std::vector<performance::Line> localDrumSettings()
{
    std::vector<performance::Line> result;
    const PadMap pads;
    auto add=[&](const String& name,var settings,const var& effects)
    {
        Estimate details;
        pads.resolve(settings,details);
        performance::Line line;
        line.family=performance::pads;
        line.drums=true;
        line.variant=name.toStdString();
        const int kit=int(std::lround(double(settings["Drum Kit"])*.1));
        if(kit<1 || kit>9)return;
        line.program=177+kit;
        auto read=[](const var& src,auto& dest){
            if(auto* params=src.getDynamicObject())
                for(auto& pair:params->getProperties())
                    dest[pair.name.toString().toStdString()]=float(double(pair.value));
        };
        read(settings,line.voicing);
        if(auto* chain=effects.getArray())
            for(auto& item:*chain)
            {
                auto& effect=line.presetInserts.emplace_back();
                effect.id=item["id"].toString().toStdString();
                read(item["values"],effect.controls);
            }
        for(size_t i=0;i<std::size(personal::controls);++i)
        {
            const auto param=std::string(personal::controls[i])+" Library";
            auto it=line.voicing.find(param);
            if(it==line.voicing.end() || it->second<=0)continue;
            auto& hit=line.notes.emplace_back();
            hit.padKey=int(i)+36;
            hit.padProgram=line.program;
            hit.start=75+int(line.notes.size()-1)*560;
            hit.end=hit.start+204;
            hit.velocity=104;
        }
        if(!line.notes.empty())result.push_back(std::move(line));
    };
    for(auto* schema:{groove::br0,groove::br1,groove::br2,groove::br3,groove::br4,groove::br5})
    {
        const auto patch=juce::JSON::parse(schema);
        add(patch["caption"].toString(),patch["values"],patch["chain"]);
    }
    add("Sequenced kit",pulse::kitParameters(),{});
    return result;
}
}
