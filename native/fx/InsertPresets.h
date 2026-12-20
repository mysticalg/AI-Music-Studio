#pragma once
#include "MixProfiles.h"

enum Effect
{
    delay = 100, room, chorus, flanger, phaser, overdrive, distortion, compressor,
    amplifier, crusher, gate, graphic, parametric, gatedRoom
};

// Build the bank once per insert. Store plain values in the recipes so the
// tuning is readable and the plug-in itself handles skew and quantisation.
class InsertPresets
{
public:
    struct Patch
    {
        String title;
        std::vector<float> levels;
        File file;
    };
    explicit InsertPresets(AudioProcessor& p, Effect effect, File customDirectory={})
        : fx(p),customFolder(std::move(customDirectory))
    {
        for (auto* base : fx.getParameters())
            if (base != fx.getBypassParameter())
                controls.push_back(static_cast<RangedAudioParameter*>(base));

        add("Studio",{});
        switch (effect)
        {
            case delay:
                add("Dub throw",{{"TIMEMODE",1},{"TIMEDIV",10},{"DELAYDIVRIGHT",8},{"DELAYFEEDBACK",.67f},
                    {"DELAYFEEDBACKRIGHT",.58f},{"DELAYCUTOFFLEFT",3200},{"DELAYCUTOFFRIGHT",2200},{"FXMIX",.32f}});
                add("Tape slap",{{"DELAYTIME",.09f},{"DELAYTIMERIGHT",.12f},{"DELAYFEEDBACK",.12f},
                    {"DELAYFEEDBACKRIGHT",.16f},{"DELAYCUTOFFLEFT",4900},{"DELAYCUTOFFRIGHT",4300},{"FXMIX",.21f}});
                add("Staggered eighths",{{"TIMEMODE",1},{"TIMEDIV",11},{"DELAYDIVRIGHT",8},{"DELAYPATTERN",1},
                    {"DELAYFEEDBACK",.48f},{"DELAYFEEDBACKRIGHT",.48f},{"FXMIX",.29f}});
                add("Glass triplets",{{"TIMEMODE",1},{"TIMEDIV",12},{"DELAYDIVRIGHT",9},{"DELAYFILTERLEFT",2},
                    {"DELAYFILTERRIGHT",2},{"DELAYCUTOFFLEFT",540},{"DELAYCUTOFFRIGHT",860},{"FXMIX",.31f}});
                add("Wide double",{{"DELAYTIME",.05f},{"DELAYTIMERIGHT",.06f},{"DELAYFINELEFT",-4.5f},
                    {"DELAYFINERIGHT",2.4f},{"DELAYFEEDBACK",0},{"DELAYFEEDBACKRIGHT",0},{"FXMIX",.18f}});
                add("Astral Delay",{{"TIMEMODE",1},{"TIMEDIV",10},{"DELAYDIVRIGHT",7},{"DELAYPATTERN",1},
                    {"DELAYTAPS",1},{"DELAYFEEDBACK",.55f},{"DELAYFEEDBACKRIGHT",.49f},
                    {"DELAYCUTOFFLEFT",6800},{"DELAYCUTOFFRIGHT",5500},{"FXMIX",.38f}});
                // Keep every existing program number, including the tempo-synced Astral preset.
                for (const auto& d : mutagenFX::delays)
                {
                    if (&d == mutagenFX::delays) continue;
                    auto coarse = [](float ms) { return jlimit(50.f,1200.f,std::round(ms*.1f)*10.f); };
                    float l=coarse(d.leftMs), r=coarse(d.rightMs);
                    add(d.label,{{"DELAYTIME",l*.001f},{"DELAYTIMERIGHT",r*.001f},
                        {"DELAYFINELEFT",d.leftMs-l},{"DELAYFINERIGHT",d.rightMs-r},
                        {"DELAYFEEDBACK",d.leftRegen},{"DELAYFEEDBACKRIGHT",d.rightRegen},
                        {"DELAYCUTOFFLEFT",d.leftHz},{"DELAYCUTOFFRIGHT",d.rightHz},
                        {"DELAYPATTERN",d.stagger?1.f:0.f},{"FXMIX",d.mix}});
                }
                break;
            case room:
                add("Tight booth",{{"REVERBTIME",.16f},{"REVERBDAMP",.63f},{"FXSPREAD",.32f},{"FXMIX",.14f}});
                add("Bright plate",{{"REVERBTIME",.55f},{"REVERBDAMP",.1f},{"FXSPREAD",.86f},{"FXMIX",.26f}});
                add("Dark chamber",{{"REVERBTIME",.68f},{"REVERBDAMP",.79f},{"FXSPREAD",.75f},{"FXMIX",.27f}});
                add("Wide hall",{{"REVERBTIME",.88f},{"REVERBDAMP",.32f},{"FXSPREAD",1},{"FXMIX",.35f}});
                add("Bar of mist",{{"TIMEMODE",1},{"TIMEDIV",2},{"REVERBDAMP",.55f},{"FXSPREAD",1},{"FXMIX",.51f}});
                for (const auto& r : mutagenFX::spaces)
                    add(r.label,{{"REVERBTIME",r.size},{"FXCIRCUIT",float(r.circuit)},{"REVERBDAMP",r.damp},{"FXSPREAD",r.spread},{"FXMIX",r.mix}});
                break;
            case chorus:
                modulation("Vocal pair",.36f,.17f,.24f,.46f,.25f);
                modulation("String ensemble",.62f,.46f,.69f,.8f,.38f);
                modulation("Glass keys",1.25f,.27f,.68f,.5f,.45f);
                modulation("Slow orbit",.13f,.81f,.68f,.93f,.54f);
                modulation("Rotary shimmer",5.6f,.24f,.25f,.67f,.3f);
                hardware(mutagenFX::choruses);
                break;
            case flanger:
                modulation("Jet pass",.13f,.9f,.55f,.94f,.5f);
                modulation("Hollow drums",.78f,.42f,.14f,.5f,.43f);
                modulation("Wire comb",.28f,.62f,.82f,.78f,.54f);
                modulation("Fast flutter",3.7f,.21f,.62f,.26f,.36f);
                modulation("Slow steel",.065f,.66f,.28f,.87f,.48f);
                hardware(mutagenFX::flangers);
                break;
            case phaser:
                modulation("Deep sweep",.28f,.82f,.48f,.76f,.55f);
                modulation("Funk guitar",1.65f,.51f,.28f,.42f,.46f);
                modulation("Liquid hats",.71f,.56f,.87f,.75f,.32f);
                modulation("Soft current",.12f,.29f,.35f,.32f,.36f);
                modulation("Rising bubbles",3.1f,.72f,.62f,.71f,.52f);
                hardware(mutagenFX::phasers);
                break;
            case overdrive:
                colour("Valve warmth",0,.14f,.58f,.38f,.34f);
                colour("Crunch bass",1,.4f,.42f,.25f,.59f);
                colour("Broken cone",2,.68f,.31f,.67f,.71f);
                colour("Bright edge",0,.51f,.89f,.56f,.54f);
                colour("Parallel grit",1,.85f,.68f,.41f,.25f);
                break;
            case distortion:
                colour("Hard clip",2,.37f,.59f,.47f,.76f);
                colour("Fuzz wall",0,.79f,.34f,.5f,.87f);
                colour("Folded signal",3,.49f,.74f,.83f,.63f);
                colour("Industrial drums",2,.72f,.87f,.35f,.49f);
                colour("Burnt tape",1,.26f,.2f,.43f,.63f);
                break;
            case amplifier:
                amp("Clean twin",0,0,.12f,.78f,.55f);
                amp("Club crunch",1,1,.44f,.56f,.41f);
                amp("Tight stack",2,2,.59f,.64f,.58f);
                amp("Round bass",3,1,.21f,.31f,.16f);
                amp("Garage combo",1,0,.73f,.37f,.76f);
                break;
            case compressor:
                comp("Bus glue",-15,2,30,180,1.5f);
                comp("Drum punch",-21,4,24,78,3);
                comp("Bass control",-17,5,9,125,3);
                comp("Soft leveller",-26,2.5f,15,330,3.5f);
                comp("Peak clamp",-10,14,.45f,60,.5f);
                for (const auto& d : mutagenFX::dynamics)
                    add(d.label,{{"DYNMODEL",float(d.model)},{"THRESHOLD",d.threshold},{"RATIO",d.ratio},
                        {"COMPATTACK",d.attack},{"COMPRELEASE",d.release},{"MAKEUPGAIN",d.makeup},{"FXMIX",d.mix}});
                break;
            case crusher:
                crush("Early sampler",12,2,.92f);
                crush("Pocket console",4,5,.78f);
                crush("Dusty break",9,4,.61f);
                crush("Shortwave",7,11,.8f);
                crush("Pixel melt",3,21,.57f);
                break;
            case gate:
                step("Offbeat pulse",11,4,.96f,.02f,0);
                step("Tight sixteenths",14,4,1,0,.05f);
                step("Stereo triplets",12,1,.86f,.09f,.78f);
                step("Soft pump",8,0,.7f,.18f,.1f);
                step("Saw chops",13,2,1,.02f,.56f);
                break;
            case graphic:
                add("Bass contour",{{"GRAPHICEQMODE",1},{"GRAPHICEQGAIN1",2},{"GRAPHICEQGAIN2",1},
                    {"GRAPHICEQGAIN3",-2},{"GRAPHICEQGAIN4",.5f},{"OUTPUTGAIN",-2}});
                add("Smile",{{"GRAPHICEQMODE",0},{"GRAPHICEQGAIN1",3},{"GRAPHICEQGAIN2",-2},{"GRAPHICEQGAIN3",3},{"OUTPUTGAIN",-3}});
                add("Telephone",{{"GRAPHICEQMODE",1},{"GRAPHICEQGAIN1",-18},{"GRAPHICEQGAIN2",-12},
                    {"GRAPHICEQGAIN3",2},{"GRAPHICEQGAIN4",4},{"GRAPHICEQGAIN5",-8},{"GRAPHICEQGAIN6",-18},{"OUTPUTGAIN",-3}});
                add("Top air",{{"GRAPHICEQGAIN9",.7f},{"GRAPHICEQGAIN10",1.5f},{"GRAPHICEQGAIN11",2},{"GRAPHICEQGAIN12",2.5f},{"OUTPUTGAIN",-1.5f}});
                add("Mid scoop",{{"GRAPHICEQGAIN4",-1},{"GRAPHICEQGAIN5",-3},{"GRAPHICEQGAIN6",-2},{"GRAPHICEQGAIN7",-1}});
                break;
            case parametric:
                add("Clean low end",{{"PARAMEQLOWCUT",36},{"PARAMEQFREQ2",290},{"PARAMEQGAIN2",-2},{"PARAMEQQ2",1.4f}});
                add("Kick focus",{{"PARAMEQLOWCUT",28},{"PARAMEQFREQ1",62},{"PARAMEQGAIN1",3},{"PARAMEQGAIN2",-3},
                    {"PARAMEQFREQ5",3600},{"PARAMEQGAIN5",2},{"OUTPUTGAIN",-2}});
                add("Vocal presence",{{"PARAMEQLOWCUT",89},{"PARAMEQGAIN2",-2.5f},{"PARAMEQFREQ5",3300},{"PARAMEQGAIN5",2.2f},
                    {"PARAMETRICEQMODE",2},{"PARAMEQGAIN7",1.6f},{"OUTPUTGAIN",-2}});
                add("Bandpass radio",{{"PARAMEQLOWCUT",380},{"PARAMEQHIGHCUT",3200},{"PARAMEQGAIN4",3},{"OUTPUTGAIN",-3}});
                add("Silky pads",{{"PARAMEQLOWCUT",155},{"PARAMEQHIGHCUT",13500},{"PARAMEQGAIN3",-2},
                    {"PARAMETRICEQMODE",2},{"PARAMEQGAIN6",2},{"OUTPUTGAIN",-1}});
                add("Bow and body",{{"PARAMEQFREQ3",560},{"PARAMEQGAIN3",1.3f},{"PARAMEQFREQ5",3100},
                    {"PARAMEQATTACK5",3.f},{"OUTPUTGAIN",-1.5f}});
                add("Soft mallets",{{"PARAMEQFREQ4",1800},{"PARAMEQATTACK4",-2.f},
                    {"PARAMEQFREQ5",4700},{"PARAMEQATTACK5",-5.f}});
                break;
            case gatedRoom:
                add("Big eighties snare",{{"GATEHOLD",238},{"GATERELEASE",54},{"GATEPRE",19},{"ROOMRT60",1.36f},
                    {"ROOMBLOOM",.73f},{"DIFFUSION",.85f},{"FXSPREAD",.94f},{"FXMIX",.46f}});
                add("Short drum booth",{{"GATEHOLD",66},{"GATERELEASE",24},{"GATEPRE",3},{"ROOMRT60",.28f},{"FXMIX",.25f}});
                add("Deep tunnel",{{"GATETHRESHOLD",-32},{"GATEHOLD",470},{"GATERELEASE",220},{"GATEPRE",47},
                    {"ROOMRT60",1.83f},{"REVERBDAMP",.68f},{"FXMIX",.41f}});
                add("Gated claps",{{"GATEHOLD",115},{"GATERELEASE",42},{"LOWCUT",260},{"GATEPRE",12},
                    {"ROOMBLOOM",.59f},{"FXSPREAD",1},{"FXMIX",.36f}});
                add("Bloom and cut",{{"GATEHOLD",327},{"GATERELEASE",9},{"GATEPRE",32},{"ROOMRT60",1.6f},
                    {"ROOMBLOOM",.98f},{"DIFFUSION",.78f},{"FXMIX",.44f}});
                add("Swinging eighths",{{"TIMEMODE",1},{"TIMEDIV",11},{"GATEPRE",0},{"GATERELEASE",24},
                    {"ROOMRT60",1.25f},{"ROOMBLOOM",.64f},{"FXMIX",.42f}});
                break;
        }
    }
    std::vector<Patch> factory;
    std::vector<RangedAudioParameter*> controls;
    std::atomic<int> program {0};

    Patch capture(const String& title) const
    {
        Patch result {title,{},{}};
        for (auto* p : controls) result.levels.push_back(p->getValue());
        return result;
    }
    bool matches(const Patch& patch) const
    {
        for (size_t i=0;i<controls.size();++i)
            if (std::abs(controls[i]->getValue()-patch.levels[i])>1.e-5f) return false;
        return true;
    }
    void apply(const Patch& patch, int id, bool gesture)
    {
        program.store(id);
        for (size_t i=0;i<controls.size();++i)
        {
            auto* param=controls[i];
            if (param->getValue()==patch.levels[i]) continue;
            if (gesture) param->beginChangeGesture();
            param->setValueNotifyingHost(patch.levels[i]);
            if (gesture) param->endChangeGesture();
        }
    }

    File directory() const
    {
        if (customFolder!=File{}) return customFolder;
        return File::getSpecialLocation(File::userApplicationDataDirectory)
            .getChildFile("Mutagen Music Studio").getChildFile("FX Presets")
            .getChildFile(File::createLegalFileName(fx.getName()));
    }
    File save(const String& title) const
    {
        if (title.trim().isEmpty() || directory().createDirectory().failed()) return {};
        XmlElement xml("MutagenEffect");
        xml.setAttribute("effect",fx.getName());
        xml.setAttribute("name",title.trim().substring(0,60));
        for (auto* p : controls) xml.setAttribute(p->paramID,(double)p->getValue());
        auto file = directory().getNonexistentChildFile(File::createLegalFileName("FX "+title.trim().substring(0,60)), ".xml");
        return xml.writeTo(file) ? file : File{};
    }
    std::vector<Patch> load() const
    {
        std::vector<Patch> user;
        auto files=directory().findChildFiles(File::findFiles,false,"*.xml");
        files.sort();
        for (const auto& file:files)
        {
            if (file.getSize()>64*1024) continue;
            auto xml=XmlDocument::parse(file);
            if (!xml || !xml->hasTagName("MutagenEffect") || xml->getStringAttribute("effect")!=fx.getName()) continue;
            auto patch=factory.front();
            patch.title=xml->getStringAttribute("name").trim().substring(0,60);
            if (patch.title.isEmpty()) continue;
            patch.file=file;
            bool valid=true;
            for (size_t i=0;i<controls.size();++i)
            {
                const auto v=xml->getDoubleAttribute(controls[i]->paramID,patch.levels[i]);
                if (!std::isfinite(v) || v<0 || v>1) {valid=false; break;}
                patch.levels[i]=(float)v;
            }
            if (valid) user.push_back(std::move(patch));
        }
        return user;
    }
private:
    AudioProcessor& fx;
    File customFolder;
    struct Setting { const char* id; float value; };
    void add(const char* title, std::initializer_list<Setting> recipe)
    {
        Patch patch {title,{},{}};
        for (auto* p:controls) patch.levels.push_back(p->getDefaultValue());
        for (auto [id,value] : recipe)
        {
            const auto it=std::find_if(controls.begin(),controls.end(),[id](auto* p){return p->paramID==id;});
            jassert(it!=controls.end());
            if (it!=controls.end()) patch.levels[(size_t)(it-controls.begin())]=(*it)->convertTo0to1(value);
        }
        factory.push_back(std::move(patch));
    }
    template<class Bank> void hardware(const Bank& bank)
    {
        for (const auto& c : bank)
            add(c.label,{{"FXCIRCUIT",float(c.circuit)},{"FXRATE",c.hz},{"FXINTENSITY",c.depth},
                {"FXCOLOUR",c.colour},{"FXSPREAD",c.spread},{"FXMIX",c.mix}});
    }
    void modulation(const char* n,float rate,float depth,float tone,float width,float mix)
    {
        add(n,{{"FXRATE",rate},{"FXINTENSITY",depth},{"FXCOLOUR",tone},{"FXSPREAD",width},{"FXMIX",mix}});
    }
    void colour(const char* n,float style,float drive,float tone,float width,float mix)
    {
        add(n,{{"SATURATIONTYPE",style},{"DRIVE",drive},{"TONE",tone},{"FXSPREAD",width},{"FXMIX",mix}});
    }
    void amp(const char* n,float model,float style,float drive,float tone,float presence)
    {
        add(n,{{"AMPMODEL",model},{"SATURATIONTYPE",style},{"DRIVE",drive},{"TONE",tone},{"PRESENCE",presence}});
    }
    void comp(const char* n,float threshold,float ratio,float attack,float release,float makeup)
    {
        add(n,{{"THRESHOLD",threshold},{"RATIO",ratio},{"COMPATTACK",attack},{"COMPRELEASE",release},{"MAKEUPGAIN",makeup}});
    }
    void crush(const char* n,float bits,float stride,float mix)
    {
        add(n,{{"BITDEPTH",bits},{"SAMPLEREDUCE",stride},{"FXMIX",mix}});
    }
    void step(const char* n,float division,float shape,float depth,float floor,float spread)
    {
        add(n,{{"TIMEMODE",1},{"TIMEDIV",division},{"LFO3SHAPE",shape},{"RHYTHMGATE_DEPTH",depth},
            {"GATEFLOOR",floor},{"FXSPREAD",spread}});
    }
};

// A saved sound is a copy of the parameter values. Projects never refer to
// the file, and replacing a sound leaves the insert's bypass state alone.
class PresetSelector final : public Component, private Timer
{
    InsertPresets& bank;
    std::vector<InsertPresets::Patch> user;
    TextButton earlier{"<"}, later{">"}, choose{"Studio"}, saveButton{"Save..."};
    int selected = -1, lastProgram=-1;
    bool modified=false;
    int count() const { return (int)(bank.factory.size()+user.size()); }
    const InsertPresets::Patch& patch(int index) const
    {
        const size_t i=(size_t)index;
        return i<bank.factory.size()?bank.factory[i]:user[i-bank.factory.size()];
    }
    void refresh()
    {
        const auto name=selected<0?String("Custom"):patch(selected).title;
        choose.setButtonText(name+(modified?" *":"")+"  "+String::charToString(0x25be));
    }
    void identify()
    {
        selected=-1;
        lastProgram=bank.program.load();
        for (int i=0;i<count();++i) if (bank.matches(patch(i))) {selected=i;break;}
        modified=false;
        refresh();
    }
    void recall(int i)
    {
        if (i<0 || i>=count()) return;
        selected=i;
        lastProgram=i<(int)bank.factory.size()?i:0;
        bank.apply(patch(i),lastProgram,true);
        modified=false;
        refresh();
    }
    void timerCallback() override
    {
        if (bank.program.load()!=lastProgram) {identify();return;}
        const bool changed=selected>=0 && !bank.matches(patch(selected));
        if (changed!=modified) {modified=changed;refresh();}
    }
    void popup()
    {
        PopupMenu menu;
        for (int i=0;i<count();++i)
        {
            if (i==0) menu.addSectionHeader("Factory");
            if (i==(int)bank.factory.size()) menu.addSectionHeader("My presets");
            menu.addItem(i+1,patch(i).title,true,i==selected);
        }
        menu.addSeparator();
        menu.addItem(-1,"Refresh presets");
        menu.addItem(-2,"Show preset folder");
        menu.showMenuAsync(PopupMenu::Options().withTargetComponent(&choose).withMinimumWidth(choose.getWidth()),
            [safe=SafePointer<PresetSelector>(this)](int item)
            {
                if (!safe) return;
                if (item>0) safe->recall(item-1);
                if (item==-1) {safe->user=safe->bank.load();safe->identify();}
                if (item==-2 && safe->bank.directory().createDirectory().wasOk()) safe->bank.directory().revealToUser();
            });
    }
    void saveAs()
    {
        auto* prompt=new AlertWindow("Save FX preset","Save a new sound for this effect.",MessageBoxIconType::NoIcon,this);
        prompt->addTextEditor("name",{},"Name");
        prompt->getTextEditor("name")->setInputRestrictions(60);
        prompt->addButton("Save",1,KeyPress(KeyPress::returnKey));
        prompt->addButton("Cancel",0,KeyPress(KeyPress::escapeKey));
        prompt->enterModalState(true,ModalCallbackFunction::create(
            [safe=SafePointer<PresetSelector>(this),window=SafePointer<AlertWindow>(prompt)](int result)
            {
                if (result!=1 || !safe || !window) return;
                auto title=window->getTextEditorContents("name").trim();
                if (title.isEmpty()) return;
                auto unique=title;
                int suffix=2;
                const auto exists=[&](const String& s) {
                    for(int i=0;i<safe->count();++i) if(safe->patch(i).title.equalsIgnoreCase(s)) return true;
                    return false;
                };
                while(exists(unique)) unique=title.substring(0,52)+" ("+String(suffix++)+")";
                const auto file=safe->bank.save(unique);
                if (file==File{})
                {
                    AlertWindow::showMessageBoxAsync(MessageBoxIconType::WarningIcon,"Preset not saved",
                        "Check that your FX Presets folder is writable.");
                    return;
                }
                safe->user=safe->bank.load();
                safe->identify();
                for (int i=(int)safe->bank.factory.size();i<safe->count();++i)
                    if (safe->patch(i).file==file) {safe->selected=i;safe->refresh();break;}
            }),true);
    }
public:
    explicit PresetSelector(InsertPresets& presets) : bank(presets),user(bank.load())
    {
        for (auto* b:{&earlier,&choose,&later,&saveButton}) addAndMakeVisible(b);
        earlier.setName("Previous preset"); later.setName("Next preset");choose.setName("FX preset");
        earlier.setTooltip("Previous preset");later.setTooltip("Next preset");
        choose.setTooltip("Choose a factory sound or a saved preset");
        saveButton.setTooltip("Save a copy of these settings in My presets");
        earlier.onClick=[this]{recall(selected<=0?count()-1:selected-1);};
        later.onClick=[this]{recall((selected+1)%count());};
        choose.onClick=[this]{popup();};
        saveButton.onClick=[this]{saveAs();};
        identify();
        startTimerHz(8);
    }
    ~PresetSelector() override {stopTimer();}
    void resized() override
    {
        auto row=getLocalBounds();
        saveButton.setBounds(row.removeFromRight(68));
        row.removeFromRight(8);
        earlier.setBounds(row.removeFromLeft(28));
        later.setBounds(row.removeFromRight(28));
        choose.setBounds(row.reduced(3,0));
    }
};
