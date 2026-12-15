#include "engine_source.inc"
#include <iostream>
using namespace juce;
static void pumpFor(int ms){
 auto end=Time::getMillisecondCounterHiRes()+ms;
 do { MSG msg; while(PeekMessage(&msg,nullptr,0,0,PM_REMOVE)){TranslateMessage(&msg);DispatchMessage(&msg);} Sleep(1); }while(Time::getMillisecondCounterHiRes()<end);
}
int main(int argc,char** argv)
{
 if(argc<3)return 1;
 ScopedJuceInitialiser_GUI init;
 auto root=File::getCurrentWorkingDirectory();
 auto vsti=root.getChildFile(argv[1]);
 PropertiesFile::Options opt;opt.millisecondsBeforeSaving=-1;opt.storageFormat=PropertiesFile::storeAsXML;
 PropertiesFile settings(root.getChildFile("build/test-prefs.xml"),opt);
 const bool live=String(argv[2])=="devices";
 const int bs=argc>3?atoi(argv[3]):128;
 const double rate=argc>4?atof(argv[4]):48000;
 HostComponent host(settings,{},{},false,false,0,!live,live?0:rate,live?0:bs,live?"Windows Audio":"","");
 if(String(argv[2])=="faders"){
   auto& engine=host.audioEngine;
   auto& track=engine.tracks.emplace_back();
   using Target=HostComponent::AudioEngineAutomationTargetType;
   auto& level=track.automationLanes.emplace_back();
   level.type=Target::volume;level.defaultValue=.5f;
   level.points={{32,.75f},{96,.25f},{200,0.f}};
   auto& pan=track.automationLanes.emplace_back();
   pan.type=Target::pan;pan.defaultValue=.125f;pan.points={{0,.25f},{96,.25f}};
   track.baseVolume=.5f;track.basePan=.125f;
   AudioBuffer<float> signal(2,bs);
   auto render=[&]{
     engine.cachedTicks=bs;
     for(int i=0;i<bs;i++){
       engine.mixTicks[(size_t)i]=i;
       signal.setSample(0,i,1);signal.setSample(1,i,1);
     }
     HostComponent::applyAudioEngineTrackMixAutomation(engine,track,signal,0,rate);
   };
   if(bs<64||bs>4096)return 2;
   auto amplitude=[&](int i){return std::hypot(signal.getSample(0,i),signal.getSample(1,i));};
   render();
   if(std::abs(amplitude(0)-.5f)>1.e-6f||std::abs(amplitude(32)-.75f)>1.e-6f)return 3;
   track.baseVolume=0.f;render();
   if(std::abs(amplitude(32)-.375f)>1.e-6f)return 4;
   render();if(signal.getMagnitude(0,bs)>1.e-7f)return 5;
   track.baseVolume=.25f;track.basePan=.875f;render();render();
   if(std::abs(amplitude(32)-.375f)>1.e-6f||signal.getMagnitude(0,0,bs)>1.e-6f)return 6;
   track.baseVolume=.5f;track.basePan=.125f;render();render();
   if(std::abs(amplitude(32)-.75f)>1.e-6f||std::abs(signal.getSample(1,32)-.75f*std::sin(.3125f*MathConstants<float>::pi))>1.e-6f)return 7;
   std::cout<<"Automated volume, pan, reset and silence passed at "<<rate<<" / "<<bs<<std::endl;
   return 0;
 }
 if(String(argv[2])=="held"){
   auto& eng=host.audioEngine;eng.bpm=120;eng.ticksPerBeat=480;eng.running=true;
   auto& tr=eng.tracks.emplace_back();tr.kind=HostComponent::AudioEngineTrackKind::instrument;
   HostComponent::indexTrackNotes(tr);
   tr.sounding[0].set(60);tr.sounding[0].set(64);
   const auto frame=eng.tickToFrame(480,48000);
   int failures=0;
   auto check=[&](String label,std::initializer_list<AimsVstHostTrackNoteEntry> notes,String expected) {
     tr.transportSeekFlushPending=false;tr.chasePending=false;
     auto res=host.setAudioEngineTrackNotesDirect(0,notes.begin(),(int)notes.size(),nullptr,0,nullptr);
     MidiBuffer midi;
     if(tr.pendingNoteEdit)host.reconcileHeldNotes(tr,midi,frame,48000);
     host.appendAudioEngineNoteEvents(tr,midi,frame,128,48000,false,false,0,480);
     String out;
     for(const auto item:midi){auto m=item.getMessage();out+=String(m.isNoteOn()?"+":"-")+String(m.getNoteNumber())+"@"+String(item.samplePosition)+" ";}
     bool ok=out.trim()==expected && res.wasOk() && tr.pendingNoteEdit && !tr.transportSeekFlushPending && !tr.chasePending;
     std::cout<<label<<" "<<(ok?"PASS":"FAIL")<<" events "<<midi.getNumEvents()<<" "<<out.trim()<<std::endl;if(!ok)failures++;
   };
   check("future",{{0,900,60},{0,900,64},{1200,1300,77}},"");
   check("past",{{0,900,60},{0,900,64},{350,400,77}},"");
   check("extend",{{0,1300,60},{0,900,64}},"");
   check("delete",{{0,900,64}},"-60@0");
   check("add",{{0,900,60},{0,900,64},{450,810,77}},"+77@0");
   check("move",{{0,900,60},{0,900,65}},"-64@0 +65@0");
   check("boundary",{{0,480,60},{0,900,64},{480,960,60}},"-60@0 +60@0");
   check("within-block",{{0,481,60},{0,900,64},{482,700,60}},"-60@50 +60@100");
   check("channel",{{0,900,60,100,2},{0,900,64}},"-60@0 +60@0");
   eng.running=false;return failures;
 }
 if(live){
   pumpFor(700);host.refreshAudioStatusSnapshot();
   std::cout<<"Drivers "<<host.cachedAvailableAudioDeviceTypes.joinIntoString(", ")<<std::endl;
   if(auto* d=host.deviceManager.getCurrentAudioDevice()){
    std::cout<<"Active "<<d->getTypeName()<<" "<<d->getName()<<" rate "<<d->getCurrentSampleRate()<<" buffer "<<d->getCurrentBufferSizeSamples()<<" samples; available sizes ";
    for(auto b:d->getAvailableBufferSizes())std::cout<<b<<" ";std::cout<<" rates ";for(auto r:d->getAvailableSampleRates())std::cout<<r<<" ";
    auto frames=host.renderedSampleFrames.load();auto xruns=host.deviceManager.getXRunCount();pumpFor(2000);
    std::cout<<" silent frames "<<host.renderedSampleFrames.load()-frames<<" xrun delta "<<host.deviceManager.getXRunCount()-xruns<<std::endl;
    auto setup=host.deviceManager.getAudioDeviceSetup();
    auto failure=host.configureAudioDeviceDirect({},"No such Mutagen test device",0,0);
    auto badBuffer=host.configureAudioDeviceDirect({},{},0,7);
    std::cout<<"Missing output + bad buffer rejected, setup preserved "<<(failure.failed()&&badBuffer.failed()&&host.deviceManager.getAudioDeviceSetup()==setup)<<std::endl;
   }return 0;
 }
 bool editors=String(argv[2])=="editors";
 if(editors){
  auto files=vsti.findChildFiles(File::findDirectories,false,"*.vst3");files.sort();
  for(auto f:files){
   String error;auto instance=host.createPreparedGraphPluginInstance(f.getFullPathName(),{},var(),error);
   if(!instance){std::cerr<<error<<std::endl;return 2;}
   String key=f.getFileNameWithoutExtension();
   settings.setValue(key+"_bounds","9000 8800 300 100");
   {
    PluginEditorWindow window(*instance,key,settings);
    window.setAlwaysOnTop(false);
    window.setVisible(true);pumpFor(80);
    auto bounds=window.getBounds();std::cout<<key<<" "<<bounds.toString()<<" visible "<<window.isShowing();
    AudioBuffer<float> block(2,bs);MidiBuffer midi;midi.ensureSize(2048);
    auto* program=(AudioProcessorParameter*)nullptr;
    for(auto* param:instance->getParameters())if(param->getName(64)=="Preset")program=param;
    float pk=0;
    for(int i=0;i<240;i++){
     if(i==50&&program&&instance->getNumPrograms()>1)program->setValueNotifyingHost(1.0f);
     block.clear();midi.clear();if(i==0||i==100)midi.addEvent(MidiMessage::noteOn(1,key.contains("Drum")||key.contains("808")?36:60,0.7f),11);
     instance->processBlock(block,midi);pk=(std::max)(pk,block.getMagnitude(0,bs));if(i%20==0)pumpFor(4);
    }
    pumpFor(125);std::cout<<" peak "<<pk<<" program "<<instance->getCurrentProgram()<<" preset "<<(program?program->getCurrentValueAsText():String())<<std::endl;
    auto hwnd=(HWND)window.getWindowHandle();RECT actual{};GetClientRect(hwnd,&actual);
    bounds.setSize(actual.right,actual.bottom);
    auto image=juce::Image(juce::Image::RGB,bounds.getWidth(),bounds.getHeight(),true);
    auto dc=GetDC(hwnd);auto mem=CreateCompatibleDC(dc);
    auto bmp=CreateCompatibleBitmap(dc,bounds.getWidth(),bounds.getHeight());auto old=SelectObject(mem,bmp);PrintWindow(hwnd,mem,PW_CLIENTONLY|2);
    SelectObject(mem,old);BITMAPINFO info{};info.bmiHeader.biSize=sizeof(BITMAPINFOHEADER);info.bmiHeader.biWidth=bounds.getWidth();info.bmiHeader.biHeight=-bounds.getHeight();info.bmiHeader.biPlanes=1;info.bmiHeader.biBitCount=32;
    std::vector<unsigned> pixels(bounds.getWidth()*bounds.getHeight());GetDIBits(mem,bmp,0,bounds.getHeight(),pixels.data(),&info,DIB_RGB_COLORS);
    for(int y=0;y<bounds.getHeight();y++)for(int x=0;x<bounds.getWidth();x++)image.setPixelAt(x,y,Colour(0xff000000|pixels[y*bounds.getWidth()+x]));
    DeleteObject(bmp);DeleteDC(mem);ReleaseDC(hwnd,dc);
    FileOutputStream out(root.getChildFile("build/views/"+key+".png"));out.setPosition(0);out.truncate();PNGImageFormat().writeImageToStream(image,out);
    window.setVisible(false);
   }
   pumpFor(5);instance->releaseResources();
  }return 0;
 }
 Array<var> tracks,errors;String error;int index=0;
 for(String name:{"AI Bass Synth","AI 808 Machine","AI Lead Synth","AI Pad Synth","AI String Synth","AI Pluck Synth","AI TB303","Virus Synth"}){
  auto* t=new DynamicObject();t->setProperty("plugin_path",vsti.getChildFile(name+".vst3").getFullPathName());t->setProperty("volume",0.12);Array<var> notes;
  int voices=index==3||index==4?3:1;
  for(int i=0;i<128;i++)for(int chord=0;chord<voices;chord++){
   auto* n=new DynamicObject();n->setProperty("start_tick",i*240);n->setProperty("end_tick",i*240+182);n->setProperty("pitch",index==1?(i%2?38:36):40+(index*7+i)%25+chord*4);notes.add(var(n));
  }
  t->setProperty("notes",var(notes));tracks.add(var(t));index++;
 }
 if(!host.configureAudioEngine(var(tracks),var(),1.0f,var(),false,120,480,true,0,1920,false,false,errors,error)||errors.size()){std::cerr<<error<<" "<<JSON::toString(var(errors))<<std::endl;return 4;}
 auto& engine=host.audioEngine;
 auto& track=engine.tracks[0]; MidiBuffer test;
#ifndef ORIGINAL_ENGINE
 if(String(argv[2])=="queue"){
  auto& p=*track.plugin;
  AudioProcessorParameter* target=nullptr;
  for(auto* a:p.getParameters())if(a->getName(128).containsIgnoreCase("cutoff")){target=a;break;}
  if(!target||host.startAudioEngineDirect(0).failed())return 14;
  AudioBuffer<float> output(2,bs);
  std::atomic<bool> done{false};
  std::thread producer([&]{
   for(int k=0;k<20000;++k){
    host.queueAudioEngineTrackParameterUpdate(0,{{target->getName(128),float(k%95),{}}},String(k));
    if(k%50==0)Sleep(1);
   }
   done.store(true);
  });
  int blocks=0;
  auto render=[&]{
   host.audioDeviceIOCallbackWithContext(nullptr,0,output.getArrayOfWritePointers(),2,bs,{});
   ++blocks;
  };
  while(!done.load())render();
  producer.join();
  for(int k=0;k<5;++k)render();
  std::cout<<"updates 20000 blocks "<<blocks<<" signature "<<track.parameterSignature<<" cutoff "<<target->getValue()<<" pending "<<host.pendingAudioEngineTrackParameterUpdates.size()<<std::endl;
  return (track.parameterSignature=="19999"&&host.pendingAudioEngineTrackParameterUpdates.empty()&&std::abs(target->getValue()-float(19999%95)*0.01f)<0.001f)?0:15;
 }
 if(String(argv[2])=="switch"){
  auto& p=*track.plugin;AudioProcessorParameter *program=nullptr,*cutoff=nullptr;
  for(auto* param:p.getParameters()){
   if(param->getName(128)=="Preset")program=param;
   if(param->getName(128).containsIgnoreCase("cutoff")&&!cutoff)cutoff=param;
  }
  if(!program||!cutoff){std::cerr<<"parameters missing";return 10;}
  host.startAudioEngineDirect(0);
  std::atomic<bool> run{true};int nblocks=0,bad=0,over=0;double longest=0;
  std::thread render([&]{
   AudioBuffer<float> buf(2,bs);
   while(run.load()){
    auto t=Time::getMillisecondCounterHiRes();
    host.audioDeviceIOCallbackWithContext(nullptr,0,buf.getArrayOfWritePointers(),2,bs,{});
    double dur=Time::getMillisecondCounterHiRes()-t;longest=(std::max)(longest,dur);
    if(dur>1000.*bs/rate)++over;
    for(int c=0;c<2;c++)for(int i=0;i<bs;i++)if(!std::isfinite(buf.getSample(c,i)))bad++;
    nblocks++;Sleep(1);
   }
  });
  for(int i=0;i<100;i++){
   auto& plug=*engine.tracks[i%8].plugin;
   for(auto* param:plug.getParameters())if(param->getName(128)=="Preset"){
     auto n=plug.getNumPrograms();param->setValueNotifyingHost(float((i/8+1)%n)/(n-1));break;
   }
   pumpFor(12);
  }
  run.store(false);render.join();
  std::cout<<"switches 100 blocks "<<nblocks<<" invalid "<<bad<<" max "<<longest<<" late "<<over<<std::endl;
  host.stopAudioEngineDirect(false);
  auto advance=[&](auto& proc){AudioBuffer<float> b(2,bs);MidiBuffer m;b.clear();proc.processBlock(b,m);pumpFor(20);b.clear();m.clear();proc.processBlock(b,m);pumpFor(20);};
  program->setValueNotifyingHost(1.0f);advance(p);cutoff->setValueNotifyingHost(0.42f);advance(p);
  MemoryBlock bytes;if(!host.captureInstrumentState(0,bytes))return 11;
  auto state=Base64::toBase64(bytes.getData(),bytes.getSize());
  auto* overrides=new DynamicObject();for(auto* a:p.getParameters())overrides->setProperty(a->getName(256),a->getValue()*100.);
  auto copy=host.createPreparedGraphPluginInstance(track.pluginPath,{},var(overrides),error,state);
  if(!copy)return 12;
  advance(*copy);
  int mismatches=0;
  for(int k=0;k<p.getParameters().size();k++)if(std::abs(p.getParameters()[k]->getValue()-copy->getParameters()[k]->getValue())>0.00005){
   std::cout<<"Changed "<<p.getParameters()[k]->getName(128)<<" "<<p.getParameters()[k]->getValue()<<" vs "<<copy->getParameters()[k]->getValue()<<std::endl;mismatches++;}
  std::cout<<"Restored program "<<copy->getCurrentProgram()<<" params "<<p.getParameters().size()<<" cutoff "<<cutoff->getValue()<<" changed "<<mismatches<<std::endl;
  copy->releaseResources();return mismatches||bad?13:0;
 }
#endif
 host.appendAudioEngineNoteEvents(track,test,0,12000,rate,false,false,0,0);
 std::cout<<"notes ";for(auto ev:test)std::cout<<(ev.getMessage().isNoteOn()?"on":"off")<<"@"<<ev.samplePosition<<" ";
 std::cout<<"expectedOff "<<engine.tickToFrame(182,rate)<<std::endl;
 if(host.startAudioEngineDirect(0).failed())return 5;
 std::vector<double> times; int late=0;float pk=0;int bad=0;int64_t expected=0;
 AudioBuffer<float> out(2,bs);double budget=1000.*bs/rate;
 int loops=0;const auto end=engine.tickToFrame(1920,rate);
 for(int i=0;i<rate*6/bs;++i){
  if(i==int(rate*3/bs)){host.queueAudioEngineSeek(750);expected=engine.tickToFrame(750,rate);}
  auto begin=Time::getMillisecondCounterHiRes();
  host.audioDeviceIOCallbackWithContext(nullptr,0,out.getArrayOfWritePointers(),2,bs,{});
  auto dt=Time::getMillisecondCounterHiRes()-begin;
  times.push_back(dt);if(dt>budget)++late;
  expected+=bs;if(expected>=end){expected-=end;loops++;}
  if(engine.positionFrame!=expected)bad++;
  pk=(std::max)(pk,out.getMagnitude(0,bs));
  for(int c=0;c<2;c++)for(int j=0;j<bs;j++)if(!std::isfinite(out.getSample(c,j)))bad++;
 }
 host.stopAudioEngineDirect(true);
 for(int i=0;i<50;i++)host.audioDeviceIOCallbackWithContext(nullptr,0,out.getArrayOfWritePointers(),2,bs,{});
 host.stopAudioEngineDirect(false);host.audioDeviceIOCallbackWithContext(nullptr,0,out.getArrayOfWritePointers(),2,bs,{});
 std::sort(times.begin(),times.end());
 std::cout<<"rate "<<rate<<" bs "<<bs<<" budget "<<budget<<" p50 "<<times[times.size()/2]<<" p95 "<<times[times.size()*95/100]<<" p99 "<<times[times.size()*99/100]<<" max "<<times.back()<<" late "<<late<<"/"<<times.size()<<" loops "<<loops<<" errors "<<bad<<" peak "<<pk<<" stop "<<out.getMagnitude(0,bs)<<std::endl;
 return bad||pk==0?6:0;
}
