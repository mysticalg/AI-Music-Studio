#include <juce_audio_processors/juce_audio_processors.h>
#define NOMINMAX
#include <windows.h>
#include <iostream>
#include <vector>
#include <cmath>
using namespace juce;
void pump(int ms=1){
  auto end=Time::getMillisecondCounterHiRes()+ms;
  do { MSG msg; while(PeekMessage(&msg,nullptr,0,0,PM_REMOVE)){TranslateMessage(&msg);DispatchMessage(&msg);} Sleep(1); } while(Time::getMillisecondCounterHiRes()<end);
}
double rate=48000;
struct Inst {
 String name;
 std::unique_ptr<AudioPluginInstance> x;
 AudioProcessorParameter* p=nullptr;
 AudioBuffer<float> b{2,512};
 MidiBuffer m;
 int count=1,bs=128,lastNote=60;
 void load(File f,AudioPluginFormatManager& fm,int size){
  name=f.getFileNameWithoutExtension();bs=size;
  OwnedArray<PluginDescription> ds;
  fm.getFormat(0)->findAllTypesForFile(ds,f.getFullPathName());
  if(!ds.size()){std::cerr<<"scan failed "<<f.getFullPathName()<<std::endl; exit(2);}
  String err;
  x=fm.createPluginInstance(*ds[0],rate,bs,err);
  if(!x){std::cerr<<err;exit(3);}
  x->disableNonMainBuses();x->setRateAndBufferSizeDetails(rate,bs); x->prepareToPlay(rate,bs);
  m.ensureSize(4096); b.setSize(2,bs);
  for(auto* a:x->getParameters()) if(a->getName(100)=="Preset")p=a;
  count=std::max(1,x->getNumPrograms());
  std::cerr<<name<<" "<<count<<" programs "<<x->getNumPrograms()<<std::endl;
 }
 void block(int n=-1,int offset=0){
  b.clear();m.clear();
  if(n>=0)lastNote=n;
  if(n>=0)m.addEvent(MidiMessage::noteOn(1,n,0.78f),offset);
  if(n==-2)m.addEvent(MidiMessage::noteOff(1,lastNote),offset);
  x->processBlock(b,m);
 }
 void set(int i){ if(p&&count>1){p->beginChangeGesture();p->setValueNotifyingHost(float(i)/(count-1));p->endChangeGesture();} block();pump(3);block();pump(); }
 std::vector<float> params(){std::vector<float> r;for(auto* a:x->getParameters())r.push_back(a->getValue());return r;}
 int diff(const std::vector<float>& v){int d=0;auto cur=params();for(int i=0;i<(int)v.size();++i)if(std::abs(cur[i]-v[i])>0.00005f){if(!d)std::cerr<<" diff "<<x->getParameters()[i]->getName(70)<<" "<<cur[i]<<" vs "<<v[i]<<std::endl; ++d;}return d;}
 ~Inst(){if(x)x->releaseResources();}
};
int main(int argc,char** argv){
 if(argc<2||(argc>2&&String(argv[2])=="bench"&&argc<5))return 1;
 ScopedJuceInitialiser_GUI init; AudioPluginFormatManager fm;fm.addFormat(std::make_unique<VST3PluginFormat>());
 auto dir=File::getCurrentWorkingDirectory().getChildFile(argv[1]);auto files=dir.findChildFiles(File::findDirectories,false,"*.vst3");files.sort();
 if(argc>2&&String(argv[2])=="bench"){
  if(argc>5)rate=atof(argv[5]);int bs=atoi(argv[3]),num=atoi(argv[4]);std::vector<std::unique_ptr<Inst>> rack;
  for(String name:{"AI Bass Synth","AI 808 Machine","AI Lead Synth","AI Pad Synth","AI String Synth","AI Pluck Synth","AI TB303","Virus Synth","AI Organ","AI Flute","AI Piano","AI Violin"}){
   auto a=std::make_unique<Inst>(); a->load(dir.getChildFile(name+".vst3"),fm,bs);rack.push_back(std::move(a));if(rack.size()==num)break;
  }
  std::vector<double> dt;int late=0;float pk=0;double budget=1000.*bs/rate;
  for(int i=-4800/bs;i<240000/bs;++i){
   int pos=std::abs(i)*bs%24000;
   auto t=Time::getMillisecondCounterHiRes();int k=0;
   for(auto& a:rack){a->block(pos<bs?(k==1?36:48+(k*7)%24):pos>=18000&&pos<18000+bs?-2:-1);++k;}
   auto d=Time::getMillisecondCounterHiRes()-t;
   if(i>=0){dt.push_back(d);if(d>budget)++late;}
   for(auto& a:rack)pk=std::max(pk,a->b.getMagnitude(0,bs));
  }
  std::sort(dt.begin(),dt.end());std::cout<<"rate "<<rate<<" rack "<<num<<" block "<<bs<<" budget "<<budget<<" p50 "<<dt[dt.size()/2]<<" p95 "<<dt[dt.size()*95/100]<<" p99 "<<dt[dt.size()*99/100]<<" max "<<dt.back()<<" late "<<late<<"/"<<dt.size()<<" peak "<<pk<<std::endl;return 0;
 }
 for(auto f:files){
  if(argc>2&&!f.getFileName().containsIgnoreCase(argv[2]))continue;
  Inst a;a.load(f,fm,128);
  auto n=a.count;
  int note=a.name.contains("Drum")||a.name.contains("808")||a.name.contains("Bass")?36:64;
  if(a.name.contains("VEC1")){ for(int pad=36;pad<=58;pad++){a.x->reset();a.block(pad);float peak=0;for(int j=0;j<375;j++){peak=std::max(peak,a.b.getMagnitude(0,128));a.block();}std::cout<<"pad\t"<<pad<<"\t"<<peak<<std::endl;}} a.block();pump();auto initial=a.params();
  std::vector<std::vector<float>> ref;
  for(int i=0;i<n;i++){
   a.set(i);auto label=a.p?a.p->getCurrentValueAsText():String("Default");
   ref.push_back(a.params());
   if (n>1 && a.x->getCurrentProgram()!=i) std::cout<<"mismatch\t"<<a.name<<"\t"<<i<<"\t"<<a.x->getCurrentProgram()<<std::endl;
   a.x->reset(); a.block(-2); float peak=0;double energy=0;int bad=0,first=-1;
   for(int j=0;j<225;j++){a.block(j==0?note:j==171?-2:-1,j==0?57:0);
    for(int c=0;c<2;c++)for(int s=0;s<128;s++){auto v=a.b.getSample(c,s);if(!std::isfinite(v))bad++;else{peak=std::max(peak,std::abs(v));energy+=v*v;if(first<0&&std::abs(v)>1e-6)first=j*128+s;}}}
   std::cout<<"render\t"<<a.name<<"\t"<<i<<"\t"<<label<<"\t"<<peak<<"\t"<<sqrt(energy/57600)<<"\t"<<bad<<"\t"<<first<<std::endl;
  }
  MemoryBlock state;a.x->getStateInformation(state);auto saved=a.params();
  int wrong=0;for(int i=n-1;i>=0;--i){a.set(i);if(a.diff(ref[i]))++wrong;}
  int initDiff=a.diff(initial);a.x->setStateInformation(state.getData(),(int)state.getSize());a.block();pump(12);a.block();
  std::cout<<"recall\t"<<a.name<<"\t"<<n<<"\t"<<wrong<<"\t"<<initDiff<<"\t"<<a.diff(saved)<<std::endl;
 }
}
