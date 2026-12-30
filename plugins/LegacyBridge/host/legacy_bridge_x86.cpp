// Local offline instrument probe. GPL-2.0-or-later, using LMMS VeSTige ABI header.
#define NOMINMAX
#include <windows.h>
#include <objbase.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>
#include "aeffectx.h"
#include "LegacyBridgeProtocol.h"
#include "LegacyInstrumentProtocol.h"

static VstTimeInfo timeInfo{};
static int rate=48000, block=512;
static std::string pluginDir;
static void pump() { MSG m; while(PeekMessage(&m,nullptr,0,0,PM_REMOVE)){TranslateMessage(&m); DispatchMessage(&m);} }
static intptr_t VST_CALL_CONV host(AEffect*,int32_t op,int32_t, intptr_t,void* p,float) {
    switch(op){
    case audioMasterVersion:return 2400;
    case audioMasterGetSampleRate:return rate;
    case audioMasterGetBlockSize:return block;
    case audioMasterGetTime:return reinterpret_cast<intptr_t>(&timeInfo);
    case audioMasterGetCurrentProcessLevel:return 4;
    case audioMasterGetAutomationState:return 1;
    case audioMasterGetLanguage:return kVstLangEnglish;
    case audioMasterGetDirectory:return reinterpret_cast<intptr_t>(pluginDir.c_str());
    case audioMasterGetVendorString:if(p)strcpy_s((char*)p,64,"Mutagen Recovery");return 1;
    case audioMasterGetProductString:if(p)strcpy_s((char*)p,64,"Offline Instrument Probe");return 1;
    case audioMasterGetVendorVersion:return 1;
    case audioMasterCanDo:if(p && (!strcmp((char*)p,"sendVstEvents") || !strcmp((char*)p,"sendVstMidiEvent") || !strcmp((char*)p,"sendVstTimeInfo") || !strcmp((char*)p,"sizeWindow")))return 1;return 0;
    case audioMasterIdle:pump();return 0;
    case audioMasterIOChanged:case audioMasterNeedIdle:case audioMasterUpdateDisplay:return 1;
    default:return 0;
    }
}
static std::string narrow(const std::wstring& w){int n=WideCharToMultiByte(CP_UTF8,0,w.data(),(int)w.size(),nullptr,0,nullptr,nullptr);std::string s(n,0);WideCharToMultiByte(CP_UTF8,0,w.data(),(int)w.size(),s.data(),n,nullptr,nullptr);return s;}
static std::string quoted(const std::string& s){std::string o="\"";for(auto c:s){if(c=='\\'||c=='\"')o+='\\';if((unsigned char)c>=32)o+=c;}return o+'\"';}
template<class T> static void write(std::ofstream& f,T n){f.write((char*)&n,sizeof(n));}
static void wav(const std::wstring& path,const std::vector<float>& a,int channels){std::ofstream f(path,std::ios::binary);if(!f)throw std::runtime_error("cannot write output");uint32_t bytes=(uint32_t)(a.size()*4);f.write("RIFF",4);write<uint32_t>(f,36+bytes);f.write("WAVEfmt ",8);write<uint32_t>(f,16);write<uint16_t>(f,3);write<uint16_t>(f,(uint16_t)channels);write<uint32_t>(f,rate);write<uint32_t>(f,rate*channels*4);write<uint16_t>(f,channels*4);write<uint16_t>(f,32);f.write("data",4);write<uint32_t>(f,bytes);f.write((char*)a.data(),bytes);}
struct Note{double sec=0;int channel=0,key=60,vel=100;double gate=2;};
struct Event{long long frame;int status,key,vel;};
int wmain(int argc,wchar_t** argv){
  std::wstring dll,out,state,eventsFile,dump,input,bank,server;int key=60,vel=100,program=-1,channel=0,chunkIndex=1,editorSeconds=0,parentPid=0;double seconds=5,gate=2,bpm=140;bool inspect=false,params=false,secondsSet=false,instrument=false;
  for(int i=1;i<argc;++i){std::wstring a=argv[i];auto arg=[&](){if(++i>=argc)throw std::runtime_error("missing value");return std::wstring(argv[i]);};
    if(a==L"--plugin")dll=arg();else if(a==L"--server")server=arg();else if(a==L"--instrument")instrument=true;else if(a==L"--parent-pid")parentPid=std::stoi(arg());else if(a==L"--out")out=arg();else if(a==L"--state")state=arg();else if(a==L"--fxb")bank=arg();else if(a==L"--input")input=arg();else if(a==L"--events")eventsFile=arg();else if(a==L"--dump-state")dump=arg();else if(a==L"--note")key=std::stoi(arg());else if(a==L"--velocity")vel=std::stoi(arg());else if(a==L"--channel")channel=std::stoi(arg());else if(a==L"--program")program=std::stoi(arg());else if(a==L"--chunk-index")chunkIndex=std::stoi(arg());else if(a==L"--seconds"){seconds=std::stod(arg());secondsSet=true;}else if(a==L"--gate")gate=std::stod(arg());else if(a==L"--rate")rate=std::stoi(arg());else if(a==L"--bpm")bpm=std::stod(arg());else if(a==L"--editor-seconds")editorSeconds=std::stoi(arg());else if(a==L"--inspect")inspect=true;else if(a==L"--params")params=true;else {std::wcerr<<L"unknown option "<<a<<L"\n";return 2;}}
  if(dll.empty()){std::cerr<<"--plugin DLL [--inspect] [--state CHUNK --chunk-index 1] [--out WAV --note 60 --gate 2 --seconds 5] [--events CSV]\n";return 2;}
  LegacyBridgeBlock* bridge=nullptr;HANDLE mapping=nullptr,requestEvent=nullptr,responseEvent=nullptr;
  try{
  if(!server.empty()){
    auto base=L"Local\\MutagenLegacy_"+server;mapping=OpenFileMappingW(FILE_MAP_ALL_ACCESS,FALSE,(base+L"_memory").c_str());requestEvent=OpenEventW(SYNCHRONIZE|EVENT_MODIFY_STATE,FALSE,(base+L"_request").c_str());responseEvent=OpenEventW(SYNCHRONIZE|EVENT_MODIFY_STATE,FALSE,(base+L"_response").c_str());
    if(!mapping||!requestEvent||!responseEvent)throw std::runtime_error("cannot open bridge IPC objects");bridge=(LegacyBridgeBlock*)MapViewOfFile(mapping,FILE_MAP_ALL_ACCESS,0,0,instrument?sizeof(LegacyInstrumentBlock):sizeof(LegacyBridgeBlock));if(!bridge)throw std::runtime_error("cannot map bridge memory");
    if(bridge->magic!=0x4d4c4231||bridge->version!=(instrument?2u:1u)||bridge->maxFrames!=4096||bridge->sampleRate!=(uint32_t)rate)throw std::runtime_error("bridge protocol mismatch");block=4096;
  }
  CoInitializeEx(nullptr,COINIT_APARTMENTTHREADED); auto slash=dll.find_last_of(L"/\\");pluginDir=narrow(dll.substr(0,slash));SetDllDirectoryW(dll.substr(0,slash).c_str());
  timeInfo.sampleRate=rate;timeInfo.tempo=bpm;timeInfo.timeSigNumerator=4;timeInfo.timeSigDenominator=4;timeInfo.flags=kVstPpqPosValid|kVstTempoValid|kVstTimeSigValid|kVstTransportPlaying;
  std::cerr<<"Loading "<<narrow(dll)<<std::endl;
  HMODULE lib=LoadLibraryW(dll.c_str());if(!lib)throw std::runtime_error("LoadLibrary error "+std::to_string(GetLastError()));
  using Entry=AEffect* (VST_CALL_CONV*)(audioMasterCallback);Entry entry=(Entry)GetProcAddress(lib,"VSTPluginMain");if(!entry)entry=(Entry)GetProcAddress(lib,"main");if(!entry)throw std::runtime_error("no VST entry point");
  AEffect* e=entry(host);if(!e||e->magic!=kEffectMagic)throw std::runtime_error("invalid plugin");
  auto dispatch=[&](int op,int index=0,intptr_t value=0,void* p=nullptr,float opt=0.f){return e->dispatcher(e,op,index,value,p,opt);};
  dispatch(effOpen);dispatch(effSetSampleRate,0,0,nullptr,(float)rate);dispatch(effSetBlockSize,0,block);if(program>=0)dispatch(effSetProgram,0,program);
  char name[256]{},vendor[256]{},prog[256]{};dispatch(effGetEffectName,0,0,name);dispatch(effGetVendorString,0,0,vendor);
  std::cerr<<"Opened "<<name<<" outputs="<<e->numOutputs<<" parameters="<<e->numParams<<" uid="<<e->uniqueID<<std::endl;
  std::vector<char> stateData;if(!state.empty()){std::ifstream f(state,std::ios::binary);if(!f)throw std::runtime_error("cannot read state");stateData.assign(std::istreambuf_iterator<char>(f),{});auto result=dispatch(effSetChunk,chunkIndex,(intptr_t)stateData.size(),stateData.data());std::cerr<<"SetChunk index="<<chunkIndex<<" bytes="<<stateData.size()<<" result="<<result<<std::endl;}
  std::vector<float> restoredParameters;std::string restoredProgramName;
  if(!bank.empty()){
    std::ifstream f(bank,std::ios::binary);std::vector<unsigned char> b(std::istreambuf_iterator<char>(f),{});
    auto u32=[&](size_t i){if(i+4>b.size())throw std::runtime_error("truncated FXB");return uint32_t(b[i])<<24|uint32_t(b[i+1])<<16|uint32_t(b[i+2])<<8|b[i+3];};
    if(b.size()<28||u32(0)!=0x43636e4b||u32(16)!=(uint32_t)e->uniqueID||u32(4)+8!=b.size())throw std::runtime_error("FXB bank header or plugin ID mismatch");
    const auto bankTag=u32(8);
    if(bankTag==0x46424368||bankTag==0x46504368){
      const size_t countAt=bankTag==0x46424368?156:56;const size_t payload=countAt+4;const uint32_t count=u32(countAt);if(payload+count!=b.size())throw std::runtime_error("FXB/FXP chunk length mismatch");
      chunkIndex=bankTag==0x46424368?0:1;stateData.assign((char*)b.data()+payload,(char*)b.data()+payload+count);auto result=dispatch(effSetChunk,chunkIndex,count,stateData.data());std::cerr<<"Restored chunk bank index="<<chunkIndex<<" bytes="<<count<<" result="<<result<<std::endl;
    }else if(bankTag==0x4678426b){
    if(b.size()<156)throw std::runtime_error("truncated parameter FXB");
    int current=(int)u32(28),programs=(int)u32(24);size_t pos=156;
    if(current<0||current>=programs)throw std::runtime_error("invalid FXB current program");
    for(int i=0;i<programs;++i){if(u32(pos)!=0x43636e4b||u32(pos+8)!=0x4678436b)throw std::runtime_error("FXB program not parameter-based");uint32_t n=u32(pos+24);if(n!=(uint32_t)e->numParams)throw std::runtime_error("FXB parameter count mismatch");if(i==current){dispatch(effSetProgram,0,0);for(uint32_t j=0;j<n;++j){uint32_t bits=u32(pos+56+j*4);float v;memcpy(&v,&bits,4);if(!std::isfinite(v)||v<0||v>1)throw std::runtime_error("invalid FXB parameter");e->setParameter(e,(int)j,v);restoredParameters.push_back(v);}char pn[29]{};memcpy(pn,b.data()+pos+28,28);dispatch(effSetProgramName,0,0,pn);restoredProgramName=pn;std::cerr<<"Restored FXB program "<<current<<" "<<pn<<" params="<<n<<std::endl;break;}pos+=u32(pos+4)+8;}
    }else throw std::runtime_error("unsupported FXB/FXP state type");
  }
  pump();Sleep(100);pump();dispatch(effGetProgramName,0,0,prog);
  if(bridge){
    if(!instrument&&(e->numInputs!=2||e->numOutputs!=2))throw std::runtime_error("bridge supports stereo effects only");
    if(instrument&&(e->numInputs!=0||e->numOutputs<1||e->numOutputs>32))throw std::runtime_error("instrument bridge supports zero-input synths with up to 32 outputs");
    HANDLE parent=parentPid>0?OpenProcess(SYNCHRONIZE,FALSE,(DWORD)parentPid):nullptr;if(parentPid>0&&!parent)throw std::runtime_error("cannot monitor bridge parent");
    float* in[2]={bridge->input[0],bridge->input[1]};std::vector<std::vector<float>> instrumentOutput(instrument?e->numOutputs:0,std::vector<float>(4096));std::vector<float*> outputPointers;for(auto& c:instrumentOutput)outputPointers.push_back(c.data());
    float* effectOutputs[2]={bridge->output[0],bridge->output[1]};float** outs=instrument?outputPointers.data():effectOutputs;
    auto ib=instrument?reinterpret_cast<LegacyInstrumentBlock*>(bridge):nullptr;
    if(ib){ib->parameterCount=(uint32_t)std::min(256,std::max(0,e->numParams));for(uint32_t i=0;i<256;++i){float v=i<ib->parameterCount?e->getParameter(e,(int)i):0.f;ib->parametersInitial[i]=v;ib->parametersValues[i]=v;ib->parametersDirty[i]=0;}}
    struct InstrumentEvents {int32_t numEvents;intptr_t reserved;VstEvent* events[2048];} instrumentEvents{};std::vector<VstMidiEvent> instrumentMidi(2048);
    dispatch(effMainsChanged,0,1);dispatch(71);bridge->inputs=(uint32_t)e->numInputs;bridge->outputs=(uint32_t)e->numOutputs;memcpy(&bridge->latencySamples,e->empty3,4);bridge->status=1;strncpy_s(bridge->message,name,_TRUNCATE);MemoryBarrier();SetEvent(responseEvent);
    HANDLE waits[2]={requestEvent,parent};bool done=false;
    while(!done){
      auto wait=WaitForMultipleObjects(parent?2:1,waits,FALSE,500);pump();if(wait==WAIT_TIMEOUT)continue;if(parent&&wait==WAIT_OBJECT_0+1)break;if(wait!=WAIT_OBJECT_0)throw std::runtime_error("bridge wait failed");
      MemoryBarrier();auto command=bridge->command;
      if(command==2){done=true;bridge->status=3;bridge->processedSequence=bridge->sequence;MemoryBarrier();SetEvent(responseEvent);continue;}
      if(command==3){
        throw std::runtime_error("This legacy effect requires restarting its helper for a clean DSP reset.");}
      if(command!=1||bridge->frames<1||bridge->frames>4096)throw std::runtime_error("invalid bridge process request");
      int n=(int)bridge->frames;for(int c=0;c<e->numOutputs;++c)std::fill(outs[c],outs[c]+n,0.f);
      if(ib){
        for(uint32_t i=0;i<ib->parameterCount;++i)if(ib->parametersDirty[i]){float v=ib->parametersValues[i];if(!std::isfinite(v)||v<0||v>1)throw std::runtime_error("invalid normalized instrument parameter");e->setParameter(e,(int)i,v);ib->parametersDirty[i]=0;}
        if(ib->midiCount>2048)throw std::runtime_error("instrument MIDI count exceeds bound");instrumentEvents.numEvents=(int32_t)ib->midiCount;
        for(uint32_t i=0;i<ib->midiCount;++i){auto& source=ib->midi[i];if(source.deltaFrames<0||source.deltaFrames>=n)throw std::runtime_error("invalid MIDI sample offset");auto& m=instrumentMidi[i];m={};m.type=kVstMidiType;m.byteSize=sizeof(m);m.deltaFrames=source.deltaFrames;memcpy(m.midiData,source.data,4);instrumentEvents.events[i]=(VstEvent*)&m;}
        if(instrumentEvents.numEvents)dispatch(effProcessEvents,0,0,&instrumentEvents);
      }
      timeInfo.samplePos=(double)bridge->framePosition;timeInfo.tempo=std::isfinite(bridge->bpm)&&bridge->bpm>0?bridge->bpm:140;timeInfo.ppqPos=timeInfo.samplePos/rate*timeInfo.tempo/60;timeInfo.barStartPos=floor(timeInfo.ppqPos/4)*4;
      if(e->processReplacing)e->processReplacing(e,in,outs,n);else e->process(e,in,outs,n);
      if(ib){for(int c=0;c<2;++c)std::fill(bridge->output[c],bridge->output[c]+n,0.f);for(int c=0;c<e->numOutputs;++c){float gain=ib->outputPairGains[c/2];if(!std::isfinite(gain)||gain<0||gain>128)throw std::runtime_error("invalid instrument output gain");for(int i=0;i<n;++i)bridge->output[c%2][i]+=outs[c][i]*gain;}outs=effectOutputs;}
      for(int c=0;c<2;++c)for(int i=0;i<n;++i)if(!std::isfinite(outs[c][i]))throw std::runtime_error("effect produced invalid sample");
      if(ib)outs=outputPointers.data();
      bridge->status=1;bridge->processedSequence=bridge->sequence;MemoryBarrier();SetEvent(responseEvent);
    }
    dispatch(72);dispatch(effMainsChanged,0,0);dispatch(effClose);FreeLibrary(lib);if(parent)CloseHandle(parent);if(!done){bridge->status=3;MemoryBarrier();SetEvent(responseEvent);}UnmapViewOfFile(bridge);bridge=nullptr;CloseHandle(mapping);CloseHandle(requestEvent);CloseHandle(responseEvent);CoUninitialize();return 0;
  }
  if(editorSeconds>0){
    HWND editor=CreateWindowExW(0,L"STATIC",L"Mutagen Isolated Plugin Inspector",WS_OVERLAPPEDWINDOW,100,100,1100,900,nullptr,nullptr,GetModuleHandle(nullptr),nullptr);
    dispatch(effEditOpen,0,0,editor);void* rect=nullptr;dispatch(effEditGetRect,0,0,&rect);if(rect){short* r=(short*)rect;SetWindowPos(editor,nullptr,0,0,r[3]-r[1]+20,r[2]-r[0]+50,SWP_NOMOVE|SWP_NOZORDER|SWP_NOACTIVATE);}std::cerr<<"Hidden editor HWND="<<(uintptr_t)editor<<std::endl;
    for(int i=0;i<editorSeconds*20;++i){pump();dispatch(effEditIdle);Sleep(50);}dispatch(effEditClose);DestroyWindow(editor);
  }
  std::cout<<"{\"name\":"<<quoted(name)<<",\"vendor\":"<<quoted(vendor)<<",\"program\":"<<quoted(prog)<<",\"unique_id\":"<<e->uniqueID<<",\"inputs\":"<<e->numInputs<<",\"outputs\":"<<e->numOutputs<<",\"parameters\":"<<e->numParams<<",\"programs\":"<<e->numPrograms;
  if(params){std::cout<<",\"parameter_values\":[";for(int i=0;i<e->numParams;++i){char pn[256]{},pd[256]{},pl[256]{};dispatch(effGetParamName,i,0,pn);dispatch(effGetParamDisplay,i,0,pd);dispatch(effGetParamLabel,i,0,pl);if(i)std::cout<<',';std::cout<<"{\"index\":"<<i<<",\"name\":"<<quoted(pn)<<",\"value\":"<<e->getParameter(e,i)<<",\"display\":"<<quoted(pd)<<",\"label\":"<<quoted(pl)<<'}';}std::cout<<']';}
  if(!dump.empty()){void* data=nullptr;auto n=dispatch(effGetChunk,chunkIndex,0,&data);if(n>0&&data){std::ofstream f(dump,std::ios::binary);f.write((char*)data,n);std::cerr<<"Dumped chunk "<<n<<std::endl;}}
  if(inspect||out.empty()){std::cout<<"}\n";dispatch(effClose);FreeLibrary(lib);CoUninitialize();return 0;}
  if(e->numOutputs<1||e->numOutputs>128||e->numInputs<0||e->numInputs>128)throw std::runtime_error("invalid channel count");
  std::ifstream inputFile;uint16_t inputChans=0;uint32_t inputDataBytes=0;std::vector<float> inputInterleaved;
  if(!input.empty()){
    inputFile.open(input,std::ios::binary);char id[4];uint32_t sz;inputFile.read(id,4);inputFile.read((char*)&sz,4);inputFile.read(id,4);if(!inputFile||memcmp(id,"WAVE",4))throw std::runtime_error("input must be WAV");uint16_t fmt=0,bits=0;uint32_t inputRate=0;
    while(inputFile.read(id,4)&&inputFile.read((char*)&sz,4)){if(!memcmp(id,"fmt ",4)){std::vector<char> b(sz);inputFile.read(b.data(),sz);if(sz<16)throw std::runtime_error("invalid WAV fmt");memcpy(&fmt,b.data(),2);memcpy(&inputChans,b.data()+2,2);memcpy(&inputRate,b.data()+4,4);memcpy(&bits,b.data()+14,2);}else if(!memcmp(id,"data",4)){inputDataBytes=sz;break;}else inputFile.seekg(sz+(sz&1),std::ios::cur);}
    if(fmt!=3||bits!=32||inputRate!=(uint32_t)rate||inputChans<1||inputChans>128||!inputDataBytes)throw std::runtime_error("input must be float32 WAV at configured rate");inputInterleaved.resize((size_t)block*inputChans);if(!secondsSet)seconds=(double)inputDataBytes/(inputChans*4)/rate;
  }
  std::vector<Note> notes;if(eventsFile.empty()){if(input.empty())notes.push_back({0,channel,key,vel,gate});}else{std::ifstream f(eventsFile);std::string line;while(std::getline(f,line)){if(line.empty()||line[0]=='#')continue;std::replace(line.begin(),line.end(),',',' ');std::istringstream s(line);Note n;if(s>>n.sec>>n.channel>>n.key>>n.vel>>n.gate)notes.push_back(n);}}
  std::vector<Event> events;for(auto n:notes){if(n.sec<0||n.gate<=0||n.key<0||n.key>127||n.channel<0||n.channel>15||n.vel<1||n.vel>127)throw std::runtime_error("invalid MIDI event");events.push_back({(long long)llround(n.sec*rate),0x90+n.channel,n.key,n.vel});events.push_back({(long long)llround((n.sec+n.gate)*rate),0x80+n.channel,n.key,0});}std::stable_sort(events.begin(),events.end(),[](auto a,auto b){return a.frame<b.frame;});
  std::vector<std::vector<float>> inputs(std::max(1,e->numInputs),std::vector<float>(block));std::vector<std::vector<float>> outputs(e->numOutputs,std::vector<float>(block));std::vector<float*> ip,op;for(auto& a:inputs)ip.push_back(a.data());for(auto& a:outputs)op.push_back(a.data());
  auto process=[&](int n){for(auto& a:outputs)std::fill(a.begin(),a.end(),0.f);if(e->processReplacing)e->processReplacing(e,ip.data(),op.data(),n);else e->process(e,ip.data(),op.data(),n);};
  dispatch(effMainsChanged,0,1);dispatch(71); // effStartProcess
  // Process muted warm-up blocks to let sample engines finish normal initialization.
  for(int j=0;j<100;++j){process(block);pump();Sleep(2);}timeInfo.samplePos=0;timeInfo.ppqPos=0;
  long long total=(long long)llround(seconds*rate);if(total<=0||total>rate*3600LL)throw std::runtime_error("invalid duration");
  const int chans=e->numOutputs;std::vector<float> audio((size_t)block*chans);size_t next=0;double peak=0,sum=0;long long invalid=0;
  std::ofstream waveOut(out,std::ios::binary);if(!waveOut)throw std::runtime_error("cannot write output");
  const uint32_t dataBytes=(uint32_t)(total*chans*4);waveOut.write("RIFF",4);write<uint32_t>(waveOut,36+dataBytes);waveOut.write("WAVEfmt ",8);write<uint32_t>(waveOut,16);write<uint16_t>(waveOut,3);write<uint16_t>(waveOut,(uint16_t)chans);write<uint32_t>(waveOut,rate);write<uint32_t>(waveOut,rate*chans*4);write<uint16_t>(waveOut,chans*4);write<uint16_t>(waveOut,32);waveOut.write("data",4);write<uint32_t>(waveOut,dataBytes);
  struct Events {int32_t numEvents;intptr_t reserved;VstEvent* events[4096];} send{};std::vector<VstMidiEvent> midi(4096);
  for(long long frame=0;frame<total;frame+=block){int n=(int)std::min<long long>(block,total-frame);send.numEvents=0;
    if(!input.empty()){std::fill(inputInterleaved.begin(),inputInterleaved.end(),0.f);inputFile.read((char*)inputInterleaved.data(),(std::streamsize)n*inputChans*4);for(int c=0;c<e->numInputs;++c)for(int i=0;i<n;++i)inputs[c][i]=inputInterleaved[(size_t)i*inputChans+std::min<int>(c,inputChans-1)];}
    while(next<events.size()&&events[next].frame<frame+n){auto v=events[next++];if(send.numEvents>=4096)throw std::runtime_error("too many MIDI events");auto& m=midi[send.numEvents];m={};m.type=kVstMidiType;m.byteSize=sizeof(m);m.deltaFrames=(int)std::max<long long>(0,v.frame-frame);m.midiData[0]=(char)v.status;m.midiData[1]=(char)v.key;m.midiData[2]=(char)v.vel;send.events[send.numEvents++]=(VstEvent*)&m;}
    if(send.numEvents)dispatch(effProcessEvents,0,0,&send);timeInfo.samplePos=(double)frame;timeInfo.ppqPos=(double)frame/rate*bpm/60;timeInfo.barStartPos=floor(timeInfo.ppqPos/4)*4;process(n);
    for(int i=0;i<n;++i)for(int c=0;c<chans;++c){float v=outputs[c][i];if(!std::isfinite(v)){++invalid;v=0;}peak=std::max(peak,(double)fabs(v));sum+=(double)v*v;audio[(size_t)i*chans+c]=v;}
    waveOut.write((char*)audio.data(),(std::streamsize)n*chans*4);
    if((frame/block)%64==0)pump();
  }
  dispatch(72);dispatch(effMainsChanged,0,0);waveOut.close();std::cout<<",\"frames\":"<<total<<",\"rate\":"<<rate<<",\"channels\":"<<chans<<",\"peak\":"<<peak<<",\"rms\":"<<sqrt(sum/(total*chans))<<",\"invalid_samples\":"<<invalid<<"}\n";std::cout.flush();dispatch(effClose);FreeLibrary(lib);CoUninitialize();return invalid?6:0;
  }catch(const std::exception& e){std::cerr<<"ERROR "<<e.what()<<std::endl;if(bridge){strncpy_s(bridge->message,e.what(),_TRUNCATE);bridge->status=2;MemoryBarrier();if(responseEvent)SetEvent(responseEvent);}return 3;}
}
