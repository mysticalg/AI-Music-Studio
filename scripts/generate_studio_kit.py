"""Recreate the 23 synthesized one-shots and loops. Requires numpy, scipy and soundfile."""
from pathlib import Path
import numpy as np,soundfile as sf,re
from scipy.signal import butter,sosfilt
import sys
s=Path("plugins/AdvancedVSTi/Source/PluginProcessor.cpp").read_text()
def folders(v):return re.findall(r'"([^"]*)"',s.split('> '+v+' {')[1].split('};')[0])
names=folders('vecPadFolderOrder');dirs=folders('vecPadSubfolderNames');assert len(names)==len(dirs)==23
root=Path(sys.argv[1]) if len(sys.argv)>1 else Path('distribution/StudioKit')
sr=44100;rng=np.random.default_rng(472)
t=np.arange(int(sr*2.2))/sr
def wave(f):return np.sin(2*np.pi*np.cumsum(np.broadcast_to(f,t.shape))/sr)
def noise(hz):
 return sosfilt(butter(2,hz,'highpass',fs=sr,output='sos'),rng.normal(size=len(t)))
def env(x):return np.exp(-t/x)
def shift(y,u):return np.roll(y,round(u*sr))
def drum(i):
 tone=wave(49+126*env(.022)+417*env(.003));kick=tone*env(.118)+.33*noise(5200)*env(.003)
 snare=.6*noise(1250)*env(.078)+.9*wave(185+83*env(.014))*env(.063)
 hat=noise(7300);clap=noise(900)*env(.014)
 if i<2:return wave((48+i*5)+136*env(.02)+285*env(.003))*env(.102+i*.037)+.28*noise(3400)*env(.004)
 if i<4:return snare+.37*wave(312+i*8)*env(.04)
 if i<6:return clap+shift(clap,.009)+shift(clap,.017)+.39*noise(1100)*env(.102)
 if i==6:return hat*env(.023)
 if i==7:return hat*env(.14)
 if i==8:return (.22*hat+.13*wave(3150)+.1*wave(4843))*env(.232)
 if i==9:return (noise(3600)+.37*hat)*env(.385)
 if i==10:return (hat*env(.17))[::-1].copy()[sr:]
 if i==11:return wave(350+220*env(.013))*env(.09)
 if i==12:return wave(100+1700*(1-env(.44)))*env(.41)+noise(3200)*.22*env(.55)
 if i in (13,14,18):
  y=sum(shift(hat*env(.021),j/8)*.19 for j in range(16))
  for j in ([0,3,6,9,10,12,13,14,15]if i==13 else [0,4,10,12]if i==14 else [0,4,8,12]):
   y+=shift((snare if i==13 or i==14 and j%8==4 else kick),j/8)
  return y
 if i in (15,16,17):return np.tanh((wave(55+39*env(.052))+.46*wave(110)+.29*wave(165))*1.8)*env([.12,.59,.19][i-15])
 if i==19:return sum(wave(k)*env(.27) for k in [220,261.63,329.63,392])
 if i==20:return (wave(440)+.19*wave(880+67*env(.072)))*env(.18)
 if i==21:return wave(1800*env(.08)+230)*env(.21)
 return noise(800)*(.06+.94*env(.14))*(.55+.45*wave(11))*env(.48)
for i,(name,sub) in enumerate(zip(names,dirs)):
 folder=root/name/(sub or 'Mutagen');folder.mkdir(exist_ok=True,parents=True)
 x=drum(i);x=x[:min(len(x),np.flatnonzero(abs(x)>1e-4)[-1]+500)];x[-250:]*=np.linspace(1,0,250)
 sf.write(folder/f'Studio {i+1:02}.wav',.81*x/max(abs(x)),sr,'PCM_24')
print('kit',len(list(root.rglob('*.wav'))))
