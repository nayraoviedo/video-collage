"""Uso: python generar_musica.py BPM INICIO_DEL_PRIMER_GOLPE SALIDA.wav [N_GOLPES]
Canción sintética: bombo en el 1 y 3, caja en 2 y 4, hi-hat en corcheas, bajo y acordes.
Tiene una intro tranquila y una parte intensa. Guarda los tiempos reales de los beats."""
import numpy as np, wave, sys, json
bpm, offset, out = float(sys.argv[1]), float(sys.argv[2]), sys.argv[3]
SR=44100; P=60/bpm; nb=int(sys.argv[4]) if len(sys.argv)>4 else 96
dur=offset+nb*P+1; x=np.zeros(int(dur*SR)); rng=np.random.default_rng(0)
def add(t, sig):
    i=int(t*SR); x[i:i+len(sig)]+=sig[:len(x)-i]
tt=lambda d: np.arange(int(d*SR))/SR
kick=np.sin(2*np.pi*(50+80*np.exp(-tt(0.25)*30))*tt(0.25))*np.exp(-tt(0.25)*12)
snare=rng.normal(0,1,len(tt(0.18)))*np.exp(-tt(0.18)*25)*0.5
hat=rng.normal(0,1,len(tt(0.05)))*np.exp(-tt(0.05)*80)*0.15
beats=[]
for k in range(nb):
    t=offset+k*P; beats.append(t); intense = 32<=k<72
    if k%4==0 or (intense and k%4==2): add(t,kick)
    if k%4 in (1,3): add(t,snare*(1 if intense else 0.4))
    if intense or k%2==0: add(t,hat); add(t+P/2,hat*0.6)
    add(t, 0.08*np.sin(2*np.pi*55*tt(P))*np.exp(-tt(P)*3))
pad=0.05*np.sin(2*np.pi*220*np.arange(len(x))/SR)*(0.5+0.5*np.sin(2*np.pi*0.1*np.arange(len(x))/SR))
x=x+pad; x=x/np.abs(x).max()*0.8
with wave.open(out,"wb") as w: w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR); w.writeframes((x*32767).astype(np.int16).tobytes())
json.dump(beats, open(out+".json","w"))
