"""Genera 3 'vlogs' sintéticos: imagen por escenas + audio tipo voz con pausas,
y un JSON con las frases (lo que Whisper devolvería) para probar sin descargar modelos.

Uso: python generar_vlogs.py CARPETA [--largo]
  --largo: ~45-60 s por video (necesario para probar la voz en off del modo un solo creador)"""
import json, subprocess, numpy as np, wave, sys, os
out = sys.argv[1]
LARGO = "--largo" in sys.argv
os.makedirs(out, exist_ok=True)
rng = np.random.default_rng(1)
SR = 16000
TOPICS = {
 "comida": ["probamos la comida del mercado", "esta salteña está buenísima", "el mercado tiene mucha comida rica",
            "la comida aquí es barata y deliciosa", "pedimos otra salteña en el mercado"],
 "playa": ["llegamos a la playa por fin", "el agua de la playa está helada", "mira el atardecer en la playa",
           "la arena de esta playa es blanca", "nos metimos al mar en la playa"],
 "hotel": ["este es el cuarto del hotel", "el hotel tiene una piscina enorme", "la cama del hotel es comodísima",
           "en el hotel nos dieron desayuno", "salimos del hotel temprano"],
}
plan = {  # por video: lista de (tema, color de fondo de la escena)
 "vlog1": [("hotel","0x806040"),("comida","0xc08030"),("playa","0x3080c0"),("comida","0xb07020")],
 "vlog2": [("playa","0x2070d0"),("hotel","0x705030"),("comida","0xd09040"),("playa","0x4090c0")],
 "vlog3": [("comida","0xc07020"),("playa","0x3070b0"),("hotel","0x806050")],
}
def syllable(d):
    n = int(SR*d); t = np.arange(n)/SR
    f0 = rng.uniform(110, 220)
    s = sum(np.sin(2*np.pi*f0*k*t)/k for k in range(1,6))
    env = np.sin(np.pi*np.linspace(0,1,n))**0.6
    return 0.3*s*env
if LARGO:
    plan["vlog1"] = [("playa", "0x3888c8"), ("hotel", "0x806848")] + plan["vlog1"]
    plan["vlog2"] = [("comida", "0xc88838"), ("hotel", "0x785838")] + plan["vlog2"]
for name, scenes in plan.items():
    audio, segs, t = [], [], 0.0
    scene_bounds = []
    for topic, color in scenes:
        st = t
        for sent in rng.choice(TOPICS[topic], 4 if LARGO else 2, replace=False):
            words = sent.split(); wl = []
            for w in words:
                d = 0.12*max(1, len(w)//3) + 0.05
                ws = t
                for _ in range(max(1, len(w)//3)):
                    audio.append(syllable(0.12)); t += 0.12
                audio.append(np.zeros(int(SR*0.05))); t += 0.05
                wl.append([round(ws,3), round(t-0.05,3), " "+w])
            segs.append({"start": wl[0][0], "end": wl[-1][1], "text": sent.capitalize()+".", "words": wl})
            p = rng.uniform(0.5, 0.9); audio.append(np.zeros(int(SR*p))*0 + rng.normal(0,0.003,int(SR*p))); t += p
        scene_bounds.append((st, t, color))
    a = np.concatenate(audio); a = (a/np.abs(a).max()*0.6*32767).astype(np.int16)
    wav = f"{out}/{name}.wav"
    with wave.open(wav,"wb") as w: w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR); w.writeframes(a.tobytes())
    # video: un color + texto por escena (para ver qué escena es)
    ins, fl = [], ""
    for i,(a0,b0,color) in enumerate(scene_bounds):
        ins += ["-f","lavfi","-t",f"{b0-a0:.3f}","-i",f"color=c={color}:s=640x360:r=25"]
        fl += f"[{i}:v]"
    n = len(scene_bounds)
    subprocess.run(["ffmpeg","-y","-loglevel","error",*ins,"-i",wav,"-filter_complex",f"{fl}concat=n={n}:v=1:a=0,noise=alls=12:allf=t[v]",
                    "-map","[v]","-map",f"{n}:a","-c:v","libx264","-preset","ultrafast","-c:a","aac","-shortest",f"{out}/{name}.mp4"],check=True)
    os.remove(wav)
    json.dump(segs, open(f"{out}/{name}.json","w"), ensure_ascii=False)
    print(name, round(t,1), "s", len(segs), "frases")
