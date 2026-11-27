"""Prueba de punta a punta con datos sintéticos (no necesita internet ni modelos).

    python tests/prueba_completa.py            # todo (~2-4 min)
    python tests/prueba_completa.py --rapida   # sin exportaciones pesadas

Genera videos, vlogs con "voz" y canciones con tiempos conocidos, y comprueba
con números cada parte: cortes de escena, pausas, historia, modo un solo
creador, color, ritmo y exportación. Termina con código 1 si algo falla.
La transcripción de Whisper se simula con los JSON que crea generar_vlogs.py.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile

import cv2
import numpy as np

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(AQUI))

from collage import transcribe  # noqa: E402

# Whisper simulado: devuelve las frases guardadas junto al video
transcribe.transcribe = lambda path, *a, **k: json.load(open(os.path.splitext(path)[0] + ".json"))
transcribe.available = lambda: True

from collage.audio import analyze_audio  # noqa: E402
from collage.beats import analyze_music, fit_clips  # noqa: E402
from collage.pipeline import AnalysisOptions, analyze, make_story  # noqa: E402
from collage.render import ffmpeg_exe, render  # noqa: E402
from collage.scenes import detect_scenes  # noqa: E402
from collage.story import Clip  # noqa: E402

RAPIDA = "--rapida" in sys.argv
FALLAS: list[str] = []


def check(nombre: str, ok: bool, detalle: str = "") -> None:
    print(f"  [{'OK ' if ok else 'MAL'}] {nombre}" + (f" — {detalle}" if detalle else ""))
    if not ok:
        FALLAS.append(nombre)


def ff(*args):
    subprocess.run([ffmpeg_exe(), "-y", "-loglevel", "error", *args], check=True)


def video_colores(path: str, fuentes: list[str], seg: float = 3.0):
    ins, fl = [], ""
    for i, src in enumerate(fuentes):
        ins += ["-f", "lavfi", "-t", str(seg), "-i", f"{src},scale=640:360,fps=25,format=yuv420p"]
        fl += f"[{i}:v]"
    ff(*ins, "-filter_complex", f"{fl}concat=n={len(fuentes)}:v=1:a=0[v]", "-map", "[v]",
       "-c:v", "libx264", "-preset", "ultrafast", path)


def cortes_por_fotograma(path: str, fps: float) -> list[float]:
    cap = cv2.VideoCapture(path)
    prev, out, i = None, [], 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        h = cv2.calcHist([cv2.cvtColor(cv2.resize(f, (64, 36)), cv2.COLOR_BGR2HSV)], [0, 1, 2], None,
                         [16, 8, 8], [0, 180, 0, 256, 0, 256])
        cv2.normalize(h, h)
        if prev is not None and cv2.compareHist(prev, h, cv2.HISTCMP_BHATTACHARYYA) > 0.3:
            out.append(i / fps)
        prev, i = h, i + 1
    return out


def main():
    d = tempfile.mkdtemp(prefix="vc_prueba_")
    print(f"Datos de prueba en {d}\n")
    py = sys.executable

    # ------------------------------------------------------------ datos
    a, b = os.path.join(d, "a.mp4"), os.path.join(d, "b.mp4")
    video_colores(a, ["color=c=red:s=640x360", "testsrc=s=640x360", "color=c=blue:s=640x360",
                      "mandelbrot=s=640x360"])
    video_colores(b, ["mandelbrot=s=640x360:start_scale=2", "color=c=darkred:s=640x360",
                      "testsrc2=s=640x360", "color=c=navy:s=640x360"])
    tenido = os.path.join(d, "tenido.mp4")
    ff("-i", a, "-vf", "colorbalance=rs=-0.2:bs=0.25:rm=-0.15:bm=0.2,eq=brightness=0.06",
       "-c:v", "libx264", "-preset", "ultrafast", tenido)
    vl = os.path.join(d, "vlogs")
    subprocess.run([py, os.path.join(AQUI, "generar_vlogs.py"), vl, "--largo"], check=True,
                   stdout=subprocess.DEVNULL)
    musica = os.path.join(d, "m128.wav")
    subprocess.run([py, os.path.join(AQUI, "generar_musica.py"), "128", "0.37", musica], check=True)
    golpes_reales = np.array(json.load(open(musica + ".json")))

    # ------------------------------------------------------------ escenas
    print("Escenas")
    sc = detect_scenes(a)
    inicios = [round(s.start, 2) for s in sc]
    check("detecta los 4 planos", len(sc) == 4, str(inicios))
    check("corte exacto al fotograma (3,00 s)", any(abs(t - 3.0) < 0.021 for t in inicios), str(inicios))

    # ------------------------------------------------------------ pausas
    print("Voz y pausas")
    au = analyze_audio(os.path.join(vl, "vlog1.mp4"))
    frases = json.load(open(os.path.join(vl, "vlog1.json")))
    huecos = [(frases[i]["end"], frases[i + 1]["start"]) for i in range(len(frases) - 1)]
    hallados = sum(any(p0 <= g0 + 0.1 and p1 >= g1 - 0.1 for p0, p1 in au.pauses) for g0, g1 in huecos)
    check("encuentra las pausas entre frases", hallados >= len(huecos) - 1, f"{hallados}/{len(huecos)}")

    # ------------------------------------------------------------ historia por tema
    print("Historia (vlogs, agrupar por tema)")
    vids = [os.path.join(vl, f"vlog{i}.mp4") for i in (1, 2, 3)]
    escenas = analyze(vids, AnalysisOptions(transcribe=True, clip_len=3.0), log=lambda m: None)
    clips = make_story(escenas, target_duration=40, clip_len=3.0, topic_weight=0.8, chapters=3)
    titulos = sorted({c.chapter_title for c in clips})
    check("capítulos con nombre", all(titulos), str(titulos))
    # Cada capítulo debería hablar mayormente de un tema
    temas = {"playa", "hotel", "comida"}
    pureza = []
    for ch in {c.chapter for c in clips}:
        txt = " ".join(c.scene.text.lower() for c in clips if c.chapter == ch)
        cuenta = [txt.count(t) for t in temas]
        pureza.append(max(cuenta) / max(1, sum(cuenta)))
    check("capítulos coherentes por tema", np.mean(pureza) > 0.6, f"pureza {np.mean(pureza):.2f}")
    sin_cortar = all(not any(g.get("partial") for g in c.scene.segments
                             if g["start"] >= c.start - 0.2 and g["end"] <= c.end + 0.2) for c in clips)
    check("clips sin frases cortadas", sin_cortar)

    # ------------------------------------------------------------ un solo creador
    print("Modo un solo creador")
    v1, v2 = vids[0], vids[1]
    esc2 = [s for s in escenas if s.video in (v1, v2)]
    for s in esc2:  # simulamos caras
        if s.video == v1 and s.start < 12:
            s.face = 0.06
        if s.video == v2 and 6 < s.start < 13:
            s.face = 0.05
    c1 = make_story(esc2, target_duration=45, clip_len=3.0, topic_weight=0.6, narrators={v1})
    nar = [c for c in c1 if c.scene.video == v1]
    otros = [c for c in c1 if c.scene.video != v1]
    check("narrador en orden cronológico", all(x.start < y.start for x, y in zip(nar, nar[1:])))
    check("no usa tomas con la cara del otro", all(c.scene.face < 0.015 for c in otros))
    check("nunca suena la voz del otro", all(c.audio_mute or c.audio_video == v1 for c in otros))
    check("hay voz en off del narrador", sum(1 for c in otros if c.audio_video) >= 2,
          f"{sum(1 for c in otros if c.audio_video)} de {len(otros)}")
    usados = sorted([(c.start, c.end) for c in nar] +
                    [(c.audio_start, c.audio_start + c.duration) for c in otros if c.audio_video])
    check("la voz del narrador no se repite",
          all(x[1] <= y[0] + 0.05 for x, y in zip(usados, usados[1:])))

    # ------------------------------------------------------------ color
    print("Color")
    sa, sb = detect_scenes(a), detect_scenes(tenido)
    cc = []
    for x, y in zip(sa, sb):
        cc += [Clip(x, x.start + 0.5, x.start + 2, 0), Clip(y, y.start + 0.5, y.start + 2, 0)]

    def diferencia(path):
        cap = cv2.VideoCapture(path)
        m = []
        for k in range(len(cc)):
            cap.set(cv2.CAP_PROP_POS_MSEC, (k * 1.5 + 0.75) * 1000)
            ok, f = cap.read()
            m.append(f.reshape(-1, 3).mean(0))
        m = np.array(m)
        return np.abs(m[0::2] - m[1::2]).mean(), m
    out_c = os.path.join(d, "color.mp4")
    res = {}
    for modo in ("no", "promedio", "video", "clips"):
        render(cc, out_c, fade=0, normalize=False, subtitles="no", color_mode=modo, color_ref={a})
        res[modo] = diferencia(out_c)
    check("igualar colores acerca los videos",
          all(res[m][0] < res["no"][0] * 0.6 for m in ("promedio", "video", "clips")),
          ", ".join(f"{m} {res[m][0]:.1f}" for m in res))
    rojo = res["clips"][1][0]  # primer plano: rojo puro (BGR)
    check("no cambia los colores del contenido (el rojo sigue rojo)", rojo[2] > rojo[0] + 80, str(rojo.round()))

    # ------------------------------------------------------------ ritmo
    print("Ritmo de la música")
    info = analyze_music(musica)
    err = [np.min(np.abs(golpes_reales - t)) for t in info.beats
           if golpes_reales[0] - 0.1 < t < golpes_reales[-1] + 0.1]
    check("tempo correcto", abs(info.bpm - 128) < 1, f"{info.bpm:.1f} BPM")
    check("golpes precisos", np.median(err) < 0.02, f"mediana {np.median(err) * 1000:.0f} ms")
    if not RAPIDA:
        esc_ab = analyze([a, b], AnalysisOptions(), log=lambda m: None)
        cl = fit_clips(make_story(esc_ab, target_duration=25, clip_len=2), info, every=0)
        out_b = os.path.join(d, "ritmo.mp4")
        render(cl, out_b, fade=0, music=musica, subtitles="no", normalize=False)
        cortes = cortes_por_fotograma(out_b, 30)
        e2 = [np.min(np.abs(golpes_reales - t)) for t in cortes]
        check("en el video exportado los cortes caen en el beat", len(e2) > 3 and max(e2) < 0.04,
              f"{len(e2)} cortes, máx {max(e2) * 1000:.0f} ms" if e2 else "sin cortes")

        # ------------------------------------------------------------ exportación completa
        print("Exportación")
        out_v = os.path.join(d, "vlog.mp4")
        render(clips, out_v, music=musica, subtitles="quemados", log=lambda m: None)
        dur = float(subprocess.run([ffmpeg_exe(), "-i", out_v], capture_output=True, text=True)
                    .stderr.split("Duration: ")[1].split(",")[0].split(":")[-1])
        check("exporta vlog con música, duck y subtítulos", abs(dur - sum(c.duration for c in clips)) < 0.5,
              f"{dur:.1f} s")
        check("genera el .srt", os.path.getsize(os.path.splitext(out_v)[0] + ".srt") > 50)

    print()
    if FALLAS:
        print(f"FALLARON {len(FALLAS)}: {', '.join(FALLAS)}")
        sys.exit(1)
    print("Todo OK")


if __name__ == "__main__":
    main()
