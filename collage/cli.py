"""Uso sin interfaz:
    python -m collage.cli video1.mp4 video2.mp4 -o historia.mp4 --duracion 60
"""
from __future__ import annotations

import argparse
import os

from . import features, transcribe
from .pipeline import AnalysisOptions, analyze, make_story
from .render import RESOLUTIONS, render


def main(argv=None):
    ap = argparse.ArgumentParser(description="Crea un collage-historia uniendo escenas parecidas de varios videos.")
    ap.add_argument("videos", nargs="+")
    ap.add_argument("-o", "--salida", default="historia.mp4")
    ap.add_argument("--duracion", type=float, default=60, help="duración objetivo en segundos")
    ap.add_argument("--clip", type=float, default=4.0, help="duración máxima de cada trozo")
    ap.add_argument("--sensibilidad", type=float, default=0.5, help="0-1, más alto = más cortes")
    ap.add_argument("--mezcla", type=float, default=0.7, help="0-1, cuánto alternar entre videos")
    ap.add_argument("--modo", choices=["visual", "semantico"], default="visual")
    ap.add_argument("--tema", default=None, help="tema de la historia (solo modo semántico)")
    ap.add_argument("--resolucion", choices=list(RESOLUTIONS), default=list(RESOLUTIONS)[0])
    ap.add_argument("--musica", default=None)
    ap.add_argument("--barras", action="store_true", help="barras negras en vez de recortar")
    g = ap.add_argument_group("vlogs y voz")
    g.add_argument("--cortar-frases", action="store_true", help="permite cortar a mitad de frase")
    g.add_argument("--transcribir", action="store_true", help="usa Whisper (pip install faster-whisper)")
    g.add_argument("--modelo-voz", default="small", choices=list(transcribe.MODELS.values()))
    g.add_argument("--idioma", default="es", help="es, en, pt… o 'auto'")
    g.add_argument("--por-tema", type=float, default=0.6, help="0 = agrupar por imagen, 1 = por lo que se dice")
    g.add_argument("--ritmo", type=float, default=0.5, help="alternar persona hablando / ambiente (0-1)")
    g.add_argument("--subtitulos", choices=["no", "archivo", "quemados"], default="archivo")
    g.add_argument("--sin-duck", action="store_true", help="no bajar la música cuando hablan")
    g.add_argument("--sin-normalizar", action="store_true", help="no igualar volumen entre clips")
    o = ap.add_argument_group("que parezca grabado por una sola persona")
    o.add_argument("--narrador", default=None,
                   help="video de la persona que narra (o 'auto'); activa el modo un solo creador")
    o.add_argument("--apoyo", type=float, default=0.45, help="fracción de tomas de los otros vlogs (0-1)")
    o.add_argument("--sin-voz-en-off", action="store_true")
    r = ap.add_argument_group("ritmo (necesita --musica)")
    r.add_argument("--al-ritmo", action="store_true", help="cortar los clips al ritmo de la música")
    r.add_argument("--cada", type=int, default=0, choices=[0, 1, 2, 4, 8],
                   help="cortar cada N golpes (0 = automático según la energía)")
    r.add_argument("--flash", action="store_true", help="flash blanco en los golpes fuertes")
    c = ap.add_argument_group("color")
    c.add_argument("--color", choices=["no", "promedio", "clips", "video"], default="promedio",
                   help="igualar colores: no, promedio (punto medio), clips (clip por clip), video (igual a --color-ref)")
    c.add_argument("--color-ref", default=None, help="video de referencia para --color video (por defecto el narrador o el primero)")
    c.add_argument("--intensidad", type=float, default=0.85, help="0-1, cuánto se corrige el color")
    c.add_argument("--estilo", default="Ninguno", help="estilo de color: " + ", ".join(__import__("collage.color", fromlist=["x"]).STYLES))
    o.add_argument("--sin-limpiar", action="store_true", help="no limpiar ruido de fondo")
    ap.add_argument("--capitulos", type=int, default=None, help="número de capítulos (por defecto automático)")
    a = ap.parse_args(argv)

    if a.modo == "semantico" and not features.clip_available():
        ap.error("El modo semántico necesita: pip install torch open_clip_torch")

    if a.transcribir and not transcribe.available():
        ap.error("Para transcribir instala: pip install faster-whisper")
    opts = AnalysisOptions(sensitivity=a.sensibilidad, mode=a.modo, respect_speech=not a.cortar_frases,
                           transcribe=a.transcribir, whisper_model=a.modelo_voz,
                           language=None if a.idioma == "auto" else a.idioma, clip_len=a.clip)
    scenes = analyze(a.videos, opts)
    narr = None
    if a.narrador:
        from .onecreator import guess_narrator
        v = guess_narrator(scenes) if a.narrador == "auto" else os.path.abspath(a.narrador)
        print(f"Narrador: {v}")
        narr = {v}
    clips = make_story(scenes, theme=a.tema, mode=a.modo, target_duration=a.duracion,
                       narrators=narr, voiceover=not a.sin_voz_en_off, broll=a.apoyo, log=print,
                       chapters=a.capitulos,
                       clip_len=a.clip, mix=a.mezcla, topic_weight=a.por_tema if a.transcribir else 0.0,
                       rhythm=a.ritmo, respect_speech=not a.cortar_frases)
    if a.al_ritmo:
        if not a.musica:
            ap.error("--al-ritmo necesita --musica")
        from .beats import analyze_music, fit_clips
        info = analyze_music(a.musica, log=print)
        clips = fit_clips(clips, info, every=a.cada, flash=a.flash)
    print(f"Historia: {len(clips)} clips, {sum(c.duration for c in clips):.1f} s")
    for i, c in enumerate(clips):
        t = f" «{c.scene.text[:60]}»" if c.scene.text else ""
        print(f"  {i + 1:3d}. [cap {c.chapter + 1} {c.chapter_title}] {c.scene.video_name}  {c.start:7.2f}s  "
              f"({c.duration:.1f}s)  similitud {c.link:.2f}{t}")
    render(clips, a.salida, size=RESOLUTIONS[a.resolucion], fill=not a.barras, music=a.musica,
           fade=0.0 if a.al_ritmo else 0.25,
           normalize=not a.sin_normalizar, duck=not a.sin_duck, subtitles=a.subtitulos, log=print,
           color_mode=a.color, color_strength=a.intensidad, style=a.estilo,
           color_ref={os.path.abspath(a.color_ref)} if a.color_ref else (narr or {os.path.abspath(a.videos[0])}),
           clean_audio=bool(narr) and not a.sin_limpiar,
           progress=lambda p: print(f"\rExportando {p * 100:5.1f}%", end="", flush=True))
    print(f"\nListo: {a.salida}")


if __name__ == "__main__":
    main()
