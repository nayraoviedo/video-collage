"""Exporta la historia a un solo archivo MP4 usando ffmpeg."""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile

_NO_WINDOW = 0x08000000 if sys.platform == "win32" else 0  # sin consolas en Windows


def ffmpeg_exe() -> str:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as e:
        raise RuntimeError("No se encontró ffmpeg. Instálalo o ejecuta: pip install imageio-ffmpeg") from e


def _run(args: list[str], cwd: str | None = None) -> str:
    p = subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                       creationflags=_NO_WINDOW, cwd=cwd)
    if p.returncode != 0:
        tail = p.stderr.decode("utf-8", "replace")[-1500:]
        raise RuntimeError(f"ffmpeg falló:\n{tail}")
    return p.stderr.decode("utf-8", "replace")


_audio_cache: dict[str, bool] = {}


def has_audio(path: str) -> bool:
    if path not in _audio_cache:
        p = subprocess.run([ffmpeg_exe(), "-hide_banner", "-i", path],
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                           creationflags=_NO_WINDOW)
        _audio_cache[path] = bool(re.search(r"Stream #.*Audio:", p.stderr.decode("utf-8", "replace")))
    return _audio_cache[path]


RESOLUTIONS = {
    "1280x720 (horizontal)": (1280, 720),
    "1920x1080 (horizontal HD)": (1920, 1080),
    "1080x1920 (vertical / reels)": (1080, 1920),
    "1080x1080 (cuadrado)": (1080, 1080),
}


def _srt_time(t: float) -> str:
    ms = int(round(t * 1000))
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    sec, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{sec:02d},{ms:03d}"


def build_srt(clips, max_chars: int = 42, max_dur: float = 3.5) -> str:
    """Subtítulos para la línea de tiempo final, a partir de las palabras de Whisper."""
    cues = []
    offset = 0.0
    for c in clips:
        line, t0, t1 = "", None, None
        for s, e, w in c.subtitle_words():
            w = w.strip()
            if not w:
                continue
            if t0 is not None and (len(line) + len(w) + 1 > max_chars or e - t0 > max_dur):
                cues.append((offset + t0, offset + t1, line))
                line, t0 = "", None
            if t0 is None:
                t0 = s
            line = f"{line} {w}".strip()
            t1 = e
            if w[-1] in ".?!":
                cues.append((offset + t0, offset + t1, line))
                line, t0 = "", None
        if t0 is not None and line:
            cues.append((offset + t0, offset + min(t1, c.duration), line))
        offset += c.duration
    out = []
    for i, (a, b, txt) in enumerate(cues, 1):
        b = max(b, a + 0.6)
        if i < len(cues):
            b = min(b, cues[i][0] - 0.02)
        out.append(f"{i}\n{_srt_time(a)} --> {_srt_time(b)}\n{txt}\n")
    return "\n".join(out)


def render(
    clips,
    out_path: str,
    size: tuple[int, int] = (1280, 720),
    fps: int = 30,
    fade: float = 0.25,
    fill: bool = True,
    music: str | None = None,
    original_volume: float = 1.0,
    normalize: bool = True,
    duck: bool = True,
    subtitles: str = "archivo",
    color_mode: str = "no",
    color_ref: set | None = None,
    color_strength: float = 0.85,
    style: str = "Ninguno",
    clean_audio: bool = False,
    quick: bool = False,
    log=None,
    progress=None,
) -> str:
    """
    fill:       True recorta para llenar el cuadro; False añade barras negras.
    normalize:  iguala el volumen de todos los clips (EBU R128).
    duck:       baja la música automáticamente cuando alguien habla.
    subtitles:  "no" | "archivo" (.srt al lado del video) | "quemados" (dentro de la imagen) .
    color_mode: "no" | "promedio" | "clips" | "video" (ver color.py).
    color_ref:  videos de referencia para color_mode="video".
    style:      estilo de color común (ver color.STYLES).
    clean_audio: quita graves y ruido de fondo para que todas las grabaciones suenen parecido.
    quick:      calidad baja y muy rápido (para vista previa).
    """
    if not clips:
        raise ValueError("No hay clips para exportar")
    ff = ffmpeg_exe()
    W, H = size
    tmp = tempfile.mkdtemp(prefix="videocollage_")
    parts = []
    srt = build_srt(clips) if subtitles != "no" else ""
    burn = subtitles == "quemados" and bool(srt.strip())
    try:
        if fill:
            fit = f"scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H}"
        else:
            fit = f"scale={W}:{H}:force_original_aspect_ratio=decrease,pad={W}:{H}:(ow-iw)/2:(oh-ih)/2"
        from . import color
        luts = color.plan(clips, color_mode, color_ref, color_strength, tmp)
        final_pass = bool(music) or burn
        steps = len(clips) + 1 + (1 if final_pass else 0)
        cum_t, cum_f = 0.0, 0
        for i, c in enumerate(clips):
            # Duración en fotogramas exactos, sin acumular error (importante al cortar al ritmo)
            cum_t += c.end - c.start
            end_f = int(round(cum_t * fps))
            L = max(1, end_f - cum_f) / fps
            cum_f = end_f
            f = min(fade, L / 3)
            n_frames = int(round(L * fps))
            # tpad: si al convertir de fps falta un fotograma, se repite el último;
            # luego -frames:v deja exactamente n_frames (los cortes no se desplazan)
            # setpts al final: fotogramas numerados desde 0 (si no, cada parte empieza en
            # ~1 fotograma y al unirlas los cortes se desplazan)
            vf = (f"{fit},setsar=1,fps={fps},tpad=stop_mode=clone:stop_duration=0.2,"
                  f"setpts=N/({fps}*TB),format=yuv420p")
            cf = color.video_filter(luts.get(i), style)
            if cf:
                vf = cf + "," + vf
            a_src = None if getattr(c, "audio_mute", False) else (getattr(c, "audio_video", None) or c.scene.video)
            a_ss = getattr(c, "audio_start", None) if getattr(c, "audio_video", None) else c.start
            real_audio = a_src is not None and has_audio(a_src)
            af = "asetpts=PTS-STARTPTS,aresample=44100,aformat=channel_layouts=stereo"
            if clean_audio and real_audio:
                af += ",highpass=f=80,afftdn=nf=-25"
            if normalize and real_audio:
                af += ",loudnorm=I=-16:TP=-1.5:LRA=11,aresample=44100"
            if getattr(c, "flash", False):
                vf += f",fade=t=in:st=0:d={min(0.18, L / 3):.3f}:color=white"
            elif f > 0:
                vf += f",fade=t=in:st=0:d={f:.3f}"
            if f > 0:
                vf += f",fade=t=out:st={L - f:.3f}:d={f:.3f}"
                af += f",afade=t=in:st=0:d={min(f, 0.08):.3f},afade=t=out:st={L - min(f, 0.12):.3f}:d={min(f, 0.12):.3f}"
            af += ",apad"  # el audio nunca queda más corto que el video (se recorta con -t)
            part = os.path.join(tmp, f"p{i:04d}.mp4")
            args = [ff, "-y", "-hide_banner", "-loglevel", "error",
                    "-ss", f"{c.start:.3f}", "-t", f"{L + 0.1:.3f}", "-i", c.scene.video]
            if real_audio and a_src == c.scene.video and a_ss == c.start:
                amap = "0:a:0"
            elif real_audio:
                args += ["-ss", f"{a_ss:.3f}", "-t", f"{L:.3f}", "-i", a_src]
                amap = "1:a:0"
            else:
                args += ["-f", "lavfi", "-t", f"{L:.3f}", "-i", "anullsrc=r=44100:cl=stereo"]
                amap = "1:a:0"
            args += ["-map", "0:v:0", "-map", amap, "-vf", vf, "-af", af,
                     "-c:v", "libx264", "-preset", ("ultrafast" if quick else "veryfast"), "-crf", ("30" if quick else "20"),
                     "-c:a", "aac", "-b:a", "160k", "-ar", "44100", "-ac", "2",
                     "-frames:v", str(n_frames), "-t", f"{L:.3f}", "-video_track_timescale", "90000", part]
            _run(args, cwd=tmp)
            parts.append(part)
            if progress:
                progress((i + 1) / steps)

        lst = os.path.join(tmp, "lista.txt")
        with open(lst, "w", encoding="utf-8") as fh:
            for p in parts:
                fh.write(f"file '{p.replace(chr(92), '/')}'\n")
        joined = os.path.join(tmp, "unido.mp4") if final_pass else out_path
        _run([ff, "-y", "-hide_banner", "-loglevel", "error", "-f", "concat", "-safe", "0",
              "-i", lst, "-c", "copy", "-movflags", "+faststart", joined])
        if progress:
            progress((len(clips) + 1) / steps)

        if final_pass:
            with open(os.path.join(tmp, "subs.srt"), "w", encoding="utf-8") as fh:
                fh.write(srt)
            args = [ff, "-y", "-hide_banner", "-loglevel", "error", "-i", joined]
            fc = []
            if music:
                args += ["-stream_loop", "-1", "-i", music]
                fc.append(f"[1:a]aresample=44100,aformat=channel_layouts=stereo,volume=0.8[mus]")
                if duck:
                    fc.append(f"[0:a]asplit=2[voz][sc]")
                    fc.append("[mus][sc]sidechaincompress=threshold=0.015:ratio=10:attack=30:release=600[mduck]")
                    fc.append(f"[voz]volume={original_volume:.2f}[a0]")
                    fc.append("[a0][mduck]amix=inputs=2:duration=first:dropout_transition=0:normalize=0[a]")
                else:
                    fc.append(f"[0:a]volume={original_volume:.2f}[a0]")
                    fc.append("[a0][mus]amix=inputs=2:duration=first:dropout_transition=0:normalize=0[a]")
                amap = "[a]"
            else:
                amap = "0:a"
            vmap = "0:v"
            if burn:
                fs = 20 if H >= W else 18
                style = (f"FontName=Arial,FontSize={fs},PrimaryColour=&H00FFFFFF,OutlineColour=&H00000000,"
                         f"BorderStyle=1,Outline=2,Shadow=0,Alignment=2,MarginV={int(H * 0.06 * 288 / H)}")
                fc.append(f"[0:v]subtitles=subs.srt:force_style='{style}'[v]")
                vmap = "[v]"
            if fc:
                args += ["-filter_complex", ";".join(fc)]
            args += ["-map", vmap, "-map", amap]
            args += (["-c:v", "libx264", "-preset", ("ultrafast" if quick else "veryfast"), "-crf", ("30" if quick else "20")] if burn else ["-c:v", "copy"])
            args += ["-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart", out_path]
            try:
                _run(args, cwd=tmp)
            except RuntimeError as e:
                if not burn:
                    raise
                # Si falla el dibujado de subtítulos (fuentes), exporta sin ellos
                if log:
                    log(f"Aviso: no se pudieron dibujar los subtítulos ({str(e).splitlines()[-1]}). "
                        "Se guardan aparte en .srt")
                fc = [x for x in fc if "subtitles=" not in x]
                args2 = [ff, "-y", "-hide_banner", "-loglevel", "error", "-i", joined]
                if music:
                    args2 += ["-stream_loop", "-1", "-i", music]
                if fc:
                    args2 += ["-filter_complex", ";".join(fc)]
                args2 += ["-map", "0:v", "-map", amap, "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
                          "-shortest", "-movflags", "+faststart", out_path]
                _run(args2, cwd=tmp)
            if progress:
                progress(1.0)
        if subtitles != "no" and srt.strip():
            with open(os.path.splitext(out_path)[0] + ".srt", "w", encoding="utf-8") as fh:
                fh.write(srt)
        return out_path
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
