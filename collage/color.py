"""Color: igualar los colores de videos distintos y aplicar un estilo común.

Igualar: se mide el color de cada video (o de cada clip) en espacio Lab
(brillo, tono verde-rojo y azul-amarillo, y su contraste) y se genera un
LUT 3D (.cube) que lo lleva hacia un objetivo:
  * "promedio": todos los videos se acercan a un punto medio entre ellos.
  * "video":    todos se parecen a un video elegido (p. ej. el que mejor se ve).
  * "clips":    cada clip se corrige por separado → lo más parejo posible.
Luego se puede aplicar un estilo (cálido, frío, cine, vintage…) a todo por igual.
"""
from __future__ import annotations

import os
import subprocess
import tempfile

import cv2
import numpy as np

# Estilos (filtros de ffmpeg) aplicados igual a todos los clips
STYLES = {
    "Ninguno": "",
    "Cálido": "colortemperature=temperature=5200:mix=0.6,eq=saturation=1.08",
    "Frío": "colortemperature=temperature=8000:mix=0.6",
    "Cine (azul y naranja)": "colorbalance=rs=-0.08:bs=0.10:rh=0.10:gh=0.02:bh=-0.10,eq=contrast=1.08:saturation=1.1",
    "Vintage": "curves=preset=vintage,eq=saturation=0.85",
    "Suave / pastel": "eq=contrast=0.88:brightness=0.04:saturation=0.8:gamma=1.05",
    "Intenso": "eq=contrast=1.15:saturation=1.3,vibrance=intensity=0.2",
    "Oscuro / dramático": "eq=contrast=1.2:brightness=-0.05:saturation=0.85,curves=preset=darker",
    "Blanco y negro": "hue=s=0,eq=contrast=1.12",
}

MODES = {
    "no": "No",
    "promedio": "Entre todos los videos (punto medio)",
    "clips": "Clip por clip (lo más parejo)",
    "video": "Igual a un video elegido",
}


def lab_stats(frames) -> tuple[np.ndarray, np.ndarray]:
    px = np.concatenate([cv2.cvtColor(f, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32) for f in frames])
    return px.mean(0), px.std(0) + 1e-3


# Límites de la corrección (en unidades Lab): corrige balance de blancos y exposición,
# pero no convierte un cielo azul en otro color.
MAX_SHIFT = np.array([22.0, 7.0, 9.0])      # brillo, verde-rojo, azul-amarillo
RATIO_LO = np.array([0.75, 0.85, 0.85])     # contraste / saturación
RATIO_HI = np.array([1.35, 1.20, 1.20])


def _transfer(lab: np.ndarray, src, dst, strength: float) -> np.ndarray:
    ms, ss = src
    mr, sr = dst
    ratio = np.clip(sr / ss, RATIO_LO, RATIO_HI)
    shift = np.clip(mr - ms, -MAX_SHIFT, MAX_SHIFT)
    out = (lab - ms) * ratio + ms + shift
    return lab + strength * (out - lab)


def write_lut(src, dst, path: str, strength: float = 0.85, size: int = 33) -> None:
    """LUT 3D .cube que lleva las estadísticas `src` (media, desvío Lab) a `dst`."""
    g = np.linspace(0, 1, size, dtype=np.float32)
    b, gg, r = np.meshgrid(g, g, g, indexing="ij")  # en .cube R varía más rápido
    rgb = np.stack([r, gg, b], -1).reshape(-1, 1, 3)
    bgr8 = (rgb[..., ::-1] * 255).round().astype(np.uint8)
    lab = cv2.cvtColor(bgr8, cv2.COLOR_BGR2LAB).astype(np.float32)
    out = _transfer(lab, src, dst, strength)
    bgr = cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR).astype(np.float32) / 255
    rgb_out = bgr[..., ::-1].reshape(-1, 3)
    with open(path, "w", encoding="ascii") as fh:
        fh.write(f"TITLE \"videocollage\"\nLUT_3D_SIZE {size}\n")
        fh.write("\n".join(f"{v[0]:.5f} {v[1]:.5f} {v[2]:.5f}" for v in rgb_out))
        fh.write("\n")


def plan(clips, mode: str = "promedio", ref_videos=None, strength: float = 0.85, folder: str = ".") -> dict[int, str]:
    """Crea los LUT necesarios en `folder`. Devuelve {índice de clip: nombre de archivo .cube}."""
    if mode == "no" or not clips:
        return {}
    by_video: dict[str, list] = {}
    seen = set()
    for c in clips:
        key = (c.scene.video, c.scene.start)
        if key not in seen:
            seen.add(key)
            by_video.setdefault(c.scene.video, []).extend(c.scene.keyframes)
    vstats = {v: lab_stats(fr) for v, fr in by_video.items() if fr}
    if not vstats:
        return {}
    ref_videos = set(ref_videos or [])
    if mode == "video" and ref_videos & set(vstats):
        frames = [f for v in ref_videos if v in by_video for f in by_video[v]]
        target = lab_stats(frames)
    else:
        target = (np.mean([s[0] for s in vstats.values()], 0), np.mean([s[1] for s in vstats.values()], 0))

    out: dict[int, str] = {}
    if mode == "clips":
        for i, c in enumerate(clips):
            if not c.scene.keyframes:
                continue
            name = f"lut_c{i}.cube"
            write_lut(lab_stats(c.scene.keyframes), target, os.path.join(folder, name), strength)
            out[i] = name
        return out
    files = {}
    for k, (v, st) in enumerate(vstats.items()):
        if mode == "video" and v in ref_videos:
            continue
        name = f"lut_v{k}.cube"
        write_lut(st, target, os.path.join(folder, name), strength)
        files[v] = name
    for i, c in enumerate(clips):
        if c.scene.video in files:
            out[i] = files[c.scene.video]
    return out


def video_filter(lut: str | None, style: str = "Ninguno") -> str:
    """Filtros de color para un clip (van antes del escalado)."""
    parts = []
    if lut:
        parts.append(f"lut3d=file={lut}:interp=tetrahedral")
    st = STYLES.get(style, "")
    if st:
        parts.append(st)
    return ",".join(parts)


def preview(clips, mode="promedio", ref_videos=None, strength=0.85, style="Ninguno", max_items=6):
    """Devuelve [(antes, después), ...] en imágenes BGR para mostrar en la app.
    Usa ffmpeg con los mismos filtros que la exportación, así se ve igual."""
    from .render import _NO_WINDOW, ffmpeg_exe
    # Un clip por video y luego los más distintos entre sí, para que la comparación sirva
    picked, seen_v = [], set()
    for i, c in enumerate(clips):
        if c.scene.video not in seen_v:
            picked.append(i)
            seen_v.add(c.scene.video)
    for i in range(len(clips)):
        if len(picked) >= max_items:
            break
        if i not in picked:
            picked.append(i)
    picked = sorted(picked[:max_items])
    tmp = tempfile.mkdtemp(prefix="vc_prev_")
    try:
        luts = plan(clips, mode, ref_videos, strength, tmp)
        out = []
        for i in picked:
            img = clips[i].scene.thumb if clips[i].scene.thumb is not None else clips[i].scene.keyframes[0]
            src = os.path.join(tmp, f"a{i}.png")
            dst = os.path.join(tmp, f"b{i}.png")
            cv2.imwrite(src, img)
            vf = video_filter(luts.get(i), style) or "null"
            subprocess.run([ffmpeg_exe(), "-y", "-hide_banner", "-loglevel", "error", "-i", os.path.basename(src),
                            "-vf", vf, os.path.basename(dst)], cwd=tmp, creationflags=_NO_WINDOW,
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            after = cv2.imread(dst)
            out.append((clips[i], img, after if after is not None else img))
        return out
    finally:
        import shutil
        shutil.rmtree(tmp, ignore_errors=True)
