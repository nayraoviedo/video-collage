"""Detección de escenas (cortes de plano) en un video usando OpenCV.

Se muestrean fotogramas a una frecuencia baja y se compara el histograma de
color de cada fotograma con el anterior. Un salto grande = cambio de escena.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class Scene:
    video: str              # ruta del video de origen
    start: float            # segundos
    end: float              # segundos
    keyframes: list = field(default_factory=list, repr=False)  # imágenes BGR pequeñas
    feature: np.ndarray | None = field(default=None, repr=False)
    thumb: np.ndarray | None = field(default=None, repr=False)  # miniatura BGR
    # --- datos para vlogs
    segments: list = field(default_factory=list, repr=False)  # frases de Whisper dentro de la escena
    face: float = 0.0       # tamaño de la cara más grande (fracción del cuadro, 0 = sin caras)
    speech: float = 0.0     # fracción del tiempo con voz
    audio: object = field(default=None, repr=False)  # AudioInfo del video
    text_vec: np.ndarray | None = field(default=None, repr=False)

    @property
    def text(self) -> str:
        return " ".join(sg["text"].strip() for sg in self.segments).strip()

    @property
    def talking_head(self) -> bool:
        return self.face >= 0.015 and self.speech >= 0.3

    @property
    def duration(self) -> float:
        return self.end - self.start

    @property
    def video_name(self) -> str:
        return os.path.basename(self.video)

    def label(self) -> str:
        return f"{self.video_name}  {fmt_time(self.start)}–{fmt_time(self.end)}"


def fmt_time(t: float) -> str:
    m, s = divmod(t, 60)
    return f"{int(m):02d}:{s:04.1f}"


def _hist(frame: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    h = cv2.calcHist([hsv], [0, 1, 2], None, [16, 8, 8], [0, 180, 0, 256, 0, 256])
    cv2.normalize(h, h)
    return h.flatten()


def _refine_cut(cap, t: float, window: float, fps: float) -> float:
    cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, t - window - 1.0 / fps) * 1000.0)
    prev, best_t, best_d = None, t, -1.0
    for _ in range(int(round(window * fps)) + 3):
        ok, frame = cap.read()
        if not ok:
            break
        pos = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0  # tiempo del fotograma recién leído
        h = _hist(cv2.resize(frame, (64, 36), interpolation=cv2.INTER_AREA))
        if prev is not None:
            d = cv2.compareHist(prev, h, cv2.HISTCMP_BHATTACHARYYA)
            if d > best_d:
                best_d, best_t = d, pos
        prev = h
        if pos > t + 0.5 / fps:
            break
    return best_t


def detect_scenes(
    path: str,
    threshold: float = 0.35,
    min_len: float = 1.5,
    max_len: float = 8.0,
    sample_fps: float = 5.0,
    progress=None,
    snap=None,
) -> list[Scene]:
    """Devuelve la lista de escenas del video.

    threshold: distancia de Bhattacharyya (0-1) que se considera un corte.
               Más bajo = más sensible (más escenas).
    min_len:   duración mínima de una escena en segundos.
    max_len:   las escenas más largas se parten en trozos de este tamaño
               (así el collage no se queda con planos eternos).
    snap:      función opcional snap(t, lo=, hi=) que mueve los puntos de
               partición a una pausa de la voz (para no cortar frases).
    """
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError(f"No se pudo abrir el video: {path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration = total / fps if total else 0.0
    step = max(1, int(round(fps / sample_fps)))

    samples: list[float] = []  # tiempos muestreados
    cuts = [0.0]
    prev_h = None
    idx = 0
    while True:
        ok = cap.grab()
        if not ok:
            break
        if idx % step == 0:
            ok, frame = cap.retrieve()
            if not ok:
                break
            t = idx / fps
            small = cv2.resize(frame, (64, 36), interpolation=cv2.INTER_AREA)
            h = _hist(small)
            if prev_h is not None:
                d = cv2.compareHist(prev_h, h, cv2.HISTCMP_BHATTACHARYYA)
                if d > threshold and t - cuts[-1] >= min_len:
                    cuts.append(t)
            prev_h = h
            samples.append(t)
            if progress and total:
                progress(min(1.0, idx / total))
        idx += 1

    if not samples:
        cap.release()
        return []
    duration = max(duration, samples[-1] + step / fps)
    cuts.append(duration)

    # Unir el último trozo si quedó muy corto
    if len(cuts) > 2 and cuts[-1] - cuts[-2] < min_len:
        cuts.pop(-2)

    # Precisar cada corte al fotograma exacto (el muestreo lo detecta hasta
    # 1/sample_fps tarde, lo que dejaría un "flash" del plano anterior)
    for ci in range(1, len(cuts) - 1):
        cuts[ci] = _refine_cut(cap, cuts[ci], step / fps, fps)

    # Partir escenas demasiado largas
    bounds: list[tuple[float, float]] = []
    for a, b in zip(cuts[:-1], cuts[1:]):
        n = max(1, int(np.ceil((b - a) / max_len)))
        seg = (b - a) / n
        pts = [a] + [a + i * seg for i in range(1, n)] + [b]
        if snap is not None:
            for i in range(1, n):
                pts[i] = snap(pts[i], lo=pts[i - 1] + min_len, hi=b - min_len)
        for i in range(n):
            bounds.append((pts[i], pts[i + 1]))

    scenes: list[Scene] = []
    for a, b in bounds:
        if b - a < 0.5:
            continue
        # 3 fotogramas clave repartidos dentro de la escena (al 20%, 50% y 80%)
        kfs = []
        for frac in (0.2, 0.5, 0.8):
            cap.set(cv2.CAP_PROP_POS_MSEC, (a + frac * (b - a)) * 1000.0)
            ok, frame = cap.read()
            if ok:
                kfs.append(cv2.resize(frame, (320, 180), interpolation=cv2.INTER_AREA))
        if not kfs:
            continue
        sc = Scene(video=path, start=float(a), end=float(b), keyframes=kfs)
        sc.thumb = kfs[len(kfs) // 2]
        scenes.append(sc)
    cap.release()
    if progress:
        progress(1.0)
    return scenes
