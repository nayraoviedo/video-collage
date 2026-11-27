"""Análisis del audio: dónde hay voz y dónde hay pausas.

Sirve para no cortar a nadie a mitad de una frase: los cortes se mueven a la
pausa más cercana.
"""
from __future__ import annotations

import subprocess
from dataclasses import dataclass

import numpy as np

from .render import _NO_WINDOW, ffmpeg_exe, has_audio

SR = 16000
HOP = 0.02  # ventanas de 20 ms


@dataclass
class AudioInfo:
    voiced: np.ndarray          # bool por ventana de 20 ms
    pauses: list                # [(inicio, fin), ...] en segundos
    duration: float

    def speech_ratio(self, a: float, b: float) -> float:
        i, j = int(a / HOP), max(int(a / HOP) + 1, int(b / HOP))
        seg = self.voiced[i:j]
        return float(seg.mean()) if len(seg) else 0.0

    def snap(self, t: float, window: float = 1.2, lo: float | None = None, hi: float | None = None) -> float:
        """Mueve t al centro de la pausa más cercana (si hay una a menos de `window` s)."""
        best, bd = t, window
        for a, b in self.pauses:
            if b < t - window:
                continue
            if a > t + window:
                break
            c = min(max(t, a + 0.05), b - 0.05) if b - a > 0.1 else (a + b) / 2  # punto dentro de la pausa
            d = abs(c - t)
            if d < bd and (lo is None or c >= lo) and (hi is None or c <= hi):
                best, bd = c, d
        return best

    def in_pause(self, t: float) -> bool:
        return any(a <= t <= b for a, b in self.pauses)


def _fill_gaps(v: np.ndarray, max_gap: int) -> np.ndarray:
    v = v.copy()
    i, n = 0, len(v)
    while i < n:
        if not v[i]:
            j = i
            while j < n and not v[j]:
                j += 1
            if i > 0 and j < n and j - i < max_gap:
                v[i:j] = True
            i = j
        else:
            i += 1
    return v


def load_audio(path: str, sr: int = SR) -> np.ndarray:
    p = subprocess.run([ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-i", path, "-vn",
                        "-ac", "1", "-ar", str(sr), "-f", "s16le", "-"],
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=_NO_WINDOW)
    return np.frombuffer(p.stdout, dtype=np.int16).astype(np.float32) / 32768.0


def analyze_audio(path: str, min_pause: float = 0.25) -> AudioInfo | None:
    if not has_audio(path):
        return None
    x = load_audio(path)
    if len(x) < SR // 2:
        return None
    hop = int(SR * HOP)
    n = len(x) // hop
    fr = x[: n * hop].reshape(n, hop)
    db = 10 * np.log10((fr ** 2).mean(1) + 1e-10)
    # Umbral adaptativo: entre el ruido de fondo y el nivel típico de voz
    floor, loud = np.percentile(db, 10), np.percentile(db, 90)
    if loud - floor < 6:  # audio plano (música continua, silencio total…)
        voiced = np.ones(n, bool) if loud > -45 else np.zeros(n, bool)
    else:
        voiced = db > floor + 0.35 * (loud - floor)
    voiced = _fill_gaps(voiced, 6)  # huecos < 120 ms dentro de palabras

    pauses = []
    in_p, start = False, 0
    for i, v in enumerate(voiced):
        if not v and not in_p:
            in_p, start = True, i
        elif v and in_p:
            in_p = False
            if (i - start) * HOP >= min_pause:
                pauses.append((start * HOP, i * HOP))
    if in_p:
        pauses.append((start * HOP, n * HOP))
    if not pauses or pauses[0][0] > 0.01:
        pauses.insert(0, (0.0, 0.0))  # el inicio cuenta como punto de corte
    return AudioInfo(voiced=voiced, pauses=pauses, duration=n * HOP)
