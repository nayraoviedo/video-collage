"""Cortes al ritmo de la música.

1. Detecta los golpes (beats) de la canción: fuerza de ataques (spectral flux) →
   tempo por autocorrelación → seguimiento de beats por programación dinámica.
2. Marca los golpes fuertes (el "1" de cada compás) y la energía de cada parte.
3. Ajusta la duración de cada clip para que todos los cortes caigan en un beat.
   En modo automático, las partes intensas de la canción tienen cortes más
   rápidos y las tranquilas, más lentos.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SR = 22050
HOP = 512
NFFT = 2048

EVERY = {
    "Automático (según la energía)": 0,
    "Cada golpe": 1,
    "Cada 2 golpes": 2,
    "Cada 4 golpes (un compás)": 4,
    "Cada 8 golpes": 8,
}


@dataclass
class BeatInfo:
    bpm: float
    beats: np.ndarray        # tiempos de cada beat (s)
    strong: np.ndarray       # bool: es golpe fuerte (inicio de compás)
    energy: np.ndarray       # 0..1, intensidad de la canción en cada beat
    duration: float

    def grid(self, total: float):
        """Beats repetidos si la música se repite en bucle hasta cubrir `total` s."""
        bs, st, en = [self.beats], [self.strong], [self.energy]
        k = 1
        while self.duration > 0 and bs[-1][-1] < total and k < 200:
            bs.append(self.beats + k * self.duration)
            st.append(self.strong)
            en.append(self.energy)
            k += 1
        return np.concatenate(bs), np.concatenate(st), np.concatenate(en)


_cache: dict[str, BeatInfo] = {}


def _onset_envelope(x: np.ndarray):
    n = 1 + (len(x) - NFFT) // HOP
    if n < 10:
        raise RuntimeError("La música es demasiado corta")
    idx = np.arange(NFFT)[None, :] + HOP * np.arange(n)[:, None]
    win = np.hanning(NFFT).astype(np.float32)
    mags = []
    for a in range(0, n, 2000):  # por bloques para no usar mucha memoria
        mags.append(np.abs(np.fft.rfft(x[idx[a:a + 2000]] * win, axis=1)).astype(np.float32))
    S = np.log1p(1000 * np.concatenate(mags))
    flux = np.maximum(0, np.diff(S, axis=0))
    freqs = np.fft.rfftfreq(NFFT, 1 / SR)
    full = flux.sum(1)
    low = flux[:, freqs < 200].sum(1)  # bombo / bajo → golpes fuertes
    rms = np.sqrt((x[idx[:, ::4]] ** 2).mean(1))[1:]

    def norm(o):
        k = int(1.0 * SR / HOP)
        local = np.convolve(o, np.ones(k) / k, mode="same")
        o = np.maximum(0, o - local)
        return o / (o.max() + 1e-9)
    return norm(full), norm(low), rms


def _tempo(onset: np.ndarray) -> float:
    fps = SR / HOP
    o = onset - onset.mean()
    ac = np.correlate(o, o, mode="full")[len(o) - 1:]
    lags = np.arange(len(ac))
    bpm = 60 * fps / np.maximum(lags, 1)
    ok = (bpm >= 60) & (bpm <= 200)
    prior = np.exp(-0.5 * (np.log2(bpm / 120.0) / 0.9) ** 2)  # preferencia suave por ~120 BPM
    score = np.where(ok, ac * prior, -np.inf)
    lag = int(np.argmax(score))
    # Refinamiento con interpolación parabólica
    if 1 <= lag < len(ac) - 1:
        a, b, c = ac[lag - 1], ac[lag], ac[lag + 1]
        den = a - 2 * b + c
        lag = lag + (0.5 * (a - c) / den if den != 0 else 0)
    return 60 * fps / lag


def _comb(onset: np.ndarray, bpm: float) -> float:
    """Qué tan bien encaja una rejilla de beats a este tempo (mejor fase)."""
    P = 60 * (SR / HOP) / bpm
    n = len(onset)
    best = 0.0
    for ph in np.arange(0, P, 0.5):
        idx = np.round(ph + P * np.arange(int((n - ph) / P))).astype(int)
        idx = idx[idx < n]
        if len(idx):
            # máximo en ±1 frame para tolerar pequeñas variaciones
            v = np.maximum(onset[idx], onset[np.minimum(idx + 1, n - 1)]).mean()
            best = max(best, v)
    return best


def _refine_tempo(onset: np.ndarray, bpm: float) -> float:
    cands = [b for b in (bpm, bpm * 2, bpm / 2) if 60 <= b <= 210]
    best, best_s = bpm, -1.0
    for c in cands:
        for b in np.arange(c * 0.97, c * 1.03, c * 0.0015):
            prior = np.exp(-0.5 * (np.log2(b / 120.0) / 1.0) ** 2)
            sc = _comb(onset, b) * (0.7 + 0.3 * prior)
            if sc > best_s:
                best, best_s = b, sc
    return float(best)


def _attack_shift(x: np.ndarray, beats: np.ndarray) -> float:
    """Corrección fina: dónde está realmente el ataque del sonido cerca de cada beat
    (la ventana de análisis lo adelanta unos ms). Devuelve el desfase típico."""
    h = int(SR * 0.004)
    n = len(x) // h
    env = np.sqrt((x[: n * h].reshape(n, h) ** 2).mean(1))
    env = np.convolve(env, np.ones(3) / 3, mode="same")
    d = np.diff(np.log(env + 1e-4))
    shifts = []
    for b in beats:
        c = int(b * SR / h)
        a0, a1 = max(0, c - 20), min(len(d), c + 25)  # -80 ms … +100 ms
        if a1 - a0 < 5:
            continue
        k = a0 + int(np.argmax(d[a0:a1]))
        if d[k] > 0.3:
            shifts.append((k + 1) * h / SR - b)
    return float(np.median(shifts)) if len(shifts) >= 8 else 0.0


def _track(onset: np.ndarray, bpm: float, tightness: float = 60.0) -> np.ndarray:
    fps = SR / HOP
    period = 60 * fps / bpm
    n = len(onset)
    score = onset.copy()
    back = -np.ones(n, dtype=int)
    lo, hi = int(round(period / 2)), int(round(period * 2))
    for t in range(lo, n):
        ps = np.arange(max(0, t - hi), t - lo + 1)
        if len(ps) == 0:
            continue
        pen = -tightness * np.log((t - ps) / period) ** 2
        cand = score[ps] + pen
        k = int(np.argmax(cand))
        if cand[k] > 0:
            score[t] = onset[t] + cand[k]
            back[t] = ps[k]
    # Último beat: el mejor puntaje cerca del final
    tail = max(0, n - int(period * 2))
    t = tail + int(np.argmax(score[tail:]))
    out = []
    while t >= 0:
        out.append(t)
        t = back[t]
    # flux[i] compara los fotogramas i e i+1 → su tiempo es el centro del fotograma i+1
    return (np.array(out[::-1]) + 1) * HOP / SR + (NFFT / 2) / SR


def analyze_music(path: str, log=None) -> BeatInfo:
    if path in _cache:
        return _cache[path]
    from .audio import load_audio
    x = load_audio(path, sr=SR)
    if len(x) < SR * 2:
        raise RuntimeError("No se pudo leer la música (o dura menos de 2 s)")
    onset, low, rms = _onset_envelope(x)
    bpm = _refine_tempo(onset, _tempo(onset))
    beats = _track(onset, bpm)
    beats = beats + _attack_shift(x, beats)
    beats = beats[beats >= 0]
    fps = SR / HOP
    fr = np.clip((beats * fps).astype(int), 0, len(onset) - 1)
    # Golpes fuertes: la fase (de 4) con más bombo/bajo
    win = 2
    lowv = np.array([low[max(0, f - win):f + win + 1].max() for f in fr])
    phase = int(np.argmax([lowv[p::4].mean() if len(lowv[p::4]) else 0 for p in range(4)]))
    strong = (np.arange(len(beats)) - phase) % 4 == 0
    # Energía por beat (suavizada sobre ~2 compases), normalizada 0..1
    e = np.array([rms[max(0, f - int(fps / 2)):f + int(fps / 2)].mean() if len(rms) else 0 for f in fr])
    k = 8
    e = np.convolve(e, np.ones(k) / k, mode="same")
    e = (e - np.percentile(e, 10)) / (np.percentile(e, 95) - np.percentile(e, 10) + 1e-9)
    info = BeatInfo(bpm=float(bpm), beats=beats, strong=strong, energy=np.clip(e, 0, 1),
                    duration=len(x) / SR)
    if log:
        log(f"Música: {bpm:.0f} BPM, {len(beats)} golpes")
    _cache[path] = info
    return info


def fit_clips(clips, info: BeatInfo, every: int = 0, flash: bool = False, min_len: float = 0.35) -> list:
    """Ajusta los clips (en su lugar) para que cada corte caiga en un beat.

    every: 0 = automático según la energía; si no, cada cuántos golpes cortar.
    Devuelve la lista de clips usados (los que no caben se quitan).
    """
    if not clips:
        return clips
    total_guess = sum(max(c.duration, 0.5) for c in clips) * 1.5 + 10
    B, ST, EN = info.grid(total_guess)
    period = 60.0 / info.bpm
    out = []
    t = 0.0
    bi = 0  # índice del beat donde está el cursor (o el siguiente)
    for c in clips:
        if c.want is None:
            c.want = c.duration
        while bi < len(B) and B[bi] <= t + 1e-3:
            bi += 1
        if bi >= len(B):
            break
        # Cuántos golpes debería durar este clip
        if every:
            n_beats = every
        else:
            n_beats = max(1, int(round(c.want / period)))
            e = EN[min(bi, len(EN) - 1)]
            if e > 0.75:
                n_beats = max(1, min(n_beats, 2))      # parte intensa: cortes rápidos
            elif e < 0.3:
                n_beats = max(n_beats, 4)               # parte tranquila: planos largos
            # Redondear a 1, 2, 4 u 8 golpes (suena más "musical")
            n_beats = min((1, 2, 4, 8), key=lambda q: abs(q - n_beats))
        # El primer clip llega hasta el primer beat que cumpla la duración mínima
        room = c.scene.end - c.scene.start
        chosen = None
        for nb in sorted({n_beats, max(1, n_beats // 2), 1}, reverse=True):
            j0 = bi + nb - 1
            # Cortes de 4 u 8 golpes (y el primero): que caigan en el "1" del compás
            js = [j0]
            if nb >= 4 or not out:
                near = [j for j in range(max(bi, j0 - 2), j0 + 3) if j < len(ST) and ST[j]]
                js = sorted(near, key=lambda j: abs(j - j0)) + [j0]
            for j in js:
                if j >= len(B):
                    continue
                L = B[j] - t
                if L >= min_len and L <= room + 1e-3:
                    chosen = (j, L)
                    break
            if chosen:
                break
        if chosen is None:
            continue  # la escena es demasiado corta para un golpe: se salta
        j, L = chosen
        # Mantener el centro del tramo elegido, dentro de la escena
        mid = (c.start + c.end) / 2 if c.end > c.start else c.start
        a = min(max(c.scene.start, mid - L / 2), c.scene.end - L)
        c.start, c.end = a, a + L
        # Flash si el clip empieza justo en un golpe fuerte
        # (solo en las partes intensas, para que no canse)
        c.flash = bool(flash and out and bi > 0 and ST[bi - 1] and abs(B[bi - 1] - t) < 1e-6
                       and EN[bi - 1] >= 0.5)
        out.append(c)
        t = B[j]
        bi = j + 1
    return out
