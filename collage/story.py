"""Arma la "historia": elige escenas, las agrupa en capítulos de escenas
parecidas y las ordena para que cada corte lleve a algo similar."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .scenes import Scene


@dataclass
class Clip:
    scene: Scene
    start: float
    end: float
    chapter: int
    link: float = 0.0  # similitud con el clip anterior (0-1)
    chapter_title: str = ""
    # Audio de otra fuente (voz en off del narrador) o silenciado
    audio_video: str | None = None
    audio_start: float | None = None
    audio_mute: bool = False
    audio_segments: list | None = None
    scene_idx: int = -1
    want: float | None = None   # duración "natural" antes de ajustarla al ritmo
    flash: bool = False         # flash blanco al empezar (golpe fuerte)

    @property
    def duration(self) -> float:
        return self.end - self.start

    def to_dict(self) -> dict:
        return {"video": self.scene.video, "start": self.start, "end": self.end,
                "scene_start": self.scene.start, "scene_end": self.scene.end,
                "chapter": self.chapter, "chapter_title": self.chapter_title, "link": self.link,
                "segments": self.scene.segments, "face": self.scene.face,
                "audio_video": self.audio_video, "audio_start": self.audio_start,
                "audio_mute": self.audio_mute, "audio_segments": self.audio_segments,
                "want": self.want, "flash": self.flash}

    def subtitle_words(self) -> list:
        """Palabras (inicio, fin, texto) dentro del clip, con tiempos relativos al clip."""
        out = []
        if self.audio_mute:
            return out
        if self.audio_video:
            segs, t0 = self.audio_segments or [], self.audio_start
        else:
            segs, t0 = self.scene.segments, self.start
        t1 = t0 + self.duration
        for sg in segs:
            for s, e, w in sg["words"]:
                if s >= t0 - 0.05 and e <= t1 + 0.05:
                    out.append((max(0.0, s - t0), min(self.duration, e - t0), w))
        return out


def similarity_matrix(scenes: list[Scene], topic_weight: float = 0.5) -> np.ndarray:
    """Parecido entre escenas: imagen y, si hay transcripción, lo que se dice."""
    F = np.array([s.feature for s in scenes], dtype=np.float32)
    S = F @ F.T
    if topic_weight > 0 and any(s.text_vec is not None for s in scenes):
        d = max(len(s.text_vec) for s in scenes if s.text_vec is not None)
        T = np.array([s.text_vec if s.text_vec is not None else np.zeros(d) for s in scenes], dtype=np.float32)
        has = np.linalg.norm(T, axis=1) > 0
        both = has[:, None] & has[None, :]
        S = np.where(both, (1 - topic_weight) * S + topic_weight * (T @ T.T), S)
    return S


def choose_span(sc: Scene, clip_len: float, respect_speech: bool = True) -> tuple[float, float]:
    """Elige qué parte de la escena usar.

    * Con transcripción: frases completas cuya duración se acerque a clip_len
      (se permite hasta un 60 % más para no dejar una frase a medias).
    * Solo con audio: ventana central con los bordes movidos a pausas.
    * Sin nada: ventana central.
    """
    L = min(clip_len, sc.duration)
    mid = (sc.start + sc.end) / 2
    a, b = max(sc.start, mid - L / 2), min(sc.end, mid + L / 2)
    if not respect_speech:
        return a, b
    segs = [g for g in sc.segments if g["end"] > g["start"]]
    if segs:
        best, best_score = None, -1e9
        for i in range(len(segs)):
            for j in range(i, len(segs)):
                s0, s1 = segs[i]["start"], segs[j]["end"]
                d = s1 - s0
                if d > clip_len * 1.6:
                    break
                score = -abs(d - clip_len) / clip_len
                if segs[j]["text"].rstrip()[-1:] in ".?!…":
                    score += 0.3
                if segs[i].get("partial") or segs[j].get("partial"):
                    score -= 0.8  # evita empezar o terminar con una frase cortada
                if best is None or score > best_score:
                    best, best_score = (s0, s1), score
        if best is None:
            # Una sola frase muy larga: cortar en el final de palabra más cercano a clip_len
            g = segs[0]
            ws = g["words"]
            end = g["start"] + clip_len
            if ws:
                ends = [w[1] for w in ws if w[1] - g["start"] >= clip_len * 0.6]
                if ends:
                    end = min(ends, key=lambda e: abs(e - (g["start"] + clip_len)))
            best = (g["start"], min(end, sc.end))
        pad = 0.15
        return max(sc.start, best[0] - pad), min(sc.end, best[1] + pad)
    au = sc.audio
    if au is not None and sc.speech > 0.15:
        a2 = au.snap(a, window=1.0, lo=sc.start, hi=a + L * 0.4)
        b2 = au.snap(b, window=1.5, lo=a2 + L * 0.6, hi=sc.end)
        if b2 - a2 >= 0.5:
            return a2, b2
    return a, b


def build_story(
    scenes: list[Scene],
    target_duration: float = 60.0,
    clip_len: float = 3.0,
    mix: float = 0.7,
    theme_scores: np.ndarray | None = None,
    chapters: int | None = None,
    variation: int = 0,
    topic_weight: float = 0.5,
    rhythm: float = 0.5,
    respect_speech: bool = True,
    eligible: list[bool] | None = None,
) -> list[Clip]:
    """
    target_duration: duración aproximada del collage final (segundos).
    clip_len:        cuánto dura como máximo cada trozo usado.
    mix:             0 = da igual el origen, 1 = alterna videos todo lo posible.
    theme_scores:    relevancia de cada escena con un tema escrito (modo semántico).
    chapters:        número de capítulos; None = automático.
    variation:       0 = resultado fijo; otro número = otra versión distinta.
    topic_weight:    0 = agrupa solo por imagen, 1 = solo por lo que se dice
                     (si hay transcripción).
    rhythm:          premio por alternar "persona hablando" y tomas de ambiente.
    respect_speech:  no cortar frases (usa pausas / transcripción).
    eligible:        qué escenas se pueden usar (None = todas).
    """
    if not scenes:
        return []
    S = similarity_matrix(scenes, topic_weight)
    n = len(scenes)
    videos = [s.video for s in scenes]

    # 1) Puntuación: cuánto se parece cada escena a alguna de OTRO video
    #    (si solo hay un video, a alguna escena no contigua).
    np.fill_diagonal(S, -1)
    link = np.zeros(n)
    multi = len(set(videos)) > 1
    for i in range(n):
        if multi:
            mask = np.array([v != videos[i] for v in videos])
        else:
            mask = np.abs(np.arange(n) - i) > 1
        link[i] = S[i, mask].max() if mask.any() else 0.0
    np.fill_diagonal(S, 1)

    rng = np.random.default_rng(variation) if variation else None
    score = link.copy()
    if rng is not None:
        score = score + rng.normal(0, 0.25, n)
    if theme_scores is not None:
        ts = (theme_scores - theme_scores.min()) / (np.ptp(theme_scores) + 1e-9)
        score = 0.4 * score + 0.6 * ts

    # 2) Selección de escenas hasta llenar la duración objetivo,
    #    repartiendo entre videos para que todos aparezcan.
    spans = [choose_span(s, clip_len, respect_speech) for s in scenes]
    lens = np.array([b - a for a, b in spans])
    per_video: dict[str, list[int]] = {}
    if eligible is not None:
        score = np.where(np.array(eligible), score, -np.inf)
    for i in np.argsort(-score):
        if not np.isfinite(score[i]):
            continue
        per_video.setdefault(videos[i], []).append(int(i))
    chosen: list[int] = []
    total = 0.0
    queues = list(per_video.values())
    while total < target_duration and any(queues):
        for q in queues:
            if q and total < target_duration:
                i = q.pop(0)
                chosen.append(i)
                total += lens[i]
    if not chosen:
        return []

    # 3) Ordenar: camino que pasa por todas las escenas elegidas maximizando
    #    la similitud entre cada escena y la siguiente (con premio por
    #    cambiar de video para el efecto collage).
    m = len(chosen)
    vid = np.array([videos[i] for i in chosen])
    E = S[np.ix_(chosen, chosen)] + 0.25 * mix * (vid[:, None] != vid[None, :])
    talk = np.array([scenes[i].talking_head for i in chosen])
    if rhythm > 0 and talk.any() and not talk.all():
        E = E + 0.15 * rhythm * (talk[:, None] != talk[None, :])
    if rng is not None:
        J = rng.normal(0, 0.05, (m, m))
        E = E + (J + J.T) / 2
    np.fill_diagonal(E, -1e9)

    def greedy(st):
        order, left = [st], set(range(m)) - {st}
        while left:
            cur = order[-1]
            nxt = max(left, key=lambda j: E[cur, j])
            order.append(nxt)
            left.discard(nxt)
        return order

    def total(o):
        return sum(E[o[i], o[i + 1]] for i in range(len(o) - 1))

    if theme_scores is not None:
        starts = [int(np.argmax(theme_scores[chosen]))]
    elif rng is not None:
        starts = [int(rng.integers(m))]
    else:
        starts = list(range(m)) if m <= 40 else list(np.random.default_rng(variation).choice(m, 40, replace=False))
    order = max((greedy(int(st)) for st in starts), key=total)

    # Mejora 2-opt (invierte tramos si eso mejora los enlaces)
    fixed_first = theme_scores is not None or rng is not None
    improved, passes = True, 0
    while improved and passes < 20 and m > 3:
        improved, passes = False, passes + 1
        for i in range(1 if fixed_first else 0, m - 2):
            for j in range(i + 2, m):
                a, b = order[i], order[i + 1]
                c = order[j]
                d = order[j + 1] if j + 1 < m else None
                old = E[a, b] + (E[c, d] if d is not None else 0)
                new = E[a, c] + (E[b, d] if d is not None else 0)
                if new > old + 1e-6:
                    order[i + 1:j + 1] = order[i + 1:j + 1][::-1]
                    improved = True
        if not fixed_first and m > 3:
            # el inicio también puede invertirse
            for j in range(1, m - 1):
                if E[order[0], order[j + 1]] > E[order[j], order[j + 1]] + 1e-6:
                    order[:j + 1] = order[:j + 1][::-1]
                    improved = True

    # 4) Capítulos: se corta la cadena en los enlaces más débiles
    links = [S[chosen[order[i]], chosen[order[i + 1]]] for i in range(m - 1)]
    k = chapters or int(np.clip(round(m / 5), 1, 12))
    k = max(1, min(k, m))
    breaks = set(np.argsort(links)[: k - 1].tolist()) if k > 1 else set()

    clips: list[Clip] = []
    ch = 0
    for pos, oi in enumerate(order):
        i = chosen[oi]
        sc = scenes[i]
        a, b = spans[i]
        link_v = float(links[pos - 1]) if pos > 0 else 1.0
        clips.append(Clip(sc, a, b, ch, link_v))
        if pos in breaks:
            ch += 1
    name_chapters(clips, scenes)
    return clips


def name_chapters(clips: list[Clip], scenes: list[Scene] | None = None) -> None:
    """Pone a cada capítulo un título con las palabras más dichas en él."""
    from .textsim import keywords
    all_texts = [s.text for s in (scenes or [c.scene for c in clips])]
    if not any(all_texts):
        return
    for ch in sorted({c.chapter for c in clips}):
        cl = [c for c in clips if c.chapter == ch]
        heard = [" ".join(w for _, _, w in c.subtitle_words()) for c in cl]  # lo que realmente se oye
        kw = keywords([t for t in heard if t.strip()], all_texts, k=3)
        for c in cl:
            c.chapter_title = ", ".join(kw)
