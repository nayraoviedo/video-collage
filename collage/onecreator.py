"""Modo "un solo creador": que dos (o más) vlogs de personas distintas parezcan
grabados por una sola.

Idea (lo mismo que haría un editor):
  * Una persona es el NARRADOR: es la única que sale hablando a cámara y la
    única voz que se escucha.
  * Los otros vlogs aportan TOMAS DE APOYO (lugares, comida, paisaje...):
    se descartan las escenas donde sale la cara de la otra persona y se
    quita su voz.
  * Sobre esas tomas sigue sonando la voz del narrador (voz en off / "L-cut"),
    continuando lo que estaba diciendo.
  * Se igualan los colores de las otras cámaras a la del narrador (color.py).
"""
from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------- narrador
def guess_narrator(scenes) -> str | None:
    """El video con más tiempo de 'persona hablando a cámara' (o con más voz)."""
    if not scenes:
        return None
    score: dict[str, float] = {}
    for s in scenes:
        score.setdefault(s.video, 0.0)
        score[s.video] += s.duration * (s.speech + (2.0 if s.talking_head else 0.0))
    return max(score, key=score.get)


def allowed(scene, narrators: set[str]) -> bool:
    """Escenas de los otros vlogs: solo si no sale una cara grande (la otra persona)."""
    return scene.video in narrators or scene.face < 0.015


def _voice(c, v, t, limit, au, segs) -> float | None:
    """Pone como audio del clip c la voz del narrador desde t (sin pasar de `limit`).
    Ajusta la duración del clip para terminar en una pausa. Devuelve el nuevo t."""
    L = c.duration
    if limit - t < 1.0:
        return None
    end = min(t + L, limit)
    if au is not None:
        end = au.snap(end, window=1.5, lo=t + min(1.0, (limit - t)), hi=limit)
        if au.speech_ratio(t, end) < 0.25:
            return None  # el narrador no habla en ese tramo
    new_len = end - t
    if new_len < 0.8:
        return None
    if c.start + new_len <= c.scene.end:
        c.end = c.start + new_len
    elif c.scene.end - new_len >= c.scene.start:
        c.start, c.end = c.scene.end - new_len, c.scene.end
    else:
        new_len = c.duration
        end = t + new_len
    c.audio_video, c.audio_start, c.audio_mute = v, t, False
    c.audio_segments = [g for g in segs if g["end"] > t and g["start"] < end]
    return end


def build_one_creator(scenes, narrators: set[str], target_duration: float = 60.0, clip_len: float = 3.0,
                      broll: float = 0.45, topic_weight: float = 0.5, theme_scores=None,
                      respect_speech: bool = True, voiceover: bool = True, chapters: int | None = None,
                      variation: int = 0, log=None):
    """Historia contada por el narrador (en orden cronológico) con tomas de apoyo
    de los otros vlogs intercaladas y la voz del narrador sonando encima."""
    from .story import Clip, choose_span, name_chapters, similarity_matrix

    S = similarity_matrix(scenes, topic_weight)
    rng = np.random.default_rng(variation) if variation else None
    idx_n = [i for i, s in enumerate(scenes) if s.video in narrators]
    idx_b = [i for i, s in enumerate(scenes) if s.video not in narrators and allowed(s, narrators)]
    if log:
        hidden = sum(1 for s in scenes if s.video not in narrators and not allowed(s, narrators))
        if hidden:
            log(f"Se descartan {hidden} escenas donde sale la cara de otra persona.")
    if not idx_n:
        raise RuntimeError("El narrador elegido no tiene escenas.")
    spans = {i: choose_span(scenes[i], clip_len, respect_speech) for i in idx_n + idx_b}

    # 1) Escenas del narrador: las que más "dicen" y tienen tomas de apoyo parecidas
    sc = np.zeros(len(scenes))
    for i in idx_n:
        s = scenes[i]
        sc[i] = 0.5 * s.speech + (0.3 if s.talking_head else 0.0)
        if idx_b:
            sc[i] += 0.6 * S[i, idx_b].max()
        if theme_scores is not None:
            sc[i] += 1.0 * theme_scores[i]
        if rng is not None:
            sc[i] += rng.normal(0, 0.2)
    budget_n = target_duration * (1 - (broll if idx_b else 0.0))
    chosen, tot = [], 0.0
    ranked = sorted(idx_n, key=lambda i: -sc[i])
    # 1ª pasada: deja huecos entre clips del narrador (su voz ahí servirá de voz en off)
    gap_needed = 2.0 if (voiceover and idx_b) else 0.0
    for strict in (True, False):
        for i in ranked:
            if tot >= (budget_n if strict else budget_n * 0.85) or i in chosen:
                continue
            a0, b0 = spans[i]
            if strict and gap_needed and any(
                    scenes[j].video == scenes[i].video and a0 < spans[j][1] + gap_needed and spans[j][0] < b0 + gap_needed
                    for j in chosen):
                continue
            chosen.append(i)
            tot += b0 - a0
    # Orden cronológico: así la historia avanza como el vlog del narrador
    order_v = {v: k for k, v in enumerate(dict.fromkeys(scenes[i].video for i in idx_n))}
    chosen.sort(key=lambda i: (order_v[scenes[i].video], spans[i][0]))

    # 2) Tomas de apoyo entre clips del narrador
    budget_b = max(0.0, target_duration - tot)
    per_gap = budget_b / max(1, len(chosen))
    used_b: set[int] = set()
    by_video: dict[str, list] = {}
    for s in scenes:
        by_video.setdefault(s.video, []).append(s)
    clips = []
    prev_b_video = None
    n_vo = 0
    for k, i in enumerate(chosen):
        s = scenes[i]
        a, b = spans[i]
        clips.append(Clip(s, a, b, 0, float(S[clips[-1].scene_idx, i]) if clips else 1.0))
        clips[-1].scene_idx = i
        if not idx_b or per_gap < 0.8:
            continue
        nxt = chosen[k + 1] if k + 1 < len(chosen) else None
        # Voz libre del narrador: desde el fin de este clip hasta el inicio del siguiente
        v = s.video
        dur_v = max(x.end for x in by_video[v])
        limit = spans[nxt][0] if (nxt is not None and scenes[nxt].video == v) else dur_v
        t = b
        au = s.audio
        segs = [g for x in by_video[v] for g in x.segments]
        filled = 0.0
        while filled < per_gap * 0.8 and sum(c.duration for c in clips) < target_duration * 1.05:
            # La toma de apoyo más parecida a lo que el narrador va a decir encima
            # (la escena del narrador que corresponde a ese momento); si no hay voz, al clip actual
            i_t = next((q for q in idx_n if scenes[q].video == v and scenes[q].start <= t < scenes[q].end), None)
            ref = S[i_t] if (voiceover and i_t is not None and t < limit - 1.0) else S[i]
            if nxt is not None:
                ref = 0.75 * ref + 0.25 * S[nxt]
            cands = [j for j in idx_b if j not in used_b]
            if not cands:
                break
            def val(j):
                bonus = 0.05 if scenes[j].video != prev_b_video else 0.0
                noise = rng.normal(0, 0.05) if rng is not None else 0.0
                return ref[j] + bonus + noise
            j = max(cands, key=val)
            used_b.add(j)
            ja, jb = spans[j]
            c = Clip(scenes[j], ja, jb, 0, float(ref[j]))
            c.scene_idx = j
            c.audio_mute = True  # nunca se oye la voz del otro vlogger
            if voiceover:
                t2 = _voice(c, v, t, limit, au, segs)
                if t2 is not None:
                    t = t2
                    n_vo += 1
            clips.append(c)
            filled += c.duration
            prev_b_video = scenes[j].video
    if log:
        nb = sum(1 for c in clips if c.scene.video not in narrators)
        log(f"Historia: {len(clips) - nb} clips del narrador + {nb} tomas de apoyo "
            f"({n_vo} con su voz en off).")

    # 3) Capítulos: cortes donde cambia el tema entre clips del narrador
    nar = [k for k, c in enumerate(clips) if c.scene.video in narrators]
    links = [S[clips[nar[q]].scene_idx, clips[nar[q + 1]].scene_idx] for q in range(len(nar) - 1)]
    kch = chapters or int(np.clip(round(len(nar) / 4), 1, 12))
    kch = max(1, min(kch, len(nar)))
    breaks = {nar[q + 1] for q in np.argsort(links)[: kch - 1]} if kch > 1 and links else set()
    ch = 0
    for k, c in enumerate(clips):
        if k in breaks:
            ch += 1
        c.chapter = ch
    name_chapters(clips, scenes)
    return clips
