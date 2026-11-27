"""Une todos los pasos: audio -> escenas -> voz -> caras -> huellas -> historia."""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np

from . import faces, features, onecreator, textsim, transcribe
from .audio import analyze_audio
from .scenes import detect_scenes
from .story import build_story


@dataclass
class AnalysisOptions:
    sensitivity: float = 0.5        # 0..1, más alto = más cortes
    mode: str = "visual"            # "visual" | "semantico"
    respect_speech: bool = True     # cortar en pausas de la voz
    transcribe: bool = False        # Whisper
    whisper_model: str = "small"
    language: str | None = None
    clip_len: float = 3.0           # para decidir cuánto partir las tomas largas

    def key(self):
        return (round(self.sensitivity, 2), self.mode, self.respect_speech, self.transcribe,
                self.whisper_model if self.transcribe else None, self.language if self.transcribe else None,
                round(self.clip_len, 1))


def analyze(videos: list[str], opts: AnalysisOptions | None = None, log=print, progress=None):
    opts = opts or AnalysisOptions()
    videos = [os.path.abspath(v) for v in videos]
    threshold = 0.6 - 0.45 * opts.sensitivity
    # Con voz, las escenas pueden ser más largas: luego se elige la frase que cabe
    max_len = max(8.0, opts.clip_len * 2.5) if opts.respect_speech else 8.0
    scenes = []
    n = len(videos)
    # Reparto de la barra de progreso
    w_det, w_tr = (0.35, 0.45) if opts.transcribe else (0.7, 0.0)

    def P(base, span):
        return (lambda p: progress(base + span * p)) if progress else None

    for k, v in enumerate(videos):
        log(f"[{k + 1}/{n}] {v}")
        ainfo = analyze_audio(v) if (opts.respect_speech or opts.transcribe) else None
        snap = ainfo.snap if (ainfo and opts.respect_speech) else None
        found = detect_scenes(v, threshold=threshold, max_len=max_len, snap=snap,
                              progress=P(w_det * k / n, w_det / n))
        log(f"  {len(found)} escenas")
        for sc in found:
            sc.audio = ainfo
            sc.speech = ainfo.speech_ratio(sc.start, sc.end) if ainfo else 0.0
            sc.face = faces.face_size(sc.keyframes)
        if opts.transcribe and found:
            try:
                segs = transcribe.transcribe(v, opts.whisper_model, opts.language, log=log,
                                             progress=P(w_det + w_tr * k / n, w_tr / n))
                transcribe.assign_to_scenes(segs, found)
                log(f"  {len(segs)} frases transcritas")
            except Exception as e:
                log(f"  No se pudo transcribir: {e}")
        scenes.extend(found)
    if not scenes:
        raise RuntimeError("No se encontraron escenas en los videos.")

    caras = sum(1 for s in scenes if s.talking_head)
    log(f"Escenas con alguien hablando a cámara: {caras} de {len(scenes)}")
    log("Comparando escenas …" + (" (modelo CLIP)" if opts.mode == "semantico" else ""))
    features.compute_features(scenes, mode=opts.mode, progress=P(w_det + w_tr, 1 - w_det - w_tr))

    texts = [s.text for s in scenes]
    if any(texts):
        log("Comparando lo que se dice en cada escena …")
        V = textsim.embed(texts)
        for s, v in zip(scenes, V):
            s.text_vec = v
    return scenes


def theme_scores(scenes, theme: str | None, mode: str):
    """Relevancia de cada escena con un tema escrito (por imagen y/o por lo que se dice)."""
    if not theme:
        return None
    parts = []
    if mode == "semantico":
        t = features.text_feature(theme)
        d = len(t)
        parts.append(np.array([float(s.feature[:d] @ t) for s in scenes]))
    texts = [s.text for s in scenes]
    if any(texts):
        V = textsim.embed(texts, extra=[theme])
        parts.append(V[:-1] @ V[-1])
    if not parts:
        return None
    norm = [(p - p.min()) / (np.ptp(p) + 1e-9) for p in parts]
    return np.mean(norm, axis=0)


def make_story(scenes, theme=None, mode="visual", narrators=None, voiceover=True, broll=0.45, log=None, **kw):
    """narrators: conjunto de videos del narrador (modo "un solo creador"), o None."""
    ts = theme_scores(scenes, theme, mode)
    if narrators:
        return onecreator.build_one_creator(
            scenes, set(narrators), target_duration=kw.get("target_duration", 60.0),
            clip_len=kw.get("clip_len", 3.0), broll=broll, topic_weight=kw.get("topic_weight", 0.5),
            theme_scores=ts, respect_speech=kw.get("respect_speech", True), voiceover=voiceover,
            chapters=kw.get("chapters"), variation=kw.get("variation", 0), log=log)
    return build_story(scenes, theme_scores=ts, **kw)
