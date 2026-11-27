"""Transcripción de la voz con Whisper (faster-whisper). Opcional.

pip install faster-whisper
Funciona sin internet una vez descargado el modelo. Los resultados se guardan
en caché, así que volver a analizar el mismo video es instantáneo.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys

MODELS = {
    "rápido (base)": "base",
    "equilibrado (small)": "small",
    "preciso (medium)": "medium",
    "máxima calidad (large-v3)": "large-v3",
}
LANGUAGES = {"Detectar automáticamente": None, "Español": "es", "English": "en",
             "Português": "pt", "Français": "fr", "Italiano": "it", "Deutsch": "de"}

_model = None
_model_key = None


def available() -> bool:
    try:
        import faster_whisper  # noqa: F401
        return True
    except Exception:
        return False


def cache_dir() -> str:
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA", os.path.expanduser("~"))
    else:
        base = os.environ.get("XDG_CACHE_HOME", os.path.expanduser("~/.cache"))
    d = os.path.join(base, "videocollage", "transcripciones")
    os.makedirs(d, exist_ok=True)
    return d


def _key(path: str, model: str, lang) -> str:
    st = os.stat(path)
    raw = f"{os.path.abspath(path)}|{st.st_size}|{int(st.st_mtime)}|{model}|{lang}"
    return hashlib.sha1(raw.encode()).hexdigest()


def _get_model(size: str):
    global _model, _model_key
    if _model_key != size:
        from faster_whisper import WhisperModel
        try:
            import ctranslate2
            cuda = ctranslate2.get_cuda_device_count() > 0
        except Exception:
            cuda = False
        if cuda:
            _model = WhisperModel(size, device="cuda", compute_type="float16")
        else:
            _model = WhisperModel(size, device="cpu", compute_type="int8")
        _model_key = size
    return _model


def transcribe(path: str, model: str = "small", language: str | None = None,
               log=print, progress=None) -> list[dict]:
    """Devuelve [{start, end, text, words: [[s, e, palabra], ...]}, ...]"""
    cf = os.path.join(cache_dir(), _key(path, model, language) + ".json")
    if os.path.exists(cf):
        with open(cf, encoding="utf-8") as fh:
            return json.load(fh)
    log(f"  Transcribiendo voz (Whisper {model})… la primera vez descarga el modelo")
    m = _get_model(model)
    segs, info = m.transcribe(path, language=language, word_timestamps=True,
                              vad_filter=True, beam_size=5)
    total = info.duration or 1.0
    if language is None:
        log(f"  Idioma detectado: {info.language}")
    out = []
    for sg in segs:
        words = [[float(w.start), float(w.end), w.word] for w in (sg.words or [])]
        out.append({"start": float(sg.start), "end": float(sg.end), "text": sg.text.strip(), "words": words})
        if progress:
            progress(min(1.0, sg.end / total))
    with open(cf, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False)
    return out


def assign_to_scenes(segments: list[dict], scenes) -> None:
    """Reparte las frases entre las escenas (de un mismo video) según su centro."""
    for sc in scenes:
        sc.segments = []
    for sg in segments:
        mid = (sg["start"] + sg["end"]) / 2
        for sc in scenes:
            if sc.start <= mid < sc.end:
                words = [w for w in sg["words"] if sc.start - 0.05 <= (w[0] + w[1]) / 2 <= sc.end + 0.05]
                sc.segments.append({
                    "start": max(sc.start, sg["start"]), "end": min(sc.end, sg["end"]),
                    "text": sg["text"] if len(words) == len(sg["words"]) else "".join(w[2] for w in words).strip(),
                    "words": words,
                    "partial": len(words) < len(sg["words"])})  # la frase empieza/acaba en otra escena
                break
