"""Parecido entre lo que se dice en cada escena (para agrupar por tema).

Usa sentence-transformers si está instalado (entiende sinónimos y varios
idiomas); si no, un TF-IDF propio que no necesita nada extra.
"""
from __future__ import annotations

import re
import unicodedata

import numpy as np

STOP = set("""
a al algo algun alguna algunas alguno algunos ante antes aqui asi aun aunque bien cada casi como con contra cosa
cosas cual cuando de del desde donde dos el ella ellas ellos en entonces entre era eran eres es esa esas ese eso
esos esta estaba estado estamos estan estar estas este esto estos estoy fue fueron ha hace hacer hacia han has hasta
hay he la las le les lo los mas me mi mis mismo mucho muy nada ni no nos nosotros o otra otro para pero poco por porque
que quien se sea ser si sido sin sobre solo son su sus tambien tan tanto te tenemos tener tengo ti tiene tienen todo
todos tu tus un una uno unos usted va vamos van ver vez y ya yo bueno pues osea eh este ok okay chicos hola gracias
ahi alla aca bueno verdad entonces tipo nada digamos sea sí
the a an and or but if of to in on at for with is are was were be been it this that these those i you he she we they
me my your our so just like really very yeah oh um uh okay ok do did does not no have has had what there here get got
going gonna know think can will would well right now then out up all about some one
""".split())


def _norm(t: str) -> str:
    t = unicodedata.normalize("NFD", t.lower())
    return "".join(c for c in t if unicodedata.category(c) != "Mn")


def tokens(text: str) -> list[str]:
    ws = re.findall(r"[a-zñ]{3,}", _norm(text))
    return [w[:6] for w in ws if w not in STOP]  # recorte = "raíz" sencilla (plural, género)


_st = None


def _sentence_model():
    global _st
    if _st is None:
        from sentence_transformers import SentenceTransformer
        _st = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
    return _st


def st_available() -> bool:
    try:
        import sentence_transformers  # noqa: F401
        return True
    except Exception:
        return False


def embed(texts: list[str], extra: list[str] | None = None) -> np.ndarray:
    """Vectores normalizados; los textos vacíos dan vector cero.
    `extra` se incluye para construir el vocabulario (p. ej. el tema escrito)."""
    allt = texts + (extra or [])
    if st_available():
        try:
            v = _sentence_model().encode([t or " " for t in allt], normalize_embeddings=True)
            v = np.asarray(v, dtype=np.float32)
            for i, t in enumerate(allt):
                if not t.strip():
                    v[i] = 0
            return v
        except Exception:
            pass
    toks = [tokens(t) for t in allt]
    vocab = {}
    for ts in toks:
        for w in set(ts):
            vocab[w] = vocab.get(w, 0) + 1
    vocab = {w: c for w, c in vocab.items() if c >= 1}
    idx = {w: i for i, w in enumerate(vocab)}
    if not idx:
        return np.zeros((len(allt), 1), dtype=np.float32)
    n = len(allt)
    idf = np.array([np.log((1 + n) / (1 + vocab[w])) + 1 for w in idx], dtype=np.float32)
    M = np.zeros((n, len(idx)), dtype=np.float32)
    for i, ts in enumerate(toks):
        for w in ts:
            M[i, idx[w]] += 1
    M = np.log1p(M) * idf
    norms = np.linalg.norm(M, axis=1, keepdims=True)
    return M / np.where(norms > 0, norms, 1)


def keywords(texts: list[str], all_texts: list[str], k: int = 3) -> list[str]:
    """Palabras que mejor describen un grupo de textos frente al resto."""
    df: dict[str, int] = {}
    originals: dict[str, dict[str, int]] = {}
    for t in all_texts:
        for w in set(tokens(t)):
            df[w] = df.get(w, 0) + 1
    tf: dict[str, int] = {}
    for t in texts:
        for raw in re.findall(r"\w{3,}", t.lower()):
            r = tokens(raw)
            if not r:
                continue
            w = r[0]
            tf[w] = tf.get(w, 0) + 1
            originals.setdefault(w, {}).setdefault(raw, 0)
            originals[w][raw] += 1
    N = len(all_texts) or 1
    scored = sorted(tf, key=lambda w: -tf[w] * np.log((1 + N) / (1 + df.get(w, 0))))
    out = []
    for w in scored[:k]:
        if tf[w] < 2 and len(texts) > 1:
            continue
        out.append(max(originals[w], key=originals[w].get))
    return out
