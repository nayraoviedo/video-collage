"""Detección de caras para distinguir "persona hablando a cámara" de tomas de ambiente."""
from __future__ import annotations

import os
import sys

import cv2
import numpy as np

_cascade = None


def _model_path(name: str) -> str:
    base = getattr(sys, "_MEIPASS", None)  # dentro del ejecutable de PyInstaller
    here = os.path.join(base, "collage") if base else os.path.dirname(__file__)
    return os.path.join(here, "modelos", name)


def _get():
    global _cascade
    if _cascade is None:
        p = _model_path("haarcascade_frontalface_default.xml")
        if not os.path.exists(p) and hasattr(cv2, "data"):
            p = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
        c = cv2.CascadeClassifier(p)
        _cascade = c if not c.empty() else False
    return _cascade


def face_size(frames: list[np.ndarray]) -> float:
    """Fracción del cuadro que ocupa la cara más grande (mediana entre fotogramas)."""
    c = _get()
    if not c:
        return 0.0
    vals = []
    for f in frames:
        g = cv2.equalizeHist(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY))
        H, W = g.shape
        found = c.detectMultiScale(g, scaleFactor=1.1, minNeighbors=5, minSize=(max(20, H // 12),) * 2)
        vals.append(max((w * h for (_, _, w, h) in found), default=0) / float(W * H))
    return float(np.median(vals)) if vals else 0.0
