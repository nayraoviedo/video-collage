"""Huellas (vectores) de cada escena para poder medir qué tan parecidas son.

Dos modos:
  * "visual"    – siempre disponible. Color, iluminación y composición.
  * "semantico" – opcional, usa el modelo CLIP (pip install open_clip_torch torch).
                  Entiende el contenido: "una playa", "un perro", "gente bailando"...
                  Permite además guiar la historia con un tema escrito.
"""
from __future__ import annotations

import cv2
import numpy as np

_clip = None  # (model, preprocess, tokenizer, torch, device)


def clip_available() -> bool:
    try:
        import open_clip  # noqa: F401
        import torch  # noqa: F401
        return True
    except Exception:
        return False


def _load_clip():
    global _clip
    if _clip is None:
        import open_clip
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model, _, preprocess = open_clip.create_model_and_transforms(
            "ViT-B-32", pretrained="laion2b_s34b_b79k", device=device)
        model.eval()
        tokenizer = open_clip.get_tokenizer("ViT-B-32")
        _clip = (model, preprocess, tokenizer, torch, device)
    return _clip


def _l2(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    return v / n if n > 1e-9 else v


def visual_feature(frames: list[np.ndarray]) -> np.ndarray:
    parts_color, parts_layout, parts_grid = [], [], []
    for f in frames:
        hsv = cv2.cvtColor(f, cv2.COLOR_BGR2HSV)
        h = cv2.calcHist([hsv], [0, 1, 2], None, [12, 4, 4], [0, 180, 0, 256, 0, 256]).flatten()
        parts_color.append(np.sqrt(h / (h.sum() + 1e-9)))  # raíz = Hellinger
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        g = cv2.resize(g, (16, 9), interpolation=cv2.INTER_AREA).astype(np.float32).flatten()
        g = (g - g.mean()) / (g.std() + 1e-6)
        parts_layout.append(g)
        lab = cv2.cvtColor(f, cv2.COLOR_BGR2LAB)
        grid = cv2.resize(lab, (3, 3), interpolation=cv2.INTER_AREA).astype(np.float32).flatten() / 255.0
        parts_grid.append(grid)
    color = _l2(np.mean(parts_color, axis=0))
    layout = _l2(np.mean(parts_layout, axis=0))
    grid = _l2(np.mean(parts_grid, axis=0) - 0.5)
    return _l2(np.concatenate([1.0 * color, 0.6 * layout, 0.8 * grid]).astype(np.float32))


def semantic_features(frame_lists: list[list[np.ndarray]], progress=None) -> np.ndarray:
    from PIL import Image
    model, preprocess, _, torch, device = _load_clip()
    out = []
    for i, frames in enumerate(frame_lists):
        imgs = [preprocess(Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))) for f in frames]
        with torch.no_grad():
            emb = model.encode_image(torch.stack(imgs).to(device)).float()
            emb = emb / emb.norm(dim=-1, keepdim=True)
            out.append(_l2(emb.mean(0).cpu().numpy()))
        if progress:
            progress((i + 1) / len(frame_lists))
    return np.array(out, dtype=np.float32)


def text_feature(text: str) -> np.ndarray:
    model, _, tokenizer, torch, device = _load_clip()
    with torch.no_grad():
        e = model.encode_text(tokenizer([text]).to(device)).float()
        e = e / e.norm(dim=-1, keepdim=True)
    return e[0].cpu().numpy()


def compute_features(scenes, mode: str = "visual", progress=None) -> None:
    """Rellena scene.feature para cada escena."""
    if mode == "semantico":
        embs = semantic_features([s.keyframes for s in scenes], progress)
        # Mezclamos un poco de información visual para que el ritmo de color fluya
        for s, e in zip(scenes, embs):
            s.feature = _l2(np.concatenate([e, 0.35 * visual_feature(s.keyframes)]))
    else:
        for i, s in enumerate(scenes):
            s.feature = visual_feature(s.keyframes)
            if progress:
                progress((i + 1) / len(scenes))
