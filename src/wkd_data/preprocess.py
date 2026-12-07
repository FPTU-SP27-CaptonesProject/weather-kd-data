"""The shared geometric preprocessing (letterbox) used by teachers and student alike."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class LetterboxInfo:
    scale: float
    pad_x: float
    pad_y: float
    orig_w: int
    orig_h: int
    size: int


def letterbox(img: np.ndarray, size: int, pad_value: int = 114) -> tuple[np.ndarray, LetterboxInfo]:
    """Resize keeping aspect ratio so the long side == size, pad (centered) to size x size."""
    h, w = img.shape[:2]
    scale = min(size / w, size / h)
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    resized = np.asarray(Image.fromarray(img).resize((nw, nh), Image.BILINEAR)) if (nw, nh) != (w, h) else img
    out = np.full((size, size, 3), pad_value, dtype=np.uint8)
    px, py = (size - nw) // 2, (size - nh) // 2
    out[py: py + nh, px: px + nw] = resized
    return out, LetterboxInfo(scale, float(px), float(py), w, h, size)


def boxes_to_letterbox(boxes: np.ndarray, info: LetterboxInfo) -> np.ndarray:
    b = np.asarray(boxes, dtype=np.float32).reshape(-1, 4).copy()
    b[:, [0, 2]] = b[:, [0, 2]] * info.scale + info.pad_x
    b[:, [1, 3]] = b[:, [1, 3]] * info.scale + info.pad_y
    return b


def boxes_from_letterbox(boxes: np.ndarray, info: LetterboxInfo) -> np.ndarray:
    b = np.asarray(boxes, dtype=np.float32).reshape(-1, 4).copy()
    b[:, [0, 2]] = (b[:, [0, 2]] - info.pad_x) / info.scale
    b[:, [1, 3]] = (b[:, [1, 3]] - info.pad_y) / info.scale
    b[:, [0, 2]] = b[:, [0, 2]].clip(0, info.orig_w)
    b[:, [1, 3]] = b[:, [1, 3]].clip(0, info.orig_h)
    return b
