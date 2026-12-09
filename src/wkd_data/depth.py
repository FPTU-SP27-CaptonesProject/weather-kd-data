"""Metric depth estimation and 16-bit PNG storage.

Production backend: Depth Anything V2 *Metric Outdoor* (Hugging Face
``transformers``), run once per selected source image.  The ``geometric``
backend (flat ground-plane prior) exists only for offline smoke tests and is
rejected by ``validate_release`` unless the release is marked as a fixture.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
from PIL import Image

LOG = logging.getLogger("wkd.depth")


def save_depth_png(depth_m: np.ndarray, path: str | Path, scale_m_per_unit: float) -> dict:
    """Store metric depth as uint16 PNG: value * scale = metres.  Returns metadata."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    max_m = 65535 * scale_m_per_unit
    q = np.clip(np.round(depth_m / scale_m_per_unit), 1, 65535).astype(np.uint16)
    Image.fromarray(q).save(path, format="PNG")
    return {
        "unit": "metre",
        "scale_m_per_unit": scale_m_per_unit,
        "dtype": "uint16",
        "min_m": float(depth_m.min()),
        "max_m": float(depth_m.max()),
        "median_m": float(np.median(depth_m)),
        "clipped_above_m": max_m,
        "height": int(depth_m.shape[0]),
        "width": int(depth_m.shape[1]),
    }


def load_depth_png(path_or_bytes, scale_m_per_unit: float) -> np.ndarray:
    import io

    if isinstance(path_or_bytes, (bytes, bytearray)):
        img = Image.open(io.BytesIO(path_or_bytes))
    else:
        img = Image.open(path_or_bytes)
    arr = np.asarray(img)
    if arr.dtype not in (np.uint16, np.int32, np.uint32, np.int64):
        raise ValueError(f"depth PNG must be 16-bit, got {arr.dtype}")
    return arr.astype(np.float32) * scale_m_per_unit


class GeometricDepth:
    """Flat-ground + sky prior.  ONLY for fixtures/smoke tests (no model download)."""

    name = "geometric"
    model_id = "geometric-ground-plane-v1"
    model_revision = "n/a"

    def __init__(self, max_depth_m: float = 200.0, horizon: float = 0.45, camera_height_m: float = 1.5, fov_deg: float = 60.0):
        self.max_depth_m = max_depth_m
        self.horizon = horizon
        self.camera_height_m = camera_height_m
        self.fov_deg = fov_deg

    def predict(self, images: list[Image.Image]) -> list[np.ndarray]:
        out = []
        for im in images:
            w, h = im.size
            f = (w / 2) / np.tan(np.deg2rad(self.fov_deg / 2))
            ys = np.arange(h, dtype=np.float32)[:, None] + 0.5
            dy = ys - self.horizon * h
            with np.errstate(divide="ignore"):
                d = np.where(dy > 0, self.camera_height_m * f / np.maximum(dy, 1e-3), self.max_depth_m)
            d = np.clip(d, 1.0, self.max_depth_m).astype(np.float32)
            out.append(np.repeat(d, w, axis=1))
        return out


class DepthAnythingMetric:
    """Depth Anything V2 Metric Outdoor via ``transformers`` (outputs metres)."""

    name = "depth_anything"

    def __init__(
        self,
        model_id: str = "depth-anything/Depth-Anything-V2-Metric-Outdoor-Large-hf",
        model_revision: str = "main",
        device: str = "auto",
        max_depth_m: float = 200.0,
        fp16: bool = True,
    ):
        import torch
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.model_id = model_id
        self.processor = AutoImageProcessor.from_pretrained(model_id, revision=model_revision)
        self.model = AutoModelForDepthEstimation.from_pretrained(model_id, revision=model_revision).to(device).eval()
        self.fp16 = fp16 and device.startswith("cuda")
        if self.fp16:
            self.model = self.model.half()
        self.max_depth_m = max_depth_m
        # record the resolved commit for provenance
        self.model_revision = getattr(self.model.config, "_commit_hash", None) or model_revision

    def predict(self, images: list[Image.Image]) -> list[np.ndarray]:
        import torch

        inputs = self.processor(images=images, return_tensors="pt").to(self.device)
        if self.fp16:
            inputs = {k: (v.half() if v.is_floating_point() else v) for k, v in inputs.items()}
        with torch.inference_mode():
            outputs = self.model(**inputs)
        sizes = [(im.size[1], im.size[0]) for im in images]
        post = self.processor.post_process_depth_estimation(outputs, target_sizes=sizes)
        res = []
        for p in post:
            d = p["predicted_depth"].float().cpu().numpy()
            res.append(np.clip(d, 0.1, self.max_depth_m).astype(np.float32))
        return res


# ------------------------------------------------------------------ sky masks (depth-fog-v2)
# Depth Anything V2 Metric Outdoor does NOT put the sky at its 80 m ceiling: on BDD clear images most sky pixels
# come out at 25-45 m, so a depth threshold cannot find the sky.  Fog needs it: in fog the sky is the
# atmospheric light itself (t = 0).  The production backend is a Cityscapes semantic-segmentation model.
class SegformerSky:
    """Sky mask from a Cityscapes-trained SegFormer (class ``sky``); returns a feathered weight in [0, 1]."""

    name = "segformer"

    def __init__(self, model_id: str = "nvidia/segformer-b2-finetuned-cityscapes-1024-1024", model_revision: str = "main",
                 device: str = "auto", fp16: bool = True, feather_px: float = 3.0, sky_label: str = "sky"):
        import torch
        from transformers import AutoImageProcessor, AutoModelForSemanticSegmentation

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device, self.model_id, self.feather_px = device, model_id, float(feather_px)
        self.processor = AutoImageProcessor.from_pretrained(model_id, revision=model_revision)
        self.model = AutoModelForSemanticSegmentation.from_pretrained(model_id, revision=model_revision).to(device).eval()
        self.fp16 = fp16 and device.startswith("cuda")
        if self.fp16:
            self.model = self.model.half()
        if sky_label not in self.model.config.label2id:
            raise ValueError(f"{model_id} has no {sky_label!r} class")
        self.sky_id = int(self.model.config.label2id[sky_label])
        self.model_revision = getattr(self.model.config, "_commit_hash", None) or model_revision

    def mask(self, images: list[Image.Image], depths: list[np.ndarray] | None = None) -> list[np.ndarray]:
        import torch

        x = self.processor(images=images, return_tensors="pt")["pixel_values"].to(self.device)
        if self.fp16:
            x = x.half()
        with torch.inference_mode():
            out = self.model(pixel_values=x)
        segs = self.processor.post_process_semantic_segmentation(out, target_sizes=[(im.height, im.width) for im in images])
        return [feather((s.cpu().numpy() == self.sky_id), self.feather_px) for s in segs]


class DepthSaturationSky:
    """Sky = depth at the backend ceiling.  ONLY for fixtures (the geometric backend saturates by construction)."""

    name = "depth_saturation"
    model_id = "depth-saturation-v1"
    model_revision = "n/a"

    def __init__(self, start_m: float, end_m: float):
        self.start_m, self.end_m = float(start_m), float(end_m)

    def mask(self, images: list[Image.Image], depths: list[np.ndarray] | None = None) -> list[np.ndarray]:
        from .fog import sky_weight

        return [sky_weight(d, self.start_m, self.end_m) for d in depths]


def feather(mask: np.ndarray, radius_px: float) -> np.ndarray:
    """Boolean mask -> float weight with a soft edge (no hard seam at the skyline)."""
    from PIL import ImageFilter

    m = Image.fromarray(mask.astype(np.uint8) * 255)
    if radius_px > 0:
        m = m.filter(ImageFilter.GaussianBlur(radius_px))
    return np.asarray(m, dtype=np.float32) / 255.0


def make_sky_backend(cfg: dict | None):
    """``fog.sky`` -> sky backend, or None (no sky handling, depth-fog-v1 behaviour)."""
    if not cfg:
        return None
    method = cfg.get("method", "segformer")
    if method == "segformer":
        return SegformerSky(model_id=cfg.get("model_id", "nvidia/segformer-b2-finetuned-cityscapes-1024-1024"),
                            model_revision=cfg.get("model_revision", "main"), device=cfg.get("device", "auto"),
                            fp16=cfg.get("fp16", True), feather_px=cfg.get("feather_px", 3.0))
    if method == "depth_saturation":
        return DepthSaturationSky(cfg["start_m"], cfg["end_m"])
    raise ValueError(f"unknown sky method {method!r}")


def make_depth_backend(cfg: dict):
    backend = cfg.get("backend", "depth_anything")
    if backend == "geometric":
        return GeometricDepth(max_depth_m=cfg.get("max_depth_m", 200.0))
    if backend == "depth_anything":
        return DepthAnythingMetric(
            model_id=cfg.get("model_id", "depth-anything/Depth-Anything-V2-Metric-Outdoor-Large-hf"),
            model_revision=cfg.get("model_revision", "main"),
            device=cfg.get("device", "auto"),
            max_depth_m=cfg.get("max_depth_m", 200.0),
            fp16=cfg.get("fp16", True),
        )
    raise ValueError(f"unknown depth backend {backend!r}")
