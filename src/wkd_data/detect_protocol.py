"""The single detection inference protocol shared by teachers (Module 2) and students (Module 4).

``yolo26-end2end-topk-v1``:

* shared letterbox preprocessing (:mod:`wkd_data.preprocess`);
* the YOLO26 **one-to-one (end-to-end, NMS-free)** branch; no NMS anywhere;
* per anchor: decoded xyxy box + sigmoid class-score vector (C = 10); anchors whose max class score is
  ``>= conf_min`` are kept, highest first, at most ``max_det`` per image;
* ``box_quality`` = IoU between the one-to-one box and the one-to-many box of the same anchor.

Pure torch (no Ultralytics import) so the protocol is defined once and testable without a detector.
Teachers and students must never mix protocols: caches and student checkpoints record this id.
"""
from __future__ import annotations

from pathlib import Path

import torch

from .utils import sha256_file

INFERENCE_PROTOCOL = "yolo26-end2end-topk-v1"
DETECTOR_FAMILY = "ultralytics-yolo26"


class WeightsError(ValueError):
    pass


def make_anchors(feats: list[torch.Tensor], strides, offset: float = 0.5) -> tuple[torch.Tensor, torch.Tensor]:
    """Anchor centres (A, 2) in grid units and per-anchor stride (A, 1), level-major order."""
    pts, strd = [], []
    for f, s in zip(feats, strides):
        h, w = f.shape[2:]
        sx = torch.arange(w, device=f.device, dtype=f.dtype) + offset
        sy = torch.arange(h, device=f.device, dtype=f.dtype) + offset
        yy, xx = torch.meshgrid(sy, sx, indexing="ij")
        pts.append(torch.stack((xx, yy), -1).view(-1, 2))
        strd.append(torch.full((h * w, 1), float(s), device=f.device, dtype=f.dtype))
    return torch.cat(pts), torch.cat(strd)


def decode_branch(d: dict, strides, reg_max: int = 1) -> dict:
    """Raw branch {boxes (B,4R,A), scores (B,C,A) logits, feats} ->
    {boxes (B,A,4) xyxy input px, logits (B,A,C), points (A,2) px, strides (A,), levels (A,)}.

    Differentiable (used for KD as well as inference).
    """
    anchors, st = make_anchors(d["feats"], strides, 0.5)
    dist = d["boxes"]
    if reg_max > 1:
        b, _, a = dist.shape
        proj = torch.arange(reg_max, device=dist.device, dtype=dist.dtype)
        dist = (dist.view(b, 4, reg_max, a).softmax(2) * proj.view(1, 1, -1, 1)).sum(2)
    dist = dist.permute(0, 2, 1)  # (B, A, 4) ltrb in grid units
    a = anchors.unsqueeze(0)
    boxes = torch.cat([a - dist[..., :2], a + dist[..., 2:]], -1) * st.view(1, -1, 1)
    sizes = [f.shape[2] * f.shape[3] for f in d["feats"]]
    levels = torch.cat([torch.full((n,), i, device=dist.device, dtype=torch.long) for i, n in enumerate(sizes)])
    return {"boxes": boxes, "logits": d["scores"].permute(0, 2, 1), "points": anchors * st, "strides": st.view(-1),
            "levels": levels}


def paired_iou(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    lt = torch.maximum(a[..., :2], b[..., :2])
    rb = torch.minimum(a[..., 2:], b[..., 2:])
    inter = (rb - lt).clamp(min=0).prod(-1)
    area = lambda z: (z[..., 2:] - z[..., :2]).clamp(min=0).prod(-1)  # noqa: E731
    return inter / (area(a) + area(b) - inter + 1e-9)


def select_detections(boxes: torch.Tensor, probs: torch.Tensor, box_quality: torch.Tensor,
                      conf_min: float, max_det: int) -> dict:
    """One image: boxes (A,4), probs (A,C), box_quality (A,) -> top anchors by max class score (no NMS)."""
    scores, labels = probs.max(1)
    keep = torch.nonzero(scores >= conf_min).flatten()
    if keep.numel() > max_det:
        keep = keep[scores[keep].topk(max_det).indices]
    keep = keep[scores[keep].argsort(descending=True)]
    return {"boxes": boxes[keep], "probs": probs[keep], "scores": scores[keep], "labels": labels[keep],
            "box_quality": box_quality[keep]}


@torch.no_grad()
def end2end_detections(branches: dict, strides, reg_max: int, conf_min: float, max_det: int) -> list[dict]:
    """Apply the protocol to a model's raw {"one2many", "one2one"} branches; boxes in input pixels."""
    o2o = decode_branch(branches["one2one"], strides, reg_max)
    boxes, probs = o2o["boxes"].float(), o2o["logits"].float().sigmoid()
    if branches.get("one2many"):
        bq = paired_iou(boxes, decode_branch(branches["one2many"], strides, reg_max)["boxes"].float())
    else:
        bq = torch.ones(boxes.shape[:2], device=boxes.device)
    return [select_detections(boxes[b], probs[b], bq[b], conf_min, max_det) for b in range(boxes.shape[0])]


def check_pretrained_weights(arch: str, expected_sha256: str | None, smoke: bool = False,
                             download: bool = True) -> dict:
    """Resolve a pretrained Ultralytics checkpoint and verify its SHA-256 against the protocol value.

    ``*.yaml`` (random init) is only accepted in smoke runs.  An unpinned/placeholder SHA is an error
    outside smoke runs: no latest/changing asset is ever used implicitly.
    """
    if str(arch).endswith(".yaml"):
        if not smoke:
            raise WeightsError("training from a .yaml (random init) is only allowed in smoke runs")
        return {"arch": arch, "path": None, "sha256": None, "verified": False, "random_init": True}
    path = Path(arch)
    if not path.exists() and download:
        from ultralytics.utils.downloads import attempt_download_asset

        path = Path(attempt_download_asset(str(arch)))
    if not path.exists():
        raise FileNotFoundError(f"pretrained weights {arch} not found")
    sha = sha256_file(path)
    exp = (expected_sha256 or "").strip().lower()
    if len(exp) != 64 or any(c not in "0123456789abcdef" for c in exp):
        if not smoke:
            raise WeightsError(f"pretrained_weights_sha256 for {arch} is not pinned (got {expected_sha256!r}); "
                               f"the file you have hashes to {sha}")
        return {"arch": arch, "path": str(path), "sha256": sha, "verified": False, "random_init": False}
    if sha != exp:
        raise WeightsError(f"pretrained weights {path} sha256 {sha} != protocol {exp}")
    return {"arch": arch, "path": str(path), "sha256": sha, "verified": True, "random_init": False}
