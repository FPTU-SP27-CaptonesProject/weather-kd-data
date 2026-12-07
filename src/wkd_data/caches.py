"""File formats of the cross-module caches (written by Repos 02/03, read by Repos 04/05).

Detector-agnostic (``wkd-cache-v3``): the producer's detector family only appears in index.json.

Teacher targets  ``teacher_targets/<manifest_version>/<manifest>/``
    ``<teacher>.npz``   sample_ids (N,), offsets (N+1,), boxes (M,4) float32 xyxy in ORIGINAL
                        image pixels, probs (M,C) float16 full class-score vector (C = 10),
                        scores (M,) float16 max-class score, labels (M,) int16,
                        box_quality (M,) float16 localisation quality in [0,1],
                        quality (M,) float16 calibrated confidence P(true positive @ IoU 0.5),
                        entropy (M,) float16 normalised class-score entropy (uncertainty),
                        teacher_id () str, inference_protocol () str   (sample_ids are the image ids)
    ``reliability.npz`` sample_ids (N,), features (N,K,F) float32, teachers (K,), feature_names (F,)
    ``index.json``      teacher order (exactly T_benign, T_rain, T_fog, T_snow), manifest sha256, revisions,
                        inference protocol, thresholds

Weather probabilities ``weather_probabilities/<manifest_version>/<manifest>.npz``
    sample_ids (N,), probs (N,4) float32 calibrated, logits (N,4) float32, labels (4,) = [benign, rain, fog, snow]
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

CACHE_FORMAT_VERSION = "wkd-cache-v3"


def class_entropy(probs: np.ndarray) -> np.ndarray:
    """Normalised entropy in [0, 1] of each detection's class-score vector (M, C) -> (M,)."""
    p = np.asarray(probs, np.float64)
    if p.size == 0:
        return np.zeros(len(p), np.float32)
    p = np.clip(p, 1e-8, None)
    p = p / p.sum(1, keepdims=True)
    return (-(p * np.log(p)).sum(1) / np.log(p.shape[1])).astype(np.float32)


@dataclass
class DetectionCache:
    sample_ids: np.ndarray
    offsets: np.ndarray
    boxes: np.ndarray
    probs: np.ndarray
    scores: np.ndarray
    labels: np.ndarray
    quality: np.ndarray
    box_quality: np.ndarray
    entropy: np.ndarray | None = None
    teacher_id: str | None = None
    inference_protocol: str | None = None

    def __post_init__(self) -> None:
        self._index = {str(s): i for i, s in enumerate(self.sample_ids)}

    def __len__(self) -> int:
        return len(self.sample_ids)

    def has(self, sample_id: str) -> bool:
        return sample_id in self._index

    def get(self, sample_id: str) -> dict:
        i = self._index[sample_id]
        a, b = int(self.offsets[i]), int(self.offsets[i + 1])
        return {
            "boxes": self.boxes[a:b].astype(np.float32),
            "probs": self.probs[a:b].astype(np.float32),
            "scores": self.scores[a:b].astype(np.float32),
            "labels": self.labels[a:b].astype(np.int64),
            "quality": self.quality[a:b].astype(np.float32),
            "box_quality": self.box_quality[a:b].astype(np.float32),
            "entropy": (self.entropy[a:b].astype(np.float32) if self.entropy is not None
                        else class_entropy(self.probs[a:b])),
        }


def save_detection_cache(path: str | Path, sample_ids: list[str], dets: list[dict], teacher_id: str | None = None,
                         inference_protocol: str | None = None) -> None:
    """One teacher's detections for a list of images.  ``teacher_id`` defaults to the file stem."""
    from .detect_protocol import INFERENCE_PROTOCOL

    if len(sample_ids) != len(dets):
        raise ValueError("sample_ids and dets differ in length")
    counts = [len(d["scores"]) for d in dets]
    offsets = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
    c = dets[0]["probs"].shape[1] if dets and len(dets[0]["probs"]) else None

    def cat(key, shape_tail, dtype):
        parts = [np.asarray(d[key], dtype=dtype).reshape((-1,) + shape_tail) for d in dets]
        return np.concatenate(parts) if parts else np.zeros((0,) + shape_tail, dtype)

    if c is None:
        c = next((d["probs"].shape[1] for d in dets if len(d["probs"])), 1)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        format_version=np.array(CACHE_FORMAT_VERSION),
        sample_ids=np.array(sample_ids),
        offsets=offsets,
        boxes=cat("boxes", (4,), np.float32),
        probs=cat("probs", (c,), np.float16),
        scores=cat("scores", (), np.float16),
        labels=cat("labels", (), np.int16),
        quality=cat("quality", (), np.float16),
        box_quality=cat("box_quality", (), np.float16),
        entropy=np.concatenate([class_entropy(np.asarray(d["probs"]).reshape(-1, c)) for d in dets]).astype(np.float16)
        if dets else np.zeros(0, np.float16),
        teacher_id=np.array(teacher_id or Path(path).stem),
        inference_protocol=np.array(inference_protocol or INFERENCE_PROTOCOL),
    )


def load_detection_cache(path: str | Path) -> DetectionCache:
    z = np.load(path, allow_pickle=False)
    if str(z["format_version"]) != CACHE_FORMAT_VERSION:
        raise ValueError(f"{path}: cache format {z['format_version']} != {CACHE_FORMAT_VERSION}")
    return DetectionCache(
        sample_ids=z["sample_ids"], offsets=z["offsets"], boxes=z["boxes"], probs=z["probs"],
        scores=z["scores"], labels=z["labels"], quality=z["quality"], box_quality=z["box_quality"],
        entropy=z["entropy"], teacher_id=str(z["teacher_id"]), inference_protocol=str(z["inference_protocol"]),
    )


def save_reliability(path: str | Path, sample_ids: list[str], features: np.ndarray, teachers: list[str],
                     feature_names: list[str]) -> None:
    np.savez_compressed(path, format_version=np.array(CACHE_FORMAT_VERSION), sample_ids=np.array(sample_ids),
                        features=features.astype(np.float32), teachers=np.array(teachers),
                        feature_names=np.array(feature_names))


def load_reliability(path: str | Path) -> dict:
    z = np.load(path, allow_pickle=False)
    if str(z["format_version"]) != CACHE_FORMAT_VERSION:
        raise ValueError(f"{path}: cache format {z['format_version']} != {CACHE_FORMAT_VERSION}")
    return {"sample_ids": z["sample_ids"], "features": z["features"], "teachers": [str(t) for t in z["teachers"]],
            "feature_names": [str(f) for f in z["feature_names"]]}


def save_weather_cache(path: str | Path, sample_ids: list[str], probs: np.ndarray, logits: np.ndarray,
                       labels: list[str]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, format_version=np.array(CACHE_FORMAT_VERSION), sample_ids=np.array(sample_ids),
                        probs=probs.astype(np.float32), logits=logits.astype(np.float32), labels=np.array(labels))


def load_weather_cache(path: str | Path) -> dict:
    z = np.load(path, allow_pickle=False)
    if str(z["format_version"]) != CACHE_FORMAT_VERSION:
        raise ValueError(f"{path}: cache format mismatch")
    return {"sample_ids": z["sample_ids"], "probs": z["probs"], "logits": z["logits"],
            "labels": [str(x) for x in z["labels"]]}
