"""Depth-aware fog via the atmospheric scattering model.

    t(x) = exp(-beta * d(x))
    I(x) = J(x) * t(x) + A * (1 - t(x))

Meteorological visibility V (metres) is converted with Koschmieder's law
``beta = -ln(C) / V``; with the contrast threshold C = 0.02 this gives
``beta = 3.912 / V`` (V = 150 m -> beta = 0.02608).  An object at distance d
keeps the fraction t(d) of its contrast, so ``t < C`` means "below the
visibility threshold".
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageFilter

from .utils import stable_int_hash


def beta_from_visibility(visibility_m: float, contrast_threshold: float = 0.02) -> float:
    return -math.log(contrast_threshold) / float(visibility_m)


def estimate_atmospheric_light(
    img: np.ndarray, top_fraction: float = 0.001, patch: int = 15, clip: tuple[int, int] = (180, 240)
) -> np.ndarray:
    """Dark-channel-prior estimate of A (He et al.), clipped to a plausible daytime range.

    Computed on a <=320 px wide copy: A is a global quantity and the min-filter is the slow part.
    """
    if img.shape[1] > 320:
        k = img.shape[1] / 320
        img = np.asarray(Image.fromarray(img).resize((320, max(1, int(round(img.shape[0] / k)))), Image.BILINEAR))
        patch = max(3, int(round(patch / k)))
    min_rgb = img.min(axis=2).astype(np.uint8)
    patch = patch if patch % 2 == 1 else patch + 1
    dark = np.asarray(Image.fromarray(min_rgb).filter(ImageFilter.MinFilter(patch)))
    n = max(1, int(dark.size * top_fraction))
    idx = np.argpartition(dark.ravel(), -n)[-n:]
    a = img.reshape(-1, 3)[idx].astype(np.float32).mean(axis=0)
    return np.clip(a, clip[0], clip[1])


@dataclass
class FogParams:
    recipe_name: str
    visibility_m: int
    beta: float
    atmospheric_light_rgb: list[int]
    seed: int


def choose_params(
    source_id: str,
    recipe: dict,
    img: np.ndarray,
    seed: int,
    recipe_version: str,
    contrast_threshold: float,
    a_cfg: dict,
) -> FogParams:
    """Deterministic parameters for (source image, recipe): same inputs -> same fog."""
    s = stable_int_hash(f"{source_id}|{recipe['name']}|{recipe_version}", salt=str(seed)) % (2**32)
    rng = np.random.default_rng(s)
    lo, hi = recipe["visibility_m"]
    vis = int(round(rng.uniform(lo, hi)))
    clip = tuple(a_cfg.get("clip", (180, 240)))
    a = estimate_atmospheric_light(img, clip=clip)
    jitter = float(a_cfg.get("jitter", 0.0))
    if jitter:
        a = np.clip(a + rng.uniform(-jitter, jitter), clip[0], clip[1])
    return FogParams(
        recipe_name=recipe["name"],
        visibility_m=vis,
        beta=round(beta_from_visibility(vis, contrast_threshold), 6),
        atmospheric_light_rgb=[int(round(v)) for v in a],
        seed=int(s),
    )


def apply_fog(img: np.ndarray, depth_m: np.ndarray, beta: float, a_rgb) -> tuple[np.ndarray, np.ndarray]:
    """Return (foggy uint8 image, transmission map)."""
    if depth_m.shape != img.shape[:2]:
        raise ValueError(f"depth {depth_m.shape} not aligned with image {img.shape[:2]}")
    t = np.exp(-beta * depth_m.astype(np.float32))[..., None]
    j = img.astype(np.float32)
    a = np.asarray(a_rgb, dtype=np.float32)[None, None, :]
    out = j * t + a * (1.0 - t)
    return np.clip(np.round(out), 0, 255).astype(np.uint8), t[..., 0]


def box_visibility(
    transmission: np.ndarray,
    boxes: list[list[float]],
    invisible_t: float,
    min_box_area_px: float,
) -> dict:
    """Fraction of (large enough) annotated boxes whose median transmission is below threshold."""
    considered, invisible, t_meds = 0, 0, []
    for x1, y1, x2, y2 in boxes:
        if (x2 - x1) * (y2 - y1) < min_box_area_px:
            continue
        region = transmission[int(y1): max(int(y1) + 1, int(y2)), int(x1): max(int(x1) + 1, int(x2))]
        if region.size == 0:
            continue
        tm = float(np.median(region))
        t_meds.append(tm)
        considered += 1
        if tm < invisible_t:
            invisible += 1
    return {
        "boxes_considered": considered,
        "boxes_invisible": invisible,
        "invisible_fraction": (invisible / considered) if considered else 0.0,
        "median_box_transmission": float(np.median(t_meds)) if t_meds else None,
    }


def recipe_order(recipes: list[dict], start_name: str) -> list[dict]:
    """Recipes sorted from the requested one towards lighter fog (fallback order)."""
    by_vis = sorted(recipes, key=lambda r: r["visibility_m"][0])  # dense -> light
    names = [r["name"] for r in by_vis]
    i = names.index(start_name)
    return by_vis[i:]


def pick_recipe(source_id: str, recipes: list[dict], seed: int) -> dict:
    """Balanced deterministic assignment of one recipe per source image."""
    return recipes[stable_int_hash(source_id, salt=f"recipe{seed}") % len(recipes)]


def random_fog(img: np.ndarray, rng: np.random.Generator, intensity: tuple[float, float] = (0.3, 0.7)) -> np.ndarray:
    """Depth-free 'RandomFog' baseline (uniform haze + soft patches), for the fog ablation."""
    h, w = img.shape[:2]
    alpha = rng.uniform(*intensity)
    haze = np.full((h, w), alpha, dtype=np.float32)
    for _ in range(int(rng.integers(3, 8))):
        cy, cx = rng.uniform(0, h), rng.uniform(0, w)
        r = rng.uniform(0.1, 0.35) * max(h, w)
        yy, xx = np.ogrid[:h, :w]
        haze += 0.25 * alpha * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * r * r))
    haze = np.clip(haze, 0, 0.95)[..., None]
    a = rng.uniform(190, 235)
    out = img.astype(np.float32) * (1 - haze) + a * haze
    return np.clip(out, 0, 255).astype(np.uint8)
