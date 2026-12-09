"""Offline weather synthesis (data-v4): depth maps + depth-aware fog (+ fixed RandomFog for the ablation).

Fog is the only transformation.  Its condition follows the parent source: benign -> ``fog``
(``images/synthetic_depth_fog``), rain -> ``rain+fog`` and snow -> ``snow+fog``
(``images/synthetic_mixed_weather``).  Mixed conditions are only generated from student-branch or locked-test
sources: a teacher never sees mixed weather.  Every asset inherits the split and role pool of its parent.
"""
from __future__ import annotations

import io
import json
import logging
from pathlib import Path

import numpy as np
from PIL import Image

from .constants import CONDITION_MULTIHOT, FOG_RESULT, POOL_BRANCH, SYNTHETIC_METHODS
from .depth import save_depth_png
from .fog import apply_fog, box_visibility, choose_params, pick_recipe, random_fog, recipe_order
from .hub import DataRepo
from .utils import stable_int_hash, stable_unit_hash

ALLOWED_KINDS = {"fog"}


class SynthesisPolicyError(ValueError):
    """A synthesis job violates the protocol (unknown kind, fog on fog/undefined, mixed weather for a teacher)."""


def result_condition(row: dict) -> str:
    """Condition of the fogged version of ``row`` (benign -> fog, rain -> rain+fog, snow -> snow+fog)."""
    cond = FOG_RESULT.get(row["weather_protocol"])
    if cond is None:
        raise SynthesisPolicyError(f"{row['sample_id']}: cannot fog a {row['weather_protocol']!r} source")
    if "+" in cond and POOL_BRANCH.get(row.get("source_partition", ""), "") == "teacher":
        raise SynthesisPolicyError(f"{row['sample_id']}: {cond} would reach a teacher pool ({row['source_partition']})")
    return cond


def image_dir(variant: str, condition: str) -> str:
    if variant == "random":
        return "images/synthetic_random_fog"
    return "images/synthetic_mixed_weather" if "+" in condition else "images/synthetic_depth_fog"

LOG = logging.getLogger("wkd.synth")


def select_sources(rows: list[dict], kind_cfg: dict, split: str, salt: str) -> list[dict]:
    weathers = set(kind_cfg.get("source_weather") or [])
    tods = set(kind_cfg.get("source_timeofday") or [])
    partitions = set(kind_cfg.get("partitions") or [])
    cand = [
        r
        for r in rows
        if r["source_dataset"] == "bdd100k"
        and not r["is_synthetic"]
        and r["split"] == split
        and (not weathers or r["weather_original"] in weathers)
        and (not partitions or r["source_partition"] in partitions)
        and (not tods or r["timeofday"] in tods)
        and (len(r["boxes"]) >= int(kind_cfg.get("min_boxes", 1)))
    ]
    cand.sort(key=lambda r: stable_unit_hash(r["sample_id"], salt))
    cap = (kind_cfg.get("max_sources") or {}).get(split)
    return cand if cap is None else cand[: int(cap)]


def _thumb(arr: np.ndarray, width: int = 320) -> np.ndarray:
    im = Image.fromarray(arr)
    h = max(1, int(round(im.height * width / im.width)))
    return np.asarray(im.resize((width, h), Image.BILINEAR))


def _depth_vis(depth: np.ndarray) -> np.ndarray:
    d = np.log1p(depth)
    d = (d - d.min()) / max(1e-6, d.max() - d.min())
    import matplotlib

    cmap = matplotlib.colormaps["magma"]
    return (cmap(1.0 - d)[..., :3] * 255).astype(np.uint8)


class Synthesizer:
    def __init__(self, cfg: dict, repo: DataRepo, release_dir: Path, release_prefix: str, seed: int, depth_backend,
                 sky_backend=None):
        self.cfg = cfg
        self.repo = repo
        self.release_dir = release_dir
        self.prefix = release_prefix.rstrip("/")
        self.seed = seed
        self.depth = depth_backend
        self.sky = sky_backend
        self.fog_cfg = cfg["fog"]
        self.depth_cfg = cfg["depth"]
        self.recipes = self.fog_cfg["recipes"]
        self.log_path = Path(cfg["work_dir"]) / "synthesis_log.jsonl"
        self.grid_samples: dict[str, list[dict]] = {}
        self.grid_limit = int(cfg.get("audit", {}).get("grid_samples_per_recipe", 6))
        self.random_cfg = cfg.get("random_fog", {})

    # -------------------------------------------------------------- resume log
    def _load_log(self) -> dict[str, dict]:
        done = {}
        if self.log_path.exists():
            with open(self.log_path, encoding="utf-8") as f:
                for line in f:
                    rec = json.loads(line)
                    done[rec["source_image_id"]] = rec
        return done

    def _append_log(self, rec: dict) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")

    # -------------------------------------------------------------- main
    def run(self, jobs: list[tuple[dict, str, bool]]) -> tuple[list[dict], list[dict], list[dict]]:
        """jobs = [(source_row, kind, with_random_variant)].  Returns (synthetic_rows, depth_meta, quality)."""
        for row, kind, _ in jobs:
            if kind not in ALLOWED_KINDS:
                raise SynthesisPolicyError(f"synthesis kind {kind!r} is not allowed (offline fog is the only transformation)")
            result_condition(row)
        by_source: dict[str, tuple[dict, list[tuple[str, bool]]]] = {}
        for row, kind, ablation in jobs:
            by_source.setdefault(row["source_image_id"], (row, []))[1].append((kind, bool(ablation)))
        done = self._load_log()
        todo = [v for k, v in sorted(by_source.items()) if k not in done]
        LOG.info("Synthesis: %d source images (%d already done)", len(by_source), len(by_source) - len(todo))
        bs = int(self.depth_cfg.get("batch_size", 8))
        for i in range(0, len(todo), bs):
            batch = todo[i: i + bs]
            images = [np.asarray(self.repo.open_image(r["image_path"])) for r, _ in batch]
            pils = [Image.fromarray(im) for im in images]
            depths = self.depth.predict(pils)
            skies = self.sky.mask(pils, depths) if self.sky else [None] * len(pils)
            for (row, kinds), img, depth, sky in zip(batch, images, depths, skies):
                rec = self._process(row, kinds, img, depth, sky)
                self._append_log(rec)
                done[row["source_image_id"]] = rec
            if (i // bs) % 50 == 0:
                LOG.info("  synthesized %d / %d sources", min(i + bs, len(todo)), len(todo))
        syn_rows, depth_meta, quality = [], [], []
        for sid in sorted(by_source):
            rec = done[sid]
            depth_meta.append(rec["depth_meta"])
            syn_rows.extend(rec["rows"])
            quality.extend(rec["quality"])
        return syn_rows, depth_meta, quality

    def _save_jpeg(self, arr: np.ndarray, rel: str) -> None:
        out_path = self.release_dir / rel
        out_path.parent.mkdir(parents=True, exist_ok=True)
        buf = io.BytesIO()
        Image.fromarray(arr).save(buf, format="JPEG", quality=int(self.fog_cfg.get("jpeg_quality", 95)))
        out_path.write_bytes(buf.getvalue())

    def _random_variant(self, row: dict, kind: str, img: np.ndarray, depth_row: dict) -> dict:
        """Depth-free RandomFog of the same source, labels and split as ``depth_row``."""
        sid = row["source_image_id"]
        variant_seed = int(self.random_cfg.get("seed", 0))
        s = stable_int_hash(f"{sid}|{kind}|random", salt=f"{self.seed}|{variant_seed}") % (2**32)
        out = random_fog(img, np.random.default_rng(s), tuple(self.random_cfg.get("intensity", (0.3, 0.7))),
                         float(self.random_cfg.get("max_haze", 0.95)))
        tag = depth_row["weather_protocol"].replace("+", "_")
        sample_id = f"{sid}_{tag}_random_seed{variant_seed}"
        rel = f"{image_dir('random', depth_row['weather_protocol'])}/{sample_id}.jpg"
        self._save_jpeg(out, rel)
        new = {k: v for k, v in depth_row.items() if k not in ("depth_path", "visibility_m", "beta", "atmospheric_light_rgb")}
        new.update({"sample_id": sample_id, "image_id": sample_id, "asset_id": sample_id,
                    "image_path": f"{self.prefix}/{rel}",
                    "fog_variant": "random", "synthetic_method": SYNTHETIC_METHODS["random"],
                    "depth_model_name": None, "depth_model_revision": None, "atmospheric_light_method": "random_fog",
                    "recipe_version": str(self.random_cfg.get("recipe_version", "random-fog-v1")),
                    "recipe_name": "random", "seed": int(s), "paired_depth_sample_id": depth_row["sample_id"]})
        g = self.grid_samples.setdefault(f"{kind}:random", [])
        if len(g) < self.grid_limit:
            g.append({"id": sample_id, "src": _thumb(img), "depth": _thumb(img), "fog": _thumb(out),
                      "scale": 320 / img.shape[1], "boxes": row["boxes"]})
        return new

    def _process(self, row: dict, kinds: list[tuple[str, bool]], img: np.ndarray, depth: np.ndarray,
                 sky: np.ndarray | None = None) -> dict:
        sid = row["source_image_id"]
        if depth.shape != img.shape[:2]:
            raise ValueError(f"{sid}: depth {depth.shape} vs image {img.shape[:2]}")
        depth_rel = f"depth_metric_16bit/{sid}.png"
        scale = float(self.depth_cfg.get("png_scale_m_per_unit", 0.005))
        meta = save_depth_png(depth, self.release_dir / depth_rel, scale)
        # quantised depth is what downstream users will read back: use it for fog too
        depth_q = np.clip(np.round(depth / scale), 1, 65535) * scale
        meta.update(
            {
                "source_image_id": sid,
                "depth_path": f"{self.prefix}/{depth_rel}",
                "model_id": self.depth.model_id,
                "model_revision": str(self.depth.model_revision),
                "backend": self.depth.name,
                "sky_backend": getattr(self.sky, "name", None),
                "sky_model_id": getattr(self.sky, "model_id", None),
                "sky_model_revision": str(getattr(self.sky, "model_revision", None)) if self.sky else None,
                "sky_fraction": round(float(sky.mean()), 4) if sky is not None else None,
            }
        )
        rows, quality = [], []
        qcfg = self.fog_cfg.get("quality", {})
        for kind, ablation in kinds:
            start = pick_recipe(f"{sid}|{kind}", self.recipes, self.seed)
            accepted = None
            for recipe in recipe_order(self.recipes, start["name"]):
                params = choose_params(
                    sid, recipe, img, self.seed, self.fog_cfg["recipe_version"],
                    float(self.fog_cfg.get("contrast_threshold", 0.02)), self.fog_cfg.get("atmospheric_light", {}),
                )
                foggy, trans = apply_fog(img, depth_q, params.beta, params.atmospheric_light_rgb, sky=sky,
                                         sky_depth_m=(self.fog_cfg.get("sky") or {}).get("sky_depth_m"))
                vis = box_visibility(
                    trans, row["boxes"], float(qcfg.get("invisible_t", 0.02)), float(qcfg.get("min_box_area_px", 64))
                )
                ok = vis["invisible_fraction"] <= float(qcfg.get("max_invisible_box_frac", 0.5))
                quality.append(
                    {"source_image_id": sid, "kind": kind, "recipe_name": recipe["name"], "requested_recipe": start["name"],
                     "visibility_m": params.visibility_m, "beta": params.beta, "accepted": ok, **vis}
                )
                if ok:
                    accepted = (recipe, params, foggy)
                    break
            if accepted is None:
                LOG.debug("%s/%s rejected for every recipe", sid, kind)
                continue
            recipe, params, foggy = accepted
            cond = result_condition(row)
            sample_id = f"{sid}_{cond.replace('+', '_')}_{recipe['name']}_v{params.visibility_m}"
            img_rel = f"{image_dir('depth', cond)}/{sample_id}.jpg"
            self._save_jpeg(foggy, img_rel)
            new = {k: v for k, v in row.items() if k != "is_synthesis_source"}
            new.update(
                {
                    "sample_id": sample_id,
                    "image_id": sample_id,
                    "asset_id": sample_id,
                    "parent_source_id": sid,
                    "asset_type": "synthetic",
                    "synthetic_method": SYNTHETIC_METHODS["depth"],
                    "image_path": f"{self.prefix}/{img_rel}",
                    "weather": f"{cond}_synthetic",
                    "weather_original": row["weather_original"],
                    "weather_protocol": cond,
                    "source_weather": row["weather_original"],
                    "weather_multihot": list(CONDITION_MULTIHOT[cond]),
                    "is_synthetic": True,
                    "synthetic_kind": kind,
                    "fog_variant": "depth",
                    "fog_ablation": bool(ablation),
                    "depth_path": meta["depth_path"],
                    "visibility_m": params.visibility_m,
                    "beta": params.beta,
                    "atmospheric_light_rgb": params.atmospheric_light_rgb,
                    "atmospheric_light_method": str(self.fog_cfg.get("atmospheric_light", {}).get("method", "dark_channel")),
                    "depth_model_name": self.depth.model_id,
                    "depth_model_revision": str(self.depth.model_revision),
                    "recipe_version": self.fog_cfg["recipe_version"],
                    "recipe_name": recipe["name"],
                    "seed": params.seed,
                    "provenance": {**row["provenance"], "source_image_path": row["image_path"],
                                   "depth_model": self.depth.model_id},
                }
            )
            rows.append(new)
            if ablation:
                rows.append(self._random_variant(row, kind, img, new))
            g = self.grid_samples.setdefault(f"{kind}:{recipe['name']}", [])
            if len(g) < self.grid_limit:
                g.append({"id": sample_id, "src": _thumb(img), "depth": _thumb(_depth_vis(depth)), "fog": _thumb(foggy),
                          "scale": 320 / img.shape[1], "boxes": row["boxes"]})
        return {"source_image_id": sid, "depth_meta": meta, "rows": rows, "quality": quality}

    def write_grids(self, out_dir: Path) -> list[str]:
        """Visual audit: one grid per (kind, recipe): source | depth | fog, with GT boxes."""
        from PIL import ImageDraw

        out_dir.mkdir(parents=True, exist_ok=True)
        written = []
        for key, samples in sorted(self.grid_samples.items()):
            if not samples:
                continue
            tiles = []
            for s in samples:
                cols = []
                for name in ("src", "depth", "fog"):
                    im = Image.fromarray(s[name]).convert("RGB")
                    if name != "depth":
                        d = ImageDraw.Draw(im)
                        for x1, y1, x2, y2 in s["boxes"]:
                            k = s["scale"]
                            d.rectangle([x1 * k, y1 * k, x2 * k, y2 * k], outline=(255, 40, 40), width=1)
                    cols.append(np.asarray(im))
                h = min(c.shape[0] for c in cols)
                tiles.append(np.concatenate([c[:h] for c in cols], axis=1))
            w = min(t.shape[1] for t in tiles)
            grid = np.concatenate([t[:, :w] for t in tiles], axis=0)
            path = out_dir / f"grid_{key.replace(':', '_')}.jpg"
            Image.fromarray(grid).save(path, quality=88)
            written.append(path.name)
        return written
