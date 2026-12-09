"""Tiny synthetic stand-in for the raw HF dataset, for offline smoke tests.

``make_fixture_raw(root)`` writes the raw files data-v4 reads, with the same names and inner layout as
``doancuavahk/weather-kd-bdd100k-acdc``: ``bdd100k_images_100k.zip`` and the two BDD image-label JSON files
(records carry both the attributes and ``labels[].box2d``), plus a tiny ACDC fog set for the OPTIONAL
``acdc_fog_test`` (``rgb_anon_trainvaltest.zip`` + COCO detection json zip).  The records
deliberately contain labels that must be dropped (no box2d, a category outside the class map, invalid
coordinates, a tiny box), a record whose image is missing from the zip and a zip image without a record.
``build_fixture_release(processed_root)`` then runs the real build pipeline from a separate raw mirror
into the processed mirror.  Fixture releases are flagged ``is_fixture`` and refused by downstream modules
unless explicitly allowed.
"""
from __future__ import annotations

import copy
import io
import json
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .constants import CLASSES, DATA_RELEASE_NAME, PROTOCOL_VERSION

BDD_W, BDD_H = 1280, 720
LEGACY_NAME = {"pedestrian": "person", "bicycle": "bike", "motorcycle": "motor"}
CLASS_COLORS = [(220, 20, 60), (255, 0, 255), (0, 0, 142), (0, 0, 70), (0, 60, 100), (0, 80, 100),
                (0, 0, 230), (119, 11, 32), (250, 170, 30), (220, 220, 0)]
RAW_FILES = {"bdd_images_zip": "bdd100k_images_100k.zip", "bdd_labels_train": "bdd100k_labels_images_train.json",
             "bdd_labels_val": "bdd100k_labels_images_val.json"}
ACDC_FILES = {"acdc_images_zip": "rgb_anon_trainvaltest.zip", "acdc_annotations_zip": "gt_detection_trainval.zip"}
ACDC_W, ACDC_H = 640, 360
ACDC_CATS = [(24, "person"), (25, "rider"), (26, "car"), (27, "truck"), (28, "bus"), (31, "train"),
             (32, "motorcycle"), (33, "bicycle")]

# (weather, timeofday, count) for the official BDD train and val splits
TRAIN_SPEC = [("clear", "daytime", 64), ("overcast", "daytime", 8), ("partly cloudy", "daytime", 8),
              ("rainy", "daytime", 30), ("rainy", "night", 3), ("snowy", "daytime", 30), ("foggy", "daytime", 26),
              ("undefined", "daytime", 4), (None, "daytime", 1)]
VAL_SPEC = [("clear", "daytime", 8), ("overcast", "daytime", 3), ("rainy", "daytime", 8), ("snowy", "daytime", 8),
            ("foggy", "daytime", 5), ("undefined", "daytime", 3)]
# labels every fixture record carries on top of its objects; all must be dropped (reason in brackets)
DROPPED_LABELS = [
    {"category": "drivable area", "attributes": {}, "poly2d": [{"vertices": [[0, 0], [5, 5]]}]},   # no_box2d
    {"category": "lane", "attributes": {}, "poly2d": [{"vertices": [[0, 0], [9, 9]]}]},             # no_box2d
    {"category": "trailer", "attributes": {}, "box2d": {"x1": 10, "y1": 10, "x2": 90, "y2": 60}},   # not in class map
    {"category": "car", "attributes": {}, "box2d": {"x1": 300, "y1": 200, "x2": 250, "y2": 260}},  # invalid (x2 < x1)
    {"category": "car", "attributes": {}, "box2d": {"x1": 5, "y1": 5, "x2": 5.5, "y2": 30}},       # too small
]

FIXTURE_CONFIG: dict = {
    "seed": 2027,
    "release": {"name": DATA_RELEASE_NAME, "version": "v4-fixture", "is_fixture": True, "protocol": PROTOCOL_VERSION,
                "protocol_commit": "fixture"},
    "data": {"repo_id": None, "revision": "local", "local_dir": None},
    "output": {"path": None, "repo_id": None},
    "raw_files": {**RAW_FILES, **ACDC_FILES},
    "acdc_fog_test": {"enabled": True},
    "splits": {"val_fraction": 0.2, "salt": "wkd-split-v1"},
    "source_partition": {"salt": "wkd-partition-v4", "rules": [
        {"weather": ["clear"], "pools": {"benign_teacher_source": 0.25, "benign_student_source": 0.25,
                                         "clear_fog_teacher_source": 0.25, "clear_fog_student_source": 0.25}},
        {"weather": ["partly cloudy", "overcast"], "pools": {"benign_teacher_source": 0.5, "benign_student_source": 0.5}},
        {"weather": ["rainy"], "pools": {"rain_teacher_source": 0.5, "rain_student_source": 0.5}},
        {"weather": ["foggy"], "pools": {"raw_fog_teacher_source": 0.5, "raw_fog_student_source": 0.5}},
        {"weather": ["snowy"], "pools": {"snow_teacher_source": 0.5, "snow_student_source": 0.5}},
    ]},
    "filters": {"min_box_side_px": 2},
    "validation": {"decode_images": "all"},
    "depth": {"backend": "geometric", "batch_size": 4, "max_depth_m": 200, "png_scale_m_per_unit": 0.005},
    "fog": {
        "recipe_version": "depth-fog-v2",
        "contrast_threshold": 0.02,
        "recipes": [{"name": "light", "visibility_m": [250, 400]}, {"name": "medium", "visibility_m": [120, 250]},
                    {"name": "dense", "visibility_m": [60, 120]}],
        # offline fixture: no segmentation model; the geometric backend puts its sky at max_depth_m=200
        "sky": {"method": "depth_saturation", "start_m": 190, "end_m": 199.5, "sky_depth_m": 150},
        "atmospheric_light": {"method": "uniform", "range": [190, 230], "grey": True, "clip": [180, 240], "jitter": 0},
        "quality": {"min_box_area_px": 64, "invisible_t": 0.02, "max_invisible_box_frac": 0.5},
        "jpeg_quality": 90,
    },
    "random_fog": {"recipe_version": "random-fog-v2", "intensity": [0.25, 0.55], "max_haze": 0.8, "seed": 0},
    "synthesis": {
        "fog_teacher": {"kind": "fog", "partitions": ["clear_fog_teacher_source"], "splits": ["train", "val"],
                        "source_timeofday": ["daytime"], "max_sources": {"train": 12, "val": 4}},
        "fog_student": {"kind": "fog", "partitions": ["clear_fog_student_source"], "splits": ["train", "val"],
                        "source_timeofday": ["daytime"], "max_sources": {"train": 8, "val": 3},
                        "fog_ablation_splits": ["train"]},
        "rain_fog_student": {"kind": "fog", "partitions": ["rain_student_source"], "splits": ["train", "val"],
                             "source_timeofday": ["daytime"], "max_sources": {"train": 5, "val": 2},
                             "fog_ablation_splits": ["train"]},
        "snow_fog_student": {"kind": "fog", "partitions": ["snow_student_source"], "splits": ["train", "val"],
                             "source_timeofday": ["daytime"], "max_sources": {"train": 5, "val": 2},
                             "fog_ablation_splits": ["train"]},
        "rain_fog_test": {"kind": "fog", "splits": ["test"], "source_weather": ["rainy"],
                          "source_timeofday": ["daytime"], "max_sources": {"test": 4}},
        "snow_fog_test": {"kind": "fog", "splits": ["test"], "source_weather": ["snowy"],
                          "source_timeofday": ["daytime"], "max_sources": {"test": 4}},
    },
    "manifests": {"teacher_balance": {"mode": "equal_quota", "max_sources": None, "fog_min_synthetic_fraction": 0.3,
                                      "oversample_to_max": False}},
    "audit": {"grid_samples_per_recipe": 3},
}


def _scene(rng: np.random.Generator, w: int, h: int, weather: str, tod: str, n_obj: int):
    horizon = int(0.45 * h)
    img = np.zeros((h, w, 3), np.float32)
    sky_top, sky_bot = np.array([90, 140, 220]), np.array([180, 205, 235])
    a = np.linspace(0, 1, horizon)[:, None]
    img[:horizon] = (sky_top * (1 - a) + sky_bot * a)[:, None, :]
    img[horizon:] = np.array([95, 95, 100]) + rng.normal(0, 4, (h - horizon, 1, 3))
    pil = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(pil)
    d.polygon([(w * 0.45, horizon), (w * 0.55, horizon), (w * 0.95, h), (w * 0.05, h)], fill=(70, 70, 75))
    boxes, labels = [], []
    for _ in range(n_obj):
        c = int(rng.integers(0, len(CLASSES)))
        yb = rng.uniform(horizon + 0.08 * h, h * 0.98)
        scale = (yb - horizon) / (h - horizon)
        bh = max(12.0, scale * h * rng.uniform(0.25, 0.5))
        bw = bh * (rng.uniform(0.35, 0.6) if c in (0, 1, 6, 7, 8) else rng.uniform(1.0, 1.8))
        x1 = rng.uniform(0, w - bw)
        box = [float(x1), float(yb - bh), float(x1 + bw), float(yb)]
        d.rectangle(box, fill=CLASS_COLORS[c], outline=(20, 20, 20), width=2)
        boxes.append(box)
        labels.append(c)
    arr = np.asarray(pil).astype(np.float32)
    if weather == "rainy":
        arr *= 0.75
        layer = Image.new("L", (w, h), 0)
        dl = ImageDraw.Draw(layer)
        for _ in range(400):
            x, y = rng.uniform(0, w), rng.uniform(0, h)
            dl.line([(x, y), (x - 6, y + 30)], fill=110, width=1)
        arr = arr + np.asarray(layer)[..., None] * 0.6
    elif weather == "snowy":
        arr = arr * 0.9 + 25
        for _ in range(900):
            x, y = int(rng.integers(0, w - 3)), int(rng.integers(0, h - 3))
            arr[y:y + 3, x:x + 3] = 245
    elif weather == "foggy":
        arr = arr * 0.55 + 0.45 * 210
    elif weather == "overcast":
        arr = arr * 0.85 + 0.15 * 160
    if tod == "night":
        arr *= 0.3
    return np.clip(arr, 0, 255).astype(np.uint8), boxes, labels


def _jpeg(arr: np.ndarray, q: int = 85) -> bytes:
    b = io.BytesIO()
    Image.fromarray(arr).save(b, format="JPEG", quality=q)
    return b.getvalue()


def make_fixture_raw(root: str | Path, seed: int = 0) -> Path:
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    with zipfile.ZipFile(root / RAW_FILES["bdd_images_zip"], "w", zipfile.ZIP_STORED) as zf:
        for osplit, spec in (("train", TRAIN_SPEC), ("val", VAL_SPEC)):
            frames = []
            k = 0
            for weather, tod, n in spec:
                for _ in range(n):
                    name = f"f{osplit[:2]}{k:04d}-{int(rng.integers(1e7, 1e8 - 1)):08x}"
                    k += 1
                    arr, boxes, labels = _scene(rng, BDD_W, BDD_H, weather, tod, int(rng.integers(2, 7)))
                    zf.writestr(f"100k/{osplit}/{name}.jpg", _jpeg(arr))
                    labs = [{**lab, "id": 900 + i} for i, lab in enumerate(DROPPED_LABELS)]
                    for i, (b, c) in enumerate(zip(boxes, labels)):
                        labs.append({"category": LEGACY_NAME.get(CLASSES[c], CLASSES[c]),
                                     "attributes": {"occluded": False, "truncated": False, "trafficLightColor": "none"},
                                     "manualShape": True, "manualAttributes": True,
                                     "box2d": {"x1": b[0], "y1": b[1], "x2": b[2], "y2": b[3]}, "id": i})
                    attrs = {"scene": "city street", "timeofday": tod}
                    if weather is not None:      # one record per split has no weather tag (excluded, counted)
                        attrs["weather"] = weather
                    frames.append({"name": f"{name}.jpg", "timestamp": 10000, "attributes": attrs, "labels": labs})
            # a record whose image is not in the zip (dropped and counted)
            frames.append({"name": f"fmissing-{osplit}.jpg", "timestamp": 10000,
                           "attributes": {"weather": "clear", "scene": "highway", "timeofday": "daytime"},
                           "labels": [{"category": "car", "box2d": {"x1": 1, "y1": 1, "x2": 50, "y2": 50}}]})
            (root / RAW_FILES[f"bdd_labels_{osplit}"]).write_text(json.dumps(frames, indent=1), encoding="utf-8")
        # an image without any record (reported, never selected)
        arr, _, _ = _scene(rng, BDD_W, BDD_H, "clear", "daytime", 2)
        zf.writestr("100k/train/fnometa-0000.jpg", _jpeg(arr))
        for i in range(2):  # unlabeled official test images must be ignored
            arr, _, _ = _scene(rng, BDD_W, BDD_H, "clear", "daytime", 2)
            zf.writestr(f"100k/test/ftest{i}.jpg", _jpeg(arr))
    make_fixture_acdc(root, rng)
    (root / "README.md").write_text("FIXTURE mirror of doancuavahk/weather-kd-bdd100k-acdc (synthetic toy data)\n")
    return root


def make_fixture_acdc(root: Path, rng: np.random.Generator) -> None:
    """Tiny ACDC-like fog set: PNG images in ``rgb_anon/fog/...`` and COCO detection GT (Cityscapes ids)."""
    name_to_cls = {"person": 0, "rider": 1, "car": 2, "truck": 3, "bus": 4, "train": 5, "motorcycle": 6, "bicycle": 7}
    cat_of_cls = {name_to_cls[n]: cid for cid, n in ACDC_CATS}
    with zipfile.ZipFile(root / ACDC_FILES["acdc_images_zip"], "w", zipfile.ZIP_STORED) as zimg, \
            zipfile.ZipFile(root / ACDC_FILES["acdc_annotations_zip"], "w", zipfile.ZIP_DEFLATED) as zann:
        for split, n in (("train", 3), ("val", 2)):
            images, anns = [], []
            for i in range(n):
                arr, boxes, labels = _scene(rng, ACDC_W, ACDC_H, "foggy", "daytime", int(rng.integers(2, 5)))
                seq = f"GOPR04{75 + i % 2}"
                fname = f"fog/{split}/{seq}/{seq}_frame_{i + (0 if split == 'train' else 100):06d}_rgb_anon.png"
                buf = io.BytesIO()
                Image.fromarray(arr).save(buf, format="PNG")
                zimg.writestr(f"rgb_anon/{fname}", buf.getvalue())
                images.append({"id": i + 1, "file_name": fname, "width": ACDC_W, "height": ACDC_H})
                for b, c in zip(boxes, labels):
                    if c not in cat_of_cls:          # ACDC has no traffic light / sign class
                        continue
                    anns.append({"id": len(anns) + 1, "image_id": i + 1, "category_id": cat_of_cls[c], "iscrowd": 0,
                                 "bbox": [b[0], b[1], b[2] - b[0], b[3] - b[1]], "area": (b[2] - b[0]) * (b[3] - b[1])})
            coco = {"images": images, "annotations": anns,
                    "categories": [{"id": cid, "name": nm} for cid, nm in ACDC_CATS]}
            zann.writestr(f"gt_detection/fog/instancesonly_fog_{split}_gt_detection.json", json.dumps(coco))
            # another condition that must be ignored
            zann.writestr(f"gt_detection/night/instancesonly_night_{split}_gt_detection.json",
                          json.dumps({"images": [], "annotations": [], "categories": []}))
        # Like the real ACDC zip: unlabelled fog test images + an image-info json (no "annotations" key).
        # They must never become acdc_fog_test rows.
        test_images = []
        for i in range(2):
            arr, _, _ = _scene(rng, ACDC_W, ACDC_H, "foggy", "daytime", 1)
            fname = f"fog/test/GOPR0477/GOPR0477_frame_{200 + i:06d}_rgb_anon.png"
            buf = io.BytesIO()
            Image.fromarray(arr).save(buf, format="PNG")
            zimg.writestr(f"rgb_anon/{fname}", buf.getvalue())
            test_images.append({"id": i + 1, "file_name": fname, "width": ACDC_W, "height": ACDC_H})
        zann.writestr("gt_detection/fog/instancesonly_fog_test_image_info.json",
                      json.dumps({"images": test_images, "categories": [{"id": cid, "name": nm} for cid, nm in ACDC_CATS]}))
        arr, _, _ = _scene(rng, ACDC_W, ACDC_H, "clear", "night", 1)
        buf = io.BytesIO()
        Image.fromarray(arr).save(buf, format="PNG")
        zimg.writestr("rgb_anon/night/train/GOPR0001/GOPR0001_frame_000001_rgb_anon.png", buf.getvalue())


def raw_dir_for(processed_root: str | Path) -> Path:
    p = Path(processed_root)
    return p.parent / f"{p.name}_raw"


def fixture_config(processed_root: str | Path, raw_root: str | Path | None = None) -> dict:
    cfg = copy.deepcopy(FIXTURE_CONFIG)
    raw_root = Path(raw_root) if raw_root else raw_dir_for(processed_root)
    cfg["data"]["local_dir"] = str(raw_root)
    cfg["output"]["path"] = str(processed_root)
    cfg["work_dir"] = str(Path(processed_root) / "_work" / DATA_RELEASE_NAME)
    return cfg


def build_fixture_release(processed_root: str | Path, seed: int = 0, raw_root: str | Path | None = None) -> Path:
    """Create the raw fixture mirror (next to ``processed_root`` unless given) and build
    ``releases/data-v4`` inside the separate processed mirror ``processed_root``."""
    from .build import build

    processed_root = Path(processed_root)
    raw_root = Path(raw_root) if raw_root else raw_dir_for(processed_root)
    if not all((raw_root / f).exists() for f in [*RAW_FILES.values(), *ACDC_FILES.values()]):
        make_fixture_raw(raw_root, seed=seed)
    rel = processed_root / "releases" / DATA_RELEASE_NAME / "release.json"
    if rel.exists():
        return rel.parent
    out = build(fixture_config(processed_root, raw_root))
    assert out is not None
    return out
