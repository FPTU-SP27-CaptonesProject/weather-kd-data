"""Parser for the raw BDD100K image-label JSON files (data-v4) and the optional ACDC fog evaluation input.

``bdd100k_labels_images_{train,val}.json`` are the ONLY annotation source: every record carries the
image name, the image-level attributes (weather / scene / time of day) and the ``labels[]`` with
``category`` and ``box2d``.  Metadata and boxes therefore come from the same record; no external
detection archive is read or joined.

Dropped boxes and records are counted per reason in the parse report:

* ``no_box2d``                      label without a 2D box (drivable area, lane, ...)
* ``category_not_in_class_map``     a category outside the 10-class map (e.g. trailer, other vehicle)
* ``invalid_box_coordinates``       non-numeric / non-finite coordinates or x2 <= x1 / y2 <= y1
* ``box_too_small_after_clip``      a side shorter than ``filters.min_box_side_px`` after clipping
* ``image_missing_in_zip``          a JSON record whose image is not in the image zip (record dropped)
* ``excluded_weather``              weather missing or outside the BDD vocabulary (record excluded)

Every kept row stores the raw tag in ``weather_original`` (and ``weather``) and the protocol condition in
``weather_protocol`` (clear / partly cloudy / overcast -> benign, rainy -> rain, foggy -> fog, snowy -> snow,
undefined -> undefined).

A filename that occurs twice in one JSON file is a hard error (:class:`DuplicateRecordError`).
"""
from __future__ import annotations

import collections
import json
import logging
import math
from typing import IO, Iterator

from .constants import (ACDC_CATEGORY_ALIASES, BDD_CATEGORY_ALIASES, CLASS_TO_ID, CLASSES, CONDITION_MULTIHOT,
                        WEATHER_PROTOCOL)
from .hub import make_zip_ref

LOG = logging.getLogger("wkd.sources")
BDD_SIZE = (1280, 720)
DROP_REASONS = ("no_box2d", "category_not_in_class_map", "invalid_box_coordinates", "box_too_small_after_clip")


class DuplicateRecordError(RuntimeError):
    """A BDD image name occurs more than once in one label file."""


class ParseStats:
    def __init__(self) -> None:
        self.counter: collections.Counter = collections.Counter()

    def inc(self, key: str, n: int = 1) -> None:
        self.counter[key] += n

    def as_dict(self) -> dict:
        return dict(sorted(self.counter.items()))


def clip_box(x1: float, y1: float, x2: float, y2: float, w: int, h: int, min_side: float):
    x1, y1 = max(0.0, float(x1)), max(0.0, float(y1))
    x2, y2 = min(float(w), float(x2)), min(float(h), float(y2))
    if x2 - x1 < min_side or y2 - y1 < min_side:
        return None
    return [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)]


def iter_json_array(fp: IO[bytes]) -> Iterator[dict]:
    """Stream a top-level JSON array (the BDD train labels are ~1.5 GB)."""
    try:
        import ijson

        yield from ijson.items(fp, "item", use_float=True)
    except ImportError:  # pragma: no cover - fallback for tiny files
        LOG.warning("ijson not installed: loading the whole JSON file in memory")
        yield from json.load(fp)


def bdd_member_index(namelist: list[str], original_split: str) -> dict[str, str]:
    """basename -> zip member for images of one official BDD split."""
    needle = f"100k/{original_split}/"
    out = {}
    for name in namelist:
        if name.endswith(".jpg") and needle in name:
            out[name.rsplit("/", 1)[-1]] = name
    return out


def _valid_coords(b: dict) -> tuple[float, float, float, float] | None:
    try:
        x1, y1, x2, y2 = (float(b[k]) for k in ("x1", "y1", "x2", "y2"))
    except (KeyError, TypeError, ValueError):
        return None
    if not all(math.isfinite(v) for v in (x1, y1, x2, y2)) or x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def parse_labels(labels: list[dict] | None, w: int, h: int, min_side: float,
                 drops: collections.Counter, class_boxes: collections.Counter) -> tuple[list, list]:
    """``labels[]`` of one record -> (boxes xyxy, class ids) with the 10-class map; drops counted by reason."""
    boxes, ids = [], []
    for lab in labels or []:
        b = lab.get("box2d")
        if b is None:
            drops["no_box2d"] += 1
            continue
        canon = BDD_CATEGORY_ALIASES.get(lab.get("category"))
        if canon is None:
            drops["category_not_in_class_map"] += 1
            drops[f"category_not_in_class_map:{lab.get('category')}"] += 1
            continue
        xy = _valid_coords(b)
        if xy is None:
            drops["invalid_box_coordinates"] += 1
            continue
        box = clip_box(*xy, w, h, min_side)
        if box is None:
            drops["box_too_small_after_clip"] += 1
            continue
        boxes.append(box)
        ids.append(CLASS_TO_ID[canon])
        class_boxes[canon] += 1
    return boxes, ids


def parse_bdd_labels(
    fp: IO[bytes],
    original_split: str,
    member_index: dict[str, str],
    zip_file: str,
    labels_file: str,
    min_side: float,
    stats: ParseStats,
) -> tuple[list[dict], dict]:
    """One BDD image-label JSON -> (master rows, parse report).

    Every row holds the record's attributes and its valid boxes.  Records without any valid box are kept
    (an image may legitimately contain no annotated object) and counted.
    """
    w, h = BDD_SIZE
    drops: collections.Counter = collections.Counter()
    class_boxes: collections.Counter = collections.Counter()
    seen: set[str] = set()
    dups: list[str] = []
    rows: list[dict] = []
    report = {"split": original_split, "labels_file": labels_file, "records_read": 0, "images_in_zip": len(member_index),
              "records_kept": 0, "records_with_valid_box": 0, "records_without_valid_box": 0,
              "image_missing_in_zip": 0, "excluded_weather": 0, "labels_read": 0, "boxes_kept": 0}
    excluded: collections.Counter = collections.Counter()
    for frame in iter_json_array(fp):
        name = frame["name"]
        report["records_read"] += 1
        if name in seen:
            dups.append(name)
            continue
        seen.add(name)
        labels = frame.get("labels") or []
        report["labels_read"] += len(labels)
        member = member_index.get(name)
        if member is None:
            report["image_missing_in_zip"] += 1
            continue
        attrs = frame.get("attributes") or {}
        weather = attrs.get("weather")
        if weather not in WEATHER_PROTOCOL:
            report["excluded_weather"] += 1
            excluded["missing" if not weather else f"other:{weather}"] += 1
            continue
        condition = WEATHER_PROTOCOL[weather]
        boxes, ids = parse_labels(labels, w, h, min_side, drops, class_boxes)
        report["records_with_valid_box" if boxes else "records_without_valid_box"] += 1
        report["boxes_kept"] += len(boxes)
        stem = name.rsplit(".", 1)[0]
        sid = f"bdd_{stem}"
        rows.append({
            "sample_id": sid,
            "image_id": sid,
            "asset_id": sid,
            "source_image_id": sid,
            "source_id": sid,
            "parent_source_id": None,
            # 100k images are one key frame per video: the video name is the image stem.
            "source_video": f"bdd:{stem}",
            "source_dataset": "bdd100k",
            "original_split": original_split,
            "split": "",                    # splits.assign_splits
            "image_path": make_zip_ref(zip_file, member),
            "label_path": "",               # set when the release is written
            "width": w,
            "height": h,
            "weather": weather,
            "weather_original": weather,
            "weather_protocol": condition,
            "timeofday": attrs.get("timeofday") or "undefined",
            "scene": attrs.get("scene") or "undefined",
            "weather_multihot": list(CONDITION_MULTIHOT[condition]),
            "is_synthetic": False,
            "asset_type": "original",
            "synthetic_method": None,
            "boxes": boxes,
            "labels": ids,
            "eval_class_ids": None,
            "source_partition": "none",     # splits.assign_source_partition
            "role_branch": "excluded",      # splits.assign_source_partition
            "provenance": {"labels_file": labels_file, "image_member": member},
        })
    if dups:
        raise DuplicateRecordError(f"{len(dups)} duplicate image names in {labels_file}, e.g. {dups[:3]}")
    report["records_kept"] = len(rows)
    report["excluded_weather_by_value"] = dict(sorted(excluded.items()))
    report["images_in_zip_without_record"] = len(set(member_index) - seen)
    report["dropped_boxes_by_reason"] = {k: drops[k] for k in DROP_REASONS}
    report["dropped_categories"] = {k.split(":", 1)[1]: v for k, v in sorted(drops.items()) if ":" in k}
    report["boxes_per_class"] = {c: class_boxes[c] for c in CLASSES}
    for k in ("records_read", "records_kept", "records_with_valid_box", "records_without_valid_box",
              "image_missing_in_zip", "excluded_weather", "boxes_kept", "images_in_zip_without_record"):
        stats.inc(f"bdd_{original_split}_{k}", report[k])
    for k in DROP_REASONS:
        stats.inc(f"bdd_{original_split}_dropped_box:{k}", drops[k])
    LOG.info("BDD %s: %d records, %d kept (%d with >=1 valid box), %d boxes kept, dropped %s", original_split,
             report["records_read"], report["records_kept"], report["records_with_valid_box"], report["boxes_kept"],
             report["dropped_boxes_by_reason"])
    return rows, report


# ------------------------------------------------------------------------- optional ACDC fog evaluation input
def parse_acdc_coco(coco: dict, member_index: dict[str, str], zip_file: str, labels_file: str, min_side: float,
                    stats: ParseStats) -> tuple[list[dict], dict]:
    """ACDC fog detection GT (COCO json) -> locked evaluation rows (``acdc_fog_test``).

    ACDC is never used for training, validation or selection; only its fog condition is read.  Classes are
    mapped by name onto the 10-class map (ACDC has 8 of them; ``eval_class_ids`` restricts the evaluation).
    """
    if "annotations" not in coco:
        # e.g. instancesonly_fog_test_image_info.json: image list only, no ground truth
        raise ValueError(f"{labels_file} has no 'annotations' (image-info file?): it cannot be an evaluation input")
    cats = {c["id"]: ACDC_CATEGORY_ALIASES.get(c["name"]) for c in coco.get("categories", [])}
    eval_ids = sorted({CLASS_TO_ID[c] for c in cats.values() if c})
    by_img: dict[int, list[dict]] = collections.defaultdict(list)
    for a in coco.get("annotations", []):
        by_img[a["image_id"]].append(a)
    drops: collections.Counter = collections.Counter()
    rows, missing = [], 0
    for im in coco.get("images", []):
        name = im["file_name"].replace("\\", "/").rsplit("/", 1)[-1]
        member = member_index.get(name)
        if member is None:
            missing += 1
            continue
        w, h = int(im["width"]), int(im["height"])
        boxes, ids = [], []
        for a in by_img.get(im["id"], []):
            canon = cats.get(a["category_id"])
            if canon is None:
                drops["category_not_in_class_map"] += 1
                continue
            if a.get("iscrowd"):
                drops["crowd"] += 1
                continue
            x, y, bw, bh = a["bbox"]
            xy = _valid_coords({"x1": x, "y1": y, "x2": x + bw, "y2": y + bh})
            box = clip_box(*xy, w, h, min_side) if xy else None
            if box is None:
                drops["invalid_or_too_small"] += 1
                continue
            boxes.append(box)
            ids.append(CLASS_TO_ID[canon])
        stem = name.rsplit(".", 1)[0]
        sid = f"acdc_{stem}"
        rows.append({
            "sample_id": sid, "image_id": sid, "asset_id": sid, "source_image_id": sid, "source_id": sid,
            "parent_source_id": None, "source_video": f"acdc:{stem.split('_frame_')[0]}", "source_dataset": "acdc",
            "original_split": "acdc", "split": "test", "image_path": make_zip_ref(zip_file, member), "label_path": "",
            "width": w, "height": h, "weather": "foggy", "weather_original": "foggy", "weather_protocol": "fog",
            "timeofday": "daytime", "scene": "undefined", "weather_multihot": list(CONDITION_MULTIHOT["fog"]),
            "is_synthetic": False, "asset_type": "original", "synthetic_method": None, "boxes": boxes, "labels": ids,
            "eval_class_ids": eval_ids, "source_partition": "locked_test", "role_branch": "test",
            "provenance": {"labels_file": labels_file, "image_member": member},
        })
    report = {"labels_file": labels_file, "images": len(coco.get("images", [])), "rows": len(rows),
              "image_missing_in_zip": missing, "dropped_boxes": dict(drops), "eval_class_ids": eval_ids,
              "boxes_kept": sum(len(r["boxes"]) for r in rows)}
    stats.inc("acdc_rows", len(rows))
    return rows, report
