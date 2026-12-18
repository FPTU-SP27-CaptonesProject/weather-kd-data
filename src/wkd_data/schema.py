"""Manifest row schema (``wkd-manifest-v4``).

Every manifest is a JSONL file; every row has the same keys so that any module
can read any manifest.  Boxes are ``[x1, y1, x2, y2]`` in pixels of the stored
image (synthetic images keep the source geometry, so boxes are unchanged).

v4 rows carry ``image_id``/``asset_id``, ``source_id``, ``parent_source_id``, ``image_path``, ``label_path``,
``split``, ``weather`` / ``weather_original`` / ``weather_protocol``, ``weather_multihot`` ([benign, rain, fog,
snow]), ``asset_type``, ``synthetic_method``, ``source_partition`` (role pool) and ``role_branch``
(teacher / student / test / excluded).  Synthetic rows also carry ``fog_variant`` and the synthesis provenance
(``depth_model_name``, ``depth_model_revision``, ``beta``, ``atmospheric_light_method``, ``seed``).  Every path
points inside the processed release (no references into the raw repository).
"""
from __future__ import annotations

from typing import Any

from .constants import (
    ASSET_TYPES,
    CLASSES,
    CONDITION_MULTIHOT,
    FOG_RESULT,
    FOG_VARIANTS,
    MANIFEST_SCHEMA_VERSION,
    POOL_BRANCH,
    ROLE_BRANCHES,
    SOURCE_PARTITIONS,
    SYNTHETIC_METHODS,
    WEATHER_LABELS,
    WEATHER_PROTOCOL,
)

REQUIRED_FIELDS: dict[str, type | tuple] = {
    "sample_id": str,
    "image_id": str,
    "asset_id": str,
    "source_id": str,
    "parent_source_id": (str, type(None)),
    "source_image_id": str,
    "source_video": str,
    "source_dataset": str,
    "original_split": str,
    "split": str,
    "image_path": str,
    "label_path": str,
    "asset_type": str,
    "synthetic_method": (str, type(None)),
    "width": int,
    "height": int,
    "weather": str,
    "weather_original": str,
    "weather_protocol": str,
    "timeofday": str,
    "scene": str,
    "weather_multihot": list,
    "is_synthetic": bool,
    "boxes": list,
    "labels": list,
    "eval_class_ids": (list, type(None)),
    "provenance": dict,
    "source_partition": str,
    "role_branch": str,
}
SYNTHETIC_FIELDS: dict[str, type | tuple] = {
    "synthetic_kind": str,
    "fog_variant": str,
    "source_weather": str,
    "recipe_version": str,
    "recipe_name": str,
    "seed": int,
    "depth_model_name": (str, type(None)),
    "depth_model_revision": (str, type(None)),
    "atmospheric_light_method": str,
}
DEPTH_FOG_FIELDS: dict[str, type | tuple] = {
    "depth_path": str,
    "visibility_m": (int, float),
    "beta": float,
    "atmospheric_light_rgb": list,
    "depth_model_name": str,
    "depth_model_revision": str,
}
SPLITS = {"train", "val", "test"}

JSON_SCHEMA: dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "title": MANIFEST_SCHEMA_VERSION,
    "type": "object",
    "required": list(REQUIRED_FIELDS),
    "properties": {
        "sample_id": {"type": "string"},
        "source_image_id": {"type": "string", "description": "id of the real image this sample comes from"},
        "source_video": {"type": "string", "description": "leakage group (BDD video)"},
        "image_id": {"type": "string"},
        "source_id": {"type": "string"},
        "parent_source_id": {"type": ["string", "null"], "description": "source id a synthetic image derives from"},
        "label_path": {"type": "string", "description": "YOLO txt label (class cx cy w h, normalised)"},
        "asset_type": {"enum": ASSET_TYPES},
        "synthetic_method": {"enum": [None, *SYNTHETIC_METHODS.values()]},
        "source_dataset": {"enum": ["bdd100k", "acdc"]},
        "original_split": {"type": "string"},
        "split": {"enum": sorted(SPLITS)},
        "image_path": {"type": "string", "description": "path inside the processed release"},
        "width": {"type": "integer"},
        "height": {"type": "integer"},
        "weather": {"type": "string"},
        "timeofday": {"type": "string"},
        "scene": {"type": "string"},
        "weather_multihot": {
            "type": "array",
            "items": {"enum": [-1, 0, 1]},
            "minItems": len(WEATHER_LABELS),
            "maxItems": len(WEATHER_LABELS),
            "description": f"order {WEATHER_LABELS}; -1 only for undefined (OOD) rows",
        },
        "is_synthetic": {"type": "boolean"},
        "boxes": {"type": "array", "items": {"type": "array", "items": {"type": "number"}, "minItems": 4}},
        "labels": {"type": "array", "items": {"type": "integer", "minimum": 0, "maximum": len(CLASSES) - 1}},
        "eval_class_ids": {"type": ["array", "null"], "items": {"type": "integer"}},
        "provenance": {"type": "object"},
        "source_partition": {"enum": SOURCE_PARTITIONS},
        "role_branch": {"enum": ROLE_BRANCHES},
        "weather_protocol": {"enum": sorted(CONDITION_MULTIHOT)},
        "fog_variant": {"enum": FOG_VARIANTS},
        **{k: {} for k in {**SYNTHETIC_FIELDS, **DEPTH_FOG_FIELDS} if k != "fog_variant"},
    },
}


class SchemaError(ValueError):
    pass


def validate_row(row: dict, num_classes: int = len(CLASSES)) -> None:
    sid = row.get("sample_id", "<no id>")
    for key, typ in REQUIRED_FIELDS.items():
        if key not in row:
            raise SchemaError(f"{sid}: missing field {key!r}")
        if not isinstance(row[key], typ):
            raise SchemaError(f"{sid}: field {key!r} has type {type(row[key]).__name__}")
    if row["split"] not in SPLITS:
        raise SchemaError(f"{sid}: bad split {row['split']!r}")
    mh = row["weather_multihot"]
    if len(mh) != len(WEATHER_LABELS) or any(v not in (-1, 0, 1) for v in mh):
        raise SchemaError(f"{sid}: bad weather_multihot {mh}")
    if len(row["boxes"]) != len(row["labels"]):
        raise SchemaError(f"{sid}: {len(row['boxes'])} boxes vs {len(row['labels'])} labels")
    w, h = row["width"], row["height"]
    for box, lab in zip(row["boxes"], row["labels"]):
        if not (0 <= lab < num_classes):
            raise SchemaError(f"{sid}: label {lab} outside class map")
        x1, y1, x2, y2 = box
        if not (0 <= x1 < x2 <= w + 1e-3 and 0 <= y1 < y2 <= h + 1e-3):
            raise SchemaError(f"{sid}: invalid box {box} for image {w}x{h}")
    if row["source_partition"] not in SOURCE_PARTITIONS:
        raise SchemaError(f"{sid}: bad source_partition {row['source_partition']!r}")
    if row["role_branch"] not in ROLE_BRANCHES:
        raise SchemaError(f"{sid}: bad role_branch {row['role_branch']!r}")
    p = row["source_partition"]
    expected_branch = POOL_BRANCH.get(p) or {"locked_test": "test", "none": "excluded"}[p]
    if row["role_branch"] != expected_branch:
        raise SchemaError(f"{sid}: role_branch {row['role_branch']} does not match pool {p}")
    if row["weather_protocol"] not in CONDITION_MULTIHOT:
        raise SchemaError(f"{sid}: bad weather_protocol {row['weather_protocol']!r}")
    if row["weather_multihot"] != CONDITION_MULTIHOT[row["weather_protocol"]]:
        raise SchemaError(f"{sid}: weather_multihot {mh} != {CONDITION_MULTIHOT[row['weather_protocol']]} "
                          f"({row['weather_protocol']})")
    if row["image_path"].startswith("zip:"):
        raise SchemaError(f"{sid}: image_path points into a raw zip; data-v4 releases are self-contained")
    if row["image_id"] != row["sample_id"] or row["asset_id"] != row["sample_id"] or row["source_id"] != row["source_image_id"]:
        raise SchemaError(f"{sid}: image_id/asset_id/source_id must mirror sample_id/source_image_id")
    if row["asset_type"] not in ASSET_TYPES:
        raise SchemaError(f"{sid}: bad asset_type {row['asset_type']!r}")
    if not row["label_path"].endswith(".txt"):
        raise SchemaError(f"{sid}: label_path {row['label_path']!r} is not a YOLO txt label")
    if not row["is_synthetic"]:
        if row["asset_type"] != "original" or row["synthetic_method"] is not None or row["parent_source_id"] is not None:
            raise SchemaError(f"{sid}: an original row must have asset_type=original, no synthetic_method/parent")
        if row["weather_protocol"] != WEATHER_PROTOCOL.get(row["weather_original"]):
            raise SchemaError(f"{sid}: weather_protocol {row['weather_protocol']} != protocol of {row['weather_original']}")
    if row["is_synthetic"]:
        fields = dict(SYNTHETIC_FIELDS)
        if row.get("fog_variant") == "depth":
            fields.update(DEPTH_FOG_FIELDS)
        for key, typ in fields.items():
            if key not in row:
                raise SchemaError(f"{sid}: synthetic row missing {key!r}")
            if not isinstance(row[key], typ):
                raise SchemaError(f"{sid}: synthetic field {key!r} has type {type(row[key]).__name__}")
        if row["fog_variant"] not in FOG_VARIANTS:
            raise SchemaError(f"{sid}: bad fog_variant {row['fog_variant']!r}")
        if row["synthetic_kind"] != "fog":
            raise SchemaError(f"{sid}: synthetic kind {row['synthetic_kind']!r} (offline fog is the only transformation)")
        parent_cond = WEATHER_PROTOCOL.get(row["weather_original"])
        expected = parent_cond if row["fog_variant"] == "none" else FOG_RESULT.get(parent_cond)
        if row["weather_protocol"] != expected:
            raise SchemaError(f"{sid}: weather_protocol {row['weather_protocol']} != {expected} for a "
                              f"{row['fog_variant']} asset of a {row['weather_original']} parent")
        if "+" in row["weather_protocol"] and row["role_branch"] == "teacher":
            raise SchemaError(f"{sid}: mixed weather in the teacher branch")
        if row["synthetic_method"] != SYNTHETIC_METHODS[row["fog_variant"]]:
            raise SchemaError(f"{sid}: synthetic_method {row['synthetic_method']!r} != {SYNTHETIC_METHODS[row['fog_variant']]!r}")
        if row["parent_source_id"] != row["source_image_id"]:
            raise SchemaError(f"{sid}: parent_source_id must be the source image id")


# ------------------------------------------------------------------ wkd-manifest-v6 (data-v6, read only)
V6_EXTRA_FIELDS: dict[str, type | tuple] = {"group": str, "pool": str, "class_map_version": str}
V6_BOX_FOG_FIELDS: dict[str, type | tuple] = {
    "visibility_m": (int, float), "beta": float, "atmospheric_light_rgb": list, "t_ref": float, "d_ref_m": float,
}


def validate_row_v6(row: dict) -> None:
    """A data-v6 row: the v4 keys plus ``group`` / ``pool`` / ``class_map_version``; 2 classes; pools are the v6
    source partitions; the only synthetic asset is box-aware fog of a clear parent (``box_depth`` / ``box_fog``)."""
    from .constants import CONDITION_MULTIHOT, profile

    p = profile("v6")
    sid = row.get("sample_id", "<no id>")
    for key, typ in {**REQUIRED_FIELDS, **V6_EXTRA_FIELDS}.items():
        if key not in row:
            raise SchemaError(f"{sid}: missing field {key!r}")
        if not isinstance(row[key], typ):
            raise SchemaError(f"{sid}: field {key!r} has type {type(row[key]).__name__}")
    if row["class_map_version"] != p["class_map_version"]:
        raise SchemaError(f"{sid}: class map {row['class_map_version']!r}")
    if row["source_dataset"] not in p["source_datasets"]:
        raise SchemaError(f"{sid}: bad source_dataset {row['source_dataset']!r}")
    if row["split"] not in SPLITS:
        raise SchemaError(f"{sid}: bad split {row['split']!r}")
    if len(row["boxes"]) != len(row["labels"]):
        raise SchemaError(f"{sid}: {len(row['boxes'])} boxes vs {len(row['labels'])} labels")
    w, h = row["width"], row["height"]
    for box, lab in zip(row["boxes"], row["labels"]):
        if not (0 <= lab < len(p["classes"])):
            raise SchemaError(f"{sid}: label {lab} outside class map")
        x1, y1, x2, y2 = box
        if not (0 <= x1 < x2 <= w + 1e-3 and 0 <= y1 < y2 <= h + 1e-3):
            raise SchemaError(f"{sid}: invalid box {box} for image {w}x{h}")
    part, branch = row["source_partition"], row["role_branch"]
    expected = ("teacher" if part in p["teacher_partitions"] else "student" if part in p["student_partitions"]
                else "test" if part in p["test_partitions"] else None)
    if expected is None:
        raise SchemaError(f"{sid}: bad source_partition {part!r}")
    if branch != expected:
        raise SchemaError(f"{sid}: role_branch {branch} does not match partition {part}")
    if (branch == "test") != (row["split"] == "test"):
        raise SchemaError(f"{sid}: split {row['split']} in branch {branch}")
    wp = row["weather_protocol"]
    if wp not in CONDITION_MULTIHOT or row["weather_multihot"] != CONDITION_MULTIHOT[wp]:
        raise SchemaError(f"{sid}: weather_protocol {wp!r} / multihot {row['weather_multihot']}")
    if branch != "test" and ("+" in wp or wp == "undefined"):
        raise SchemaError(f"{sid}: {wp} outside the test branch")
    if branch == "teacher" and part != f"teacher_{wp}":
        raise SchemaError(f"{sid}: {wp} row in {part}")
    if row["image_id"] != row["sample_id"] or row["asset_id"] != row["sample_id"]:
        raise SchemaError(f"{sid}: image_id/asset_id must mirror sample_id")
    if not row["label_path"].endswith(".txt") or row["image_path"].startswith("zip:"):
        raise SchemaError(f"{sid}: bad image_path/label_path")
    if not row["is_synthetic"]:
        if row["asset_type"] != "original" or row["synthetic_method"] is not None or row["parent_source_id"] is not None:
            raise SchemaError(f"{sid}: an original row must have asset_type=original, no synthetic_method/parent")
        return
    for key, typ in {**SYNTHETIC_FIELDS, **V6_BOX_FOG_FIELDS}.items():
        if key not in row:
            raise SchemaError(f"{sid}: synthetic row missing {key!r}")
        if not isinstance(row[key], typ):
            raise SchemaError(f"{sid}: synthetic field {key!r} has type {type(row[key]).__name__}")
    if row["asset_type"] != "synthetic" or row["synthetic_kind"] != "fog" or wp != "fog":
        raise SchemaError(f"{sid}: v6 synthetic rows are fog assets")
    if p["fog_variants"].get(row["fog_variant"]) != row["synthetic_method"]:
        raise SchemaError(f"{sid}: fog_variant {row['fog_variant']!r} / synthetic_method {row['synthetic_method']!r}")
    if row["split"] != "train" or row["parent_source_id"] is None:
        raise SchemaError(f"{sid}: synthetic fog only in train, with a parent")


def validate_rows(rows, profile_name: str = "v4") -> int:
    """Validate manifest rows against a profile; returns the row count."""
    fn = validate_row_v6 if profile_name == "v6" else validate_row
    n = 0
    for n, r in enumerate(rows, 1):
        fn(r)
    return n
