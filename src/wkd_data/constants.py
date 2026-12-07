"""Canonical protocol constants.

These values are written ONCE into every data release (``class_map.json``,
``preprocessing.json``).  Downstream repositories must read them from the
pinned release through :class:`wkd_data.reader.DataRelease` and only use the
constants below to *check* compatibility, never to re-derive a mapping.
"""
from __future__ import annotations

CLASS_MAP_VERSION = "bdd10-v1"
MANIFEST_SCHEMA_VERSION = "wkd-manifest-v4"
PROTOCOL_VERSION = "weather-kd-protocol-v4"
DATA_RELEASE_NAME = "data-v4"
PREPROCESSING_VERSION = "letterbox640-v1"

CLASSES: list[str] = [
    "pedestrian",
    "rider",
    "car",
    "truck",
    "bus",
    "train",
    "motorcycle",
    "bicycle",
    "traffic light",
    "traffic sign",
]
CLASS_TO_ID = {name: i for i, name in enumerate(CLASSES)}

# data-v4 parses metadata AND boxes from the BDD100K image-label JSON files
# (bdd100k_labels_images_{train,val}.json).  Their vocabulary is the 2018 one
# (person/bike/motor); the newer names are accepted as aliases as well.
BDD_CATEGORY_ALIASES: dict[str, str] = {
    "person": "pedestrian",
    "pedestrian": "pedestrian",
    "rider": "rider",
    "car": "car",
    "truck": "truck",
    "bus": "bus",
    "train": "train",
    "motor": "motorcycle",
    "motorcycle": "motorcycle",
    "bike": "bicycle",
    "bicycle": "bicycle",
    "traffic light": "traffic light",
    "traffic sign": "traffic sign",
}
# Categories that exist in BDD labels but are not detection classes.
BDD_IGNORED_CATEGORIES = {"drivable area", "lane", "other person", "other vehicle", "trailer"}

# ------------------------------------------------------------------ weather (protocol v4)
# Raw BDD weather tag -> protocol condition.  ``partly cloudy`` / ``overcast`` are merged into ``benign`` but
# every row keeps its raw tag in ``weather_original``.  ``undefined`` is a locked OOD test only; any other or
# missing tag is excluded (and counted).
WEATHER_PROTOCOL: dict[str, str] = {
    "clear": "benign",
    "partly cloudy": "benign",
    "overcast": "benign",
    "rainy": "rain",
    "foggy": "fog",
    "snowy": "snow",
    "undefined": "undefined",
}
EXCLUDED_WEATHER = "excluded"
CONTROLLED_WEATHER_TAGS = ["clear", "partly cloudy", "overcast", "rainy", "foggy", "snowy"]

# Multi-hot order (fixed): [benign, rain, fog, snow].  Labels are hard (no masked entries) because every
# condition is defined by the protocol; mixed conditions only exist as offline synthetic assets.
WEATHER_LABELS: list[str] = ["benign", "rain", "fog", "snow"]
UNKNOWN = -1
CONDITION_MULTIHOT: dict[str, list[int]] = {
    "benign": [1, 0, 0, 0],
    "rain": [0, 1, 0, 0],
    "fog": [0, 0, 1, 0],
    "snow": [0, 0, 0, 1],
    "rain+fog": [0, 1, 1, 0],
    "snow+fog": [0, 0, 1, 1],
    "undefined": [UNKNOWN, UNKNOWN, UNKNOWN, UNKNOWN],   # OOD test rows only; never trained on
}
SINGLE_CONDITIONS = ["benign", "rain", "fog", "snow"]
MIXED_CONDITIONS = ["rain+fog", "snow+fog"]

# Offline fog is the only weather transformation.  Applied to a source of condition X it yields:
FOG_RESULT: dict[str, str] = {"benign": "fog", "rain": "rain+fog", "snow": "snow+fog"}

# Offline fog variants.  ``depth`` is the main setup; ``random`` and ``none`` exist only for the
# fog-synthesis ablation and share the parent source ids of the depth rows.
FOG_VARIANTS = ["none", "random", "depth"]
SYNTHETIC_METHODS = {"depth": "depth_fog", "random": "random_fog", "none": "none_control"}
ASSET_TYPES = ["original", "synthetic", "ablation_control"]

# ------------------------------------------------------------------ strict source partition (protocol v4)
# Every train/val source gets exactly one role pool (salted hash of the source id); a source and all its
# synthetic descendants stay in that pool and in the source's split.
POOL_CONDITION: dict[str, str] = {
    "benign_teacher_source": "benign",
    "benign_student_source": "benign",
    "clear_fog_teacher_source": "benign",     # clear sources fogged for T_fog only
    "clear_fog_student_source": "benign",     # clear sources fogged for the student / WeatherNet only
    "rain_teacher_source": "rain",
    "rain_student_source": "rain",
    "raw_fog_teacher_source": "fog",
    "raw_fog_student_source": "fog",
    "snow_teacher_source": "snow",
    "snow_student_source": "snow",
}
POOL_BRANCH: dict[str, str] = {p: ("teacher" if "_teacher_" in p else "student") for p in POOL_CONDITION}
TEST_POOL = "locked_test"
NO_POOL = "none"
SOURCE_PARTITIONS = [*POOL_CONDITION, TEST_POOL, NO_POOL]
ROLE_BRANCHES = ["teacher", "student", "test", "excluded"]

# The four specialists; there is no universal teacher.
TEACHERS = ["T_benign", "T_rain", "T_fog", "T_snow"]
TEACHER_WEATHER = {"T_benign": "benign", "T_rain": "rain", "T_fog": "fog", "T_snow": "snow"}
TEACHER_MANIFEST_PREFIX = {"T_benign": "teacher_benign", "T_rain": "teacher_rain", "T_fog": "teacher_fog",
                           "T_snow": "teacher_snow"}
TEACHER_POOLS = {
    "teacher_benign": {"benign_teacher_source"},
    "teacher_rain": {"rain_teacher_source"},
    "teacher_fog": {"raw_fog_teacher_source", "clear_fog_teacher_source"},
    "teacher_snow": {"snow_teacher_source"},
}
STUDENT_POOLS = {p for p, b in POOL_BRANCH.items() if b == "student"}

# Raw files.  BDD metadata and detection boxes both come from the two BDD JSON files.  The ACDC files are an
# OPTIONAL, evaluation-only input (acdc_fog_test); the build never requires them.
RAW_FILE_KEYS = ["bdd_images_zip", "bdd_labels_train", "bdd_labels_val"]
OPTIONAL_RAW_FILE_KEYS = ["acdc_images_zip", "acdc_annotations_zip"]
ACDC_CATEGORY_ALIASES: dict[str, str] = {
    "person": "pedestrian", "pedestrian": "pedestrian", "rider": "rider", "car": "car", "truck": "truck",
    "bus": "bus", "train": "train", "motorcycle": "motorcycle", "bicycle": "bicycle",
}

# Preprocessing shared by every detector (teachers and student).
PREPROCESSING = {
    "version": PREPROCESSING_VERSION,
    "input_size": 640,
    "letterbox": True,
    "pad_value": 114,
    "keep_aspect_ratio": True,
    "box_format": "xyxy_pixels_original_image",
    "color_order": "RGB",
}

DEFAULT_SEED = 2027
