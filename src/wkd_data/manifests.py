"""Derive every task manifest from the master rows (protocol v4, plan section 3.5-3.6).

Role pools (strict, source-disjoint, see :mod:`wkd_data.splits`):

* ``teacher_benign_*``  <- ``benign_teacher_source`` originals (stratified over clear / partly cloudy / overcast)
* ``teacher_rain_*``    <- ``rain_teacher_source`` originals
* ``teacher_fog_*``     <- ``raw_fog_teacher_source`` originals  +  depth fog of ``clear_fog_teacher_source``
* ``teacher_snow_*``    <- ``snow_teacher_source`` originals
* ``student_*``         <- benign / rain / raw-fog / snow student originals + depth fog of ``clear_fog_student_source``
                           + rain+fog (``rain_student_source``) + snow+fog (``snow_student_source``)
* ``weather_multilabel_*`` = the student distribution (WeatherNet)
* ``student_train_nomix``  = ``student_train`` without the mixed-weather assets (experiment E0)
* ``student_train_fog_{none,random,depth}`` = fog-synthesis ablation (same parent ids and counts)

Teachers never see mixed weather.  Locked evaluation manifests come from the official BDD val split (plus the
optional ACDC fog set); ``undefined`` weather goes only to ``undefined_weather_ood_test``.
"""
from __future__ import annotations

import collections
import math
from typing import Callable

from .constants import CLASSES, MIXED_CONDITIONS, SYNTHETIC_METHODS
from .utils import stable_unit_hash

Pred = Callable[[dict], bool]
TRAINING_PREFIXES = ("teacher_", "student_", "weather_multilabel_")
TEACHER_FAMILIES = ["teacher_benign", "teacher_rain", "teacher_fog", "teacher_snow"]
TEACHER_MANIFESTS = [f"{f}_{s}" for f in TEACHER_FAMILIES for s in ("train", "val")]
STUDENT_MANIFESTS = ["student_train", "student_val", "student_train_nomix"]
WEATHER_MANIFESTS = ["weather_multilabel_train", "weather_multilabel_val"]
FOG_ABLATION_MANIFESTS = {"none": "student_train_fog_none", "random": "student_train_fog_random",
                          "depth": "student_train_fog_depth"}
REAL_EVAL_MANIFESTS = ["bdd_test", "bdd_real_fog_test"]
SYNTHETIC_EVAL_MANIFESTS = ["synthetic_rain_fog_test", "synthetic_snow_fog_test"]
ACDC_MANIFEST = "acdc_fog_test"                  # optional input; built only when ACDC is enabled
OOD_MANIFEST = "undefined_weather_ood_test"
EVAL_MANIFESTS = [*REAL_EVAL_MANIFESTS, *SYNTHETIC_EVAL_MANIFESTS]
STUDENT_REAL_POOLS = {"benign_student_source", "rain_student_source", "raw_fog_student_source", "snow_student_source"}
STUDENT_SYNTH_POOLS = {"clear_fog_student_source", "rain_student_source", "snow_student_source"}


def _sorted(rows) -> list[dict]:
    return sorted(rows, key=lambda r: r["sample_id"])


def _hash_order(rows: list[dict], salt: str) -> list[dict]:
    return sorted(rows, key=lambda r: stable_unit_hash(r["sample_id"], salt))


def _cap_per_weather(rows: list[dict], caps: dict | None, salt: str) -> list[dict]:
    if not caps:
        return _sorted(rows)
    by_w: dict[str, list[dict]] = collections.defaultdict(list)
    for r in rows:
        by_w[r["weather_original"]].append(r)
    out = []
    for w, group in by_w.items():
        cap = caps.get(w)
        out.extend(_hash_order(group, salt + w) if cap is None else _hash_order(group, salt + w)[: int(cap)])
    return _sorted(out)


def real_bdd(split: str) -> Pred:
    return lambda r: r["source_dataset"] == "bdd100k" and not r["is_synthetic"] and r["split"] == split


def depth_synth(split: str, partitions: set[str] | None = None, conditions: set[str] | None = None) -> Pred:
    return lambda r: (r["is_synthetic"] and r["fog_variant"] == "depth" and r["split"] == split
                      and (partitions is None or r["source_partition"] in partitions)
                      and (conditions is None or r["weather_protocol"] in conditions))


def stratified_sample(rows: list[dict], n: int, key: str, salt: str) -> list[dict]:
    """``n`` rows drawn proportionally to the ``key`` strata (largest remainder), hash-ordered inside a stratum."""
    if n >= len(rows):
        return list(rows)
    groups: dict[str, list[dict]] = collections.defaultdict(list)
    for r in rows:
        groups[r[key]].append(r)
    exact = {g: n * len(v) / len(rows) for g, v in groups.items()}
    alloc = {g: int(math.floor(x)) for g, x in exact.items()}
    for g in sorted(groups, key=lambda g: exact[g] - alloc[g], reverse=True)[: n - sum(alloc.values())]:
        alloc[g] += 1
    out = []
    for g, v in groups.items():
        out.extend(_hash_order(v, salt + g)[: alloc[g]])
    return out


def balance_teachers(groups: dict[str, dict[str, list[dict]]], bal: dict, salt: str) -> tuple[dict, dict]:
    """Equal quota N of unique sources per teacher (plan 3.6).

    ``groups[family] = {"real": [...], "synthetic": [...]}``.  ``N = min(available)`` (optionally capped by
    ``max_sources``).  T_benign is stratified over its raw weather tags; T_fog takes raw fog first and fills up to
    ``N`` with depth fog, keeping at least ``fog_min_synthetic_fraction`` synthetic when configured.
    Returns (rows per family, quota report).
    """
    avail = {f: len(g["real"]) + len(g["synthetic"]) for f, g in groups.items()}
    mode = bal.get("mode", "equal_quota")
    n = min(avail.values()) if avail else 0
    if bal.get("max_sources") is not None:
        n = min(n, int(bal["max_sources"]))
    out, report = {}, {"mode": mode, "available_sources": avail, "quota": n if mode == "equal_quota" else None}
    for fam, g in groups.items():
        real, syn = g["real"], g["synthetic"]
        if mode != "equal_quota":
            chosen_real, chosen_syn = real, syn
        elif fam == "teacher_fog":
            min_syn = float(bal.get("fog_min_synthetic_fraction") or 0.0)
            n_syn_min = min(len(syn), int(math.ceil(n * min_syn)))
            n_real = min(len(real), n - n_syn_min)
            n_syn = min(len(syn), n - n_real)
            chosen_real = _hash_order(real, salt + fam + "r")[:n_real]
            chosen_syn = _hash_order(syn, salt + fam + "s")[:n_syn]
        elif fam == "teacher_benign":
            chosen_real, chosen_syn = stratified_sample(real, n, "weather_original", salt + fam), []
        else:
            chosen_real, chosen_syn = _hash_order(real, salt + fam)[:n], []
        rows = _sorted(chosen_real + chosen_syn)
        out[fam] = rows
        report[fam] = teacher_budget(rows)
    eff = max((len(v) for v in out.values()), default=0)
    for fam in out:
        k = len(out[fam])
        report[fam]["effective_samples_per_epoch"] = eff if bal.get("oversample_to_max") else k
        report[fam]["oversampling_factor"] = (eff / k if k and bal.get("oversample_to_max") else 1.0)
    return out, report


def teacher_budget(rows: list[dict]) -> dict:
    boxes = collections.Counter()
    for r in rows:
        for c in r["labels"]:
            boxes[CLASSES[c]] += 1
    n_real_fog = sum(1 for r in rows if not r["is_synthetic"] and r["weather_protocol"] == "fog")
    n_syn = sum(1 for r in rows if r["is_synthetic"])
    return {"unique_source_images": len({r["source_image_id"] for r in rows}), "images": len(rows),
            "boxes_per_class": {c: boxes[c] for c in CLASSES}, "raw_fog_images": n_real_fog,
            "synthetic_fog_images": n_syn,
            "raw_to_synthetic_fog_ratio": (f"{n_real_fog}:{n_syn}" if (n_real_fog or n_syn) else None),
            "weather_original": dict(collections.Counter(r["weather_original"] for r in rows))}


def make_none_control(syn_row: dict, source_row: dict) -> dict:
    """No-fog control of a depth-fog sample: the parent source image with the same boxes (fog ablation F0)."""
    drop = ("depth_path", "visibility_m", "beta", "atmospheric_light_rgb", "is_synthesis_source")
    new = {k: v for k, v in syn_row.items() if k not in drop}
    sid = f"{syn_row['source_image_id']}_{syn_row['weather_protocol'].replace('+', '_')}_none"
    new.update({
        "sample_id": sid,
        "image_id": sid,
        "asset_id": sid,
        "image_path": source_row["image_path"],
        "label_path": source_row.get("label_path", ""),
        "weather": source_row["weather"],
        "weather_protocol": source_row["weather_protocol"],
        "weather_multihot": list(source_row["weather_multihot"]),
        "asset_type": "ablation_control",
        "synthetic_method": SYNTHETIC_METHODS["none"],
        "fog_variant": "none",
        "recipe_version": "none",
        "recipe_name": "none",
        "seed": 0,
        "depth_model_name": None,
        "depth_model_revision": None,
        "atmospheric_light_method": "none",
        "paired_depth_sample_id": syn_row["sample_id"],
    })
    return new


def build_manifests(rows: list[dict], cfg: dict, salt: str) -> tuple[dict[str, list[dict]], dict]:
    """Returns (manifests, teacher quota report)."""
    m: dict[str, list[dict]] = {}
    sel = lambda pred: [r for r in rows if pred(r)]  # noqa: E731
    mcfg = cfg.get("manifests", {})

    # ---- teachers: exactly T_benign, T_rain, T_fog, T_snow, single conditions only, equal quota
    bal = mcfg.get("teacher_balance", {}) or {}
    quota = {}
    for split in ("train", "val"):
        real = sel(real_bdd(split))
        pool = lambda p: [r for r in real if r["source_partition"] == p]  # noqa: E731
        groups = {
            "teacher_benign": {"real": pool("benign_teacher_source"), "synthetic": []},
            "teacher_rain": {"real": pool("rain_teacher_source"), "synthetic": []},
            "teacher_fog": {"real": pool("raw_fog_teacher_source"),
                            "synthetic": sel(depth_synth(split, {"clear_fog_teacher_source"}, {"fog"}))},
            "teacher_snow": {"real": pool("snow_teacher_source"), "synthetic": []},
        }
        chosen, rep = balance_teachers(groups, bal, salt + split)
        quota[split] = rep
        for fam, rs in chosen.items():
            m[f"{fam}_{split}"] = rs

    # ---- student (= WeatherNet distribution)
    scfg = mcfg.get("student", {})
    for split in ("train", "val"):
        real = [r for r in sel(real_bdd(split)) if r["source_partition"] in STUDENT_REAL_POOLS]
        real = _cap_per_weather(real, scfg.get(f"real_caps_{split}"), salt + "stu" + split)
        syn = sel(depth_synth(split, STUDENT_SYNTH_POOLS))
        m[f"student_{split}"] = _sorted(real + syn)
        m[f"weather_multilabel_{split}"] = list(m[f"student_{split}"])
    m["student_train_nomix"] = [r for r in m["student_train"] if r["weather_protocol"] not in MIXED_CONDITIONS]

    # ---- offline fog-synthesis ablation: identical rows except the fogged part (all depth-fog-derived rows)
    by_id = {r["sample_id"]: r for r in rows}
    random_of = {r["paired_depth_sample_id"]: r for r in rows if r.get("is_synthetic") and r["fog_variant"] == "random"}
    base = m["student_train"]
    syn_part = [r for r in base if r["is_synthetic"]]
    if syn_part and all(r["sample_id"] in random_of for r in syn_part):
        real_part = [r for r in base if not r["is_synthetic"]]
        m[FOG_ABLATION_MANIFESTS["depth"]] = list(base)
        m[FOG_ABLATION_MANIFESTS["random"]] = _sorted(real_part + [random_of[r["sample_id"]] for r in syn_part])
        m[FOG_ABLATION_MANIFESTS["none"]] = _sorted(
            real_part + [make_none_control(r, by_id[r["source_image_id"]]) for r in syn_part])

    # ---- locked evaluation (official BDD val; held-out parents) + optional ACDC + OOD
    test_real = sel(real_bdd("test"))
    m["bdd_test"] = _sorted(r for r in test_real if r["weather_protocol"] != "undefined")
    m["bdd_real_fog_test"] = _sorted(r for r in test_real if r["weather_protocol"] == "fog")
    m["synthetic_rain_fog_test"] = _sorted(sel(depth_synth("test", None, {"rain+fog"})))
    m["synthetic_snow_fog_test"] = _sorted(sel(depth_synth("test", None, {"snow+fog"})))
    acdc = [r for r in rows if r["source_dataset"] == "acdc"]
    if acdc:
        m[ACDC_MANIFEST] = _sorted(acdc)
    m[OOD_MANIFEST] = _sorted(r for r in test_real if r["weather_protocol"] == "undefined")
    return m, quota


MANIFEST_DESCRIPTIONS = {
    "teacher_benign_train": "benign_teacher_source originals (clear / partly cloudy / overcast, stratified); T_benign.",
    "teacher_benign_val": "Same policy, val split.",
    "teacher_rain_train": "rain_teacher_source originals (real BDD rainy); T_rain.",
    "teacher_rain_val": "Same policy, val split.",
    "teacher_fog_train": "raw_fog_teacher_source originals + depth fog of clear_fog_teacher_source; T_fog.",
    "teacher_fog_val": "Same policy, val split.",
    "teacher_snow_train": "snow_teacher_source originals (real BDD snowy); T_snow.",
    "teacher_snow_val": "Same policy, val split.",
    "student_train": "Student pools: benign + rain + raw fog + snow originals, depth fog of clear_fog_student_source, "
                     "rain+fog and snow+fog of the student rain/snow sources.",
    "student_val": "Same policy on the val split (checkpoint selection).",
    "student_train_nomix": "student_train without the rain+fog / snow+fog assets (experiment E0).",
    "weather_multilabel_train": "WeatherNet training set = student_train (multi-hot [benign, rain, fog, snow]).",
    "weather_multilabel_val": "WeatherNet validation set = student_val.",
    "student_train_fog_depth": "Fog ablation F2: identical to student_train (depth-aware fog).",
    "student_train_fog_random": "Fog ablation F1: every depth-fog-derived row replaced by an offline RandomFog of the same parent.",
    "student_train_fog_none": "Fog ablation F0: every depth-fog-derived row replaced by its unfogged parent.",
    "bdd_test": "Real BDD test images (official val, undefined excluded); per-weather via `weather`.",
    "bdd_real_fog_test": "Real BDD foggy test images (official val), held out.",
    "acdc_fog_test": "ACDC fog images (optional external input; never used for train/val), 8 shared classes.",
    "synthetic_rain_fog_test": "Depth fog of held-out rainy test sources (synthetic rain+fog; report separately).",
    "synthetic_snow_fog_test": "Depth fog of held-out snowy test sources (synthetic snow+fog; report separately).",
    "undefined_weather_ood_test": "Official BDD val images with weather=undefined: OOD test only (never used for "
                                  "selection, tuning or early stopping).",
}
