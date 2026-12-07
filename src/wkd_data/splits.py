"""Leak-free source-level split policy and strict role partition (protocol v4).

* BDD100K official ``train`` -> ``train`` / ``val`` by a salted hash of the
  source video (the 100k set has one key frame per video).
* BDD100K official ``val``   -> ``test`` (locked; pool ``locked_test``).
* Every train/val source then gets exactly one role pool from a salted hash of its source id, following
  ``source_partition.rules`` (per raw weather tag): ``benign_{teacher,student}_source``,
  ``clear_fog_{teacher,student}_source``, ``rain_*``, ``raw_fog_*``, ``snow_*``.  Teacher and student pools are
  source-disjoint per condition.  ``undefined`` weather is OOD-test only (train/val undefined -> ``none``).

Splits and pools are frozen (written + hashed) before any synthetic image is generated; every synthetic sample
inherits the split and the pool of its parent source.
"""
from __future__ import annotations

import csv
import hashlib
from pathlib import Path

from .constants import NO_POOL, POOL_BRANCH, POOL_CONDITION, TEST_POOL, WEATHER_PROTOCOL
from .utils import stable_unit_hash


def assign_splits(rows: list[dict], val_fraction: float, salt: str) -> None:
    for row in rows:
        if row["original_split"] == "val":
            row["split"] = "test"
        elif row["original_split"] == "train":
            row["split"] = "val" if stable_unit_hash(row["source_video"], salt) < val_fraction else "train"
        else:
            raise ValueError(f"unexpected original split {row['original_split']!r} for {row['sample_id']}")


def write_split_assignment(rows: list[dict], path: str | Path) -> str:
    """Write the frozen split table and return its SHA-256."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ordered = sorted(rows, key=lambda r: r["sample_id"])
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["sample_id", "source_video", "source_dataset", "original_split", "split", "weather", "source_partition"])
        for r in ordered:
            w.writerow([r["sample_id"], r["source_video"], r["source_dataset"], r["original_split"], r["split"],
                        r["weather"], r.get("source_partition", "none")])
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_no_leakage(rows: list[dict]) -> list[str]:
    """Return a list of violations (empty when the split is leak-free)."""
    errors: list[str] = []
    for key in ("source_video", "source_image_id"):
        seen: dict[str, str] = {}
        for r in rows:
            k = r[key]
            group = "train" if r["split"] == "train" else "heldout:" + r["split"]
            prev = seen.get(k)
            if prev is None:
                seen[k] = group
            elif prev != group and ("train" in (prev, group)):
                errors.append(f"{key} {k} appears in {prev} and {group}")
            elif prev != group and {prev, group} == {"heldout:val", "heldout:test"}:
                errors.append(f"{key} {k} appears in val and test")
    return errors


# ---------------------------------------------------------------- protocol v4: strict role partition
DEFAULT_PARTITION_RULES = [
    {"weather": ["clear"], "pools": {"benign_teacher_source": 0.25, "benign_student_source": 0.25,
                                     "clear_fog_teacher_source": 0.25, "clear_fog_student_source": 0.25}},
    {"weather": ["partly cloudy", "overcast"], "pools": {"benign_teacher_source": 0.5, "benign_student_source": 0.5}},
    {"weather": ["rainy"], "pools": {"rain_teacher_source": 0.5, "rain_student_source": 0.5}},
    {"weather": ["foggy"], "pools": {"raw_fog_teacher_source": 0.5, "raw_fog_student_source": 0.5}},
    {"weather": ["snowy"], "pools": {"snow_teacher_source": 0.5, "snow_student_source": 0.5}},
]


class PartitionConfigError(ValueError):
    pass


def check_partition_rules(rules: list[dict]) -> None:
    seen: set[str] = set()
    for rule in rules:
        weathers = set(rule["weather"])
        if weathers & seen:
            raise PartitionConfigError(f"weather {sorted(weathers & seen)} appears in two partition rules")
        seen |= weathers
        bad_w = sorted(w for w in weathers if WEATHER_PROTOCOL.get(w) in (None, "undefined"))
        if bad_w:
            raise PartitionConfigError(f"partition rule for {bad_w}: only controlled weather tags get a role")
        for pool, frac in rule["pools"].items():
            if pool not in POOL_CONDITION:
                raise PartitionConfigError(f"unknown pool {pool!r}; allowed {sorted(POOL_CONDITION)}")
            if float(frac) <= 0:
                raise PartitionConfigError(f"pool {pool} needs a positive fraction")
            wrong = [w for w in weathers if WEATHER_PROTOCOL[w] != POOL_CONDITION[pool]]
            if wrong:
                raise PartitionConfigError(f"pool {pool} ({POOL_CONDITION[pool]}) cannot hold weather {wrong}")
        branches = {POOL_BRANCH[p] for p in rule["pools"]}
        if branches != {"teacher", "student"}:
            raise PartitionConfigError(f"rule {sorted(weathers)} must feed both a teacher and a student pool")


def assign_source_partition(rows: list[dict], rules: list[dict] | None, salt: str) -> None:
    """Deterministic role pool per source (salted hash of the source video, fractions normalised per rule)."""
    rules = rules or DEFAULT_PARTITION_RULES
    check_partition_rules(rules)
    table = {}
    for rule in rules:
        total = sum(float(v) for v in rule["pools"].values())
        edges, acc = [], 0.0
        for pool, frac in rule["pools"].items():
            acc += float(frac) / total
            edges.append((acc, pool))
        for w in rule["weather"]:
            table[w] = edges
    for r in rows:
        if r["split"] == "test":
            r["source_partition"], r["role_branch"] = TEST_POOL, "test"
        elif r["weather_original"] in table:
            u = stable_unit_hash(r["source_video"], salt)
            edges = table[r["weather_original"]]
            pool = next((p for e, p in edges if u < e), edges[-1][1])
            r["source_partition"], r["role_branch"] = pool, POOL_BRANCH[pool]
        else:  # undefined (or a tag without a rule) in train/val: never used
            r["source_partition"], r["role_branch"] = NO_POOL, "excluded"


def allowed_roles(r: dict) -> str:
    if r["split"] == "test":
        return "ood_test" if r["weather_protocol"] == "undefined" else "locked_evaluation"
    p = r.get("source_partition", NO_POOL)
    roles = {
        "benign_teacher_source": "teacher_benign",
        "benign_student_source": "student/weathernet",
        "clear_fog_teacher_source": "depth_fog->teacher_fog",
        "clear_fog_student_source": "depth_fog->student/weathernet",
        "rain_teacher_source": "teacher_rain",
        "rain_student_source": "student/weathernet (+rain+fog)",
        "raw_fog_teacher_source": "teacher_fog",
        "raw_fog_student_source": "student/weathernet",
        "snow_teacher_source": "teacher_snow",
        "snow_student_source": "student/weathernet (+snow+fog)",
    }
    return roles.get(p, "excluded")


def write_source_partition(rows: list[dict], path: str | Path) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ordered = sorted((r for r in rows if not r["is_synthetic"]), key=lambda r: r["source_image_id"])
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["source_id", "source_dataset", "original_split", "split", "weather_original", "weather_protocol",
                    "source_partition", "role_branch", "allowed_roles"])
        for r in ordered:
            w.writerow([r["source_image_id"], r["source_dataset"], r["original_split"], r["split"],
                        r["weather_original"], r["weather_protocol"], r.get("source_partition", NO_POOL),
                        r.get("role_branch", "excluded"), allowed_roles(r)])
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_overlap_audit(rows: list[dict]) -> dict:
    """Pairwise overlap (source ids and videos, descendants included) between every pair of role pools, with the
    teacher-vs-student overlap per condition reported explicitly."""
    by_pool: dict[str, dict[str, set]] = {p: {"source_id": set(), "source_video": set()} for p in POOL_CONDITION}
    for r in rows:
        p = r.get("source_partition", NO_POOL)
        if p in by_pool:
            by_pool[p]["source_id"].add(r["source_image_id"])
            by_pool[p]["source_video"].add(r["source_video"])
    pools = list(POOL_CONDITION)
    pairs = {}
    for i, a in enumerate(pools):
        for b in pools[i + 1:]:
            pairs[f"{a}|{b}"] = {k: len(by_pool[a][k] & by_pool[b][k]) for k in ("source_id", "source_video")}
    per_condition = {}
    for cond in ("benign", "rain", "fog", "snow"):
        t = set().union(*[by_pool[p]["source_id"] for p in pools if POOL_CONDITION[p] == cond and POOL_BRANCH[p] == "teacher"])
        s_ = set().union(*[by_pool[p]["source_id"] for p in pools if POOL_CONDITION[p] == cond and POOL_BRANCH[p] == "student"])
        per_condition[cond] = {"teacher_sources": len(t), "student_sources": len(s_), "overlap": len(t & s_)}
    return {"sources_per_pool": {p: len(v["source_id"]) for p, v in by_pool.items()},
            "teacher_vs_student": per_condition, "overlaps": pairs,
            "ok": all(v["source_id"] == 0 and v["source_video"] == 0 for v in pairs.values())}


def check_source_partition_disjoint(rows: list[dict]) -> list[str]:
    """A source image / video (and every synthetic descendant) belongs to exactly one role pool and one split."""
    errors = []
    for key in ("source_image_id", "source_video"):
        side: dict[str, tuple] = {}
        for r in rows:
            p = r.get("source_partition", NO_POOL)
            if p == NO_POOL:
                continue
            prev = side.setdefault(r[key], (p, r["split"]))
            if prev != (p, r["split"]):
                errors.append(f"{key} {r[key]} is in both {prev} and {(p, r['split'])}")
    return errors


def synthetic_parent_audit(rows: list[dict]) -> dict:
    """Every synthetic / control row stays in the pool, branch and split of its parent source."""
    parents = {r["source_image_id"]: r for r in rows if not r["is_synthetic"]}
    bad = []
    for r in rows:
        if not r["is_synthetic"]:
            continue
        par = parents.get(r["parent_source_id"])
        if par is None:
            continue  # parent not shipped in any manifest (e.g. teacher fog source): checked via the csv
        if (par["source_partition"], par["split"], par["role_branch"]) != (r["source_partition"], r["split"], r["role_branch"]):
            bad.append(r["sample_id"])
    n = sum(1 for r in rows if r["is_synthetic"])
    return {"ok": not bad, "n_synthetic": n, "violations": bad[:20]}
