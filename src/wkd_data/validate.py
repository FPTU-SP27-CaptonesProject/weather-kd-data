"""Release completion checks (data-v4)."""
from __future__ import annotations

import collections
import csv
import logging
import math
from pathlib import Path

from .audit import data_v4_report
from .constants import (
    CLASS_MAP_VERSION,
    CLASSES,
    CONDITION_MULTIHOT,
    FOG_RESULT,
    MANIFEST_SCHEMA_VERSION,
    MIXED_CONDITIONS,
    OPTIONAL_RAW_FILE_KEYS,
    PROTOCOL_VERSION,
    RAW_FILE_KEYS,
    STUDENT_POOLS,
    TEACHER_POOLS,
    WEATHER_PROTOCOL,
)
from .hub import DataRepo, parse_ref
from .manifests import (
    ACDC_MANIFEST,
    EVAL_MANIFESTS,
    FOG_ABLATION_MANIFESTS,
    OOD_MANIFEST,
    STUDENT_MANIFESTS,
    TEACHER_MANIFESTS,
    TRAINING_PREFIXES,
    WEATHER_MANIFESTS,
)
from .release import read_release
from .schema import SchemaError, validate_row
from .splits import check_no_leakage, check_source_partition_disjoint, source_overlap_audit, synthetic_parent_audit
from .utils import iter_jsonl, read_json, sha256_file

LOG = logging.getLogger("wkd.validate")

REQUIRED_MANIFESTS = [*TEACHER_MANIFESTS, *STUDENT_MANIFESTS, *WEATHER_MANIFESTS, *FOG_ABLATION_MANIFESTS.values(),
                      *EVAL_MANIFESTS, OOD_MANIFEST]
OPTIONAL_MANIFESTS = [ACDC_MANIFEST]
# which role pools each training manifest family may draw from (strict teacher / student disjointness)
ALLOWED_POOLS = {**TEACHER_POOLS, "student": STUDENT_POOLS, "weather_multilabel": STUDENT_POOLS}


class Report:
    def __init__(self) -> None:
        self.errors: list[str] = []
        self.warnings: list[str] = []
        self.checks: dict[str, bool] = {}

    def check(self, name: str, ok: bool, msg: str = "") -> None:
        self.checks[name] = self.checks.get(name, True) and ok
        if not ok:
            self.errors.append(f"[{name}] {msg}")

    def warn(self, msg: str) -> None:
        self.warnings.append(msg)

    @property
    def ok(self) -> bool:
        return not self.errors

    def as_dict(self) -> dict:
        return {"ok": self.ok, "checks": self.checks, "errors": self.errors[:200], "n_errors": len(self.errors),
                "warnings": self.warnings}


def _family(name: str) -> str:
    if name.startswith("student_"):
        return "student"
    if name.startswith("weather_multilabel_"):
        return "weather_multilabel"
    return name.rsplit("_", 1)[0]


def validate_release(release_dir: str | Path, raw_repo: DataRepo | None = None, verify_checksums: bool = True) -> dict:
    release_dir = Path(release_dir)
    rep = Report()
    rel = read_release(release_dir / "release.json")
    prefix = rel["release_path"].rstrip("/")
    rep.check("release.class_map", rel["class_map_version"] == CLASS_MAP_VERSION, rel["class_map_version"])
    rep.check("release.schema", rel.get("manifest_schema_version") == MANIFEST_SCHEMA_VERSION, "manifest schema")
    rep.check("release.protocol", rel.get("protocol") == PROTOCOL_VERSION, f"protocol {rel.get('protocol')}")
    rep.check("release.self_contained_flag", bool(rel.get("self_contained")), "release.json self_contained")
    rep.check("release.processed_repo", rel.get("is_fixture") or (rel.get("processed_repo_id") and
              rel.get("processed_repo_id") != rel.get("raw_repo_id")), "processed repo must differ from raw repo")
    raw_keys = set(rel.get("raw_files") or {})
    rep.check("raw.bdd_json_annotations", set(RAW_FILE_KEYS) <= raw_keys <= set(RAW_FILE_KEYS) | set(OPTIONAL_RAW_FILE_KEYS)
              and rel.get("annotation_source") == "bdd100k_labels_images_json",
              f"raw files {rel.get('raw_files')} (BDD metadata + boxes come from the two BDD JSON files)")
    rep.check("release.mixed_weather_policy", (rel.get("mixed_weather") or {}).get("teacher") is False,
              "release.json mixed_weather.teacher must be false")
    for art in rel["input_artifacts"]:
        if not art.get("pinned") and not rel.get("is_fixture"):
            rep.check("inputs.pinned", False, f"input {art['repo_id']} revision {art['revision']} is not a commit SHA")
    cmap = read_json(release_dir / "metadata" / "class_map.json")
    rep.check("class_map.bdd10", cmap["classes"] == CLASSES and cmap["version"] == CLASS_MAP_VERSION, "class_map.json")
    for f in ("metadata/preprocessing_config.json", "metadata/provenance.jsonl", "splits/source_partition.csv",
              "splits/split_assignment.csv", "reports/data_v4_report.json", "reports/teacher_quota.json",
              "DATASET_CARD.md"):
        rep.check("files.contract", (release_dir / f).exists(), f"{f} missing")
    if rel.get("depth", {}).get("backend") not in (None, "depth_anything") and not rel.get("is_fixture"):
        rep.check("depth.model", False, f"depth backend {rel['depth']['backend']} is only allowed in fixtures")

    # checksums
    if verify_checksums:
        listed = {}
        for line in (release_dir / "checksums.sha256").read_text(encoding="utf-8").splitlines():
            if line.strip():
                h, p = line.split("  ", 1)
                listed[p] = h
        bad = [p for p, h in listed.items() if not (release_dir / p).exists() or sha256_file(release_dir / p) != h]
        rep.check("checksums", not bad, f"{len(bad)} files missing or modified, e.g. {bad[:3]}")
        rep.check("checksums.file", sha256_file(release_dir / "checksums.sha256") == rel.get("checksums_sha256"),
                  "checksums.sha256 does not match release.json")

    # manifests
    man_dir = release_dir / "manifests"
    present = {p.stem for p in man_dir.glob("*.jsonl")}
    required = REQUIRED_MANIFESTS + ([ACDC_MANIFEST] if str(rel.get("acdc_fog_test", "")).startswith("built") else [])
    missing = [m for m in required if m not in present]
    rep.check("manifests.required", not missing, f"missing manifests {missing}")
    unexpected = sorted(present - set(required))
    rep.check("manifests.no_unexpected", not unexpected, f"unexpected manifests {unexpected}")
    all_rows: dict[str, dict] = {}
    by_manifest: dict[str, list[dict]] = {}
    for name in sorted(present):
        by_manifest[name] = list(iter_jsonl(man_dir / f"{name}.jsonl"))
        for r in by_manifest[name]:
            try:
                validate_row(r)
            except SchemaError as e:
                rep.check("schema", False, f"{name}: {e}")
            prev = all_rows.get(r["sample_id"])
            if prev is not None and prev != r:
                rep.check("manifests.consistent", False, f"{r['sample_id']} differs between manifests")
            all_rows[r["sample_id"]] = r
    rows = list(all_rows.values())
    rep.checks.setdefault("schema", True)
    rep.checks.setdefault("manifests.consistent", True)

    # leakage + source pools
    leaks = check_no_leakage(rows)
    rep.check("splits.no_leakage", not leaks, "; ".join(leaks[:5]))
    with open(release_dir / "splits" / "source_partition.csv", encoding="utf-8", newline="") as f:
        table = {r["source_id"]: r for r in csv.DictReader(f)}
    part_errs = check_source_partition_disjoint(rows)
    rep.check("partition.disjoint", not part_errs, "; ".join(part_errs[:5]))
    for r in rows:
        par = table.get(r["parent_source_id"]) if r["is_synthetic"] else None
        if r["is_synthetic"] and (par is None or par["source_partition"] != r["source_partition"]
                                  or par["split"] != r["split"] or par["role_branch"] != r["role_branch"]):
            rep.check("partition.descendants", False, f"{r['sample_id']} not in the pool/split/branch of its parent")
    parent_audit = synthetic_parent_audit(rows)
    rep.check("partition.descendants", parent_audit["ok"], str(parent_audit["violations"]))
    overlap = source_overlap_audit(rows)
    rep.check("partition.no_overlap", overlap["ok"], str(overlap["overlaps"]))
    for name, mrows in by_manifest.items():
        if not name.startswith(TRAINING_PREFIXES):
            continue
        allowed = ALLOWED_POOLS.get(_family(name), set())
        for r in mrows:
            if r["split"] == "test":
                rep.check("splits.test_not_trained", False, f"{r['sample_id']} in {name}")
            if r["weather_protocol"] == "undefined" or r["weather_original"] == "undefined":
                rep.check("undefined.not_trained", False, f"{r['sample_id']} in {name}")
            if r["source_partition"] not in allowed:
                rep.check("partition.roles", False, f"{r['sample_id']} ({r['source_partition']}) in {name}")
            if name.startswith("teacher_"):
                if r["is_synthetic"] and r["fog_variant"] != "depth":
                    rep.check("teachers.depth_fog_only", False, f"{r['sample_id']} in {name}")
                if r["weather_protocol"] in MIXED_CONDITIONS:
                    rep.check("teachers.single_condition", False, f"{r['sample_id']} ({r['weather_protocol']}) in {name}")
                fam = _family(name)
                expected = {"teacher_benign": "benign", "teacher_rain": "rain", "teacher_fog": "fog",
                            "teacher_snow": "snow"}[fam]
                if r["weather_protocol"] != expected:
                    rep.check("teachers.condition", False, f"{r['sample_id']} ({r['weather_protocol']}) in {name}")
                if fam != "teacher_fog" and r["is_synthetic"]:
                    rep.check("teachers.originals_only", False, f"{r['sample_id']} in {name}")
        if name.startswith("teacher_fog"):
            kinds = {(r["is_synthetic"], r["source_partition"]) for r in mrows}
            if not kinds <= {(False, "raw_fog_teacher_source"), (True, "clear_fog_teacher_source")}:
                rep.check("teachers.fog_real_plus_depth_fog", False, f"{name}: {sorted(kinds)}")
    for name in ("train", "val"):
        if by_manifest.get(f"weather_multilabel_{name}") != by_manifest.get(f"student_{name}"):
            rep.check("weathernet.student_distribution", False, f"weather_multilabel_{name} != student_{name}")
    nomix = by_manifest.get("student_train_nomix", [])
    if [r for r in by_manifest.get("student_train", []) if r["weather_protocol"] not in MIXED_CONDITIONS] != nomix:
        rep.check("student.nomix", False, "student_train_nomix is not student_train without the mixed assets")
    for r in by_manifest.get(OOD_MANIFEST, []):
        if r["weather_protocol"] != "undefined" or r["split"] != "test":
            rep.check("undefined.ood_only", False, r["sample_id"])
    for name in [*EVAL_MANIFESTS, ACDC_MANIFEST]:
        for r in by_manifest.get(name, []):
            if r["weather_protocol"] == "undefined" or r["split"] != "test":
                rep.check("undefined.ood_only", False, f"{r['sample_id']} in {name}")
    for k in ("splits.test_not_trained", "undefined.not_trained", "undefined.ood_only", "partition.roles",
              "partition.descendants", "teachers.depth_fog_only", "teachers.single_condition", "teachers.condition",
              "teachers.originals_only", "teachers.fog_real_plus_depth_fog", "weathernet.student_distribution",
              "student.nomix"):
        rep.checks.setdefault(k, True)

    # build-report audits recomputed on the released manifests
    quota = read_json(release_dir / "reports" / "teacher_quota.json")
    audit = data_v4_report([r for r in rows if not r["is_synthetic"]],
                           read_json(release_dir / "metadata" / "parse_report.json"), by_manifest, overlap, quota,
                           parent_audit, release_dir)
    for name, a in audit["audits"].items():
        rep.check(f"audit.{name}", a["ok"], str({k: v for k, v in a.items() if k != "ok"})[:300])

    # fog-synthesis ablation: same source ids, same counts, only the synthetic image differs
    abl = {v: by_manifest.get(n) for v, n in FOG_ABLATION_MANIFESTS.items()}
    if all(v is not None for v in abl.values()):
        for msg in check_fog_ablation(abl, by_manifest.get("student_train", [])):
            rep.check("fog_ablation.matched", False, msg)
    rep.checks.setdefault("fog_ablation.matched", True)

    # annotation provenance: every BDD row comes from one of the two BDD JSON files
    for r in rows:
        lf = str(r["provenance"].get("labels_file", ""))
        ok = lf.startswith("bdd100k_labels_images_") if r["source_dataset"] == "bdd100k" else bool(lf)
        if not ok:
            rep.check("labels.bdd_json_provenance", False, f"{r['sample_id']}: {lf}")
    rep.checks.setdefault("labels.bdd_json_provenance", True)

    # YOLO label files agree with the manifest boxes
    for r in rows:
        lp = release_dir / r["label_path"][len(prefix) + 1:] if r["label_path"].startswith(prefix + "/") else None
        if lp is None or not lp.exists():
            rep.check("labels.yolo_files", False, f"{r['sample_id']}: {r['label_path']} missing")
            continue
        lines = [ln.split() for ln in lp.read_text(encoding="utf-8").splitlines() if ln.strip()]
        ok = len(lines) == len(r["labels"])
        for ln, b, c in zip(lines, r["boxes"], r["labels"]):
            cx, cy = (b[0] + b[2]) / 2 / r["width"], (b[1] + b[3]) / 2 / r["height"]
            ok &= int(ln[0]) == c and abs(float(ln[1]) - cx) < 1e-5 and abs(float(ln[2]) - cy) < 1e-5
        if not ok:
            rep.check("labels.yolo_files", False, f"{r['sample_id']}: {r['label_path']} disagrees with the manifest")
    rep.checks.setdefault("labels.yolo_files", True)

    # labels / class map
    for r in rows:
        if any(not (0 <= lab < len(CLASSES)) for lab in r["labels"]):
            rep.check("labels.bdd10", False, r["sample_id"])
    rep.checks.setdefault("labels.bdd10", True)

    # synthetic rows agree with their recipe
    recipes = {rc["name"]: rc for rc in rel.get("fog_recipes", [])}
    c = 0.02
    for r in rows:
        if not r["is_synthetic"]:
            continue
        kind = r["synthetic_kind"]
        src = all_rows.get(r["source_image_id"])
        parent_cond = WEATHER_PROTOCOL.get(r.get("source_weather"))
        ok = kind == "fog" and parent_cond in FOG_RESULT
        if r["fog_variant"] == "none":
            ok &= src is None or r["image_path"] == src["image_path"]
        else:
            ok &= r["weather_protocol"] == FOG_RESULT.get(parent_cond)
            ok &= r["weather_multihot"] == CONDITION_MULTIHOT[r["weather_protocol"]]
        if r["fog_variant"] == "depth":
            ok &= r["recipe_version"] == rel.get("fog_recipe_version")
            rc = recipes.get(r["recipe_name"])
            ok &= rc is not None and rc["visibility_m"][0] <= r["visibility_m"] <= rc["visibility_m"][1]
            ok &= math.isclose(r["beta"], -math.log(c) / r["visibility_m"], rel_tol=1e-3)
            ok &= bool(r.get("depth_model_name")) and r.get("depth_model_revision") is not None
        if src is not None:
            ok &= src["split"] == r["split"] and src["boxes"] == r["boxes"] and src["labels"] == r["labels"]
        if not ok:
            rep.check("synthetic.recipe_agreement", False, r["sample_id"])
    rep.checks.setdefault("synthetic.recipe_agreement", True)

    # referenced files exist
    zip_index: dict[str, set] = {}
    for r in rows:
        refs = [r["image_path"]] + ([r["depth_path"]] if r.get("depth_path") else [])
        for ref in refs:
            repo_file, member = parse_ref(ref)
            if member is not None or not ref.startswith(prefix + "/"):
                rep.check("files.self_contained", False, f"{r['sample_id']}: {ref} is outside the release")
            elif not (release_dir / ref[len(prefix) + 1:]).exists():
                rep.check("files.exist", False, ref)
        src_ref = r["provenance"].get("source_image_ref")
        if raw_repo is not None and src_ref and not raw_repo.ref_exists(src_ref, zip_index):
            rep.check("files.raw_provenance", False, src_ref)
    for k in ("files.exist", "files.self_contained", "files.raw_provenance"):
        rep.checks.setdefault(k, True)
    if raw_repo is None:
        rep.warn("raw provenance references were not checked (pass the raw repo to check them)")

    # visual audit
    kinds_recipes = {(r["synthetic_kind"], r["recipe_name"]) for r in rows if r["is_synthetic"] and r["fog_variant"] != "none"}
    grid_dir = release_dir / "reports" / "fog_audit"
    for kind, recipe in kinds_recipes:
        if not (grid_dir / f"grid_{kind}_{recipe}.jpg").exists():
            rep.check("fog_audit.grids", False, f"missing grid for {kind}/{recipe}")
    rep.checks.setdefault("fog_audit.grids", True)
    rep.check("reports.audit", (release_dir / "reports" / "audit.md").exists(), "reports/audit.md missing")
    return rep.as_dict()


def check_fog_ablation(variants: dict[str, list[dict]], student_train: list[dict]) -> list[str]:
    """F0/F1/F2 manifests: equal counts, identical source ids, identical boxes, only the fog variant differs."""
    errs = []
    counts = {v: len(rows) for v, rows in variants.items()}
    if len(set(counts.values())) != 1:
        errs.append(f"fog ablation manifests differ in size: {counts}")
    keyed = {}
    for v, rows in variants.items():
        syn = [r for r in rows if r["is_synthetic"]]
        if any(r["fog_variant"] != v for r in syn):
            errs.append(f"student_train_fog_{v} contains a synthetic row of another variant")
        keyed[v] = collections.Counter((r["parent_source_id"], r["synthetic_kind"], tuple(map(tuple, r["boxes"])),
                                        tuple(r["labels"]), r["split"]) for r in syn)
        real = sorted(r["sample_id"] for r in rows if not r["is_synthetic"])
        keyed[v + ":real"] = real
    if keyed.get("none") != keyed.get("random") or keyed.get("random") != keyed.get("depth"):
        errs.append("fog ablation manifests do not share the same synthetic source ids / boxes")
    if not (keyed.get("none:real") == keyed.get("random:real") == keyed.get("depth:real")):
        errs.append("fog ablation manifests do not share the same real rows")
    if student_train and [r["sample_id"] for r in variants["depth"]] != [r["sample_id"] for r in student_train]:
        errs.append("student_train_fog_depth is not identical to student_train")
    return errs
