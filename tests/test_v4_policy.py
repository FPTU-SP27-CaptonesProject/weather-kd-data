"""Protocol-v4 data policy tests (WEATHER_KD_FULL_PIPELINE_V4_PLAN, Module 1 section 3.8)."""
import csv
import io
import json
import shutil
from pathlib import Path

import pytest

from wkd_data.build import RawFileError, check_raw_files, parse_raw, synthesis_jobs
from wkd_data.config import load_yaml
from wkd_data.constants import (
    BDD_CATEGORY_ALIASES,
    CLASSES,
    CONDITION_MULTIHOT,
    DATA_RELEASE_NAME,
    POOL_BRANCH,
    POOL_CONDITION,
    RAW_FILE_KEYS,
    TEACHER_MANIFEST_PREFIX,
    TEACHERS,
    WEATHER_PROTOCOL,
)
from wkd_data.fixtures import RAW_FILES, raw_dir_for
from wkd_data.hub import DataRepo
from wkd_data.manifests import (
    FOG_ABLATION_MANIFESTS,
    OOD_MANIFEST,
    TEACHER_MANIFESTS,
    TRAINING_PREFIXES,
    stratified_sample,
)
from wkd_data.sources import DuplicateRecordError, ParseStats, parse_bdd_labels
from wkd_data.splits import (
    PartitionConfigError,
    assign_source_partition,
    check_partition_rules,
    check_source_partition_disjoint,
    source_overlap_audit,
)
from wkd_data.synth import SynthesisPolicyError
from wkd_data.utils import read_json, read_jsonl
from wkd_data.validate import check_fog_ablation

ROOT = Path(__file__).resolve().parents[1]
REL = f"releases/{DATA_RELEASE_NAME}"


def _manifests(mirror) -> dict[str, list[dict]]:
    d = mirror / REL / "manifests"
    return {p.stem: read_jsonl(p) for p in sorted(d.glob("*.jsonl"))}


def _partition_table(mirror) -> dict[str, dict]:
    with open(mirror / REL / "splits" / "source_partition.csv", encoding="utf-8", newline="") as f:
        return {r["source_id"]: r for r in csv.DictReader(f)}


def _frame(name, weather="rainy", labels=()):
    attrs = {"timeofday": "daytime", "scene": "highway"}
    if weather is not None:
        attrs["weather"] = weather
    return {"name": name, "attributes": attrs, "labels": list(labels)}


def _box(cat, x1, y1, x2, y2):
    return {"category": cat, "box2d": {"x1": x1, "y1": y1, "x2": x2, "y2": y2}, "attributes": {}}


# ----------------------------------------------------------------------------- 3.1 parser
def test_bdd_json_parser_reads_metadata_and_detection_boxes():
    frames = [
        _frame("a.jpg", "rainy", [_box("car", 10, 10, 50, 40), _box("person", 60, 10, 80, 60),
                                  {"category": "drivable area", "poly2d": []}, _box("trailer", 1, 1, 90, 90),
                                  _box("bus", 300, 300, 200, 350), _box("bike", 5, 5, 5.5, 30)]),
        _frame("b.jpg", "overcast", [_box("traffic sign", 1, 1, 20, 20)]),
        _frame("c.jpg", "snowy", []),
        _frame("d.jpg", "weird-tag", [_box("car", 1, 1, 20, 20)]),
        _frame("e.jpg", None, [_box("car", 1, 1, 20, 20)]),
        _frame("f.jpg", "undefined", [_box("car", 1, 1, 20, 20)]),
        _frame("gone.jpg", "clear", [_box("car", 1, 1, 9, 9)]),
    ]
    index = {n: f"100k/train/{n}" for n in ("a.jpg", "b.jpg", "c.jpg", "d.jpg", "e.jpg", "f.jpg", "z.jpg")}
    rows, rep = parse_bdd_labels(io.BytesIO(json.dumps(frames).encode()), "train", index, "imgs.zip",
                                 "bdd100k_labels_images_train.json", 2, ParseStats())
    by = {r["sample_id"]: r for r in rows}
    # metadata and boxes come from the same record
    a = by["bdd_a"]
    assert (a["weather"], a["weather_original"], a["weather_protocol"], a["scene"]) == ("rainy", "rainy", "rain", "highway")
    assert a["labels"] == [CLASSES.index("car"), CLASSES.index("pedestrian")]
    assert a["boxes"][0] == [10.0, 10.0, 50.0, 40.0] and a["weather_multihot"] == [0, 1, 0, 0]
    # partly cloudy / overcast are merged into benign but the raw tag is kept
    assert by["bdd_b"]["weather_original"] == "overcast" and by["bdd_b"]["weather_protocol"] == "benign"
    assert by["bdd_b"]["weather_multihot"] == [1, 0, 0, 0]
    assert by["bdd_f"]["weather_protocol"] == "undefined"
    assert by["bdd_c"]["boxes"] == [] and "bdd_gone" not in by
    # missing / unknown weather is excluded and reported with its reason
    assert "bdd_d" not in by and "bdd_e" not in by
    assert rep["excluded_weather"] == 2 and rep["excluded_weather_by_value"] == {"missing": 1, "other:weird-tag": 1}
    assert all(r["provenance"]["labels_file"] == "bdd100k_labels_images_train.json" for r in rows)
    # every dropped box is counted with its reason
    assert rep["dropped_boxes_by_reason"] == {"no_box2d": 1, "category_not_in_class_map": 1,
                                              "invalid_box_coordinates": 1, "box_too_small_after_clip": 1}
    assert rep["dropped_categories"] == {"trailer": 1}
    assert rep["image_missing_in_zip"] == 1 and rep["images_in_zip_without_record"] == 1
    with pytest.raises(DuplicateRecordError):
        parse_bdd_labels(io.BytesIO(json.dumps(frames + frames[:1]).encode()), "train", index, "imgs.zip",
                         "x.json", 2, ParseStats())


def test_no_external_detection_archive_required(mirror, tmp_path):
    # a raw mirror with ONLY the image zip and the two BDD JSON files is enough to parse everything
    raw = raw_dir_for(mirror)
    only = tmp_path / "raw_bdd_only"
    only.mkdir()
    for f in RAW_FILES.values():
        shutil.copy(raw / f, only / f)
    repo = DataRepo(local_dir=only)
    cfg = {"raw_files": dict(RAW_FILES), "filters": {"min_box_side_px": 2}}
    assert sorted(check_raw_files(cfg, repo)) == sorted(RAW_FILE_KEYS)
    rows, reports = parse_raw(cfg, repo, ParseStats())
    assert rows and all(r["source_dataset"] == "bdd100k" and r["boxes"] is not None for r in rows)
    assert {r["provenance"]["labels_file"] for r in rows} == {RAW_FILES["bdd_labels_train"], RAW_FILES["bdd_labels_val"]}
    # the default config needs exactly those three files; ACDC is an optional evaluation input, disabled
    cfg = load_yaml(ROOT / "configs" / "data-v4.yaml")
    assert cfg["raw_files"] == {"bdd_images_zip": "bdd100k_images_100k.zip",
                                "bdd_labels_train": "bdd100k_labels_images_train.json",
                                "bdd_labels_val": "bdd100k_labels_images_val.json"}
    assert cfg["acdc_fog_test"]["enabled"] is False
    assert cfg["data"]["repo_id"] == "doancuavahk/weather-kd-bdd100k-acdc"
    assert cfg["output"]["repo_id"] == "doancuavahk/weather-kd-bdd100k-acdc-processed"
    # no code path, config, script or doc requires a separate BDD detection archive
    banned = ["det" + "_20", "bdd100k_" + "det", "Detection " + "2020"]
    for p in [*(ROOT / "src").rglob("*.py"), *(p for p in (ROOT / "configs").rglob("*") if p.is_file()),
              *(ROOT / "scripts").glob("*.py"), *(ROOT / "scripts").glob("*.sh"), *(ROOT / "docs").glob("*.md"),
              ROOT / "README.md"]:
        assert not any(b in p.read_text("utf-8") for b in banned), p
    # the BDD rows of the released fixture come from the BDD JSON files
    rel = read_json(mirror / REL / "release.json")
    assert rel["annotation_source"] == "bdd100k_labels_images_json"
    for rows in _manifests(mirror).values():
        for r in rows:
            if r["source_dataset"] == "bdd100k":
                assert r["provenance"]["labels_file"].startswith("bdd100k_labels_images_")
    # an unsupported raw-file key, a missing raw file, or ACDC enabled without its files fail clearly
    with pytest.raises(RawFileError, match="unsupported keys"):
        check_raw_files({"raw_files": {**RAW_FILES, "extra_labels_zip": "x.zip"}}, repo)
    with pytest.raises(RawFileError, match="not found"):
        check_raw_files({"raw_files": {**RAW_FILES, "bdd_labels_val": "nope.json"}}, repo)
    with pytest.raises(RawFileError, match="acdc"):
        check_raw_files({"raw_files": dict(RAW_FILES), "acdc_fog_test": {"enabled": True}}, repo)


def test_detection_class_mapping_is_valid(mirror):
    assert len(CLASSES) == 10 and set(BDD_CATEGORY_ALIASES.values()) == set(CLASSES)
    for legacy, canon in (("person", "pedestrian"), ("bike", "bicycle"), ("motor", "motorcycle")):
        assert BDD_CATEGORY_ALIASES[legacy] == canon
    cmap = read_json(mirror / REL / "metadata" / "class_map.json")
    assert cmap["classes"] == CLASSES and cmap["teachers"] == TEACHERS
    assert cmap["weather_labels"] == ["benign", "rain", "fog", "snow"]
    for rows in _manifests(mirror).values():
        for r in rows:
            assert all(0 <= c < len(CLASSES) for c in r["labels"]) and len(r["labels"]) == len(r["boxes"])
    acdc = _manifests(mirror)["acdc_fog_test"]
    assert acdc and all(r["eval_class_ids"] == list(range(8)) and max(r["labels"], default=0) < 8 for r in acdc)


def test_acdc_unlabelled_test_images_are_never_evaluation_rows(mirror):
    """The ACDC zip also ships fog/instancesonly_fog_test_image_info.json (no annotations): only the labelled
    train + val fog GT (3 + 2 images in the fixture) may become acdc_fog_test rows."""
    acdc = _manifests(mirror)["acdc_fog_test"]
    assert len(acdc) == 5
    assert not [r for r in acdc if "/fog/test/" in r["provenance"]["image_member"]]


def test_acdc_image_info_file_is_refused():
    from wkd_data.sources import ParseStats, parse_acdc_coco

    with pytest.raises(ValueError, match="no 'annotations'"):
        parse_acdc_coco({"images": [{"id": 1, "file_name": "fog/test/x.png", "width": 4, "height": 4}],
                         "categories": []}, {}, "z.zip", "info.json", 2.0, ParseStats())


# ----------------------------------------------------------------------------- 3.3 strict partition
def test_teacher_and_student_sources_are_disjoint_per_condition(mirror):
    m = _manifests(mirror)
    teacher = {c: set() for c in ("benign", "rain", "fog", "snow")}
    student = {c: set() for c in teacher}
    for name, rows in m.items():
        for r in rows:
            par_cond = WEATHER_PROTOCOL[r["weather_original"]] if r["source_dataset"] == "bdd100k" else None
            if name.startswith("teacher_"):
                teacher[par_cond].add(r["source_id"])
            elif name.startswith(("student_", "weather_multilabel_")):
                student[par_cond].add(r["source_id"])
    all_teacher = set().union(*teacher.values())
    all_student = set().union(*student.values())
    assert all(teacher.values()) and all(student.values())
    for c in teacher:
        assert not teacher[c] & student[c], c
    assert not all_teacher & all_student
    # the pools in the partition table are disjoint too (descendants included), and branch/condition agree
    rows = [r for rs in m.values() for r in rs]
    audit = source_overlap_audit(rows)
    assert audit["ok"] and all(v["overlap"] == 0 for v in audit["teacher_vs_student"].values())
    for r in _partition_table(mirror).values():
        if r["source_partition"] in POOL_CONDITION:
            assert POOL_BRANCH[r["source_partition"]] == r["role_branch"]
            assert POOL_CONDITION[r["source_partition"]] == r["weather_protocol"]
    # the assignment is deterministic; a misconfigured rule is refused
    fake = [{"source_image_id": f"s{i}", "source_video": f"v{i}", "split": "train", "weather_original": "clear"}
            for i in range(400)]
    assign_source_partition(fake, None, "salt")
    first = [r["source_partition"] for r in fake]
    assign_source_partition(fake, None, "salt")
    assert first == [r["source_partition"] for r in fake] and len(set(first)) == 4
    with pytest.raises(PartitionConfigError):
        check_partition_rules([{"weather": ["rainy"], "pools": {"rain_teacher_source": 1, "snow_student_source": 1}}])
    with pytest.raises(PartitionConfigError):
        check_partition_rules([{"weather": ["rainy"], "pools": {"rain_teacher_source": 1}}])


def test_synthetic_descendants_stay_in_parent_role_and_split(mirror):
    m = _manifests(mirror)
    table = _partition_table(mirror)
    syn = [r for rows in m.values() for r in rows if r["is_synthetic"]]
    assert syn
    for r in syn:
        par = table[r["parent_source_id"]]
        assert r["parent_source_id"] == r["source_id"]
        assert (r["source_partition"], r["split"], r["role_branch"]) == \
               (par["source_partition"], par["split"], par["role_branch"]), r["sample_id"]
    prov = {p["image_id"]: p for p in read_jsonl(mirror / REL / "metadata" / "provenance.jsonl")}
    required = {"asset_id", "parent_source_id", "split", "role_branch", "weather_original", "weather_multihot",
                "synthetic_method", "depth_model_name", "depth_model_revision", "beta", "atmospheric_light_method",
                "seed"}
    for r in syn:
        if r["fog_variant"] == "depth":
            assert required <= set(r) and r["depth_model_name"] and r["beta"] > 0
            assert required <= set(prov[r["image_id"]])
    rows = [r for rs in m.values() for r in rs]
    assert not check_source_partition_disjoint(rows)
    crossing = dict(syn[0], sample_id="x", split="val" if syn[0]["split"] != "val" else "train")
    assert check_source_partition_disjoint(rows + [crossing])
    # synthesis policy: only fog; mixed conditions never for a teacher pool; train/val synthesis names its pools
    with pytest.raises(SynthesisPolicyError):
        synthesis_jobs([], {"synthesis": {"x": {"kind": "rain", "splits": ["test"]}}}, "s")
    with pytest.raises(SynthesisPolicyError):
        synthesis_jobs([], {"synthesis": {"x": {"kind": "fog", "partitions": ["rain_teacher_source"],
                                                "splits": ["train"]}}}, "s")
    with pytest.raises(SynthesisPolicyError):
        synthesis_jobs([], {"synthesis": {"x": {"kind": "fog", "source_weather": ["foggy"], "splits": ["test"]}}}, "s")
    with pytest.raises(SynthesisPolicyError):
        synthesis_jobs([], {"synthesis": {"x": {"kind": "fog", "splits": ["train"]}}}, "s")


# ----------------------------------------------------------------------------- 3.4-3.5 manifests
def test_teacher_fog_contains_real_and_depth_fog_assets(mirror):
    m = _manifests(mirror)
    for split in ("train", "val"):
        rows = m[f"teacher_fog_{split}"]
        real = [r for r in rows if not r["is_synthetic"]]
        syn = [r for r in rows if r["is_synthetic"]]
        assert all(r["source_partition"] == "raw_fog_teacher_source" and r["weather_original"] == "foggy" for r in real)
        assert all(r["source_partition"] == "clear_fog_teacher_source" and r["synthetic_method"] == "depth_fog"
                   and r["weather_protocol"] == "fog" for r in syn)
        assert all(r["weather_multihot"] == [0, 0, 1, 0] for r in rows)
    assert any(not r["is_synthetic"] for r in m["teacher_fog_train"]) and any(r["is_synthetic"] for r in m["teacher_fog_train"])
    # equal quota of unique sources per teacher, with the budget reported
    quota = read_json(mirror / REL / "reports" / "teacher_quota.json")
    for split in ("train", "val"):
        n = quota[split]["quota"]
        assert n == min(quota[split]["available_sources"].values())
        for fam in TEACHER_MANIFEST_PREFIX.values():
            assert len(m[f"{fam}_{split}"]) == n == quota[split][fam]["unique_source_images"]
            assert "effective_samples_per_epoch" in quota[split][fam] and "boxes_per_class" in quota[split][fam]
    assert quota["train"]["teacher_fog"]["raw_to_synthetic_fog_ratio"]
    # T_benign is stratified over its raw tags
    rows = [{"sample_id": f"s{i}", "w": "clear" if i < 60 else ("overcast" if i < 90 else "partly cloudy")}
            for i in range(100)]
    got = stratified_sample(rows, 10, "w", "salt")
    assert sorted(r["w"] for r in got) == ["clear"] * 6 + ["overcast"] * 3 + ["partly cloudy"]


def test_mixed_weather_multihot_labels_match_provenance(mirror):
    m = _manifests(mirror)
    prov = {p["image_id"]: p for p in read_jsonl(mirror / REL / "metadata" / "provenance.jsonl")}
    mixed = [r for rows in m.values() for r in rows if r["weather_protocol"] in ("rain+fog", "snow+fog")]
    assert {r["weather_protocol"] for r in mixed} == {"rain+fog", "snow+fog"}
    for r in mixed:
        parent = WEATHER_PROTOCOL[r["weather_original"]]
        assert (parent, r["weather_protocol"]) in (("rain", "rain+fog"), ("snow", "snow+fog"))
        assert r["weather_multihot"] == CONDITION_MULTIHOT[r["weather_protocol"]]
        assert r["role_branch"] in ("student", "test") and "/images/synthetic_" in r["image_path"]
        if r["fog_variant"] == "depth":
            assert "/images/synthetic_mixed_weather/" in r["image_path"]
            p = prov[r["image_id"]]
            assert p["weather_multihot"] == r["weather_multihot"] and p["parent_source_id"] == r["parent_source_id"]
    # mixed weather reaches only student / WeatherNet / locked synthetic tests, never a teacher
    for name, rows in m.items():
        if name.startswith("teacher_"):
            assert not any(r["weather_protocol"] in ("rain+fog", "snow+fog") for r in rows), name
    assert all(r["weather_protocol"] == "rain+fog" and r["split"] == "test" for r in m["synthetic_rain_fog_test"])
    assert all(r["weather_protocol"] == "snow+fog" and r["split"] == "test" for r in m["synthetic_snow_fog_test"])
    assert m["synthetic_rain_fog_test"] and m["synthetic_snow_fog_test"]
    # every row's multi-hot follows the fixed [benign, rain, fog, snow] order
    for rows in m.values():
        for r in rows:
            assert r["weather_multihot"] == CONDITION_MULTIHOT[r["weather_protocol"]]


def test_undefined_is_ood_only(mirror):
    m = _manifests(mirror)
    for name, rows in m.items():
        if name != OOD_MANIFEST:
            assert not any(r["weather_original"] == "undefined" for r in rows), name
    ood = m[OOD_MANIFEST]
    assert ood and all(r["weather_protocol"] == "undefined" and r["split"] == "test" for r in ood)
    assert all("/undefined_ood_test/" in r["image_path"] for r in ood)
    assert not any(n.startswith(TRAINING_PREFIXES) and n == OOD_MANIFEST for n in m)
    # train-split undefined sources get no role at all
    assert all(r["source_partition"] == "none" for r in _partition_table(mirror).values()
               if r["weather_original"] == "undefined" and r["split"] != "test")


def test_four_teacher_manifest_families_exist(mirror):
    m = _manifests(mirror)
    teacher = sorted(n for n in m if n.startswith("teacher_"))
    assert teacher == sorted(TEACHER_MANIFESTS) and len(teacher) == 8
    assert TEACHERS == ["T_benign", "T_rain", "T_fog", "T_snow"] and "T_all" not in TEACHERS
    expect = {"teacher_benign": ("benign", {"benign_teacher_source"}), "teacher_rain": ("rain", {"rain_teacher_source"}),
              "teacher_fog": ("fog", {"raw_fog_teacher_source", "clear_fog_teacher_source"}),
              "teacher_snow": ("snow", {"snow_teacher_source"})}
    for fam, (cond, pools) in expect.items():
        for split in ("train", "val"):
            rows = m[f"{fam}_{split}"]
            assert rows and all(r["weather_protocol"] == cond and r["source_partition"] in pools
                                and r["role_branch"] == "teacher" for r in rows), (fam, split)
    assert {r["weather_original"] for r in m["teacher_benign_train"]} <= {"clear", "partly cloudy", "overcast"}


# ----------------------------------------------------------------------------- extra policy checks
def test_student_weathernet_and_fog_ablation(mirror):
    m = _manifests(mirror)
    for split in ("train", "val"):
        assert m[f"weather_multilabel_{split}"] == m[f"student_{split}"]
        assert all(r["role_branch"] == "student" for r in m[f"student_{split}"])
    conds = {r["weather_protocol"] for r in m["student_train"]}
    assert conds == {"benign", "rain", "fog", "snow", "rain+fog", "snow+fog"}
    assert {r["synthetic_method"] for r in m["student_train"] if r["is_synthetic"]} == {"depth_fog"}
    assert m["student_train_nomix"] == [r for r in m["student_train"] if "+" not in r["weather_protocol"]]
    variants = {v: m[n] for v, n in FOG_ABLATION_MANIFESTS.items()}
    assert not check_fog_ablation(variants, m["student_train"])
    ids = {v: sorted(r["parent_source_id"] for r in rows if r["is_synthetic"]) for v, rows in variants.items()}
    assert ids["none"] == ids["random"] == ids["depth"] and ids["depth"]
    assert len({len(v) for v in variants.values()}) == 1
    bad = dict(variants)
    bad["random"] = variants["random"][:-1]
    assert check_fog_ablation(bad, m["student_train"])
    required = {"image_id", "source_id", "image_path", "label_path", "split", "weather", "weather_original",
                "weather_protocol", "asset_type", "synthetic_method", "parent_source_id", "role_branch"}
    for rows in m.values():
        for r in rows:
            assert required <= set(r)


def test_build_report_has_every_required_section(mirror):
    rep = read_json(mirror / REL / "reports" / "data_v4_report.json")
    for k in ("counts_by_raw_weather", "counts_by_protocol_weather", "manifests", "teacher_quota",
              "real_vs_synthetic_fog", "mixed_weather_counts", "invalid_annotation_summary", "audits"):
        assert k in rep, k
    assert rep["ok"] and set(rep["audits"]) == {
        "teacher_student_source_overlap", "synthetic_parent_split", "undefined_not_in_train_val", "undefined_ood_only",
        "teachers_single_condition", "four_teacher_families", "teacher_fog_real_and_synthetic",
        "weathernet_matches_student"}
    assert rep["manifests"]["student_train"]["boxes_per_class"]
    inv = rep["invalid_annotation_summary"]
    assert all(v > 0 for v in inv["dropped_boxes_by_reason"].values())
    assert inv["dropped_records_by_reason"]["train"]["image_missing_in_zip"] == 1
    assert inv["dropped_records_by_reason"]["train"]["excluded_weather"] == 1
