"""End-to-end: build data-v4 from the toy raw mirror into a separate processed mirror and validate it."""
import json

import pytest

from wkd_data.constants import CLASS_MAP_VERSION, DATA_RELEASE_NAME, TEACHERS
from wkd_data.fixtures import raw_dir_for
from wkd_data.hub import DataRepo
from wkd_data.reader import DataRelease, IncompatibleReleaseError
from wkd_data.utils import read_json, read_jsonl
from wkd_data.validate import REQUIRED_MANIFESTS, validate_release

REL = f"releases/{DATA_RELEASE_NAME}"


def test_release_validates(mirror):
    rel_dir = mirror / REL
    rep = validate_release(rel_dir, raw_repo=DataRepo(local_dir=raw_dir_for(mirror)))
    assert rep["ok"], rep["errors"][:5]
    for m in REQUIRED_MANIFESTS:
        assert (rel_dir / "manifests" / f"{m}.jsonl").exists()
    for f in ("splits/split_assignment.csv", "splits/source_partition.csv", "metadata/class_map.json",
              "metadata/preprocessing_config.json", "metadata/provenance.jsonl", "metadata/parse_report.json",
              "reports/data_v4_report.json", "reports/teacher_quota.json", "checksums.sha256", "DATASET_CARD.md"):
        assert (rel_dir / f).exists(), f
    for d in ("benign_teacher_source", "benign_student_source", "rain_teacher_source", "rain_student_source",
              "raw_fog_teacher_source", "raw_fog_student_source", "snow_teacher_source", "snow_student_source",
              "clear_fog_teacher_source", "clear_fog_student_source", "test", "undefined_ood_test"):
        assert any((rel_dir / "images" / "bdd_original" / d).iterdir()), d
    for d in ("synthetic_depth_fog", "synthetic_mixed_weather", "synthetic_random_fog", "acdc_original"):
        assert any((rel_dir / "images" / d).iterdir()), d
    assert (rel_dir / "labels").is_dir()
    assert (mirror / "README.md").exists() and (mirror / "DATASET_CARD.md").exists()


def test_yolo_labels_match_manifest_boxes(mirror):
    for r in read_jsonl(mirror / REL / "manifests" / "student_train.jsonl")[:10]:
        lines = (mirror / r["label_path"]).read_text(encoding="utf-8").splitlines()
        assert len(lines) == len(r["boxes"])
        for ln, (x1, y1, x2, y2), c in zip(lines, r["boxes"], r["labels"]):
            k, cx, cy, w, h = ln.split()
            assert int(k) == c
            assert float(w) == pytest.approx((x2 - x1) / r["width"], abs=1e-5)
            assert float(cy) == pytest.approx((y1 + y2) / 2 / r["height"], abs=1e-5)


def test_tampering_is_detected(mirror, tmp_path):
    import shutil

    copy = tmp_path / "copy"
    shutil.copytree(mirror / "releases", copy / "releases")
    path = copy / REL / "manifests" / "student_train.jsonl"
    rows = read_jsonl(path)
    rows[0]["labels"][0] = 3 if rows[0]["labels"][0] != 3 else 4
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    rep = validate_release(copy / REL, raw_repo=None)
    assert not rep["checks"]["checksums"]


def test_reader(mirror):
    rel = DataRelease(DataRepo(local_dir=mirror))
    with pytest.raises(IncompatibleReleaseError):
        rel.check_compat(CLASS_MAP_VERSION, 640)  # fixture refused by default
    rel.check_compat(CLASS_MAP_VERSION, 640, allow_fixture=True)
    assert rel.teachers == TEACHERS and rel.manifest_version.startswith(f"{DATA_RELEASE_NAME}@")
    row = rel.manifest("student_train")[0]
    assert rel.load_image(row).shape == (row["height"], row["width"], 3)
    assert rel.label_path(row).exists()
    assert rel.partition_source_ids("benign_student_source") and rel.weather_labels == ["benign", "rain", "fog", "snow"]


def test_reader_packed_release(mirror, tmp_path):
    """A Hub-packed release (heavy folders zipped) reads like the unpacked one."""
    import shutil

    from wkd_data.archive import pack_release

    packed = tmp_path / "packed"
    info = pack_release(mirror / REL, packed / REL, log=lambda *_: None)
    assert set(info) == {f"{k}.zip" for k in ("images", "labels", "depth_metric_16bit") if (mirror / REL / k).is_dir()}
    assert not (packed / REL / "images").exists()
    rel = DataRelease(DataRepo(local_dir=packed), extract_dir=tmp_path / "x")
    assert set(rel.archives) == set(info)
    plain = DataRelease(DataRepo(local_dir=mirror))
    rows = rel.manifest("student_train")[:5]
    rel.prefetch(rows)
    for r in rows:
        assert rel.image_bytes(r) == plain.image_bytes(r)
        assert rel.label_path(r).read_bytes() == plain.label_path(r).read_bytes()
        assert str(rel.label_path(r)).startswith(str(tmp_path / "x"))
    depth_rows = [r for r in rel.manifest("student_train") if r.get("depth_path")][:2]
    for r in depth_rows:
        assert (rel.load_depth(r) == plain.load_depth(r)).all()
    # corrupted archive is refused
    bad = tmp_path / "bad"
    shutil.copytree(packed, bad)
    with open(bad / REL / "labels.zip", "r+b") as f:
        f.seek(100)
        f.write(b"XXXX")
    rel_bad = DataRelease(DataRepo(local_dir=bad), extract_dir=tmp_path / "y")
    with pytest.raises(IOError, match="sha256"):
        rel_bad.label_path(rows[0])


def test_reader_rejects_older_releases(mirror, tmp_path):
    import shutil

    copy = tmp_path / "old"
    shutil.copytree(mirror / REL, copy / REL)
    p = copy / REL / "release.json"
    rel = read_json(p)
    rel["protocol"], rel["manifest_schema_version"] = "weather-kd-protocol-v3", "wkd-manifest-v3"
    p.write_text(json.dumps(rel), encoding="utf-8")
    with pytest.raises(IncompatibleReleaseError, match="protocol"):
        DataRelease(DataRepo(local_dir=copy)).check_compat(allow_fixture=True)
