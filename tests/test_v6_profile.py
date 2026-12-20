"""data-v6 is read-only here: release profiles, the v6 row schema, and profile checks on the (v4) smoke fixture."""
import copy

import pytest

from wkd_data.constants import PROFILES, profile, profile_of_protocol
from wkd_data.hub import DataRepo
from wkd_data.reader import DataRelease, IncompatibleReleaseError
from wkd_data.schema import SchemaError, validate_row_v6, validate_rows

ORIGINAL = {
    "sample_id": "bdd_a", "image_id": "bdd_a", "asset_id": "bdd_a", "source_id": "bdd_a", "parent_source_id": None,
    "source_image_id": "bdd_a", "source_video": "bdd:a", "source_dataset": "bdd100k", "original_split": "train",
    "split": "train", "image_path": "releases/data-v6/images/bdd/bdd_a.jpg",
    "label_path": "releases/data-v6/labels/bdd/bdd_a.txt", "asset_type": "original", "synthetic_method": None,
    "width": 1280, "height": 720, "weather": "clear", "weather_original": "clear", "weather_protocol": "benign",
    "timeofday": "daytime", "scene": "city street", "weather_multihot": [1, 0, 0, 0], "is_synthetic": False,
    "boxes": [[10.0, 20.0, 50.0, 60.0]], "labels": [0], "eval_class_ids": None, "provenance": {},
    "source_partition": "teacher_benign", "role_branch": "teacher", "group": "bdd:a", "pool": "clear",
    "class_map_version": "car2-v1",
}
SYNTHETIC = {
    **ORIGINAL, "sample_id": "bdd_b_boxfog", "image_id": "bdd_b_boxfog", "asset_id": "bdd_b_boxfog",
    "source_id": "bdd_b", "source_image_id": "bdd_b", "parent_source_id": "bdd_b", "asset_type": "synthetic",
    "synthetic_method": "box_fog", "is_synthetic": True, "weather_protocol": "fog", "weather_multihot": [0, 0, 1, 0],
    "source_partition": "teacher_fog", "synthetic_kind": "fog", "fog_variant": "box_depth", "source_weather": "clear",
    "recipe_version": "box-fog-v1", "recipe_name": "box_aware_smallest_box", "seed": 1, "depth_model_name": "d",
    "depth_model_revision": "main", "atmospheric_light_method": "uniform_grey", "atmospheric_light_rgb": [200.0] * 3,
    "visibility_m": 120.0, "beta": 0.03, "t_ref": 0.3, "d_ref_m": 40.0,
}


def test_profiles():
    assert profile("v6")["classes"] == ["Car", "LargeVehicle"] and profile("v6")["mixed_conditions"] == []
    assert profile_of_protocol("weather-kd-protocol-v6") == "v6" and profile_of_protocol("weather-kd-protocol-v4") == "v4"
    assert set(PROFILES) == {"v4", "v6"}
    with pytest.raises(KeyError):
        profile("v5")


def test_v6_rows_valid():
    assert validate_rows([ORIGINAL, SYNTHETIC], "v6") == 2


@pytest.mark.parametrize("change", [
    {"labels": [2]},                                              # outside the 2-class map
    {"source_dataset": "rtts"},
    {"source_partition": "benign_teacher_source"},                # v4 pool name
    {"role_branch": "student"},                                   # branch does not match partition
    {"weather_protocol": "rain", "weather_multihot": [0, 1, 0, 0]},  # rain row in teacher_benign
    {"split": "test"},                                            # test split outside the test branch
])
def test_v6_original_rejects(change):
    with pytest.raises(SchemaError):
        validate_row_v6({**copy.deepcopy(ORIGINAL), **change})


@pytest.mark.parametrize("change", [
    {"fog_variant": "depth"}, {"split": "val"}, {"weather_protocol": "rain+fog", "weather_multihot": [0, 1, 1, 0]},
])
def test_v6_synthetic_rejects(change):
    with pytest.raises(SchemaError):
        validate_row_v6({**copy.deepcopy(SYNTHETIC), **change})


def test_check_profile_on_fixture(mirror):
    rel = DataRelease(DataRepo(local_dir=mirror))
    assert rel.profile == "v4"
    rel.check_profile("v4", 640, allow_fixture=True)
    rel.check_profile("v6", 640, allow_fixture=True)   # the v4 smoke fixture stands in for any profile
    with pytest.raises(IncompatibleReleaseError):
        rel.check_profile("v6", 640)                  # but a real v6 check refuses it
    assert rel.teacher_partitions == profile("v4")["teacher_partitions"]


def test_v6_handoff():
    from wkd_data.handoff import build_handoff, check_consistent, handoff_name, validate_handoff

    sha = "a" * 40
    kw = dict(producer_git_commit=sha, repo_id="org/repo", repo_type="dataset", revision=sha,
              path_in_repo="releases/data-v6", release_json_sha256="b" * 64)
    h6 = build_handoff("data", protocol="weather-kd-protocol-v6", class_map="car2-v1", **kw)
    assert validate_handoff(h6, "data") == [] and validate_handoff(h6, "data", profile_name="v6") == []
    assert validate_handoff(h6, "data", profile_name="v4")                    # wrong profile refused
    assert validate_handoff({**h6, "class_map": "bdd10-v1"}, "data")         # class map must match the protocol
    h4 = build_handoff("data", **kw)
    assert h4["protocol"] == "weather-kd-protocol-v4" and validate_handoff(h4, "data") == []
    assert check_consistent({"data": h6, "teachers": {**h4, "kind": "teachers", "inputs": {}}})
    assert handoff_name("data", "v6") == "handoff-data-v6.yaml"
