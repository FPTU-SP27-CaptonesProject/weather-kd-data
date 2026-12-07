"""Handoff manifests, input locks, run transactions and the resume fingerprint (Vast.ai workflow)."""
import argparse
import copy
import json

import pytest
import yaml

from wkd_data import runlog
from wkd_data.config import add_common_args, resolve_config
from wkd_data.handoff import (apply_handoff, build_handoff, check_consistent, handoff_sha256, load_input_lock,
                              publish_handoff, summarize, validate_handoff, write_handoff, HandoffError)
from wkd_data.resume import fingerprint

SHA = "a" * 40
H256 = "b" * 64


def _h(kind="data", **kw):
    inputs = kw.pop("inputs", None)
    if inputs is None:
        inputs = {k: _h(k) for k in {"teachers": ["data"], "weather": ["data"],
                                       "distill": ["data", "teachers", "weather"]}.get(kind, [])}
    base = dict(producer_git_commit=SHA, repo_id=f"org/{kind}", repo_type="dataset" if kind == "data" else "model",
                revision="c" * 40, path_in_repo=f"{kind}-v4", release_json_sha256=H256,
                files={"checkpoints/T_fog.pt": H256}, inputs=inputs)
    base.update(kw)
    return build_handoff(kind, **base)


def test_valid_handoff_has_required_fields():
    h = _h("teachers")
    assert validate_handoff(h, "teachers") == []
    for key in ("protocol", "producer", "producer_git_commit", "class_map", "artifact", "files_sha256", "created_at",
                "validated"):
        assert key in h
    assert h["protocol"] == "weather-kd-protocol-v4" and h["validated"] is True
    assert h["inputs"]["data"]["revision"] == "c" * 40 and "handoff_sha256" in h["inputs"]["data"]


@pytest.mark.parametrize("mutate,needle", [
    (lambda h: h["artifact"].update(revision="main"), "mutable"),
    (lambda h: h["artifact"].update(revision="data-v4"), "mutable"),
    (lambda h: h.update(protocol="weather-kd-protocol-v3"), "protocol"),
    (lambda h: h.update(validated=False), "validated"),
    (lambda h: h.update(producer_git_commit=None), "producer_git_commit"),
    (lambda h: h["artifact"].update(release_json_sha256="<sha256>"), "release_json_sha256"),
    (lambda h: h["artifact"].update(repo_id="<HF_ORG>/weather-kd-teachers"), "placeholder"),
    (lambda h: h["inputs"].pop("data"), "inputs.data missing"),
    (lambda h: h.update(class_map="bdd20"), "class_map"),
])
def test_consumer_rejects_bad_handoffs(mutate, needle):
    h = _h("teachers")
    mutate(h)
    errs = validate_handoff(h, "teachers")
    assert any(needle in e for e in errs), errs


def test_wrong_kind_and_smoke_rejected():
    assert any("kind" in e for e in validate_handoff(_h("data"), "teachers"))
    smoke = _h("data", extra={"smoke": True})
    assert any("SMOKE" in e for e in validate_handoff(smoke, "data"))
    assert validate_handoff(smoke, "data", allow_smoke=True) == []


def test_consistency_across_handoffs():
    data = _h("data")
    teachers = _h("teachers", inputs={"data": data})
    other = _h("data", revision="d" * 40)
    assert check_consistent({"data": data, "teachers": teachers}) == []
    assert check_consistent({"data": other, "teachers": teachers})


def test_apply_handoff_pins_config():
    cfg = {"data": {"repo_id": "x", "revision": "<data-v4-commit-sha>", "local_dir": "fixture"}, "models": {}}
    apply_handoff(cfg, _h("data"))
    apply_handoff(cfg, _h("teachers"))
    apply_handoff(cfg, _h("distill"))
    assert cfg["data"] == {"repo_id": "org/data", "revision": "c" * 40, "release_path": "data-v4", "local_dir": None}
    assert cfg["models"]["teachers_revision"] == "c" * 40 and cfg["models"]["teachers_path"] == "teachers-v4"
    assert cfg["code"]["distill_commit"] == SHA


def _parse(argv):
    return resolve_config(add_common_args(argparse.ArgumentParser()).parse_args(argv))


def test_resolve_config_with_overlay_and_input_lock(tmp_path):
    (tmp_path / "base.yaml").write_text(yaml.safe_dump({"data": {"repo_id": "x", "revision": "<sha>"},
                                                        "train": {"batch_size": 4, "lr": 0.1}}))
    (tmp_path / "gpu.yaml").write_text(yaml.safe_dump({"profile": "rtx-4090", "notes": "n", "train": {"batch_size": 32}}))
    write_handoff(tmp_path / "handoff-data-v4.yaml", _h("data"))
    (tmp_path / "input.local.yaml").write_text(yaml.safe_dump(
        {"handoffs": {"data": "handoff-data-v4.yaml"}, "set": {"train.lr": 0.05}}))
    cfg = _parse(["--config", str(tmp_path / "base.yaml"), "--overlay", str(tmp_path / "gpu.yaml"),
                  "--input-lock", str(tmp_path / "input.local.yaml")])
    assert cfg["train"] == {"batch_size": 32, "lr": 0.05} and "profile" not in cfg
    assert cfg["data"]["revision"] == "c" * 40 and cfg["_handoffs"]["data"]["kind"] == "data"
    hs, sets = load_input_lock(tmp_path / "input.local.yaml")
    assert [h["kind"] for h in hs] == ["data"] and sets == {"train.lr": 0.05}


def test_resolve_config_rejects_mutable_lock(tmp_path):
    (tmp_path / "base.yaml").write_text(yaml.safe_dump({"data": {}}))
    bad = _h("data")
    bad["artifact"]["revision"] = "main"
    write_handoff(tmp_path / "h.yaml", bad)
    with pytest.raises(SystemExit, match="mutable"):
        _parse(["--config", str(tmp_path / "base.yaml"), "--input-lock", str(tmp_path / "h.yaml")])


def test_publish_handoff_writes_validated_manifest(tmp_path):
    art = tmp_path / "artifact"
    (art / "checkpoints").mkdir(parents=True)
    (art / "release.json").write_text("{}")
    (art / "checkpoints" / "T_fog.pt").write_bytes(b"x")
    cfg = {"_handoffs": {"data": _h("data")}}
    # dry-run receipt (no revision) is refused outside smoke
    with pytest.raises(HandoffError, match="receipt"):
        publish_handoff("teachers", art, {"repo_id": "org/t", "revision": None, "path": "t"}, cfg, ["*.json"],
                        tmp_path / "h.yaml", upload=False, repo_dir=tmp_path)
    h = publish_handoff("teachers", art, {"repo_id": None, "revision": None, "path": "t"}, cfg,
                        ["release.json", "checkpoints/*.pt"], tmp_path / "h.yaml", extra={"smoke": True},
                        upload=False, repo_dir=tmp_path)
    assert set(h["files_sha256"]) == {"release.json", "checkpoints/T_fog.pt"}
    assert h["inputs"]["data"]["revision"] == "c" * 40
    assert yaml.safe_load((tmp_path / "h.yaml").read_text())["kind"] == "teachers"


def test_handoff_sha_is_stable():
    h = _h("data", created_at="2026-01-01T00:00:00Z")
    assert handoff_sha256(h) == handoff_sha256(copy.deepcopy(h))
    assert summarize(h)["handoff_sha256"] == handoff_sha256(h)


def test_runlog_transaction_resume_and_refusal(tmp_path):
    lock = tmp_path / "lock.yaml"
    lock.write_text("a: 1\n")
    runs = tmp_path / "runs"
    d = runlog.start("weather-kd-data", runs, "./scripts/run_real.sh --input-lock lock.yaml", [str(lock)], False, False)
    rec = json.loads((d / "run.json").read_text())
    assert rec["status"] == "running" and (d / "inputs" / "lock.yaml").exists() and (d / "env-lock.txt").exists()
    runlog.step(d, "build", "started")
    runlog.step(d, "build", "done")
    assert runlog.done_steps(d) == ["build"]
    with pytest.raises(SystemExit, match="--resume"):
        runlog.start("weather-kd-data", runs, "cmd", [str(lock)], False, False)
    assert runlog.start("weather-kd-data", runs, "cmd", [str(lock)], True, False) == d
    lock.write_text("a: 2\n")                       # different input -> refuse to mix artifacts
    with pytest.raises(SystemExit, match="different input locks"):
        runlog.start("weather-kd-data", runs, "cmd", [str(lock)], True, False)
    runlog.finish(d, "success")
    assert (d / "SUCCESS").exists()
    assert runlog.status(runs) == 0


def test_resume_fingerprint_ignores_operational_keys_only():
    cfg = {"train": {"epochs": 3, "workers": 8, "resume": False}, "output": {"path": "a"}, "_args": {"x": 1},
           "_handoffs": {"data": _h("data")}}
    fp = fingerprint(cfg)
    same = copy.deepcopy(cfg)
    same["train"].update(workers=2, resume=True)
    same["output"]["path"] = "b"
    assert fingerprint(same) == fp
    other = copy.deepcopy(cfg)
    other["train"]["epochs"] = 4
    assert fingerprint(other) != fp
    other = copy.deepcopy(cfg)
    other["_handoffs"]["data"]["artifact"]["revision"] = "d" * 40
    assert fingerprint(other) != fp
