"""The common ``release.json`` contract (plan section 3.3)."""
from __future__ import annotations

import datetime as _dt
import importlib.metadata as _md
import json
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

from .constants import CLASS_MAP_VERSION
from .utils import is_commit_sha, read_json, write_json

ARTIFACT_TYPES = {"data", "teachers", "weather_encoder", "student", "experiment"}
REQUIRED_KEYS = {
    "artifact_type",
    "artifact_version",
    "created_at_utc",
    "source_git_commit",
    "input_artifacts",
    "config_sha256",
    "seed",
    "class_map_version",
}


def utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def git_commit(cwd: str | Path | None = None) -> dict:
    """Return {"commit": sha|None, "dirty": bool} for the repo containing ``cwd``."""
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=cwd, capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "status", "--porcelain", "--untracked-files=no"],
                cwd=cwd,
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
        )
        return {"commit": sha, "dirty": dirty}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}


def installed_vcs_commit(dist_name: str) -> str | None:
    """Commit a package was installed from (pip writes it to direct_url.json)."""
    try:
        dist = _md.distribution(dist_name)
    except _md.PackageNotFoundError:
        return None
    raw = dist.read_text("direct_url.json")
    if not raw:
        return None
    info = json.loads(raw)
    return (info.get("vcs_info") or {}).get("commit_id")


def package_versions(names: list[str]) -> dict[str, str | None]:
    out: dict[str, str | None] = {}
    for n in names:
        try:
            out[n] = _md.version(n)
        except _md.PackageNotFoundError:
            out[n] = None
    return out


def runtime_info(extra_packages: list[str] | None = None) -> dict:
    pkgs = ["numpy", "pillow", "pyyaml", "huggingface_hub", "torch", "torchvision"] + (extra_packages or [])
    info: dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": package_versions(sorted(set(pkgs))),
    }
    try:
        import torch

        info["cuda_available"] = torch.cuda.is_available()
        info["cuda_version"] = torch.version.cuda
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
    except ImportError:
        pass
    return info


def build_release(
    artifact_type: str,
    artifact_version: str,
    input_artifacts: list[dict],
    config_sha256: str,
    seed: int,
    source_dir: str | Path | None = None,
    class_map_version: str = CLASS_MAP_VERSION,
    extra: dict | None = None,
    extra_packages: list[str] | None = None,
) -> dict:
    if artifact_type not in ARTIFACT_TYPES:
        raise ValueError(f"unknown artifact_type {artifact_type!r}")
    git = git_commit(source_dir)
    rel = {
        "artifact_type": artifact_type,
        "artifact_version": artifact_version,
        "created_at_utc": utc_now(),
        "source_git_commit": git["commit"] or "UNVERSIONED",
        "source_git_dirty": git["dirty"],
        "input_artifacts": input_artifacts,
        "config_sha256": config_sha256,
        "seed": seed,
        "class_map_version": class_map_version,
        "runtime": runtime_info(extra_packages),
    }
    if extra:
        rel.update(extra)
    return rel


def write_release(path: str | Path, release: dict) -> None:
    validate_release_dict(release)
    write_json(path, release)


def read_release(path: str | Path) -> dict:
    rel = read_json(path)
    validate_release_dict(rel)
    return rel


def validate_release_dict(rel: dict) -> None:
    missing = REQUIRED_KEYS - set(rel)
    if missing:
        raise ValueError(f"release.json missing keys: {sorted(missing)}")
    if rel["artifact_type"] not in ARTIFACT_TYPES:
        raise ValueError(f"release.json: bad artifact_type {rel['artifact_type']!r}")
    for art in rel["input_artifacts"]:
        if "repo_id" not in art or "revision" not in art:
            raise ValueError(f"release.json: input artifact needs repo_id and revision: {art}")


def input_artifact(repo_id: str, revision: str, repo_type: str = "dataset", path: str | None = None) -> dict:
    out = {"repo_id": repo_id, "revision": revision, "repo_type": repo_type}
    if path:
        out["path"] = path
    out["pinned"] = is_commit_sha(revision)
    return out
