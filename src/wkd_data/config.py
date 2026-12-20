"""YAML configuration + the common CLI flags shared by all five repositories.

Every CLI accepts::

    --config --data-repo-id --data-revision --output-repo-id --output-path
    --seed --dry-run  [--set key.sub=value ...]  [--overlay profile.yaml ...]  [--input-lock handoff.yaml ...]

Order of application: YAML file -> ``--overlay`` files (deep-merged, e.g. ``configs/gpu-profiles/rtx-4090.yaml``)
-> ``--input-lock`` handoff manifests / input locks (pinned upstream repos + revisions, validated first) -> CLI
values -> ``--set`` dotted overrides.
"""
from __future__ import annotations

import argparse
import copy
from pathlib import Path
from typing import Any

import yaml

from .utils import sha256_obj


def load_yaml(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path}: top-level YAML must be a mapping")
    # Support `extends: other.yaml` (relative to this file) for small config variants.
    parent = data.pop("extends", None)
    if parent:
        base = load_yaml(Path(path).parent / parent)
        data = deep_merge(base, data)
    return data


def deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def get_path(cfg: dict, dotted: str, default: Any = None) -> Any:
    cur: Any = cfg
    for part in dotted.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return default
        cur = cur[part]
    return cur


def set_path(cfg: dict, dotted: str, value: Any) -> None:
    parts = dotted.split(".")
    cur = cfg
    for part in parts[:-1]:
        cur = cur.setdefault(part, {})
    cur[parts[-1]] = value


def add_common_args(parser: argparse.ArgumentParser, config_required: bool = True) -> argparse.ArgumentParser:
    parser.add_argument("--config", required=config_required, help="YAML config file")
    parser.add_argument("--data-repo-id", help="Hugging Face dataset repo with the data release")
    parser.add_argument("--data-revision", help="Pinned commit SHA of the data repo")
    parser.add_argument("--data-local-dir", help="Use a local mirror of the data repo instead of the Hub")
    parser.add_argument("--output-repo-id", help="Hugging Face repo receiving this module's artifacts")
    parser.add_argument("--output-path", help="Local output directory")
    parser.add_argument("--seed", type=int, help="Random seed")
    parser.add_argument("--dry-run", action="store_true", help="Plan and validate only; write/upload nothing")
    parser.add_argument("--overlay", action="append", default=[], metavar="YAML",
                        help="deep-merge a config overlay (GPU profile); repeatable")
    parser.add_argument("--input-lock", action="append", default=[], metavar="YAML",
                        help="upstream handoff manifest or configs/input.local.yaml; repeatable")
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Override any config value, e.g. --set train.epochs=1 (value parsed as YAML)",
    )
    return parser


_CLI_TO_CFG = {
    "data_repo_id": "data.repo_id",
    "data_revision": "data.revision",
    "data_local_dir": "data.local_dir",
    "output_repo_id": "output.repo_id",
    "output_path": "output.path",
    "seed": "seed",
}


def resolve_config(args: argparse.Namespace) -> dict:
    cfg = load_yaml(args.config) if getattr(args, "config", None) else {}
    for ov in getattr(args, "overlay", []) or []:
        doc = load_yaml(ov)
        doc.pop("profile", None)
        doc.pop("notes", None)
        cfg = deep_merge(cfg, doc)
    locks = getattr(args, "input_lock", []) or []
    if locks:
        apply_input_locks(cfg, locks)
    for attr, dotted in _CLI_TO_CFG.items():
        value = getattr(args, attr, None)
        if value is not None:
            set_path(cfg, dotted, value)
    for item in getattr(args, "set", []) or []:
        if "=" not in item:
            raise SystemExit(f"--set expects KEY=VALUE, got {item!r}")
        key, raw = item.split("=", 1)
        set_path(cfg, key.strip(), yaml.safe_load(raw))
    cfg["dry_run"] = bool(getattr(args, "dry_run", False))
    cfg.setdefault("seed", 2027)
    return cfg


def apply_input_locks(cfg: dict, paths: list[str]) -> dict:
    """Validate every handoff (protocol of data.profile, immutable revisions, validated, mutually consistent) and pin the
    config to it.  Raises SystemExit with every problem listed."""
    from .handoff import apply_handoff, check_consistent, expand_nested, load_input_lock, validate_handoff

    hs, sets = [], {}
    for p in paths:
        h, s = load_input_lock(p)
        hs += h
        sets.update(s)
    by_kind = expand_nested(hs)
    smoke = bool(cfg.get("smoke"))
    prof = None if smoke else (cfg.get("data") or {}).get("profile", "v4")   # handoffs must match data.profile
    errs = [f"{k}: {e}" for k, h in by_kind.items()
            for e in validate_handoff(h, k, allow_smoke=smoke, profile_name=prof)]
    errs += check_consistent(by_kind)
    if errs:
        raise SystemExit("input lock rejected:" + "".join(f"\n  - {e}" for e in errs))
    for kind in ("data", "teachers", "weather", "distill", "experiments"):
        if kind in by_kind:
            apply_handoff(cfg, by_kind[kind])
    for dotted, value in sets.items():
        set_path(cfg, dotted, value)
    return cfg


def config_sha256(cfg: dict) -> str:
    """Hash of the effective config, ignoring keys that do not change results (and the ``_`` bookkeeping keys:
    the handoffs themselves are represented by the pinned revisions they wrote into the config)."""
    clean = {k: v for k, v in cfg.items() if k not in {"dry_run"} and not str(k).startswith("_")}
    return sha256_obj(clean)
