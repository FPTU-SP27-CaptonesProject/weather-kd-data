"""Epoch-level resume helpers shared by the trainers (WeatherNet, students).

A resume file holds the full training state (model, gate, optimizer, scheduler, scaler, EMA, epoch, RNG states)
plus a *fingerprint* of everything that defines the run: the effective config (minus purely operational keys)
and the sha256 of every input handoff.  A resume file whose fingerprint differs is refused, so an interrupted
run can never be continued on other data, teachers or WeatherNet.
"""
from __future__ import annotations

import copy
import os
import random
from pathlib import Path

import numpy as np

from .utils import sha256_obj

# keys that may change between the interrupted run and its resumption without changing the result
OPERATIONAL = {("train", "resume"), ("train", "workers"), ("train", "eval_batch_size"), ("output", "path"),
               ("output", "repo_id"), ("dry_run",)}


def fingerprint(cfg: dict) -> str:
    from .handoff import handoff_sha256

    c = copy.deepcopy({k: v for k, v in cfg.items() if not str(k).startswith("_")})
    for path in OPERATIONAL:
        d = c
        for k in path[:-1]:
            d = d.get(k, {}) if isinstance(d, dict) else {}
        if isinstance(d, dict):
            d.pop(path[-1], None)
    hand = {k: handoff_sha256(h) for k, h in sorted((cfg.get("_handoffs") or {}).items())}
    return sha256_obj({"config": c, "handoffs": hand})


def rng_state() -> dict:
    import torch

    st = {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        st["cuda"] = torch.cuda.get_rng_state_all()
    return st


def set_rng_state(st: dict) -> None:
    import torch

    random.setstate(st["python"])
    np.random.set_state(st["numpy"])
    torch.set_rng_state(st["torch"])
    if "cuda" in st and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(st["cuda"])


def save_atomic(state: dict, path: str | Path) -> None:
    import torch

    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


class ResumeMismatchError(RuntimeError):
    pass


def load_resume(path: str | Path, fp: str) -> dict | None:
    """The resume state, or None when there is none; raises when it belongs to different inputs."""
    import torch

    path = Path(path)
    if not path.exists():
        return None
    st = torch.load(path, map_location="cpu", weights_only=False)
    if st.get("fingerprint") != fp:
        raise ResumeMismatchError(f"{path} was written by a run with a different config or input handoffs "
                                  f"({str(st.get('fingerprint'))[:12]} != {fp[:12]}): start a new output directory")
    return st


def truncate_jsonl(path: str | Path, keep_epochs_below: int) -> None:
    """Drop log records of epochs that will be re-run after a resume."""
    import json

    path = Path(path)
    if not path.exists():
        return
    keep = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            if int(json.loads(line).get("epoch", -1)) < keep_epochs_below:
                keep.append(line)
        except (ValueError, json.JSONDecodeError):
            continue
    path.write_text("".join(x + "\n" for x in keep), encoding="utf-8")
