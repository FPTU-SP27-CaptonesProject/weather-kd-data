"""Pre-flight checks before a real run on a rented GPU (``scripts/preflight.sh`` of every repository).

Checks, per module: Python / git / CUDA, ``HF_TOKEN`` presence (never printed), every pinned revision of the
effective config (after ``--overlay`` + ``--input-lock``), READ access to every input artifact (release.json
sha256 at the pinned revision), optional WRITE scope for the upload step, and free disk.  Exit code 1 on any
failure; nothing is downloaded except release.json / file metadata.

    python -m wkd_data.preflight --module data     --config configs/data-v4.yaml --overlay configs/gpu-profiles/rtx-4090.yaml
    python -m wkd_data.preflight --module teachers --config configs/teachers-v4.yaml --input-lock handoff-data-v4.yaml

The disk check is an ESTIMATE: (size of the input files, read from Hub metadata) x ``disk.input_multiplier``
+ ``disk.reserve_gb`` from the GPU profile.  Neither number is a measured requirement; tune them after the first
real run.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

from .config import add_common_args, get_path, resolve_config
from .utils import is_commit_sha

# dotted config keys that must hold a 40-hex commit / a sha256 before a real run, per module
PINNED = {
    "data": ["data.revision", "depth.model_revision", "release.protocol_commit"],
    "teachers": ["data.revision"],
    "weather": ["data.revision"],
    "distill": ["data.revision", "models.teachers_revision", "models.weather_revision"],
    "experiments": ["data.revision", "models.teachers_revision", "models.weather_revision", "code.distill_commit"],
}
SHA256_KEYS = {
    "teachers": ["teachers.pretrained_weights_sha256"],
    "distill": ["student.pretrained_weights_sha256"],
    "experiments": ["students.primary.pretrained_weights_sha256", "students.capacity_ablation.pretrained_weights_sha256"],
}
REQUIRED_HANDOFFS = {"data": [], "teachers": ["data"], "weather": ["data"], "distill": ["data", "teachers", "weather"],
                     "experiments": ["data", "teachers", "weather", "distill"]}


class Report:
    def __init__(self):
        self.rows: list[tuple[str, str, str]] = []

    def add(self, name: str, ok: bool | None, detail: str = "") -> None:
        self.rows.append(("OK  " if ok else ("WARN" if ok is None else "FAIL"), name, detail))

    @property
    def ok(self) -> bool:
        return all(s != "FAIL" for s, _, _ in self.rows)

    def print(self) -> None:
        for s, n, d in self.rows:
            print(f"[{s}] {n:<34} {d}")


def _run(cmd: list[str]) -> str | None:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=60, check=True).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def check_env(r: Report, need_gpu: bool) -> None:
    r.add("python", sys.version_info[:2] in ((3, 10), (3, 11), (3, 12)), sys.version.split()[0])
    r.add("git", _run(["git", "--version"]) is not None, _run(["git", "--version"]) or "git not found")
    smi = _run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"])
    try:
        import torch

        cuda = torch.cuda.is_available()
        r.add("torch", True, f"{torch.__version__} cuda={torch.version.cuda} available={cuda}")
    except ImportError:
        cuda = False
        r.add("torch", False, "torch is not installed (run scripts/bootstrap_vast.sh)")
    if need_gpu:
        r.add("gpu", bool(smi) and cuda, smi or "nvidia-smi not found / CUDA unavailable")
    else:
        r.add("gpu", None if not (smi and cuda) else True, smi or "no GPU (allowed for this step)")
    try:
        import ultralytics  # noqa: F401

        r.add("ultralytics", ultralytics.__version__ == "8.4.228", ultralytics.__version__)
    except ImportError:
        pass


def hf_token() -> str | None:
    tok = os.environ.get("HF_TOKEN")
    if tok:
        return tok
    try:
        from huggingface_hub import get_token

        return get_token()
    except ImportError:
        return None


def check_token(r: Report, need_write: str | None) -> None:
    tok = hf_token()
    r.add("hf_token", bool(tok), "set (value not shown)" if tok else "HF_TOKEN is not set: export HF_TOKEN=... in this shell")
    if not tok:
        return
    try:
        from huggingface_hub import HfApi

        who = HfApi(token=tok).whoami()
        role = ((who.get("auth") or {}).get("accessToken") or {}).get("role")
        r.add("hf_identity", True, f"token role={role}")
        if need_write:
            r.add(f"write_scope:{need_write}", role in ("write", "fineGrained") or None,
                  "write token" if role == "write" else
                  f"role={role}: make sure it can write {need_write} before the upload step")
    except Exception as e:  # noqa: BLE001
        r.add("hf_identity", False, f"{type(e).__name__}: {e}")


def check_pins(r: Report, cfg: dict, module: str) -> None:
    import re

    for key in PINNED.get(module, []):
        v = get_path(cfg, key)
        r.add(f"pinned:{key}", is_commit_sha(v), str(v))
    for key in SHA256_KEYS.get(module, []):
        v = str(get_path(cfg, key))
        r.add(f"pinned:{key}", re.fullmatch(r"[0-9a-f]{64}", v) is not None, v[:16] + ("..." if len(v) > 16 else ""))


def check_handoffs(r: Report, cfg: dict, module: str, remote: bool) -> None:
    from .handoff import verify_remote

    hs = cfg.get("_handoffs", {})
    for kind in REQUIRED_HANDOFFS[module]:
        h = hs.get(kind)
        if h is None:
            r.add(f"handoff:{kind}", False, f"missing: pass --input-lock handoff-{kind}-v4.yaml")
            continue
        errs = verify_remote(h, hf_token()) if remote else []
        a = h["artifact"]
        where = f"{a['repo_id']}@{str(a['revision'])[:12]}"
        if errs:
            detail = "; ".join(errs)
        elif remote:
            detail = f"{where} (read ok, release.json sha256 matches)"
        else:
            detail = f"{where} (not checked remotely)"
        r.add(f"handoff:{kind}", not errs, detail)


def check_raw_read(r: Report, cfg: dict) -> int:
    """Module 1: READ access to the raw repo and the total size of the raw files (bytes)."""
    try:
        from huggingface_hub import HfApi

        api = HfApi(token=hf_token())
        names = [v for v in (cfg.get("raw_files") or {}).values() if v]
        infos = api.get_paths_info(cfg["data"]["repo_id"], names, revision=cfg["data"]["revision"], repo_type="dataset")
        found = {i.path: getattr(i, "size", 0) or 0 for i in infos}
        missing = [n for n in names if n not in found]
        r.add("raw_files", not missing, f"missing {missing}" if missing else
              f"{len(found)} files, {sum(found.values()) / 2**30:.1f} GiB")
        return sum(found.values())
    except Exception as e:  # noqa: BLE001
        r.add("raw_files", False, f"cannot read raw repo metadata: {type(e).__name__}: {e}")
        return 0


def check_disk(r: Report, root: str, input_bytes: int, multiplier: float, reserve_gb: float) -> None:
    p = Path(root)
    p.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(p).free
    need = input_bytes * multiplier + reserve_gb * 2**30
    r.add("disk", free >= need, f"free {free / 2**30:.1f} GiB at {p}; estimate {need / 2**30:.1f} GiB "
                                f"(inputs x {multiplier} + {reserve_gb} GiB reserve; an estimate, not a benchmark)")


def main(argv: list[str] | None = None) -> int:
    ap = add_common_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    ap.add_argument("--module", required=True, choices=list(PINNED))
    ap.add_argument("--no-remote", action="store_true", help="skip Hub read checks (offline)")
    ap.add_argument("--cpu-ok", action="store_true", help="do not require a GPU (smoke / upload-only steps)")
    ap.add_argument("--check-write", metavar="REPO", help="also report whether the token can write REPO")
    args = ap.parse_args(argv)
    try:
        cfg = resolve_config(args)
    except SystemExit as e:  # rejected input lock
        print(f"[FAIL] input_lock {e}")
        return 1
    r = Report()
    check_env(r, need_gpu=not args.cpu_ok)
    check_token(r, args.check_write)
    check_pins(r, cfg, args.module)
    check_handoffs(r, cfg, args.module, remote=not args.no_remote)
    input_bytes = 0
    if args.module == "data" and not args.no_remote:
        input_bytes = check_raw_read(r, cfg)
    disk = cfg.get("disk", {}) or {}
    check_disk(r, os.environ.get("WKD_ROOT", "."), input_bytes, float(disk.get("input_multiplier", 0.0)),
               float(disk.get("reserve_gb", 0.0)))
    r.print()
    print("PREFLIGHT OK" if r.ok else "PREFLIGHT FAILED (fix every [FAIL] line; nothing was started)")
    return 0 if r.ok else 1


if __name__ == "__main__":
    sys.exit(main())
