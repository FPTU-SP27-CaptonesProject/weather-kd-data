"""Run transactions for ``scripts/run_real.sh`` (all five repositories).

Every real run gets ``$WKD_RUNS_DIR/<run-id>/`` holding:

    run.json        command, module, git commit (+ dirty flag), GPU, python, input-lock copies + hashes, steps
    env-lock.txt    ``pip freeze`` of the environment that ran it
    inputs/         verbatim copies of the input-lock / handoff files
    SUCCESS         written only after validate + upload + handoff all passed

``--resume`` re-opens the latest unfinished run of the module **only if** its input locks hash identically;
otherwise it refuses (no mixed artifacts) and asks for ``--new-run``.

    python -m wkd_data.runlog start  --module weather-kd-data --runs-dir runs --cmd "..." [--input-lock f ...] [--resume|--new-run]
    python -m wkd_data.runlog step   --run-dir runs/<id> --name build --status done
    python -m wkd_data.runlog finish --run-dir runs/<id> --status success|failed
    python -m wkd_data.runlog done   --run-dir runs/<id> --name build   # exit 0 if already done
    python -m wkd_data.runlog status --runs-dir runs
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

RUN_FILE = "run.json"


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _sh(cmd: list[str]) -> str | None:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=60, check=True).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def _hash_file(p: str | Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _read(run_dir: Path) -> dict:
    return json.loads((run_dir / RUN_FILE).read_text(encoding="utf-8"))


def _write(run_dir: Path, rec: dict) -> None:
    tmp = run_dir / (RUN_FILE + ".tmp")
    tmp.write_text(json.dumps(rec, indent=1), encoding="utf-8")
    os.replace(tmp, run_dir / RUN_FILE)


def gpu_info() -> list[dict]:
    out = _sh(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"])
    if not out:
        return []
    return [dict(zip(("name", "memory_total", "driver"), (x.strip() for x in line.split(",")))) for line in out.splitlines()]


def lock_hash(paths: list[str]) -> str:
    h = hashlib.sha256()
    for p in sorted(paths):
        h.update(_hash_file(p).encode())
    return h.hexdigest()


def runs_of(runs_dir: Path, module: str | None = None) -> list[tuple[Path, dict]]:
    out = []
    for d in sorted(Path(runs_dir).glob("*/")):
        if (d / RUN_FILE).exists():
            rec = _read(d)
            if module is None or rec.get("module") == module:
                out.append((d, rec))
    return sorted(out, key=lambda x: x[1].get("started_at", ""))


def start(module: str, runs_dir: str | Path, cmd: str, input_locks: list[str], resume: bool, new_run: bool,
          profile: str | None = None) -> Path:
    runs_dir = Path(runs_dir)
    runs_dir.mkdir(parents=True, exist_ok=True)
    lh = lock_hash(input_locks) if input_locks else None
    open_runs = [(d, r) for d, r in runs_of(runs_dir, module) if r.get("status") != "success"]
    if open_runs and not new_run:
        d, r = open_runs[-1]
        if not resume:
            raise SystemExit(f"unfinished run {d.name} exists: pass --resume to continue it or --new-run to start over")
        if r.get("input_lock_sha256") != lh:
            raise SystemExit(f"run {d.name} was started with different input locks "
                             f"({str(r.get('input_lock_sha256'))[:12]} != {str(lh)[:12]}): refusing to mix artifacts; "
                             "use --new-run")
        r["status"] = "running"
        r.setdefault("resumed_at", []).append(_now())
        _write(d, r)
        return d
    run_id = time.strftime("%Y%m%d-%H%M%S", time.gmtime()) + f"-{module.replace('weather-kd-', '')}"
    d = runs_dir / run_id
    (d / "inputs").mkdir(parents=True)
    copies = {}
    for p in input_locks:
        dst = d / "inputs" / Path(p).name
        shutil.copy2(p, dst)
        copies[str(p)] = {"copy": str(dst.relative_to(d)), "sha256": _hash_file(p)}
    freeze = _sh([sys.executable, "-m", "pip", "freeze"]) or ""
    (d / "env-lock.txt").write_text(freeze + "\n", encoding="utf-8")
    git = _sh(["git", "rev-parse", "HEAD"])
    dirty = bool(_sh(["git", "status", "--porcelain", "--untracked-files=no"]))
    rec = {"run_id": run_id, "module": module, "command": cmd, "profile": profile, "status": "running",
           "started_at": _now(), "git_commit": git, "git_dirty": dirty, "python": sys.version.split()[0],
           "platform": platform.platform(), "gpu": gpu_info(), "input_locks": copies, "input_lock_sha256": lh,
           "env_lock_sha256": hashlib.sha256(freeze.encode()).hexdigest(), "steps": []}
    _write(d, rec)
    return d


def step(run_dir: str | Path, name: str, status: str, detail: str = "") -> None:
    d = Path(run_dir)
    rec = _read(d)
    rec["steps"].append({"name": name, "status": status, "at": _now(), **({"detail": detail} if detail else {})})
    _write(d, rec)


def finish(run_dir: str | Path, status: str) -> None:
    d = Path(run_dir)
    rec = _read(d)
    rec["status"], rec["finished_at"] = status, _now()
    _write(d, rec)
    if status == "success":
        (d / "SUCCESS").write_text(rec["finished_at"] + "\n", encoding="utf-8")


def done_steps(run_dir: str | Path) -> list[str]:
    return [s["name"] for s in _read(Path(run_dir))["steps"] if s["status"] == "done"]


def status(runs_dir: str | Path, module: str | None = None) -> int:
    runs = runs_of(Path(runs_dir), module)
    if not runs:
        print(f"no runs under {runs_dir}")
        return 0
    for d, r in runs:
        last = r["steps"][-1] if r["steps"] else None
        print(f"{r['run_id']:<34} {r['status']:<8} git={str(r.get('git_commit'))[:10]}{'+dirty' if r.get('git_dirty') else ''}"
              f"  last={last['name'] + ':' + last['status'] if last else '-'}")
        for src, v in (r.get("input_locks") or {}).items():
            print(f"    input {Path(src).name} sha256={v['sha256'][:12]}")
        if r["status"] != "success":
            cmd = r["command"] if "--resume" in r["command"] else r["command"] + " --resume"
            print(f"    resume: {cmd}")
    return 0


def _main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="action", required=True)
    s = sub.add_parser("start")
    s.add_argument("--module", required=True)
    s.add_argument("--runs-dir", required=True)
    s.add_argument("--cmd", required=True)
    s.add_argument("--input-lock", nargs="*", default=[])
    s.add_argument("--profile")
    s.add_argument("--resume", action="store_true")
    s.add_argument("--new-run", action="store_true")
    st = sub.add_parser("step")
    st.add_argument("--run-dir", required=True)
    st.add_argument("--name", required=True)
    st.add_argument("--status", required=True, choices=["started", "done", "failed", "skipped"])
    st.add_argument("--detail", default="")
    f = sub.add_parser("finish")
    f.add_argument("--run-dir", required=True)
    f.add_argument("--status", required=True, choices=["success", "failed"])
    ds = sub.add_parser("done")
    ds.add_argument("--run-dir", required=True)
    ds.add_argument("--name", required=True)
    stat = sub.add_parser("status")
    stat.add_argument("--runs-dir", required=True)
    stat.add_argument("--module")
    a = ap.parse_args(argv)
    if a.action == "start":
        print(start(a.module, a.runs_dir, a.cmd, a.input_lock, a.resume, a.new_run, a.profile))
    elif a.action == "step":
        step(a.run_dir, a.name, a.status, a.detail)
    elif a.action == "finish":
        finish(a.run_dir, a.status)
    elif a.action == "done":  # exit 0 if the step already completed in this run (resume skips it)
        return 0 if a.name in done_steps(a.run_dir) else 1
    elif a.action == "status":
        return status(a.runs_dir, a.module)
    return 0


if __name__ == "__main__":
    sys.exit(_main())
