"""Handoff manifests: the ONLY way an artifact moves from one module (and one team member) to the next.

A handoff is a small YAML file published next to the uploaded artifact.  It names the producing code commit, the
Hub repository and an immutable revision, the checksums of the release files and checkpoints, and
``validated: true``.  Consumers never read local paths of another member: they pass the handoff file with
``--input-lock`` and every module refuses a handoff that is mutable, of another protocol, or incomplete.

    python -m wkd_data.handoff validate --input handoff-data-v4.yaml --kind data [--remote]
    python -m wkd_data.handoff show     --input handoff-teachers-v4.yaml

Handoff chain (protocol v4)::

    data ──┬─> teachers ──┐
           └─> weather ───┴─> distill ──> experiments
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

import yaml

from .constants import CLASS_MAP_VERSION, PROFILES, PROTOCOL_VERSION, profile_of_protocol
from .utils import is_commit_sha

KINDS = ("data", "teachers", "weather", "distill", "experiments")
PRODUCERS = {"data": "weather-kd-data", "teachers": "weather-kd-teachers", "weather": "weather-kd-weather",
             "distill": "weather-kd-distill", "experiments": "weather-kd-experiments"}
UPSTREAM = {"data": [], "teachers": ["data"], "weather": ["data"], "distill": ["data", "teachers", "weather"],
            "experiments": ["data", "teachers", "weather", "distill"]}
HANDOFF_NAME = "handoff-{kind}-v4.yaml"   # v4 name; use handoff_name(kind, profile) for any profile
_SHA256 = re.compile(r"[0-9a-f]{64}")
_PLACEHOLDER = re.compile(r"<[^>]*>|^\s*$|^(main|master|head|latest)$", re.I)


class HandoffError(ValueError):
    pass


def handoff_name(kind: str, profile_name: str = "v4") -> str:
    """``handoff-<kind>-v4.yaml`` / ``handoff-<kind>-v6.yaml``."""
    return f"handoff-{kind}-{profile_name}.yaml"


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_path(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ------------------------------------------------------------------ build / io
def build_handoff(kind: str, *, producer_git_commit: str | None, repo_id: str, repo_type: str, revision: str,
                  path_in_repo: str, release_json_sha256: str, files: dict[str, str] | None = None,
                  inputs: dict[str, dict] | None = None, extra: dict | None = None, validated: bool = True,
                  created_at: str | None = None, protocol: str = PROTOCOL_VERSION,
                  class_map: str = CLASS_MAP_VERSION) -> dict:
    """``files`` maps artifact-relative paths (checkpoints, caches, manifests) to their sha256."""
    if kind not in KINDS:
        raise HandoffError(f"unknown handoff kind {kind!r}; choose from {KINDS}")
    from .release import utc_now

    h = {
        "handoff_schema": "wkd-handoff-v1",
        "kind": kind,
        "protocol": protocol,
        "producer": PRODUCERS[kind],
        "producer_git_commit": producer_git_commit,
        "class_map": class_map,
        "artifact": {"repo_id": repo_id, "repo_type": repo_type, "revision": revision, "path": path_in_repo,
                     "release_json_sha256": release_json_sha256},
        "files_sha256": dict(sorted((files or {}).items())),
        "inputs": {k: summarize(v) for k, v in (inputs or {}).items()},
        "created_at": created_at or utc_now(),
        "validated": bool(validated),
    }
    if extra:
        h["extra"] = extra
    return h


def summarize(h: dict) -> dict:
    """Compact, hash-identified reference to an upstream handoff (kept inside downstream handoffs)."""
    art = h["artifact"]
    return {"kind": h["kind"], "producer_git_commit": h.get("producer_git_commit"), "repo_id": art["repo_id"],
            "repo_type": art["repo_type"], "revision": art["revision"], "path": art["path"],
            "release_json_sha256": art["release_json_sha256"], "handoff_sha256": handoff_sha256(h),
            **({"extra": h["extra"]} if h.get("extra") else {})}


def handoff_sha256(h: dict) -> str:
    return sha256_bytes(json.dumps(h, sort_keys=True, default=str).encode())


def write_handoff(path: str | Path, h: dict) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(h, sort_keys=False), encoding="utf-8")
    return path


def load_handoff(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as f:
        h = yaml.safe_load(f)
    if not isinstance(h, dict) or "kind" not in h:
        raise HandoffError(f"{path} is not a handoff manifest")
    return h


# ------------------------------------------------------------------ validation
def validate_handoff(h: dict, kind: str | None = None, allow_smoke: bool = False,
                     profile_name: str | None = None) -> list[str]:
    """Return the list of problems (empty = acceptable as an input of a downstream module).

    The protocol must be one of the release profiles (v4, v6) with its own class map; ``profile_name`` requires a
    specific one."""
    errs: list[str] = []
    if kind and h.get("kind") != kind:
        errs.append(f"handoff kind {h.get('kind')!r} != expected {kind!r}")
    prof = profile_of_protocol(h.get("protocol"))
    if prof is None or (profile_name and prof != profile_name):
        want = PROFILES[profile_name]["protocol"] if profile_name else sorted(p["protocol"] for p in PROFILES.values())
        errs.append(f"protocol {h.get('protocol')!r} != {want!r}")
    elif h.get("class_map") != PROFILES[prof]["class_map_version"]:
        errs.append(f"class_map {h.get('class_map')!r} != {PROFILES[prof]['class_map_version']!r}")
    if h.get("validated") is not True:
        errs.append("validated is not true (the producer has not validated this output)")
    smoke = allow_smoke and bool((h.get("extra") or {}).get("smoke"))
    if (h.get("extra") or {}).get("smoke") and not allow_smoke:
        errs.append("this is a SMOKE handoff (fixture data); it cannot feed a real run")
    gc = h.get("producer_git_commit")
    if not smoke and not is_commit_sha(gc):
        errs.append(f"producer_git_commit {gc!r} is not a 40-hex commit (commit the code before publishing)")
    art = h.get("artifact") or {}
    for key in ("repo_id", "repo_type", "revision", "release_json_sha256"):
        if not art.get(key) or _PLACEHOLDER.search(str(art.get(key))):
            errs.append(f"artifact.{key} is missing or a placeholder: {art.get(key)!r}")
    if art.get("revision") and not smoke and not is_commit_sha(art["revision"]):
        errs.append(f"artifact.revision {art['revision']!r} is mutable (branch/tag); a 40-hex Hub commit is required")
    if art.get("release_json_sha256") and not _SHA256.fullmatch(str(art["release_json_sha256"])):
        errs.append("artifact.release_json_sha256 is not a sha256")
    for f, s in (h.get("files_sha256") or {}).items():
        if not _SHA256.fullmatch(str(s)):
            errs.append(f"files_sha256[{f}] is not a sha256")
    for up in UPSTREAM.get(h.get("kind"), []):
        ref = (h.get("inputs") or {}).get(up)
        if ref is None:
            errs.append(f"inputs.{up} missing: a {h.get('kind')} handoff must record the {up} handoff it consumed")
        elif not smoke and not is_commit_sha(ref.get("revision")):
            errs.append(f"inputs.{up}.revision {ref.get('revision')!r} is not immutable")
    return errs


def check_consistent(handoffs: dict[str, dict]) -> list[str]:
    """Every handoff passed together must agree on the protocol and on the upstream revisions it was built from."""
    errs = []
    protocols = {h.get("protocol") for h in handoffs.values()}
    if len(protocols) > 1:
        errs.append(f"handoffs mix protocols {sorted(map(str, protocols))}")
    for kind, h in handoffs.items():
        for up, ref in (h.get("inputs") or {}).items():
            other = handoffs.get(up)
            if other is None:
                continue
            a = other["artifact"]
            if (ref.get("repo_id"), ref.get("revision")) != (a["repo_id"], a["revision"]):
                errs.append(f"{kind} was built from {up}@{ref.get('revision')}, but the {up} handoff given is "
                            f"@{a['revision']}")
    return errs


def verify_remote(h: dict, token: str | None = None) -> list[str]:
    """Download release.json at the pinned revision and compare its sha256 (also proves READ access)."""
    from huggingface_hub import hf_hub_download

    art = h["artifact"]
    rel_path = "/".join(p for p in (art.get("path") or "", "release.json") if p)
    try:
        local = hf_hub_download(art["repo_id"], rel_path, repo_type=art["repo_type"], revision=art["revision"],
                                token=token)
    except Exception as e:  # noqa: BLE001 - reported to the user
        return [f"cannot read {art['repo_id']}:{rel_path}@{art['revision']}: {type(e).__name__}: {e}"]
    got = sha256_path(local)
    if got != art["release_json_sha256"]:
        return [f"release.json sha256 mismatch: handoff {art['release_json_sha256'][:12]}, Hub {got[:12]}"]
    return []


# ------------------------------------------------------------------ config application
def apply_handoff(cfg: dict, h: dict) -> dict:
    """Write the pinned upstream coordinates of a handoff into a module config (in place)."""
    art = h["artifact"]
    kind = h["kind"]
    if kind == "data":
        cfg.setdefault("data", {}).update({"repo_id": art["repo_id"], "revision": art["revision"],
                                           "release_path": art["path"], "local_dir": None})
    elif kind in ("teachers", "weather"):
        m = cfg.setdefault("models", {})
        m.update({f"{kind}_repo_id": art["repo_id"], f"{kind}_revision": art["revision"], f"{kind}_path": art["path"],
                  f"{kind}_local_dir": None})
    elif kind == "distill":
        cfg.setdefault("code", {})["distill_commit"] = h["producer_git_commit"]
    cfg.setdefault("_handoffs", {})[kind] = h
    return cfg


def load_input_lock(path: str | Path) -> tuple[list[dict], dict]:
    """An input lock is either one handoff manifest or a YAML ``{handoffs: {kind: path}, set: {dotted: value}}``
    (``configs/input.local.yaml``).  Returns (handoffs, dotted overrides)."""
    path = Path(path)
    with open(path, encoding="utf-8") as f:
        doc = yaml.safe_load(f) or {}
    if "kind" in doc:
        return [doc], {}
    hs = []
    for kind, p in (doc.get("handoffs") or {}).items():
        p = Path(p) if Path(p).is_absolute() else path.parent / p
        h = load_handoff(p)
        if h.get("kind") != kind:
            raise HandoffError(f"{p}: kind {h.get('kind')!r} listed under {kind!r}")
        hs.append(h)
    return hs, dict(doc.get("set") or {})


def expand_nested(hs: list[dict]) -> dict[str, dict]:
    """Index handoffs by kind (one per kind)."""
    out: dict[str, dict] = {}
    for h in hs:
        if h["kind"] in out and handoff_sha256(out[h["kind"]]) != handoff_sha256(h):
            raise HandoffError(f"two different {h['kind']} handoffs were given")
        out[h["kind"]] = h
    return out


# ------------------------------------------------------------------ publish (producer side)
def producer_commit(repo_dir: str | Path = ".") -> tuple[str | None, bool]:
    """(HEAD commit, dirty) of the producing repository."""
    import subprocess

    def run(*cmd):
        try:
            return subprocess.run(list(cmd), cwd=repo_dir, capture_output=True, text=True, check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return None
    return run("git", "rev-parse", "HEAD"), bool(run("git", "status", "--porcelain", "--untracked-files=no"))


def publish_handoff(kind: str, artifact_dir: str | Path, receipt: dict, cfg: dict, file_patterns: list[str],
                    out_path: str | Path, extra: dict | None = None, upload: bool = True,
                    repo_dir: str | Path = ".") -> dict:
    """Build the handoff of an UPLOADED, validated artifact, write it to ``out_path`` and (optionally) upload it
    next to the artifact as ``<path>/handoff-<kind>-<profile>.yaml``.

    ``receipt`` is the ``upload_folder`` result ({repo_id, revision, path, repo_type}).  Refuses a dry-run
    receipt, a dirty or uncommitted producer repository and a missing release.json.
    """
    artifact_dir = Path(artifact_dir)
    smoke = bool((extra or {}).get("smoke"))
    if not receipt.get("revision") and not smoke:
        raise HandoffError("the upload receipt has no revision (dry run?): upload the artifact first")
    rel = artifact_dir / "release.json"
    if not rel.exists():
        raise HandoffError(f"{rel} not found: the artifact must carry a release.json")
    commit, dirty = producer_commit(repo_dir)
    if not smoke and (commit is None or dirty):
        raise HandoffError("the producing repository must be a clean git checkout (commit your changes, then "
                           f"re-run): HEAD={commit} dirty={dirty}")
    files = {}
    for pat in file_patterns:
        for f in sorted(artifact_dir.glob(pat)):
            if f.is_file():
                files[f.relative_to(artifact_dir).as_posix()] = sha256_path(f)
    inputs = {k: v for k, v in (cfg.get("_handoffs") or {}).items() if k in UPSTREAM[kind]}
    prof_name = (cfg.get("data") or {}).get("profile", "v4")
    prof = PROFILES[prof_name]
    uploaded = bool(receipt.get("revision"))
    h = build_handoff(kind, producer_git_commit=commit, repo_id=receipt.get("repo_id") if uploaded else "local",
                      repo_type=receipt.get("repo_type", "dataset"), revision=receipt.get("revision") or "local",
                      path_in_repo=receipt.get("path") or "", release_json_sha256=sha256_path(rel), files=files,
                      inputs=inputs, extra=extra, protocol=prof["protocol"], class_map=prof["class_map_version"])
    errs = validate_handoff(h, kind, allow_smoke=smoke, profile_name=prof_name)
    if errs:
        raise HandoffError("refusing to publish an invalid handoff: " + "; ".join(errs))
    out_path = write_handoff(out_path, h)
    if upload and not smoke:
        from huggingface_hub import HfApi

        dest = "/".join(x for x in (receipt.get("path") or "", handoff_name(kind, prof_name)) if x)
        HfApi().upload_file(path_or_fileobj=str(out_path), path_in_repo=dest, repo_id=receipt["repo_id"],
                            repo_type=receipt.get("repo_type", "dataset"),
                            commit_message=f"handoff {kind} -> artifact @ {receipt['revision'][:12]}")
        h["_published_as"] = f"{receipt['repo_id']}:{dest}"
    return h


# ------------------------------------------------------------------ CLI
def _main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("validate", help="check a handoff (and optionally its Hub revision)")
    v.add_argument("--input", required=True, nargs="+")
    v.add_argument("--kind", choices=KINDS)
    v.add_argument("--remote", action="store_true", help="download release.json at the pinned revision and compare")
    v.add_argument("--allow-smoke", action="store_true")
    s = sub.add_parser("show", help="print a handoff summary")
    s.add_argument("--input", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "show":
        h = load_handoff(a.input)
        print(json.dumps({"kind": h["kind"], "artifact": h["artifact"], "producer_git_commit": h.get("producer_git_commit"),
                          "validated": h.get("validated"), "inputs": {k: v["revision"] for k, v in h.get("inputs", {}).items()},
                          "sha256": handoff_sha256(h)}, indent=1))
        return 0
    hs = {}
    bad = False
    for p in a.input:
        h = load_handoff(p)
        errs = validate_handoff(h, a.kind if len(a.input) == 1 else None, allow_smoke=a.allow_smoke)
        if a.remote and not errs:
            errs += verify_remote(h)
        hs[h["kind"]] = h
        print(f"{'OK  ' if not errs else 'FAIL'} {p} ({h.get('kind')} @ {str((h.get('artifact') or {}).get('revision'))[:12]})")
        for e in errs:
            print(f"     - {e}")
        bad |= bool(errs)
    for e in check_consistent(hs):
        print(f"FAIL consistency: {e}")
        bad = True
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(_main())
