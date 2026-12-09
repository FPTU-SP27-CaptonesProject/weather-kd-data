"""Access to a (pinned) Hugging Face repository or a local mirror of it.

File references used in manifests are *repo-relative* so that any clone can
resolve them against the pinned revision:

* ``releases/data-v4/images/synthetic_depth_fog/x.jpg``  -> a normal file in the repo
* ``zip:bdd100k_images_100k.zip::100k/train/x.jpg`` -> a member of a zip file stored in
  the *raw* repo.  Only Module 1 and provenance fields use these; data-v4 manifests are
  self-contained and never point into the raw repo.
"""
from __future__ import annotations

import io
import logging
import os
import threading
import zipfile
from pathlib import Path
from typing import Iterable

from .utils import is_commit_sha

LOG = logging.getLogger("wkd.hub")
ZIP_PREFIX = "zip:"
ZIP_SEP = "::"


def make_zip_ref(zip_file: str, member: str) -> str:
    return f"{ZIP_PREFIX}{zip_file}{ZIP_SEP}{member}"


def parse_ref(ref: str) -> tuple[str, str | None]:
    """Return (repo_file, zip_member_or_None)."""
    if ref.startswith(ZIP_PREFIX):
        body = ref[len(ZIP_PREFIX):]
        zip_file, member = body.split(ZIP_SEP, 1)
        return zip_file, member
    return ref, None


class UnpinnedRevisionError(RuntimeError):
    pass


class DataRepo:
    """Read files from a pinned HF repo revision or from a local mirror directory.

    Parameters
    ----------
    repo_id, revision:
        Hub coordinates.  ``revision`` must be a 40-hex commit SHA unless
        ``allow_unpinned`` is True (development only).
    local_dir:
        If given, files are read from ``local_dir/<repo path>`` and the Hub is
        never contacted.  Used by smoke tests and by fully offline machines.
    """

    def __init__(
        self,
        repo_id: str | None = None,
        revision: str | None = None,
        local_dir: str | Path | None = None,
        repo_type: str = "dataset",
        cache_dir: str | Path | None = None,
        token: str | None = None,
        allow_unpinned: bool = False,
    ) -> None:
        self.repo_id = repo_id
        self.repo_type = repo_type
        self.local_dir = Path(local_dir) if local_dir else None
        self.cache_dir = str(cache_dir) if cache_dir else None
        self.token = token or os.environ.get("HF_TOKEN")
        self._zips: dict[tuple[int, int, str], zipfile.ZipFile] = {}
        self._lock = threading.Lock()
        if self.local_dir is None:
            if not repo_id:
                raise ValueError("DataRepo needs repo_id or local_dir")
            if not is_commit_sha(revision):
                if not allow_unpinned:
                    raise UnpinnedRevisionError(
                        f"{repo_id}: revision {revision!r} is not a commit SHA. Pin the input "
                        "revision (plan rule 3.1.2) or pass allow_unpinned for development."
                    )
                LOG.warning("Using UNPINNED revision %r of %s (development only)", revision, repo_id)
            self.revision = revision or "main"
        else:
            self.revision = revision or "local"

    # ------------------------------------------------------------------ identity
    @property
    def is_local(self) -> bool:
        return self.local_dir is not None

    def resolved_revision(self) -> str:
        """Commit SHA the revision currently points to (or 'local')."""
        if self.is_local:
            return self.revision
        if is_commit_sha(self.revision):
            return self.revision
        from huggingface_hub import HfApi

        info = HfApi(token=self.token).repo_info(self.repo_id, repo_type=self.repo_type, revision=self.revision)
        return info.sha

    def describe(self) -> dict:
        return {
            "repo_id": self.repo_id or f"local:{self.local_dir}",
            "revision": self.resolved_revision(),
            "repo_type": self.repo_type,
        }

    # ------------------------------------------------------------------ files
    def file_path(self, repo_path: str) -> Path:
        """Local path of a repo file, downloading it if needed."""
        if self.is_local:
            p = self.local_dir / repo_path
            if not p.exists():
                raise FileNotFoundError(f"{repo_path} not found in local mirror {self.local_dir}")
            return p
        from huggingface_hub import hf_hub_download

        return Path(
            hf_hub_download(
                self.repo_id,
                repo_path,
                repo_type=self.repo_type,
                revision=self.revision,
                cache_dir=self.cache_dir,
                token=self.token,
            )
        )

    def exists(self, repo_path: str) -> bool:
        if self.is_local:
            return (self.local_dir / repo_path).exists()
        from huggingface_hub import HfApi

        return HfApi(token=self.token).file_exists(
            self.repo_id, repo_path, repo_type=self.repo_type, revision=self.revision
        )

    def snapshot(self, allow_patterns: list[str]) -> Path:
        """Download every file matching the patterns once; return the snapshot root."""
        if self.is_local:
            return self.local_dir
        from huggingface_hub import snapshot_download

        return Path(
            snapshot_download(
                self.repo_id,
                repo_type=self.repo_type,
                revision=self.revision,
                allow_patterns=allow_patterns,
                cache_dir=self.cache_dir,
                token=self.token,
            )
        )

    def _zip(self, zip_file: str) -> zipfile.ZipFile:
        # one handle per (process, thread): zipfile objects are not thread/fork safe
        key = (os.getpid(), threading.get_ident(), zip_file)
        zf = self._zips.get(key)
        if zf is None:
            with self._lock:
                zf = zipfile.ZipFile(self.file_path(zip_file))
                self._zips[key] = zf
        return zf

    def zip_namelist(self, zip_file: str) -> list[str]:
        return self._zip(zip_file).namelist()

    def read_bytes(self, ref: str) -> bytes:
        repo_file, member = parse_ref(ref)
        if member is None:
            return self.file_path(repo_file).read_bytes()
        return self._zip(repo_file).read(member)

    def ref_exists(self, ref: str, zip_index: dict[str, set] | None = None) -> bool:
        repo_file, member = parse_ref(ref)
        if member is None:
            return self.exists(repo_file)
        if zip_index is not None:
            if repo_file not in zip_index:
                zip_index[repo_file] = set(self.zip_namelist(repo_file))
            return member in zip_index[repo_file]
        return member in set(self.zip_namelist(repo_file))

    def open_image(self, ref: str):
        from PIL import Image

        img = Image.open(io.BytesIO(self.read_bytes(ref)))
        return img.convert("RGB")

    def prefetch(self, refs: Iterable[str], release_prefix: str | None = None) -> None:
        """Make sure every file behind ``refs`` is in the local cache (few large downloads)."""
        if self.is_local:
            return
        zips, dirs = set(), set()
        for ref in refs:
            repo_file, member = parse_ref(ref)
            if member is not None:
                zips.add(repo_file)
            else:
                dirs.add(str(Path(repo_file).parent).replace("\\", "/") + "/*")
        patterns = sorted(zips | dirs)
        if patterns:
            LOG.info("Prefetching %d pattern(s) from %s@%s", len(patterns), self.repo_id, self.revision[:12])
            self.snapshot(patterns)

    def close(self) -> None:
        for zf in self._zips.values():
            zf.close()
        self._zips.clear()

    def __getstate__(self):  # allow pickling into DataLoader workers
        state = self.__dict__.copy()
        state["_zips"] = {}
        state["_lock"] = None
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._lock = threading.Lock()


class ExtractedRepo(DataRepo):
    """The pinned raw repo, read from a verified local *extraction* of its zips instead of the zips themselves.

    References keep the raw-zip form (``zip:<zip>::<member>``) so provenance is identical to a zip build; only the
    bytes come from disk.  ``revision`` must be the raw commit the extraction was verified against
    (``scripts/verify_extracted.py``: every member present, sizes equal, CRC of the files the build reads).

    ``cfg`` (``data.extracted``)::

        root: D:/DoAn/data
        files: {bdd100k_labels_images_train.json: bdd100k/labels/bdd100k_labels_images_train.json, ...}
        zips:
          bdd100k_images_100k.zip: {dir: bdd100k/images, layout: bdd_sharded}   # 100k/<split>/<n> -> <split>/<n[:2]>/<n>
          rgb_anon_trainvaltest.zip: {dir: acdc, prefix: rgb_anon/}              # member -> <dir>/<member>
    """

    def __init__(self, repo_id: str | None, revision: str | None, cfg: dict) -> None:
        if not is_commit_sha(revision):
            raise UnpinnedRevisionError(f"data.extracted needs data.revision = the raw commit the extraction was "
                                        f"verified against, got {revision!r}")
        super().__init__(repo_id, revision, allow_unpinned=False)
        self.root = Path(cfg["root"])
        self.files = {k: self.root / v for k, v in (cfg.get("files") or {}).items()}
        self.zip_dirs = {k: dict(v) for k, v in (cfg.get("zips") or {}).items()}
        self._names: dict[str, list[str]] = {}

    def resolved_revision(self) -> str:
        return self.revision

    def describe(self) -> dict:
        return {**super().describe(), "read_from": f"verified extraction at {self.root}"}

    def _member_path(self, zip_file: str, member: str) -> Path:
        z = self.zip_dirs[zip_file]
        base = self.root / z["dir"]
        if z.get("layout") == "bdd_sharded":
            _, split, name = member.split("/", 2)
            return base / split / name[:2] / name
        return base / member

    def file_path(self, repo_path: str) -> Path:
        p = self.files.get(repo_path)
        if p is None or not p.exists():
            raise FileNotFoundError(f"{repo_path} is not mapped to an existing file under {self.root}")
        return p

    def exists(self, repo_path: str) -> bool:
        if repo_path in self.zip_dirs:
            return (self.root / self.zip_dirs[repo_path]["dir"]).is_dir()
        return repo_path in self.files and self.files[repo_path].exists()

    def zip_namelist(self, zip_file: str) -> list[str]:
        if zip_file not in self._names:
            z = self.zip_dirs[zip_file]
            base = self.root / z["dir"]
            names = []
            if z.get("layout") == "bdd_sharded":
                for split in sorted(os.listdir(base)):
                    for shard in sorted(os.listdir(base / split)):
                        names += [f"100k/{split}/{n}" for n in sorted(os.listdir(base / split / shard))]
            else:
                pre = z.get("prefix", "")
                for dirpath, _, fns in os.walk(base / pre):
                    rel = Path(dirpath).relative_to(base).as_posix()
                    names += [f"{rel}/{f}" for f in sorted(fns)]
            self._names[zip_file] = names
        return self._names[zip_file]

    def read_bytes(self, ref: str) -> bytes:
        repo_file, member = parse_ref(ref)
        if member is None:
            return self.file_path(repo_file).read_bytes()
        return self._member_path(repo_file, member).read_bytes()

    def prefetch(self, refs: Iterable[str], release_prefix: str | None = None) -> None:
        return


def open_raw_repo(dcfg: dict) -> DataRepo:
    """The raw input of Module 1: the Hub, a local mirror of the repo files, or a verified extraction."""
    if dcfg.get("extracted"):
        return ExtractedRepo(dcfg.get("repo_id"), dcfg.get("revision"), dcfg["extracted"])
    return DataRepo(dcfg.get("repo_id"), dcfg.get("revision"), dcfg.get("local_dir"),
                    allow_unpinned=bool(dcfg.get("allow_unpinned", False)))


def upload_folder(
    folder: str | Path,
    repo_id: str,
    path_in_repo: str,
    repo_type: str = "dataset",
    commit_message: str = "upload",
    token: str | None = None,
    private: bool = True,
    tag: str | None = None,
    dry_run: bool = False,
    allow_patterns: list[str] | None = None,
) -> dict:
    """Upload a folder and return {"repo_id", "revision", "path"}; optionally tag the commit."""
    folder = Path(folder)
    if dry_run:
        n = sum(1 for p in folder.rglob("*") if p.is_file())
        LOG.info("[dry-run] would upload %d files from %s to %s:%s", n, folder, repo_id, path_in_repo)
        return {"repo_id": repo_id, "revision": None, "path": path_in_repo, "dry_run": True}
    from huggingface_hub import HfApi

    api = HfApi(token=token or os.environ.get("HF_TOKEN"))
    api.create_repo(repo_id, repo_type=repo_type, private=private, exist_ok=True)
    info = api.upload_folder(
        repo_id=repo_id,
        repo_type=repo_type,
        folder_path=str(folder),
        path_in_repo=path_in_repo,
        commit_message=commit_message,
        allow_patterns=allow_patterns,
    )
    sha = info.oid
    if tag:
        api.create_tag(repo_id, tag=tag, revision=sha, repo_type=repo_type, exist_ok=False)
    LOG.info("Uploaded %s -> %s:%s @ %s", folder, repo_id, path_in_repo, sha)
    return {"repo_id": repo_id, "revision": sha, "path": path_in_repo, "repo_type": repo_type, "tag": tag}
