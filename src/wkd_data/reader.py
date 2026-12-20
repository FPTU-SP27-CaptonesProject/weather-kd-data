"""Downstream access to a pinned data release.

    rel = DataRelease.from_config(cfg)          # cfg["data"] = {repo_id (processed repo), revision, release_path}
    rel.check_compat(class_map_version="bdd10-v1", input_size=640)   # also refuses data-v1 / v2 / v3
    rows = rel.manifest("student_train")
    img = rel.load_image(rows[0])               # numpy HxWx3 uint8 RGB

The class map, teacher list and preprocessing spec come from the release itself
(``metadata/class_map.json``, ``metadata/preprocessing_config.json``); downstream code never
re-implements them.
"""
from __future__ import annotations

import io
import logging
import os
import threading
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

from .constants import CLASS_MAP_VERSION, DATA_RELEASE_NAME, MANIFEST_SCHEMA_VERSION, PROTOCOL_VERSION
from .hub import DataRepo, parse_ref
from .release import input_artifact, validate_release_dict
from .utils import read_json, read_jsonl

LOG = logging.getLogger("wkd.reader")
_EXTRACT_LOCK = threading.Lock()


class IncompatibleReleaseError(RuntimeError):
    pass


class DataRelease:
    def __init__(self, repo: DataRepo, release_path: str = f"releases/{DATA_RELEASE_NAME}",
                 extract_dir: str | Path | None = None):
        self.repo = repo
        self.release_path = release_path.rstrip("/")
        self.release = read_json(self._file("release.json"))
        validate_release_dict(self.release)
        if self.release.get("artifact_type") != "data":
            raise IncompatibleReleaseError(f"{release_path} is not a data release")
        self.class_map = read_json(self._file("metadata/class_map.json"))
        self.preprocessing = read_json(self._file("metadata/preprocessing_config.json"))
        self._manifests: dict[str, list[dict]] = {}
        self.extract_dir = Path(extract_dir) if extract_dir else None
        self.archives = self._load_archives()

    # ------------------------------------------------------------ archives
    # On the Hub the heavy folders (images/, labels/, depth_metric_16bit/) ship as uncompressed zips
    # (<release>/<folder>.zip, listed with their sha256 in archives.json): a Hub directory holds at most
    # 10,000 files. Manifest paths stay the unzipped ones; on first use each zip is downloaded, verified and
    # extracted once into a per-revision cache, and paths under that folder resolve there.
    def _load_archives(self) -> dict:
        name = f"{self.release_path}/archives.json"
        try:
            if not self.repo.exists(name):
                return {}
        except Exception:  # offline with a warm cache: fall through to file_path
            pass
        try:
            arch = read_json(self.repo.file_path(name))
        except FileNotFoundError:
            return {}
        # a local mirror that already holds the extracted folders needs no archives
        if self.repo.is_local:
            arch = {k: v for k, v in arch.items() if not (self.repo.local_dir / self.release_path / k[:-4]).is_dir()}
        return arch

    def _extract_root(self) -> Path:
        if self.extract_dir is None:
            base = Path(os.environ.get("WKD_EXTRACT_DIR", Path.home() / ".cache" / "wkd" / "extracted"))
            repo = (self.repo.repo_id or "local").replace("/", "__")
            self.extract_dir = base / repo / self.repo.resolved_revision()[:12]
        return self.extract_dir

    def _ensure_archive(self, zip_name: str) -> Path:
        root = self._extract_root()
        done = root / self.release_path / f".{zip_name}.complete"
        info = self.archives[zip_name]
        if done.exists() and done.read_text().strip() == info["sha256"]:
            return root
        with _EXTRACT_LOCK:
            if done.exists() and done.read_text().strip() == info["sha256"]:
                return root
            from .utils import sha256_file

            zpath = self.repo.file_path(f"{self.release_path}/{zip_name}")
            got = sha256_file(zpath)
            if got != info["sha256"]:
                raise IOError(f"{zip_name}: sha256 {got} != archives.json {info['sha256']}")
            LOG.info("Extracting %s (%d files) to %s", zip_name, info["files"], root)
            dest = root / self.release_path
            with zipfile.ZipFile(zpath) as zf:
                zf.extractall(dest)
            done.parent.mkdir(parents=True, exist_ok=True)
            done.write_text(info["sha256"])
        return root

    def _path(self, repo_path: str) -> Path:
        """Local path of a release file, from its archive when the folder ships zipped."""
        prefix = self.release_path + "/"
        if self.archives and repo_path.startswith(prefix):
            zip_name = repo_path[len(prefix):].split("/", 1)[0] + ".zip"
            if zip_name in self.archives:
                p = self._ensure_archive(zip_name) / repo_path
                if not p.exists():
                    raise FileNotFoundError(f"{repo_path} not in {zip_name}")
                return p
        return self.repo.file_path(repo_path)

    def _read(self, ref: str) -> bytes:
        if parse_ref(ref)[1] is not None:
            return self.repo.read_bytes(ref)
        return self._path(ref).read_bytes()

    # ------------------------------------------------------------ construction
    @classmethod
    def from_config(cls, cfg: dict, allow_unpinned: bool | None = None) -> "DataRelease":
        d = cfg["data"]
        repo = DataRepo(
            repo_id=d.get("repo_id"),
            revision=d.get("revision"),
            local_dir=d.get("local_dir"),
            cache_dir=d.get("cache_dir"),
            allow_unpinned=d.get("allow_unpinned", False) if allow_unpinned is None else allow_unpinned,
        )
        return cls(repo, d.get("release_path", f"releases/{DATA_RELEASE_NAME}"), d.get("extract_dir"))

    def _file(self, name: str) -> Path:
        return self.repo.file_path(f"{self.release_path}/{name}")

    # ------------------------------------------------------------ identity
    @property
    def name(self) -> str:
        return self.release.get("release_name", Path(self.release_path).name)

    @property
    def revision(self) -> str:
        return self.repo.resolved_revision()

    @property
    def manifest_version(self) -> str:
        """Key used for caches: '<release>@<revision[:12]>'."""
        return f"{self.name}@{self.revision[:12]}"

    @property
    def classes(self) -> list[str]:
        return list(self.class_map["classes"])

    @property
    def num_classes(self) -> int:
        return len(self.class_map["classes"])

    @property
    def weather_labels(self) -> list[str]:
        return list(self.class_map["weather_labels"])

    @property
    def input_size(self) -> int:
        return int(self.preprocessing["input_size"])

    @property
    def is_fixture(self) -> bool:
        return bool(self.release.get("is_fixture"))

    def as_input_artifact(self) -> dict:
        return input_artifact(self.repo.repo_id or f"local:{self.repo.local_dir}", self.revision, "dataset",
                              path=self.release_path)

    def check_compat(
        self,
        class_map_version: str = CLASS_MAP_VERSION,
        input_size: int | None = None,
        manifest_schema: str = MANIFEST_SCHEMA_VERSION,
        allow_fixture: bool = False,
        protocol: str = PROTOCOL_VERSION,
    ) -> None:
        """Refuse releases built for another protocol (e.g. data-v1), class map, schema or input size."""
        errs = []
        if self.release.get("protocol") != protocol:
            errs.append(f"release protocol {self.release.get('protocol')!r} != {protocol!r} (older releases are not accepted)")
        if not self.release.get("self_contained"):
            errs.append("release is not self-contained (it references the raw repository)")
        if self.class_map.get("version") != class_map_version or self.release["class_map_version"] != class_map_version:
            errs.append(f"class map {self.class_map.get('version')} != {class_map_version}")
        if self.release.get("manifest_schema_version") != manifest_schema:
            errs.append(f"manifest schema {self.release.get('manifest_schema_version')} != {manifest_schema}")
        if input_size is not None and self.input_size != int(input_size):
            errs.append(f"input size {self.input_size} != {input_size}")
        if self.is_fixture and not allow_fixture:
            errs.append("this is a FIXTURE release (smoke tests only)")
        if errs:
            raise IncompatibleReleaseError("; ".join(errs))

    @property
    def profile(self) -> str | None:
        """``v4`` / ``v6`` from the release protocol (None for an unknown protocol)."""
        from .constants import profile_of_protocol

        return profile_of_protocol(self.release.get("protocol"))

    def check_profile(self, name: str, input_size: int | None = None, allow_fixture: bool = False) -> None:
        """``check_compat`` against a release profile (``data.profile`` in a module config).

        The smoke fixture is a protocol-v4 release; with ``allow_fixture`` it stands in for any profile (smoke
        tests only check plumbing, and every module reads classes / num_classes from the release itself)."""
        from .constants import profile as get_profile

        p = get_profile(name)
        if self.is_fixture and allow_fixture:
            p = get_profile(self.profile or "v4")
        self.check_compat(p["class_map_version"], input_size=input_size, manifest_schema=p["manifest_schema"],
                          allow_fixture=allow_fixture, protocol=p["protocol"])

    @property
    def teacher_partitions(self) -> list[str]:
        """Source partitions of the teacher branch (release.json, else the profile)."""
        from .constants import profile as get_profile

        return list(self.release.get("teacher_partitions") or get_profile(self.profile or "v4")["teacher_partitions"])

    # ------------------------------------------------------------ manifests
    def manifest(self, name: str, limit: int | None = None) -> list[dict]:
        if name not in self._manifests:
            self._manifests[name] = read_jsonl(self._file(f"manifests/{name}.jsonl"))
        rows = self._manifests[name]
        return rows[:limit] if limit else rows

    def has_manifest(self, name: str) -> bool:
        """True when the release ships ``name`` (optional manifests such as ``acdc_fog_test`` may be absent)."""
        return name in (self.release.get("manifest_counts") or {})

    def manifest_sha256(self, name: str) -> str:
        from .utils import sha256_file

        return sha256_file(self._file(f"manifests/{name}.jsonl"))

    # ------------------------------------------------------------ images
    def prefetch(self, rows: list[dict]) -> None:
        refs = [r["image_path"] for r in rows]
        if self.archives:
            prefix = self.release_path + "/"
            zips = {ref[len(prefix):].split("/", 1)[0] + ".zip" for ref in refs if ref.startswith(prefix)}
            for z in sorted(zips & set(self.archives)):
                self._ensure_archive(z)
            refs = [ref for ref in refs
                    if not (ref.startswith(prefix) and ref[len(prefix):].split("/", 1)[0] + ".zip" in self.archives)]
        self.repo.prefetch(refs)

    def image_bytes(self, row: dict) -> bytes:
        return self._read(row["image_path"])

    def load_pil(self, row: dict) -> Image.Image:
        return Image.open(io.BytesIO(self.image_bytes(row))).convert("RGB")

    def load_image(self, row: dict) -> np.ndarray:
        img = np.asarray(self.load_pil(row))
        if img.shape[:2] != (row["height"], row["width"]):
            raise ValueError(f"{row['sample_id']}: image {img.shape[:2]} != manifest {(row['height'], row['width'])}")
        return img

    def image_suffix(self, row: dict) -> str:
        repo_file, member = parse_ref(row["image_path"])
        return Path(member or repo_file).suffix.lower() or ".jpg"

    @property
    def teachers(self) -> list[str]:
        return list(self.class_map.get("teachers", []))

    def label_path(self, row: dict) -> Path:
        """Local path of the YOLO txt label of a manifest row."""
        return self._path(row["label_path"])

    def partition_source_ids(self, partition: str) -> set[str]:
        """Source ids of one clear pool, read from splits/source_partition.csv."""
        import csv

        with open(self._file("splits/source_partition.csv"), encoding="utf-8", newline="") as f:
            return {r["source_id"] for r in csv.DictReader(f) if r["source_partition"] == partition}

    def load_depth(self, row: dict) -> np.ndarray:
        from .depth import load_depth_png

        scale = float(self.release.get("depth_png_scale_m_per_unit", 0.005))
        return load_depth_png(self._read(row["depth_path"]), scale)
