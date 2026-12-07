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
from pathlib import Path

import numpy as np
from PIL import Image

from .constants import CLASS_MAP_VERSION, DATA_RELEASE_NAME, MANIFEST_SCHEMA_VERSION, PROTOCOL_VERSION
from .hub import DataRepo, parse_ref
from .release import input_artifact, validate_release_dict
from .utils import read_json, read_jsonl

LOG = logging.getLogger("wkd.reader")


class IncompatibleReleaseError(RuntimeError):
    pass


class DataRelease:
    def __init__(self, repo: DataRepo, release_path: str = f"releases/{DATA_RELEASE_NAME}"):
        self.repo = repo
        self.release_path = release_path.rstrip("/")
        self.release = read_json(self._file("release.json"))
        validate_release_dict(self.release)
        if self.release.get("artifact_type") != "data":
            raise IncompatibleReleaseError(f"{release_path} is not a data release")
        self.class_map = read_json(self._file("metadata/class_map.json"))
        self.preprocessing = read_json(self._file("metadata/preprocessing_config.json"))
        self._manifests: dict[str, list[dict]] = {}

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
        return cls(repo, d.get("release_path", f"releases/{DATA_RELEASE_NAME}"))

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
        self.repo.prefetch([r["image_path"] for r in rows])

    def image_bytes(self, row: dict) -> bytes:
        return self.repo.read_bytes(row["image_path"])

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
        return self.repo.file_path(row["label_path"])

    def partition_source_ids(self, partition: str) -> set[str]:
        """Source ids of one clear pool, read from splits/source_partition.csv."""
        import csv

        with open(self._file("splits/source_partition.csv"), encoding="utf-8", newline="") as f:
            return {r["source_id"] for r in csv.DictReader(f) if r["source_partition"] == partition}

    def load_depth(self, row: dict) -> np.ndarray:
        from .depth import load_depth_png

        scale = float(self.release.get("depth_png_scale_m_per_unit", 0.005))
        return load_depth_png(self.repo.read_bytes(row["depth_path"]), scale)
