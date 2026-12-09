"""Pack a built release for the Hub: heavy folders become uncompressed zips.

A Hub repository directory holds at most 10,000 files, and data-v4 has folders of 21k images. The release keeps
its on-disk layout; for upload ``images/``, ``labels/`` and ``depth_metric_16bit/`` become ``<folder>.zip``
(members keep their release-relative paths, e.g. ``images/bdd_original/test/x.jpg``) and ``archives.json`` /
``archives.sha256`` record each zip's file count, size and sha256. :class:`wkd_data.reader.DataRelease` reads
such a release transparently, and extracting every zip in the release folder restores the original layout, on
which ``checksums.sha256`` still holds.
"""
from __future__ import annotations

import json
import os
import shutil
import zipfile
from pathlib import Path

from .utils import sha256_file

ARCHIVED_DIRS = ("images", "labels", "depth_metric_16bit")


def pack_release(src: str | Path, dst: str | Path, archived=ARCHIVED_DIRS, log=print) -> dict:
    src, dst = Path(src), Path(dst)
    dst.mkdir(parents=True, exist_ok=True)
    for p in sorted(src.iterdir()):
        if p.name in archived:
            continue
        if p.is_dir():
            shutil.copytree(p, dst / p.name, dirs_exist_ok=True)
        else:
            shutil.copy2(p, dst / p.name)
    info = {}
    for name in archived:
        if not (src / name).is_dir():
            continue
        files = sorted(Path(r) / f for r, _, fs in os.walk(src / name) for f in fs)
        out = dst / f"{name}.zip"
        with zipfile.ZipFile(out, "w", zipfile.ZIP_STORED, allowZip64=True) as zf:
            for f in files:
                zf.write(f, f.relative_to(src).as_posix())
        info[out.name] = {"files": len(files), "bytes": out.stat().st_size, "sha256": sha256_file(out)}
        log(f"{out.name}: {info[out.name]}")
    with open(dst / "archives.sha256", "w", newline="\n") as fh:
        for k, v in info.items():
            fh.write(f"{v['sha256']}  {k}\n")
    (dst / "archives.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    return info
