"""Verify a local extraction of the raw repo against the pinned raw zips (before an extracted build).

    python scripts/verify_extracted.py --config configs/data-v4.yaml --input-lock configs/input.local.yaml

Reads only the zips' central directories from the Hub (no full download).  Checks, for every member: the local
file exists and has the same size; the CRC-32 of every member the build reads in full (ACDC fog images + GT
JSON); the sha256 of the plain raw files (BDD label JSON) against the Hub LFS pointer.  Writes
``<output.path>/_work/extracted_verification.json``; exit code 1 on any mismatch the build would read.
"""
import argparse
import json
import sys
import zlib
from pathlib import Path

from wkd_data.config import add_common_args, resolve_config
from wkd_data.hub import ExtractedRepo, open_raw_repo
from wkd_data.utils import sha256_file


def crc32(p: Path) -> int:
    c = 0
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            c = zlib.crc32(b, c)
    return c


def main() -> int:
    args = add_common_args(argparse.ArgumentParser(description=__doc__)).parse_args()
    cfg = resolve_config(args)
    d = cfg["data"]
    repo = open_raw_repo(d)
    if not isinstance(repo, ExtractedRepo):
        print("data.extracted is not set: nothing to verify")
        return 0
    import zipfile

    from huggingface_hub import HfApi, HfFileSystem

    fs, rev = HfFileSystem(), d["revision"]
    report, ok = {"repo_id": d["repo_id"], "revision": rev, "root": str(repo.root), "zips": {}, "files": {}}, True
    for z in repo.zip_dirs:
        with fs.open(f"datasets/{d['repo_id']}/{z}", "rb", revision=rev, block_size=1 << 20) as f:
            infos = [i for i in zipfile.ZipFile(f).infolist() if not i.is_dir()]
        missing, size_bad, crc_bad, crc_checked, unread_diff = [], [], [], 0, []
        for i in infos:
            p = repo._member_path(z, i.filename)
            read_by_build = "/fog/" in f"/{i.filename}" and z != "bdd100k_images_100k.zip"
            if not p.exists():
                (missing if read_by_build or z == "bdd100k_images_100k.zip" else unread_diff).append(i.filename)
                continue
            if p.stat().st_size != i.file_size or (read_by_build and crc32(p) != i.CRC):
                (size_bad if read_by_build or z == "bdd100k_images_100k.zip" else unread_diff).append(i.filename)
            crc_checked += read_by_build
        report["zips"][z] = {"members": len(infos), "missing": missing, "mismatch": size_bad + crc_bad,
                             "crc_checked": crc_checked, "differs_but_not_read": unread_diff}
        ok &= not (missing or size_bad or crc_bad)
    info = HfApi().dataset_info(d["repo_id"], revision=rev, files_metadata=True)
    lfs = {s.rfilename: s.lfs.sha256 for s in info.siblings if s.lfs}
    for name, p in repo.files.items():
        match = p.exists() and sha256_file(p) == lfs.get(name)
        report["files"][name] = {"path": str(p), "sha256_match": match}
        ok &= match
    report["ok"] = bool(ok)
    out = Path(cfg["output"]["path"]) / "_work" / "extracted_verification.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "zips"} | {
        "zips": {z: {k: (len(v) if isinstance(v, list) else v) for k, v in r.items()} for z, r in report["zips"].items()}},
        indent=1))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
