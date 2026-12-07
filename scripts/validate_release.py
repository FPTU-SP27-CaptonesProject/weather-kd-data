"""Run the completion checks on a built release.

    python scripts/validate_release.py --release data-v4 --config configs/data-v4.yaml
    python scripts/validate_release.py --release-dir work/processed_mirror/releases/data-v4 --skip-raw
"""
import argparse
import json
import sys
from pathlib import Path

from wkd_data.config import add_common_args, resolve_config
from wkd_data.hub import DataRepo
from wkd_data.utils import setup_logging, write_json
from wkd_data.validate import validate_release


def main() -> int:
    ap = add_common_args(argparse.ArgumentParser(description=__doc__), config_required=False)
    ap.add_argument("--release", default="data-v4", help="release name under <output.path>/releases/")
    ap.add_argument("--release-dir", help="explicit release directory (overrides --release)")
    ap.add_argument("--skip-raw", action="store_true", help="do not open the raw zips to check members")
    ap.add_argument("--skip-checksums", action="store_true")
    args = ap.parse_args()
    setup_logging()
    cfg = resolve_config(args)
    release_dir = Path(args.release_dir) if args.release_dir else Path(cfg["output"]["path"]) / "releases" / args.release
    raw = None
    if not args.skip_raw and cfg.get("data"):
        d = cfg["data"]
        raw = DataRepo(d.get("repo_id"), d.get("revision"), d.get("local_dir"), allow_unpinned=d.get("allow_unpinned", False))
    report = validate_release(release_dir, raw_repo=raw, verify_checksums=not args.skip_checksums)
    out = release_dir.parent.parent / "_work" / release_dir.name / "validation_report.json"
    write_json(out, report)
    print(json.dumps({"ok": report["ok"], "checks": report["checks"], "n_errors": report["n_errors"]}, indent=2))
    for e in report["errors"][:20]:
        print("ERROR", e)
    for w in report["warnings"]:
        print("WARN ", w)
    print(f"full report: {out}")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
