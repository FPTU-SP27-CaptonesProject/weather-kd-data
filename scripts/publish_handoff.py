"""Publish handoff-data-v4.yaml for an UPLOADED, validated data release (Member 1 -> Members 2 and 3).

    python scripts/publish_handoff.py --config configs/data-v4.yaml --release data-v4 [--out /workspace/handoffs/handoff-data-v4.yaml]

Requires: a passing validation report, the upload receipt of upload_release.py (immutable Hub commit) and a clean
git checkout of this repository.  The handoff is written locally and uploaded to
<processed repo>:releases/<release>/handoff-data-v4.yaml.
"""
import argparse
import sys
from pathlib import Path

from wkd_data.config import add_common_args, resolve_config
from wkd_data.handoff import HANDOFF_NAME, HandoffError, publish_handoff
from wkd_data.release import read_release
from wkd_data.utils import read_json, setup_logging


def main() -> int:
    ap = add_common_args(argparse.ArgumentParser(description=__doc__))
    ap.add_argument("--release", default="data-v4")
    ap.add_argument("--out", help="local path of the handoff (default <output.path>/handoff-data-v4.yaml)")
    ap.add_argument("--no-upload", action="store_true", help="write the handoff locally only")
    args = ap.parse_args()
    setup_logging()
    cfg = resolve_config(args)
    root = Path(cfg["output"]["path"])
    work = root / "_work" / args.release
    rel_dir = root / "releases" / args.release
    report, receipt = work / "validation_report.json", work / "upload_receipt.json"
    if not report.exists() or not read_json(report).get("ok"):
        print(f"no passing validation report at {report}: run validate_release.py first")
        return 2
    if not receipt.exists():
        print(f"no upload receipt at {receipt}: run upload_release.py first")
        return 2
    rec = dict(read_json(receipt))
    rec["path"] = f"releases/{args.release}"          # upload_release.py uploads the repo root
    rel = read_release(rel_dir / "release.json")
    out = Path(args.out or root / HANDOFF_NAME.format(kind="data"))
    try:
        h = publish_handoff("data", rel_dir, rec, cfg,
                            ["release.json", "checksums.sha256", "manifests/*", "splits/*", "reports/data_v4_report.json",
                             "reports/teacher_quota.json", "metadata/class_map.json", "metadata/preprocessing_config.json"],
                            out, extra={"release": args.release, "acdc_fog_test": rel.get("acdc_fog_test")},
                            upload=not args.no_upload, repo_dir=Path(__file__).resolve().parents[1])
    except HandoffError as e:
        print(f"handoff NOT published: {e}")
        return 2
    print(f"handoff written: {out}")
    print(f"published as: {h.get('_published_as', 'local only')}")
    print("give this file to the owners of weather-kd-teachers and weather-kd-weather")
    return 0


if __name__ == "__main__":
    sys.exit(main())
