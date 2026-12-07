"""Upload a validated release to the PROCESSED Hugging Face dataset repo and print the pinned revision.

    python scripts/upload_release.py --release data-v4 --config configs/data-v4.yaml
Uploads releases/<name>/ plus the repository README.md and DATASET_CARD.md in one commit.  The printed
commit SHA is the `data.revision` every downstream config must use (with data.repo_id = output.repo_id).
"""
import argparse
import sys
from pathlib import Path

from wkd_data.config import add_common_args, resolve_config
from wkd_data.hub import upload_folder
from wkd_data.release import read_release
from wkd_data.utils import read_json, setup_logging, write_json


def main() -> int:
    ap = add_common_args(argparse.ArgumentParser(description=__doc__))
    ap.add_argument("--release", default="data-v4")
    ap.add_argument("--no-validate-check", action="store_true", help="upload even without a passing validation report")
    args = ap.parse_args()
    setup_logging()
    cfg = resolve_config(args)
    root = Path(cfg["output"]["path"])
    release_dir = root / "releases" / args.release
    rel = read_release(release_dir / "release.json")
    if rel.get("is_fixture"):
        print("refusing to upload a FIXTURE release")
        return 2
    out_repo = cfg["output"]["repo_id"]
    if out_repo == cfg["data"].get("repo_id"):
        print("refusing: output.repo_id must be the processed repo, not the raw input repo")
        return 2
    report_path = root / "_work" / args.release / "validation_report.json"
    if not args.no_validate_check:
        if not report_path.exists() or not read_json(report_path).get("ok"):
            print(f"run validate_release.py first (no passing report at {report_path})")
            return 2
    res = upload_folder(
        root,
        repo_id=out_repo,
        path_in_repo="",
        repo_type="dataset",
        commit_message=f"{args.release}: data release (config {rel['config_sha256'][:12]})",
        tag=cfg["output"].get("tag"),
        dry_run=cfg["dry_run"],
        private=True,
        allow_patterns=[f"releases/{args.release}/**", "README.md", "DATASET_CARD.md"],
    )
    write_json(root / "_work" / args.release / "upload_receipt.json", res)
    print(f"uploaded: repo={res['repo_id']} release=releases/{args.release} revision={res['revision']}")
    print("Pin downstream:  data.repo_id: %s   data.revision: \"%s\"" % (out_repo, res["revision"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
