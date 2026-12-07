"""Create an offline FIXTURE: a toy raw mirror + a separate processed mirror holding data-v4.

    python scripts/make_fixture.py --out fixture/processed_mirror
The raw toy mirror is written next to it (fixture/processed_mirror_raw).  Downstream repos then use
--data-local-dir fixture/processed_mirror (+ allow_fixture in their smoke config).
"""
import argparse
import sys

from wkd_data.fixtures import build_fixture_release, raw_dir_for
from wkd_data.hub import DataRepo
from wkd_data.utils import setup_logging
from wkd_data.validate import validate_release


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="fixture/processed_mirror")
    args = ap.parse_args()
    setup_logging()
    rel = build_fixture_release(args.out)
    rep = validate_release(rel, raw_repo=DataRepo(local_dir=raw_dir_for(args.out)))
    print(f"fixture release: {rel}  validation ok={rep['ok']}")
    for e in rep["errors"][:10]:
        print("ERROR", e)
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
