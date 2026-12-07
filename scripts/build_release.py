"""Build a data release.

    python scripts/build_release.py --config configs/data-v4.yaml
    python scripts/build_release.py --config configs/data-v4.yaml --dry-run
"""
import argparse
import sys

from wkd_data.build import build
from wkd_data.config import add_common_args, resolve_config
from wkd_data.utils import seed_everything, setup_logging


def main() -> int:
    ap = add_common_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    args = ap.parse_args()
    setup_logging()
    cfg = resolve_config(args)
    seed_everything(int(cfg["seed"]))
    out = build(cfg)
    if out is not None:
        print(f"release written to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
