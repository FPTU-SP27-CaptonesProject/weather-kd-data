"""Pack a built release for upload: images/, labels/, depth_metric_16bit/ -> uncompressed zips.

    python scripts/pack_release.py out/data-v4/releases/data-v4 out/data-v4/hub/releases/data-v4

Then upload the hub/ folder (plus README.md). See wkd_data.archive.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from wkd_data.archive import pack_release  # noqa: E402

if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    pack_release(sys.argv[1], sys.argv[2])
    print("PACK DONE")
