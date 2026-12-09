import math

import numpy as np
import pytest

from wkd_data.constants import CLASSES, CONDITION_MULTIHOT, WEATHER_LABELS, WEATHER_PROTOCOL
from wkd_data.fog import apply_fog, beta_from_visibility, box_visibility, recipe_order
from wkd_data.hub import DataRepo, UnpinnedRevisionError, make_zip_ref, parse_ref
from wkd_data.metrics import evaluate_detections
from wkd_data.splits import assign_splits, check_no_leakage
from wkd_data.utils import stable_unit_hash


def test_beta_matches_plan_example():
    assert math.isclose(beta_from_visibility(150), 0.02608, rel_tol=1e-3)


def test_fog_model_limits():
    img = np.full((4, 4, 3), 50, np.uint8)
    near = np.full((4, 4), 0.0, np.float32)
    far = np.full((4, 4), 1e4, np.float32)
    out, t = apply_fog(img, near, 0.03, [200, 200, 200])
    assert np.all(out == 50) and np.allclose(t, 1)
    out, t = apply_fog(img, far, 0.03, [200, 210, 220])
    assert np.all(out[0, 0] == [200, 210, 220])


def test_box_visibility_and_fallback_order():
    t = np.ones((100, 100), np.float32)
    t[:, 50:] = 0.001
    vis = box_visibility(t, [[0, 0, 20, 20], [60, 0, 90, 20]], 0.02, 10)
    assert vis["boxes_invisible"] == 1 and vis["invisible_fraction"] == 0.5
    recipes = [{"name": "light", "visibility_m": [250, 400]}, {"name": "dense", "visibility_m": [60, 120]},
               {"name": "medium", "visibility_m": [120, 250]}]
    assert [r["name"] for r in recipe_order(recipes, "dense")] == ["dense", "medium", "light"]


def test_refs_and_pinning():
    ref = make_zip_ref("a.zip", "100k/train/x.jpg")
    assert parse_ref(ref) == ("a.zip", "100k/train/x.jpg")
    assert parse_ref("releases/data-v4/x.jpg") == ("releases/data-v4/x.jpg", None)
    with pytest.raises(UnpinnedRevisionError):
        DataRepo("org/repo", "main")
    DataRepo("org/repo", "a" * 40)


def test_weather_protocol_normalisation_and_multihot_order():
    assert WEATHER_LABELS == ["benign", "rain", "fog", "snow"]
    assert {WEATHER_PROTOCOL[w] for w in ("clear", "partly cloudy", "overcast")} == {"benign"}
    assert (WEATHER_PROTOCOL["rainy"], WEATHER_PROTOCOL["foggy"], WEATHER_PROTOCOL["snowy"]) == ("rain", "fog", "snow")
    assert WEATHER_PROTOCOL["undefined"] == "undefined"
    assert CONDITION_MULTIHOT["benign"] == [1, 0, 0, 0] and CONDITION_MULTIHOT["snow"] == [0, 0, 0, 1]
    assert CONDITION_MULTIHOT["rain+fog"] == [0, 1, 1, 0] and CONDITION_MULTIHOT["snow+fog"] == [0, 0, 1, 1]
    assert len(CLASSES) == 10


def _row(sid, video, osplit, src="bdd100k"):
    return {"sample_id": sid, "source_image_id": sid, "source_video": video, "original_split": osplit,
            "source_dataset": src, "split": ""}


def test_splits_group_by_video_and_detect_leaks():
    rows = [_row(f"s{i}", f"v{i // 2}", "train") for i in range(200)] + [_row("t0", "vt", "val")]
    assign_splits(rows, 0.2, "salt")
    assert rows[-1]["split"] == "test"
    by_video = {}
    for r in rows:
        by_video.setdefault(r["source_video"], set()).add(r["split"])
    assert all(len(s) == 1 for s in by_video.values())
    assert not check_no_leakage(rows)
    rows[0]["split"], rows[1]["split"] = "train", "val"
    assert check_no_leakage(rows)


def test_stable_hash_is_deterministic():
    assert stable_unit_hash("abc", "s") == stable_unit_hash("abc", "s")
    assert 0 <= stable_unit_hash("abc") < 1


# ----------------------------------------------------------------- metrics
def test_metrics_perfect_and_empty():
    gts = [{"boxes": [[0, 0, 10, 10], [20, 20, 40, 40]], "labels": [0, 1]}]
    preds = [{"boxes": [[0, 0, 10, 10], [20, 20, 40, 40]], "labels": [0, 1], "scores": [0.9, 0.8]}]
    m = evaluate_detections(gts, preds, num_classes=10)
    assert m["mAP50"] == pytest.approx(1.0) and m["mAP50_95"] == pytest.approx(1.0)
    assert m["precision"] == 1.0 and m["recall"] == 1.0
    m = evaluate_detections(gts, [{"boxes": [], "labels": [], "scores": []}], num_classes=10)
    assert m["mAP50"] == 0.0 and m["recall"] == 0.0


def test_metrics_ranking_and_class_subset():
    # one FP ranked above the TP: AP50 = 0.5 by 101-point interpolation (precision 0.5 at recall 1)
    gts = [{"boxes": [[0, 0, 10, 10]], "labels": [0]}]
    preds = [{"boxes": [[50, 50, 60, 60], [0, 0, 10, 10]], "labels": [0, 0], "scores": [0.9, 0.8]}]
    m = evaluate_detections(gts, preds, num_classes=10)
    assert m["mAP50"] == pytest.approx(0.5)
    # class subset drops predictions and GT of other classes
    gts = [{"boxes": [[0, 0, 10, 10], [0, 0, 5, 5]], "labels": [0, 9]}]
    preds = [{"boxes": [[0, 0, 10, 10], [30, 30, 40, 40]], "labels": [0, 9], "scores": [0.9, 0.99]}]
    m = evaluate_detections(gts, preds, num_classes=10, class_ids=range(8))
    assert m["mAP50"] == pytest.approx(1.0) and m["n_classes_evaluated"] == 1


def test_metrics_iou_thresholds():
    gts = [{"boxes": [[0, 0, 10, 10]], "labels": [0]}]
    preds = [{"boxes": [[0, 0, 10, 8]], "labels": [0], "scores": [0.9]}]  # IoU 0.8
    m = evaluate_detections(gts, preds, num_classes=1)
    assert m["mAP50"] == pytest.approx(1.0)
    assert m["mAP50_95"] == pytest.approx(7 / 10)  # matches at 0.50..0.80 -> 7 of 10 thresholds


def test_metrics_against_pycocotools_if_available():
    pycoco = pytest.importorskip("pycocotools.cocoeval")
    from pycocotools.coco import COCO

    rng = np.random.default_rng(0)
    gts, preds, images, anns, dets = [], [], [], [], []
    aid = 1
    for i in range(20):
        gb = rng.uniform(0, 200, (5, 2))
        gb = np.concatenate([gb, gb + rng.uniform(10, 60, (5, 2))], 1)
        gl = rng.integers(0, 3, 5)
        pb = gb + rng.normal(0, 4, gb.shape)
        ps = rng.uniform(0, 1, 5)
        pl = np.where(rng.uniform(size=5) < 0.8, gl, (gl + 1) % 3)
        gts.append({"boxes": gb, "labels": gl})
        preds.append({"boxes": pb, "labels": pl, "scores": ps})
        images.append({"id": i + 1, "width": 300, "height": 300})
        for b, lab in zip(gb, gl):
            anns.append({"id": aid, "image_id": i + 1, "category_id": int(lab) + 1, "iscrowd": 0,
                         "bbox": [b[0], b[1], b[2] - b[0], b[3] - b[1]], "area": float((b[2] - b[0]) * (b[3] - b[1]))})
            aid += 1
        for b, lab, s in zip(pb, pl, ps):
            dets.append({"image_id": i + 1, "category_id": int(lab) + 1, "score": float(s),
                         "bbox": [b[0], b[1], b[2] - b[0], b[3] - b[1]]})
    coco = COCO()
    coco.dataset = {"images": images, "annotations": anns, "categories": [{"id": k} for k in (1, 2, 3)]}
    coco.createIndex()
    ev = pycoco.COCOeval(coco, coco.loadRes(dets), "bbox")
    ev.evaluate(); ev.accumulate(); ev.summarize()
    ours = evaluate_detections(gts, preds, num_classes=3)
    assert ours["mAP50_95"] == pytest.approx(ev.stats[0], abs=0.02)
    assert ours["mAP50"] == pytest.approx(ev.stats[1], abs=0.02)


# ---------------------------------------------------------------- depth-fog-v2 / random-fog-v2
def test_sky_mask_turns_the_sky_into_atmospheric_light():
    import numpy as np
    from wkd_data.fog import apply_fog

    img = np.full((2, 3, 3), 50, np.uint8)
    depth = np.full((2, 3), 40.0, np.float32)    # the depth model puts real sky at ~25-45 m
    sky = np.array([[0.0, 0.5, 1.0], [0.0, 0.5, 1.0]], np.float32)   # ground, feathered edge, sky
    beta = 3.912 / 400                           # lightest fog
    _, t_old = apply_fog(img, depth, beta, [200, 200, 200])
    foggy, t = apply_fog(img, depth, beta, [200, 200, 200], sky=sky)
    assert t_old[0, 2] > 0.6                     # v1: the sky kept most of its contrast (stayed blue)
    assert t[0, 2] == 0 and (foggy[:, 2] == 200).all()   # v2: sky = atmospheric light
    assert 0 < t[0, 1] < t_old[0, 1]             # feathered edge, no seam
    assert t[0, 0] == t_old[0, 0]                # ground pixels unchanged


def test_finite_sky_depth_keeps_some_sky_in_light_fog_only():
    import numpy as np
    from wkd_data.fog import apply_fog

    img = np.full((1, 1, 3), 50, np.uint8)
    depth = np.full((1, 1), 40.0, np.float32)
    sky = np.ones((1, 1), np.float32)
    _, t_light = apply_fog(img, depth, 3.912 / 400, [210] * 3, sky=sky, sky_depth_m=150)
    _, t_dense = apply_fog(img, depth, 3.912 / 60, [210] * 3, sky=sky, sky_depth_m=150)
    assert 0.15 < t_light[0, 0] < 0.35 and t_dense[0, 0] < 0.001


def test_uniform_atmospheric_light_is_grey_and_in_range():
    import numpy as np
    from wkd_data.fog import choose_params

    img = np.full((40, 60, 3), 250, np.uint8)     # bright sunny sky: dark channel would hit the clip
    recipe = {"name": "dense", "visibility_m": [60, 120]}
    cfg = {"method": "uniform", "range": [190, 230], "clip": [180, 240], "jitter": 0}
    vals = [choose_params(f"s{i}", recipe, img, 0, "v", 0.02, cfg).atmospheric_light_rgb for i in range(30)]
    assert all(len(set(a)) == 1 and 190 <= a[0] <= 230 for a in vals) and len({a[0] for a in vals}) > 5


def test_feathered_mask_and_fixture_sky_backend():
    import numpy as np
    from wkd_data.depth import DepthSaturationSky, feather

    m = np.zeros((20, 20), bool)
    m[:10] = True
    w = feather(m, 3)
    assert w[0, 5] > 0.99 and w[19, 5] < 0.01 and 0 < w[10, 5] < 1
    s = DepthSaturationSky(190, 199.5).mask([None], [np.array([[10.0, 195.0, 200.0]], np.float32)])[0]
    assert s[0, 0] == 0 and 0 < s[0, 1] < 1 and s[0, 2] == 1


def test_grey_atmospheric_light_has_no_colour_cast():
    import numpy as np
    from wkd_data.fog import choose_params

    img = np.zeros((40, 60, 3), np.uint8)
    img[:10] = (235, 225, 170)                   # warm, yellowish bright region
    recipe = {"name": "dense", "visibility_m": [60, 120]}
    cfg = {"clip": [180, 240], "jitter": 6}
    tinted = choose_params("s", recipe, img, 0, "v", 0.02, cfg).atmospheric_light_rgb
    grey = choose_params("s", recipe, img, 0, "v", 0.02, cfg | {"grey": True}).atmospheric_light_rgb
    assert len(set(tinted)) > 1 and len(set(grey)) == 1


def test_random_fog_haze_is_capped():
    import numpy as np
    from wkd_data.fog import random_fog

    img = np.zeros((60, 80, 3), np.uint8)
    for seed in range(20):
        out = random_fog(img, np.random.default_rng(seed), (0.25, 0.55), max_haze=0.8)
        assert out.max() <= round(0.8 * 235) + 1    # haze opacity never exceeds max_haze (A <= 235)
