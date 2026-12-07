"""Dataset audit: image / box counts by weather, class, time of day and split."""
from __future__ import annotations

import collections
import csv
from pathlib import Path

from .constants import CLASSES, MIXED_CONDITIONS, POOL_BRANCH, POOL_CONDITION, TEACHER_MANIFEST_PREFIX


def count_table(rows: list[dict]) -> list[dict]:
    img = collections.Counter()
    box = collections.Counter()
    for r in rows:
        key = (r["source_dataset"], r["split"], r["weather_original"], r["weather_protocol"], r["timeofday"], r["is_synthetic"])
        img[key] += 1
        box[key] += len(r["boxes"])
    return [
        {"source_dataset": k[0], "split": k[1], "weather_original": k[2], "weather_protocol": k[3], "timeofday": k[4],
         "is_synthetic": k[5], "images": img[k], "boxes": box[k]}
        for k in sorted(img)
    ]


def class_table(rows: list[dict]) -> list[dict]:
    cnt = collections.Counter()
    for r in rows:
        for lab in r["labels"]:
            cnt[(r["split"], r["weather_protocol"], CLASSES[lab])] += 1
    return [{"split": k[0], "weather_protocol": k[1], "class": k[2], "boxes": v} for k, v in sorted(cnt.items())]


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def _md_table(header: list[str], body: list[list]) -> list[str]:
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(x) for x in row) + " |" for row in body]
    return out


def write_audit_report(
    path: Path,
    real_rows: list[dict],
    all_rows: list[dict],
    parse_stats: dict,
    manifest_counts: dict[str, int],
    quality: list[dict],
    excluded_undefined: dict[str, int],
    report: dict | None = None,
) -> dict:
    lines = ["# Data audit (data-v4)", ""]
    bdd = [r for r in real_rows if r["source_dataset"] == "bdd100k"]
    wx = collections.Counter((r["weather_original"], r["weather_protocol"], r["split"]) for r in bdd)
    lines += ["## Real BDD100K images per raw weather, protocol weather and split", ""]
    keys = sorted({(w, c) for w, c, _ in wx})
    lines += _md_table(["weather_original", "weather_protocol", "train", "val", "test"],
                       [[w, c] + [wx[(w, c, s)] for s in ("train", "val", "test")] for w, c in keys])
    tot_train = sum(v for (w, c, s), v in wx.items() if s == "train")
    fog_train = sum(v for (w, c, s), v in wx.items() if s == "train" and c == "fog")
    imbalance = {"foggy_train_images": fog_train, "train_images": tot_train,
                 "foggy_share_train": fog_train / max(1, tot_train)}
    lines += ["", f"**Fog scarcity:** real foggy images are {imbalance['foggy_share_train']:.3%} of BDD train "
              f"({fog_train} / {tot_train}). T_fog therefore uses all available raw fog of its pool first and fills "
              "its quota with depth-aware fog of `clear_fog_teacher_source`.", ""]
    # pools
    px = collections.Counter((r["source_partition"], r["split"]) for r in bdd if r["source_partition"] in POOL_CONDITION)
    lines += ["## Strict role partition (source-disjoint pools)", ""]
    lines += _md_table(["pool", "condition", "branch", "train", "val"],
                       [[p, POOL_CONDITION[p], POOL_BRANCH[p], px[(p, "train")], px[(p, "val")]] for p in POOL_CONDITION])
    lines += ["", "## Undefined weather", "", "`weather=undefined` is never used for training, validation, calibration or "
              "model selection. Official-val undefined images form `undefined_weather_ood_test`; train-split ones are "
              "dropped.", ""]
    lines += _md_table(["split", "undefined-weather images"], [[k, v] for k, v in sorted(excluded_undefined.items())])
    lines += ["", "### Parser statistics", ""]
    lines += _md_table(["counter", "value"], [[k, v] for k, v in parse_stats.items()])
    syn = [r for r in all_rows if r["is_synthetic"]]
    sx = collections.Counter((r["weather_protocol"], r["fog_variant"], r["source_partition"], r["recipe_name"], r["split"])
                             for r in syn)
    lines += ["", "## Synthetic assets (offline)", ""]
    lines += _md_table(["condition", "variant", "pool", "recipe", "train", "val", "test"],
                       [list(k) + [sx[(*k, s)] for s in ("train", "val", "test")]
                        for k in sorted({key[:4] for key in sx})])
    acc = sum(1 for q in quality if q["accepted"])
    rej = {(q["source_image_id"], q["kind"]) for q in quality} - {(q["source_image_id"], q["kind"]) for q in quality if q["accepted"]}
    lines += ["", f"Fog quality check: {len(quality)} recipe attempts, {acc} accepted, {len(rej)} sources rejected "
              "for every recipe. See `fog_quality.csv` and `fog_audit/`.", ""]
    lines += ["## Manifests", ""]
    lines += _md_table(["manifest", "rows"], [[k, v] for k, v in sorted(manifest_counts.items())])
    if report:
        lines += ["", "## Teacher quota", ""]
        for split, q in report["teacher_quota"].items():
            lines += [f"**{split}**: mode `{q['mode']}`, quota N = {q['quota']}, available {q['available_sources']}", ""]
            lines += _md_table(["teacher", "unique sources", "effective samples/epoch", "raw:synthetic fog"],
                               [[f, q[f]["unique_source_images"], q[f]["effective_samples_per_epoch"],
                                 q[f]["raw_to_synthetic_fog_ratio"]] for f in TEACHER_MANIFEST_PREFIX.values()])
            lines += [""]
        lines += ["## data-v4 audits", ""]
        lines += _md_table(["audit", "ok"], [[k, v["ok"]] for k, v in report["audits"].items()])
        lines += ["", "Invalid annotations (dropped boxes by reason):", ""]
        lines += _md_table(["reason", "boxes"], [[k, v] for k, v in report["invalid_annotation_summary"]["dropped_boxes_by_reason"].items()])
        lines += ["", "Full numbers: `reports/data_v4_report.json`.", ""]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return imbalance


def _manifest_stats(rows: list[dict]) -> dict:
    boxes = collections.Counter()
    for r in rows:
        for c in r["labels"]:
            boxes[CLASSES[c]] += 1
    return {"images": len(rows), "unique_sources": len({r["source_image_id"] for r in rows}),
            "boxes": sum(boxes.values()), "boxes_per_class": {c: boxes[c] for c in CLASSES},
            "weather_protocol": dict(sorted(collections.Counter(r["weather_protocol"] for r in rows).items())),
            "asset_type": dict(sorted(collections.Counter(r["asset_type"] for r in rows).items()))}


def data_v4_report(real_rows: list[dict], parse_reports: list[dict], manifests: dict[str, list[dict]],
                   overlap: dict, quota: dict, parent_audit: dict, release_dir: Path | None = None) -> dict:
    """The mandatory build report of data-v4 (plan 3.8), with its audits."""
    from .manifests import OOD_MANIFEST, TEACHER_MANIFESTS, TRAINING_PREFIXES

    bdd_reports = [r for r in parse_reports if not str(r["split"]).startswith("acdc")]
    by_split = {r["split"]: r for r in bdd_reports}
    drops: collections.Counter = collections.Counter()
    cats: collections.Counter = collections.Counter()
    for r in bdd_reports:
        drops.update(r["dropped_boxes_by_reason"])
        cats.update(r["dropped_categories"])
    bdd = [r for r in real_rows if r["source_dataset"] == "bdd100k"]
    raw_w = collections.Counter((r["weather_original"], r["split"]) for r in bdd)
    prot_w = collections.Counter((r["weather_protocol"], r["split"]) for r in bdd)

    # audits
    undefined_hits = [f"{n}:{r['sample_id']}" for n, rs in manifests.items() if n.startswith(TRAINING_PREFIXES)
                      for r in rs if r["weather_protocol"] == "undefined" or r["weather_original"] == "undefined"]
    ood = manifests.get(OOD_MANIFEST, [])
    ood_bad = [r["sample_id"] for r in ood if r["weather_protocol"] != "undefined" or r["split"] != "test"]
    teacher_mixed = [f"{n}:{r['sample_id']}" for n, rs in manifests.items() if n.startswith("teacher_")
                     for r in rs if r["weather_protocol"] in MIXED_CONDITIONS]
    teacher_present = sorted(n for n in manifests if n.startswith("teacher_"))
    fog_train = manifests.get("teacher_fog_train", [])
    fog_mix = {"real": sum(1 for r in fog_train if not r["is_synthetic"]),
               "synthetic": sum(1 for r in fog_train if r["is_synthetic"])}
    wn_ok = all(manifests.get(f"weather_multilabel_{s}") == manifests.get(f"student_{s}") for s in ("train", "val"))
    mixed_counts = {n: dict(collections.Counter(r["weather_protocol"] for r in rs if r["weather_protocol"] in MIXED_CONDITIONS))
                    for n, rs in manifests.items()}
    mixed_counts = {n: v for n, v in mixed_counts.items() if v}
    audits = {
        "teacher_student_source_overlap": {"ok": overlap["ok"], **overlap},
        "synthetic_parent_split": parent_audit,
        "undefined_not_in_train_val": {"ok": not undefined_hits, "violations": undefined_hits[:20]},
        "undefined_ood_only": {"ok": not ood_bad, "n_ood": len(ood), "violations": ood_bad[:20]},
        "teachers_single_condition": {"ok": not teacher_mixed, "violations": teacher_mixed[:20]},
        "four_teacher_families": {"ok": teacher_present == sorted(TEACHER_MANIFESTS),
                                  "families": sorted(TEACHER_MANIFEST_PREFIX.values()), "manifests": teacher_present},
        "teacher_fog_real_and_synthetic": {"ok": fog_mix["real"] > 0 and fog_mix["synthetic"] > 0, **fog_mix},
        "weathernet_matches_student": {"ok": wn_ok},
    }
    failed = [k for k, v in audits.items() if not v["ok"]]
    real_fog_student = sum(1 for r in manifests.get("student_train", []) if not r["is_synthetic"] and r["weather_protocol"] == "fog")
    syn_fog_student = sum(1 for r in manifests.get("student_train", []) if r["is_synthetic"] and r["weather_protocol"] == "fog")
    return {
        "ok": not failed,
        "failed_audits": failed,
        "counts_by_raw_weather": {f"{w}|{s}": v for (w, s), v in sorted(raw_w.items())},
        "counts_by_protocol_weather": {f"{w}|{s}": v for (w, s), v in sorted(prot_w.items())},
        "manifests": {n: _manifest_stats(rs) for n, rs in sorted(manifests.items())},
        "manifest_counts": {n: len(rs) for n, rs in sorted(manifests.items())},
        "teacher_quota": quota,
        "real_vs_synthetic_fog": {"teacher_fog_train": f"{fog_mix['real']}:{fog_mix['synthetic']}",
                                  "student_train": f"{real_fog_student}:{syn_fog_student}"},
        "mixed_weather_counts": mixed_counts,
        "sources_per_pool": overlap["sources_per_pool"],
        "invalid_annotation_summary": {
            "image_records_read": {s: by_split[s]["records_read"] for s in by_split},
            "image_records_kept": {s: by_split[s]["records_kept"] for s in by_split},
            "images_without_valid_box": {s: by_split[s]["records_without_valid_box"] for s in by_split},
            "dropped_records_by_reason": {s: {"image_missing_in_zip": by_split[s]["image_missing_in_zip"],
                                              "excluded_weather": by_split[s]["excluded_weather"],
                                              "excluded_weather_by_value": by_split[s]["excluded_weather_by_value"]}
                                          for s in by_split},
            "images_in_zip_without_record": {s: by_split[s]["images_in_zip_without_record"] for s in by_split},
            "dropped_boxes_by_reason": dict(drops),
            "dropped_categories": dict(sorted(cats.items())),
        },
        "acdc": [r for r in parse_reports if str(r["split"]).startswith("acdc")],
        "audits": audits,
    }
