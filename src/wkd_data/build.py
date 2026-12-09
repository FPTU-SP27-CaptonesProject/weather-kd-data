"""Build a frozen, self-contained data-v4 release (protocol weather-kd-protocol-v4).

Reads the raw repository (read-only; ``bdd100k_images_100k.zip`` and the two BDD image-label JSON files, plus
the ACDC fog files only when the optional ``acdc_fog_test`` is enabled) and writes ``releases/<name>/`` into the
processed-data mirror (``output.path``), which ``upload_release.py`` pushes to the processed repository.
"""
from __future__ import annotations

import collections
import logging
import random
from pathlib import Path

from .audit import (
    class_table,
    count_table,
    data_v4_report,
    write_audit_report,
    write_csv,
)
from .card import render_card, render_repo_readme
from .config import config_sha256
from .constants import (
    ACDC_CATEGORY_ALIASES,
    BDD_CATEGORY_ALIASES,
    CLASS_MAP_VERSION,
    CLASSES,
    CONDITION_MULTIHOT,
    CONTROLLED_WEATHER_TAGS,
    FOG_RESULT,
    MANIFEST_SCHEMA_VERSION,
    OPTIONAL_RAW_FILE_KEYS,
    POOL_BRANCH,
    POOL_CONDITION,
    PREPROCESSING,
    PROTOCOL_VERSION,
    RAW_FILE_KEYS,
    TEACHER_MANIFEST_PREFIX,
    TEACHER_POOLS,
    TEACHERS,
    WEATHER_LABELS,
    WEATHER_PROTOCOL,
)
from .depth import make_depth_backend, make_sky_backend
from .hub import DataRepo, make_zip_ref, open_raw_repo, parse_ref
from .manifests import build_manifests
from .release import build_release, input_artifact, write_release
from .schema import JSON_SCHEMA, validate_row
from .sources import ParseStats, bdd_member_index, parse_acdc_coco, parse_bdd_labels
from .splits import (
    DEFAULT_PARTITION_RULES,
    assign_source_partition,
    assign_splits,
    check_no_leakage,
    check_source_partition_disjoint,
    source_overlap_audit,
    synthetic_parent_audit,
    write_source_partition,
    write_split_assignment,
)
from .synth import SynthesisPolicyError, Synthesizer, result_condition, select_sources
from .utils import sha256_file, write_json, write_jsonl

LOG = logging.getLogger("wkd.build")
EVAL_MANIFESTS_WITH_COCO = ["student_val", "bdd_test", "bdd_real_fog_test", "acdc_fog_test", "synthetic_rain_fog_test",
                            "synthetic_snow_fog_test", "undefined_weather_ood_test"]


class RawFileError(FileNotFoundError):
    """A required raw input file is missing (or the raw-file contract is wrong)."""


def class_map_dict() -> dict:
    return {
        "version": CLASS_MAP_VERSION,
        "classes": CLASSES,
        "bdd_category_aliases": BDD_CATEGORY_ALIASES,
        "acdc_category_aliases": ACDC_CATEGORY_ALIASES,
        "weather_labels": WEATHER_LABELS,
        "weather_protocol": WEATHER_PROTOCOL,
        "condition_multihot": CONDITION_MULTIHOT,
        "fog_result": FOG_RESULT,
        "teachers": TEACHERS,
        "teacher_manifests": TEACHER_MANIFEST_PREFIX,
        "teacher_pools": {k: sorted(v) for k, v in TEACHER_POOLS.items()},
        "pools": {p: {"condition": POOL_CONDITION[p], "branch": POOL_BRANCH[p]} for p in POOL_CONDITION},
        "label_format": "yolo: one 'class cx cy w h' line per box, normalised by image width/height",
    }


def to_coco(rows: list[dict]) -> dict:
    images, anns = [], []
    aid = 1
    for i, r in enumerate(rows, start=1):
        images.append({"id": i, "file_name": r["image_path"], "width": r["width"], "height": r["height"],
                       "sample_id": r["sample_id"], "weather": r["weather"]})
        for b, lab in zip(r["boxes"], r["labels"]):
            x1, y1, x2, y2 = b
            anns.append({"id": aid, "image_id": i, "category_id": lab, "bbox": [x1, y1, x2 - x1, y2 - y1],
                         "area": (x2 - x1) * (y2 - y1), "iscrowd": 0})
            aid += 1
    return {"images": images, "annotations": anns,
            "categories": [{"id": i, "name": c} for i, c in enumerate(CLASSES)]}


def yolo_lines(boxes: list, labels: list, width: int, height: int) -> str:
    """Detection labels in the Ultralytics/YOLO26 txt format: ``class cx cy w h`` normalised to [0, 1]."""
    out = []
    for (x1, y1, x2, y2), c in zip(boxes, labels):
        out.append(f"{int(c)} {(x1 + x2) / 2 / width:.6f} {(y1 + y2) / 2 / height:.6f} "
                   f"{(x2 - x1) / width:.6f} {(y2 - y1) / height:.6f}")
    return "\n".join(out) + ("\n" if out else "")


def label_path_for(image_path: str, prefix: str) -> str:
    """``<prefix>/images/<sub>/<x>.jpg`` -> ``<prefix>/labels/<sub>/<x>.txt`` (the Ultralytics convention)."""
    head = f"{prefix}/images/"
    if not image_path.startswith(head):
        raise ValueError(f"{image_path} is not an image inside {prefix}/images/")
    return f"{prefix}/labels/" + str(Path(image_path[len(head):]).with_suffix(".txt").as_posix())


def decode_check(repo: DataRepo, rows: list[dict], mode: str, sample_size: int, seed: int, stats: ParseStats) -> set[str]:
    """Decode images and verify their size; returns sample_ids that failed."""
    if mode == "none":
        return set()
    cand = rows if mode == "all" else random.Random(seed).sample(rows, min(sample_size, len(rows)))
    bad = set()
    for r in cand:
        try:
            im = repo.open_image(r["image_path"])
            if im.size != (r["width"], r["height"]):
                stats.inc("decode_size_mismatch")
                bad.add(r["sample_id"])
        except Exception as e:  # noqa: BLE001 - any decode error is a data error
            LOG.warning("cannot decode %s: %s", r["sample_id"], e)
            stats.inc("decode_failed")
            bad.add(r["sample_id"])
    stats.inc("decode_checked", len(cand))
    return bad


def original_image_dir(r: dict) -> str:
    """Folder of a copied original, relative to ``images/`` (plan 3.7)."""
    if r["source_dataset"] == "acdc":
        return "acdc_original/fog"
    if r["split"] == "test":
        return "bdd_original/" + ("undefined_ood_test" if r["weather_protocol"] == "undefined" else "test")
    return f"bdd_original/{r['source_partition']}"


def acdc_enabled(cfg: dict) -> bool:
    return bool((cfg.get("acdc_fog_test") or {}).get("enabled", False))


def check_raw_files(cfg: dict, repo: DataRepo) -> dict[str, str]:
    """The raw-file contract of data-v4: the image zip and the two BDD image-label JSON files are required; the
    ACDC files are read only when ``acdc_fog_test.enabled`` (an optional, evaluation-only input)."""
    files = cfg.get("raw_files") or {}
    extra = sorted(set(files) - set(RAW_FILE_KEYS) - set(OPTIONAL_RAW_FILE_KEYS))
    if extra:
        raise RawFileError(f"raw_files has unsupported keys {extra}: data-v4 reads {RAW_FILE_KEYS} "
                           f"(+ optional {OPTIONAL_RAW_FILE_KEYS}); BDD metadata and boxes come from the BDD JSON files")
    missing_keys = [k for k in RAW_FILE_KEYS if not files.get(k)]
    if missing_keys:
        raise RawFileError(f"raw_files is missing {missing_keys}")
    needed = list(RAW_FILE_KEYS)
    if acdc_enabled(cfg):
        miss = [k for k in OPTIONAL_RAW_FILE_KEYS if not files.get(k)]
        if miss:
            raise RawFileError(f"acdc_fog_test is enabled but raw_files is missing {miss}")
        needed += OPTIONAL_RAW_FILE_KEYS
    absent = [files[k] for k in needed if not repo.exists(files[k])]
    if absent:
        where = repo.local_dir or f"{repo.repo_id}@{repo.revision}"
        raise RawFileError(f"required raw file(s) {absent} not found in {where}; this build needs "
                           f"{[files[k] for k in needed]}")
    return {k: files[k] for k in needed}


def parse_raw(cfg: dict, repo: DataRepo, stats: ParseStats) -> tuple[list[dict], list[dict]]:
    """Parse both BDD image-label JSON files (metadata + boxes).  Returns (rows, parse_reports)."""
    files = check_raw_files(cfg, repo)
    min_side = float(cfg["filters"]["min_box_side_px"])
    rows: list[dict] = []
    reports = []
    namelist = repo.zip_namelist(files["bdd_images_zip"])
    for osplit in ("train", "val"):
        idx = bdd_member_index(namelist, osplit)
        if not idx:
            raise RawFileError(f"no 100k/{osplit}/*.jpg member in {files['bdd_images_zip']}")
        labels_file = files[f"bdd_labels_{osplit}"]
        with open(repo.file_path(labels_file), "rb") as fp:
            parsed, rep = parse_bdd_labels(fp, osplit, idx, files["bdd_images_zip"], labels_file, min_side, stats)
        rows.extend(parsed)
        reports.append(rep)
    if acdc_enabled(cfg):
        acfg = cfg["acdc_fog_test"]
        img_zip = files["acdc_images_zip"]
        names = [n for n in repo.zip_namelist(img_zip) if "/fog/" in f"/{n}" and n.lower().endswith((".png", ".jpg"))]
        index = {n.rsplit("/", 1)[-1]: n for n in names}
        import json

        ann_zip = files["acdc_annotations_zip"]
        # Only the labelled fog GT files (train + val = 500 images).  The zip also ships
        # fog/instancesonly_fog_test_image_info.json: 500 test images WITHOUT annotations, which must never
        # become evaluation rows (every prediction on them would count as a false positive).
        members = acfg.get("annotation_members") or sorted(
            n for n in repo.zip_namelist(ann_zip) if "/fog/" in f"/{n}" and n.endswith("_gt_detection.json"))
        for member in members:
            coco = json.loads(repo.read_bytes(make_zip_ref(ann_zip, member)))
            parsed, rep = parse_acdc_coco(coco, index, img_zip, f"{ann_zip}:{member}", min_side, stats)
            rows.extend(parsed)
            reports.append({"split": f"acdc:{member}", **rep})
    dup = [k for k, v in collections.Counter(r["sample_id"] for r in rows).items() if v > 1]
    if dup:
        raise RuntimeError(f"duplicate sample ids across BDD splits: {dup[:5]}")
    return rows, reports


def synthesis_jobs(rows: list[dict], cfg: dict, salt: str) -> list[tuple[dict, str, bool]]:
    """Offline fog jobs.  Allowed: ``kind: fog`` on benign (-> fog), rain (-> rain+fog) or snow (-> snow+fog)
    sources.  Train/val entries must name role pools; a teacher pool may only be ``clear_fog_teacher_source``
    (teachers never receive mixed weather).  A source is synthesised at most once."""
    jobs, owner = [], {}
    for name, kcfg in cfg["synthesis"].items():
        if not kcfg.get("enabled", True):
            continue
        kind = kcfg.get("kind", "fog")
        if kind != "fog":
            raise SynthesisPolicyError(f"synthesis.{name}: kind {kind!r} is not allowed (offline fog is the only "
                                       "weather transformation; mixed conditions come from fogging rain/snow sources)")
        partitions = set(kcfg.get("partitions") or [])
        for p in partitions:
            if p not in POOL_CONDITION:
                raise SynthesisPolicyError(f"synthesis.{name}: unknown pool {p!r}")
            if POOL_BRANCH[p] == "teacher" and p != "clear_fog_teacher_source":
                raise SynthesisPolicyError(f"synthesis.{name}: pool {p} is a teacher pool; only "
                                           "clear_fog_teacher_source may be fogged for a teacher")
            if POOL_CONDITION[p] not in FOG_RESULT:
                raise SynthesisPolicyError(f"synthesis.{name}: {p} ({POOL_CONDITION[p]}) cannot be fogged")
        bad_w = [w for w in kcfg.get("source_weather") or [] if WEATHER_PROTOCOL.get(w) not in FOG_RESULT]
        if bad_w:
            raise SynthesisPolicyError(f"synthesis.{name}: cannot fog {bad_w} sources")
        ablation_splits = set(kcfg.get("fog_ablation_splits") or [])
        for split in kcfg.get("splits", ["train", "val", "test"]):
            if split != "test" and not partitions:
                raise SynthesisPolicyError(f"synthesis.{name}: train/val synthesis must name its role pools")
            srcs = select_sources(rows, kcfg, split, salt + name)
            for r in srcs:
                result_condition(r)
                prev = owner.setdefault(r["source_image_id"], name)
                if prev != name:
                    raise SynthesisPolicyError(f"source {r['source_image_id']} selected by synthesis.{prev} and .{name}")
            LOG.info("synthesis %s/%s: %d source images", name, split, len(srcs))
            jobs += [(r, kind, split in ablation_splits) for r in srcs]
    return jobs


def copy_originals(repo: DataRepo, rows: list[dict], release_dir: Path, prefix: str, stats: ParseStats) -> None:
    """Copy every used original image into the release and point its row at the copy."""
    from PIL import Image

    for r in rows:
        ref = r["image_path"]
        if not ref.startswith("zip:"):
            continue
        _, member = parse_ref(ref)
        stem = r["sample_id"].split("_", 1)[1]
        rel = f"images/{original_image_dir(r)}/{stem}{Path(member).suffix}"
        dst = release_dir / rel
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_suffix(dst.suffix + ".tmp")
            tmp.write_bytes(repo.read_bytes(ref))
            with Image.open(tmp) as im:
                if im.size != (r["width"], r["height"]):
                    raise ValueError(f"{r['sample_id']}: image {im.size} != {(r['width'], r['height'])}")
            tmp.replace(dst)
            stats.inc("images_copied")
        r["provenance"]["source_image_ref"] = ref
        r["image_path"] = f"{prefix}/{rel}"


def write_labels(rows: list[dict], release_dir: Path, prefix: str) -> int:
    """Write one YOLO txt label per distinct image and set ``label_path`` on every row."""
    written: dict[str, tuple] = {}
    for r in rows:
        lp = label_path_for(r["image_path"], prefix)
        r["label_path"] = lp
        key = (tuple(map(tuple, r["boxes"])), tuple(r["labels"]))
        prev = written.get(lp)
        if prev is not None:
            if prev != key:
                raise ValueError(f"{r['sample_id']}: two rows share {lp} with different boxes")
            continue
        dst = release_dir / lp[len(prefix) + 1:]
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(yolo_lines(r["boxes"], r["labels"], r["width"], r["height"]), encoding="utf-8")
        written[lp] = key
    return len(written)


def provenance_records(rows: list[dict]) -> list[dict]:
    """One record per distinct image of the release (originals, depth fog, RandomFog)."""
    out: dict[str, dict] = {}
    for r in rows:
        if r.get("asset_type") == "ablation_control" or r["image_path"] in out:
            continue
        rec = {"image_id": r["image_id"], "asset_id": r["asset_id"], "source_id": r["source_id"],
               "parent_source_id": r["parent_source_id"], "source_dataset": r["source_dataset"],
               "asset_type": r["asset_type"], "synthetic_method": r["synthetic_method"], "split": r["split"],
               "role_branch": r["role_branch"], "weather": r["weather"], "weather_original": r["weather_original"],
               "weather_protocol": r["weather_protocol"], "weather_multihot": r["weather_multihot"],
               "source_partition": r["source_partition"], "image_path": r["image_path"],
               "label_path": r["label_path"],
               "raw_image_ref": r["provenance"].get("source_image_ref") or r["provenance"].get("source_image_path"),
               "raw_labels_file": r["provenance"].get("labels_file")}
        if r["is_synthetic"]:
            rec.update({k: r.get(k) for k in ("fog_variant", "recipe_version", "recipe_name", "seed", "visibility_m",
                                              "beta", "atmospheric_light_rgb", "atmospheric_light_method",
                                              "depth_model_name", "depth_model_revision", "depth_path",
                                              "paired_depth_sample_id")})
        out[r["image_path"]] = rec
    return sorted(out.values(), key=lambda x: x["image_id"])


def build(cfg: dict) -> Path | None:
    seed = int(cfg["seed"])
    rel_name = cfg["release"]["name"]
    prefix = f"releases/{rel_name}"
    out_root = Path(cfg["output"]["path"])
    release_dir = out_root / prefix
    cfg.setdefault("work_dir", str(out_root / "_work" / rel_name))
    dry = cfg.get("dry_run", False)
    dcfg = cfg["data"]
    if dcfg.get("repo_id") and dcfg.get("repo_id") == cfg["output"].get("repo_id"):
        raise ValueError("the processed release must be written to a different repo than the raw input")
    repo = open_raw_repo(dcfg)
    raw_rev = repo.resolved_revision()
    salt = cfg["splits"]["salt"]

    # 1-2. parse both BDD image-label JSON files (metadata + boxes), validate images
    stats = ParseStats()
    rows, parse_reports = parse_raw(cfg, repo, stats)
    vcfg = cfg.get("validation", {})
    bad = decode_check(repo, rows, vcfg.get("decode_images", "sample"), int(vcfg.get("decode_sample_size", 2000)), seed, stats)
    if bad:
        LOG.warning("dropping %d undecodable images", len(bad))
        rows = [r for r in rows if r["sample_id"] not in bad]

    # 3. splits + strict role partition, frozen before depth inference and synthesis
    bdd = [r for r in rows if r["source_dataset"] == "bdd100k"]
    assign_splits(bdd, float(cfg["splits"]["val_fraction"]), salt)
    pcfg = cfg.get("source_partition", {})
    rules = pcfg.get("rules") or DEFAULT_PARTITION_RULES
    part_salt = pcfg.get("salt", salt + "-partition")
    assign_source_partition(bdd, rules, part_salt)
    errs = check_no_leakage(rows) + check_source_partition_disjoint(rows)
    if errs:
        raise RuntimeError("split leakage: " + "; ".join(errs[:5]))
    undefined_counts = dict(collections.Counter(r["split"] for r in rows if r["weather_protocol"] == "undefined"))
    LOG.info("Parsed %d real rows; split counts %s; source partition %s", len(rows),
             dict(collections.Counter(r["split"] for r in rows)),
             dict(collections.Counter(r["source_partition"] for r in rows)))

    # 4. synthesis sources (offline fog; mixed conditions from student rain/snow and locked-test sources only)
    jobs = synthesis_jobs(rows, cfg, salt)
    for r, _, _ in jobs:
        r["is_synthesis_source"] = True
    if dry:
        LOG.info("[dry-run] %d real rows, %d synthesis jobs; nothing written", len(rows), len(jobs))
        return None

    split_sha = write_split_assignment(rows, release_dir / "splits" / "split_assignment.csv")
    part_sha = write_source_partition(rows, release_dir / "splits" / "source_partition.csv")
    LOG.info("Splits frozen: split_assignment %s, source_partition %s", split_sha[:12], part_sha[:12])

    # 5. depth + depth fog + RandomFog variants (all offline)
    syn_rows, depth_meta, quality = [], [], []
    synth = None
    depth_backend = sky_backend = None
    if jobs:
        depth_backend = make_depth_backend(cfg["depth"])
        sky_backend = make_sky_backend(cfg["fog"].get("sky"))
        synth = Synthesizer(cfg, repo, release_dir, prefix, seed, depth_backend, sky_backend)
        syn_rows, depth_meta, quality = synth.run(jobs)
    grids = synth.write_grids(release_dir / "reports" / "fog_audit") if synth else []

    # 6. copy every used original (and every fog source) into the release, then derive the final manifests
    first, _ = build_manifests(rows + syn_rows, cfg, salt)
    used_ids = {r["sample_id"] for rs in first.values() for r in rs}
    real_used = [r for r in rows if r["sample_id"] in used_ids or r.get("is_synthesis_source")]
    copy_originals(repo, real_used, release_dir, prefix, stats)
    all_rows = real_used + syn_rows
    manifests, quota = build_manifests(all_rows, cfg, salt)
    manifest_rows = [r for rs in manifests.values() for r in rs]
    n_labels = write_labels(all_rows + manifest_rows, release_dir, prefix)
    for r in all_rows:
        r.pop("is_synthesis_source", None)
    for rs in manifests.values():
        for r in rs:
            validate_row(r)
    counts = {}
    for name, mrows in manifests.items():
        counts[name] = write_jsonl(release_dir / "manifests" / f"{name}.jsonl", mrows)
    for name in EVAL_MANIFESTS_WITH_COCO:
        if name in manifests:
            write_json(release_dir / "annotations" / f"{name}.coco.json", to_coco(manifests[name]), indent=None)

    # 7. metadata + reports
    meta_dir = release_dir / "metadata"
    write_json(meta_dir / "class_map.json", class_map_dict())
    write_json(meta_dir / "preprocessing_config.json", PREPROCESSING)
    write_jsonl(meta_dir / "provenance.jsonl", provenance_records(all_rows + manifest_rows))
    write_jsonl(meta_dir / "depth_meta.jsonl", depth_meta)
    write_json(meta_dir / "parse_report.json", parse_reports)
    write_json(meta_dir / "parse_stats.json", stats.as_dict())
    write_json(release_dir / "schema" / "manifest.schema.json", JSON_SCHEMA)
    rep = release_dir / "reports"
    write_csv(rep / "audit_counts.csv", count_table(all_rows))
    write_csv(rep / "audit_class_counts.csv", class_table(all_rows))
    write_csv(rep / "fog_quality.csv", quality)
    write_csv(rep / "manifest_counts.csv", [{"manifest": k, "rows": v} for k, v in sorted(counts.items())])
    overlap = source_overlap_audit(all_rows)
    v4_report = data_v4_report(rows, parse_reports, manifests, overlap, quota,
                               synthetic_parent_audit(all_rows + manifest_rows), release_dir)
    write_json(rep / "data_v4_report.json", v4_report)
    write_json(rep / "teacher_quota.json", quota)
    imbalance = write_audit_report(rep / "audit.md", rows, all_rows, stats.as_dict(), counts, quality,
                                   undefined_counts, v4_report)
    if not v4_report["ok"]:
        raise RuntimeError(f"data-v4 audit failed: {v4_report['failed_audits']}")

    depth_info = {
        "backend": getattr(depth_backend, "name", None),
        "model_id": getattr(depth_backend, "model_id", None),
        "model_revision": str(getattr(depth_backend, "model_revision", None)),
        "sky_backend": getattr(sky_backend, "name", None),
        "sky_model_id": getattr(sky_backend, "model_id", None),
        "sky_model_revision": str(getattr(sky_backend, "model_revision", None)),
    }
    is_fixture = bool(cfg["release"].get("is_fixture", False))
    inputs = [input_artifact(repo.repo_id or f"local:{dcfg.get('local_dir')}", raw_rev, "dataset")]
    if dcfg.get("extracted"):
        inputs[0]["read_from"] = repo.describe()["read_from"]
    if depth_info["model_id"] and depth_info["backend"] == "depth_anything":
        inputs.append(input_artifact(depth_info["model_id"], depth_info["model_revision"], "model"))
    if depth_info["sky_backend"] == "segformer":
        inputs.append(input_artifact(depth_info["sky_model_id"], depth_info["sky_model_revision"], "model"))
    ablation = {v: counts.get(f"student_train_fog_{v}", 0) for v in ("none", "random", "depth")}
    release = build_release(
        artifact_type="data",
        artifact_version=cfg["release"]["version"],
        input_artifacts=inputs,
        config_sha256=config_sha256(cfg),
        seed=seed,
        source_dir=Path(__file__).parent,
        extra={
            "release_name": rel_name,
            "release_path": prefix,
            "protocol": cfg["release"].get("protocol", PROTOCOL_VERSION),
            "protocol_commit": cfg["release"].get("protocol_commit"),
            "raw_repo_id": repo.repo_id,
            "processed_repo_id": cfg["output"].get("repo_id"),
            "raw_files": check_raw_files(cfg, repo),
            "annotation_source": "bdd100k_labels_images_json",
            "acdc_fog_test": "built" if acdc_enabled(cfg) else "not_built (optional ACDC input disabled)",
            "self_contained": True,
            "manifest_schema_version": MANIFEST_SCHEMA_VERSION,
            "preprocessing_version": PREPROCESSING["version"],
            "input_size": PREPROCESSING["input_size"],
            "label_format": "yolo",
            "n_label_files": n_labels,
            "teachers": TEACHERS,
            "teacher_manifests": TEACHER_MANIFEST_PREFIX,
            "teacher_quota": {s: {"mode": q["mode"], "quota": q["quota"], "available_sources": q["available_sources"]}
                              for s, q in quota.items()},
            "split_assignment_sha256": split_sha,
            "source_partition_sha256": part_sha,
            "source_partition": {"rules": rules, "salt": part_salt, "seed": seed,
                                 "pools": {p: {"condition": POOL_CONDITION[p], "branch": POOL_BRANCH[p]}
                                           for p in POOL_CONDITION},
                                 "undefined": "ood_test_only"},
            "mixed_weather": {"conditions": ["rain+fog", "snow+fog"], "branches": ["student", "weathernet", "test"],
                              "teacher": False},
            "depth": depth_info,
            "depth_png_scale_m_per_unit": float(cfg["depth"].get("png_scale_m_per_unit", 0.005)),
            "fog_recipe_version": cfg["fog"]["recipe_version"],
            "fog_recipes": cfg["fog"]["recipes"],
            "random_fog": cfg.get("random_fog", {}),
            "fog_ablation_counts": ablation,
            "weather_labels": WEATHER_LABELS,
            "controlled_weather_tags": CONTROLLED_WEATHER_TAGS,
            "manifest_counts": counts,
            "fog_audit_grids": grids,
            "parse_stats": stats.as_dict(),
            "audit": {k: v for k, v in v4_report.items() if k in ("ok", "audits")},
            "fog_imbalance": imbalance,
            "is_fixture": is_fixture,
        },
        extra_packages=["transformers", "ijson", "matplotlib"],
    )
    card = render_card(cfg, release, counts, imbalance)
    (release_dir / "DATASET_CARD.md").write_text(card, encoding="utf-8")
    release["checksums_sha256"] = write_checksums(release_dir)
    write_release(release_dir / "release.json", release)
    (out_root / "DATASET_CARD.md").write_text(card, encoding="utf-8")
    (out_root / "README.md").write_text(render_repo_readme(release), encoding="utf-8")
    LOG.info("Release %s written to %s", rel_name, release_dir)
    return release_dir


def write_checksums(release_dir: Path) -> str:
    lines = []
    for p in sorted(release_dir.rglob("*")):
        if p.is_file() and p.name not in {"checksums.sha256", "release.json"} and not p.name.endswith(".tmp"):
            lines.append(f"{sha256_file(p)}  {p.relative_to(release_dir).as_posix()}")
    path = release_dir / "checksums.sha256"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return sha256_file(path)
