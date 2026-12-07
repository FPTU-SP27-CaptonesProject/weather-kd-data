"""The single detection evaluator used by every repository (teachers, student, experiments).

COCO-style protocol: area range "all", at most ``max_dets`` detections per image
(highest scores across classes), greedy score-ordered matching, 101-point
interpolated precision, IoU thresholds 0.50:0.05:0.95.  Classes without any
ground truth in the evaluated subset are excluded from the mean (as in COCO).

``class_ids`` restricts evaluation to a subset (ACDC-fog uses the 8 compatible
classes listed in the release ``class_map.json``); predictions of other classes
are dropped for that evaluation.
"""
from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np

IOU_THRESHOLDS = np.round(np.arange(0.5, 0.951, 0.05), 2)
RECALL_POINTS = np.linspace(0.0, 1.0, 101)


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64).reshape(-1, 4)
    b = np.asarray(b, dtype=np.float64).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    area_a = (a[:, 2] - a[:, 0]).clip(0) * (a[:, 3] - a[:, 1]).clip(0)
    area_b = (b[:, 2] - b[:, 0]).clip(0) * (b[:, 3] - b[:, 1]).clip(0)
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    wh = (rb - lt).clip(0)
    inter = wh[..., 0] * wh[..., 1]
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0)


def _greedy_match(iou: np.ndarray, thr: float) -> np.ndarray:
    """iou: (D sorted by score desc, G). Returns bool tp flags (D,)."""
    d, g = iou.shape
    tp = np.zeros(d, dtype=bool)
    if g == 0:
        return tp
    taken = np.zeros(g, dtype=bool)
    for i in range(d):
        row = np.where(taken, -1.0, iou[i])
        j = int(row.argmax())
        if row[j] >= thr:
            taken[j] = True
            tp[i] = True
    return tp


def _ap_101(tp: np.ndarray, scores: np.ndarray, n_gt: int) -> float:
    if n_gt == 0:
        return float("nan")
    if len(scores) == 0:
        return 0.0
    order = np.argsort(-scores, kind="mergesort")
    tp = tp[order]
    tps = np.cumsum(tp)
    fps = np.cumsum(~tp)
    recall = tps / n_gt
    precision = tps / np.maximum(tps + fps, np.finfo(np.float64).eps)
    # precision envelope
    precision = np.maximum.accumulate(precision[::-1])[::-1]
    idx = np.searchsorted(recall, RECALL_POINTS, side="left")
    q = np.where(idx < len(precision), precision[np.minimum(idx, len(precision) - 1)], 0.0)
    return float(q.mean())


def _as_arrays(item: dict, keys=("boxes", "labels", "scores")):
    out = {}
    for k in keys:
        if k in item:
            arr = np.asarray(item[k])
            out[k] = arr.reshape(-1, 4) if k == "boxes" else arr.reshape(-1)
    return out


def evaluate_detections(
    gts: Sequence[dict],
    preds: Sequence[dict],
    num_classes: int,
    class_ids: Iterable[int] | None = None,
    iou_thresholds: np.ndarray = IOU_THRESHOLDS,
    max_dets: int = 100,
    pr_score_threshold: float = 0.25,
    pr_iou: float = 0.5,
    class_names: Sequence[str] | None = None,
) -> dict:
    """Evaluate aligned lists of ground truths and predictions.

    gts[i]   = {"boxes": (G,4) xyxy, "labels": (G,)}
    preds[i] = {"boxes": (D,4) xyxy, "labels": (D,), "scores": (D,)}
    """
    if len(gts) != len(preds):
        raise ValueError(f"{len(gts)} ground truths vs {len(preds)} predictions")
    cls_list = sorted(set(class_ids)) if class_ids is not None else list(range(num_classes))
    cls_set = set(cls_list)
    n_thr = len(iou_thresholds)
    per_cls_tp: dict[int, list[np.ndarray]] = {c: [] for c in cls_list}
    per_cls_scores: dict[int, list[np.ndarray]] = {c: [] for c in cls_list}
    n_gt = {c: 0 for c in cls_list}
    op_tp = {c: 0 for c in cls_list}
    op_fp = {c: 0 for c in cls_list}

    for gt, pr in zip(gts, preds):
        g = _as_arrays(gt, ("boxes", "labels"))
        p = _as_arrays(pr)
        g_boxes, g_labels = g.get("boxes", np.zeros((0, 4))), g.get("labels", np.zeros(0, int)).astype(int)
        p_boxes = p.get("boxes", np.zeros((0, 4)))
        p_labels = p.get("labels", np.zeros(0, int)).astype(int)
        p_scores = p.get("scores", np.zeros(0)).astype(np.float64)
        keep = np.isin(p_labels, list(cls_set))
        p_boxes, p_labels, p_scores = p_boxes[keep], p_labels[keep], p_scores[keep]
        if len(p_scores) > max_dets:
            top = np.argsort(-p_scores, kind="mergesort")[:max_dets]
            p_boxes, p_labels, p_scores = p_boxes[top], p_labels[top], p_scores[top]
        for c in np.unique(np.concatenate([g_labels, p_labels])).astype(int):
            if c not in cls_set:
                continue
            gb = g_boxes[g_labels == c]
            sel = p_labels == c
            db, ds = p_boxes[sel], p_scores[sel]
            order = np.argsort(-ds, kind="mergesort")
            db, ds = db[order], ds[order]
            n_gt[c] += len(gb)
            iou = box_iou(db, gb)
            tps = np.stack([_greedy_match(iou, t) for t in iou_thresholds]) if len(db) else np.zeros((n_thr, 0), bool)
            per_cls_tp[c].append(tps)
            per_cls_scores[c].append(ds)
            # operating point (score >= thr, IoU >= pr_iou)
            op = ds >= pr_score_threshold
            if op.any():
                tp_op = _greedy_match(iou[op], pr_iou)
                op_tp[c] += int(tp_op.sum())
                op_fp[c] += int((~tp_op).sum())

    ap = np.full((len(cls_list), n_thr), np.nan)
    recall_max = np.full(len(cls_list), np.nan)
    i50 = int(np.argmin(np.abs(iou_thresholds - 0.5)))
    for k, c in enumerate(cls_list):
        if n_gt[c] == 0:
            continue
        tps = np.concatenate(per_cls_tp[c], axis=1) if per_cls_tp[c] else np.zeros((n_thr, 0), bool)
        sc = np.concatenate(per_cls_scores[c]) if per_cls_scores[c] else np.zeros(0)
        for t in range(n_thr):
            ap[k, t] = _ap_101(tps[t], sc, n_gt[c])
        recall_max[k] = tps[i50].sum() / n_gt[c] if tps.shape[1] else 0.0

    valid = ~np.isnan(ap[:, 0])
    total_gt = sum(n_gt.values())
    tp_sum, fp_sum = sum(op_tp.values()), sum(op_fp.values())
    names = list(class_names) if class_names is not None else [str(c) for c in range(num_classes)]
    per_class = {}
    for k, c in enumerate(cls_list):
        per_class[names[c]] = {
            "n_gt": n_gt[c],
            "AP50": None if np.isnan(ap[k, i50]) else float(ap[k, i50]),
            "AP50_95": None if np.isnan(ap[k, 0]) else float(np.nanmean(ap[k])),
            "recall_op": (op_tp[c] / n_gt[c]) if n_gt[c] else None,
        }
    return {
        "n_images": len(gts),
        "n_gt": total_gt,
        "n_classes_evaluated": int(valid.sum()),
        "mAP50": float(np.nanmean(ap[valid, i50])) if valid.any() else float("nan"),
        "mAP50_95": float(np.nanmean(ap[valid])) if valid.any() else float("nan"),
        "precision": tp_sum / (tp_sum + fp_sum) if (tp_sum + fp_sum) else 0.0,
        "recall": tp_sum / total_gt if total_gt else float("nan"),
        "recall_maxdets": float(np.nanmean(recall_max[valid])) if valid.any() else float("nan"),
        "pr_score_threshold": pr_score_threshold,
        "per_class": per_class,
    }


def evaluate_grouped(
    rows: Sequence[dict],
    preds_by_id: dict[str, dict],
    num_classes: int,
    group_key: str | None = "weather",
    class_names: Sequence[str] | None = None,
    **kw,
) -> dict[str, dict]:
    """Evaluate a manifest overall and per value of ``group_key`` (e.g. weather tag).

    Rows with ``eval_class_ids`` (ACDC) are evaluated on that class subset.
    """
    def run(subset: list[dict]) -> dict:
        cls_ids = subset[0].get("eval_class_ids") if subset else None
        gts = [{"boxes": r["boxes"], "labels": r["labels"]} for r in subset]
        prs = [preds_by_id.get(r["sample_id"], {"boxes": [], "labels": [], "scores": []}) for r in subset]
        return evaluate_detections(gts, prs, num_classes, class_ids=cls_ids, class_names=class_names, **kw)

    out = {"all": run(list(rows))}
    if group_key:
        groups: dict[str, list[dict]] = {}
        for r in rows:
            groups.setdefault(str(r.get(group_key)), []).append(r)
        if len(groups) > 1:
            for g, subset in sorted(groups.items()):
                out[f"{group_key}={g}"] = run(subset)
    return out


def flatten_metrics(m: dict) -> dict:
    """Scalar view of an evaluate_detections() result (for CSV rows)."""
    keys = ["n_images", "n_gt", "mAP50", "mAP50_95", "precision", "recall", "recall_maxdets"]
    return {k: m.get(k) for k in keys}
