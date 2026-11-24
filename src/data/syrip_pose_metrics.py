"""Validation of the prepared real SyRIP pilot with COCO area and visibility."""

from collections import defaultdict
from contextlib import redirect_stdout
import io
import math
import time

import numpy as np

from .syrip_finetuning import COCO17, original_label, predict, raw_bgr


def ground_truth(row):
    label = original_label(row)
    width, height = int(row["width"]), int(row["height"])
    cx, cy, w, h = label[1:5] * [width, height, width, height]
    points = label[5:].reshape(17, 3) * [width, height, 1]
    return [float(v) for v in (cx - w / 2, cy - h / 2, w, h)], points


def match_detections(box, detections, cfg):
    """Use the same confidence and IoU rule for coverage and joint errors."""
    x, y, w, h = box
    candidates = [d for d in detections if d["score"] >= cfg["diagnostic_confidence"]]
    matches = []
    for d in candidates:
        a, b, c, e = d["xyxy"]
        intersection = max(0, min(x + w, c) - max(x, a)) * max(0, min(y + h, e) - max(y, b))
        union = w * h + max(0, c - a) * max(0, e - b) - intersection
        if union > 0 and intersection / union >= cfg["match_iou"]:
            matches.append(d)
    return candidates, max(matches, key=lambda d: d["score"], default=None)


def image_diagnostics(box, points, detections, width, height, cfg):
    _, _, w, h = box
    candidates, best = match_detections(box, detections, cfg)
    distances = np.linalg.norm(np.asarray(best["points"])[:, :2] - points[:, :2], axis=1) if best else None
    metrics = {"matched": best is not None, "candidates": len(candidates)}
    for name, mask in (("labeled", points[:, 2] > 0), ("visible", points[:, 2] == 2)):
        error = distances[mask] if distances is not None else np.empty(0)
        metrics[name] = {
            "eligible": int(mask.sum()), "matched_points": len(error),
            "within_pck": int((error <= cfg["pck_threshold"] * math.sqrt(w * h)).sum()),
            "sum_error_px": float(error.sum()),
            "sum_squared_normalized_error": float(np.square(error / max(width, height)).sum()),
        }
    return metrics


def summarize_diagnostics(rows):
    matched = sum(r["matched"] for r in rows)
    result = {"images": len(rows), "matched": matched, "coverage": matched / len(rows),
              "misses": len(rows) - matched, "abstained": sum(r["candidates"] == 0 for r in rows)}
    for subset in ("labeled", "visible"):
        points = [r[subset] for r in rows]
        n = sum(p["eligible"] for p in points)
        k = sum(p["matched_points"] for p in points)
        result[subset] = {
            "eligible_points": n, "matched_points": k,
            "pck_end_to_end": sum(p["within_pck"] for p in points) / n if n else None,
            "mean_error_px_matched": sum(p["sum_error_px"] for p in points) / k if k else None,
            "rmse_letterbox_normalized_matched": (
                math.sqrt(sum(p["sum_squared_normalized_error"] for p in points) / k) if k else None
            ),
        }
    return result


def coco_ap(truth, predictions):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    gt = COCO()
    gt.dataset = truth
    result = {}
    with redirect_stdout(io.StringIO()):
        gt.createIndex()
        for kind in ("bbox", "keypoints"):
            if not predictions:
                result[kind] = {"ap50_95": 0.0, "ap50": 0.0, "ap75": 0.0}
                continue
            dt = gt.loadRes(predictions)
            evaluator = COCOeval(gt, dt, kind)
            evaluator.evaluate()
            evaluator.accumulate()
            evaluator.summarize()
            result[kind] = {name: float(evaluator.stats[i])
                            for i, name in enumerate(("ap50_95", "ap50", "ap75"))}
    return result


def evaluate(model, rows, cfg, *, guard=None, observe=None):
    if not rows:
        raise ValueError("An evaluation cohort must contain images")
    truth = {"info": {}, "images": [], "annotations": [],
             "categories": [{"id": 1, "name": "person", "keypoints": list(COCO17), "skeleton": []}]}
    predictions, details = [], []
    grouped = defaultdict(list)
    latencies = []
    for image_id, row in enumerate(rows, 1):
        if guard is not None:
            guard()
        image = raw_bgr(row)
        height, width = image.shape[:2]
        box, points = ground_truth(row)
        truth["images"].append({"id": image_id, "width": width, "height": height})
        truth["annotations"].append({
            "id": image_id, "image_id": image_id, "category_id": 1, "bbox": box,
            "area": box[2] * box[3], "iscrowd": 0, "keypoints": points.ravel().tolist(),
            "num_keypoints": int((points[:, 2] > 0).sum()),
        })
        start = time.monotonic()
        _, detections = predict(model, image, cfg)
        latencies.append(time.monotonic() - start)
        if observe is not None:
            observe(row, box, points, detections)
        for d in detections:
            l, t, r, b = d["xyxy"]
            predictions.append({
                "image_id": image_id, "category_id": 1, "score": d["score"], "bbox": [l, t, r - l, b - t],
                "keypoints": np.asarray(d["points"]).ravel().tolist(),
            })
        stats = image_diagnostics(box, points, detections, width, height, cfg["evaluation"])
        grouped[row["group_id"]].append(stats)
        details.append({"sample_id": row["sample_id"], "group_id": row["group_id"], **stats})
    return {"coco_ap": coco_ap(truth, predictions), "diagnostics": summarize_diagnostics(details),
            "by_group": {group: summarize_diagnostics(items) for group, items in sorted(grouped.items())},
            "images": details, "latency_ms": {
                "first": 1000 * latencies[0],
                "p50_after_first": float(1000 * np.median(latencies[1:])) if len(latencies) > 1 else None,
                "p95_after_first": float(1000 * np.percentile(latencies[1:], 95)) if len(latencies) > 1 else None,
            }}
