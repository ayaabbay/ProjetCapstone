"""Paired SyRIP inference and fixed-prediction provenance-group bootstrap."""

from collections import defaultdict
from contextlib import redirect_stdout
from io import StringIO
import math

import numpy as np

from .syrip_augmentation import photometric
from .syrip_finetuning import COCO17
from .syrip_pose_metrics import evaluate, match_detections


class SimulatedLight:
    """Use identical corruption on the same ordered validation frames for all models."""

    def __init__(self, model, factors, seed):
        self.model = model
        self.factors = factors
        self.rng = np.random.default_rng(seed)

    @property
    def predictor(self):
        return self.model.predictor

    @predictor.setter
    def predictor(self, value):
        self.model.predictor = value

    def predict(self, frame, **kwargs):
        image = frame.astype(np.float32) / 255
        degraded = np.rint(photometric(image, self.factors, self.rng) * 255).astype(np.uint8)
        return self.model.predict(degraded, **kwargs)


def measured_evaluation(model, validation, cfg, guard):
    joints = defaultdict(list)
    packets = []

    def observe(row, box, points, detections):
        packets.append({"sample_id": row["sample_id"], "group": row["group_id"],
                        "width": int(row["width"]), "height": int(row["height"]),
                        "box": box, "points": points.tolist(), "detections": detections})
        _, matched = match_detections(box, detections, cfg["evaluation"])
        distances = np.linalg.norm(np.asarray(matched["points"])[:, :2] - points[:, :2], axis=1) if matched else None
        limit = cfg["evaluation"]["pck_threshold"] * math.sqrt(box[2] * box[3])
        for i, name in enumerate(COCO17):
            if points[i, 2] > 0:
                joints[name].append((float(distances[i]), bool(distances[i] <= limit)) if matched else (None, False))

    scores = evaluate(model, validation.rows, cfg, guard=guard, observe=observe)
    for detail, packet in zip(scores["images"], packets, strict=True):
        packet["pck_counts"] = [detail["labeled"]["within_pck"], detail["labeled"]["eligible"]]
    scores["joints"] = {}
    for name in COCO17:
        items = joints[name]
        distances = [d for d, _ in items if d is not None]
        scores["joints"][name] = {"annotated": len(items), "matched": len(distances),
                                  "mean_px": float(np.mean(distances)) if distances else None,
                                  "pck": sum(hit for _, hit in items) / len(items) if items else None}
    return scores, packets


def coco_records(packets):
    truth = {"info": {}, "images": [], "annotations": [],
             "categories": [{"id": 1, "name": "person", "keypoints": list(COCO17), "skeleton": []}]}
    predictions = []
    for i, packet in enumerate(packets, 1):
        box, points = packet["box"], np.asarray(packet["points"])
        truth["images"].append({"id": i, "width": packet["width"], "height": packet["height"]})
        truth["annotations"].append({"id": i, "image_id": i, "category_id": 1, "bbox": box,
                                     "area": box[2] * box[3], "iscrowd": 0,
                                     "num_keypoints": int((points[:, 2] > 0).sum()),
                                     "keypoints": points.ravel().tolist()})
        for item in packet["detections"]:
            left, top, right, bottom = item["xyxy"]
            predictions.append({"image_id": i, "category_id": 1, "score": item["score"],
                                "bbox": [left, top, right - left, bottom - top],
                                "keypoints": np.asarray(item["points"]).ravel().tolist()})
    return truth, predictions


def keypoint_matches(packets):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    gt = COCO()
    gt.dataset, detections = coco_records(packets)
    with redirect_stdout(StringIO()):
        gt.createIndex()
        if not detections:
            return [None] * len(packets)
        evaluator = COCOeval(gt, gt.loadRes(detections), "keypoints")
        evaluator.params.areaRng = evaluator.params.areaRng[:1]
        evaluator.params.areaRngLbl = evaluator.params.areaRngLbl[:1]
        evaluator.evaluate()
    return evaluator.evalImgs


def cached_ap(matched, indexes):
    """COCO AP over all areas, from per-image OKS matches including maxDets."""
    images = [matched[i] for i in indexes if matched[i] is not None]
    if not images:
        return 0.
    scores = np.concatenate([d["dtScores"] for d in images])
    positives = sum(np.count_nonzero(~np.asarray(d["gtIgnore"], dtype=bool)) for d in images)
    if not len(scores) or not positives:
        return 0.
    order = np.argsort(-scores, kind="stable")
    hits = np.concatenate([d["dtMatches"] > 0 for d in images], axis=1)[:, order]
    ignored = np.concatenate([d["dtIgnore"] for d in images], axis=1)[:, order]
    tp = np.cumsum(hits & ~ignored, axis=1)
    fp = np.cumsum(~hits & ~ignored, axis=1)
    recall = tp / positives
    precision = np.maximum.accumulate((tp / (tp + fp + np.spacing(1)))[:, ::-1], axis=1)[:, ::-1]
    thresholds = np.linspace(0, 1, 101)
    values = np.zeros((len(tp), len(thresholds)))
    for j, threshold_recall in enumerate(recall):
        positions = np.searchsorted(threshold_recall, thresholds)
        valid = positions < len(threshold_recall)
        values[j, valid] = precision[j, positions[valid]]
    return float(values.mean())


def paired_bootstrap(pairs, *, seed, replicates, guard):
    """Resample the same groups for each model and seed, then average seed deltas."""
    first = pairs[0][0]
    identity = [(row["sample_id"], row["group"]) for row in first]
    groups = defaultdict(list)
    for i, (_, group) in enumerate(identity):
        groups[group].append(i)
    grouped_indexes = list(groups.values())
    matched = []
    for candidate, baseline in pairs:
        for packet in (candidate, baseline):
            if [(r["sample_id"], r["group"]) for r in packet] != identity:
                raise ValueError("Group bootstrap requires identical ordered validation cohorts")
        matched.append((keypoint_matches(candidate), keypoint_matches(baseline),
                        np.array([r["pck_counts"] for r in candidate]), np.array([r["pck_counts"] for r in baseline])))

    def deltas(indexes):
        values = []
        for ca, ba, cp, bp in matched:
            ch, cn = cp[indexes].sum(axis=0)
            bh, bn = bp[indexes].sum(axis=0)
            values.append((cached_ap(ca, indexes) - cached_ap(ba, indexes), ch / cn - bh / bn))
        return np.mean(values, axis=0)

    rng = np.random.default_rng(seed)
    results = []
    for i in range(replicates):
        if i % 50 == 0:
            guard()
        draws = rng.integers(len(groups), size=len(groups))
        indexes = sorted(j for g in draws for j in grouped_indexes[g])
        results.append(deltas(indexes))
    point = deltas(list(range(len(identity))))
    interval = np.quantile(results, [0.025, 0.975], axis=0)
    return {"groups": len(groups), "replicates": replicates, "seed": seed, "paired_seeds": len(pairs),
            **{name: {"delta": float(point[i]), "ci95": interval[:, i].tolist()}
               for i, name in enumerate(("ap_oks", "pck"))}}
