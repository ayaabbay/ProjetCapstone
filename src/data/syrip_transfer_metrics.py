"""Pose localization on complete real SyRIP images with one annotated infant."""

from collections import defaultdict

import numpy as np
from pycocotools.cocoeval import Params
from scipy.stats import rankdata

from .syrip_comparison import cached_ap
from .syrip_finetuning import COCO17
from .mini_rgbd_loader import COCO_BODY_MAPPING

SUBSETS = {"all_17": range(17), "body_12": sorted(COCO_BODY_MAPPING), "face_5": range(5)}
COCO = Params("keypoints")
PCK_ALPHAS = (.05, .1, .2)
TORSO_ALPHAS = (.1, .2)
PIXELS = (5, 10, 20, 40)


def reference_geometry(xy, visibility, box):
    annotated = visibility > 0
    torso = None
    if annotated[[5, 6, 11, 12]].all():
        length = float(np.linalg.norm(xy[[5, 6]].mean(0) - xy[[11, 12]].mean(0)))
        if length > 0:
            torso = length
    return float(np.sqrt(box[2] * box[3])), torso


def packet(sample_id, group, xy, visibility, box, wh, predicted, joint_scores=None):
    """Use the annotated box solely as a reference scale, never as an input or detection."""
    xy, visibility, wh = np.asarray(xy), np.asarray(visibility), np.asarray(wh)
    area_scale, torso = reference_geometry(xy, visibility, box)
    known = visibility > 0
    distance = np.full(17, np.inf)
    outside = np.zeros(17, dtype=bool)
    if predicted is not None:
        predicted = np.asarray(predicted)
        inside = np.isfinite(predicted).all(axis=1) & ((predicted >= 0) & (predicted < wh)).all(axis=1)
        covered = inside & known
        distance[covered] = np.linalg.norm(predicted[covered] - xy[covered], axis=1)
        top_left = np.asarray(box[:2])
        outside = inside & ((predicted < top_left) | (predicted > top_left + np.asarray(box[2:]))).any(1)
    oks_points = np.exp(-distance ** 2 / (2 * (2 * COCO.kpt_oks_sigmas * area_scale) ** 2))
    pose_score = float(np.exp(np.log(np.maximum(joint_scores, 1e-30)).mean())) if joint_scores is not None else None
    return {"id": sample_id, "group": group, "visibility": visibility.tolist(), "xy": np.where(known[:, None], xy, 0).tolist(),
            "prediction": predicted.tolist() if predicted is not None else None,
            "distance_px": [float(error) if np.isfinite(error) else None for error in distance],
            "box": [float(v) for v in box], "wh": wh.tolist(), "scale": area_scale, "torso": torso,
            "outside_gt_box": outside.tolist(), "joint_scores": joint_scores.tolist() if joint_scores is not None else None,
            "pose_score": pose_score, "oks_points": oks_points.tolist(), "oks": float(oks_points[known].mean())}


def localization_matches(rows, indices):
    """Inputs for COCO precision/recall interpolation with one ranked pose per image."""
    matches = []
    for row in rows:
        eligible = np.asarray(row["visibility"])[indices] > 0
        if not eligible.any():
            matches.append(None)
            continue
        oks = float(np.asarray(row["oks_points"])[indices][eligible].mean())
        matches.append({"dtScores": [row["pose_score"]], "gtIgnore": [False],
                        "dtMatches": (oks >= COCO.iouThrs[:, None]), "dtIgnore": np.zeros((len(COCO.iouThrs), 1), bool)})
    return matches


def loc_ap(matches, indexes):
    result = {}
    for name, threshold in (("ap50_95", slice(None)), ("ap50", slice(0, 1)), ("ap75", slice(5, 6))):
        selected = [None if row is None else {**row, "dtMatches": row["dtMatches"][threshold],
                                               "dtIgnore": row["dtIgnore"][threshold]} for row in matches]
        result[name] = cached_ap(selected, indexes)
    return result


def arrays(rows):
    visibility = np.asarray([row["visibility"] for row in rows])
    distance = np.asarray([row["distance_px"] for row in rows], dtype=float)
    scale = np.asarray([row["scale"] for row in rows])[:, None]
    torso = np.asarray([row["torso"] for row in rows], dtype=float)[:, None]
    return visibility, distance, scale, torso


def summarize_points(distance, visible, scale, torso):
    covered = visible & np.isfinite(distance)
    eligible, count = int(visible.sum()), int(covered.sum())
    if not eligible:
        return {"annotated": 0}
    d = distance[covered]
    normalized = (distance / scale)[covered]
    torso_known = visible & np.isfinite(torso)
    return {"annotated": eligible, "covered": count, "coverage": count / eligible,
            "mean_px": float(d.mean()) if count else None,
            "p50_p90_p99_px": np.quantile(d, (.5, .9, .99)).tolist() if count else None,
            "rmse_px": float(np.sqrt((d ** 2).mean())) if count else None,
            "nme_box_scale_matched": float(normalized.mean()) if count else None,
            "pck_box": {str(t): int(((distance <= t * scale) & visible).sum()) / eligible for t in PCK_ALPHAS},
            "pck_px": {str(t): int(((distance <= t) & visible).sum()) / eligible for t in PIXELS},
            "torso_annotated": int(torso_known.sum()),
            "pck_torso": {str(t): float(((distance <= t * torso) & torso_known).sum() / torso_known.sum())
                          if torso_known.any() else None for t in TORSO_ALPHAS}}


def summarize(rows):
    visibility, distance, scale, torso = arrays(rows)
    report = {name: summarize_points(distance[:, indices], visibility[:, indices] > 0, scale, torso)
              for name, indices in SUBSETS.items()}
    report["joint"] = {name: summarize_points(distance[:, i:i+1], visibility[:, i:i+1] > 0, scale, torso)
                       for i, name in enumerate(COCO17)}
    report["visibility"] = {str(v): summarize_points(distance, visibility == v, scale, torso) for v in (1, 2)}
    oks = np.asarray([row["oks"] for row in rows])
    report["oks_mean"] = float(oks.mean())
    report["oks_pass_rate"] = {str(t): float((oks >= t).mean()) for t in (.5, .75)}
    report["pose_coverage"] = sum(row["prediction"] is not None for row in rows) / len(rows)
    report["outside_gt_box_labeled"] = int((np.asarray([row["outside_gt_box"] for row in rows]) & (visibility > 0)).sum())
    if rows[0]["pose_score"] is not None:
        report["localization_ap"] = {
            name: loc_ap(localization_matches(rows, indices), list(range(len(rows)))) for name, indices in SUBSETS.items()}
        known = visibility > 0
        scores = np.asarray([row["joint_scores"] for row in rows])[known]
        correct = (distance <= .1 * scale)[known]
        ranks = rankdata(scores)
        positives, negatives = int(correct.sum()), int((~correct).sum())
        auc = (ranks[correct].sum() - positives * (positives + 1) / 2) / (positives * negatives) if positives and negatives else None
        top = np.argsort(-scores, kind="stable")[:len(scores) // 2]
        report["confidence"] = {"auroc_correct_at_pck_box_0.1": float(auc) if auc is not None else None,
                                "pck_top_half": float(correct[top].mean()),
                                "definition": "uncalibrated spatial softmax peak, not presence probability"}
    return report


def paired_intervals(a, b, seed, repetitions, check):
    identity = [(row["id"], row["group"]) for row in a]
    if identity != [(row["id"], row["group"]) for row in b]:
        raise ValueError("Cannot pair distinct validation cohorts")
    grouped = defaultdict(list)
    for i, (_, group) in enumerate(identity):
        grouped[group].append(i)
    groups = list(grouped.values())
    a_vis, a_dist, a_scale, _ = arrays(a)
    b_vis, b_dist, b_scale, _ = arrays(b)
    if not np.array_equal(a_vis, b_vis) or not np.array_equal(a_scale, b_scale):
        raise ValueError("Bootstrap annotations differ between arms")
    names = ("mean_oks", "loc_ap_oks", "pck_all_17", "pck_body_12", "pck_face_5")
    oks_delta = np.asarray([right["oks"] - left["oks"] for left, right in zip(a, b, strict=True)])
    a_ap, b_ap = (localization_matches(rows, SUBSETS["all_17"]) for rows in (a, b))
    hit_delta = (b_dist <= .1 * b_scale).astype(int) - (a_dist <= .1 * a_scale)
    known = a_vis > 0

    def deltas(indexes):
        return [float(oks_delta[indexes].mean()), cached_ap(b_ap, indexes) - cached_ap(a_ap, indexes),
                *[float(hit_delta[indexes][:, indices].sum() / known[indexes][:, indices].sum())
                  for indices in SUBSETS.values()]]

    rng = np.random.default_rng(seed)
    boot = []
    for i in range(repetitions):
        if i % 100 == 0:
            check()
        draw = rng.integers(len(groups), size=len(groups))
        boot.append(deltas(sorted(index for group in draw for index in groups[group])))
    lo, hi = np.quantile(boot, (.025, .975), axis=0)
    return {"groups": len(groups), "repetitions": repetitions, "direction": "B-minus-A",
            "metrics": {name: {"delta": float(d), "ci95": [float(l), float(h)]}
                        for name, d, l, h in zip(names, deltas(list(range(len(a)))), lo, hi, strict=True)}}
