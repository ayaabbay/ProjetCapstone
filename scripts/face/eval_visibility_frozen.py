"""Final validation-only evaluation for the frozen-localization visibility model."""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
import torch

from src.face.dataset import FaceCropDataset
from src.face.heatmap import decode_heatmaps, nme
from src.face.hrnet import build_hrnet_w18, load_pretrained
from src.face.hrnet_vis import HRNetWithVisibility, load_localization_checkpoint as load_face_localization
from src.face.hrnet_vis_frozen import (
    HRNetWithVisibilityFrozen,
    load_localization_checkpoint,
)
from src.face.occlusion import (
    REGION_POINTS,
    condition_rng,
    generate_occlusion,
)
from src.face.train_visibility import (
    _coverage_status,
    _region_fraction,
    normalize_images,
    selection_fold_ids,
)
from src.face.train_visibility_frozen import build_frozen_model


MODEL_CURRENT = "frozen_visibility"
MODEL_LOCALIZATION = "face_hrnet_best_heatmap_confidence"
MODEL_BASELINE = "HR18-300W_heatmap_confidence"
MODEL_PREVIOUS = "previous_joint_visibility"


def _auc(labels, covered_scores):
    labels = np.asarray(labels, dtype=bool)
    scores = np.asarray(covered_scores, dtype=np.float64)
    positives = int(labels.sum())
    negatives = len(labels) - positives
    if positives == 0 or negatives == 0 or not np.isfinite(scores).all():
        return None
    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    ranks = np.empty(len(scores), dtype=np.float64)
    start = 0
    while start < len(scores):
        stop = start + 1
        while stop < len(scores) and sorted_scores[stop] == sorted_scores[start]:
            stop += 1
        ranks[order[start:stop]] = (start + 1 + stop) / 2.0
        start = stop
    return float(
        (ranks[labels].sum() - positives * (positives + 1) / 2.0)
        / (positives * negatives)
    )


def _bootstrap_auc(labels, scores, sample_ids, iterations, seed):
    estimate = _auc(labels, scores)
    if estimate is None:
        return {"auroc": None, "ci95_low": None, "ci95_high": None, "valid": 0}
    by_id = {}
    for index, sample_id in enumerate(sample_ids):
        by_id.setdefault(str(sample_id), []).append(index)
    groups = [
        np.asarray(by_id[sample_id], dtype=np.int64)
        for sample_id in sorted(by_id)
    ]
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(int(iterations)):
        chosen = rng.integers(0, len(groups), size=len(groups))
        draw = np.concatenate([groups[index] for index in chosen])
        value = _auc(np.asarray(labels)[draw], np.asarray(scores)[draw])
        if value is not None:
            values.append(value)
    if not values:
        return {"auroc": estimate, "ci95_low": None, "ci95_high": None, "valid": 0}
    low, high = np.percentile(values, [2.5, 97.5])
    return {
        "auroc": estimate,
        "ci95_low": float(low),
        "ci95_high": float(high),
        "valid": len(values),
    }


def _load_items(config):
    dataset = FaceCropDataset(
        "validation",
        out_size=int(config["crop"]["out_size"]),
        margin=float(config["crop"]["margin"]),
        augment=False,
        seed=int(config["seed"]),
    )
    if len(dataset) != 45:
        raise ValueError(f"Expected 45 validation images, found {len(dataset)}")
    items = []
    for index in range(len(dataset)):
        sample = dataset[index]
        row = dataset.dataset.rows[index]
        image = np.rint(
            np.moveaxis(sample["image"].numpy(), 0, -1) * 255.0
        ).clip(0, 255).astype(np.uint8)
        items.append(
            {
                "sample_id": str(sample["metadata"]["sample_id"]),
                "image_name": str(row["image"]),
                "image": image,
                "points": sample["keypoints_crop"].numpy().astype(np.float32),
                "valid": sample["loss_mask"].numpy().astype(bool),
                "attributes": {
                    name: int(float(row[name]))
                    for name in ("turned", "tilted", "expressive", "occluded")
                },
            }
        )
    return dataset, items


def _load_models(config, root, device):
    checkpoint_path = Path(root) / config["paths"]["best_checkpoint"]
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"No selected frozen-visibility checkpoint exists: {checkpoint_path}"
        )
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if not checkpoint.get("localization_frozen"):
        raise ValueError("Selected checkpoint does not record frozen localization")
    frozen = HRNetWithVisibilityFrozen(
        int(config["model"]["num_landmarks"]),
        visible_bias=float(config["model"]["visible_bias"]),
    ).to(device).eval()
    load_localization_checkpoint(
        frozen, Path(root) / config["model"]["localization_checkpoint"]
    )
    result = frozen.load_state_dict(checkpoint["model_state_dict"], strict=True)
    if result.missing_keys or result.unexpected_keys:
        raise RuntimeError(f"Frozen checkpoint state mismatch: {result}")
    frozen.freeze_localization()

    localization_wrapper = HRNetWithVisibility(
        int(config["model"]["num_landmarks"])
    ).to(device).eval()
    load_face_localization(
        localization_wrapper,
        Path(root) / config["model"]["localization_checkpoint"],
    )
    localization = localization_wrapper.hrnet.eval()
    models = {
        MODEL_CURRENT: frozen,
        MODEL_LOCALIZATION: localization,
    }
    baseline_path = Path(root) / "weights" / "HR18-300W.pth"
    if baseline_path.is_file():
        baseline = build_hrnet_w18(int(config["model"]["num_landmarks"])).to(device).eval()
        load_pretrained(baseline, baseline_path)
        models[MODEL_BASELINE] = baseline

    previous_path = Path(root) / config["model"]["previous_joint_checkpoint"]
    previous_status = {
        "available": False,
        "path": str(previous_path),
        "reason": "no previous joint checkpoint file exists",
    }
    if previous_path.is_file():
        previous = HRNetWithVisibility(68).to(device).eval()
        payload = torch.load(previous_path, map_location="cpu", weights_only=True)
        state = payload.get("model_state_dict", payload)
        loaded = previous.load_state_dict(state, strict=True)
        if loaded.missing_keys or loaded.unexpected_keys:
            raise RuntimeError(f"Previous joint model state mismatch: {loaded}")
        models[MODEL_PREVIOUS] = previous
        previous_status = {
            "available": True,
            "path": str(previous_path),
            "reason": None,
        }
    return models, checkpoint, previous_status


@torch.inference_mode()
def _run_model(model, batch, batch_size):
    """Return per-image region scores and point visibility probabilities."""
    outputs = {}
    points = {}
    for start in range(0, len(batch), batch_size):
        images = torch.from_numpy(
            np.stack([item["image"] for item in batch[start:start + batch_size]])
            .transpose(0, 3, 1, 2)
        ).float().div(255)
        images = normalize_images(images.to(next(model.parameters()).device))
        result = model(images)
        if isinstance(result, tuple):
            heatmaps, logits = result
            point_probabilities = torch.sigmoid(logits).cpu().numpy()
        else:
            heatmaps = result
            point_probabilities = None
        _, confidence = decode_heatmaps(
            heatmaps.detach().cpu().numpy(), input_size=256
        )
        for offset, item in enumerate(batch[start:start + batch_size]):
            record = {
                "heatmap_confidence": {
                    region: float(np.mean(confidence[offset, list(indices)]))
                    for region, indices in REGION_POINTS.items()
                }
            }
            if point_probabilities is not None:
                record["probability_visible"] = {
                    region: float(
                        point_probabilities[offset, list(indices)].mean()
                    )
                    for region, indices in REGION_POINTS.items()
                }
                points[item["sample_id"]] = point_probabilities[offset].tolist()
            outputs[item["sample_id"]] = record
    return outputs, points


def _covered_score(model_name, record, region):
    if model_name == MODEL_CURRENT or model_name == MODEL_PREVIOUS:
        return 1.0 - record["probability_visible"][region]
    return -record["heatmap_confidence"][region]


def _make_conditions(items, config, phase):
    conditions = []
    if phase == "selection":
        conditions = [
            (region, texture, "full", photometry)
            for region in config["selection"]["regions"]
            for texture in config["selection"]["textures"]
            for photometry in config["selection"]["photometries"]
        ]
    else:
        conditions = [
            (region, texture, level, photometry)
            for region in config["final_evaluation"]["regions"]
            for texture in config["final_evaluation"]["textures"]
            for level in config["final_evaluation"]["levels"]
            for photometry in config["final_evaluation"]["photometries"]
        ]
    condition_rows = []
    for region, texture, level, photometry in conditions:
        variants = []
        targets = []
        for item in items:
            condition_id = (
                f"{phase}:{region}:{texture}:{level}:{photometry}"
            )
            rng = condition_rng(
                int(config["seed"]), item["sample_id"], condition_id
            )
            seed = int(rng.integers(0, np.iinfo(np.int64).max))
            result = generate_occlusion(
                item["image"],
                item["points"],
                region,
                "image_patch" if texture == "patch_copy" else texture,
                level,
                photometry,
                seed=seed,
            )
            variants.append(
                {
                    "sample_id": item["sample_id"],
                    "image_name": item["image_name"],
                    "image": result["image"],
                    "points": item["points"],
                    "valid": item["valid"],
                    "attributes": item["attributes"],
                    "occluder_region": region,
                    "texture": texture,
                    "level": level,
                    "photometry": photometry,
                    "coverage": {
                        name: _region_fraction(result["point_covered"], name)
                        for name in REGION_POINTS
                    },
                    "point_covered": result["point_covered"],
                    "mask": result["mask"],
                }
            )
        condition_rows.extend(variants)
    return condition_rows


def _collect_predictions(items, conditions, models, config, device):
    batch_size = int(config["final_evaluation"]["batch_size"])
    if not items:
        raise ValueError("Prediction collection requires validation items")
    clean = {name: {} for name in models}
    for name, model in models.items():
        model.eval()
        results, point_scores = _run_model(model, items, batch_size)
        for item in items:
            record = {
                **results[item["sample_id"]],
                "point_probabilities": point_scores.get(item["sample_id"]),
                "attributes": item["attributes"],
                "image_name": item["image_name"],
            }
            clean[name][item["sample_id"]] = record

    if len(conditions) % len(items):
        raise ValueError(
            "Condition variants must contain complete image groups"
        )
    for start in range(0, len(conditions), len(items)):
        condition = conditions[start:start + len(items)]
        for name, model in models.items():
            outputs, point_scores = _run_model(
                model, condition, batch_size
            )
            for item in condition:
                item.setdefault("predictions", {})[name] = {
                    **outputs[item["sample_id"]],
                    "point_probabilities": point_scores.get(item["sample_id"]),
                }
    return clean


def _selection_records(conditions, model_name):
    records = []
    for item in conditions:
        predictions = item["predictions"][model_name]
        for region in ("nose", "mouth", "lower_face"):
            fraction = item["coverage"][region]
            records.append(
                {
                    "sample_id": item["sample_id"],
                    "region_label": {
                        region: _coverage_status(fraction)
                    },
                    "prob_visible": {
                        region: (
                            predictions["probability_visible"][region]
                            if "probability_visible" in predictions
                            else predictions["heatmap_confidence"][region]
                        )
                    },
                }
            )
    return records


def _threshold_for_fpr(negative_scores, target):
    negatives = np.asarray(negative_scores, dtype=np.float64)
    if not len(negatives):
        return None
    allowed = int(math.floor(float(target) * len(negatives) + 1e-12))
    candidates = np.unique(negatives)
    eligible = [
        float(value)
        for value in candidates
        if int(np.count_nonzero(negatives >= value)) <= allowed
    ]
    if not eligible:
        return float(np.nextafter(float(negatives.max()), math.inf))
    return min(eligible)


def _cross_fitted_thresholds(records, region, target, folds):
    fold_by_id = selection_fold_ids(
        [record["sample_id"] for record in records], folds
    )
    thresholds = {}
    for fold in range(int(folds)):
        negatives = [
            record["covered_score"][region]
            for record in records
            if fold_by_id[record["sample_id"]] != fold
            and record["labels"][region] == "negative"
        ]
        threshold = _threshold_for_fpr(negatives, target)
        if threshold is not None:
            thresholds[str(fold)] = threshold
    return fold_by_id, thresholds


def _build_selection_thresholds(selection_conditions, models, config):
    result = {}
    folds = int(config["selection"]["folds"])
    for model_name in models:
        result[model_name] = {}
        records = []
        for item in selection_conditions:
            prediction = item["predictions"][model_name]
            records.append(
                {
                    "sample_id": item["sample_id"],
                    "labels": {
                        region: _coverage_status(item["coverage"][region])
                        for region in ("nose", "mouth", "lower_face")
                    },
                    "covered_score": {
                        region: _covered_score(model_name, prediction, region)
                        for region in ("nose", "mouth", "lower_face")
                    },
                }
            )
        for target in config["selection"]["target_false_alarm_rates"]:
            key = f"{float(target):.2f}"
            result[model_name][key] = {}
            for region in ("nose", "mouth", "lower_face"):
                _, thresholds = _cross_fitted_thresholds(
                    records, region, float(target), folds
                )
                result[model_name][key][region] = thresholds
    return result


def _patchcopy_metrics(conditions, models, clean, config):
    iterations = int(config["final_evaluation"]["bootstrap_iterations"])
    folds = int(config["selection"]["folds"])
    report_rows = []
    per_model = {}
    aggregate_auroc = {}
    aggregate_operating_points = {}
    for item in conditions:
        for target_region in ("nose", "mouth", "lower_face"):
            item.setdefault("labels", {})[target_region] = _coverage_status(
                item["coverage"][target_region]
            )
            for model_name in models:
                item.setdefault("covered_score", {}).setdefault(
                    model_name, {}
                )[target_region] = _covered_score(
                    model_name, item["predictions"][model_name], target_region
                )
    patchcopy_thresholds = {}
    for model_name in models:
        patchcopy_thresholds[model_name] = {}
        records = [
            {
                "sample_id": item["sample_id"],
                "labels": item["labels"],
                "covered_score": item["covered_score"][model_name],
            }
            for item in conditions
        ]
        for target_fpr in (0.05, 0.01):
            key = f"{target_fpr:.2f}"
            patchcopy_thresholds[model_name][key] = {}
            for region in ("nose", "mouth"):
                _, fitted = _cross_fitted_thresholds(
                    records, region, target_fpr, folds
                )
                patchcopy_thresholds[model_name][key][region] = fitted
    for model_index, model_name in enumerate(models):
        per_model[model_name] = {}
        aggregate_auroc[model_name] = {}
        aggregate_operating_points[model_name] = {}
        for target_region in ("nose", "mouth", "lower_face"):
            per_model[model_name][target_region] = {}
            for occluder_region in ("nose", "mouth", "lower_face"):
                for level in ("full", "partial"):
                    for photometry in ("color", "ir_like"):
                        rows = [
                            item for item in conditions
                            if item["occluder_region"] == occluder_region
                            and item["level"] == level
                            and item["photometry"] == photometry
                        ]
                        selected = [
                            item for item in rows
                            if item["labels"][target_region] in ("positive", "negative")
                        ]
                        labels = [
                            item["labels"][target_region] == "positive"
                            for item in selected
                        ]
                        scores = [
                            item["covered_score"][model_name][target_region]
                            for item in selected
                        ]
                        sample_ids = [item["sample_id"] for item in selected]
                        auc = _bootstrap_auc(
                            labels,
                            scores,
                            sample_ids,
                            iterations,
                            int(config["seed"]) + model_index,
                        )
                        key = f"{occluder_region}/{level}/{photometry}"
                        per_model[model_name][target_region][key] = {
                            **auc,
                            "positive_count": int(sum(labels)),
                            "negative_count": len(labels) - int(sum(labels)),
                            "ambiguous_count": len(rows) - len(selected),
                        }
                        report_rows.append(
                            {
                                "model": model_name,
                                "point_region": target_region,
                                "occluder_region": occluder_region,
                                "level": level,
                                "photometry": photometry,
                                **auc,
                                "positive_count": int(sum(labels)),
                                "negative_count": len(labels) - int(sum(labels)),
                                "ambiguous_count": len(rows) - len(selected),
                            }
                        )
            aggregate_auroc[model_name][target_region] = {}
            aggregate_operating_points[model_name][target_region] = {}
            for level in ("full", "partial"):
                for photometry in ("color", "ir_like"):
                    rows = [
                        item for item in conditions
                        if item["level"] == level
                        and item["photometry"] == photometry
                    ]
                    selected = [
                        item for item in rows
                        if item["labels"][target_region] in ("positive", "negative")
                    ]
                    labels = [
                        item["labels"][target_region] == "positive"
                        for item in selected
                    ]
                    scores = [
                        item["covered_score"][model_name][target_region]
                        for item in selected
                    ]
                    sample_ids = [item["sample_id"] for item in selected]
                    auc = _bootstrap_auc(
                        labels,
                        scores,
                        sample_ids,
                        iterations,
                        int(config["seed"]) + model_index,
                    )
                    aggregate_key = f"{level}/{photometry}"
                    aggregate_auroc[model_name][target_region][aggregate_key] = {
                        **auc,
                        "positive_count": int(sum(labels)),
                        "negative_count": len(labels) - int(sum(labels)),
                        "ambiguous_count": len(rows) - len(selected),
                        "occluder_regions_pooled": [
                            "nose", "mouth", "lower_face"
                        ],
                    }
                    report_rows.append(
                        {
                            "model": model_name,
                            "point_region": target_region,
                            "occluder_region": "all",
                            "level": level,
                            "photometry": photometry,
                            **auc,
                            "positive_count": int(sum(labels)),
                            "negative_count": len(labels) - int(sum(labels)),
                            "ambiguous_count": len(rows) - len(selected),
                        }
                    )

                    records = [
                        {
                            "sample_id": item["sample_id"],
                            "labels": item["labels"],
                            "covered_score": item["covered_score"][model_name],
                        }
                        for item in selected
                    ]
                    fold_by_id, _ = _cross_fitted_thresholds(
                        records, target_region, 0.05, folds
                    )
                    for target_fpr in (0.05, 0.01):
                        _, thresholds = _cross_fitted_thresholds(
                            records, target_region, target_fpr, folds
                        )
                        false_alerts, true_positives = [], []
                        for item in selected:
                            fold = str(fold_by_id[item["sample_id"]])
                            threshold = thresholds.get(fold)
                            if threshold is None:
                                continue
                            alert = (
                                item["covered_score"][model_name][target_region]
                                >= float(threshold)
                            )
                            if item["labels"][target_region] == "negative":
                                false_alerts.append(alert)
                            else:
                                true_positives.append(alert)
                        aggregate_operating_points[model_name][target_region][
                            f"{aggregate_key}@{target_fpr:.2f}"
                        ] = {
                            "false_alarm_rate": (
                                float(np.mean(false_alerts))
                                if false_alerts else None
                            ),
                            "recall": (
                                float(np.mean(true_positives))
                                if true_positives else None
                            ),
                            "negative_count": len(false_alerts),
                            "positive_count": len(true_positives),
                            "thresholds_by_fold": thresholds,
                            "threshold_source": (
                                "cross-fitted on patch_copy validation images, "
                                "pooled across occluder regions and grouped by sample_id"
                            ),
                        }

        per_model[model_name]["operating_points"] = {}
        fold_by_id = selection_fold_ids(
            [item["sample_id"] for item in conditions], folds
        )
        for target_region in ("nose", "mouth"):
            for target_fpr in (0.05, 0.01):
                threshold_key = f"{target_fpr:.2f}"
                region_thresholds = patchcopy_thresholds[model_name][threshold_key][target_region]
                false_alerts, true_positives = [], []
                negatives_count, positives_count = 0, 0
                for item in conditions:
                    label = item["labels"][target_region]
                    if label not in ("positive", "negative"):
                        continue
                    threshold = region_thresholds.get(
                        str(fold_by_id[item["sample_id"]])
                    )
                    if threshold is None:
                        continue
                    alert = (
                        item["covered_score"][model_name][target_region]
                        >= float(threshold)
                    )
                    if label == "negative":
                        false_alerts.append(alert)
                        negatives_count += 1
                    else:
                        true_positives.append(alert)
                        positives_count += 1
                per_model[model_name]["operating_points"][
                    f"{target_region}@{threshold_key}"
                ] = {
                    "false_alarm_rate": (
                        float(np.mean(false_alerts)) if false_alerts else None
                    ),
                    "recall": (
                        float(np.mean(true_positives)) if true_positives else None
                    ),
                    "negative_count": negatives_count,
                    "positive_count": positives_count,
                    "thresholds_by_fold": region_thresholds,
                    "threshold_source": (
                        "cross-fitted on patch_copy validation images, "
                        "grouped by sample_id"
                    ),
                }

    specificity = {}
    for model_name in models:
        specificity[model_name] = {}
        for point_region, other_region in (("nose", "mouth"), ("mouth", "nose")):
            cases = [
                item for item in conditions
                if item["level"] in ("full", "partial")
                and item["photometry"] in ("color", "ir_like")
                and item["texture"] == "patch_copy"
                and (
                    (
                        item["occluder_region"] == other_region
                        and item["coverage"][other_region] >= 0.5
                        and item["coverage"][point_region] < 0.1
                    )
                    or item["occluder_region"] == "lower_face"
                )
            ]
            # Compare opposite-region occlusion against clean faces; a target-region
            # score that is specific should have an AUC near chance for this contrast.
            clean_scores = []
            cross_scores = []
            for item in cases:
                if item["occluder_region"] == "lower_face":
                    continue
                cross_scores.append(
                    item["covered_score"][model_name][point_region]
                )
            # Clean reference scores are repeated within each fold only for this
            # descriptive specificity contrast, not for threshold selection.
            clean_items = list(clean[model_name].values())
            for item in clean_items:
                clean_scores.append(_covered_score(model_name, item, point_region))
            labels = [True] * len(cross_scores) + [False] * len(clean_scores)
            scores = cross_scores + clean_scores
            ids = [
                item["sample_id"] for item in cases
                if item["occluder_region"] == other_region
            ] + [
                sample_id for sample_id in clean[model_name]
            ]
            specificity[model_name][f"{point_region}_against_{other_region}"] = (
                _bootstrap_auc(
                    labels,
                    scores,
                    ids,
                    iterations,
                    int(config["seed"]) + 31,
                )
            )
    return (
        per_model,
        report_rows,
        specificity,
        patchcopy_thresholds,
        aggregate_auroc,
        aggregate_operating_points,
    )


def _clean_alerts(clean, thresholds, items, config):
    folds = int(config["selection"]["folds"])
    fold_by_id = selection_fold_ids(
        [item["sample_id"] for item in items], folds
    )
    output = {}
    for model_name in clean:
        output[model_name] = {}
        threshold_key = "0.05"
        output[model_name]["overall"] = {}
        by_attribute = {
            attribute: {0: [], 1: []}
            for attribute in ("turned", "tilted", "expressive", "occluded")
        }
        all_alerts = []
        for item in items:
            sample_id = item["sample_id"]
            region_alerts = []
            for region in ("nose", "mouth"):
                threshold = thresholds[model_name][threshold_key][region].get(
                    str(fold_by_id[sample_id])
                )
                score = _covered_score(model_name, clean[model_name][sample_id], region)
                region_alerts.append(
                    threshold is not None and score >= float(threshold)
                )
            alert = any(region_alerts)
            all_alerts.append(alert)
            for attribute, value in item["attributes"].items():
                by_attribute[attribute][int(value)].append(alert)
        output[model_name]["overall"] = {
            "n": len(all_alerts),
            "false_alarms": int(sum(all_alerts)),
            "false_alarm_rate": float(np.mean(all_alerts)),
        }
        output[model_name]["by_attribute"] = {
            attribute: {
                str(value): {
                    "n": len(values),
                    "false_alarms": int(sum(values)),
                    "false_alarm_rate": (
                        float(np.mean(values)) if values else None
                    ),
                }
                for value, values in groups.items()
            }
            for attribute, groups in by_attribute.items()
        }
    return output


def _dose_response(conditions, models):
    rows = []
    for item in conditions:
        for model_name in models:
            prediction = item["predictions"][model_name]
            for region in ("nose", "mouth", "lower_face"):
                visibility = (
                    prediction["probability_visible"][region]
                    if "probability_visible" in prediction
                    else prediction["heatmap_confidence"][region]
                )
                rows.append(
                    {
                        "sample_id": item["sample_id"],
                        "model": model_name,
                        "occluder_region": item["occluder_region"],
                        "target_region": region,
                        "level": item["level"],
                        "photometry": item["photometry"],
                        "coverage_fraction": item["coverage"][region],
                        "visibility_score": visibility,
                    }
                )
    summary = []
    for model_name in models:
        for region in ("nose", "mouth", "lower_face"):
            for photometry in ("color", "ir_like"):
                for dose_bin in range(11):
                    low = dose_bin / 10.0
                    high = (dose_bin + 1) / 10.0 if dose_bin < 10 else 1.000001
                    selected = [
                        row for row in rows
                        if row["model"] == model_name
                        and row["target_region"] == region
                        and row["photometry"] == photometry
                        and low <= row["coverage_fraction"] < high
                    ]
                    summary.append(
                        {
                            "model": model_name,
                            "target_region": region,
                            "photometry": photometry,
                            "coverage_bin_low": low,
                            "coverage_bin_high": min(1.0, high),
                            "count": len(selected),
                            "mean_visibility_score": (
                                float(np.mean([
                                    row["visibility_score"] for row in selected
                                ]))
                                if selected else None
                            ),
                        }
                    )
    return rows, summary


def _plot_dose_response(summary, output_path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    available = sorted({row["model"] for row in summary})
    figure, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    colors = {"nose": "tab:blue", "mouth": "tab:orange", "lower_face": "tab:green"}
    for axis, photometry in zip(axes, ("color", "ir_like")):
        for model_name in available:
            for region in ("nose", "mouth", "lower_face"):
                rows = [
                    row for row in summary
                    if row["model"] == model_name
                    and row["target_region"] == region
                    and row["photometry"] == photometry
                    and row["mean_visibility_score"] is not None
                ]
                if rows:
                    axis.plot(
                        [
                            (row["coverage_bin_low"] + row["coverage_bin_high"]) / 2
                            for row in rows
                        ],
                        [row["mean_visibility_score"] for row in rows],
                        marker="o",
                        color=colors[region],
                        linestyle="-" if model_name == MODEL_CURRENT else "--",
                        label=f"{model_name} / {region}",
                    )
        axis.set_title(photometry)
        axis.set_xlabel("Fraction of target-region landmarks covered")
        axis.grid(True, alpha=0.25)
    axes[0].set_ylabel("Visibility score (probability, or heatmap confidence)")
    axes[1].legend(fontsize=6, loc="best")
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def _read_manual_labels(path, items):
    if not path.is_file():
        raise FileNotFoundError(f"Manual labels not found: {path}")
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        needed = {"sample_id", "nose", "mouth", "annotateur"}
        if reader.fieldnames is None or not needed.issubset(reader.fieldnames):
            raise ValueError("Manual real_labels.csv has an unexpected schema")
        rows = list(reader)
    expected = {item["sample_id"] for item in items}
    if len(rows) != len(expected) or {row["sample_id"] for row in rows} != expected:
        raise ValueError("Manual labels must have exactly one row per validation image")
    if len({row["annotateur"] for row in rows}) != 1:
        raise ValueError("Expected labels from exactly one annotator")
    allowed = {"visible", "partial", "covered"}
    for row in rows:
        for region in ("nose", "mouth"):
            row[region] = row[region].strip().lower()
            if row[region] not in allowed:
                raise ValueError(f"Unexpected {region} label: {row[region]!r}")
    return rows


def _manual_metrics(items, clean, labels, thresholds, config):
    labels_by_id = {row["sample_id"]: row for row in labels}
    folds = int(config["selection"]["folds"])
    fold_by_id = selection_fold_ids(
        [item["sample_id"] for item in items], folds
    )
    current_records = []
    old_records = []
    for item in items:
        sample_id = item["sample_id"]
        current = clean[MODEL_CURRENT][sample_id]
        local = clean[MODEL_LOCALIZATION][sample_id]
        current_records.append(
            {
                "sample_id": sample_id,
                "label": labels_by_id[sample_id]["mouth"],
                "score": current["probability_visible"]["mouth"],
            }
        )
        old_records.append(
            {
                "sample_id": sample_id,
                "label": labels_by_id[sample_id]["mouth"],
                "score": local["heatmap_confidence"]["mouth"],
            }
        )
    actual = [
        row["label"] in ("partial", "covered")
        for row in current_records
    ]
    iterations = int(config["final_evaluation"]["bootstrap_iterations"])
    new_auc = _bootstrap_auc(
        actual,
        [-row["score"] for row in current_records],
        [row["sample_id"] for row in current_records],
        iterations,
        int(config["seed"]),
    )
    old_auc = _bootstrap_auc(
        actual,
        [-row["score"] for row in old_records],
        [row["sample_id"] for row in old_records],
        iterations,
        int(config["seed"]) + 1,
    )
    new_order = sorted(current_records, key=lambda row: (row["score"], row["sample_id"]))
    old_order = sorted(old_records, key=lambda row: (row["score"], row["sample_id"]))
    new_rank = {row["sample_id"]: index + 1 for index, row in enumerate(new_order)}
    old_rank = {row["sample_id"]: index + 1 for index, row in enumerate(old_order)}
    positive_cases = []
    false_alerts = {"nose": [], "mouth": []}
    nose_by_attribute = {
        attribute: {"0": [], "1": []}
        for attribute in ("turned", "tilted", "expressive", "occluded")
    }
    for item in items:
        sample_id = item["sample_id"]
        labels_row = labels_by_id[sample_id]
        model_scores = clean[MODEL_CURRENT][sample_id]
        if labels_row["mouth"] in ("partial", "covered"):
            positive_cases.append(
                {
                    "sample_id": sample_id,
                    "label": labels_row["mouth"],
                    "new_visibility_probability": model_scores[
                        "probability_visible"
                    ]["mouth"],
                    "new_rank_lowest_visibility_first": new_rank[sample_id],
                    "localization_heatmap_confidence": clean[MODEL_LOCALIZATION][
                        sample_id
                    ]["heatmap_confidence"]["mouth"],
                    "localization_rank_lowest_confidence_first": old_rank[sample_id],
                }
            )
        fold = str(fold_by_id[sample_id])
        for region in ("nose", "mouth"):
            threshold = thresholds[MODEL_CURRENT]["0.05"][region].get(fold)
            score = _covered_score(MODEL_CURRENT, model_scores, region)
            alert = threshold is not None and score >= float(threshold)
            if labels_row[region] == "visible" and alert:
                false_alerts[region].append(sample_id)
            if region == "nose":
                for attribute, value in item["attributes"].items():
                    if labels_row["nose"] == "visible":
                        nose_by_attribute[attribute][str(value)].append(alert)
    return {
        "sample_count": len(items),
        "annotator": labels[0]["annotateur"],
        "nose": {
            "covered_count": sum(
                row["nose"] in ("partial", "covered") for row in labels
            ),
            "visible_count": sum(row["nose"] == "visible" for row in labels),
            "auroc": None,
            "false_alert_rate_by_attribute": {
                attribute: {
                    value: {
                        "n": len(values),
                        "false_alarms": int(sum(values)),
                        "false_alarm_rate": (
                            float(np.mean(values)) if values else None
                        ),
                    }
                    for value, values in groups.items()
                }
                for attribute, groups in nose_by_attribute.items()
            },
        },
        "mouth": {
            "covered_or_partial_count": int(sum(actual)),
            "partial_count": sum(row["mouth"] == "partial" for row in labels),
            "covered_count": sum(row["mouth"] == "covered" for row in labels),
            "visible_count": sum(row["mouth"] == "visible" for row in labels),
            "frozen_model_auroc_low_visibility_predicts_covered": new_auc,
            "localization_confidence_auroc_low_predicts_covered": old_auc,
            "positive_case_ranks": sorted(
                positive_cases,
                key=lambda row: row["new_rank_lowest_visibility_first"],
            ),
            "interpretation": (
                "Descriptive only: six positive examples are insufficient "
                "for a reliable conclusion."
            ),
        },
        "false_alert_sample_ids": false_alerts,
        "threshold_source": "5-fold validation-only synthetic selection",
        "labels_used_for_training_or_selection": False,
    }


def _write_csv(path, rows):
    if not rows:
        raise ValueError(f"Refusing to write an empty CSV: {path}")
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    key: json.dumps(value, ensure_ascii=False)
                    if isinstance(value, (dict, list))
                    else value
                    for key, value in row.items()
                }
            )


def _make_previews(conditions, output_dir):
    chosen = []
    for region in ("nose", "mouth", "lower_face"):
        for level in ("full", "partial"):
            for photo in ("color", "ir_like"):
                match = next(
                    item for item in conditions
                    if item["occluder_region"] == region
                    and item["level"] == level
                    and item["photometry"] == photo
                )
                chosen.append(match)
    preview_dir = output_dir / "previews"
    preview_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for index, item in enumerate(chosen, start=1):
        image = item["image"].copy()
        mask = item["mask"]
        image[mask] = (
            0.55 * image[mask].astype(np.float32)
            + 0.45 * np.asarray([255, 220, 0], dtype=np.float32)
        ).clip(0, 255).astype(np.uint8)
        probabilities = np.asarray(
            item["predictions"][MODEL_CURRENT]["point_probabilities"],
            dtype=np.float32,
        )
        for point, probability in zip(item["points"], probabilities):
            x, y = np.rint(point).astype(int)
            if 0 <= x < image.shape[1] and 0 <= y < image.shape[0]:
                color = (
                    int(round(255 * (1 - float(probability)))),
                    int(round(255 * float(probability))),
                    0,
                )
                cv2.circle(image, (x, y), 2, color, -1, lineType=cv2.LINE_AA)
        scores = item["predictions"][MODEL_CURRENT]["probability_visible"]
        caption = (
            f"{item['occluder_region']} {item['level']} {item['photometry']} "
            f"nose={scores['nose']:.2f} mouth={scores['mouth']:.2f}"
        )
        canvas = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        cv2.putText(
            canvas, caption, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.34,
            (255, 255, 255), 1, cv2.LINE_AA,
        )
        cv2.putText(
            canvas, "point color: red=low visibility, green=high",
            (4, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.32,
            (255, 255, 255), 1, cv2.LINE_AA,
        )
        path = preview_dir / f"{index:02d}_{item['occluder_region']}_{item['level']}_{item['photometry']}.png"
        if not cv2.imwrite(str(path), canvas):
            raise OSError(f"Could not write preview: {path}")
        paths.append(str(path))
    return paths


def _selection_cross_validation_summary(selection, models, thresholds, config):
    folds = int(config["selection"]["folds"])
    fold_by_id = selection_fold_ids(
        [row["sample_id"] for row in selection], folds
    )
    output = {}
    for model_name in models:
        output[model_name] = {}
        for target in (0.05, 0.01):
            target_key = f"{target:.2f}"
            for region in ("nose", "mouth"):
                fold_thresholds = thresholds[model_name][target_key][region]
                fa, recall = [], []
                for row in selection:
                    label = row["labels"][region]
                    if label not in ("negative", "positive"):
                        continue
                    threshold = fold_thresholds.get(
                        str(fold_by_id[row["sample_id"]])
                    )
                    if threshold is None:
                        continue
                    alert = row["covered_score"][model_name][region] >= threshold
                    (fa if label == "negative" else recall).append(alert)
                output[model_name][f"{region}@{target_key}"] = {
                    "false_alarm_rate": float(np.mean(fa)) if fa else None,
                    "recall": float(np.mean(recall)) if recall else None,
                    "thresholds_by_fold": fold_thresholds,
                }
    return output


def evaluate_final(config, root=ROOT, device=torch.device("cpu")):
    output_dir = Path(root) / config["paths"]["training_dir"]
    report_path = Path(root) / config["paths"]["report"]
    if report_path.exists():
        raise FileExistsError(
            f"Final evaluation report already exists; refusing a second evaluation: {report_path}"
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    history_path = output_dir / "history.csv"
    with history_path.open(newline="", encoding="utf-8") as stream:
        training_history = list(csv.DictReader(stream))
    if device.type == "cpu" and config["training"].get("cpu_threads"):
        torch.set_num_threads(int(config["training"]["cpu_threads"]))
    np.random.seed(int(config["seed"]))
    torch.manual_seed(int(config["seed"]))
    _, items = _load_items(config)
    models, checkpoint, previous_status = _load_models(config, root, device)
    clean = _collect_predictions(items, [], models, config, device)

    selection_conditions = _make_conditions(items, config, "selection")
    _collect_predictions(items, selection_conditions, models, config, device)
    thresholds = _build_selection_thresholds(
        selection_conditions, models, config
    )
    selection_rows = []
    for item in selection_conditions:
        selection_rows.append(
            {
                "sample_id": item["sample_id"],
                "labels": {
                    region: _coverage_status(item["coverage"][region])
                    for region in ("nose", "mouth", "lower_face")
                },
                "covered_score": {
                    model_name: {
                        region: _covered_score(
                            model_name, item["predictions"][model_name], region
                        )
                        for region in ("nose", "mouth", "lower_face")
                    }
                    for model_name in models
                },
            }
        )
    selection_operating = _selection_cross_validation_summary(
        selection_rows, models, thresholds, config
    )
    # The checkpoint's own thresholds are also retained as provenance for the
    # frozen-model 5% and 1% cross-fit operating points.
    checkpoint_thresholds = checkpoint.get("thresholds_by_fpr") or {}
    current_checkpoint_thresholds = {
        fpr: checkpoint_thresholds.get(fpr, {})
        for fpr in ("0.05", "0.01")
    }

    final_conditions = _make_conditions(items, config, "final")
    _collect_predictions(items, final_conditions, models, config, device)
    (
        per_model_auc,
        auc_table,
        specificity,
        patchcopy_thresholds,
        aggregate_auroc,
        aggregate_operating_points,
    ) = _patchcopy_metrics(final_conditions, models, clean, config)
    clean_alerts = _clean_alerts(clean, patchcopy_thresholds, items, config)
    dose_rows, dose_summary = _dose_response(final_conditions, models)
    dose_plot = output_dir / "dose_response.png"
    _plot_dose_response(dose_summary, dose_plot)
    preview_paths = _make_previews(final_conditions, output_dir)

    # This is deliberately the first point at which the manually labeled CSV is read.
    manual_path = Path(root) / config["paths"]["manual_labels"]
    manual_labels = _read_manual_labels(manual_path, items)
    manual = _manual_metrics(
        items, clean, manual_labels, patchcopy_thresholds, config
    )
    _write_csv(output_dir / "patch_copy_per_image.csv", [
        {
            "sample_id": item["sample_id"],
            "image": item["image_name"],
            "occluder_region": item["occluder_region"],
            "texture": item["texture"],
            "level": item["level"],
            "photometry": item["photometry"],
            **{
                f"coverage_{region}": item["coverage"][region]
                for region in ("nose", "mouth", "lower_face")
            },
            **{
                f"label_{region}": item["labels"][region]
                for region in ("nose", "mouth", "lower_face")
            },
            **{
                f"{model_name}_{region}_{score}": value
                for model_name in models
                for region in ("nose", "mouth", "lower_face")
                for score, value in (
                    (
                        "probability_visible",
                        item["predictions"][model_name]["probability_visible"][region],
                    )
                    if "probability_visible" in item["predictions"][model_name]
                    else (
                        "heatmap_confidence",
                        item["predictions"][model_name]["heatmap_confidence"][region],
                    ),
                )
            },
        }
        for item in final_conditions
    ])
    _write_csv(output_dir / "patch_copy_auroc.csv", auc_table)
    _write_csv(output_dir / "dose_response_per_image.csv", dose_rows)
    _write_csv(output_dir / "dose_response_summary.csv", dose_summary)
    _write_csv(
        output_dir / "clean_scores_per_image.csv",
        [
            {
                "sample_id": item["sample_id"],
                "image": item["image_name"],
                "attributes": item["attributes"],
                "model": model_name,
                "heatmap_confidence_nose": clean[model_name][item["sample_id"]][
                    "heatmap_confidence"
                ]["nose"],
                "heatmap_confidence_mouth": clean[model_name][item["sample_id"]][
                    "heatmap_confidence"
                ]["mouth"],
                "probability_visible_nose": (
                    clean[model_name][item["sample_id"]]["probability_visible"]["nose"]
                    if "probability_visible" in clean[model_name][item["sample_id"]]
                    else None
                ),
                "probability_visible_mouth": (
                    clean[model_name][item["sample_id"]]["probability_visible"]["mouth"]
                    if "probability_visible" in clean[model_name][item["sample_id"]]
                    else None
                ),
            }
            for item in items
            for model_name in models
        ],
    )
    _write_csv(
        output_dir / "manual_real_labels_per_image.csv",
        [
            {
                "sample_id": item["sample_id"],
                "nose": next(row["nose"] for row in manual_labels if row["sample_id"] == item["sample_id"]),
                "mouth": next(row["mouth"] for row in manual_labels if row["sample_id"] == item["sample_id"]),
                "annotateur": manual["annotator"],
                "new_nose_probability_visible": clean[MODEL_CURRENT][item["sample_id"]]["probability_visible"]["nose"],
                "new_mouth_probability_visible": clean[MODEL_CURRENT][item["sample_id"]]["probability_visible"]["mouth"],
                "old_mouth_heatmap_confidence": clean[MODEL_LOCALIZATION][item["sample_id"]]["heatmap_confidence"]["mouth"],
            }
            for item in items
        ],
    )

    selected_epoch = int(checkpoint["epoch"]) + 1
    verdicts = {}
    for region in ("nose", "mouth"):
        auc_result = aggregate_auroc[MODEL_CURRENT][region]["full/ir_like"]
        auc = auc_result["auroc"]
        operating = aggregate_operating_points[MODEL_CURRENT][region].get(
            "full/ir_like@0.05", {}
        )
        recall = operating.get("recall")
        usable = auc is not None and auc >= 0.90 and recall is not None and recall >= 0.80
        if usable:
            verdict = "UTILISABLE"
        elif auc is not None and auc < 0.75:
            verdict = "INSUFFISANTE"
        else:
            verdict = "PARTIELLE"
        verdicts[region] = {
            "verdict": verdict,
            "full_ir_like_auroc_pooled_across_occluder_regions": auc_result,
            "recall_at_5_percent_false_alarms": recall,
            "false_alarm_rate_at_5_percent_target": operating.get(
                "false_alarm_rate"
            ),
        }
    clean_fa = clean_alerts[MODEL_CURRENT]["overall"]["false_alarm_rate"]
    identity_path = output_dir / "heatmap_identity.json"
    identity = (
        json.loads(identity_path.read_text(encoding="utf-8"))
        if identity_path.is_file()
        else {"identical_within_tolerance": False}
    )
    passes_identity = bool(identity.get("identical_within_tolerance"))
    passes_usable = all(
        verdicts[region]["verdict"] == "UTILISABLE"
        for region in ("nose", "mouth")
    )
    clean_pass = clean_fa <= 0.10
    success = passes_usable and clean_pass and passes_identity

    summary = {
        "role": "validation",
        "test_partition_read": False,
        "seed": int(config["seed"]),
        "selected_epoch": selected_epoch,
        "selected_checkpoint": str(Path(root) / config["paths"]["best_checkpoint"]),
        "training_epoch_durations_seconds": [
            {
                "epoch": int(row["epoch"]),
                "seconds": float(row["epoch_seconds"]),
            }
            for row in training_history
        ],
        "sum_of_recorded_epoch_seconds": float(
            sum(float(row["epoch_seconds"]) for row in training_history)
        ),
        "checkpoint_mean_validation_ir_auroc": checkpoint[
            "best_selection_score"
        ],
        "previous_joint_checkpoint": previous_status,
        "selection_textures": config["selection"]["textures"],
        "thresholds_cross_validated_on_selection_conditions": thresholds,
        "thresholds_cross_validated_on_patch_copy_for_final_metrics": patchcopy_thresholds,
        "selection_operating_point_summary": selection_operating,
        "checkpoint_thresholds_by_fpr": current_checkpoint_thresholds,
        "patch_copy": {
            "condition_count": 12,
            "auroc_bootstrap_by_model_point_region_occluder_level_photometry": per_model_auc,
            "aggregate_auroc_bootstrap_by_model_point_region_level_photometry": aggregate_auroc,
            "auroc_csv": "patch_copy_auroc.csv",
            "operating_points": {
                model_name: per_model_auc[model_name]["operating_points"]
                for model_name in models
            },
            "aggregate_cross_validated_operating_points": aggregate_operating_points,
            "regional_specificity_auroc_vs_clean": specificity,
            "dose_response_summary": "dose_response_summary.csv",
            "dose_response_plot": str(dose_plot),
        },
        "clean_image_false_alerts_at_5_percent_threshold": clean_alerts,
        "manual_real_validation": manual,
        "heatmap_identity_check": identity,
        "success_criterion": {
            "nose_usable": verdicts["nose"]["verdict"] == "UTILISABLE",
            "mouth_usable": verdicts["mouth"]["verdict"] == "UTILISABLE",
            "clean_false_alarm_rate_le_10_percent": clean_pass,
            "heatmap_identity_passed": passes_identity,
            "success": success,
            "verdict": "SUCCESS" if success else "PARTIAL_FAILURE",
            "missing_conditions": [
                label
                for label, passed in (
                    ("nose UTILISABLE", verdicts["nose"]["verdict"] == "UTILISABLE"),
                    ("mouth UTILISABLE", verdicts["mouth"]["verdict"] == "UTILISABLE"),
                    ("clean false-alert rate <= 10%", clean_pass),
                    ("heatmap identity <= 1e-6", passes_identity),
                )
                if not passed
            ],
        },
        "regional_verdicts": verdicts,
        "preview_files": preview_paths,
        "manual_validation_limits": (
            "Validation labels are descriptive only: there are no covered nose "
            "examples and only six partial/covered mouth examples."
        ),
        "anomalies": [
            "The first automatic evaluation invocation failed before patch_copy "
            "metrics or manual-label access: KeyError: slice(0, 16, None). "
            "Flattened variants are now grouped by complete validation-image "
            "conditions.",
            "Per-occluder-region AUROC strata can contain only one class. The "
            "final AUROC and regional verdict therefore also pool the three "
            "occluder-region conditions at fixed level and photometry, matching "
            "the validation selection aggregation. This correction uses saved "
            "final predictions and does not change model selection or thresholds."
        ],
        "texture_implementation_mapping": {
            "requested": "patch_copy",
            "existing_occlusion_helper": "image_patch",
        },
        "limits": [
            "45 validation images only.",
            "Synthetic occlusions are not real blankets or hands.",
            "Synthetic placement uses ground-truth landmarks for face-region occlusions.",
            "The manual real-label sample is too small to establish real-world performance.",
        ],
        "manual_labels_used_for_training_or_selection": False,
        "files": [
            "train_log.txt",
            "history.csv",
            "smoke_results.json",
            "training_result.json",
            "best_validation_selection.json",
            "heatmap_identity.json",
            "loss.png",
            "auroc.png",
            "patch_copy_per_image.csv",
            "patch_copy_auroc.csv",
            "dose_response_per_image.csv",
            "dose_response_summary.csv",
            "clean_scores_per_image.csv",
            "manual_real_labels_per_image.csv",
            "final_visibility_evaluation.json",
            "previews/",
            "weights/face_vis_frozen_best.pth",
            "weights/face_vis_frozen_last.pth",
            "weights/face_vis_frozen_smoke.pth",
            "configs/face_visibility_frozen.json",
            "src/face/hrnet_vis_frozen.py",
            "src/face/train_visibility_frozen.py",
            "scripts/face/train_visibility_frozen.py",
            "scripts/face/eval_visibility_frozen.py",
            "tests/test_face_visibility_frozen.py",
        ],
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False))
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(ROOT / "configs" / "face_visibility_frozen.json"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args(argv)
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("--device cuda requested, but CUDA is unavailable")
    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = ROOT / config_path
    config = json.loads(config_path.read_text(encoding="utf-8"))
    evaluate_final(config, ROOT, torch.device(args.device))


if __name__ == "__main__":
    main()
