"""Evaluate synthetic occlusion visibility scores on InfAnFace validation only."""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
os.environ.setdefault(
    "MPLCONFIGDIR",
    str(PROJECT_ROOT / "reports" / "face_obstruction" / ".mplconfig"),
)

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from src.data.infanface_loader import landmarks
from src.data.phase2c_common import image_tensor
from src.face.dataset import FaceCropDataset
from src.face.heatmap import decode_heatmaps, nme
from src.face.hrnet import build_hrnet_w18, load_pretrained
from src.face.occlusion import (
    LEVELS,
    PHOTOMETRIES,
    REGION_POINTS,
    TEXTURES,
    apply_photometry,
    condition_rng,
    coverage_label,
    generate_occlusion,
)


OUT_DIR = PROJECT_ROOT / "reports" / "face_obstruction"
WEIGHTS = {
    "finetuned": PROJECT_ROOT / "weights" / "face_hrnet_best.pth",
    "baseline": PROJECT_ROOT / "weights" / "HR18-300W.pth",
}
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
SEED = 2026
BOOTSTRAP_ITERATIONS = 1000
REGIONS = ("nose", "mouth", "lower_face")
SCORE_TYPES = ("confidence", "sharpness")
ATTRIBUTES = ("occluded", "turned", "tilted", "expressive")


def build_conditions():
    conditions = [
        {
            "condition_id": f"clean_{photometry}",
            "region": "clean",
            "texture": "none",
            "level": "clean",
            "photometry": photometry,
        }
        for photometry in PHOTOMETRIES
    ]
    for region in REGIONS:
        for texture in TEXTURES:
            for level in LEVELS:
                for photometry in PHOTOMETRIES:
                    conditions.append(
                        {
                            "condition_id": (
                                f"{region}_{texture}_{level}_{photometry}"
                            ),
                            "region": region,
                            "texture": texture,
                            "level": level,
                            "photometry": photometry,
                        }
                    )
    if len(conditions) != 38:
        raise RuntimeError(f"Expected 38 conditions, found {len(conditions)}")
    return conditions


def load_models():
    models = {}
    fine = build_hrnet_w18(68).cpu().eval()
    checkpoint = torch.load(
        WEIGHTS["finetuned"], map_location="cpu", weights_only=True
    )
    state = checkpoint.get("model_state_dict")
    if not isinstance(state, dict):
        raise TypeError("Fine-tuned checkpoint is missing model_state_dict")
    incompatible = fine.load_state_dict(state, strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(f"Fine-tuned strict load failed: {incompatible}")
    models["finetuned"] = fine
    baseline = build_hrnet_w18(68).cpu().eval()
    loaded = load_pretrained(baseline, WEIGHTS["baseline"])
    if loaded["missing_keys"] or loaded["unexpected_keys"]:
        raise RuntimeError("Baseline checkpoint did not load strictly")
    models["baseline"] = baseline
    return models


def _attribute_value(value, name):
    number = float(value)
    if number not in (0.0, 1.0):
        raise ValueError(f"Invalid {name} attribute value: {value!r}")
    return int(number)


def _prepare_variants(image, points, sample_id, conditions):
    variants = []
    for condition in conditions:
        rng = condition_rng(SEED, sample_id, condition["condition_id"])
        if condition["region"] == "clean":
            transformed = apply_photometry(image, condition["photometry"], rng)
            mask = np.zeros(image.shape[:2], dtype=bool)
            point_covered = np.zeros(68, dtype=bool)
            fractions = {name: 0.0 for name in REGION_POINTS}
            mask_fraction = 0.0
        else:
            generated_seed = int(rng.integers(0, np.iinfo(np.int64).max))
            result = generate_occlusion(
                image,
                points,
                condition["region"],
                condition["texture"],
                condition["level"],
                condition["photometry"],
                seed=generated_seed,
            )
            transformed = result["image"]
            mask = result["mask"]
            point_covered = result["point_covered"]
            fractions = result["fractions"]
            mask_fraction = result["occluder_area_fraction"]
        variants.append(
            {
                **condition,
                "image": transformed,
                "occluder_mask": mask,
                "point_covered": point_covered,
                "fractions": fractions,
                "occluder_area_fraction": mask_fraction,
            }
        )
    return variants


def _point_sharpness(heatmaps):
    maps = np.asarray(heatmaps, dtype=np.float64)
    flat_indices = maps.reshape(len(maps), -1).argmax(axis=1)
    scores = np.full(len(maps), np.nan, dtype=np.float64)
    height, width = maps.shape[-2:]
    for index, flat in enumerate(flat_indices):
        y, x = divmod(int(flat), width)
        total = float(maps[index].sum())
        if abs(total) <= 1e-12:
            continue
        y0, y1 = max(0, y - 2), min(height, y + 3)
        x0, x1 = max(0, x - 2), min(width, x + 3)
        scores[index] = float(maps[index, y0:y1, x0:x1].sum() / total)
    return scores


def _region_mean(values, indices):
    selected = np.asarray(values, dtype=np.float64)[list(indices)]
    finite = np.isfinite(selected)
    return float(selected[finite].mean()) if finite.any() else None


def _evaluate():
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    for path in WEIGHTS.values():
        if not path.is_file():
            raise FileNotFoundError(path)

    dataset = FaceCropDataset("validation", out_size=256, margin=1.3, augment=False)
    if len(dataset) != 45:
        raise ValueError(f"Expected 45 validation images, found {len(dataset)}")
    conditions = build_conditions()
    models = load_models()
    records = []
    preview_data = {}
    inference_started = time.perf_counter()

    for image_index in range(len(dataset)):
        sample = dataset[image_index]
        metadata = sample["metadata"]
        sample_id = str(metadata["sample_id"])
        row = dataset.dataset.rows[image_index]
        label = dataset.dataset.labels.iloc[int(row["label_row"])]
        attributes = {
            key: _attribute_value(label[key], key) for key in ATTRIBUTES
        }
        image = np.rint(
            np.moveaxis(sample["image"].numpy(), 0, -1) * 255.0
        ).clip(0, 255).astype(np.uint8)
        points = sample["keypoints_crop"].numpy().astype(np.float32)
        valid = sample["loss_mask"].numpy().astype(bool)
        if not valid[36] or not valid[45]:
            raise ValueError(f"Interocular points invalid for {sample_id}")
        variants = _prepare_variants(image, points, sample_id, conditions)
        batch = torch.stack([image_tensor(item["image"]) for item in variants])
        normalized = (batch - MEAN) / STD

        for model_name, model in models.items():
            for start in range(0, len(variants), 8):
                stop = min(start + 8, len(variants))
                with torch.inference_mode():
                    heatmaps = model(normalized[start:stop]).detach().cpu().numpy()
                predictions, confidences = decode_heatmaps(
                    heatmaps, input_size=256
                )
                for local_index, condition_index in enumerate(range(start, stop)):
                    variant = variants[condition_index]
                    maps = heatmaps[local_index]
                    confidence = confidences[local_index]
                    sharpness = _point_sharpness(maps)
                    prediction = predictions[local_index]
                    fractions = variant["fractions"]
                    record = {
                        "model": model_name,
                        "sample_id": sample_id,
                        "image": str(metadata["image"]),
                        "condition_id": variant["condition_id"],
                        "condition_region": variant["region"],
                        "texture": variant["texture"],
                        "level": variant["level"],
                        "photometry": variant["photometry"],
                        "occluder_area_fraction": variant["occluder_area_fraction"],
                        "covered_landmark_indices": json.dumps(
                            np.flatnonzero(variant["point_covered"]).tolist()
                        ),
                        "nme": nme(prediction, points, valid),
                        **attributes,
                    }
                    for region, indices in REGION_POINTS.items():
                        fraction = fractions[region]
                        record[f"coverage_{region}"] = fraction
                        record[f"label_{region}"] = coverage_label(fraction)
                        record[f"confidence_{region}"] = _region_mean(
                            confidence, indices
                        )
                        record[f"sharpness_{region}"] = _region_mean(
                            sharpness, indices
                        )
                    records.append(record)

                    if (
                        model_name == "finetuned"
                        and variant["texture"] == "fabric"
                        and variant["level"] in LEVELS
                    ):
                        preview_data[
                            (sample_id, variant["condition_id"])
                        ] = {
                            "image": variant["image"],
                            "mask": variant["occluder_mask"],
                            "points": prediction,
                            "confidence": confidence,
                            "record": record,
                        }

    elapsed = time.perf_counter() - inference_started
    return dataset, records, preview_data, elapsed


def _auc(labels, scores):
    labels = np.asarray(labels, dtype=bool)
    scores = np.asarray(scores, dtype=np.float64)
    positives = int(labels.sum())
    negatives = len(labels) - positives
    if positives == 0 or negatives == 0 or not np.isfinite(scores).all():
        return None
    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    ranks = np.empty(len(scores), dtype=np.float64)
    start = 0
    while start < len(scores):
        end = start + 1
        while end < len(scores) and sorted_scores[end] == sorted_scores[start]:
            end += 1
        ranks[order[start:end]] = (start + 1 + end) / 2.0
        start = end
    positive_rank_sum = ranks[labels].sum()
    return float(
        (positive_rank_sum - positives * (positives + 1) / 2)
        / (positives * negatives)
    )


def _filtered_binary_rows(records, model, photometry, region, level, score_key):
    selected = [
        row
        for row in records
        if row["model"] == model
        and row["photometry"] == photometry
        and row["level"] == level
        and row[f"label_{region}"] in ("positive", "negative")
        and row[score_key] is not None
        and np.isfinite(float(row[score_key]))
    ]
    return selected


def _bootstrap_auc(rows, score_key, iterations, rng):
    grouped = {}
    for row in rows:
        grouped.setdefault(row["sample_id"], ([], []))
        labels, scores = grouped[row["sample_id"]]
        labels.append(row["_positive"])
        scores.append(float(row[score_key]))
    sample_ids = sorted(grouped)
    point_labels = [value for row in rows for value in [row["_positive"]]]
    point_scores = [-float(row[score_key]) for row in rows]
    estimate = _auc(point_labels, point_scores)
    if estimate is None:
        return None, None, None, 0
    bootstrap = []
    for _ in range(iterations):
        selected_ids = rng.choice(sample_ids, size=len(sample_ids), replace=True)
        labels, scores = [], []
        for sample_id in selected_ids:
            image_labels, image_scores = grouped[sample_id]
            labels.extend(image_labels)
            scores.extend([-score for score in image_scores])
        value = _auc(labels, scores)
        if value is not None:
            bootstrap.append(value)
    if not bootstrap:
        return estimate, None, None, 0
    low, high = np.percentile(bootstrap, [2.5, 97.5])
    return estimate, float(low), float(high), len(bootstrap)


def _auroc_metrics(records):
    rng = np.random.default_rng(SEED)
    output = []
    for model in WEIGHTS:
        for photometry in PHOTOMETRIES:
            for region in REGIONS:
                for level in LEVELS:
                    for score_type in SCORE_TYPES:
                        score_key = f"{score_type}_{region}"
                        rows = _filtered_binary_rows(
                            records, model, photometry, region, level, score_key
                        )
                        for row in rows:
                            row["_positive"] = (
                                row[f"label_{region}"] == "positive"
                            )
                        estimate, low, high, valid = _bootstrap_auc(
                            rows, score_key, BOOTSTRAP_ITERATIONS, rng
                        )
                        status_counts = {
                            status: sum(
                                1
                                for row in records
                                if row["model"] == model
                                and row["photometry"] == photometry
                                and row["level"] == level
                                and row[f"label_{region}"] == status
                            )
                            for status in ("positive", "negative", "ambiguous")
                        }
                        output.append(
                            {
                                "model": model,
                                "photometry": photometry,
                                "region": region,
                                "level": level,
                                "score": score_type,
                                "n_positive": status_counts["positive"],
                                "n_negative": status_counts["negative"],
                                "n_ambiguous": status_counts["ambiguous"],
                                "auroc_low_score_detects_covered": estimate,
                                "ci95_low": low,
                                "ci95_high": high,
                                "bootstrap_valid": valid,
                            }
                        )
    for row in records:
        row.pop("_positive", None)
    return output


def _select_threshold(negative_scores, false_alarm_target):
    values = np.sort(np.asarray(negative_scores, dtype=np.float64))
    if not len(values):
        return None
    max_alarms = int(np.floor(false_alarm_target * len(values) + 1e-12))
    if max_alarms == 0:
        return float(np.nextafter(values[0], -np.inf))
    candidates = np.unique(values)
    chosen = None
    for candidate in candidates:
        if int(np.count_nonzero(values <= candidate)) <= max_alarms:
            chosen = float(candidate)
        else:
            break
    return chosen


def _cross_validated_operating_points(records):
    output = []
    sorted_ids = sorted({row["sample_id"] for row in records})
    fold_by_id = {sample_id: index % 5 for index, sample_id in enumerate(sorted_ids)}
    for model in WEIGHTS:
        for photometry in PHOTOMETRIES:
            for region in REGIONS:
                for level in LEVELS:
                    for score_type in SCORE_TYPES:
                        score_key = f"{score_type}_{region}"
                        rows = _filtered_binary_rows(
                            records, model, photometry, region, level, score_key
                        )
                        if not rows:
                            continue
                        for target in (0.05, 0.01):
                            heldout_labels, heldout_scores = [], []
                            fold_thresholds = []
                            thresholds_by_fold = {}
                            fold_rates = []
                            for fold in range(5):
                                train = [
                                    row for row in rows
                                    if fold_by_id[row["sample_id"]] != fold
                                ]
                                test = [
                                    row for row in rows
                                    if fold_by_id[row["sample_id"]] == fold
                                ]
                                negatives = [
                                    float(row[score_key]) for row in train
                                    if row[f"label_{region}"] == "negative"
                                ]
                                threshold = _select_threshold(negatives, target)
                                if threshold is None:
                                    continue
                                fold_thresholds.append(threshold)
                                thresholds_by_fold[fold] = threshold
                                fold_neg_test = [
                                    float(row[score_key]) for row in test
                                    if row[f"label_{region}"] == "negative"
                                ]
                                fold_pos_test = [
                                    float(row[score_key]) for row in test
                                    if row[f"label_{region}"] == "positive"
                                ]
                                fold_rates.append(
                                    {
                                        "false_alarm_rate": (
                                            float(np.mean(np.asarray(fold_neg_test) <= threshold))
                                            if fold_neg_test else None
                                        ),
                                        "recall": (
                                            float(np.mean(np.asarray(fold_pos_test) <= threshold))
                                            if fold_pos_test else None
                                        ),
                                    }
                                )
                            if not fold_thresholds:
                                continue
                            predictions = np.asarray(
                                [
                                    float(row[score_key]) <= thresholds_by_fold[
                                        fold_by_id[row["sample_id"]]
                                    ]
                                    for row in rows
                                ],
                                dtype=bool,
                            )
                            actual_labels = np.asarray(
                                [
                                    row[f"label_{region}"] == "positive"
                                    for row in rows
                                ],
                                dtype=bool,
                            )
                            negatives_test = ~actual_labels
                            output.append(
                                {
                                    "model": model,
                                    "photometry": photometry,
                                    "region": region,
                                    "level": level,
                                    "score": score_type,
                                    "target_false_alarm_rate": target,
                                    "n_test_positive": int(actual_labels.sum()),
                                    "n_test_negative": int(negatives_test.sum()),
                                    "cross_validated_false_alarm_rate": (
                                        float(predictions[negatives_test].mean())
                                        if negatives_test.any() else None
                                    ),
                                    "cross_validated_recall": (
                                        float(predictions[actual_labels].mean())
                                        if actual_labels.any() else None
                                    ),
                                    "mean_fold_threshold": float(
                                        np.mean(fold_thresholds)
                                    ),
                                    "folds_used": len(fold_thresholds),
                                    "fold_rates": fold_rates,
                                }
                            )
    return output


def _specificity_metrics(records):
    rng = np.random.default_rng(SEED)
    output = []
    for model in WEIGHTS:
        for photometry in PHOTOMETRIES:
            for region, other in (("nose", "mouth"), ("mouth", "nose")):
                clean = [
                    row for row in records
                    if row["model"] == model
                    and row["condition_region"] == "clean"
                    and row["photometry"] == photometry
                ]
                for level in LEVELS:
                    other_only = [
                        row for row in records
                        if row["model"] == model
                        and row["condition_region"] == other
                        and row["level"] == level
                        and row["photometry"] == photometry
                        and row[f"coverage_{other}"] >= 0.5
                        and row[f"coverage_{region}"] < 0.1
                    ]
                    for score_type in SCORE_TYPES:
                        score_key = f"{score_type}_{region}"
                        paired = [
                            {
                                "sample_id": row["sample_id"],
                                "score": row[score_key],
                                "positive": True,
                            }
                            for row in other_only
                            if row[score_key] is not None
                        ] + [
                            {
                                "sample_id": row["sample_id"],
                                "score": row[score_key],
                                "positive": False,
                            }
                            for row in clean
                            if row[score_key] is not None
                        ]
                        auc_rows = [
                            {
                                "sample_id": row["sample_id"],
                                "score": row["score"],
                                "_positive": row["positive"],
                            }
                            for row in paired
                        ]
                        estimate, low, high, valid = _bootstrap_auc(
                            auc_rows,
                            "score",
                            BOOTSTRAP_ITERATIONS,
                            rng,
                        )
                        output.append(
                            {
                                "model": model,
                                "photometry": photometry,
                                "level": level,
                                "score_region": region,
                                "other_region_covered": other,
                                "score": score_type,
                                "n_other_only": len(other_only),
                                "n_clean": len(clean),
                                "auroc_other_region_vs_clean": estimate,
                                "ci95_low": low,
                                "ci95_high": high,
                                "bootstrap_valid": valid,
                            }
                        )
    return output


def _condition_nme(records):
    output = []
    keys = ("model", "condition_id", "condition_region", "texture", "level", "photometry")
    grouped = {}
    for row in records:
        grouped.setdefault(tuple(row[key] for key in keys), []).append(float(row["nme"]))
    for key_values, values in sorted(grouped.items()):
        array = np.asarray(values, dtype=np.float64)
        output.append(
            {
                **dict(zip(keys, key_values)),
                "n": int(len(array)),
                "nme_mean": float(array.mean()),
                "nme_median": float(np.median(array)),
                "nme_p90": float(np.percentile(array, 90)),
                "nme_max": float(array.max()),
            }
        )
    return output


def _dose_response(records):
    output = []
    for model in WEIGHTS:
        for photometry in PHOTOMETRIES:
            for region in REGIONS:
                selected = [
                    row for row in records
                    if row["model"] == model
                    and row["photometry"] == photometry
                    and row["confidence_" + region] is not None
                ]
                bins = {}
                for row in selected:
                    fraction = float(row["coverage_" + region])
                    bin_index = min(9, int(fraction * 10))
                    bins.setdefault(bin_index, []).append(
                        (fraction, float(row["confidence_" + region]))
                    )
                for bin_index, pairs in sorted(bins.items()):
                    output.append(
                        {
                            "model": model,
                            "photometry": photometry,
                            "region": region,
                            "coverage_bin": f"{bin_index / 10:.1f}-{(bin_index + 1) / 10:.1f}",
                            "coverage_fraction_mean": float(
                                np.mean([pair[0] for pair in pairs])
                            ),
                            "confidence_mean": float(
                                np.mean([pair[1] for pair in pairs])
                            ),
                            "n_image_conditions": len(pairs),
                        }
                    )
    return output


def _natural_control(records):
    output = []
    for model in WEIGHTS:
        clean = [
            row for row in records
            if row["model"] == model
            and row["condition_id"] == "clean_color"
        ]
        for region in ("nose", "mouth"):
            for score_type in SCORE_TYPES:
                score_key = f"{score_type}_{region}"
                negative_scores = [
                    float(row[score_key]) for row in clean
                    if row["occluded"] == 0 and row[score_key] is not None
                ]
                positive_scores = [
                    float(row[score_key]) for row in clean
                    if row["occluded"] == 1 and row[score_key] is not None
                ]
                auc = _auc(
                    [True] * len(positive_scores) + [False] * len(negative_scores),
                    [-value for value in positive_scores + negative_scores],
                )
                output.append(
                    {
                        "model": model,
                        "region": region,
                        "score": score_type,
                        "attribute": "occluded",
                        "n_occluded_1": len(positive_scores),
                        "n_occluded_0": len(negative_scores),
                        "mean_occluded_1": (
                            float(np.mean(positive_scores)) if positive_scores else None
                        ),
                        "mean_occluded_0": (
                            float(np.mean(negative_scores)) if negative_scores else None
                        ),
                        "auroc_lower_score_predicts_occluded_attribute": auc,
                    }
                )
    return output


def _clean_attribute_scores(records):
    output = []
    for model in WEIGHTS:
        for photometry in PHOTOMETRIES:
            clean = [
                row for row in records
                if row["model"] == model
                and row["condition_region"] == "clean"
                and row["photometry"] == photometry
            ]
            for attribute in ("turned", "tilted", "expressive"):
                for value in (0, 1):
                    subset = [row for row in clean if row[attribute] == value]
                    for region in ("nose", "mouth"):
                        for score_type in SCORE_TYPES:
                            scores = [
                                float(row[f"{score_type}_{region}"])
                                for row in subset
                                if row[f"{score_type}_{region}"] is not None
                            ]
                            output.append(
                                {
                                    "model": model,
                                    "photometry": photometry,
                                    "attribute": attribute,
                                    "attribute_value": value,
                                    "region": region,
                                    "score": score_type,
                                    "n": len(scores),
                                    "mean": float(np.mean(scores)) if scores else None,
                                    "median": float(np.median(scores)) if scores else None,
                                    "p10": float(np.percentile(scores, 10)) if scores else None,
                                    "min": float(np.min(scores)) if scores else None,
                                }
                            )
    return output


def _write_previews(preview_data):
    directory = OUT_DIR / "previews"
    directory.mkdir(parents=True, exist_ok=True)
    chosen = {}
    for region in REGIONS:
        for level in LEVELS:
            for photometry in PHOTOMETRIES:
                condition_id = (
                    f"{region}_fabric_{level}_{photometry}"
                )
                selected = next(
                    (
                        (key, value)
                        for key, value in preview_data.items()
                        if key[1] == condition_id
                    ),
                    None,
                )
                if selected is None:
                    raise RuntimeError(f"Missing preview condition {condition_id}")
                chosen[(region, level, photometry)] = selected
    files = []
    for (region, level, photometry), ((sample_id, _), item) in chosen.items():
        image = item["image"].copy()
        mask = item["mask"]
        overlay = image.copy()
        overlay[mask] = (0.55 * overlay[mask] + 0.45 * np.array([0, 255, 255])).astype(
            np.uint8
        )
        figure, axis = plt.subplots(figsize=(5, 5))
        axis.imshow(overlay)
        scatter = axis.scatter(
            item["points"][:, 0],
            item["points"][:, 1],
            c=item["confidence"],
            cmap="RdYlGn",
            vmin=float(np.nanpercentile(item["confidence"], 5)),
            vmax=float(np.nanpercentile(item["confidence"], 95)),
            s=16,
            edgecolors="black",
            linewidths=0.25,
        )
        record = item["record"]
        axis.set_title(
            f"{region} / {level} / {photometry}\n"
            f"NME={record['nme']:.3f} | nose={record['confidence_nose']:.3f} "
            f"mouth={record['confidence_mouth']:.3f}"
        )
        axis.set_xlim(-0.5, 255.5)
        axis.set_ylim(255.5, -0.5)
        axis.set_axis_off()
        figure.colorbar(scatter, ax=axis, fraction=0.046, pad=0.04, label="peak confidence")
        safe_id = re.sub(r"[^A-Za-z0-9._-]+", "_", sample_id)
        filename = f"{region}_{level}_{photometry}_{safe_id}.png"
        figure.savefig(directory / filename, dpi=130, bbox_inches="tight")
        plt.close(figure)
        files.append(filename)
    return files


def _write_csv(path, rows):
    if not rows:
        raise ValueError(f"Refusing to write an empty report: {path}")
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)


def _write_dose_curve(rows):
    figure, axis = plt.subplots(figsize=(8, 5))
    for model in WEIGHTS:
        for photometry in PHOTOMETRIES:
            for region in REGIONS:
                selected = sorted(
                    [
                        row for row in rows
                        if row["model"] == model
                        and row["photometry"] == photometry
                        and row["region"] == region
                    ],
                    key=lambda row: row["coverage_fraction_mean"],
                )
                if selected:
                    axis.plot(
                        [row["coverage_fraction_mean"] for row in selected],
                        [row["confidence_mean"] for row in selected],
                        marker="o",
                        label=f"{model}/{region}/{photometry}",
                    )
    axis.set_xlabel("Fraction of region landmarks covered")
    axis.set_ylabel("Mean peak heatmap confidence (lower may indicate covered)")
    axis.grid(True, alpha=0.25)
    axis.legend(fontsize=7, ncol=2)
    figure.tight_layout()
    figure.savefig(OUT_DIR / "dose_response_confidence.png", dpi=150)
    plt.close(figure)


def _read_per_image_csv(path):
    numeric_fields = {
        "nme",
        "occluder_area_fraction",
        *(f"coverage_{region}" for region in REGION_POINTS),
        *(f"{score}_{region}" for region in REGION_POINTS for score in SCORE_TYPES),
    }
    records = []
    with path.open(newline="", encoding="utf-8") as stream:
        for raw in csv.DictReader(stream):
            row = dict(raw)
            for key in numeric_fields:
                row[key] = float(row[key]) if row.get(key, "") else None
            for attribute in ATTRIBUTES:
                row[attribute] = int(row[attribute])
            records.append(row)
    if not records:
        raise ValueError(f"No records in existing per-image report: {path}")
    return records


def _enrich_point_labels(records):
    dataset = FaceCropDataset("validation", out_size=256, margin=1.3, augment=False)
    if len(dataset) != 45:
        raise ValueError(f"Expected 45 validation images, found {len(dataset)}")
    row_lookup = {
        (row["sample_id"], row["condition_id"], row["model"]): row
        for row in records
    }
    conditions = build_conditions()
    for image_index in range(len(dataset)):
        sample = dataset[image_index]
        sample_id = str(sample["metadata"]["sample_id"])
        image = np.rint(
            np.moveaxis(sample["image"].numpy(), 0, -1) * 255.0
        ).clip(0, 255).astype(np.uint8)
        points = sample["keypoints_crop"].numpy().astype(np.float32)
        variants = _prepare_variants(image, points, sample_id, conditions)
        for variant in variants:
            indices = np.flatnonzero(variant["point_covered"]).tolist()
            for model in WEIGHTS:
                row = row_lookup.get((sample_id, variant["condition_id"], model))
                if row is None:
                    raise ValueError(
                        f"Missing output row for {sample_id}/{variant['condition_id']}/{model}"
                    )
                row["covered_landmark_indices"] = json.dumps(indices)
                row["occluder_area_fraction"] = variant["occluder_area_fraction"]
    return records


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument(
        "--metrics-only",
        action="store_true",
        help="Recompute reports from per_image_conditions.csv without model inference",
    )
    args = parser.parse_args(argv)
    if args.batch_size != 8:
        # This experiment intentionally fixes inference batching for repeatability.
        parser.error("This experiment uses the fixed batch size of 8")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if args.metrics_only:
        prior = json.loads(
            (OUT_DIR / "occlusion_summary.json").read_text(encoding="utf-8")
        )
        records = _read_per_image_csv(OUT_DIR / "per_image_conditions.csv")
        records = _enrich_point_labels(records)
        dataset_count = int(prior["validation_images"])
        elapsed = float(prior["evaluation_seconds"])
        previews = prior["previews"]
    else:
        dataset, records, preview_data, elapsed = _evaluate()
        dataset_count = len(dataset)
        previews = _write_previews(preview_data)

    auroc = _auroc_metrics(records)
    operating_points = _cross_validated_operating_points(records)
    specificity = _specificity_metrics(records)
    condition_errors = _condition_nme(records)
    dose = _dose_response(records)
    natural = _natural_control(records)
    clean_attributes = _clean_attribute_scores(records)

    verdicts = []
    for model in WEIGHTS:
        for region in ("nose", "mouth"):
            metric = next(
                row for row in auroc
                if row["model"] == model
                and row["photometry"] == "ir_like"
                and row["region"] == region
                and row["level"] == "full"
                and row["score"] == "confidence"
            )
            point = next(
                row for row in operating_points
                if row["model"] == model
                and row["photometry"] == "ir_like"
                and row["region"] == region
                and row["level"] == "full"
                and row["score"] == "confidence"
                and row["target_false_alarm_rate"] == 0.05
            )
            auc = metric["auroc_low_score_detects_covered"]
            recall = point["cross_validated_recall"]
            if auc is not None and auc >= 0.90 and recall is not None and recall >= 0.80:
                verdict = "UTILISABLE_SEULE"
            elif auc is not None and auc < 0.75:
                verdict = "INSUFFISANTE_SEULE"
            else:
                verdict = "PARTIELLE"
            verdicts.append(
                {
                    "model": model,
                    "region": region,
                    "condition": "full_ir_like",
                    "confidence_auroc": auc,
                    "recall_at_5_percent_false_alarms": recall,
                    "verdict": verdict,
                }
            )

    _write_csv(OUT_DIR / "per_image_conditions.csv", records)
    _write_csv(OUT_DIR / "auroc_metrics.csv", auroc)
    _write_csv(OUT_DIR / "cross_validated_operating_points.csv", operating_points)
    _write_csv(OUT_DIR / "regional_specificity.csv", specificity)
    _write_csv(OUT_DIR / "condition_nme.csv", condition_errors)
    _write_csv(OUT_DIR / "dose_response.csv", dose)
    _write_csv(OUT_DIR / "natural_occluded_attribute.csv", natural)
    _write_csv(OUT_DIR / "clean_attribute_scores.csv", clean_attributes)
    _write_dose_curve(dose)

    summary = {
        "role": "validation",
        "test_partition_read": False,
        "validation_images": dataset_count,
        "conditions_per_image": len(build_conditions()),
        "synthetic_image_conditions": dataset_count * len(build_conditions()),
        "models": list(WEIGHTS),
        "seed": SEED,
        "bootstrap_iterations": BOOTSTRAP_ITERATIONS,
        "fold_protocol": (
            "sample_id sorted lexicographically; fold = sorted index modulo 5; "
            "all conditions of an image remain in one fold"
        ),
        "evaluation_seconds": elapsed,
        "auroc": auroc,
        "cross_validated_operating_points": operating_points,
        "regional_specificity": specificity,
        "condition_nme": condition_errors,
        "dose_response": dose,
        "natural_occluded_attribute": natural,
        "clean_attribute_scores": clean_attributes,
        "predeclared_verdicts": verdicts,
        "previews": previews,
        "files": [
            "per_image_conditions.csv",
            "auroc_metrics.csv",
            "cross_validated_operating_points.csv",
            "regional_specificity.csv",
            "condition_nme.csv",
            "dose_response.csv",
            "dose_response_confidence.png",
            "natural_occluded_attribute.csv",
            "clean_attribute_scores.csv",
            "previews/",
        ],
        "limitations": [
            "Only 45 validation faces are evaluated.",
            "Occlusions are synthetic overlays, not real blankets or hands.",
            "Occluder placement uses ground-truth landmarks and is not detector-driven.",
        ],
    }
    (OUT_DIR / "occlusion_summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
