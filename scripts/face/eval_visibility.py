"""Evaluate the frozen visibility model on validation and manual labels only."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from src.data.phase2c_common import image_tensor
from src.face.dataset import FaceCropDataset
from src.face.heatmap import decode_heatmaps, nme
from src.face.hrnet import build_hrnet_w18, load_pretrained
from src.face.hrnet_vis import HRNetWithVisibility
from src.face.occlusion import REGION_POINTS, condition_rng, generate_occlusion
from src.face.train_visibility import (
    _coverage_status,
    _region_fraction,
    normalize_images,
    selection_fold_ids,
)


MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
OUTPUT_DIR = ROOT / "reports" / "face_visibility" / "model_training"
REAL_LABELS = ROOT / "reports" / "face_visibility" / "real_labels.csv"


def _auc(labels, score_covered):
    labels = np.asarray(labels, dtype=bool)
    scores = np.asarray(score_covered, dtype=np.float64)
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
        (ranks[labels].sum() - positives * (positives + 1) / 2)
        / (positives * negatives)
    )


def _bootstrap_auc(labels, scores, iterations, seed, sample_ids=None):
    labels = np.asarray(labels, dtype=bool)
    scores = np.asarray(scores, dtype=np.float64)
    estimate = _auc(labels, scores)
    if estimate is None:
        return {"auroc": None, "ci95_low": None, "ci95_high": None, "valid": 0}
    rng = np.random.default_rng(seed)
    if sample_ids is None:
        groups = [np.asarray([index], dtype=np.int64) for index in range(len(labels))]
    else:
        by_sample = {}
        for index, sample_id in enumerate(sample_ids):
            by_sample.setdefault(sample_id, []).append(index)
        groups = [
            np.asarray(by_sample[sample_id], dtype=np.int64)
            for sample_id in sorted(by_sample)
        ]
    values = []
    for _ in range(int(iterations)):
        chosen_groups = rng.integers(0, len(groups), size=len(groups))
        draw = np.concatenate([groups[index] for index in chosen_groups])
        value = _auc(labels[draw], scores[draw])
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
        points = sample["keypoints_crop"].numpy().astype(np.float32)
        valid = sample["loss_mask"].numpy().astype(bool)
        items.append(
            {
                "sample_id": str(sample["metadata"]["sample_id"]),
                "image_name": str(row["image"]),
                "image": image,
                "points": points,
                "valid": valid,
                "heatmaps": sample["heatmaps"],
                "target_weight": sample["target_weight"],
                "attributes": {
                    name: int(float(row[name]))
                    for name in ("turned", "tilted", "expressive", "occluded")
                },
            }
        )
    return dataset, items


def _load_models(best_checkpoint, baseline_checkpoint, config, device):
    model = HRNetWithVisibility(
        int(config["model"]["num_landmarks"]),
        visible_bias=float(config["model"]["visible_bias"]),
    ).to(device).eval()
    checkpoint = torch.load(best_checkpoint, map_location="cpu", weights_only=True)
    incompatible = model.load_state_dict(
        checkpoint["model_state_dict"], strict=True
    )
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(f"Visibility checkpoint mismatch: {incompatible}")
    baseline = build_hrnet_w18(68).to(device).eval()
    load_pretrained(baseline, baseline_checkpoint)
    return model, baseline, checkpoint


@torch.inference_mode()
def _get_clean_predictions(items, model, baseline, device, batch_size):
    records = {}
    nmes = []
    for start in range(0, len(items), batch_size):
        subset = items[start:start + batch_size]
        batch = torch.stack(
            [
                torch.from_numpy(item["image"].transpose(2, 0, 1)).float().div(255)
                for item in subset
            ]
        ).to(device)
        normalized = normalize_images(batch)
        heatmaps, logits = model(normalized)
        old_heatmaps = baseline(normalized)
        predictions, _ = decode_heatmaps(
            heatmaps.detach().cpu().numpy(), input_size=256
        )
        old_predictions, old_confidence = decode_heatmaps(
            old_heatmaps.detach().cpu().numpy(), input_size=256
        )
        probabilities = torch.sigmoid(logits).cpu().numpy()
        for offset, item in enumerate(subset):
            nmes.append(nme(predictions[offset], item["points"], item["valid"]))
            record = {
                "sample_id": item["sample_id"],
                "image": item["image_name"],
                "nme_clean": nmes[-1],
                "new_probability_visible_nose": float(
                    probabilities[offset, list(REGION_POINTS["nose"])].mean()
                ),
                "new_probability_visible_mouth": float(
                    probabilities[offset, list(REGION_POINTS["mouth"])].mean()
                ),
                "old_confidence_nose": float(
                    old_confidence[offset, list(REGION_POINTS["nose"])].mean()
                ),
                "old_confidence_mouth": float(
                    old_confidence[offset, list(REGION_POINTS["mouth"])].mean()
                ),
                "attributes": item["attributes"],
            }
            records[item["sample_id"]] = record
    return records, {
        "n": len(nmes),
        "mean": float(np.mean(nmes)),
        "median": float(np.median(nmes)),
        "p90": float(np.percentile(nmes, 90)),
        "max": float(np.max(nmes)),
    }


@torch.inference_mode()
def _evaluate_patch_copy(items, model, config, device, batch_size):
    conditions = [
        region
        for region in config["final_evaluation"]["regions"]
    ]
    records = []
    for region in conditions:
        variants = []
        targets = []
        for item in items:
            rng = condition_rng(
                int(config["seed"]),
                item["sample_id"],
                f"patch_copy:{region}:full:ir_like",
            )
            seed = int(rng.integers(0, np.iinfo(np.int64).max))
            result = generate_occlusion(
                item["image"],
                item["points"],
                region,
                "patch_copy",
                "full",
                "ir_like",
                seed=seed,
            )
            variants.append(result["image"])
            targets.append(result["point_covered"])
        for start in range(0, len(items), batch_size):
            stop = min(start + batch_size, len(items))
            images = torch.from_numpy(
                np.stack(variants[start:stop]).transpose(0, 3, 1, 2)
            ).float().div(255).to(device)
            heatmaps, logits = model(normalize_images(images))
            predictions, _ = decode_heatmaps(
                heatmaps.detach().cpu().numpy(), input_size=256
            )
            probabilities = torch.sigmoid(logits).cpu().numpy()
            for offset, item in enumerate(items[start:stop]):
                point_covered = targets[start + offset]
                coverage = {
                    name: _region_fraction(point_covered, name)
                    for name in REGION_POINTS
                }
                records.append(
                    {
                        "sample_id": item["sample_id"],
                        "occluder_region": region,
                        "texture": "patch_copy",
                        "level": "full",
                        "photometry": "ir_like",
                        "nme": nme(
                            predictions[offset], item["points"], item["valid"]
                        ),
                        "coverage": coverage,
                        "label": {
                            name: _coverage_status(value)
                            for name, value in coverage.items()
                        },
                        "prob_visible": {
                            name: float(
                                probabilities[
                                    offset, list(indices)
                                ].mean()
                            )
                            for name, indices in REGION_POINTS.items()
                        },
                    }
                )
    return records


def _patchcopy_metrics(records, checkpoint, items, config):
    iterations = int(config["final_evaluation"]["bootstrap_iterations"])
    result = {}
    thresholds = checkpoint.get("thresholds") or {}
    fold_by_id = selection_fold_ids(
        [item["sample_id"] for item in items],
        int(config["selection"]["folds"]),
    )
    for region in ("nose", "mouth"):
        selected = [
            row for row in records
            if row["label"][region] in ("positive", "negative")
        ]
        labels = [row["label"][region] == "positive" for row in selected]
        scores = [-row["prob_visible"][region] for row in selected]
        selected_ids = [row["sample_id"] for row in selected]
        auc = _bootstrap_auc(
            labels,
            scores,
            iterations,
            int(config["seed"]),
            sample_ids=selected_ids,
        )
        region_thresholds = thresholds.get(region, {})
        alerts = []
        true_positive, false_positive = 0, 0
        positive_count, negative_count = 0, 0
        for row in selected:
            threshold = region_thresholds.get(str(fold_by_id[row["sample_id"]]))
            if threshold is None:
                continue
            alert = row["prob_visible"][region] <= float(threshold)
            if row["label"][region] == "positive":
                positive_count += 1
                true_positive += int(alert)
            else:
                negative_count += 1
                false_positive += int(alert)
            alerts.append(alert)
        result[region] = {
            **auc,
            "n_positive": int(sum(labels)),
            "n_negative": int(len(labels) - sum(labels)),
            "false_alarm_rate_at_validation_5pct_threshold": (
                false_positive / negative_count if negative_count else None
            ),
            "recall_at_validation_5pct_threshold": (
                true_positive / positive_count if positive_count else None
            ),
            "threshold_source": "5-fold validation-only synthetic flat_gray/fabric",
        }
    return result


def _rank_ascending(records, score_key):
    ordered = sorted(
        records,
        key=lambda row: (float(row[score_key]), row["sample_id"]),
    )
    rank = {row["sample_id"]: index + 1 for index, row in enumerate(ordered)}
    return rank


def _read_real_labels(items):
    if not REAL_LABELS.is_file():
        raise FileNotFoundError(
            f"Manual validation labels are required for final evaluation: {REAL_LABELS}"
        )
    with REAL_LABELS.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        required = {"sample_id", "nose", "mouth", "annotateur", "note"}
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError("real_labels.csv has an unexpected schema")
        rows = list(reader)
    expected_ids = {item["sample_id"] for item in items}
    if len(rows) != 45 or {row["sample_id"] for row in rows} != expected_ids:
        raise ValueError(
            "Manual labels must contain exactly one row for each of the 45 "
            "validation sample_ids"
        )
    annotators = {row["annotateur"] for row in rows}
    if len(annotators) != 1:
        raise ValueError("This descriptive report expects one manual annotator")
    allowed = {"visible", "partial", "covered"}
    for row in rows:
        for region in ("nose", "mouth"):
            row[region] = row[region].strip().lower()
            if row[region] not in allowed:
                raise ValueError(
                    f"Unexpected manual {region} label {row[region]!r} for {row['sample_id']}"
                )
    return rows, next(iter(annotators))


def _manual_metrics(items, clean, labels, checkpoint, config):
    label_by_id = {row["sample_id"]: row for row in labels}
    all_records = []
    for item in items:
        sample_id = item["sample_id"]
        row = {
            "sample_id": sample_id,
            **clean[sample_id],
            "manual_nose": label_by_id[sample_id]["nose"],
            "manual_mouth": label_by_id[sample_id]["mouth"],
            "annotateur": label_by_id[sample_id]["annotateur"],
        }
        all_records.append(row)

    thresholds = checkpoint.get("thresholds") or {}
    fold_by_id = selection_fold_ids(
        [item["sample_id"] for item in items],
        int(config["selection"]["folds"]),
    )
    false_alerts = {}
    nose_false_alarm_by_attribute = {}
    for region in ("nose", "mouth"):
        positives = []
        negative_scores = []
        for row in all_records:
            label = row[f"manual_{region}"]
            if label in ("partial", "covered"):
                positives.append(row)
            elif label == "visible":
                negative_scores.append(row)
        if region == "mouth":
            scores = [-row["new_probability_visible_mouth"] for row in all_records]
            old_scores = [-row["old_confidence_mouth"] for row in all_records]
            actual = [
                row["manual_mouth"] in ("partial", "covered")
                for row in all_records
            ]
            auc = _bootstrap_auc(
                actual,
                scores,
                int(config["final_evaluation"]["bootstrap_iterations"]),
                int(config["seed"]),
            )
            old_auc = _bootstrap_auc(
                actual,
                old_scores,
                int(config["final_evaluation"]["bootstrap_iterations"]),
                int(config["seed"]) + 1,
            )
        else:
            auc = {
                "auroc": None,
                "ci95_low": None,
                "ci95_high": None,
                "valid": 0,
            }
            old_auc = dict(auc)
        alerts = []
        region_thresholds = thresholds.get(region, {})
        for row in all_records:
            threshold = region_thresholds.get(str(fold_by_id[row["sample_id"]]))
            alert = (
                threshold is not None
                and row[f"new_probability_visible_{region}"] <= float(threshold)
            )
            row[f"alert_{region}"] = bool(alert)
            if row[f"manual_{region}"] == "visible" and alert:
                alerts.append(row["sample_id"])
        false_alerts[region] = alerts
        if region == "nose":
            for attribute in ("turned", "tilted", "expressive", "occluded"):
                selected = [
                    row for row in all_records
                    if row["attributes"][attribute] in (0, 1)
                ]
                for value in (0, 1):
                    group = [
                        row for row in selected
                        if row["attributes"][attribute] == value
                    ]
                    nose_false_alarm_by_attribute[
                        f"{attribute}={value}"
                    ] = {
                        "n": len(group),
                        "false_alarms": sum(row["alert_nose"] for row in group),
                        "false_alarm_rate": (
                            float(np.mean([row["alert_nose"] for row in group]))
                            if group else None
                        ),
                    }

    new_ranks = _rank_ascending(
        all_records, "new_probability_visible_mouth"
    )
    old_ranks = _rank_ascending(all_records, "old_confidence_mouth")
    positive_cases = []
    for row in all_records:
        if row["manual_mouth"] in ("partial", "covered"):
            positive_cases.append(
                {
                    "sample_id": row["sample_id"],
                    "label": row["manual_mouth"],
                    "new_visibility_probability": row[
                        "new_probability_visible_mouth"
                    ],
                    "new_rank_lowest_is_most_occluded": new_ranks[row["sample_id"]],
                    "old_heatmap_confidence": row["old_confidence_mouth"],
                    "old_rank_lowest_is_most_occluded": old_ranks[row["sample_id"]],
                }
            )
    positive_cases.sort(key=lambda row: row["new_rank_lowest_is_most_occluded"])
    return {
        "annotator": next(iter(label_by_id.values()))["annotateur"],
        "sample_count": len(all_records),
        "nose": {
            "positive_count": sum(
                row["manual_nose"] in ("partial", "covered")
                for row in all_records
            ),
            "negative_count": sum(
                row["manual_nose"] == "visible" for row in all_records
            ),
            "auroc": None,
            "recall": None,
            "false_alarm_rate_by_attribute": nose_false_alarm_by_attribute,
        },
        "mouth": {
            "positive_count": sum(
                row["manual_mouth"] in ("partial", "covered")
                for row in all_records
            ),
            "partial_count": sum(
                row["manual_mouth"] == "partial" for row in all_records
            ),
            "covered_count": sum(
                row["manual_mouth"] == "covered" for row in all_records
            ),
            "negative_count": sum(
                row["manual_mouth"] == "visible" for row in all_records
            ),
            "auroc_low_visibility_predicts_covered": auc,
            "old_heatmap_confidence_auroc_low_predicts_covered": old_auc,
            "positive_case_ranks": positive_cases,
        },
        "false_alert_sample_ids": false_alerts,
        "descriptive_only": True,
        "manual_csv_used_for_training_or_selection": False,
        "per_sample": all_records,
    }


def _write_csv(path, rows):
    if not rows:
        raise ValueError(f"Cannot write empty report: {path}")
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(
            {
                key: json.dumps(value, ensure_ascii=False)
                if isinstance(value, (dict, list))
                else value
                for key, value in row.items()
            }
            for row in rows
        )


def evaluate_final(config, root=ROOT, device=torch.device("cpu")):
    seed = int(config["seed"])
    np.random.seed(seed)
    torch.manual_seed(seed)
    output_dir = Path(root) / config["paths"]["training_dir"]
    best_path = Path(root) / config["paths"]["best_checkpoint"]
    baseline_path = Path(root) / config["model"]["localization_checkpoint"]
    if not best_path.is_file():
        raise FileNotFoundError(best_path)
    items_dataset, items = _load_items(config)
    model, baseline, checkpoint = _load_models(
        best_path, baseline_path, config, device
    )
    clean_records, clean_nme_summary = _get_clean_predictions(
        items,
        model,
        baseline,
        device,
        int(config["training"]["batch_size"]),
    )
    synthetic = _evaluate_patch_copy(
        items,
        model,
        config,
        device,
        int(config["training"]["batch_size"]),
    )
    synthetic_metrics = _patchcopy_metrics(
        synthetic, checkpoint, items, config
    )
    selected_epoch = int(checkpoint["epoch"]) + 1
    selection_report_path = output_dir / "best_validation_selection.json"
    selection_report = json.loads(
        selection_report_path.read_text(encoding="utf-8")
    )
    fold_by_id = selection_fold_ids(
        [record["sample_id"] for record in items],
        int(config["selection"]["folds"]),
    )
    clean_any_alert_rate = float(
        np.mean(
            [
                any(
                    clean_records[item["sample_id"]][
                        "new_probability_visible_" + region
                    ]
                    <= float(
                        checkpoint["thresholds"][region][str(
                            fold_by_id[item["sample_id"]]
                        )]
                    )
                    for region in ("nose", "mouth")
                )
                for item in items
            ]
        )
    )

    # Manual labels are opened only after training and checkpoint selection are complete.
    manual_rows, annotator = _read_real_labels(items)
    manual = _manual_metrics(items, clean_records, manual_rows, checkpoint, config)
    manual["annotator"] = annotator
    _write_csv(
        output_dir / "patch_copy_per_image.csv",
        [
            {
                **row,
                **{
                    f"coverage_{key}": value
                    for key, value in row["coverage"].items()
                },
                **{
                    f"label_{key}": value
                    for key, value in row["label"].items()
                },
                **{
                    f"prob_visible_{key}": value
                    for key, value in row["prob_visible"].items()
                },
            }
            for row in synthetic
        ],
    )
    _write_csv(output_dir / "manual_real_labels_per_image.csv", manual["per_sample"])

    verdicts = {}
    for region in ("nose", "mouth"):
        recall = synthetic_metrics[region][
            "recall_at_validation_5pct_threshold"
        ]
        verdicts[region] = {
            "usable": recall is not None and recall >= 0.80,
            "recall_at_5pct_fa": recall,
        }
    clean_false_alarm_pass = clean_any_alert_rate <= 0.10
    nme_pass = clean_nme_summary["median"] <= float(
        config["selection"]["maximum_clean_nme_median"]
    )
    success = (
        all(item["usable"] for item in verdicts.values())
        and clean_false_alarm_pass
        and nme_pass
    )
    result = {
        "role": "validation",
        "test_partition_read": False,
        "selected_epoch": selected_epoch,
        "selection_metric": "mean full IR-like synthetic AUROC for nose and mouth",
        "selection_checkpoint": str(best_path),
        "selection_checkpoint_nme_median": checkpoint[
            "best_validation_nme_median"
        ],
        "selection_checkpoint_mean_ir_auroc": checkpoint[
            "best_synthetic_auroc"
        ],
        "clean_nme": clean_nme_summary,
        "clean_alert_rate_at_validation_5pct_threshold": {
            "any_region": clean_any_alert_rate,
            "per_region": selection_report[
                "clean_false_alarm_rate_5pct_by_region"
            ],
        },
        "patch_copy_full_ir_like": {
            "per_region": synthetic_metrics,
            "nme_mean": float(np.mean([row["nme"] for row in synthetic])),
            "nme_median": float(np.median([row["nme"] for row in synthetic])),
        },
        "manual_real_validation": manual,
        "success_criterion": {
            "nose_usable": verdicts["nose"]["usable"],
            "mouth_usable": verdicts["mouth"]["usable"],
            "clean_alert_rate_le_10_percent": clean_false_alarm_pass,
            "clean_nme_median_le_0_0558": nme_pass,
            "success": success,
            "verdict": "SUCCESS" if success else "PARTIAL_FAILURE",
            "missing_conditions": [
                key
                for key, passed in (
                    ("nose patch_copy recall >= 80%", verdicts["nose"]["usable"]),
                    ("mouth patch_copy recall >= 80%", verdicts["mouth"]["usable"]),
                    ("clean any-region alert rate <= 10%", clean_false_alarm_pass),
                    ("clean median NME <= 0.0558", nme_pass),
                )
                if not passed
            ],
        },
        "limits": [
            "45 validation faces only.",
            "Synthetic occlusions are not real blankets or hands.",
            "Synthetic mask placement uses ground-truth landmarks.",
            "Manual real validation labels are descriptive only: no covered nose cases and only six covered/partial mouth cases.",
        ],
        "manual_labels_used_for_training_or_selection": False,
        "files": [
            "patch_copy_per_image.csv",
            "manual_real_labels_per_image.csv",
            "final_visibility_evaluation.json",
        ],
    }
    (output_dir / "final_visibility_evaluation.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", default=str(ROOT / "configs" / "face_visibility.json")
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument(
        "--final",
        action="store_true",
        help="Evaluate patch_copy and the manual validation labels after selection",
    )
    args = parser.parse_args(argv)
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("--device cuda requested, but CUDA is unavailable")
    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = ROOT / config_path
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if not args.final:
        parser.error("Only --final is supported; epoch selection is in the trainer")
    evaluate_final(config, ROOT, torch.device(args.device))


if __name__ == "__main__":
    main()
