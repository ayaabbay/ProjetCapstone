"""Synthetic-occlusion training and validation-only selection for visibility."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset

from .dataset import FaceCropDataset
from .heatmap import decode_heatmaps, nme
from .hrnet_vis import HRNetWithVisibility, load_localization_checkpoint
from .occlusion import (
    PHOTOMETRIES,
    REGION_POINTS,
    apply_photometry,
    condition_rng,
    generate_occlusion,
)


MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
HISTORY_FIELDS = (
    "epoch",
    "train_total_loss",
    "train_heatmap_loss",
    "train_visibility_loss",
    "validation_total_loss",
    "validation_heatmap_loss",
    "validation_visibility_loss",
    "validation_clean_nme_median",
    "validation_clean_nme_mean",
    "validation_nose_ir_auroc",
    "validation_mouth_ir_auroc",
    "validation_mean_ir_auroc",
    "validation_clean_false_alarm_rate_5pct",
    "epoch_seconds",
)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def normalize_images(images):
    mean = MEAN.to(device=images.device, dtype=images.dtype)
    std = STD.to(device=images.device, dtype=images.dtype)
    return (images - mean) / std


def visibility_targets(point_covered, loss_mask):
    covered = np.asarray(point_covered, dtype=bool)
    valid = np.asarray(loss_mask, dtype=bool)
    if covered.shape != (68,) or valid.shape != (68,):
        raise ValueError("point_covered and loss_mask must both have shape [68]")
    return torch.from_numpy((~covered).astype(np.float32)), torch.from_numpy(valid)


def balanced_visibility_bce(logits, targets, valid_mask, config):
    if logits.shape != targets.shape or valid_mask.shape != targets.shape:
        raise ValueError("Visibility logits, targets, and masks must match [B,68]")
    valid = valid_mask.bool()
    if not valid.any():
        raise ValueError("Visibility loss requires at least one valid landmark")
    selected_targets = targets[valid].to(dtype=logits.dtype)
    visible = selected_targets.sum()
    hidden = selected_targets.numel() - visible
    ratio = hidden / visible.clamp_min(1.0)
    weight = torch.clamp(
        ratio,
        min=float(config["visibility_pos_weight_min"]),
        max=float(config["visibility_pos_weight_max"]),
    )
    losses = torch.nn.functional.binary_cross_entropy_with_logits(
        logits,
        targets.to(dtype=logits.dtype),
        reduction="none",
        pos_weight=weight,
    )
    return losses[valid].mean(), float(weight.detach().cpu())


def composite_loss(
    heatmaps, heatmap_targets, target_weight, visibility_logits,
    visibility_targets, visibility_mask, config,
):
    if heatmaps.shape != heatmap_targets.shape or heatmaps.ndim != 4:
        raise ValueError("Heatmap output and target must match [B,68,64,64]")
    weights = target_weight.to(dtype=heatmaps.dtype)
    per_landmark = (heatmaps - heatmap_targets).square().mean(dim=(-2, -1))
    denominator = weights.sum()
    if denominator.item() <= 0:
        raise ValueError("Heatmap loss requires a positively weighted landmark")
    heatmap_loss = (per_landmark * weights).sum() / denominator
    visibility_loss, pos_weight = balanced_visibility_bce(
        visibility_logits, visibility_targets, visibility_mask, config
    )
    total = heatmap_loss + float(config["visibility_loss_lambda"]) * visibility_loss
    return total, heatmap_loss, visibility_loss, pos_weight


def _texture_patch(image, mask, texture, rng):
    if texture not in ("flat_gray", "fabric"):
        raise ValueError(f"Training texture is not permitted: {texture}")
    ys, xs = np.nonzero(mask)
    if not len(xs):
        raise ValueError("Occluder mask is empty")
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    height, width = y1 - y0, x1 - x0
    if texture == "flat_gray":
        patch = np.full(
            (height, width, 3), rng.uniform(90, 175), dtype=np.float32
        )
        patch += rng.normal(0.0, 5.0, patch.shape).astype(np.float32)
    else:
        low_h, low_w = max(2, height // 18), max(2, width // 18)
        low = rng.normal(0.0, 18.0, (low_h, low_w)).astype(np.float32)
        low = cv2.resize(low, (width, height), interpolation=cv2.INTER_CUBIC)
        base = rng.uniform([95, 85, 75], [190, 175, 160]).astype(np.float32)
        grain = rng.normal(0.0, 12.0, (height, width, 1)).astype(np.float32)
        patch = base[None, None, :] + low[:, :, None] + grain
    result = image.copy()
    section = result[y0:y1, x0:x1].astype(np.float32)
    local = mask[y0:y1, x0:x1]
    section[local] = np.clip(patch, 0, 255)[local]
    result[y0:y1, x0:x1] = np.clip(section, 0, 255).astype(np.uint8)
    return result


def _random_crop_occluder(image, points, valid, region, level, texture, rng):
    height, width = image.shape[:2]
    mask = np.zeros((height, width), dtype=np.uint8)
    center = (
        int(rng.integers(0, width)),
        int(rng.integers(0, height)),
    )
    base_radius_x = float(rng.uniform(18, 54))
    base_radius_y = float(rng.uniform(12, 38))
    fraction_scale = math.sqrt(float(rng.uniform(0.25, 0.55))) if level == "partial" else 1.0
    axes = (
        max(4, int(round(base_radius_x * fraction_scale))),
        max(4, int(round(base_radius_y * fraction_scale))),
    )
    cv2.ellipse(
        mask,
        center,
        axes,
        float(rng.uniform(0, 180)),
        0,
        360,
        1,
        thickness=-1,
    )
    mask = mask.astype(bool)
    image = _texture_patch(image, mask, texture, rng)
    covered = np.zeros(len(points), dtype=bool)
    rounded = np.rint(points).astype(np.int32)
    in_crop = (
        (rounded[:, 0] >= 0) & (rounded[:, 0] < width)
        & (rounded[:, 1] >= 0) & (rounded[:, 1] < height)
    )
    covered[in_crop] = mask[rounded[in_crop, 1], rounded[in_crop, 0]]
    return image, mask, covered


def _rng_seed(rng):
    return int(rng.integers(0, np.iinfo(np.int64).max))


class OcclusionTrainingDataset(Dataset):
    """Train-only adapter: augmentation precedes synthetic occlusion."""

    def __init__(self, base_dataset, config, seed):
        if base_dataset.role != "train" or not base_dataset.augment:
            raise ValueError("Visibility occlusion training requires augmented train data")
        self.base = base_dataset
        self.config = config
        self.seed = int(seed)

    def __len__(self):
        return len(self.base)

    def set_epoch(self, epoch):
        self.base.set_epoch(epoch)

    def __getitem__(self, index):
        sample = dict(self.base[index])
        image = np.rint(
            np.moveaxis(sample["image"].numpy(), 0, -1) * 255.0
        ).clip(0, 255).astype(np.uint8)
        points = sample["keypoints_crop"].numpy().astype(np.float32)
        valid = sample["loss_mask"].numpy().astype(bool)
        visibility = np.ones(68, dtype=np.float32)
        row = self.base.dataset.rows[index]
        rng = condition_rng(
            self.seed,
            f"{row['sample_id']}:{self.base.epoch}",
            "train_occlusion",
        )
        if rng.random() < float(self.config["occlusion_probability"]):
            texture = str(rng.choice(self.config["textures"]))
            level = str(rng.choice(self.config["levels"]))
            if rng.random() < float(self.config["face_region_probability"]):
                region = str(rng.choice(self.config["regions"]))
                result = generate_occlusion(
                    image,
                    points,
                    region,
                    texture,
                    level,
                    "color",
                    seed=_rng_seed(rng),
                )
                image = result["image"]
                covered = result["point_covered"]
            else:
                # This path deliberately places an occluder independently of face geometry.
                image, _, covered = _random_crop_occluder(
                    image, points, valid, "random", level, texture, rng
                )
            visibility[covered] = 0.0
        sample["image"] = torch.from_numpy(
            np.ascontiguousarray(image.transpose(2, 0, 1))
        ).float().div_(255.0)
        target, visibility_mask = visibility_targets(
            visibility == 0.0, valid
        )
        sample["visibility_target"] = target
        sample["visibility_mask"] = visibility_mask
        return sample


def _collate(samples):
    tensors = {
        key: torch.stack([sample[key] for sample in samples])
        for key, value in samples[0].items()
        if torch.is_tensor(value)
    }
    tensors["metadata"] = [sample["metadata"] for sample in samples]
    return tensors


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


def _region_fraction(covered, region):
    return float(np.asarray(covered, dtype=bool)[list(REGION_POINTS[region])].mean())


def _coverage_status(fraction):
    if fraction >= 0.5:
        return "positive"
    if fraction < 0.1:
        return "negative"
    return "ambiguous"


def _threshold_for_fpr(negative_scores, target):
    scores = np.sort(np.asarray(negative_scores, dtype=np.float64))
    if not len(scores):
        return None
    allowed = int(math.floor(float(target) * len(scores) + 1e-12))
    if allowed == 0:
        return float(np.nextafter(scores[0], -np.inf))
    candidates = np.unique(scores)
    eligible = candidates[np.searchsorted(scores, candidates, side="right") <= allowed]
    return float(eligible[-1]) if len(eligible) else float(np.nextafter(scores[0], -np.inf))


def selection_fold_ids(sample_ids, folds):
    ordered = sorted(set(map(str, sample_ids)))
    return {sample_id: index % int(folds) for index, sample_id in enumerate(ordered)}


def cross_validated_thresholds(records, region, target_fpr, folds):
    """Fit thresholds on other images, preserving all conditions by image."""
    fold_by_id = selection_fold_ids(
        [row["sample_id"] for row in records], folds
    )
    thresholds = {}
    for fold in range(int(folds)):
        train = [
            row for row in records
            if fold_by_id[row["sample_id"]] != fold
            and row["region_label"][region] == "negative"
        ]
        threshold = _threshold_for_fpr(
            [row["prob_visible"][region] for row in train], target_fpr
        )
        if threshold is not None:
            thresholds[fold] = threshold
    return fold_by_id, thresholds


def _operating_metrics(records, region, target_fpr, folds):
    fold_by_id, thresholds = cross_validated_thresholds(
        records, region, target_fpr, folds
    )
    negatives, positives = [], []
    for row in records:
        fold = fold_by_id[row["sample_id"]]
        if fold not in thresholds:
            continue
        alert = row["prob_visible"][region] <= thresholds[fold]
        label = row["region_label"][region]
        if label == "negative":
            negatives.append(alert)
        elif label == "positive":
            positives.append(alert)
    return {
        "threshold_by_fold": {str(key): value for key, value in thresholds.items()},
        "cross_validated_false_alarm_rate": (
            float(np.mean(negatives)) if negatives else None
        ),
        "cross_validated_recall": (
            float(np.mean(positives)) if positives else None
        ),
        "negative_count": len(negatives),
        "positive_count": len(positives),
        "folds_used": len(thresholds),
    }


def _selection_conditions(config):
    selection = config["selection"]
    if "patch_copy" in selection["textures"]:
        raise ValueError("patch_copy is forbidden during checkpoint selection")
    return [
        (region, texture, "full", photometry)
        for region in selection["regions"]
        for texture in selection["textures"]
        for photometry in selection["photometries"]
    ]


def _selection_variant(image, points, sample_id, condition, seed):
    region, texture, level, photometry = condition
    rng = condition_rng(
        seed,
        sample_id,
        f"selection:{region}:{texture}:{level}:{photometry}",
    )
    result = generate_occlusion(
        image,
        points,
        region,
        texture,
        level,
        photometry,
        seed=_rng_seed(rng),
    )
    return result


def _read_validation_data(config, seed):
    crop = config["crop"]
    dataset = FaceCropDataset(
        "validation",
        out_size=int(crop["out_size"]),
        margin=float(crop["margin"]),
        augment=False,
        seed=seed,
    )
    if len(dataset) != 45:
        raise ValueError(f"Expected 45 validation images, found {len(dataset)}")
    items = []
    conditions = _selection_conditions(config)
    for index in range(len(dataset)):
        sample = dataset[index]
        sample_id = str(sample["metadata"]["sample_id"])
        image = np.rint(
            np.moveaxis(sample["image"].numpy(), 0, -1) * 255.0
        ).clip(0, 255).astype(np.uint8)
        points = sample["keypoints_crop"].numpy().astype(np.float32)
        valid = sample["loss_mask"].numpy().astype(bool)
        if not valid[36] or not valid[45]:
            raise ValueError(f"Interocular landmarks invalid for {sample_id}")
        items.append(
            {
                "sample_id": sample_id,
                "image": image,
                "points": points,
                "valid": valid,
                "heatmaps": sample["heatmaps"],
                "target_weight": sample["target_weight"],
            }
        )
    return dataset, items, conditions


@torch.no_grad()
def evaluate_for_selection(model, config, seed, device):
    """Validation-only NME, synthetic AUROC, and cross-fitted clean alert rate."""
    dataset, items, conditions = _read_validation_data(config, seed)
    model.eval()
    selection_records = []
    nmes = []
    clean_heatmap_loss, clean_visibility_loss = [], []
    validation_total_parts, validation_hm_parts, validation_vis_parts = [], [], []
    threshold_config = config["selection"]
    batch_size = int(config["training"]["batch_size"])

    clean_images = torch.stack(
        [
            torch.from_numpy(item["image"].transpose(2, 0, 1)).float().div(255)
            for item in items
        ]
    )
    clean_hms = torch.stack([item["heatmaps"] for item in items])
    clean_weights = torch.stack([item["target_weight"] for item in items])
    for start in range(0, len(items), batch_size):
        stop = min(start + batch_size, len(items))
        batch_images = clean_images[start:stop].to(device)
        heatmaps, logits = model(normalize_images(batch_images))
        decoded, _ = decode_heatmaps(
            heatmaps.detach().cpu().numpy(), input_size=256
        )
        for offset, prediction in enumerate(decoded):
            item = items[start + offset]
            nmes.append(nme(prediction, item["points"], item["valid"]))
        hm_loss = (
            (heatmaps - clean_hms[start:stop].to(device)).square()
            .mean(dim=(-2, -1)) * clean_weights[start:stop].to(device)
        ).sum() / clean_weights[start:stop].to(device).sum()
        vis_target = torch.ones_like(logits)
        vis_mask = torch.stack(
            [
                torch.from_numpy(item["valid"].copy())
                for item in items[start:stop]
            ]
        ).to(device)
        vis_loss, _ = balanced_visibility_bce(
            logits, vis_target, vis_mask, config["training"]
        )
        validation_hm_parts.append(float(hm_loss))
        validation_vis_parts.append(float(vis_loss))
        validation_total_parts.append(
            float(hm_loss)
            + float(config["training"]["visibility_loss_lambda"]) * float(vis_loss)
        )
        probabilities = torch.sigmoid(logits).cpu().numpy()
        for offset, item in enumerate(items[start:stop]):
            selection_records.append(
                {
                    "sample_id": item["sample_id"],
                    "condition": "clean_ir_like",
                    "region_label": {
                        "nose": "negative",
                        "mouth": "negative",
                        "lower_face": "negative",
                    },
                    "prob_visible": {
                        region: float(probabilities[offset, list(indices)].mean())
                        for region, indices in REGION_POINTS.items()
                    },
                    "coverage": {region: 0.0 for region in REGION_POINTS},
                }
            )

    for condition in conditions:
        for start in range(0, len(items), batch_size):
            stop = min(start + batch_size, len(items))
            variants = []
            batch_targets = []
            batch_weights = []
            batch_visibility = []
            for item in items[start:stop]:
                result = _selection_variant(
                    item["image"],
                    item["points"],
                    item["sample_id"],
                    condition,
                    seed,
                )
                variants.append(result["image"])
                batch_targets.append(item["heatmaps"])
                batch_weights.append(item["target_weight"])
                batch_visibility.append(
                    torch.from_numpy((~result["point_covered"]).astype(np.float32))
                )
            images = torch.from_numpy(
                np.stack(variants).transpose(0, 3, 1, 2)
            ).float().div(255).to(device)
            target_hms = torch.stack(batch_targets).to(device)
            weights = torch.stack(batch_weights).to(device)
            visible_targets = torch.stack(batch_visibility).to(device)
            valid_mask = torch.stack(
                [torch.from_numpy(item["valid"].copy()) for item in items[start:stop]]
            ).to(device)
            predicted_hms, logits = model(normalize_images(images))
            total, hm_loss, vis_loss, _ = composite_loss(
                predicted_hms,
                target_hms,
                weights,
                logits,
                visible_targets,
                valid_mask,
                config["training"],
            )
            validation_total_parts.append(float(total))
            validation_hm_parts.append(float(hm_loss))
            validation_vis_parts.append(float(vis_loss))
            probabilities = torch.sigmoid(logits).cpu().numpy()
            for offset, item in enumerate(items[start:stop]):
                point_covered = ~batch_visibility[offset].numpy().astype(bool)
                coverage = {
                    region: _region_fraction(point_covered, region)
                    for region in REGION_POINTS
                }
                selection_records.append(
                    {
                        "sample_id": item["sample_id"],
                        "condition": {
                            "region": condition[0],
                            "texture": condition[1],
                            "level": condition[2],
                            "photometry": condition[3],
                        },
                        "region_label": {
                            region: _coverage_status(fraction)
                            for region, fraction in coverage.items()
                        },
                        "prob_visible": {
                            region: float(
                                probabilities[offset, list(indices)].mean()
                            )
                            for region, indices in REGION_POINTS.items()
                        },
                        "coverage": coverage,
                    }
                )

    nme_values = np.asarray(nmes, dtype=np.float64)
    auroc = {}
    for region in ("nose", "mouth"):
        subset = [
            row for row in selection_records
            if isinstance(row["condition"], dict)
            and row["condition"]["level"] == "full"
            and row["condition"]["photometry"] == "ir_like"
            and row["region_label"][region] in ("positive", "negative")
        ]
        auroc[region] = _auc(
            [row["region_label"][region] == "positive" for row in subset],
            [-row["prob_visible"][region] for row in subset],
        )

    fold_metrics = {}
    clean_by_id = {}
    for row in selection_records:
        if row["condition"] == "clean_ir_like":
            clean_by_id[row["sample_id"]] = row
    for region in ("nose", "mouth"):
        metrics = _operating_metrics(
            selection_records,
            region,
            float(threshold_config["target_false_alarm_rate"]),
            int(threshold_config["folds"]),
        )
        fold_metrics[region] = metrics
        for sample_id, row in clean_by_id.items():
            fold = selection_fold_ids(
                clean_by_id.keys(), int(threshold_config["folds"])
            )[sample_id]
            threshold = metrics["threshold_by_fold"].get(str(fold))
            row.setdefault("clean_alert", {})[region] = (
                threshold is not None
                and row["prob_visible"][region] <= float(threshold)
            )
    clean_false_alarm_by_region = {
        region: float(
            np.mean(
                [
                    clean_by_id[sample_id]["clean_alert"][region]
                    for sample_id in clean_by_id
                ]
            )
        )
        for region in ("nose", "mouth")
    }
    clean_alerts = [
        any(clean_by_id[sample_id]["clean_alert"][region] for region in ("nose", "mouth"))
        for sample_id in clean_by_id
    ]
    clean_false_alarm_rate = (
        float(np.mean(clean_alerts)) if clean_alerts else None
    )
    auc_values = [auroc[region] for region in ("nose", "mouth")]
    mean_auc = (
        float(np.mean(auc_values))
        if all(value is not None for value in auc_values)
        else None
    )
    return {
        "role": "validation",
        "validation_count": len(dataset),
        "clean_nme_median": float(np.median(nme_values)),
        "clean_nme_mean": float(np.mean(nme_values)),
        "clean_nme_values": nme_values.tolist(),
        "validation_total_loss": float(np.mean(validation_total_parts)),
        "validation_heatmap_loss": float(np.mean(validation_hm_parts)),
        "validation_visibility_loss": float(np.mean(validation_vis_parts)),
        "synthetic_auroc": auroc,
        "synthetic_mean_ir_auroc": mean_auc,
        "cross_validated_operating_points": fold_metrics,
        "clean_false_alarm_rate_5pct": clean_false_alarm_rate,
        "clean_false_alarm_rate_5pct_by_region": clean_false_alarm_by_region,
        "selection_textures": list(threshold_config["textures"]),
        "selection_records": selection_records,
        "clean_scores": clean_by_id,
    }


def _save_checkpoint(path, model, optimizer, scheduler, epoch, best, config):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "epoch": int(epoch),
            "best_selection_score": best["score"],
            "best_epoch": best["epoch"],
            "best_validation_nme_median": best["nme_median"],
            "best_synthetic_auroc": best["auroc"],
            "thresholds": best.get("thresholds"),
            "config": config,
            "seed": int(config["seed"]),
        },
        temporary,
    )
    temporary.replace(path)


def _load_history(path, resume):
    if not path.exists():
        if resume:
            raise FileNotFoundError(f"Cannot resume without history file: {path}")
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8") as stream:
            csv.writer(stream).writerow(HISTORY_FIELDS)
        return []
    if not resume:
        raise FileExistsError(f"Refusing to overwrite visibility history: {path}")
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != HISTORY_FIELDS:
            raise ValueError("Visibility history has an unexpected schema")
        rows = list(reader)
    return rows


def _plot_history(history_path, output_dir):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with history_path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    epochs = [int(row["epoch"]) for row in rows]
    for filename, fields, ylabel in (
        (
            "loss.png",
            ("train_total_loss", "validation_total_loss"),
            "Heatmap MSE + lambda * visibility BCE",
        ),
        (
            "visibility_auroc.png",
            ("validation_nose_ir_auroc", "validation_mouth_ir_auroc"),
            "Validation full IR-like AUROC",
        ),
        (
            "clean_nme.png",
            ("validation_clean_nme_median", "validation_clean_nme_mean"),
            "Clean validation NME",
        ),
    ):
        figure, axis = plt.subplots(figsize=(7, 4))
        for field in fields:
            axis.plot(
                epochs,
                [float(row[field]) if row[field] else np.nan for row in rows],
                label=field,
            )
        axis.set_xlabel("Epoch")
        axis.set_ylabel(ylabel)
        axis.grid(True, alpha=0.25)
        axis.legend()
        figure.tight_layout()
        figure.savefig(output_dir / filename, dpi=140)
        plt.close(figure)


def _load_resume(model, optimizer, scheduler, path, config, history_rows):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict):
        raise ValueError(f"Invalid visibility checkpoint: {path}")
    if checkpoint.get("seed") != int(config["seed"]):
        raise ValueError("Resume checkpoint seed differs from the current config")
    incompatible = model.load_state_dict(
        checkpoint["model_state_dict"], strict=True
    )
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(f"Resume model mismatch: {incompatible}")
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
    start_epoch = int(checkpoint["epoch"]) + 1
    recorded = [int(row["epoch"]) for row in history_rows]
    if recorded != list(range(1, start_epoch + 1)):
        raise ValueError("Resume checkpoint and history epochs do not match")
    return (
        start_epoch,
        {
            "score": float(checkpoint["best_selection_score"]),
            "epoch": int(checkpoint["best_epoch"]),
            "nme_median": float(checkpoint["best_validation_nme_median"]),
            "auroc": float(checkpoint["best_synthetic_auroc"]),
            "thresholds": checkpoint.get("thresholds"),
        },
    )


def _training_batch_loss(model, batch, config, device):
    images = batch["image"].to(device)
    heatmap_targets = batch["heatmaps"].to(device)
    target_weight = batch["target_weight"].to(device)
    visibility_targets = batch["visibility_target"].to(device)
    visibility_mask = batch["visibility_mask"].to(device)
    heatmaps, visibility_logits = model(normalize_images(images))
    return composite_loss(
        heatmaps,
        heatmap_targets,
        target_weight,
        visibility_logits,
        visibility_targets,
        visibility_mask,
        config["training"],
    )


def _write_selection_details(path, metrics, epoch):
    serializable = {
        key: value
        for key, value in metrics.items()
        if key not in ("selection_records", "clean_scores", "clean_nme_values")
    }
    serializable["epoch"] = int(epoch)
    path.write_text(
        json.dumps(serializable, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def train_visibility(config, root: Path, device, resume_path=None):
    seed = int(config["seed"])
    seed_everything(seed)
    if str(device) == "cpu" and config["training"].get("cpu_threads"):
        torch.set_num_threads(int(config["training"]["cpu_threads"]))
    if "patch_copy" in config["training"]["textures"]:
        raise ValueError("patch_copy must never be used for training")
    if "patch_copy" in config["selection"]["textures"]:
        raise ValueError("patch_copy must never be used for selection")
    training = config["training"]
    paths = config["paths"]
    output_dir = Path(root) / paths["training_dir"]
    if not output_dir.is_absolute():
        output_dir = Path(root) / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    history_path = output_dir / "history.csv"
    history_rows = _load_history(history_path, resume_path is not None)

    model = HRNetWithVisibility(
        int(config["model"]["num_landmarks"]),
        visible_bias=float(config["model"]["visible_bias"]),
    ).to(device)
    if resume_path is None:
        pretrained = Path(root) / config["model"]["localization_checkpoint"]
        load_localization_checkpoint(model, pretrained)
    optimizer = torch.optim.Adam(
        [
            {
                "params": model.hrnet.parameters(),
                "lr": float(training["localization_learning_rate"]),
            },
            {
                "params": model.visibility_head.parameters(),
                "lr": float(training["visibility_learning_rate"]),
            },
        ]
    )
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer,
        milestones=[int(value) for value in training["milestones"]],
        gamma=float(training["scheduler_gamma"]),
    )
    best = {
        "score": -math.inf,
        "epoch": -1,
        "nme_median": math.inf,
        "auroc": -math.inf,
        "thresholds": None,
    }
    start_epoch = 0
    if resume_path is not None:
        start_epoch, best = _load_resume(
            model, optimizer, scheduler, Path(resume_path), config, history_rows
        )

    base = FaceCropDataset(
        "train",
        out_size=int(config["crop"]["out_size"]),
        margin=float(config["crop"]["margin"]),
        augment=True,
        seed=seed,
    )
    train_dataset = OcclusionTrainingDataset(base, training, seed)
    loader = DataLoader(
        train_dataset,
        batch_size=int(training["batch_size"]),
        shuffle=True,
        num_workers=int(training.get("num_workers", 0)),
        collate_fn=_collate,
        generator=torch.Generator().manual_seed(seed + start_epoch),
    )
    divergence_min = math.inf
    divergence_count = 0
    for row in history_rows:
        value = float(row["validation_total_loss"])
        divergence_min = min(divergence_min, value)
        divergence_count = (
            divergence_count + 1 if value > 2 * divergence_min else 0
        )

    for epoch in range(start_epoch, int(training["epochs"])):
        started = time.perf_counter()
        train_dataset.set_epoch(epoch)
        model.train()
        sums = {"total": 0.0, "heatmap": 0.0, "visibility": 0.0}
        batch_count = 0
        for batch in loader:
            optimizer.zero_grad(set_to_none=True)
            total, heatmap_loss, visibility_loss, _ = _training_batch_loss(
                model, batch, config, device
            )
            if not torch.isfinite(total).item():
                raise RuntimeError(f"Non-finite training loss at epoch {epoch + 1}")
            total.backward()
            optimizer.step()
            sums["total"] += float(total.detach())
            sums["heatmap"] += float(heatmap_loss.detach())
            sums["visibility"] += float(visibility_loss.detach())
            batch_count += 1
        if not batch_count:
            raise ValueError("Training loader produced no batches")

        validation = evaluate_for_selection(model, config, seed, device)
        validation_loss = validation["validation_total_loss"]
        if not math.isfinite(validation_loss):
            raise RuntimeError(
                f"Non-finite validation loss at epoch {epoch + 1}"
            )
        divergence_min = min(divergence_min, validation_loss)
        divergence_count = (
            divergence_count + 1
            if validation_loss > 2 * divergence_min
            else 0
        )
        selection_score = validation["synthetic_mean_ir_auroc"]
        eligible = (
            validation["clean_nme_median"]
            <= float(config["selection"]["maximum_clean_nme_median"])
            and selection_score is not None
        )
        current_thresholds = {
            region: validation["cross_validated_operating_points"][region][
                "threshold_by_fold"
            ]
            for region in ("nose", "mouth")
        }
        epoch_best = dict(best)
        improved = eligible and selection_score > float(best["score"])
        if improved:
            best = {
                "score": float(selection_score),
                "epoch": epoch + 1,
                "nme_median": validation["clean_nme_median"],
                "auroc": float(selection_score),
                "thresholds": current_thresholds,
            }
        scheduler.step()
        epoch_seconds = time.perf_counter() - started
        row = {
            "epoch": epoch + 1,
            "train_total_loss": sums["total"] / batch_count,
            "train_heatmap_loss": sums["heatmap"] / batch_count,
            "train_visibility_loss": sums["visibility"] / batch_count,
            "validation_total_loss": validation_loss,
            "validation_heatmap_loss": validation["validation_heatmap_loss"],
            "validation_visibility_loss": validation["validation_visibility_loss"],
            "validation_clean_nme_median": validation["clean_nme_median"],
            "validation_clean_nme_mean": validation["clean_nme_mean"],
            "validation_nose_ir_auroc": validation["synthetic_auroc"]["nose"],
            "validation_mouth_ir_auroc": validation["synthetic_auroc"]["mouth"],
            "validation_mean_ir_auroc": validation["synthetic_mean_ir_auroc"],
            "validation_clean_false_alarm_rate_5pct": validation[
                "clean_false_alarm_rate_5pct"
            ],
            "epoch_seconds": epoch_seconds,
        }
        with history_path.open("a", newline="", encoding="utf-8") as stream:
            csv.DictWriter(stream, fieldnames=HISTORY_FIELDS).writerow(row)
        payload_best = best if improved else epoch_best
        last_path = Path(root) / paths["last_checkpoint"]
        best_path = Path(root) / paths["best_checkpoint"]
        _save_checkpoint(
            last_path, model, optimizer, scheduler, epoch, payload_best, config
        )
        if improved:
            _save_checkpoint(
                best_path, model, optimizer, scheduler, epoch, best, config
            )
            _write_selection_details(
                output_dir / "best_validation_selection.json", validation, epoch + 1
            )
        _plot_history(history_path, output_dir)
        print(
            f"epoch {epoch + 1}/{training['epochs']} "
            f"train_total={row['train_total_loss']:.6f} "
            f"validation_total={validation_loss:.6f} "
            f"clean_NME_median={validation['clean_nme_median']:.5f} "
            f"clean_NME_mean={validation['clean_nme_mean']:.5f} "
            f"AUC_nose={validation['synthetic_auroc']['nose']} "
            f"AUC_mouth={validation['synthetic_auroc']['mouth']} "
            f"clean_FA5={validation['clean_false_alarm_rate_5pct']} "
            f"best_epoch={best['epoch']} seconds={epoch_seconds:.1f}",
            flush=True,
        )
        if divergence_count >= 3:
            print(
                "Stopping: validation loss exceeded twice its running minimum "
                "for 3 consecutive epochs.",
                flush=True,
            )
            break
    epochs_completed = (
        int(history_rows[-1]["epoch"]) if history_rows else start_epoch
    )
    result = {
        "epochs_completed": epochs_completed,
        "best_epoch": best["epoch"],
        "best_selection_score": (
            float(best["score"]) if math.isfinite(float(best["score"])) else None
        ),
        "best_validation_nme_median": (
            float(best["nme_median"])
            if math.isfinite(float(best["nme_median"]))
            else None
        ),
        "best_checkpoint": str(Path(root) / paths["best_checkpoint"]),
        "last_checkpoint": str(Path(root) / paths["last_checkpoint"]),
        "history_csv": str(history_path),
        "divergence_stopped": divergence_count >= 3,
    }
    (output_dir / "training_result.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return result


def run_smoke(config, root: Path, device):
    """Run 30 augmented train updates and require visibility BCE to improve."""
    seed = int(config["seed"])
    seed_everything(seed)
    if str(device) == "cpu" and config["training"].get("cpu_threads"):
        torch.set_num_threads(int(config["training"]["cpu_threads"]))
    model = HRNetWithVisibility(
        int(config["model"]["num_landmarks"]),
        visible_bias=float(config["model"]["visible_bias"]),
    ).to(device)
    pretrained = Path(root) / config["model"]["localization_checkpoint"]
    load_localization_checkpoint(model, pretrained)
    base = FaceCropDataset(
        "train",
        out_size=int(config["crop"]["out_size"]),
        margin=float(config["crop"]["margin"]),
        augment=True,
        seed=seed,
    )
    sample_count = int(config["smoke"]["sample_count"])
    if sample_count != 16 or len(base) < sample_count:
        raise ValueError("Visibility smoke test requires 16 train samples")
    dataset = OcclusionTrainingDataset(base, config["training"], seed)
    dataset.set_epoch(0)
    loader = DataLoader(
        Subset(dataset, range(sample_count)),
        batch_size=int(config["training"]["batch_size"]),
        shuffle=False,
        num_workers=0,
        collate_fn=_collate,
    )
    batches = list(loader)
    if len(batches) != 2:
        raise ValueError(f"Expected 2 smoke batches, found {len(batches)}")

    def measure_visibility_loss():
        model.eval()
        total, count = 0.0, 0
        with torch.no_grad():
            for batch in batches:
                _, logits = model(normalize_images(batch["image"].to(device)))
                loss, _ = balanced_visibility_bce(
                    logits,
                    batch["visibility_target"].to(device),
                    batch["visibility_mask"].to(device),
                    config["training"],
                )
                total += float(loss) * len(batch["image"])
                count += len(batch["image"])
        return total / count

    before = measure_visibility_loss()
    optimizer = torch.optim.Adam(
        [
            {
                "params": model.hrnet.parameters(),
                "lr": float(config["training"]["localization_learning_rate"]),
            },
            {
                "params": model.visibility_head.parameters(),
                "lr": float(config["training"]["visibility_learning_rate"]),
            },
        ]
    )
    model.train()
    iterations = int(config["smoke"]["iterations"])
    if iterations != 30:
        raise ValueError("Visibility smoke test is fixed at 30 iterations")
    started = time.perf_counter()
    for iteration in range(iterations):
        batch = batches[iteration % len(batches)]
        optimizer.zero_grad(set_to_none=True)
        total, _, visibility, _ = _training_batch_loss(
            model, batch, config, device
        )
        if not torch.isfinite(total).item():
            raise RuntimeError(f"Non-finite smoke loss at iteration {iteration + 1}")
        total.backward()
        optimizer.step()
    elapsed = time.perf_counter() - started
    after = measure_visibility_loss()

    smoke_path = Path(root) / config["paths"]["smoke_checkpoint"]
    smoke_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": config,
            "seed": seed,
            "iterations": iterations,
        },
        smoke_path,
    )
    saved = torch.load(smoke_path, map_location=device, weights_only=True)
    reloaded = HRNetWithVisibility(
        int(config["model"]["num_landmarks"]),
        visible_bias=float(config["model"]["visible_bias"]),
    ).to(device)
    incompatible = reloaded.load_state_dict(
        saved["model_state_dict"], strict=True
    )
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(f"Smoke checkpoint mismatch: {incompatible}")
    model.eval()
    reloaded.eval()
    sample_input = normalize_images(batches[0]["image"][:1].to(device))
    with torch.inference_mode():
        original_output = model(sample_input)
        restored_output = reloaded(sample_input)
    for expected, actual in zip(original_output, restored_output):
        if not torch.equal(expected, actual):
            raise RuntimeError("Visibility smoke checkpoint changed on reload")

    result = {
        "role": "train",
        "seed": seed,
        "sample_count": sample_count,
        "iterations": iterations,
        "loss_visibility_before": before,
        "loss_visibility_after": after,
        "visibility_loss_decreased": after < before,
        "seconds_total": elapsed,
        "seconds_per_iteration": elapsed / iterations,
        "checkpoint": str(smoke_path),
        "checkpoint_reloaded_identically": True,
    }
    output_dir = Path(root) / config["paths"]["training_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "smoke_results.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(result, indent=2), flush=True)
    if not result["visibility_loss_decreased"]:
        raise RuntimeError(
            "Visibility BCE did not decrease during the smoke test: "
            f"{before:.6f} -> {after:.6f}"
        )
    return result
