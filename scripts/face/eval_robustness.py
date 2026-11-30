"""Measure crop perturbation robustness on InfAnFace validation only."""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
os.environ.setdefault(
    "MPLCONFIGDIR",
    str(PROJECT_ROOT / "reports" / "face_final" / ".mplconfig"),
)

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch

from src.data.infanface_loader import landmarks
from src.data.phase2c_common import image_tensor, in_bounds, rgb
from src.face.crop import apply_crop, crop_affine, face_box
from src.face.heatmap import decode_heatmaps, nme, map_back
from src.face.hrnet import build_hrnet_w18, load_pretrained
from src.data.model_inputs import load_dataset


OUT_DIR = PROJECT_ROOT / "reports" / "face_final"
CHECKPOINTS = {
    "finetuned": PROJECT_ROOT / "weights" / "face_hrnet_best.pth",
    "baseline": PROJECT_ROOT / "weights" / "HR18-300W.pth",
}
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
MARGIN = 1.3
INPUT_SIZE = 256
SHIFT_DIRECTIONS = {
    "right": (1.0, 0.0),
    "left": (-1.0, 0.0),
    "down": (0.0, 1.0),
    "up": (0.0, -1.0),
}
def build_conditions():
    conditions = [
        {
            "condition_id": "reference",
            "family": "reference",
            "shift_fraction": 0.0,
            "direction": "none",
            "scale_factor": 1.0,
            "rotation_deg": 0.0,
        }
    ]
    for magnitude in (0.05, 0.10, 0.15, 0.20):
        for direction in SHIFT_DIRECTIONS:
            conditions.append(
                {
                    "condition_id": f"shift_{int(magnitude * 100):02d}_{direction}",
                    "family": "shift",
                    "shift_fraction": magnitude,
                    "direction": direction,
                    "scale_factor": 1.0,
                    "rotation_deg": 0.0,
                }
            )
    for scale in (0.8, 0.9, 1.1, 1.25):
        conditions.append(
            {
                "condition_id": f"scale_{str(scale).replace('.', 'p')}",
                "family": "scale",
                "shift_fraction": 0.0,
                "direction": "none",
                "scale_factor": scale,
                "rotation_deg": 0.0,
            }
        )
    for angle in (-20.0, -10.0, 10.0, 20.0):
        conditions.append(
            {
                "condition_id": f"rotation_{angle:+.0f}",
                "family": "rotation",
                "shift_fraction": 0.0,
                "direction": "none",
                "scale_factor": 1.0,
                "rotation_deg": angle,
            }
        )
    for shift, scale, angle in (
        (0.05, 1.1, 10.0),
        (0.10, 0.9, 10.0),
        (0.15, 1.25, 20.0),
    ):
        for direction in SHIFT_DIRECTIONS:
            conditions.append(
                {
                    "condition_id": (
                        f"combined_s{int(shift * 100):02d}_"
                        f"x{str(scale).replace('.', 'p')}_r{int(angle):02d}_{direction}"
                    ),
                    "family": "combined",
                    "shift_fraction": shift,
                    "direction": direction,
                    "scale_factor": scale,
                    "rotation_deg": angle,
                }
            )
    return conditions


def _rotation_about_crop_center(angle_deg: float) -> np.ndarray:
    radians = math.radians(angle_deg)
    cosine, sine = math.cos(radians), math.sin(radians)
    center = (INPUT_SIZE - 1) / 2
    return np.array(
        [
            [cosine, -sine, center - cosine * center + sine * center],
            [sine, cosine, center - sine * center - cosine * center],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def condition_affine(points, valid, condition):
    """Compose fixed source-space translation and crop-coordinate rotation."""
    scaled_margin = MARGIN * float(condition["scale_factor"])
    affine, _ = crop_affine(
        points,
        valid,
        out_size=INPUT_SIZE,
        margin=scaled_margin,
        scale_jitter=0,
        shift_jitter=0,
        rotation_deg=0,
    )
    shift_fraction = float(condition["shift_fraction"])
    if shift_fraction:
        xmin, ymin, xmax, ymax = face_box(points, valid)
        crop_side_original = max(xmax - xmin, ymax - ymin) * scaled_margin
        dx, dy = SHIFT_DIRECTIONS[condition["direction"]]
        source_offset = np.array([dx, dy], dtype=np.float64) * (
            shift_fraction * crop_side_original
        )
        affine[:2, 2] -= affine[:2, :2] @ source_offset
    angle = float(condition["rotation_deg"])
    if angle:
        affine = _rotation_about_crop_center(angle) @ affine
    return affine, np.linalg.inv(affine)


def summarize(values):
    values = np.asarray(list(values), dtype=np.float64)
    if not values.size:
        raise ValueError("Cannot summarize an empty robustness condition")
    return {
        "n_evaluations": int(values.size),
        "nme_mean": float(values.mean()),
        "nme_median": float(np.median(values)),
        "failure_gt_0_08_percent": float(100 * np.mean(values > 0.08)),
        "failure_gt_0_10_percent": float(100 * np.mean(values > 0.10)),
    }


def load_model(name, path):
    model = build_hrnet_w18(68).cpu().eval()
    if name == "baseline":
        load_pretrained(model, path)
    else:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        incompatible = model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        if incompatible.missing_keys or incompatible.unexpected_keys:
            raise RuntimeError(
                f"Strict checkpoint load failed: {incompatible}"
            )
    return model


def evaluate_model(model_name, checkpoint_path, dataset, conditions, batch_size):
    model = load_model(model_name, checkpoint_path)
    records = []
    start = time.perf_counter()
    for index, row in enumerate(dataset.rows):
        points = landmarks(dataset.labels.iloc[int(row["label_row"])]).astype(np.float32)
        image = rgb(dataset.path(row))
        height, width = image.shape[:2]
        if (width, height) != (int(row["width"]), int(row["height"])):
            raise ValueError(f"Image dimensions changed: {row['image']}")
        valid = in_bounds(points, width, height)
        crops, affines, inverse_matrices = [], [], []
        for condition in conditions:
            affine, inverse = condition_affine(points, valid, condition)
            crop_rgb, _, _ = apply_crop(image, points, valid, affine, INPUT_SIZE)
            crops.append(image_tensor(crop_rgb))
            affines.append(affine)
            inverse_matrices.append(inverse)

        for first in range(0, len(crops), batch_size):
            last = min(first + batch_size, len(crops))
            images = torch.stack(crops[first:last])
            with torch.inference_mode():
                heatmaps = model((images - MEAN) / STD)
            decoded, _ = decode_heatmaps(
                heatmaps.detach().cpu().numpy(), input_size=INPUT_SIZE
            )
            for offset, predicted_crop in enumerate(decoded):
                condition_index = first + offset
                predicted_original = map_back(
                    predicted_crop, inverse_matrices[condition_index]
                )
                score = nme(predicted_original, points, valid)
                condition = conditions[condition_index]
                path_parts = Path(str(row["image"])).parts
                image_set = path_parts[1] if len(path_parts) > 1 else "unknown"
                records.append(
                    {
                        "model": model_name,
                        "sample_id": row["sample_id"],
                        "image": row["image"],
                        "image_set": image_set,
                        "condition_id": condition["condition_id"],
                        "family": condition["family"],
                        "shift_fraction": condition["shift_fraction"],
                        "direction": condition["direction"],
                        "scale_factor": condition["scale_factor"],
                        "rotation_deg": condition["rotation_deg"],
                        "nme": score,
                    }
                )
    elapsed = time.perf_counter() - start
    del model
    return records, elapsed


def _condition_summaries(records):
    result = []
    for model in CHECKPOINTS:
        subset = [row for row in records if row["model"] == model]
        condition_ids = list(dict.fromkeys(row["condition_id"] for row in subset))
        for condition_id in condition_ids:
            selected = [row for row in subset if row["condition_id"] == condition_id]
            row = selected[0]
            result.append(
                {
                    "model": model,
                    "family": row["family"],
                    "condition_id": condition_id,
                    "shift_percent": row["shift_fraction"] * 100,
                    "direction": row["direction"],
                    "scale_factor": row["scale_factor"],
                    "rotation_deg": row["rotation_deg"],
                    **summarize(item["nme"] for item in selected),
                }
            )

        for family in ("shift", "combined"):
            magnitude_conditions = sorted(
                {
                    row["shift_fraction"]
                    for row in subset
                    if row["family"] == family
                }
            )
            for magnitude in magnitude_conditions:
                directional = [
                    row
                    for row in subset
                    if row["family"] == family
                    and row["shift_fraction"] == magnitude
                ]
                by_direction = {}
                for direction in SHIFT_DIRECTIONS:
                    by_direction[direction] = [
                        row["nme"]
                        for row in directional
                        if row["direction"] == direction
                    ]
                directional_means = {
                    direction: float(np.mean(values))
                    for direction, values in by_direction.items()
                }
                worst_direction = max(
                    directional_means, key=directional_means.get
                )
                aggregate = summarize(row["nme"] for row in directional)
                worst = summarize(by_direction[worst_direction])
                template = directional[0]
                direction_summaries = {
                    direction: summarize(values)
                    for direction, values in by_direction.items()
                }
                result.append(
                    {
                        "model": model,
                        "family": f"{family}_direction_average",
                        "condition_id": f"{family}_shift_{int(magnitude * 100):02d}_average",
                        "shift_percent": magnitude * 100,
                        "direction": "mean_of_four",
                        "scale_factor": template["scale_factor"],
                        "rotation_deg": template["rotation_deg"],
                        **{
                            **aggregate,
                            "nme_median": float(np.mean([
                                values["nme_median"]
                                for values in direction_summaries.values()
                            ])),
                            "failure_gt_0_08_percent": float(np.mean([
                                values["failure_gt_0_08_percent"]
                                for values in direction_summaries.values()
                            ])),
                            "failure_gt_0_10_percent": float(np.mean([
                                values["failure_gt_0_10_percent"]
                                for values in direction_summaries.values()
                            ])),
                        },
                        "worst_direction": worst_direction,
                        "worst_direction_nme_mean": worst["nme_mean"],
                        "worst_direction_nme_median": worst["nme_median"],
                        "worst_direction_failure_gt_0_08_percent": worst[
                            "failure_gt_0_08_percent"
                        ],
                        "worst_direction_failure_gt_0_10_percent": worst[
                            "failure_gt_0_10_percent"
                        ],
                    }
                )
    return result


def _write_curves(summaries, output_dir):
    for family, filename, x_key, x_label in (
        ("shift_direction_average", "robustness_shift.png", "shift_percent", "Crop-center shift (%)"),
        ("scale", "robustness_scale.png", "scale_factor", "Crop side multiplier"),
        ("rotation", "robustness_rotation.png", "rotation_deg", "Rotation (degrees)"),
    ):
        fig, axis = plt.subplots(figsize=(7, 4))
        for model in CHECKPOINTS:
            rows = [
                row for row in summaries
                if row["model"] == model and row["family"] == family
            ]
            reference = next(
                row for row in summaries
                if row["model"] == model and row["family"] == "reference"
            )
            rows.sort(key=lambda row: row[x_key])
            if family == "shift_direction_average":
                axis.plot(
                    [0.0] + [row[x_key] for row in rows],
                    [reference["nme_mean"]] + [row["nme_mean"] for row in rows],
                    marker="o",
                    label=f"{model}: mean NME",
                )
                axis.plot(
                    [row[x_key] for row in rows],
                    [row["worst_direction_nme_mean"] for row in rows],
                    marker="x",
                    linestyle="--",
                    label=f"{model}: worst direction",
                )
            else:
                reference = dict(reference)
                reference[x_key] = 1.0 if x_key == "scale_factor" else 0.0
                rows.append(reference)
                rows.sort(key=lambda row: row[x_key])
                axis.plot(
                    [row[x_key] for row in rows],
                    [row["nme_mean"] for row in rows],
                    marker="o",
                    label=f"{model}: mean NME",
                )
        axis.set_xlabel(x_label)
        axis.set_ylabel("Interocular-normalized mean error")
        axis.grid(True, alpha=0.25)
        axis.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(output_dir / filename, dpi=140)
        plt.close(fig)

    fig, axis = plt.subplots(figsize=(9, 4))
    for model in CHECKPOINTS:
        rows = [
            row for row in summaries
            if row["model"] == model and row["family"] == "combined_direction_average"
        ]
        rows.sort(key=lambda row: row["condition_id"])
        axis.plot(
            [row["condition_id"].replace("_average", "") for row in rows],
            [row["nme_mean"] for row in rows],
            marker="o",
            label=model,
        )
    axis.set_ylabel("Interocular-normalized mean error")
    axis.tick_params(axis="x", rotation=20)
    axis.grid(True, alpha=0.25)
    axis.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "robustness_combinations.png", dpi=140)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args(argv)
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if not CHECKPOINTS["finetuned"].is_file():
        raise FileNotFoundError(CHECKPOINTS["finetuned"])
    if not CHECKPOINTS["baseline"].is_file():
        raise FileNotFoundError(CHECKPOINTS["baseline"])

    dataset = load_dataset("face", role="validation")
    if len(dataset) != 45:
        raise ValueError(f"Expected 45 validation images, found {len(dataset)}")
    conditions = build_conditions()
    records = []
    timings = {}
    for model_name, path in CHECKPOINTS.items():
        model_records, elapsed = evaluate_model(
            model_name, path, dataset, conditions, args.batch_size
        )
        records.extend(model_records)
        timings[model_name] = elapsed

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    raw_path = OUT_DIR / "robustness_per_sample.csv"
    fields = [
        "model", "sample_id", "image", "image_set", "condition_id", "family",
        "shift_fraction", "direction", "scale_factor", "rotation_deg", "nme",
    ]
    with raw_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)

    summaries = _condition_summaries(records)
    summary_path = OUT_DIR / "robustness_summary.csv"
    summary_fields = [
        "model", "family", "condition_id", "shift_percent", "direction",
        "scale_factor", "rotation_deg", "n_evaluations", "nme_mean",
        "nme_median", "failure_gt_0_08_percent", "failure_gt_0_10_percent",
        "worst_direction", "worst_direction_nme_mean",
        "worst_direction_nme_median", "worst_direction_failure_gt_0_08_percent",
        "worst_direction_failure_gt_0_10_percent",
    ]
    with summary_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=summary_fields)
        writer.writeheader()
        writer.writerows({key: row.get(key) for key in summary_fields} for row in summaries)

    _write_curves(summaries, OUT_DIR)
    result = {
        "role": "validation",
        "test_used": False,
        "sample_count": len(dataset),
        "condition_count": len(conditions),
        "fixed_condition_protocol": {
            "shift_only_percent": [5, 10, 15, 20],
            "shift_directions": list(SHIFT_DIRECTIONS),
            "scale_only": [0.8, 0.9, 1.1, 1.25],
            "rotation_only_degrees": [-20, -10, 10, 20],
            "combinations": [
                {"shift_percent": 5, "scale": 1.1, "rotation_deg": 10},
                {"shift_percent": 10, "scale": 0.9, "rotation_deg": 10},
                {"shift_percent": 15, "scale": 1.25, "rotation_deg": 20},
            ],
            "crop_margin": MARGIN,
        },
        "runtime_seconds": timings,
        "summary_csv": str(summary_path.relative_to(PROJECT_ROOT)),
        "per_sample_csv": str(raw_path.relative_to(PROJECT_ROOT)),
    }
    (OUT_DIR / "robustness_metadata.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
