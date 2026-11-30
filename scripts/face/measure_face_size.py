"""Measure InfAnFace landmark bounding boxes on the prepared 256x256 inputs."""
from __future__ import annotations

import csv
from pathlib import Path, PurePosixPath
import re
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

from src.data.model_inputs import load_dataset


OUTPUT_DIR = PROJECT_ROOT / "reports" / "face_crop_analysis"
CSV_PATH = OUTPUT_DIR / "face_sizes.csv"
SUMMARY_PATH = OUTPUT_DIR / "summary.csv"
PREVIEW_DIR = OUTPUT_DIR / "previews"
ROLES = ("train", "validation")
IMAGE_SETS = ("ads", "google", "google2", "youtube", "youtube2")
EXPECTED_SIZE = (3, 256, 256)
SUMMARY_FIELDS = (
    "image_set",
    "n_images",
    "median_side_max_256_px",
    "min_side_max_256_px",
    "max_side_max_256_px",
    "p10_side_max_256_px",
    "p90_side_max_256_px",
    "count_lt_64_px",
    "percent_lt_64_px",
    "count_lt_96_px",
    "percent_lt_96_px",
)


def _sample_record(sample: dict, role: str) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray]:
    metadata = sample["metadata"]
    image = sample["image"].detach().cpu().numpy()
    if image.shape != EXPECTED_SIZE:
        raise ValueError(f"Expected image shape {EXPECTED_SIZE}; got {image.shape}")
    if not np.isfinite(image).all() or image.min() < 0 or image.max() > 1:
        raise ValueError("Expected finite, unnormalized image values in [0, 1]")

    points = sample["keypoints"].detach().cpu().numpy()
    mask = sample["loss_mask"].detach().cpu().numpy().astype(bool, copy=False)
    if points.shape != (68, 2) or mask.shape != (68,):
        raise ValueError(f"Expected 68 facial points and mask; got {points.shape}, {mask.shape}")
    valid_points = points[mask]
    if not len(valid_points):
        raise ValueError(f"No valid landmarks for sample {metadata.get('sample_id')}")
    if not np.isfinite(valid_points).all():
        raise ValueError(f"Non-finite valid landmarks for sample {metadata.get('sample_id')}")

    original_points = np.asarray(metadata["original_keypoints"], dtype=np.float64)
    if original_points.shape != (68, 2):
        raise ValueError(f"Expected 68 original landmarks; got {original_points.shape}")
    valid_original = original_points[mask]
    if not np.isfinite(valid_original).all():
        raise ValueError(f"Non-finite original valid landmarks for sample {metadata.get('sample_id')}")

    image_path = PurePosixPath(str(metadata["image"]))
    if len(image_path.parts) != 3 or image_path.parts[0] != "images":
        raise ValueError(f"Unexpected InfAnFace image path: {metadata['image']}")
    image_set = image_path.parts[1]
    if image_set not in IMAGE_SETS:
        raise ValueError(f"Unexpected InfAnFace image set: {image_set}")

    width_original = int(metadata["width"])
    height_original = int(metadata["height"])
    if width_original <= 0 or height_original <= 0:
        raise ValueError(f"Invalid original image dimensions for {metadata.get('sample_id')}")

    minimum = valid_points.min(axis=0)
    maximum = valid_points.max(axis=0)
    width_256, height_256 = maximum - minimum
    side_max_256 = float(max(width_256, height_256))

    original_minimum = valid_original.min(axis=0)
    original_maximum = valid_original.max(axis=0)
    original_width, original_height = original_maximum - original_minimum
    original_side_max = float(max(original_width, original_height))
    # The longest original image dimension maps to 256 pixels under square letterboxing.
    ratio_original = original_side_max / max(width_original, height_original)

    record = {
        "sample_id": metadata["sample_id"],
        "role": role,
        "image-set": image_set,
        "width_original": width_original,
        "height_original": height_original,
        "side_max_256": side_max_256,
        "ratio_256": side_max_256 / 256,
        "ratio_original": ratio_original,
        "nb_points_valides": int(mask.sum()),
    }
    return record, image, valid_points, np.stack((minimum, maximum))


def _summary_row(group_name: str, records: list[dict]) -> dict:
    if not records:
        return {
            "image_set": group_name,
            "n_images": 0,
            **{field: "" for field in SUMMARY_FIELDS[2:]},
        }
    sizes = np.asarray([item["side_max_256"] for item in records], dtype=np.float64)
    count_lt_64 = int(np.count_nonzero(sizes < 64))
    count_lt_96 = int(np.count_nonzero(sizes < 96))
    return {
        "image_set": group_name,
        "n_images": len(sizes),
        "median_side_max_256_px": float(np.median(sizes)),
        "min_side_max_256_px": float(np.min(sizes)),
        "max_side_max_256_px": float(np.max(sizes)),
        "p10_side_max_256_px": float(np.percentile(sizes, 10)),
        "p90_side_max_256_px": float(np.percentile(sizes, 90)),
        "count_lt_64_px": count_lt_64,
        "percent_lt_64_px": 100 * count_lt_64 / len(sizes),
        "count_lt_96_px": count_lt_96,
        "percent_lt_96_px": 100 * count_lt_96 / len(sizes),
    }


def _select_preview_samples(samples: list[dict]) -> list[tuple[str, dict]]:
    ordered = sorted(samples, key=lambda item: item["record"]["side_max_256"])
    tiers = np.array_split(np.arange(len(ordered)), 3)
    selected = []
    for label, tier in zip(("small", "medium", "large"), tiers):
        if len(tier) < 4:
            raise ValueError(f"Not enough samples in {label} tier for previews")
        indexes = np.linspace(0, len(tier) - 1, 4, dtype=int)
        selected.extend((label, ordered[int(tier[index])]) for index in indexes)
    return selected


def _write_previews(samples: list[dict]) -> None:
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    for index, (category, item) in enumerate(_select_preview_samples(samples), start=1):
        record = item["record"]
        image = np.moveaxis(item["image"], 0, -1)
        points = item["valid_points"]
        bounds = item["bounds"]
        low, high = bounds
        fig, ax = plt.subplots(figsize=(6, 6))
        ax.imshow(image, vmin=0, vmax=1)
        ax.scatter(points[:, 0], points[:, 1], s=12, c="cyan", edgecolors="black", linewidths=0.25)
        ax.add_patch(
            Rectangle(
                (low[0], low[1]),
                high[0] - low[0],
                high[1] - low[1],
                fill=False,
                edgecolor="red",
                linewidth=1.5,
            )
        )
        ax.set_xlim(-0.5, 255.5)
        ax.set_ylim(255.5, -0.5)
        ax.set_title(
            f"{category} | {record['role']} | side={record['side_max_256']:.1f}px\n"
            f"{record['sample_id']}"
        )
        ax.set_axis_off()
        safe_id = re.sub(r"[^A-Za-z0-9._-]+", "_", str(record["sample_id"]))
        fig.savefig(PREVIEW_DIR / f"{index:02d}_{category}_{safe_id}.png", dpi=120, bbox_inches="tight")
        plt.close(fig)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    samples = []
    records = []
    for role in ROLES:
        dataset = load_dataset("face", role=role)
        for index in range(len(dataset)):
            record, image, valid_points, bounds = _sample_record(dataset[index], role)
            records.append(record)
            samples.append(
                {"record": record, "image": image, "valid_points": valid_points, "bounds": bounds}
            )

    sample_ids = [record["sample_id"] for record in records]
    if len(sample_ids) != len(set(sample_ids)):
        raise ValueError("Duplicate sample_id found across train and validation")
    if not {record["image-set"] for record in records}.issubset(IMAGE_SETS):
        raise ValueError("Unexpected image set in train or validation")

    with CSV_PATH.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)

    summary = [_summary_row("all", records)]
    summary.extend(
        _summary_row(image_set, [record for record in records if record["image-set"] == image_set])
        for image_set in IMAGE_SETS
    )
    with SUMMARY_PATH.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(summary)

    _write_previews(samples)
    print(f"Analyzed {len(records)} samples from roles: {', '.join(ROLES)}")
    print(f"CSV: {CSV_PATH}")
    print(f"Summary CSV: {SUMMARY_PATH}")
    print(f"Previews: {PREVIEW_DIR}")
    print(
        "image_set  n  median  min  max  p10  p90  <64px n (%)  <96px n (%)"
    )
    for row in summary:
        if row["n_images"] == 0:
            print(f"{row['image_set']:<10}   0  unavailable (no train/validation samples)")
            continue
        print(
            f"{row['image_set']:<10} {row['n_images']:>3} "
            f"{row['median_side_max_256_px']:>7.2f} "
            f"{row['min_side_max_256_px']:>6.2f} "
            f"{row['max_side_max_256_px']:>6.2f} "
            f"{row['p10_side_max_256_px']:>6.2f} "
            f"{row['p90_side_max_256_px']:>6.2f} "
            f"{row['count_lt_64_px']:>3} ({row['percent_lt_64_px']:>5.1f}%) "
            f"{row['count_lt_96_px']:>3} ({row['percent_lt_96_px']:>5.1f}%)"
        )


if __name__ == "__main__":
    main()
