"""Verify origin -> crop -> heatmap -> decode -> origin on train/validation."""
from __future__ import annotations

import csv
import os
from pathlib import Path
import re
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

OUTPUT_DIR = PROJECT_ROOT / "reports" / "face_crop_analysis" / "roundtrip"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(OUTPUT_DIR / ".matplotlib"))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from src.face.dataset import FaceCropDataset
from src.face.heatmap import decode_heatmaps, map_back, nme


CSV_PATH = OUTPUT_DIR / "roundtrip.csv"
SUMMARY_PATH = OUTPUT_DIR / "summary.csv"
PREVIEW_DIR = OUTPUT_DIR / "previews"
ROLES = ("train", "validation")
RESULT_FIELDS = (
    "sample_id",
    "role",
    "image",
    "mean_error_crop_px",
    "mean_error_original_px",
    "max_error_original_px",
    "nme",
    "crop_side_original_px",
    "nb_points_masques",
    "nb_points_hors_crop",
)
SUMMARY_FIELDS = (
    "group",
    "n_samples",
    "crop_error_median_px",
    "crop_error_p90_px",
    "crop_error_max_px",
    "error_median_original_px",
    "error_p90_original_px",
    "error_max_original_px",
    "nme_median",
    "nme_p90",
    "nme_max",
    "samples_with_points_outside_crop",
    "crop_side_min_original_px",
    "crop_side_median_original_px",
    "crop_side_p90_original_px",
    "crop_side_max_original_px",
    "crop_side_lt_48_px",
)


def _summary(group, rows):
    crop_errors = np.asarray([row["mean_error_crop_px"] for row in rows], dtype=np.float64)
    errors = np.asarray([row["mean_error_original_px"] for row in rows], dtype=np.float64)
    nmes = np.asarray([row["nme"] for row in rows], dtype=np.float64)
    sides = np.asarray([row["crop_side_original_px"] for row in rows], dtype=np.float64)
    outside = sum(int(row["nb_points_hors_crop"] > 0) for row in rows)
    return {
        "group": group,
        "n_samples": len(rows),
        "crop_error_median_px": float(np.median(crop_errors)),
        "crop_error_p90_px": float(np.percentile(crop_errors, 90)),
        "crop_error_max_px": float(np.max(crop_errors)),
        "error_median_original_px": float(np.median(errors)),
        "error_p90_original_px": float(np.percentile(errors, 90)),
        "error_max_original_px": float(np.max(errors)),
        "nme_median": float(np.median(nmes)),
        "nme_p90": float(np.percentile(nmes, 90)),
        "nme_max": float(np.max(nmes)),
        "samples_with_points_outside_crop": outside,
        "crop_side_min_original_px": float(np.min(sides)),
        "crop_side_median_original_px": float(np.median(sides)),
        "crop_side_p90_original_px": float(np.percentile(sides, 90)),
        "crop_side_max_original_px": float(np.max(sides)),
        "crop_side_lt_48_px": int(np.count_nonzero(sides < 48)),
    }


def _select_preview_candidates(candidates):
    ordered = sorted(candidates, key=lambda item: item["crop_side_original_px"])
    tiers = np.array_split(np.arange(len(ordered)), 3)
    selected = []
    for category, tier in zip(("small", "medium", "large"), tiers):
        if len(tier) < 4:
            raise ValueError(f"Not enough samples in the {category} crop tier")
        indexes = np.linspace(0, len(tier) - 1, 4, dtype=int)
        selected.extend((category, ordered[int(tier[index])]) for index in indexes)
    return selected


def _write_previews(candidates):
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    for number, (category, candidate) in enumerate(_select_preview_candidates(candidates), start=1):
        sample = candidate["dataset"][candidate["index"]]
        metadata = sample["metadata"]
        image = np.moveaxis(sample["image"].numpy(), 0, -1)
        points = sample["keypoints_crop"].numpy()
        mask = sample["loss_mask"].numpy()
        maps = sample["heatmaps"].numpy()
        active_maps = maps[sample["target_weight"].numpy() > 0]
        combined = active_maps.max(axis=0) if len(active_maps) else np.zeros(maps.shape[-2:])
        size = image.shape[0]

        fig, ax = plt.subplots(figsize=(6, 6))
        ax.imshow(image, vmin=0, vmax=1)
        ax.imshow(
            combined,
            cmap="turbo",
            alpha=0.36,
            vmin=0,
            vmax=1,
            extent=(-0.5, size - 0.5, size - 0.5, -0.5),
            interpolation="bilinear",
        )
        ax.scatter(points[mask, 0], points[mask, 1], s=10, c="white", edgecolors="black", linewidths=0.3)
        for index, color in ((36, "red"), (45, "yellow")):
            if mask[index]:
                ax.scatter(
                    [points[index, 0]],
                    [points[index, 1]],
                    s=36,
                    c=color,
                    edgecolors="black",
                    linewidths=0.6,
                    zorder=5,
                )
                ax.annotate(str(index), points[index], xytext=(3, -3), textcoords="offset points", color=color)
        ax.set_xlim(-0.5, size - 0.5)
        ax.set_ylim(size - 0.5, -0.5)
        ax.set_title(
            f"{category} | {metadata['role']} | crop={metadata['crop_side_original']:.1f}px\n"
            f"{metadata['sample_id']}"
        )
        ax.set_axis_off()
        safe_id = re.sub(r"[^A-Za-z0-9._-]+", "_", str(metadata["sample_id"]))
        fig.savefig(PREVIEW_DIR / f"{number:02d}_{category}_{safe_id}.png", dpi=120, bbox_inches="tight")
        plt.close(fig)


def main():
    all_rows = []
    candidates = []
    for role in ROLES:
        dataset = FaceCropDataset(role=role, out_size=256, margin=1.3, augment=False)
        for index in range(len(dataset)):
            sample = dataset[index]
            metadata = sample["metadata"]
            original_points = np.asarray(metadata["original_keypoints"], dtype=np.float64)
            original_mask = np.asarray(metadata["original_loss_mask"], dtype=bool)
            crop_points = sample["keypoints_crop"].numpy()
            crop_mask = sample["loss_mask"].numpy()
            weights = sample["target_weight"].numpy() > 0
            evaluable = original_mask & crop_mask & weights
            if not evaluable.any():
                raise ValueError(f"No roundtrip landmarks available for {metadata['sample_id']}")

            decoded_crop, _ = decode_heatmaps(sample["heatmaps"].numpy())
            decoded_original = map_back(decoded_crop, sample["inverse"].numpy())
            crop_errors = np.linalg.norm(decoded_crop[evaluable] - crop_points[evaluable], axis=1)
            original_errors = np.linalg.norm(
                decoded_original[evaluable] - original_points[evaluable], axis=1
            )
            points_outside = int(np.count_nonzero(original_mask & ~crop_mask))
            sample_nme = nme(decoded_original, original_points, evaluable)
            all_rows.append(
                {
                    "sample_id": metadata["sample_id"],
                    "role": role,
                    "image": metadata["image"],
                    "mean_error_crop_px": float(crop_errors.mean()),
                    "mean_error_original_px": float(original_errors.mean()),
                    "max_error_original_px": float(original_errors.max()),
                    "nme": sample_nme,
                    "crop_side_original_px": metadata["crop_side_original"],
                    "nb_points_masques": int(len(original_mask) - crop_mask.sum()),
                    "nb_points_hors_crop": points_outside,
                }
            )
            candidates.append(
                {
                    "role": role,
                    "index": index,
                    "dataset": dataset,
                    "crop_side_original_px": metadata["crop_side_original"],
                }
            )

    with CSV_PATH.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=RESULT_FIELDS)
        writer.writeheader()
        writer.writerows(all_rows)

    summary = [_summary("all", all_rows)]
    summary.extend(_summary(role, [row for row in all_rows if row["role"] == role]) for role in ROLES)
    with SUMMARY_PATH.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(summary)
    _write_previews(candidates)

    print(f"Analyzed {len(all_rows)} samples from roles: {', '.join(ROLES)}")
    print(f"CSV: {CSV_PATH}")
    print(f"Summary: {SUMMARY_PATH}")
    print(f"Previews: {PREVIEW_DIR}")
    print(
        "group n crop_err_med crop_err_p90 crop_err_max "
        "origin_err_med origin_err_p90 origin_err_max nme_med nme_p90 nme_max "
        "samples_outside crop_side_min crop_side_med crop_side_p90 crop_side_max crop_lt_48"
    )
    for row in summary:
        print(
            f"{row['group']} {row['n_samples']} "
            f"{row['crop_error_median_px']:.4f} "
            f"{row['crop_error_p90_px']:.4f} "
            f"{row['crop_error_max_px']:.4f} "
            f"{row['error_median_original_px']:.4f} "
            f"{row['error_p90_original_px']:.4f} "
            f"{row['error_max_original_px']:.4f} "
            f"{row['nme_median']:.6f} {row['nme_p90']:.6f} {row['nme_max']:.6f} "
            f"{row['samples_with_points_outside_crop']} "
            f"{row['crop_side_min_original_px']:.2f} "
            f"{row['crop_side_median_original_px']:.2f} "
            f"{row['crop_side_p90_original_px']:.2f} "
            f"{row['crop_side_max_original_px']:.2f} {row['crop_side_lt_48_px']}"
        )


if __name__ == "__main__":
    main()
