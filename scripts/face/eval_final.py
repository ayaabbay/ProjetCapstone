"""Freeze the HRNet choice, then evaluate it and its baseline on test once."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import math
import re
import sys
from datetime import datetime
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
import pandas as pd
import torch

from src.data.common import dataset_root, require_local
from src.data.infanface_loader import image_path, landmarks, load_labels
from src.data.phase2c_common import image_tensor, in_bounds, rgb
from src.face.crop import apply_crop, crop_affine
from src.face.heatmap import decode_heatmaps, nme
from src.face.hrnet import build_hrnet_w18, load_pretrained


OUT_DIR = PROJECT_ROOT / "reports" / "face_final"
FROZEN_CHOICE = OUT_DIR / "frozen_choice.json"
FINAL_SUMMARY = OUT_DIR / "final_test_summary.json"
FINAL_STARTED = OUT_DIR / "final_test_evaluation_started.json"
CONFIG_PATH = PROJECT_ROOT / "configs" / "face_finetune.json"
FINETUNED_PATH = PROJECT_ROOT / "weights" / "face_hrnet_best.pth"
BASELINE_PATH = PROJECT_ROOT / "weights" / "HR18-300W.pth"
TEST_PARTITION = (
    PROJECT_ROOT / "reports" / "phase2d" / "v3" / "partitions"
    / "infanface_test.csv"
)
MANIFEST_PATH = PROJECT_ROOT / "reports" / "phase2d" / "v3" / "infanface_manifest.csv"
ISSUES_PATH = PROJECT_ROOT / "reports" / "phase2d" / "v3" / "infanface_issues.csv"
DATA_ROOT = dataset_root("infanface-public")
INPUT_SIZE = 256
MARGIN = 1.3
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
ATTRIBUTES = ("occluded", "turned", "expressive", "tilted")
POINT_GROUPS = {
    "face_contour_0_16": tuple(range(0, 17)),
    "eyebrows_17_26": tuple(range(17, 27)),
    "nose_27_35": tuple(range(27, 36)),
    "eyes_36_47": tuple(range(36, 48)),
    "mouth_48_67": tuple(range(48, 68)),
}
EXPECTED_TEST_COUNT = 199


def _sha256(path: Path) -> str:
    require_local(path)
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def freeze_choice():
    if not CONFIG_PATH.is_file():
        raise FileNotFoundError(CONFIG_PATH)
    if not FINETUNED_PATH.is_file():
        raise FileNotFoundError(FINETUNED_PATH)
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    checkpoint_hash = _sha256(FINETUNED_PATH)
    frozen = {
        "frozen_at_local": datetime.now().astimezone().isoformat(),
        "selected_checkpoint": {
            "path": str(FINETUNED_PATH.relative_to(PROJECT_ROOT)),
            "sha256": checkpoint_hash,
        },
        "training_config": {
            "path": str(CONFIG_PATH.relative_to(PROJECT_ROOT)),
            "sha256": _sha256(CONFIG_PATH),
            "values": config,
        },
        "evaluation_contract": {
            "role": "test",
            "expected_retained_images": EXPECTED_TEST_COUNT,
            "crop_margin": MARGIN,
            "input_size": INPUT_SIZE,
            "normalization": {
                "mean": [0.485, 0.456, 0.406],
                "std": [0.229, 0.224, 0.225],
            },
            "nme_interocular_indices": [36, 45],
        },
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if FROZEN_CHOICE.exists():
        existing = json.loads(FROZEN_CHOICE.read_text(encoding="utf-8"))
        existing_hash = existing["selected_checkpoint"]["sha256"]
        if existing_hash != checkpoint_hash:
            raise RuntimeError(
                "Frozen checkpoint SHA differs from the selected checkpoint; "
                "refusing to alter the frozen choice"
            )
        if existing["training_config"]["sha256"] != _sha256(CONFIG_PATH):
            raise RuntimeError(
                "Training configuration changed after freezing; refusing evaluation"
            )
        return existing
    temporary = FROZEN_CHOICE.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(frozen, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(FROZEN_CHOICE)
    return frozen


def summarize(values):
    numbers = np.asarray(list(values), dtype=np.float64)
    if not numbers.size:
        return {
            "n": 0,
            "mean": None,
            "median": None,
            "p90": None,
            "max": None,
            "failure_gt_0_08_percent": None,
            "failure_gt_0_10_percent": None,
        }
    return {
        "n": int(numbers.size),
        "mean": float(numbers.mean()),
        "median": float(np.median(numbers)),
        "p90": float(np.percentile(numbers, 90)),
        "max": float(numbers.max()),
        "failure_gt_0_08_percent": float(100 * np.mean(numbers > 0.08)),
        "failure_gt_0_10_percent": float(100 * np.mean(numbers > 0.10)),
    }


def _attribute(value):
    number = float(value)
    if number not in (0.0, 1.0):
        raise ValueError(f"Invalid image-level attribute {value!r}")
    return bool(number)


def _load_models():
    fine = build_hrnet_w18(68).cpu().eval()
    state = torch.load(FINETUNED_PATH, map_location="cpu", weights_only=True)
    incompatible = fine.load_state_dict(state["model_state_dict"], strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(f"Fine-tuned checkpoint mismatch: {incompatible}")

    baseline = build_hrnet_w18(68).cpu().eval()
    baseline_info = load_pretrained(baseline, BASELINE_PATH)
    if baseline_info["missing_keys"] or baseline_info["unexpected_keys"]:
        raise RuntimeError("Baseline checkpoint did not load strictly")
    return {"finetuned": fine, "baseline": baseline}


def _excluded_google73(manifest_path, issues_path):
    pattern = re.compile(r"google[-_]?0*73", re.IGNORECASE)
    found = {}
    if manifest_path.is_file():
        manifest = pd.read_csv(manifest_path, keep_default_na=False)
        if "image" in manifest:
            candidates = manifest.loc[
                manifest["image"].astype(str).map(lambda value: bool(pattern.search(value)))
            ]
            for record in candidates.to_dict("records"):
                image = str(record["image"])
                eligible = str(record.get("eligible", "")).lower() == "true"
                if not eligible or str(record.get("exclusion_reason", "")):
                    found[image] = {
                        "image": image,
                        "exclusion_reason": record.get("exclusion_reason", ""),
                        "source": "infanface_manifest.csv",
                    }
    if issues_path.is_file():
        issues = pd.read_csv(issues_path, keep_default_na=False)
        if "image" in issues:
            candidates = issues.loc[
                issues["image"].astype(str).map(lambda value: bool(pattern.search(value)))
            ]
            for record in candidates.to_dict("records"):
                image = str(record["image"])
                found.setdefault(
                    image,
                    {
                        "image": image,
                        "exclusion_reason": record.get("issue", ""),
                        "source": "infanface_issues.csv",
                    },
                )
    return list(found.values())


def _test_rows(partition_path):
    require_local(partition_path)
    frame = pd.read_csv(partition_path, keep_default_na=False)
    required = {
        "sample_id",
        "image",
        "label_row",
        "role",
        "eligible",
        "width",
        "height",
        *ATTRIBUTES,
    }
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Test partition columns missing: {sorted(missing)}")
    if set(frame["role"].astype(str)) != {"test"}:
        raise ValueError("The direct test partition contains a non-test role")
    eligible = frame["eligible"].astype(str).str.lower().eq("true")
    rows = frame.loc[eligible].to_dict("records")
    if len(rows) != EXPECTED_TEST_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_TEST_COUNT} retained test images, found {len(rows)}"
        )
    if any("google-73" in str(row["image"]).lower() for row in rows):
        raise ValueError("The excluded google-73 image unexpectedly appears in test rows")
    return rows


def _load_test_item(row, labels):
    label_index = int(row["label_row"])
    if not 0 <= label_index < len(labels):
        raise ValueError(f"Invalid test label_row for {row['sample_id']}: {label_index}")
    label = labels.iloc[label_index]
    points = landmarks(label).astype(np.float32)
    image = rgb(image_path(label, root=DATA_ROOT.parent))
    height, width = image.shape[:2]
    if (width, height) != (int(row["width"]), int(row["height"])):
        raise ValueError(f"Test image dimensions changed: {row['image']}")
    valid = in_bounds(points, width, height)
    affine, inverse = crop_affine(points, valid, out_size=INPUT_SIZE, margin=MARGIN)
    crop_rgb, points_crop, mask_crop = apply_crop(
        image, points, valid, affine, INPUT_SIZE
    )
    if not mask_crop[36] or not mask_crop[45]:
        raise ValueError(f"Test interocular landmarks out of crop: {row['sample_id']}")
    return image, points, valid, crop_rgb, points_crop, mask_crop, inverse


def _group_values(prediction, target, mask):
    interocular = float(np.linalg.norm(target[36] - target[45]))
    if interocular <= 0:
        raise ValueError("Interocular distance must be positive")
    values = {}
    for name, indices in POINT_GROUPS.items():
        selected = np.asarray(indices, dtype=np.int64)
        selected = selected[mask[selected]]
        if not len(selected):
            values[name] = None
        else:
            errors = np.linalg.norm(
                prediction[selected] - target[selected], axis=1
            )
            values[name] = float(errors.mean() / interocular)
    return values


def _select_preview_rows(rows):
    ordered = sorted(rows, key=lambda row: row["nme"])
    median_value = float(np.median([row["nme"] for row in ordered]))
    selected, seen = [], set()
    for category, candidates in (
        ("best", ordered),
        ("median", sorted(ordered, key=lambda row: abs(row["nme"] - median_value))),
        ("worst", list(reversed(ordered))),
    ):
        count = 0
        for row in candidates:
            if row["sample_id"] in seen:
                continue
            selected.append((category, row))
            seen.add(row["sample_id"])
            count += 1
            if count == 4:
                break
    return selected


def _write_previews(selected, preview_data):
    preview_dir = OUT_DIR / "previews_test"
    preview_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for index, (category, row) in enumerate(selected, start=1):
        image, target, prediction, mask = preview_data[row["sample_id"]]
        fig, ax = plt.subplots(figsize=(6, 6))
        ax.imshow(image)
        ax.scatter(
            target[mask, 0],
            target[mask, 1],
            s=13,
            c="lime",
            marker="o",
            edgecolors="black",
            linewidths=0.25,
            label="ground truth",
        )
        ax.scatter(
            prediction[mask, 0],
            prediction[mask, 1],
            s=15,
            c="red",
            marker="x",
            linewidths=0.8,
            label="prediction",
        )
        ax.set_xlim(-0.5, 255.5)
        ax.set_ylim(255.5, -0.5)
        ax.set_title(
            f"{category} | test | NME={row['nme']:.4f}\n{row['sample_id']}"
        )
        ax.legend(loc="lower right", fontsize=8)
        ax.set_axis_off()
        safe_id = re.sub(r"[^A-Za-z0-9._-]+", "_", row["sample_id"])
        name = f"{index:02d}_{category}_{safe_id}.png"
        fig.savefig(preview_dir / name, dpi=120, bbox_inches="tight")
        plt.close(fig)
        written.append(name)
    return written


def evaluate_once():
    frozen = freeze_choice()
    current_hash = _sha256(FINETUNED_PATH)
    if frozen["selected_checkpoint"]["sha256"] != current_hash:
        raise RuntimeError("Frozen checkpoint changed after selection")
    if FINAL_SUMMARY.exists():
        raise FileExistsError(
            f"Final test evaluation already exists; refusing a second evaluation: {FINAL_SUMMARY}"
        )
    if FINAL_STARTED.exists():
        raise FileExistsError(
            "A final test evaluation was already started; refusing to reopen test data"
        )
    for required in (TEST_PARTITION, DATA_ROOT / "labels.csv", BASELINE_PATH):
        require_local(required)
    if not MANIFEST_PATH.is_file():
        raise FileNotFoundError("Required v3 manifest is missing")
    FINAL_STARTED.write_text(
        json.dumps(
            {
                "started_at_local": datetime.now().astimezone().isoformat(),
                "checkpoint_sha256": current_hash,
                "partition": str(TEST_PARTITION.relative_to(PROJECT_ROOT)),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    # This is the first read of any test partition, after frozen_choice.json exists.
    rows = _test_rows(TEST_PARTITION)
    labels = load_labels(root=DATA_ROOT.parent)
    excluded = _excluded_google73(MANIFEST_PATH, ISSUES_PATH)
    models = _load_models()
    per_sample = []
    preview_records = []
    preview_data = {}

    for index, row in enumerate(rows):
        image, points, valid, crop_rgb, points_crop, mask_crop, inverse = (
            _load_test_item(row, labels)
        )
        tensor = image_tensor(crop_rgb).unsqueeze(0)
        normalized = (tensor - MEAN) / STD
        image_set = Path(str(row["image"])).parts[1]
        attrs = {name: _attribute(row[name]) for name in ATTRIBUTES}
        for model_name, model in models.items():
            with torch.inference_mode():
                heatmaps = model(normalized)
            prediction_crop, confidence = decode_heatmaps(
                heatmaps[0].detach().cpu().numpy(), input_size=INPUT_SIZE
            )
            score = nme(prediction_crop, points_crop, mask_crop)
            groups = _group_values(prediction_crop, points_crop, mask_crop)
            record = {
                "model": model_name,
                "role": "test",
                "sample_id": str(row["sample_id"]),
                "image": str(row["image"]),
                "image_set": image_set,
                "nme": score,
                "confidence_mean": float(confidence.mean()),
                **attrs,
                **{f"nme_{name}": value for name, value in groups.items()},
            }
            per_sample.append(record)
            if model_name == "finetuned":
                preview_records.append(record)
                preview_data[str(row["sample_id"])] = (
                    np.moveaxis(crop_rgb, 2, 0).transpose(1, 2, 0),
                    points_crop,
                    prediction_crop,
                    mask_crop,
                )

    model_names = ("finetuned", "baseline")
    overall = {
        model_name: summarize(
            row["nme"] for row in per_sample if row["model"] == model_name
        )
        for model_name in model_names
    }
    by_attribute = {}
    for model_name in model_names:
        model_rows = [row for row in per_sample if row["model"] == model_name]
        by_attribute[model_name] = {}
        for attribute in ATTRIBUTES:
            by_attribute[model_name][attribute] = {}
            for label, present in (("present", True), ("absent", False)):
                selected = [row for row in model_rows if row[attribute] is present]
                by_attribute[model_name][attribute][label] = summarize(
                    row["nme"] for row in selected
                )
    by_group = {
        model_name: {
            group: summarize(
                row[f"nme_{group}"]
                for row in per_sample
                if row["model"] == model_name and row[f"nme_{group}"] is not None
            )
            for group in POINT_GROUPS
        }
        for model_name in model_names
    }
    by_source = {
        model_name: {
            image_set: summarize(
                row["nme"]
                for row in per_sample
                if row["model"] == model_name and row["image_set"] == image_set
            )
            for image_set in ("ads", "google", "google2", "youtube", "youtube2")
        }
        for model_name in model_names
    }
    preview_files = _write_previews(
        _select_preview_rows(preview_records), preview_data
    )

    sample_fields = [
        "model",
        "role",
        "sample_id",
        "image",
        "image_set",
        "nme",
        "confidence_mean",
        *ATTRIBUTES,
        *(f"nme_{group}" for group in POINT_GROUPS),
    ]
    sample_csv = OUT_DIR / "test_per_sample.csv"
    with sample_csv.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=sample_fields)
        writer.writeheader()
        writer.writerows(
            {key: record.get(key) for key in sample_fields}
            for record in per_sample
        )

    result = {
        "role_evaluated": "test",
        "test_evaluation_count": 1,
        "retained_test_images": len(rows),
        "excluded_google_73": {
            "count": len(excluded),
            "records": excluded,
            "expected_count": 1,
            "verified": len(excluded) == 1,
        },
        "frozen_choice": str(FROZEN_CHOICE.relative_to(PROJECT_ROOT)),
        "fine_tuned_checkpoint_sha256": current_hash,
        "nme_interocular_indices": [36, 45],
        "overall": overall,
        "by_attribute": by_attribute,
        "by_point_group": by_group,
        "by_image_set": by_source,
        "previews": {
            "count": len(preview_files),
            "directory": str((OUT_DIR / "previews_test").relative_to(PROJECT_ROOT)),
            "files": preview_files,
            "model": "finetuned",
        },
        "per_sample_csv": str(sample_csv.relative_to(PROJECT_ROOT)),
    }
    FINAL_SUMMARY.write_text(
        json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--freeze-only",
        action="store_true",
        help="Write/verify frozen_choice.json without opening any test files",
    )
    args = parser.parse_args(argv)
    frozen = freeze_choice()
    if args.freeze_only:
        print(json.dumps(frozen, indent=2, ensure_ascii=False))
        return
    evaluate_once()


if __name__ == "__main__":
    main()
