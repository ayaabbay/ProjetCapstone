"""Evaluate the pretrained HRNet-W18 checkpoint on train and validation only."""
from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

OUTPUT_DIR = PROJECT_ROOT / "reports" / "face_baseline"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(OUTPUT_DIR / ".mplconfig"))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch

from src.face.dataset import FaceCropDataset
from src.face.heatmap import decode_heatmaps, nme
from src.face.hrnet import build_hrnet_w18, checkpoint_sha256, load_pretrained


WEIGHTS_PATH = PROJECT_ROOT / "weights" / "HR18-300W.pth"
SAMPLE_CSV = OUTPUT_DIR / "per_sample.csv"
SUMMARY_JSON = OUTPUT_DIR / "summary.json"
WEIGHTS_INFO_JSON = OUTPUT_DIR / "weights_info.json"
PREVIEW_DIR = OUTPUT_DIR / "previews"
ROLES = ("validation", "train")
IMAGE_MEAN = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
IMAGE_STD = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)
ATTRIBUTES = ("occluded", "turned", "expressive", "tilted")
POINT_GROUPS = {
    "face_contour_0_16": tuple(range(0, 17)),
    "eyebrows_17_26": tuple(range(17, 27)),
    "nose_27_35": tuple(range(27, 36)),
    "eyes_36_47": tuple(range(36, 48)),
    "mouth_48_67": tuple(range(48, 68)),
}
EXPECTED_ROLE_COUNTS = {"train": 165, "validation": 45}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _summarize(values):
    numbers = np.asarray(list(values), dtype=np.float64)
    if not len(numbers):
        return {
            "n": 0,
            "mean": None,
            "median": None,
            "p90": None,
            "max": None,
        }
    return {
        "n": int(len(numbers)),
        "mean": float(numbers.mean()),
        "median": float(np.median(numbers)),
        "p90": float(np.percentile(numbers, 90)),
        "max": float(numbers.max()),
    }


def _attribute_present(value):
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"Invalid binary attribute value: {value!r}") from error
    if number not in (0.0, 1.0):
        raise ValueError(f"Invalid binary attribute value: {value!r}")
    return number == 1.0


def _inference_input(sample):
    image = sample["image"].unsqueeze(0)
    return (image - IMAGE_MEAN) / IMAGE_STD


def _group_nmes(prediction, target, mask):
    interocular = np.linalg.norm(target[36] - target[45])
    if interocular <= 0:
        raise ValueError("Interocular distance must be positive")
    values = {}
    for name, indices in POINT_GROUPS.items():
        selected = np.asarray(indices, dtype=np.int64)
        selected = selected[mask[selected]]
        if not len(selected):
            values[name] = None
            continue
        errors = np.linalg.norm(prediction[selected] - target[selected], axis=1)
        values[name] = float(errors.mean() / interocular)
    return values


def _role_metrics(rows):
    nmes = np.asarray([row["nme"] for row in rows], dtype=np.float64)
    return {
        **_summarize(nmes),
        "failure_rate_gt_0_08_percent": float(100 * np.mean(nmes > 0.08)),
        "failure_rate_gt_0_10_percent": float(100 * np.mean(nmes > 0.10)),
        "auc_to_0_08": float(np.maximum(0.08 - nmes, 0).mean() / 0.08),
    }


def _attribute_metrics(rows):
    result = {}
    for attribute in ATTRIBUTES:
        present = [row for row in rows if row[attribute]]
        absent = [row for row in rows if not row[attribute]]
        result[attribute] = {
            "present": _summarize(row["nme"] for row in present),
            "absent": _summarize(row["nme"] for row in absent),
        }
    return result


def _point_group_metrics(rows):
    result = {}
    for name in POINT_GROUPS:
        result[name] = _summarize(
            row["group_nme"][name]
            for row in rows
            if row["group_nme"][name] is not None
        )
    return result


def _select_preview_rows(rows):
    ordered = sorted(rows, key=lambda row: row["nme"])
    selected = []
    seen = set()
    for category, candidates in (
        ("best", ordered),
        (
            "median",
            sorted(ordered, key=lambda row: abs(row["nme"] - np.median([r["nme"] for r in ordered]))),
        ),
        ("worst", list(reversed(ordered))),
    ):
        count = 0
        for row in candidates:
            identity = (row["role"], row["dataset_index"])
            if identity in seen:
                continue
            selected.append((category, row))
            seen.add(identity)
            count += 1
            if count == 4:
                break
    return selected


def _write_previews(rows, datasets, model):
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    for index, (category, row) in enumerate(_select_preview_rows(rows), start=1):
        sample = datasets[row["role"]][row["dataset_index"]]
        normalized = _inference_input(sample)
        with torch.inference_mode():
            heatmaps = model(normalized)[0].cpu().numpy()
        prediction, _ = decode_heatmaps(heatmaps)
        target = sample["keypoints_crop"].numpy()
        mask = sample["loss_mask"].numpy()
        image = np.moveaxis(sample["image"].numpy(), 0, -1)

        fig, ax = plt.subplots(figsize=(6, 6))
        ax.imshow(image, vmin=0, vmax=1)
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
        ax.set_title(f"{category} | {row['role']} | NME={row['nme']:.4f}\n{row['sample_id']}")
        ax.legend(loc="lower right", fontsize=8)
        ax.set_axis_off()
        safe_id = re.sub(r"[^A-Za-z0-9._-]+", "_", str(row["sample_id"]))
        fig.savefig(
            PREVIEW_DIR / f"{index:02d}_{category}_{safe_id}.png",
            dpi=120,
            bbox_inches="tight",
        )
        plt.close(fig)


def main():
    if not WEIGHTS_PATH.is_file():
        raise FileNotFoundError(f"Pretrained checkpoint not found: {WEIGHTS_PATH}")

    model = build_hrnet_w18(num_landmarks=68).cpu().eval()
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    checkpoint_info = load_pretrained(model, WEIGHTS_PATH)
    weights_info = {
        "path": str(WEIGHTS_PATH.relative_to(PROJECT_ROOT)),
        "size_bytes": WEIGHTS_PATH.stat().st_size,
        "sha256": _sha256(WEIGHTS_PATH),
        "source": "https://1drv.ms/u/s!AiWjZ1LamlxzeYLmza1XU-4WhnQ",
        "parameter_count": parameter_count,
        **checkpoint_info,
    }
    WEIGHTS_INFO_JSON.write_text(
        json.dumps(weights_info, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(
        "checkpoint_structure:",
        {
            "root_type": checkpoint_info["root_type"],
            "top_level_keys": checkpoint_info["root_key_count"],
            "tensor_count": checkpoint_info["tensor_count"],
            "example_layer_names": checkpoint_info["example_layer_names"],
        },
    )
    print(f"parameter_count: {parameter_count}")

    datasets = {}
    rows = []
    for role in ROLES:
        dataset = FaceCropDataset(role=role, out_size=256, margin=1.3, augment=False)
        if len(dataset) != EXPECTED_ROLE_COUNTS[role]:
            raise ValueError(
                f"Expected {EXPECTED_ROLE_COUNTS[role]} {role} samples; got {len(dataset)}"
            )
        datasets[role] = dataset
        for index in range(len(dataset)):
            sample = dataset[index]
            normalized = _inference_input(sample)
            with torch.inference_mode():
                output = model(normalized)
            prediction, confidence = decode_heatmaps(output[0].cpu().numpy())
            target = sample["keypoints_crop"].numpy()
            mask = sample["loss_mask"].numpy()
            if not mask[36] or not mask[45]:
                raise ValueError(f"Interocular landmarks masked for {sample['metadata']['sample_id']}")
            nme_value = nme(prediction, target, mask, left_idx=36, right_idx=45)
            source_row = dataset.dataset.rows[index]
            group_values = _group_nmes(prediction, target, mask)
            record = {
                "sample_id": sample["metadata"]["sample_id"],
                "role": role,
                "image": sample["metadata"]["image"],
                "dataset_index": index,
                "nme": nme_value,
                **{name: _attribute_present(source_row[name]) for name in ATTRIBUTES},
                "group_nme": group_values,
                "confidence_mean": float(confidence.mean()),
            }
            rows.append(record)

    csv_fields = [
        "sample_id",
        "role",
        "image",
        "nme",
        *ATTRIBUTES,
        *(f"nme_{name}" for name in POINT_GROUPS),
        "confidence_mean",
    ]
    with SAMPLE_CSV.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=csv_fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    **{field: row.get(field) for field in ("sample_id", "role", "image", "nme", *ATTRIBUTES, "confidence_mean")},
                    **{f"nme_{name}": row["group_nme"][name] for name in POINT_GROUPS},
                }
            )

    role_summary = {role: _role_metrics([row for row in rows if row["role"] == role]) for role in ROLES}
    combined_summary = _role_metrics(rows)
    group_summary = {
        "combined": _point_group_metrics(rows),
        **{
            role: _point_group_metrics([row for row in rows if row["role"] == role])
            for role in ROLES
        },
    }
    attribute_summary = _attribute_metrics(rows)

    timing_sample = _inference_input(datasets["validation"][0])
    with torch.inference_mode():
        for _ in range(5):
            model(timing_sample)
        start = time.perf_counter()
        for _ in range(50):
            model(timing_sample)
        elapsed = time.perf_counter() - start
    inference_timing = {
        "device": "cpu",
        "batch_size": 1,
        "warmup_passes": 5,
        "timed_passes": 50,
        "seconds_total": elapsed,
        "seconds_per_image": elapsed / 50,
        "images_per_second": 50 / elapsed,
        "torch_threads": torch.get_num_threads(),
    }

    _write_previews(rows, datasets, model)
    summary = {
        "roles_evaluated": list(ROLES),
        "sample_counts": {role: EXPECTED_ROLE_COUNTS[role] for role in ROLES},
        "parameter_count": parameter_count,
        "input_preprocessing": {
            "color_order": "RGB",
            "mean": [0.485, 0.456, 0.406],
            "std": [0.229, 0.224, 0.225],
            "checkpoint_300w_preprocessing_match": True,
            "source": "official Face300W dataset uses PIL RGB and the same ImageNet mean/std",
        },
        "nme_interocular_indices": [36, 45],
        "combined_nme": combined_summary,
        "nme_by_role": role_summary,
        "nme_by_attribute_train_validation_combined": attribute_summary,
        "nme_by_point_group": group_summary,
        "inference_timing": inference_timing,
        "preview_count": len(_select_preview_rows(rows)),
        "checkpoint": weights_info,
    }
    SUMMARY_JSON.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    print(f"weights_info: {WEIGHTS_INFO_JSON}")
    print(f"sample_csv: {SAMPLE_CSV}")
    print(f"summary_json: {SUMMARY_JSON}")
    print(f"previews: {PREVIEW_DIR}")
    print("role n mean median p90 max fail_gt_0.08% fail_gt_0.10% auc_to_0.08")
    for role in ROLES:
        metrics = role_summary[role]
        print(
            f"{role} {metrics['n']} {metrics['mean']:.6f} {metrics['median']:.6f} "
            f"{metrics['p90']:.6f} {metrics['max']:.6f} "
            f"{metrics['failure_rate_gt_0_08_percent']:.2f} "
            f"{metrics['failure_rate_gt_0_10_percent']:.2f} {metrics['auc_to_0_08']:.6f}"
        )
    print("inference_timing:", inference_timing)
    print("worst_cases:")
    for row in sorted(rows, key=lambda item: item["nme"], reverse=True)[:5]:
        print(f"{row['role']} {row['sample_id']} NME={row['nme']:.6f}")


if __name__ == "__main__":
    main()
