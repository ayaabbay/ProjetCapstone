"""Local SyRIP pilot, checkpoint and prediction contracts."""

from __future__ import annotations

import hashlib
import importlib.metadata
import io
import json
import os
from pathlib import Path
import re
import sys

import cv2
import numpy as np
from PIL import Image
import torch

from .common import PROJECT_ROOT, check_disk_space, checked_path, require_local, sha256
from .syrip_yolo import OUT, SOURCE, PreparedDataset, csv_rows, decode_label, local_bytes, validate_image_readonly

CONFIG = PROJECT_ROOT / "configs/yolo_syrip/finetuning.json"
RUNS = PROJECT_ROOT / "runs/finetuning"
MANIFEST = OUT / "view_manifest.csv"
DIAGNOSTIC = OUT / "overfit4_manifest.csv"
COCO17 = (
    "nose", "left_eye", "right_eye", "left_ear", "right_ear", "left_shoulder", "right_shoulder",
    "left_elbow", "right_elbow", "left_wrist", "right_wrist", "left_hip", "right_hip", "left_knee",
    "right_knee", "left_ankle", "right_ankle",
)
MINIMUM_SPACE = 3 * 1024**3


def settings():
    return json.loads(local_bytes(CONFIG))


def pilot_views(cfg, *, partition_manifests=None):
    if sha256(MANIFEST) != cfg["view_manifest_sha256"] or sha256(DIAGNOSTIC) != cfg["diagnostic_manifest_sha256"]:
        raise ValueError("The pinned SyRIP pilot manifests changed")
    train, val = (
        PreparedDataset(
            role=role, size=cfg["image_size"], cohort="real", source_root=SOURCE,
            manifest_path=partition_manifests[role] if partition_manifests is not None else None,
        )
        for role in ("train", "validation")
    )
    if len(train) != 143 or len(val) != 42:
        raise ValueError("Expected exactly 143 train and 42 validation examples")
    all_rows = train.rows + val.rows
    for key in ("sample_id", "group_id", "image", "source_sha256", "pixel_sha256", "view_image", "label_path"):
        left, right = ({row[key] for row in ds.rows} for ds in (train, val))
        if "" in left | right or left & right:
            raise ValueError(f"Missing or shared train/validation field: {key}")
    sources = {(row["annotation_file"], row["annotation_sha256"]) for row in all_rows}
    for name, digest in sources:
        path = checked_path(SOURCE, name)
        source = local_bytes(path)
        categories = json.loads(source)["categories"]
        if (hashlib.sha256(source).hexdigest() != digest or len(categories) != 1
                or categories[0]["name"] != "person" or tuple(categories[0]["keypoints"]) != COCO17):
            raise ValueError("SyRIP COCO17 metadata or source hash differs")
    diag_rows = csv_rows(DIAGNOSTIC)
    train_rows = {row["sample_id"]: row for row in train.rows}
    if len(diag_rows) != 4 or len({row["group_id"] for row in diag_rows}) != 4:
        raise ValueError("Expected four diagnostic images in separate train groups")
    if any(train_rows.get(row["sample_id"]) != row for row in diag_rows):
        raise ValueError("Diagnostic rows must match the real train manifest")
    diagnostic = PreparedDataset(
        role="train", size=cfg["image_size"], cohort="real", source_root=SOURCE,
        sample_ids={row["sample_id"] for row in diag_rows},
    )
    return train, val, diagnostic


def original_label(row):
    path = checked_path(OUT, row["label_path"])
    blob = local_bytes(path)
    if hashlib.sha256(blob).hexdigest() != row["label_sha256"]:
        raise ValueError(f"Prepared label hash changed for {row['sample_id']}")
    return decode_label(blob.decode())


def raw_bgr(row):
    path = checked_path(SOURCE, row["image"])
    blob = validate_image_readonly(path, row["source_sha256"], (int(row["width"]), int(row["height"])))
    with Image.open(io.BytesIO(blob)) as image:
        return cv2.cvtColor(np.asarray(image.convert("RGB")), cv2.COLOR_RGB2BGR)


def loss_batch(batch):
    images, boxes, points = batch["image"], batch["boxes"], batch["keypoints"]
    count = len(images)
    if (images.ndim != 4 or images.shape[1] != 3 or boxes.shape != (count, 1, 4)
            or points.shape != (count, 1, 17, 3)):
        raise ValueError("Expected one person with 17 triplets per input")
    if not all(t.dtype == torch.float32 and torch.isfinite(t).all() for t in (images, boxes, points)):
        raise ValueError("Image and targets must be finite float32 tensors")
    if not torch.equal(batch["supervision_mask"], points[..., 2] > 0):
        raise ValueError("COCO visibility mask differs")
    return {"img": images, "bboxes": boxes[:, 0], "keypoints": points[:, 0],
            "cls": torch.zeros((count, 1), dtype=torch.float32), "batch_idx": torch.arange(count)}


def _model_runtime(cfg, runtime_dir=None):
    if Path(sys.prefix).resolve() != PROJECT_ROOT / ".venv":
        raise RuntimeError("Run this command with the project .venv/bin/python")
    try:
        version = importlib.metadata.version("ultralytics")
    except importlib.metadata.PackageNotFoundError:
        version = None
    if version != cfg["ultralytics_version"]:
        raise RuntimeError(f"Install Ultralytics {cfg['ultralytics_version']} before use")
    check_disk_space(PROJECT_ROOT, MINIMUM_SPACE)
    config_dir = checked_path(PROJECT_ROOT, runtime_dir or "runs/finetuning/.runtime")
    if not config_dir.is_relative_to(RUNS):
        raise ValueError("Runtime path must remain under runs/finetuning")
    config_dir.mkdir(parents=True, exist_ok=True)
    os.environ.update(YOLO_CONFIG_DIR=str(config_dir), YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false")
    from ultralytics import YOLO, settings as yolo_settings

    yolo_settings.update({**dict.fromkeys(
        ("sync", "hub", "clearml", "comet", "dvc", "mlflow", "neptune", "raytune", "tensorboard", "wandb"), False
    ), "runs_dir": str(RUNS)})
    torch.set_num_threads(cfg["threads"])
    return YOLO


def load_model(path, cfg, *, baseline=False, runtime_dir=None):
    path = Path(path).resolve(strict=True)
    require_local(path)
    if path.suffix != ".pt":
        raise ValueError("An existing local .pt checkpoint is required")
    digest = sha256(path)
    if baseline:
        if digest != cfg["weights"]["sha256"]:
            raise ValueError("The baseline SHA-256 differs from the publisher's pointer")
    else:
        if not path.is_relative_to(RUNS) or path.name not in {"best.pt", "last.pt"}:
            raise ValueError("Fine-tuned weights must be a local run checkpoint")
        provenance = json.loads(local_bytes(path.parent / "run.json"))
        if provenance.get("checkpoints", {}).get(path.name) != digest:
            raise ValueError("The checkpoint differs from the run record")
    model = _model_runtime(cfg, runtime_dir)(str(path), task="pose")
    head = model.model.model[-1]
    names = model.names
    if (model.task != "pose" or head.nc != 1 or list(head.kpt_shape) != [17, 3]
            or names != {0: "person"} or model.model.yaml.get("channels", 3) != 3):
        raise ValueError("Checkpoint must contain RGB person pose with COCO17")
    return model, digest


def predict(model, frame, cfg, *, confidence=None):
    if frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
        raise ValueError("A local BGR uint8 frame is required")
    from .syrip_pose_predictor import LetterboxPosePredictor

    if model.predictor is not None and not isinstance(model.predictor, LetterboxPosePredictor):
        model.predictor = None
    ev = cfg["evaluation"]
    result = model.predict(
        frame, predictor=LetterboxPosePredictor, device=cfg["device"], imgsz=cfg["image_size"], rect=False,
        conf=ev["candidate_confidence"] if confidence is None else confidence,
        iou=ev["nms_iou"], max_det=ev["max_det"], half=False, augment=False, verbose=False,
        save=False, save_txt=False, show=False, project=str(RUNS), name="predict", exist_ok=True,
    )[0]
    if not len(result.boxes):
        return result, []
    boxes = result.boxes.xyxy.cpu().numpy()
    scores = result.boxes.conf.cpu().numpy()
    points = result.keypoints.data.cpu().numpy()
    if (points.shape != (len(boxes), 17, 3) or not np.isfinite(points).all()
            or not np.isfinite(boxes).all() or not np.isfinite(scores).all()):
        raise ValueError("Prediction does not satisfy the COCO17 tensor contract")
    return result, [{"xyxy": b.tolist(), "score": float(s), "points": p.tolist()}
                    for b, s, p in zip(boxes, scores, points, strict=True)]


def run_directory(name):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", name):
        raise ValueError("Use a run name with letters, digits, hyphens or underscores")
    root = checked_path(PROJECT_ROOT, "runs/finetuning")
    if root != RUNS:
        raise ValueError("Run output must stay in runs/finetuning")
    check_disk_space(PROJECT_ROOT, MINIMUM_SPACE)
    output = RUNS / name
    output.mkdir(parents=True, exist_ok=False)
    return output
