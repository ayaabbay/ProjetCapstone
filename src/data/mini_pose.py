"""Read-only MINI-RGBD RGB/2D view over the existing train/validation files."""

import csv
from functools import lru_cache
import hashlib
import json
import math
import re

import cv2
import numpy as np
import torch

from .common import PROJECT_ROOT, checked_path, require_local, sha256
from .phase2c_common import image_tensor, in_bounds, letterbox, transform_points
from .phase2d_v3_recovery import read_joints_bytes

SOURCE = PROJECT_ROOT / "Data/MINI-RGBD_web"
PARTITIONS = PROJECT_ROOT / "reports/phase2d/v3/partitions"
SEQUENCES = {"train": {"02", "04", "05", "06", "07", "08"}, "validation": {"01"}}
COUNTS = {"train": 5507, "validation": 1000}
MEAN, STD = (.485, .456, .406), (.229, .224, .225)


def partition(role, cfg):
    if role not in SEQUENCES:
        raise ValueError("Only MINI-RGBD train and validation are supported")
    path = PARTITIONS / f"mini_rgbd_pose_{role}.csv"
    if sha256(path) != cfg[f"{role}_sha256"]:
        raise ValueError(f"Changed MINI-RGBD partition: {role}")
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != COUNTS[role] or len({r["sample_id"] for r in rows}) != len(rows):
        raise ValueError(f"Unexpected MINI-RGBD partition size or duplicates: {role}")
    if {r["sequence"] for r in rows} != SEQUENCES[role]:
        raise ValueError(f"Unexpected MINI-RGBD sequences: {role}")
    for row in rows:
        seq, frame = row["sequence"], row["frame_id"]
        if (row["role"] != role or row["eligible"] != "True" or row["phase2d_v3_validated"] != "True"
                or not re.fullmatch(r"[0-9]{5}", frame) or row["sample_id"] != f"MINI:{seq}:{frame}"
                or row["group_id"] != f"MINI:{seq}" or (row["width"], row["height"]) != ("640", "480")
                or row["rgb"] != f"{seq}/rgb/syn_{frame}.png"
                or row["joints_2Ddep"] != f"{seq}/joints_2Ddep/syn_joints_2Ddep_{frame}.txt"):
            raise ValueError(f"Unvalidated or inconsistent frame: {row['sample_id']}")
    return rows


@lru_cache(maxsize=1)
def signed_assets():
    cfg = json.loads((PROJECT_ROOT / "configs/mini_rgbd/finetuning.json").read_text())
    approved, frames = set(), {}
    templates = {"rgb": "rgb/syn_{frame}.png", "depth": "depth/syn_{frame}_depth.png",
                 "fg_mask": "fg_mask/mask_{frame}.png",
                 "joints_2Ddep": "joints_2Ddep/syn_joints_2Ddep_{frame}.txt",
                 "joints_3D": "joints_3D/syn_joints_3D_{frame}.txt"}
    for role in ("train","validation"):
        for row in partition(role,cfg):
            sequence, frame = row["sequence"], row["frame_id"]
            for kind, pattern in templates.items():
                expected = f"{sequence}/{pattern.format(frame=frame)}"
                if row[kind] != expected:
                    raise ValueError("Signed MINI asset path differs from its frame metadata")
                approved.add(expected)
            frames[row["sample_id"]] = row
    return frozenset(approved), frames


def source_path(relative):
    if relative not in signed_assets()[0]:
        raise ValueError("MINI-RGBD file is outside signed train/validation assets")
    path = checked_path(SOURCE, relative)
    if path != SOURCE / relative:
        raise ValueError("MINI-RGBD input may not redirect to another path")
    require_local(path)
    return path


def read_frame(row):
    expected = signed_assets()[1].get(row.get("sample_id"))
    keys = ("role","rgb","rgb_sha256","joints_2Ddep","joints_2Ddep_sha256","width","height")
    if expected is None or any(row.get(key) != expected[key] for key in keys):
        raise ValueError("MINI-RGBD sample differs from the signed partitions")
    image_path = source_path(row["rgb"])
    data = image_path.read_bytes()
    if hashlib.sha256(data).hexdigest() != row["rgb_sha256"]:
        raise ValueError(f"Changed RGB: {row['sample_id']}")
    bgr = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if bgr is None or bgr.shape != (int(row["height"]), int(row["width"]), 3):
        raise ValueError(f"Invalid RGB: {row['sample_id']}")
    points, digest = read_joints_bytes(source_path(row["joints_2Ddep"]))
    if digest != row["joints_2Ddep_sha256"]:
        raise ValueError(f"Changed joints: {row['sample_id']}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), points[:, :2]


def prepare_rgb(image, size):
    canvas, matrix, _ = letterbox(image, size)
    return image_tensor(canvas, MEAN, STD), matrix


def warp_training(canvas, matrix, policy, rng):
    height, width = canvas.shape[:2]
    angle = rng.uniform(-policy["rotation_degrees"], policy["rotation_degrees"])
    jitter = policy["scale_jitter"]
    step = cv2.getRotationMatrix2D(((width - 1) / 2, (height - 1) / 2), angle, rng.uniform(1 - jitter, 1 + jitter))
    image = cv2.warpAffine(canvas, step, (width, height), flags=cv2.INTER_LINEAR)
    light = policy["brightness_jitter"]
    image = np.clip(image * rng.uniform(1 - light, 1 + light), 0, 255).astype(np.uint8)
    return image, np.vstack((step, [0., 0., 1.])) @ matrix


def sample_from_rgb(image, points, size, *, policy=None, rng=None):
    canvas, affine, _ = letterbox(image, size)
    if policy is not None:
        canvas, affine = warp_training(canvas, affine, policy, rng)
    height, width = image.shape[:2]
    present = in_bounds(points, width, height)
    canvas_xy = transform_points(points, affine, present)
    mask = present & in_bounds(canvas_xy, size[1], size[0])
    return {"image": image_tensor(canvas, MEAN, STD),
            "points": torch.from_numpy(np.where(mask[:, None], canvas_xy, 0).astype(np.float32)),
            "mask": torch.from_numpy(mask), "source_xy": torch.from_numpy(points.astype(np.float32)),
            "source_mask": torch.from_numpy(present), "inverse": torch.from_numpy(np.linalg.inv(affine).astype(np.float32)),
            "size_wh": torch.tensor([width, height]), "diagonal": torch.tensor(math.hypot(width, height))}


class MiniPoseDataset(torch.utils.data.Dataset):
    def __init__(self, role, cfg, *, indices=None, epoch=0, augment=False):
        full = partition(role, cfg)
        if augment and role != "train":
            raise ValueError("MINI-RGBD augmentation is train-only")
        self.rows = full if indices is None else [full[i] for i in indices]
        self.size, self.seed, self.epoch = tuple(cfg["size_hw"]), cfg["seed"], epoch
        self.augment = cfg["augmentation"] if augment else None

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        image, points = read_frame(row)
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, self.epoch, index])) if self.augment else None
        sample = sample_from_rgb(image, points, self.size, policy=self.augment, rng=rng)
        return {**sample, "id": row["sample_id"]}
