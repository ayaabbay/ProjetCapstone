"""InfAnFace dataset transformed into face-centred crops and landmark heatmaps."""
from __future__ import annotations

import numpy as np
import torch

from src.data.infanface_loader import landmarks
from src.data.model_inputs import load_dataset
from src.data.phase2c_common import image_tensor, in_bounds, rgb
from .augment import (
    horizontal_flip_matrix,
    permute_flipped_landmarks,
    photometric_augment,
    sample_rng,
)
from .crop import apply_crop, crop_affine, face_box
from .heatmap import encode_heatmaps


class FaceCropDataset(torch.utils.data.Dataset):
    """Train/validation face crops, optionally with deterministic train augmentation."""

    def __init__(
        self, role, out_size=256, margin=1.3, augment=False, seed=2026,
        augmentation_config=None,
    ):
        if role not in ("train", "validation"):
            raise ValueError("FaceCropDataset only supports train and validation roles")
        if augment and role != "train":
            raise ValueError("Augmentation is only supported for the train role")
        if not isinstance(out_size, int) or out_size <= 0:
            raise ValueError("out_size must be a positive integer")
        if not np.isfinite(margin) or margin <= 0:
            raise ValueError("margin must be positive and finite")
        if not isinstance(seed, int):
            raise ValueError("seed must be an integer")
        self.role = role
        self.out_size = out_size
        self.margin = float(margin)
        self.augment = bool(augment)
        self.seed = seed
        self.epoch = 0
        self.augmentation_config = dict(augmentation_config or {})
        self.dataset = load_dataset("face", role=role)

    def __len__(self):
        return len(self.dataset)

    def set_epoch(self, epoch):
        if not isinstance(epoch, int) or epoch < 0:
            raise ValueError("epoch must be a non-negative integer")
        self.epoch = epoch

    def __getitem__(self, index):
        row = self.dataset.rows[index]
        original_points = landmarks(
            self.dataset.labels.iloc[int(row["label_row"])]
        ).astype(np.float32)
        image_rgb = rgb(self.dataset.path(row))
        height, width = image_rgb.shape[:2]
        if (width, height) != (int(row["width"]), int(row["height"])):
            raise ValueError(f"Image dimensions changed: {row['image']}")
        original_mask = in_bounds(original_points, width, height)
        box = face_box(original_points, original_mask)
        rng = None
        flipped = False
        if self.augment:
            rng = sample_rng(self.seed, self.epoch, str(row["sample_id"]))
        affine, inverse = crop_affine(
            original_points,
            original_mask,
            out_size=self.out_size,
            margin=self.margin,
            scale_jitter=float(self.augmentation_config.get("scale_jitter", 0.25))
            if self.augment else 0,
            shift_jitter=float(self.augmentation_config.get("shift_jitter", 0.10))
            if self.augment else 0,
            rotation_deg=float(self.augmentation_config.get("rotation_deg", 30))
            if self.augment else 0,
            rng=rng,
        )
        if self.augment and rng.random() < float(
            self.augmentation_config.get("flip_probability", 0.5)
        ):
            flip = horizontal_flip_matrix(self.out_size)
            affine = flip @ affine
            inverse = inverse @ flip
            flipped = True
        crop_rgb, points_crop, loss_mask = apply_crop(
            image_rgb, original_points, original_mask, affine, self.out_size
        )
        if flipped:
            points_crop, loss_mask = permute_flipped_landmarks(points_crop, loss_mask)
        if self.augment:
                crop_rgb = photometric_augment(crop_rgb, rng, self.augmentation_config)
        heatmaps, target_weight = encode_heatmaps(
            points_crop, loss_mask, heatmap_size=self.out_size // 4, input_size=self.out_size
        )
        crop_side = max(box[2] - box[0], box[3] - box[1]) * self.margin
        if self.augment:
            crop_side = self.out_size / np.linalg.norm(affine[0, :2])
        metadata = {
            "sample_id": row["sample_id"],
            "image": row["image"],
            "role": self.role,
            "original_width": width,
            "original_height": height,
            "original_keypoints": original_points.tolist(),
            "original_loss_mask": original_mask.tolist(),
            "crop_side_original": float(crop_side),
        }
        return {
            "image": image_tensor(crop_rgb),
            "keypoints_crop": torch.from_numpy(points_crop.copy()),
            "loss_mask": torch.from_numpy(loss_mask.copy()),
            "heatmaps": torch.from_numpy(heatmaps),
            "target_weight": torch.from_numpy(target_weight),
            "affine": torch.from_numpy(affine),
            "inverse": torch.from_numpy(inverse),
            "metadata": metadata,
        }
