"""Shared crop geometry and released SyRIP views for top-down pose estimation."""

from dataclasses import dataclass

import cv2
import numpy as np
import torch

from .common import checked_path, sha256
from .mini_pose import MEAN, STD, warp_training
from .phase2c_common import image_tensor, in_bounds, rgb, transform_points
from .syrip_yolo import SOURCE, decode_label
from .syrip_release import read_label, read_rgb


@dataclass(frozen=True)
class Crop:
    image: np.ndarray
    affine: np.ndarray


def crop_rgb(image, box_xyxy, size_hw, expansion=1.25):
    """Aspect-preserving map from source pixel centres to the crop raster."""
    box = np.asarray(box_xyxy, dtype=float)
    h, w = size_hw
    if box.shape != (4,) or not np.isfinite(box).all() or not np.isfinite(expansion) or expansion < 1:
        raise ValueError("Expected a finite xyxy detection and crop expansion >= 1")
    extent = box[2:] - box[:2]
    if not (extent >= 2).all():
        raise ValueError("Crop box is degenerate")
    input_h, input_w = image.shape[:2]
    if not ((box[2:] > 0) & (box[:2] < [input_w, input_h])).all():
        raise ValueError("Crop does not intersect the image")
    centre = (box[:2] + box[2:]) * .5
    scale = min(w / extent[0], h / extent[1]) / expansion
    offset = (np.array([w, h]) - 1) * .5 - centre * scale
    matrix = np.array(((scale, 0, offset[0]), (0, scale, offset[1]), (0, 0, 1)))
    cropped = cv2.warpAffine(image, matrix[:2], (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return Crop(cropped, matrix)


def crop_tensor(image, box_xyxy, size_hw, expansion=1.25):
    crop = crop_rgb(image, box_xyxy, size_hw, expansion)
    return image_tensor(crop.image, MEAN, STD), torch.from_numpy(np.linalg.inv(crop.affine).astype(np.float32))


def valid_xyxy(box, wh):
    box = np.asarray(box, dtype=float)
    return (box.shape == (4,) and np.isfinite(box).all() and ((box[2:] - box[:2]) >= 2).all()
            and ((box[2:] > 0) & (box[:2] < wh)).all())


def pick_detection(detections, width, height, confidence):
    """Webcam routing uses only model scores and valid boxes."""
    return max((d for d in detections if np.isfinite(d["score"]) and d["score"] >= confidence
                and valid_xyxy(d["xyxy"], (width, height))), key=lambda d: d["score"], default=None)


def load_syrip(row, audit):
    frame = read_rgb(row)
    height, width = frame.shape[:2]
    if (width, height) != (int(row["width"]), int(row["height"])):
        raise ValueError(f"Changed SyRIP dimensions: {row['sample_id']}")
    encoded = read_label(row)
    center, extent = encoded[1:3] * [width, height], encoded[3:5] * [width, height]
    box = np.r_[center - extent * .5, center + extent * .5]
    k = encoded[5:].reshape(17, 3)
    known = k[:, 2] > 0
    points = np.where(known[:, None], k[:, :2] * [width, height], np.nan)
    return frame, box, points, k[:, 2].astype(np.int64)


class TopDownView(torch.utils.data.Dataset):
    def __init__(self, rows, cfg, audit, role, *, augment=False):
        if role not in ("train", "validation") or (augment and role != "train"):
            raise ValueError("Only released train and validation views are supported")
        self.rows = [row for row in rows if row["corrected_role"] == role]
        self.cfg, self.audit, self.augment, self.epoch = cfg, audit, augment, 0

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        frame, box, xy, visibility = load_syrip(row, self.audit)
        h, w = frame.shape[:2]
        crop = crop_rgb(frame, box, self.cfg["size_hw"], self.cfg["expansion"])
        image, affine = crop.image, crop.affine
        if self.augment:
            rng = np.random.default_rng(np.random.SeedSequence([self.cfg["seed"], self.epoch, index]))
            image, affine = warp_training(image, affine, self.cfg["augmentation"], rng)
        known = visibility > 0
        transformed = transform_points(xy, affine, known)
        oh, ow = self.cfg["size_hw"]
        valid = known & in_bounds(xy, w, h) & in_bounds(transformed, ow, oh)
        center = (box[:2] + box[2:]) * .5
        extent = box[2:] - box[:2]
        return {"id": row["sample_id"], "image": image_tensor(image, MEAN, STD),
                "points": torch.tensor(np.where(valid[:, None], transformed, 0), dtype=torch.float32),
                "mask": torch.from_numpy(valid), "source_xy": torch.tensor(xy, dtype=torch.float32),
                "source_mask": torch.from_numpy(known), "visibility": torch.from_numpy(visibility),
                "inverse": torch.tensor(np.linalg.inv(affine), dtype=torch.float32), "size_wh": torch.tensor([w, h]),
                "box_cxcywh": torch.tensor(np.r_[center, extent], dtype=torch.float32)}
