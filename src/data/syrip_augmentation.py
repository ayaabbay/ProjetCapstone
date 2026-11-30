"""Train-only transforms for an existing, letterboxed one-person pose sample."""

import cv2
import numpy as np
import torch

from .syrip_yolo import FLIP17


def photometric(image, factors, rng):
    """Transform a float32 RGB or BGR image in [0, 1], preserving its geometry."""
    result = np.clip((image - 0.5) * factors["contrast"] + 0.5, 0, 1)
    result = np.power(result, factors["gamma"]) * factors["brightness"]
    if factors["blur_sigma"]:
        result = cv2.GaussianBlur(result, (0, 0), factors["blur_sigma"])
    if factors["noise_std"]:
        result += rng.normal(0, factors["noise_std"], result.shape).astype(np.float32)
    return np.clip(result, 0, 1)


def target_affine(size, angle, scale, flip):
    transform = np.eye(3)
    transform[:2] = cv2.getRotationMatrix2D((size / 2, size / 2), angle, scale)
    if flip:
        transform = np.array([[-1., 0., size], [0., 1., 0.], [0., 0., 1.]]) @ transform
    return transform


def transform_targets(box, points, transform, size, *, flip, min_box, min_labeled):
    """Clip the transformed box polygon to the canvas and mask cropped points."""
    center, half = box[:2] * size, box[2:] * size / 2
    lo, hi = center - half, center + half
    corners = np.array([lo, [hi[0], lo[1]], hi, [lo[0], hi[1]]])
    linear, offset = transform[:2, :2], transform[:2, 2]
    polygon = (corners @ linear.T + offset).astype(np.float32)
    canvas = np.array([[0, 0], [size, 0], [size, size], [0, size]], dtype=np.float32)
    area, intersection = cv2.intersectConvexConvex(polygon, canvas)
    original_area = cv2.contourArea(polygon)
    if intersection is None or area <= 0 or area < min_box * original_area:
        return None
    vertices = np.clip(intersection.reshape(-1, 2), 0, size) / size
    minimum, maximum = vertices.min(axis=0), vertices.max(axis=0)
    if (maximum <= minimum).any():
        return None
    adjusted = points[FLIP17].copy() if flip else points.copy()
    labeled = adjusted[:, 2] > 0
    xy = adjusted[labeled, :2] * size @ linear.T + offset
    inside = ((xy >= 0) & (xy < size)).all(axis=1)
    if not inside.any() or inside.sum() < min_labeled * labeled.sum():
        return None
    adjusted[labeled, :2] = xy / size
    adjusted[np.flatnonzero(labeled)[~inside]] = 0
    return np.r_[(minimum + maximum) / 2, maximum - minimum].astype(np.float32), adjusted


def geometric(sample, angle, scale, flip, *, min_box, min_labeled):
    size = sample["image"].shape[-1]
    transform = target_affine(size, angle, scale, flip)
    targets = transform_targets(sample["boxes"][0].numpy(), sample["keypoints"][0].numpy(),
                               transform, size, flip=flip, min_box=min_box, min_labeled=min_labeled)
    if targets is None:
        return sample
    box, points = targets
    # Boxes and points use continuous edge coordinates; OpenCV warps pixel centres.
    warp = transform[:2].copy()
    warp[:, 2] += warp[:, :2] @ np.full(2, 0.5) - 0.5
    image = sample["image"].permute(1, 2, 0).numpy()
    rgb = cv2.warpAffine(image, warp, (size, size), flags=cv2.INTER_LINEAR, borderValue=(114 / 255,) * 3)
    content = cv2.warpAffine(sample["content_mask"].numpy().astype(np.uint8), warp, (size, size),
                             flags=cv2.INTER_NEAREST).astype(bool)
    return {**sample, "image": torch.from_numpy(rgb.transpose(2, 0, 1).copy()),
            "boxes": torch.from_numpy(box[None]), "keypoints": torch.from_numpy(points[None]),
            "supervision_mask": torch.from_numpy((points[:, 2] > 0)[None]),
            "visible_mask": torch.from_numpy((points[:, 2] == 2)[None]),
            "content_mask": torch.from_numpy(content),
            "affine": torch.from_numpy(transform @ sample["affine"].numpy())}


class AugmentedTrain:
    """Use a private RNG so augmentation does not change DataLoader shuffling."""

    def __init__(self, dataset, seed, *, photo=None, geometry=None):
        if not dataset.rows or any(row["role"] != "train" for row in dataset.rows):
            raise ValueError("Augmentations require a train-only view")
        self.dataset = dataset
        photo_seed, geometry_seed = np.random.SeedSequence(seed).spawn(2)
        self.photo_rng = np.random.default_rng(photo_seed)
        self.geometry_rng = np.random.default_rng(geometry_seed)
        self.photo = photo
        self.geometry = geometry

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        sample = self.dataset[index]
        if self.geometry is not None:
            g = self.geometry
            rng = self.geometry_rng
            sample = geometric(sample, rng.uniform(*g["rotation_degrees"]), rng.uniform(*g["scale"]),
                               rng.random() < g["horizontal_flip_probability"],
                               min_box=g["min_box_fraction"], min_labeled=g["min_labeled_fraction"])
        if self.photo is not None and self.photo_rng.random() < self.photo["probability"]:
            factors = {key: self.photo_rng.uniform(*bounds) for key, bounds in self.photo.items() if key != "probability"}
            image = sample["image"].permute(1, 2, 0).numpy()
            changed = photometric(image, factors, self.photo_rng)
            changed[~sample["content_mask"].numpy()] = image[~sample["content_mask"].numpy()]
            sample = {**sample, "image": torch.from_numpy(changed.transpose(2, 0, 1).copy())}
        return sample
