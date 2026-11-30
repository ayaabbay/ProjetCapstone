"""Square face crops using the pixel-centre coordinate convention."""
from __future__ import annotations

import cv2
import numpy as np

from src.data.phase2c_common import in_bounds, transform_points


def _point_inputs(points, valid):
    points = np.asarray(points, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool)
    if points.ndim != 2 or points.shape[1] != 2 or valid.shape != (len(points),):
        raise ValueError("points must be [N,2] and valid must be [N]")
    valid = valid & np.isfinite(points).all(axis=1)
    if not valid.any():
        raise ValueError("At least one finite, valid landmark is required")
    return points, valid


def face_box(points, valid) -> np.ndarray:
    """Return [xmin, ymin, xmax, ymax] over valid original-image landmarks."""
    points, valid = _point_inputs(points, valid)
    selected = points[valid]
    return np.array(
        [selected[:, 0].min(), selected[:, 1].min(),
         selected[:, 0].max(), selected[:, 1].max()],
        dtype=np.float64,
    )


def crop_affine(
    points,
    valid,
    out_size=256,
    margin=1.3,
    scale_jitter=0,
    shift_jitter=0,
    rotation_deg=0,
    rng=None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return forward and inverse 3x3 transforms from image to square crop.

    Crop coordinates map pixel centres with ``(x + .5) * scale - .5 + offset``.
    Scale jitter is a symmetric fractional change in crop side, shift jitter is
    a symmetric fraction of crop side per axis, and rotation is in degrees.
    """
    points, valid = _point_inputs(points, valid)
    if not isinstance(out_size, (int, np.integer)) or out_size <= 0:
        raise ValueError("out_size must be a positive integer")
    if margin <= 0 or scale_jitter < 0 or scale_jitter >= 1 or shift_jitter < 0 or rotation_deg < 0:
        raise ValueError("margin must be positive and jitter magnitudes non-negative (scale_jitter < 1)")
    if (scale_jitter or shift_jitter or rotation_deg) and rng is None:
        rng = np.random.default_rng()

    box = face_box(points, valid)
    center = (box[:2] + box[2:]) / 2
    side = max(box[2] - box[0], box[3] - box[1]) * margin
    if not np.isfinite(side) or side <= 0:
        raise ValueError("Landmark bounding box must have a positive finite side")

    if scale_jitter:
        side *= 1 + rng.uniform(-scale_jitter, scale_jitter)
    if shift_jitter:
        center += rng.uniform(-shift_jitter, shift_jitter, size=2) * side
    angle = rng.uniform(-rotation_deg, rotation_deg) if rotation_deg else 0.0

    radians = np.deg2rad(angle)
    cosine, sine = np.cos(radians), np.sin(radians)
    linear = (out_size / side) * np.array(
        [[cosine, -sine], [sine, cosine]], dtype=np.float64
    )
    output_center = np.full(2, (out_size - 1) / 2, dtype=np.float64)
    forward = np.eye(3, dtype=np.float64)
    forward[:2, :2] = linear
    forward[:2, 2] = output_center - linear @ center
    return forward, np.linalg.inv(forward)


def apply_crop(image_rgb, points, valid, matrix, out_size):
    """Warp an RGB image and its points, returning image, points and mask."""
    image_rgb = np.asarray(image_rgb)
    matrix = np.asarray(matrix, dtype=np.float64)
    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise ValueError("image_rgb must have shape [H,W,3]")
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
        raise ValueError("matrix must be a finite 3x3 affine transform")
    if not isinstance(out_size, (int, np.integer)) or out_size <= 0:
        raise ValueError("out_size must be a positive integer")

    points, valid = _point_inputs(points, valid)
    cropped = cv2.warpAffine(
        image_rgb,
        matrix[:2].astype(np.float32),
        (int(out_size), int(out_size)),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )
    transformed = transform_points(points, matrix, valid)
    loss_mask = valid & in_bounds(transformed, out_size, out_size)
    return cropped, transformed, loss_mask
