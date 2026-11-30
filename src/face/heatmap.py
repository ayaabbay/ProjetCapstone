"""HRNet-style landmark heatmap encoding, decoding and coordinate metrics."""
from __future__ import annotations

import numpy as np


def _size_pair(size, name):
    if isinstance(size, (int, np.integer)):
        height = width = int(size)
    else:
        if len(size) != 2:
            raise ValueError(f"{name} must be an integer or (height, width)")
        height, width = map(int, size)
    if height <= 0 or width <= 0:
        raise ValueError(f"{name} dimensions must be positive")
    return height, width


def encode_heatmaps(points_crop, mask, heatmap_size=64, input_size=256, sigma=1.5):
    """Encode subpixel landmark centres as Gaussian heatmaps and weights.

    Input and heatmap coordinates are related by the same pixel-centre rule as
    the image resize: ``(x + .5) * heatmap_width / input_width - .5``.
    """
    points = np.asarray(points_crop, dtype=np.float64)
    mask = np.asarray(mask, dtype=bool)
    if points.ndim != 2 or points.shape[1] != 2 or mask.shape != (len(points),):
        raise ValueError("points_crop must be [N,2] and mask must be [N]")
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("sigma must be positive and finite")
    input_height, input_width = _size_pair(input_size, "input_size")
    heatmap_height, heatmap_width = _size_pair(heatmap_size, "heatmap_size")

    heatmaps = np.zeros((len(points), heatmap_height, heatmap_width), dtype=np.float32)
    weights = np.zeros(len(points), dtype=np.float32)
    finite = np.isfinite(points).all(axis=1)
    heatmap_points = np.empty_like(points)
    heatmap_points[:, 0] = (points[:, 0] + 0.5) * heatmap_width / input_width - 0.5
    heatmap_points[:, 1] = (points[:, 1] + 0.5) * heatmap_height / input_height - 0.5
    in_input = (
        (points[:, 0] >= 0) & (points[:, 0] < input_width)
        & (points[:, 1] >= 0) & (points[:, 1] < input_height)
    )
    in_heatmap = (
        (heatmap_points[:, 0] >= 0) & (heatmap_points[:, 0] < heatmap_width)
        & (heatmap_points[:, 1] >= 0) & (heatmap_points[:, 1] < heatmap_height)
    )
    active = mask & finite & in_input & in_heatmap
    grid_y, grid_x = np.mgrid[:heatmap_height, :heatmap_width]
    denominator = 2 * sigma * sigma
    for index in np.flatnonzero(active):
        x, y = heatmap_points[index]
        heatmaps[index] = np.exp(
            -((grid_x - x) ** 2 + (grid_y - y) ** 2) / denominator
        ).astype(np.float32)
        weights[index] = 1.0
    return heatmaps, weights


def decode_heatmaps(heatmaps, input_size=256):
    """Decode maps with HRNet's quarter-heatmap-pixel local peak adjustment."""
    maps = np.asarray(heatmaps, dtype=np.float32)
    if maps.ndim < 3:
        raise ValueError("heatmaps must have shape [...,N,H,W]")
    if not np.isfinite(maps).all():
        raise ValueError("heatmaps must be finite")
    input_height, input_width = _size_pair(input_size, "input_size")
    heatmap_height, heatmap_width = maps.shape[-2:]
    if heatmap_height <= 0 or heatmap_width <= 0:
        raise ValueError("heatmap dimensions must be positive")

    flattened = maps.reshape((-1, heatmap_height * heatmap_width))
    peak_indices = flattened.argmax(axis=1)
    scores = flattened[np.arange(len(flattened)), peak_indices].copy()
    x = (peak_indices % heatmap_width).astype(np.float64)
    y = (peak_indices // heatmap_width).astype(np.float64)

    for index, (px, py) in enumerate(zip(x.astype(int), y.astype(int))):
        if 1 <= px < heatmap_width - 1 and 1 <= py < heatmap_height - 1:
            row = flattened[index].reshape(heatmap_height, heatmap_width)
            x[index] += np.sign(row[py, px + 1] - row[py, px - 1]) * 0.25
            y[index] += np.sign(row[py + 1, px] - row[py - 1, px]) * 0.25

    points = np.stack(
        [
            (x + 0.5) * input_width / heatmap_width - 0.5,
            (y + 0.5) * input_height / heatmap_height - 0.5,
        ],
        axis=1,
    )
    output_shape = maps.shape[:-2]
    return points.reshape(output_shape + (2,)), scores.reshape(output_shape)


def map_back(points_crop, inverse_matrix):
    """Transform crop coordinates to the original image with a 3x3 inverse."""
    points = np.asarray(points_crop, dtype=np.float64)
    inverse = np.asarray(inverse_matrix, dtype=np.float64)
    if points.ndim < 1 or points.shape[-1] != 2 or inverse.shape != (3, 3):
        raise ValueError("points_crop must end in 2 and inverse_matrix must be 3x3")
    if not np.isfinite(inverse).all():
        raise ValueError("inverse_matrix must be finite")
    flat = points.reshape(-1, 2)
    valid = np.isfinite(flat).all(axis=1)
    result = np.full_like(flat, np.nan, dtype=np.float64)
    homogeneous = np.column_stack((flat[valid], np.ones(valid.sum())))
    mapped = homogeneous @ inverse.T
    result[valid] = mapped[:, :2] / mapped[:, 2, None]
    return result.reshape(points.shape)


def nme(pred, gt, mask, left_idx=36, right_idx=45):
    """Mean landmark Euclidean error normalized by interocular distance."""
    prediction = np.asarray(pred, dtype=np.float64)
    target = np.asarray(gt, dtype=np.float64)
    mask = np.asarray(mask, dtype=bool)
    if prediction.shape != target.shape or prediction.ndim != 2 or prediction.shape[1] != 2:
        raise ValueError("pred and gt must have the same [N,2] shape")
    if mask.shape != (len(target),):
        raise ValueError("mask must have shape [N]")
    if not (0 <= left_idx < len(target) and 0 <= right_idx < len(target)):
        raise ValueError("eye landmark indices are outside the point array")
    if not mask[left_idx] or not mask[right_idx]:
        raise ValueError("Both interocular landmarks must be valid")
    if not np.isfinite(prediction[mask]).all() or not np.isfinite(target[mask]).all():
        raise ValueError("Selected landmarks must be finite")
    interocular = np.linalg.norm(target[left_idx] - target[right_idx])
    if interocular <= 0:
        raise ValueError("Interocular distance must be positive")
    errors = np.linalg.norm(prediction[mask] - target[mask], axis=1)
    return float(errors.mean() / interocular)
