"""Reproducible synthetic facial occlusions for visibility experiments."""
from __future__ import annotations

import hashlib

import cv2
import numpy as np


REGION_POINTS = {
    "nose": tuple(range(27, 36)),
    "mouth": tuple(range(48, 68)),
    "lower_face": tuple(range(27, 36)) + tuple(range(48, 68)),
}
TEXTURES = ("flat_gray", "fabric", "image_patch")
LEVELS = ("full", "partial")
PHOTOMETRIES = ("color", "ir_like")


def condition_rng(seed: int, sample_id: str, condition_id: str) -> np.random.Generator:
    """Derive a stable generator for one image-condition pair."""
    key = f"nannycare-face-occlusion:{seed}:{sample_id}:{condition_id}".encode("utf-8")
    derived = int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "little")
    return np.random.default_rng(derived)


def region_mask(points, region: str, shape=(256, 256), dilation=8) -> np.ndarray:
    """Rasterize and dilate the convex hull of a landmark region."""
    points = np.asarray(points, dtype=np.float64)
    if points.shape != (68, 2) or not np.isfinite(points).all():
        raise ValueError("points must be a finite [68,2] array")
    if region not in REGION_POINTS:
        raise ValueError(f"Unknown face region: {region}")
    height, width = map(int, shape)
    if height <= 0 or width <= 0 or dilation < 0:
        raise ValueError("shape must be positive and dilation non-negative")
    selected = np.rint(points[list(REGION_POINTS[region])]).astype(np.int32)
    selected[:, 0] = np.clip(selected[:, 0], 0, width - 1)
    selected[:, 1] = np.clip(selected[:, 1], 0, height - 1)
    hull = cv2.convexHull(selected)
    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillConvexPoly(mask, hull, 1)
    if dilation:
        size = dilation * 2 + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
        mask = cv2.dilate(mask, kernel, iterations=1)
    return mask.astype(bool)


def _ellipse_intersection(base_mask: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    ys, xs = np.nonzero(base_mask)
    if len(xs) == 0:
        raise ValueError("Cannot create partial occlusion from an empty region mask")
    target = max(1, int(round(len(xs) * 0.40)))
    height, width = base_mask.shape
    best_mask = None
    best_error = float("inf")
    max_radius = float(np.hypot(height, width))
    for _ in range(32):
        chosen = int(rng.integers(len(xs)))
        center_x, center_y = int(xs[chosen]), int(ys[chosen])
        aspect = float(rng.uniform(0.75, 1.33))
        angle = float(rng.uniform(0.0, 180.0))
        low, high = 0.0, max_radius
        candidate = None
        for _ in range(18):
            radius = (low + high) / 2
            axes = (
                max(1, int(round(radius * aspect))),
                max(1, int(round(radius / aspect))),
            )
            ellipse = np.zeros((height, width), dtype=np.uint8)
            cv2.ellipse(
                ellipse,
                (center_x, center_y),
                axes,
                angle,
                0,
                360,
                1,
                thickness=-1,
            )
            candidate = ellipse.astype(bool) & base_mask
            area = int(candidate.sum())
            if area < target:
                low = radius
            else:
                high = radius
        if candidate is None:
            continue
        error = abs(int(candidate.sum()) - target)
        if error < best_error:
            best_mask, best_error = candidate, error
    if best_mask is None or not best_mask.any():
        raise RuntimeError("Could not place a partial occluder inside the region")
    return best_mask


def _patch_from_background(image: np.ndarray, face_mask: np.ndarray, target_shape, rng):
    height, width = face_mask.shape
    target_h, target_w = target_shape
    face_integral = cv2.integral(face_mask.astype(np.uint8))
    for scale in (1.0, 0.8, 0.6, 0.4, 0.25):
        patch_h = min(height, max(8, int(round(target_h * scale))))
        patch_w = min(width, max(8, int(round(target_w * scale))))
        if patch_h > height or patch_w > width:
            continue
        areas = (
            face_integral[patch_h:, patch_w:]
            - face_integral[:-patch_h, patch_w:]
            - face_integral[patch_h:, :-patch_w]
            + face_integral[:-patch_h, :-patch_w]
        )
        candidates = np.argwhere(areas == 0)
        if len(candidates):
            top, left = candidates[int(rng.integers(len(candidates)))]
            patch = image[top:top + patch_h, left:left + patch_w]
            return cv2.resize(patch, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
    raise ValueError("No image patch of usable size exists outside the face hull")


def _texture(image, mask, texture: str, points, rng):
    if texture not in TEXTURES:
        raise ValueError(f"Unknown occluder texture: {texture}")
    height, width = mask.shape
    ys, xs = np.nonzero(mask)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    patch_h, patch_w = y1 - y0, x1 - x0
    if texture == "flat_gray":
        color = float(rng.uniform(90, 175))
        patch = np.full((patch_h, patch_w, 3), color, dtype=np.float32)
        patch += rng.normal(0.0, 5.0, size=patch.shape).astype(np.float32)
    elif texture == "fabric":
        low_h, low_w = max(2, patch_h // 18), max(2, patch_w // 18)
        low_frequency = rng.normal(0.0, 18.0, size=(low_h, low_w)).astype(np.float32)
        low_frequency = cv2.resize(
            low_frequency, (patch_w, patch_h), interpolation=cv2.INTER_CUBIC
        )
        base_color = rng.uniform([95, 85, 75], [190, 175, 160]).astype(np.float32)
        grain = rng.normal(0.0, 12.0, size=(patch_h, patch_w, 1)).astype(np.float32)
        patch = base_color[None, None, :] + low_frequency[:, :, None] + grain
    else:
        face_mask = region_mask(points, "lower_face", shape=(height, width), dilation=8)
        face_mask |= region_mask(points, "nose", shape=(height, width), dilation=8)
        face_mask |= region_mask(points, "mouth", shape=(height, width), dilation=8)
        patch = _patch_from_background(
            image, face_mask, (patch_h, patch_w), rng
        ).astype(np.float32)
    result = image.copy()
    destination = result[y0:y1, x0:x1].astype(np.float32)
    local_mask = mask[y0:y1, x0:x1]
    destination[local_mask] = np.clip(patch, 0, 255)[local_mask]
    result[y0:y1, x0:x1] = np.clip(destination, 0, 255).astype(np.uint8)
    return result


def apply_photometry(image_rgb, photometry: str, rng: np.random.Generator):
    """Apply the requested image-wide color or IR-like transformation."""
    image = np.asarray(image_rgb)
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError("image_rgb must be uint8 RGB [H,W,3]")
    if photometry == "color":
        return image.copy()
    if photometry != "ir_like":
        raise ValueError(f"Unknown photometry: {photometry}")
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32)
    contrast = float(rng.uniform(0.5, 0.8))
    centered = gray - float(gray.mean())
    transformed = float(gray.mean()) + contrast * centered
    noise_sigma = float(rng.uniform(0.03, 0.06)) * 255.0
    transformed += rng.normal(0.0, noise_sigma, size=gray.shape).astype(np.float32)
    transformed = np.clip(transformed, 0, 255).astype(np.uint8)
    return np.repeat(transformed[:, :, None], 3, axis=2)


def generate_occlusion(
    image_rgb,
    points,
    region: str,
    texture: str,
    level: str,
    photometry: str,
    seed=2026,
):
    """Return transformed RGB image and exact point/region occlusion labels."""
    image = np.asarray(image_rgb)
    points = np.asarray(points, dtype=np.float32)
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError("image_rgb must be uint8 RGB [H,W,3]")
    if points.shape != (68, 2) or not np.isfinite(points).all():
        raise ValueError("points must be a finite [68,2] array")
    if region not in REGION_POINTS or level not in LEVELS:
        raise ValueError("Unknown occlusion region or level")
    rng = np.random.default_rng(seed)
    base_mask = region_mask(points, region, image.shape[:2], dilation=8)
    final_mask = (
        base_mask if level == "full" else _ellipse_intersection(base_mask, rng)
    )
    transformed = _texture(image, final_mask, texture, points, rng)
    transformed = apply_photometry(transformed, photometry, rng)

    covered = np.zeros(68, dtype=bool)
    rounded = np.rint(points).astype(np.int32)
    inside = (
        (rounded[:, 0] >= 0) & (rounded[:, 0] < image.shape[1])
        & (rounded[:, 1] >= 0) & (rounded[:, 1] < image.shape[0])
    )
    covered[inside] = final_mask[rounded[inside, 1], rounded[inside, 0]]
    fractions = {
        name: float(covered[list(indices)].mean())
        for name, indices in REGION_POINTS.items()
    }
    return {
        "image": transformed,
        "mask": final_mask,
        "point_covered": covered,
        "fractions": fractions,
        "occluder_area_fraction": float(final_mask.sum() / base_mask.sum()),
    }


def coverage_label(fraction: float) -> str:
    """Map point coverage to positive, negative, or ambiguous."""
    if not np.isfinite(fraction) or not 0 <= fraction <= 1:
        raise ValueError("coverage fraction must be finite and in [0,1]")
    if fraction >= 0.5:
        return "positive"
    if fraction < 0.1:
        return "negative"
    return "ambiguous"
