"""Reproducible face-crop augmentations for infant landmark training."""
from __future__ import annotations

import hashlib

import cv2
import numpy as np


_FLIP_PAIRS = (
    (0, 16), (1, 15), (2, 14), (3, 13), (4, 12), (5, 11), (6, 10), (7, 9),
    (17, 26), (18, 25), (19, 24), (20, 23), (21, 22),
    (31, 35), (32, 34),
    (36, 45), (37, 44), (38, 43), (39, 42), (40, 47), (41, 46),
    (48, 54), (49, 53), (50, 52), (55, 59), (56, 58),
    (60, 64), (61, 63), (65, 67),
)


def landmark_flip_permutation() -> np.ndarray:
    """Return the involutive Multi-PIE 68-point left/right permutation."""
    permutation = np.arange(68, dtype=np.int64)
    for left, right in _FLIP_PAIRS:
        permutation[left] = right
        permutation[right] = left
    return permutation


def sample_rng(seed: int, epoch: int, sample_id: str) -> np.random.Generator:
    """Create a stable per-sample, per-epoch RNG independent of worker order."""
    if not isinstance(seed, int) or not isinstance(epoch, int) or epoch < 0:
        raise ValueError("seed and non-negative epoch must be integers")
    key = f"nannycare-face-augment:{seed}:{epoch}:{sample_id}".encode("utf-8")
    derived_seed = int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "little")
    return np.random.default_rng(derived_seed)


def horizontal_flip_matrix(out_size: int) -> np.ndarray:
    """Matrix reflecting pixel-centre x coordinates in a square crop."""
    if not isinstance(out_size, int) or out_size <= 0:
        raise ValueError("out_size must be a positive integer")
    return np.array(
        [[-1.0, 0.0, out_size - 1.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )


def permute_flipped_landmarks(points, mask):
    """Reorder already-reflected landmarks and their masks into semantic order."""
    points = np.asarray(points, dtype=np.float32)
    mask = np.asarray(mask, dtype=bool)
    if points.shape != (68, 2) or mask.shape != (68,):
        raise ValueError("Expected 68 landmarks with a matching [68] mask")
    permutation = landmark_flip_permutation()
    return points[permutation].copy(), mask[permutation].copy()


def flip_landmarks(points, mask, out_size: int):
    """Reflect crop coordinates and reorder the Multi-PIE landmarks."""
    points = np.asarray(points, dtype=np.float32).copy()
    if points.shape != (68, 2):
        raise ValueError("Expected points with shape [68,2]")
    points[:, 0] = (out_size - 1) - points[:, 0]
    return permute_flipped_landmarks(points, mask)


def photometric_augment(image_rgb, rng: np.random.Generator, config=None) -> np.ndarray:
    """Apply grayscale, brightness/contrast, noise and optional mild blur."""
    image = np.asarray(image_rgb)
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError("image_rgb must be a uint8 RGB image with shape [H,W,3]")
    config = config or {}
    if rng.random() < float(config.get("grayscale_probability", 0.3)):
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        image = np.repeat(gray[:, :, None], 3, axis=2)

    contrast_range = config.get("contrast_range", [0.15, 1.5])
    brightness_range = config.get("brightness_range", [-0.4, 0.3])
    noise_std_range = config.get("noise_std_range", [0.0, 0.04])
    contrast = rng.uniform(*contrast_range)
    brightness = rng.uniform(*brightness_range) * 255
    result = image.astype(np.float32) * contrast + brightness

    noise_std = rng.uniform(*noise_std_range) * 255
    if noise_std:
        result += rng.normal(0.0, noise_std, size=result.shape).astype(np.float32)
    result = np.clip(result, 0, 255).astype(np.uint8)
    if rng.random() < float(config.get("blur_probability", 0.2)):
        blur_range = config.get("blur_sigma_range", [0.1, 0.8])
        result = cv2.GaussianBlur(
            result, (3, 3), sigmaX=float(rng.uniform(*blur_range))
        )
    return result
