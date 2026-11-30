import numpy as np
import pandas as pd
import torch

import src.face.dataset as dataset_module
from src.data.infanface_loader import landmarks
from src.data.phase2c_common import image_tensor, in_bounds
from src.face.augment import (
    flip_landmarks,
    horizontal_flip_matrix,
    permute_flipped_landmarks,
    sample_rng,
)
from src.face.crop import apply_crop, crop_affine, face_box
from src.face.heatmap import encode_heatmaps


def test_horizontal_flip_is_an_involution():
    rng = np.random.default_rng(2026)
    points = rng.uniform(0, 256, size=(68, 2)).astype(np.float32)
    mask = rng.integers(0, 2, size=68).astype(bool)
    once, once_mask = flip_landmarks(points, mask, 256)
    twice, twice_mask = flip_landmarks(once, once_mask, 256)
    np.testing.assert_allclose(twice, points, rtol=0, atol=1e-5)
    np.testing.assert_array_equal(twice_mask, mask)


def test_composed_flip_moves_marker_and_landmark_together():
    image = np.zeros((16, 16, 3), dtype=np.uint8)
    image[5, 3] = (255, 0, 0)
    points = np.array(
        [[float(2 + index % 12), float(2 + index // 12)] for index in range(68)],
        dtype=np.float32,
    )
    points[0] = [3, 5]
    valid = np.ones(68, dtype=bool)

    flipped_image, transformed, loss_mask = apply_crop(
        image, points, valid, horizontal_flip_matrix(16), 16
    )
    reordered, reordered_mask = permute_flipped_landmarks(transformed, loss_mask)
    np.testing.assert_array_equal(flipped_image[5, 12], [255, 0, 0])
    np.testing.assert_array_equal(reordered[16], [12, 5])
    assert reordered_mask[16]


def test_no_augmentation_preserves_deterministic_crop(monkeypatch):
    points = np.array(
        [[float(8 + index % 8 * 6), float(8 + index // 8 * 6)] for index in range(68)],
        dtype=np.float32,
    )
    label = {f"gt-{axis}{index}": points[index, axis_index]
             for index in range(68)
             for axis_index, axis in enumerate(("x", "y"))}
    labels = pd.DataFrame([label])
    image = np.full((64, 64, 3), 127, dtype=np.uint8)

    class FakeDataset:
        rows = [{
            "label_row": 0, "sample_id": "synthetic-1", "image": "images/ads/face.png",
            "width": 64, "height": 64,
        }]

        def __init__(self):
            self.labels = labels

        def __len__(self):
            return 1

        def path(self, row):
            return "synthetic-image-path"

    monkeypatch.setattr(dataset_module, "load_dataset", lambda name, role: FakeDataset())
    monkeypatch.setattr(dataset_module, "rgb", lambda path: image.copy())
    sample = dataset_module.FaceCropDataset("train", out_size=64, margin=1.3)[0]
    same = dataset_module.FaceCropDataset(
        "train", out_size=64, margin=1.3, seed=7
    )[0]
    for key in ("image", "keypoints_crop", "loss_mask", "heatmaps", "target_weight"):
        assert torch.equal(sample[key], same[key])

    original_points = landmarks(labels.iloc[0]).astype(np.float32)
    valid = in_bounds(original_points, 64, 64)
    box = face_box(original_points, valid)
    affine, inverse = crop_affine(original_points, valid, out_size=64, margin=1.3)
    crop_rgb, crop_points, loss_mask = apply_crop(
        image, original_points, valid, affine, 64
    )
    heatmaps, weights = encode_heatmaps(
        crop_points, loss_mask, heatmap_size=16, input_size=64
    )
    assert torch.equal(sample["image"], image_tensor(crop_rgb))
    np.testing.assert_array_equal(sample["keypoints_crop"].numpy(), crop_points)
    np.testing.assert_array_equal(sample["loss_mask"].numpy(), loss_mask)
    np.testing.assert_array_equal(sample["heatmaps"].numpy(), heatmaps)
    np.testing.assert_array_equal(sample["target_weight"].numpy(), weights)
    np.testing.assert_array_equal(sample["affine"].numpy(), affine)
    np.testing.assert_array_equal(sample["inverse"].numpy(), inverse)
    assert sample["metadata"]["crop_side_original"] == (
        max(box[2] - box[0], box[3] - box[1]) * 1.3
    )


def test_out_of_crop_landmark_gets_zero_heatmap_weight():
    points = np.full((68, 2), [5.0, 5.0], dtype=np.float32)
    points[0] = [30.0, 5.0]
    valid = np.ones(68, dtype=bool)
    affine = np.eye(3, dtype=np.float64)
    affine[0, 2] = 5
    image = np.zeros((32, 32, 3), dtype=np.uint8)
    _, points_crop, loss_mask = apply_crop(image, points, valid, affine, 32)
    _, weights = encode_heatmaps(
        points_crop, loss_mask, heatmap_size=8, input_size=32
    )
    assert not loss_mask[0]
    assert weights[0] == 0
    assert np.all(weights[1:] == 1)


def test_sample_augmentation_rng_is_stable_by_epoch_and_sample():
    first = sample_rng(2026, 3, "sample-a").random(10)
    second = sample_rng(2026, 3, "sample-a").random(10)
    next_epoch = sample_rng(2026, 4, "sample-a").random(10)
    other_sample = sample_rng(2026, 3, "sample-b").random(10)
    np.testing.assert_array_equal(first, second)
    assert not np.array_equal(first, next_epoch)
    assert not np.array_equal(first, other_sample)
