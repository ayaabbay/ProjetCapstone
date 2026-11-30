import numpy as np

from src.face.occlusion import (
    coverage_label,
    generate_occlusion,
    region_mask,
)


def _points():
    points = np.full((68, 2), [128.0, 40.0], dtype=np.float32)
    points[27:36] = np.array(
        [
            [120, 100], [124, 98], [128, 97], [132, 98], [136, 100],
            [120, 112], [124, 116], [132, 116], [136, 112],
        ],
        dtype=np.float32,
    )
    angles = np.linspace(0, 2 * np.pi, 20, endpoint=False)
    points[48:68, 0] = 128 + 24 * np.cos(angles)
    points[48:68, 1] = 160 + 9 * np.sin(angles)
    return points


def test_full_masks_cover_only_the_requested_landmark_region():
    points = _points()
    nose = region_mask(points, "nose")
    mouth = region_mask(points, "mouth")
    nose_coverage = nose[
        np.rint(points[:, 1]).astype(int), np.rint(points[:, 0]).astype(int)
    ]
    mouth_coverage = mouth[
        np.rint(points[:, 1]).astype(int), np.rint(points[:, 0]).astype(int)
    ]
    assert nose_coverage[27:36].mean() >= 0.8
    assert nose_coverage[48:68].mean() < 0.1
    assert mouth_coverage[48:68].mean() >= 0.8
    assert mouth_coverage[27:36].mean() < 0.1


def test_partial_mask_covers_fewer_points_than_full_mask():
    image = np.full((256, 256, 3), 150, dtype=np.uint8)
    points = _points()
    full = generate_occlusion(
        image, points, "nose", "flat_gray", "full", "color", seed=2026
    )
    partial = generate_occlusion(
        image, points, "nose", "flat_gray", "partial", "color", seed=2026
    )
    assert partial["point_covered"][27:36].sum() < full["point_covered"][27:36].sum()
    assert partial["mask"].sum() < full["mask"].sum()


def test_generation_is_reproducible_and_point_labels_follow_mask():
    image = np.random.default_rng(2026).integers(
        0, 256, size=(256, 256, 3), dtype=np.uint8
    )
    points = _points()
    first = generate_occlusion(
        image, points, "mouth", "fabric", "partial", "ir_like", seed=2026
    )
    second = generate_occlusion(
        image, points, "mouth", "fabric", "partial", "ir_like", seed=2026
    )
    np.testing.assert_array_equal(first["image"], second["image"])
    np.testing.assert_array_equal(first["mask"], second["mask"])
    np.testing.assert_array_equal(first["point_covered"], second["point_covered"])
    rounded = np.rint(points).astype(int)
    expected = first["mask"][rounded[:, 1], rounded[:, 0]]
    np.testing.assert_array_equal(first["point_covered"], expected)
    assert coverage_label(0.5) == "positive"
    assert coverage_label(0.09) == "negative"
    assert coverage_label(0.2) == "ambiguous"
