import numpy as np

from src.face.crop import apply_crop, crop_affine, face_box
from src.face.heatmap import decode_heatmaps, encode_heatmaps, map_back, nme


def test_crop_affine_and_inverse_compensate():
    rng = np.random.default_rng(20261126)
    points = rng.uniform(10, 190, size=(68, 2))
    valid = np.ones(68, dtype=bool)
    affine, inverse = crop_affine(points, valid, margin=1.3)
    restored = map_back(points @ affine[:2, :2].T + affine[:2, 2], inverse)
    np.testing.assert_allclose(restored, points, atol=1e-10)


def test_encode_decode_random_subpixel_points():
    rng = np.random.default_rng(20261126)
    points = rng.uniform(16, 240, size=(1000, 2))
    heatmaps, weights = encode_heatmaps(points, np.ones(len(points), dtype=bool))
    decoded, scores = decode_heatmaps(heatmaps)
    coordinate_errors = np.abs(decoded - points)
    assert np.all(weights == 1)
    assert np.all(scores > 0)
    assert coordinate_errors.mean() < 0.5
    assert np.linalg.norm(decoded - points, axis=1).mean() < 1.0


def test_masked_and_out_of_frame_points_have_zero_weight_and_decode():
    points = np.array([[30.0, 40.0], [60.0, 70.0], [256.0, 12.0]])
    mask = np.array([True, False, True])
    heatmaps, weights = encode_heatmaps(points, mask)
    decoded, scores = decode_heatmaps(heatmaps)
    assert weights.tolist() == [1.0, 0.0, 0.0]
    assert decoded.shape == (3, 2)
    assert scores[1:].tolist() == [0.0, 0.0]
    assert np.isfinite(decoded).all()


def test_zero_jitter_crop_is_deterministic():
    points = np.array([[20.0, 30.0], [80.0, 50.0], [45.0, 110.0]])
    valid = np.ones(3, dtype=bool)
    first = crop_affine(points, valid)
    second = crop_affine(points, valid)
    np.testing.assert_array_equal(first[0], second[0])
    np.testing.assert_array_equal(first[1], second[1])

    image = np.zeros((128, 128, 3), dtype=np.uint8)
    image[50, 45] = (255, 0, 0)
    cropped_a = apply_crop(image, points, valid, first[0], 256)
    cropped_b = apply_crop(image, points, valid, second[0], 256)
    np.testing.assert_array_equal(cropped_a[0], cropped_b[0])
    np.testing.assert_array_equal(cropped_a[1], cropped_b[1])
    np.testing.assert_array_equal(cropped_a[2], cropped_b[2])


def test_face_box_and_nme_use_expected_eye_indices():
    points = np.arange(136, dtype=np.float64).reshape(68, 2)
    valid = np.ones(68, dtype=bool)
    box = face_box(points, valid)
    np.testing.assert_array_equal(box, [0, 1, 134, 135])
    assert nme(points, points, valid) == 0.0
