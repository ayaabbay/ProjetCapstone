import numpy as np
import pytest
import torch

from src.data.syrip_augmentation import AugmentedTrain, geometric, photometric, target_affine, transform_targets
from src.data.syrip_comparison import cached_ap, coco_records, keypoint_matches, paired_bootstrap
from src.data.syrip_pose_metrics import coco_ap
from src.data.syrip_yolo import FLIP17


def make_sample():
    points = np.array([[.33 + .02 * i, .3 + .01 * i, 2.] for i in range(17)], dtype=np.float32)
    points[2] = 0
    points[4, 2] = 1
    image = torch.zeros((3, 64, 64), dtype=torch.float32)
    image[:, 16:48, 20:42] = .8
    mask = image[0] > 0
    return {"image": image, "boxes": torch.tensor([[.5, .5, .6, .6]]),
            "keypoints": torch.from_numpy(points[None]), "supervision_mask": torch.from_numpy(points[None, :, 2] > 0),
            "visible_mask": torch.from_numpy(points[None, :, 2] == 2),
            "affine": torch.eye(3, dtype=torch.float64), "content_mask": mask}


@pytest.mark.parametrize(("factors", "value"), [
    ({"brightness": .5}, .3), ({"contrast": .5}, .55), ({"gamma": 2}, .36),
])
def test_photometry_factors(factors, value):
    settings = {"brightness": 1., "contrast": 1., "gamma": 1., "blur_sigma": 0., "noise_std": 0., **factors}
    image = np.full((16, 16, 3), .6, dtype=np.float32)
    result = photometric(image, settings, np.random.default_rng(1))
    assert result.dtype == np.float32
    assert result == pytest.approx(np.full_like(image, value))


def test_noise_and_blur_are_spatial_and_repeatable():
    image = np.zeros((16, 16, 3), dtype=np.float32)
    image[8, 8] = 1
    neutral = {"brightness": 1., "contrast": 1., "gamma": 1., "blur_sigma": 0., "noise_std": 0.}
    blurred = photometric(image, {**neutral, "blur_sigma": .75}, np.random.default_rng(1))
    assert 0 < blurred[7, 8, 0] < blurred[8, 8, 0] < 1
    noise = {**neutral, "noise_std": .03}
    noisy = photometric(image, noise, np.random.default_rng(1))
    assert noisy.min() >= 0 and noisy.max() <= 1 and np.count_nonzero(noisy != image)
    assert np.array_equal(noisy, photometric(image, noise, np.random.default_rng(1)))


def test_flip_pixels_points_masks_and_sides():
    sample = make_sample()
    flipped = geometric(sample, 0, 1, True, min_box=.8, min_labeled=.85)
    assert torch.equal(flipped["image"], sample["image"].flip(-1))
    assert torch.equal(flipped["content_mask"], sample["content_mask"].flip(-1))
    assert torch.equal(flipped["supervision_mask"], sample["supervision_mask"][:, FLIP17])
    assert torch.equal(flipped["visible_mask"], sample["visible_mask"][:, FLIP17])
    recovered = geometric(flipped, 0, 1, True, min_box=.8, min_labeled=.85)
    for item in ("image", "boxes", "keypoints", "affine"):
        torch.testing.assert_close(recovered[item], sample[item])


@pytest.mark.parametrize(("angle", "scale"), [(7, 1), (0, .9), (-6, 1.1)])
def test_affine_matches_labeled_points_and_box(angle, scale):
    sample = make_sample()
    result = geometric(sample, angle, scale, False, min_box=.8, min_labeled=.85)
    matrix = target_affine(64, angle, scale, False)
    assert result["affine"].numpy() == pytest.approx(matrix)
    mask = sample["supervision_mask"][0].numpy()
    old = sample["keypoints"][0, mask, :2].numpy() * 64
    new = result["keypoints"][0, mask, :2].numpy() * 64
    assert new == pytest.approx(old @ matrix[:2, :2].T + matrix[:2, 2], abs=1e-5)
    xy = np.array([[.2, .2], [.8, .2], [.8, .8], [.2, .8]]) * 64
    corners = (xy @ matrix[:2, :2].T + matrix[:2, 2]) / 64
    lo, hi = corners.min(axis=0), corners.max(axis=0)
    assert result["boxes"][0].numpy() == pytest.approx(np.r_[(lo + hi) / 2, hi - lo], abs=1e-6)
    assert torch.equal(sample["visible_mask"], result["visible_mask"])


def test_crop_masks_targets_and_rejects_excessive_loss():
    sample = make_sample()
    points = sample["keypoints"][0].numpy().copy()
    points[0] = [.98, .5, 2]
    transform = np.eye(3)
    transform[0, 2] = 15
    out = transform_targets(np.array([.68, .5, .6, .7]), points, transform, 64,
                            flip=False, min_box=.5, min_labeled=.85)
    box, adjusted = out
    assert adjusted[0].tolist() == [0, 0, 0]
    assert box[0] + box[2] / 2 == pytest.approx(1.)
    assert transform_targets(np.array([.68, .5, .6, .7]), points, transform, 64,
                             flip=False, min_box=.99, min_labeled=.85) is None


def test_augmented_loader_rejects_validation_and_keeps_photo_labels():
    class SmallView:
        rows = [{"role": "train"}]

        def __getitem__(self, index):
            return make_sample()

    photo = {"probability": 1., "brightness": [.6, .6], "contrast": [1, 1], "gamma": [1, 1],
             "noise_std": [0, 0], "blur_sigma": [0, 0]}
    dataset = SmallView()
    sample = dataset[0]
    changed = AugmentedTrain(dataset, 12, photo=photo)[0]
    assert not torch.equal(changed["image"], sample["image"])
    for key in ("boxes", "keypoints", "visible_mask", "supervision_mask", "affine", "content_mask"):
        assert torch.equal(changed[key], sample[key])
    dataset.rows = [{"role": "validation"}]
    with pytest.raises(ValueError, match="train-only"):
        AugmentedTrain(dataset, 12, photo=photo)


def test_group_bootstrap_coco_ap_agrees_with_repeated_image_ids():
    points = [[20 + i, 20 + i, 2] for i in range(17)]
    packets = []
    for i, score in enumerate((.7, .9, .8)):
        detection = {"xyxy": [5, 5, 85, 85], "score": score,
                     "points": points if i != 1 else [[1, 2, 2]] * 17}
        packets.append({"sample_id": str(i), "group": str(i // 2), "width": 100, "height": 100,
                        "box": [5, 5, 80, 80], "points": points, "detections": [detection], "pck_counts": [16, 17]})
    result = keypoint_matches(packets)
    for indexes in ([0, 1, 2], [0, 1, 1, 2], [0, 0]):
        standard = coco_ap(*coco_records([packets[i] for i in indexes]))["keypoints"]["ap50_95"]
        assert cached_ap(result, indexes) == pytest.approx(standard, abs=1e-12)
    uncertainty = paired_bootstrap([(packets, packets)], seed=2026, replicates=20, guard=lambda: None)
    assert uncertainty["groups"] == 2
    assert uncertainty["ap_oks"] == {"delta": 0., "ci95": [0., 0.]}
