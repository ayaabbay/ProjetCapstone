import csv
import sys

import cv2
import numpy as np
import pytest
import torch

from scripts import posture_rgb_annotation as annotation
from scripts.posture_rgb_crops import crops
from scripts.posture_rgb_experiments import BACKBONE, PostureRGB, calibrate, decide
from src.models.posture_v2 import lr_swap


def scene():
    """Asymmetric synthetic body: torso box, distinct head colour, keypoints in COCO order."""
    image = np.full((360, 480, 3), 200, np.uint8)
    xy = np.zeros((17, 2))
    xy[[5, 6]] = (210, 140), (270, 140)
    xy[[11, 12]] = (220, 230), (260, 230)
    xy[[7, 8, 9, 10]] = (190, 180), (290, 180), (185, 215), (300, 215)
    xy[[13, 14, 15, 16]] = (215, 280), (265, 280), (212, 320), (268, 320)
    xy[:5] = (240, 105)
    cv2.rectangle(image, (205, 135), (275, 235), (40, 90, 200), -1)
    cv2.circle(image, (240, 100), 28, (30, 200, 60), -1)
    cv2.circle(image, (228, 95), 5, (0, 0, 0), -1)  # off-centre mark breaks mirror symmetry
    return image, xy


def rotated(image, xy, code, degrees):
    h, w = image.shape[:2]
    out = cv2.rotate(image, code)
    m = cv2.getRotationMatrix2D((w / 2, h / 2), degrees, 1.)
    nw, nh = out.shape[1], out.shape[0]
    m[0, 2] += nw / 2 - w / 2
    m[1, 2] += nh / 2 - h / 2
    return out, xy @ m[:, :2].T + m[:, 2]


@pytest.mark.parametrize("code,degrees", [(cv2.ROTATE_90_COUNTERCLOCKWISE, 90), (cv2.ROTATE_180, 180),
                                          (cv2.ROTATE_90_CLOCKWISE, 270)])
def test_canonical_crops_cancel_image_rotation(code, degrees):
    image, xy = scene()
    body, head = crops(image, xy)
    rb, rh = crops(*rotated(image, xy, code, degrees))
    assert np.abs(body.astype(int) - rb.astype(int)).mean() < 6
    assert np.abs(head.astype(int) - rh.astype(int)).mean() < 6


def test_crop_frame_does_not_depend_on_left_right_labels():
    image, xy = scene()
    swapped, _, _ = lr_swap(xy, np.ones(17, bool), np.ones(17))
    a, b = crops(image, xy), crops(image, swapped)
    np.testing.assert_array_equal(a[0], b[0])
    np.testing.assert_array_equal(a[1], b[1])


def test_canonical_crop_puts_head_on_top():
    image, xy = scene()
    body, head = crops(*rotated(image, xy, cv2.ROTATE_180, 180))
    green = (body[..., 1] > 150) & (body[..., 0] < 80)
    rows = np.nonzero(green)[0]
    assert rows.size and rows.mean() < body.shape[0] / 2


def test_decision_requires_unanimity_and_threshold():
    logits = np.zeros((2, 2, 3, 3))
    logits[..., 0, 0] = 6.         # sample 0: all agree supine, confident
    logits[0, :, 1, 0] = 6.        # sample 1: members disagree
    logits[1, :, 1, 1] = 6.
    logits[..., 2, 2] = .3         # sample 2: agree lateral but flat
    labels, conf = decide(logits, 1., .8)
    assert labels == ["supine", None, None]
    assert conf[0] > .9


def test_calibration_reaches_risk_target_or_abstains():
    rng = np.random.default_rng(0)
    targets = rng.integers(0, 3, 300)
    logits = rng.normal(0, 1, (2, 2, 300, 3))
    logits[..., np.arange(300), targets] += 4.
    t, th, nll = calibrate(logits, targets)
    labels, conf = decide(logits, t, th)
    emitted = [(l, y) for l, y in zip(labels, targets) if l is not None]
    assert not emitted or np.mean([["supine", "prone", "lateral"].index(l) != y for l, y in emitted]) <= .05


def test_geometry_branch_runs_without_images():
    model = PostureRGB("geometry").eval()
    assert model(None, None, torch.zeros(4, 40)).shape == (4, 3)


@pytest.mark.skipif(not BACKBONE.exists(), reason="local ImageNet backbone absent")
@pytest.mark.parametrize("mode", ["rgb", "concat", "fusion"])
def test_visual_models_output_three_logits(mode):
    model = PostureRGB(mode).eval()
    with torch.inference_mode():
        out = model(torch.zeros(2, 3, 112, 112), torch.zeros(2, 3, 64, 64), torch.zeros(2, 40))
    assert out.shape == (2, 3)
    assert not any(p.requires_grad for p in model.backbone[:14].parameters())


def test_annotation_check_reports_test_retest_and_consensus(tmp_path):
    path = tmp_path / "labels.csv"
    rows = [("a", "train", "g1", "supine", "supine"), ("b", "train", "g1", "prone", "lateral"),
            ("c", "validation", "g2", "lateral", "lateral"), ("d", "validation", "g3", "not_lying", "not_lying")]
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, annotation.COLUMNS)
        w.writeheader()
        for sid, role, group, r1, r2 in rows:
            w.writerow({"sample_id": sid, "role": role, "provenance_id": group, "reading1_label": r1, "reading2_label": r2})
    report = annotation.check(path)
    assert report["both_readings"] == 4 and report["usable_consensus"] == 2
    assert report["by_role_label"] == {"train:supine": 1, "validation:lateral": 1}
    assert 0 < report["test_retest_kappa"] < 1


def test_annotation_rejects_unknown_labels(tmp_path):
    path = tmp_path / "bad.csv"
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, annotation.COLUMNS)
        w.writeheader()
        w.writerow({"sample_id": "x", "reading1_label": "back", "reading2_label": "supine"})
    with pytest.raises(ValueError):
        annotation.check(path)


def test_test100_evaluation_refuses_without_explicit_authorisation(monkeypatch):
    from scripts import posture_rgb_evaluate_real as real
    monkeypatch.setattr(sys, "argv", ["x", "--test100"])
    with pytest.raises(SystemExit):
        real.main()
