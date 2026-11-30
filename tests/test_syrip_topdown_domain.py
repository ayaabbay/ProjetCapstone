import numpy as np
import pytest
import torch

from src.data.syrip_topdown import crop_rgb, pick_detection
from src.models.syrip_domain import ReverseGradient, joint_losses


def test_crop_preserves_aspect_and_source_pixel_centres():
    image = np.zeros((80, 160, 3), dtype=np.uint8)
    crop = crop_rgb(image, [-10, 3, 50, 73], (192, 256), 1.25)
    assert crop.image.shape == (192, 256, 3)
    assert crop.affine[0, 0] == crop.affine[1, 1]
    assert (crop.affine @ np.array([20., 38., 1])) == pytest.approx([127.5, 95.5, 1.])
    point = np.array([1., 71., 1.])
    np.testing.assert_allclose(np.linalg.inv(crop.affine) @ (crop.affine @ point), point, atol=1e-12)


def test_webcam_routing_abstains_without_valid_detection():
    assert pick_detection([], 640, 480, .25) is None
    assert pick_detection([{"score": .99, "xyxy": [640, 20, 645, 30]}], 640, 480, .25) is None
    choices = [{"score": .24, "xyxy": [0, 0, 5, 5]}, {"score": .7, "xyxy": [5, 5, 15, 15]}]
    assert pick_detection(choices, 640, 480, .25) is choices[1]


def test_grl_exactly_reverses_input_gradient():
    x = torch.tensor([2., -3.], requires_grad=True)
    y = ReverseGradient.apply(x, .3)
    torch.testing.assert_close(x, y)
    g = torch.autograd.grad(y.square().sum(), x)[0]
    torch.testing.assert_close(g, -0.6*x)


def test_domain_only_rows_never_supervise_the_pose_head():
    heatmaps = torch.zeros(2, 17, 4, 4, requires_grad=True)
    logits = torch.tensor([[1., 0.], [0., 1.]], requires_grad=True)
    points = torch.full((2, 17, 2), 7.)
    mask = torch.zeros(2, 17, dtype=torch.bool)
    mask[0, 3] = True
    enabled, labels = torch.tensor([True, False]), torch.tensor([0, 1])
    cfg = {"size_hw": (16, 16), "gaussian_sigma_heatmap": 1.5}
    total, pose, domain = joint_losses(heatmaps, logits, points, mask, enabled, labels, cfg, .1)
    torch.testing.assert_close(total, pose + .1*domain)
    grad = torch.autograd.grad(total, heatmaps)[0]
    assert grad[0, 3].count_nonzero() and not grad[1].count_nonzero()
    mask[1, 3] = True
    with pytest.raises(ValueError, match="Domain-only"):
        joint_losses(heatmaps, logits, points, mask, enabled, labels, cfg, .1)
