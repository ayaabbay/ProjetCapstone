import json
from pathlib import Path

import numpy as np
import pytest
import torch

from src.data.mini_pose import partition, sample_from_rgb
from src.data.mini_rgbd_loader import JOINT_NAMES, COCO_BODY_MAPPING
from src.models.mini_pose import MiniPose, PoseMetrics, decode, heatmap_loss


def test_partition_seal():
    with pytest.raises(ValueError, match="train and validation"):
        partition("test", {})


def test_geometry_roundtrip_and_clipped_mask():
    image = np.zeros((480, 640, 3), np.uint8)
    points = np.tile([312., 217.], (25, 1))
    points[0] = [-1., 80.]
    policy = {"rotation_degrees": 7., "scale_jitter": .08, "brightness_jitter": .15}
    data = sample_from_rgb(image, points, (192, 256), policy=policy, rng=np.random.default_rng(14))
    assert data["image"].shape == (3, 192, 256) and data["image"].dtype == torch.float32
    assert not data["mask"][0] and data["mask"][1:].all()
    chosen = data["points"][data["mask"]]
    recovered = torch.cat((chosen, torch.ones(len(chosen), 1)), dim=1) @ data["inverse"].T
    torch.testing.assert_close(recovered[:, :2], data["source_xy"][data["mask"]], atol=5e-5, rtol=0)
    assert torch.equal(data["points"][0], torch.zeros(2))
    assert torch.linalg.det(data["inverse"]) > 0


def test_heatmap_loss_excludes_unlabeled_and_decodes_pixel_centers():
    logits = torch.zeros(1, 25, 4, 8, requires_grad=True)
    mask = torch.zeros(1, 25, dtype=torch.bool)
    mask[0, 13] = True
    points = torch.full((1, 25, 2), torch.nan)
    points[0, 13] = torch.tensor([17.5, 9.5])
    loss = heatmap_loss(logits, points, mask, (16, 32), .6)
    loss.backward()
    assert torch.isfinite(loss)
    assert torch.count_nonzero(logits.grad[~mask]) == 0
    assert logits.grad[0, 13, 2, 4] < 0
    heatmap = torch.full((1, 25, 4, 8), -100.)
    heatmap[:, :, 2, 4] = 4.
    coords = decode(heatmap, (16, 32), torch.eye(3)[None])
    torch.testing.assert_close(coords[0, 13], torch.tensor([17.5, 9.5]))


def test_pck_penalizes_uncovered_and_metrics_use_diagonal():
    metrics = PoseMetrics(.05)
    xy = torch.zeros(1, 25, 2)
    mask = torch.zeros(1, 25, dtype=torch.bool)
    mask[:, :3] = True
    prediction = xy.clone()
    prediction[0, 0, 0], prediction[0, 1, 0], prediction[0, 2, 0] = 4., 8., -1.
    metrics.add(prediction, {"source_mask": mask, "source_xy": xy, "size_wh": torch.tensor([[80, 60]]),
                             "diagonal": torch.tensor([100.])})
    result = metrics.result()
    assert result["pck"] == pytest.approx(1 / 3)
    assert result["coverage"] == pytest.approx(2 / 3)
    assert result["nme"] == pytest.approx(.06)
    assert result["rmse_px"] == pytest.approx(40 ** .5)


def test_head_and_partial_freeze():
    torch.set_num_threads(2)
    model = MiniPose()
    model.stage(19)
    assert all(not p.requires_grad for p in model.backbone.parameters())
    assert all(p.requires_grad for p in model.head.parameters())
    model.stage(14)
    assert any(p.requires_grad for p in model.backbone[14:].parameters())
    assert all(not p.requires_grad for p in model.backbone[:14].parameters())
    assert all(not layer.training for layer in model.backbone.modules() if isinstance(layer, torch.nn.BatchNorm2d))
    assert model(torch.zeros((1, 3, 192, 256))).shape == (1, 25, 48, 64)


def test_anatomical_mapping_uses_supported_pairs_only():
    p = Path(__file__).resolve().parents[1] / "configs/mini_rgbd/anatomy.json"
    data = json.loads(p.read_text())
    supported = {r["coco"]: r["mini"] for r in data["matches"] if r["status"] == "homologous"}
    assert supported == COCO_BODY_MAPPING
    assert all(JOINT_NAMES[r["mini"]] == r["name"] for r in data["matches"] if r["mini"] is not None)
    assert sum(r["status"] == "approximate" for r in data["matches"]) == 1
    assert sum(r["status"] == "absent" for r in data["matches"]) == 4


def test_dark_recovers_known_subpixel_center_after_inverse():
    from src.models.mini_pose_decoders import decode_method
    x, y = 31.28, 24.38
    logits = -((torch.arange(64) - x).square()[None, :] + (torch.arange(48) - y).square()[:, None]) / 4.5
    inverse = torch.tensor([[[2.5, 0., .75], [0., 2.5, .75], [0., 0., 1.]]])
    source = decode_method(logits[None, None], (192, 256), inverse, "dark")[0, 0]
    target = torch.tensor([(x + .5) * 10 - .5, (y + .5) * 10 - .5])
    torch.testing.assert_close(source, target, atol=.02, rtol=0)


def test_temporal_order_places_recovered_frame_before_adjacent_frames():
    from scripts.mini_pose_diagnose import temporal_order
    rows = [{"sequence": "01", "frame_id": n} for n in ("00013", "00015", "00999", "00014")]
    assert temporal_order(rows).tolist() == [0, 3, 1, 2]
    with pytest.raises(ValueError, match="Duplicate"):
        temporal_order(rows + [rows[0]])


def test_background_augmentation_preserves_silhouette():
    from scripts.mini_pose_continue import background_photo
    rgb = np.full((15, 21, 3), 128, np.uint8)
    mask = np.zeros((15, 21), dtype=bool)
    mask[3:10, 4:13] = True
    rgb[mask] = 240
    policy = {"probability": 1., "blur_sigma": [2., 2.], "contrast": [.7, .7],
              "brightness_offset": [.1, .1]}
    actual = background_photo(rgb, mask, policy, np.random.default_rng(8))
    assert np.array_equal(actual[mask], rgb[mask])
    assert not np.array_equal(actual[~mask], rgb[~mask])


def test_continuation_metrics_allow_secure_checkpoint_loading(tmp_path):
    from scripts.mini_pose_continue import evaluate
    from scripts.mini_pose_train import load_checkpoint, save_checkpoint

    class FixedHeatmaps(torch.nn.Module):
        def forward(self, image):
            return torch.zeros(len(image), 25, 4, 4)

    image = np.zeros((64, 64, 3), dtype=np.uint8)
    xy = np.tile([24., 40.], (25, 1))
    xy[[16, 17], 1] = 10.
    sample = sample_from_rgb(image, xy, (16, 16))
    cfg = {"batch_size": 1, "size_hw": (16, 16), "gaussian_sigma_heatmap": 1.5}
    _, _, metrics, _ = evaluate(FixedHeatmaps(), [sample], cfg, "historical_local3", lambda: None)
    file = tmp_path / "metrics.pt"
    save_checkpoint(file, {"metrics": metrics})
    assert load_checkpoint(file)["metrics"] == metrics
