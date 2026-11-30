import json
from pathlib import Path

import numpy as np
import torch

from src.face.hrnet_vis import HRNetWithVisibility, load_localization_checkpoint
from src.face.train_visibility import visibility_targets


ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "configs" / "face_visibility.json").read_text())


def test_model_outputs_landmark_heatmaps_and_visibility_logits():
    model = HRNetWithVisibility(68).eval()
    with torch.inference_mode():
        heatmaps, visibility = model(torch.zeros(2, 3, 256, 256))
    assert heatmaps.shape == (2, 68, 64, 64)
    assert visibility.shape == (2, 68)


def test_localization_checkpoint_loads_strictly_into_hrnet_only():
    checkpoint = ROOT / CONFIG["model"]["localization_checkpoint"]
    model = HRNetWithVisibility(68)
    result = load_localization_checkpoint(model, checkpoint)
    assert result["strict_hrnet"]
    assert result["missing_keys"] == [
        "visibility_head.weight",
        "visibility_head.bias",
    ]
    assert result["unexpected_keys"] == []


def test_visibility_targets_mask_and_ignore_invalid_points():
    covered = np.zeros(68, dtype=bool)
    covered[[27, 30, 48, 54]] = True
    valid = np.ones(68, dtype=bool)
    valid[30] = False
    targets, mask = visibility_targets(covered, valid)
    assert targets[[27, 30, 48, 54]].tolist() == [0.0, 0.0, 0.0, 0.0]
    assert mask[27] and not mask[30] and mask[48] and mask[54]
    assert targets[31] == 1


def test_patch_copy_is_not_used_for_training_or_selection():
    training = CONFIG["training"]
    selection = CONFIG["selection"]
    assert set(training["textures"]) == {"flat_gray", "fabric"}
    assert set(selection["textures"]) == {"flat_gray", "fabric"}
    assert "patch_copy" not in training["textures"]
    assert "patch_copy" not in selection["textures"]
    assert CONFIG["final_evaluation"]["textures"] == ["patch_copy"]


def test_visibility_checkpoint_round_trips_identically(tmp_path):
    model = HRNetWithVisibility(68).eval()
    checkpoint_path = tmp_path / "visibility_checkpoint.pth"
    torch.save({"model_state_dict": model.state_dict()}, checkpoint_path)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    restored = HRNetWithVisibility(68).eval()
    result = restored.load_state_dict(checkpoint["model_state_dict"], strict=True)
    assert not result.missing_keys
    assert not result.unexpected_keys
    for key, tensor in model.state_dict().items():
        assert torch.equal(tensor, restored.state_dict()[key]), key
    sample = torch.zeros(1, 3, 256, 256)
    with torch.inference_mode():
        original = model(sample)
        actual = restored(sample)
    assert all(torch.equal(first, second) for first, second in zip(original, actual))
