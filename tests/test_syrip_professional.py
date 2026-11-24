import copy
import random

import numpy as np
import pytest
import torch

from scripts.syrip_professional import data_validation, epoch_lr, experiment_settings, reference_guards, validation_rng
from src.data.syrip_finetuning import pilot_views, settings


@pytest.mark.integration
def test_professional_real_geometry():
    _, cfg, sources = experiment_settings()
    train, validation, _ = pilot_views(cfg, partition_manifests=sources)
    result = data_validation(train, validation, cfg)
    assert result["train"]["count"] == 143
    assert result["validation"]["count"] == 42
    assert result["train"]["groups"] == 102
    assert result["validation"]["groups"] == 25
    assert result["train"]["visibility"] == [5, 32, 2394]
    assert result["validation"]["visibility"] == [0, 14, 700]
    assert result["train"]["count_mismatches"] == [101, 116, 149]
    assert result["train"]["clipped_boxes"] == 4
    assert result["validation"]["clipped_boxes"] == 0


def test_professional_changes_only_initial_lr():
    plan, cfg, _ = experiment_settings()
    ref = settings()
    assert ref["optimizer"]["lr"] == .001
    assert cfg["optimizer"]["lr"] == .0001
    ref["optimizer"]["lr"] = cfg["optimizer"]["lr"]
    assert ref == cfg
    assert all(plan["experiments"][k]["requires_explicit_authorization"] for k in ("B", "C", "D"))


def test_professional_lr_schedule():
    assert [epoch_lr(.0001, .1, e, 5) for e in range(1, 6)] == pytest.approx(
        [.0001, .0000775, .000055, .0000325, .00001])


def test_professional_validation_keeps_training_rng():
    py_state, np_state, torch_state = random.getstate(), np.random.get_state(), torch.get_rng_state()
    with validation_rng():
        random.random()
        np.random.random()
        torch.rand(2)
    assert random.getstate() == py_state
    np.testing.assert_equal(np.random.get_state(), np_state)
    assert torch.equal(torch.get_rng_state(), torch_state)


def test_professional_rejects_ap_only_improvements():
    ref = {"coco_ap": {"keypoints": {"ap50_95": .45}, "bbox": {"ap50_95": .77}},
           "diagnostics": {"matched": 42, "labeled": {"pck_end_to_end": .64}},
           "joints": {"left_wrist": {"mean_px": 75.}}}
    policy = {"difficult_joint_suffixes": ["wrist"], "joint_error_allowed_relative_increase": .2,
              "joint_error_allowed_minimum_pixels": 10}
    assert not reference_guards(ref, ref, policy)["passes"]
    candidate = copy.deepcopy(ref)
    candidate["coco_ap"]["keypoints"]["ap50_95"] = .50
    assert reference_guards(candidate, ref, policy)["passes"]
    candidate["joints"]["left_wrist"]["mean_px"] = 92.
    assert reference_guards(candidate, ref, policy)["gates"]["difficult_joints"] is False
    candidate["diagnostics"]["matched"] = 41
    candidate["diagnostics"]["labeled"]["pck_end_to_end"] = .60
    gaps = reference_guards(candidate, ref, policy)
    assert gaps["gates"]["coverage"] is False and gaps["gates"]["pck"] is False and not gaps["passes"]
