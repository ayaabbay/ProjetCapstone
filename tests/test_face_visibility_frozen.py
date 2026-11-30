import json
from pathlib import Path

import numpy as np
import torch

from src.face.hrnet_vis import HRNetWithVisibility, load_localization_checkpoint
from src.face.hrnet_vis_frozen import (
    HRNetWithVisibilityFrozen,
    load_localization_checkpoint as load_frozen_localization_checkpoint,
)
from src.face.train_visibility import visibility_targets
from scripts.face import eval_visibility_frozen


ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads(
    (ROOT / "configs" / "face_visibility_frozen.json").read_text(
        encoding="utf-8"
    )
)


def _loaded_frozen_model():
    model = HRNetWithVisibilityFrozen(68)
    load_frozen_localization_checkpoint(
        model, ROOT / CONFIG["model"]["localization_checkpoint"]
    )
    return model


def test_frozen_model_output_shapes_and_hrnet_eval_state():
    model = _loaded_frozen_model().eval()
    with torch.inference_mode():
        heatmaps, visibility = model(torch.zeros(2, 3, 256, 256))
    assert heatmaps.shape == (2, 68, 64, 64)
    assert visibility.shape == (2, 68)
    assert not model.hrnet.training
    assert all(not parameter.requires_grad for parameter in model.hrnet.parameters())


def test_heatmaps_match_localization_model_on_20_validation_crops():
    torch.set_num_threads(4)
    dataset_model = _loaded_frozen_model().eval()
    baseline = HRNetWithVisibility(68).eval()
    load_localization_checkpoint(
        baseline, ROOT / CONFIG["model"]["localization_checkpoint"]
    )
    from src.face.dataset import FaceCropDataset
    from src.face.train_visibility import normalize_images

    dataset = FaceCropDataset(
        "validation", out_size=256, margin=1.3, augment=False, seed=2026
    )
    images = torch.stack([dataset[index]["image"] for index in range(20)])
    images = normalize_images(images)
    with torch.inference_mode():
        expected, _ = baseline(images)
        actual, _ = dataset_model(images)
    assert float((expected - actual).abs().max()) <= 1e-6


def test_optimizer_step_changes_only_visibility_head():
    torch.set_num_threads(4)
    model = _loaded_frozen_model()
    localization_before = {
        key: value.detach().clone()
        for key, value in model.hrnet.state_dict().items()
    }
    optimizer = torch.optim.Adam(
        model.visibility_head.parameters(), lr=CONFIG["training"]["learning_rate"]
    )
    model.train()
    assert not model.hrnet.training
    optimizer.zero_grad(set_to_none=True)
    _, logits = model(torch.randn(2, 3, 256, 256))
    loss = torch.nn.functional.binary_cross_entropy_with_logits(
        logits, torch.ones_like(logits)
    )
    loss.backward()
    optimizer.step()
    assert all(parameter.grad is None for parameter in model.hrnet.parameters())
    assert all(
        torch.equal(value, model.hrnet.state_dict()[key])
        for key, value in localization_before.items()
    )


def test_visibility_targets_follow_occluder_mask_and_loss_mask():
    covered = np.zeros(68, dtype=bool)
    covered[[27, 31, 48, 60]] = True
    valid = np.ones(68, dtype=bool)
    valid[31] = False
    targets, mask = visibility_targets(covered, valid)
    assert targets[[27, 31, 48, 60]].tolist() == [0.0, 0.0, 0.0, 0.0]
    assert mask[27] and not mask[31] and mask[48] and mask[60]
    assert targets[32] == 1


def test_patch_copy_is_reserved_for_final_evaluation():
    assert set(CONFIG["training"]["textures"]) == {"flat_gray", "fabric"}
    assert set(CONFIG["selection"]["textures"]) == {"flat_gray", "fabric"}
    assert "patch_copy" not in CONFIG["training"]["textures"]
    assert "patch_copy" not in CONFIG["selection"]["textures"]
    assert CONFIG["final_evaluation"]["textures"] == ["patch_copy"]


def test_frozen_visibility_checkpoint_round_trips_identically(tmp_path):
    model = _loaded_frozen_model().eval()
    sample = torch.zeros(1, 3, 256, 256)
    with torch.inference_mode():
        expected = model(sample)
    path = tmp_path / "frozen_visibility.pth"
    torch.save({"model_state_dict": model.state_dict()}, path)
    saved = torch.load(path, map_location="cpu", weights_only=True)
    restored = HRNetWithVisibilityFrozen(68).eval()
    result = restored.load_state_dict(saved["model_state_dict"], strict=True)
    assert not result.missing_keys
    assert not result.unexpected_keys
    with torch.inference_mode():
        actual = restored(sample)
    assert all(torch.equal(first, second) for first, second in zip(expected, actual))


def test_evaluator_batches_flattened_conditions_by_complete_image_group(monkeypatch):
    class DummyModel:
        def eval(self):
            return self

    models = {"fake": DummyModel()}
    items = [
        {
            "sample_id": f"sample-{index}",
            "attributes": {},
            "image_name": f"image-{index}.png",
        }
        for index in range(2)
    ]
    conditions = [
        {"sample_id": sample_id, "predictions": {}}
        for _condition in range(2)
        for sample_id in ("sample-0", "sample-1")
    ]

    def fake_run_model(_model, batch, _batch_size):
        scores = {
            item["sample_id"]: {
                "heatmap_confidence": {"nose": 0.5, "mouth": 0.5}
            }
            for item in batch
        }
        return scores, {}

    monkeypatch.setattr(eval_visibility_frozen, "_run_model", fake_run_model)
    eval_visibility_frozen._collect_predictions(
        items,
        conditions,
        models,
        {"final_evaluation": {"batch_size": 2}},
        torch.device("cpu"),
    )
    assert all("fake" in item["predictions"] for item in conditions)


def test_patch_copy_auc_pools_occluder_regions_with_sample_grouped_bootstrap():
    conditions = []
    clean = {"frozen_visibility": {}}
    for sample_id in ("sample-0", "sample-1"):
        clean["frozen_visibility"][sample_id] = {
            "probability_visible": {
                "nose": 0.9,
                "mouth": 0.9,
                "lower_face": 0.9,
            }
        }
        for occluder_region in ("nose", "mouth", "lower_face"):
            coverage = {
                "nose": float(occluder_region == "nose"),
                "mouth": float(occluder_region == "mouth"),
                "lower_face": float(occluder_region == "lower_face"),
            }
            visible_probability = {
                region: (0.1 if coverage[region] else 0.9)
                for region in ("nose", "mouth", "lower_face")
            }
            conditions.append(
                {
                    "sample_id": sample_id,
                    "occluder_region": occluder_region,
                    "level": "full",
                    "photometry": "ir_like",
                    "texture": "patch_copy",
                    "coverage": coverage,
                    "predictions": {
                        "frozen_visibility": {
                            "probability_visible": visible_probability
                        }
                    },
                }
            )

    metrics, _, _, _, aggregate, operating = (
        eval_visibility_frozen._patchcopy_metrics(
            conditions,
            {"frozen_visibility": None},
            clean,
            {
                "final_evaluation": {"bootstrap_iterations": 20},
                "selection": {"folds": 2},
                "seed": 2026,
            },
        )
    )
    nose_auc = aggregate["frozen_visibility"]["nose"]["full/ir_like"]
    assert nose_auc["auroc"] == 1.0
    assert nose_auc["positive_count"] == 2
    assert nose_auc["negative_count"] == 4
    assert operating["frozen_visibility"]["nose"]["full/ir_like@0.05"][
        "recall"
    ] == 1.0
