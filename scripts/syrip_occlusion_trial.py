"""Run matching no-augmentation and occlusion-only SyRIP experiments."""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn.functional as F

from scripts.syrip_deep_fit import RUNS, disk_guard, train_run
from scripts.syrip_professional import full_evaluation, primary
from src.data.syrip_finetuning import load_model, loss_batch, settings
from src.data.syrip_occlusion import OccludedTrain, StressView
from src.data.syrip_release import MANIFEST, ReleasedPoseView
from src.data.syrip_yolo import batch_loader
from scripts.syrip_train import configure_model

PLAN = ROOT / "configs/yolo_syrip/occlusion.json"
INITIAL = RUNS / "syrip-deep-v1-seed-2027-matched/best.pt"


def views(cfg, _):
    return tuple(ReleasedPoseView(role, cfg["image_size"]) for role in ("train", "validation"))


def masked_loss(net, batch):
    from ultralytics.utils.loss import v8PoseLoss

    class OnePersonMaskedLoss(v8PoseLoss):
        def calculate_keypoints_loss(self, masks, target_gt_idx, keypoints, batch_idx, stride_tensor,
                                     target_bboxes, pred_kpts):
            if len(keypoints) != len(masks) or not torch.equal(batch_idx.flatten(), torch.arange(len(masks))):
                raise ValueError("Masked loss requires one ordered target per frame")
            if torch.any(target_gt_idx[masks] != 0):
                raise ValueError("Unexpected target assignment")
            frame_id, anchor_id = masks.nonzero(as_tuple=True)
            truth = keypoints[frame_id].clone()
            truth[..., :2] /= stride_tensor[anchor_id, None]
            pred = pred_kpts[masks]
            pos = truth[..., 2] > 0
            active = pos.any(dim=1)
            area = (target_bboxes[masks, 2:] - target_bboxes[masks, :2]).prod(-1, keepdim=True)
            coordinate = (self.keypoint_loss(pred[active], truth[active], pos[active], area[active])
                          if active.any() else pred[..., :2].sum() * 0)
            usable = truth[..., 2] >= 0
            confidence = (F.binary_cross_entropy_with_logits(pred[..., 2][usable], pos[usable].float())
                          if usable.any() else pred[..., 2].sum() * 0)
            return coordinate, confidence

    if not getattr(getattr(net, "criterion", None), "uses_occlusion_mask", False):
        net.criterion = OnePersonMaskedLoss(net)
        net.criterion.uses_occlusion_mask = True
    targets = loss_batch(batch)
    if "synthetically_hidden" in batch:
        points = targets["keypoints"].clone()
        points[..., 2].masked_fill_(batch["synthetically_hidden"][:, 0], -1)
        targets["keypoints"] = points
    loss, parts = net.loss(targets)
    if not torch.isfinite(loss).all():
        raise ValueError("Invalid masked pose loss")
    return loss.sum() / len(batch["image"]), parts


def validate(model, val, cfg, guard):
    scores = full_evaluation(model, val, cfg, guard)
    scores["occlusion"] = {mode: primary(full_evaluation(StressView(model, mode), val, cfg, guard))
                           for mode in ("ellipse_mild", "ellipse_severe")}
    return scores


def selection(scores):
    clean = primary(scores)
    stress = float(np.mean([m["pose_ap"] for m in scores["occlusion"].values()]))
    # Stabilize selection around the existing clean compromise, then reward held-out shapes.
    return stress - max(0., .590521 - clean["pose_ap"]) - .04 * (40 - clean["matched"])


def preflight():
    cfg = {**settings(), "image_size": 480}
    dataset, _ = views(cfg, None)
    batch = next(iter(batch_loader(OccludedTrain(dataset, 1, 2027), batch_size=8)))
    count = int(batch["synthetically_hidden"].sum())
    if not count:
        raise ValueError("Augmented probe contains no obscured joints")
    disk_guard()
    model, _ = load_model(INITIAL, cfg)
    net = configure_model(model, cfg, 23).train()
    for layer in net.modules():
        if isinstance(layer, torch.nn.BatchNorm2d):
            layer.eval()
    loss, terms = masked_loss(net, batch)
    grad = torch.autograd.grad(loss, [p for p in net.parameters() if p.requires_grad], allow_unused=True)
    assert any(g is not None and g.abs().max() > 0 for g in grad)
    assert all(g is None or bool(g.isfinite().all()) for g in grad)
    print("Probe", {"shape": list(batch["image"].shape), "hidden_joints": count, "loss": float(loss.detach()),
                    "terms": terms.tolist(), "optimizer_updates": 0}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("control", "masked", "preflight"))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--authorize-training", action="store_true")
    args = parser.parse_args()
    if args.arm == "preflight":
        preflight()
    elif args.authorize_training:
        train_run(f"syrip-occlusion-v1-{args.arm}", "historical", args.resume, plan_path=PLAN,
                  initial_checkpoint=INITIAL, views=views, augment=OccludedTrain if args.arm == "masked" else None,
                  loss_fn=masked_loss, validation_fn=validate, selection_fn=selection,
                  code_paths=(Path(__file__).resolve(), MANIFEST, ROOT/"src/data/syrip_release.py",
                              ROOT/"src/data/syrip_occlusion.py"))
    else:
        parser.error("Use --authorize-training to make optimizer updates")
